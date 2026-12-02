"""Blackwell sm_103 fused GMoE prologue: RMSNorm·√G + FP32/TF32 Grouped Router + Softmax + TopK + Stats.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.

Addresses every roofline directive from #1197 / #1199:
1. **Zero-copy strided ``z_pre`` support:** accepts strided horizontal slices (``z_pre.stride(1) == 1``)
   directly without ``.contiguous()`` (eliminates 96 MiB/layer copy!).
2. **Zero ``[T, D]`` FP32 HBM & zero ``[T, G, N']`` logits HBM (``N' <= 256``):**
   ``_rmsnorm_scale_bf16_kernel`` writes ``z_bf16`` + ``inv_rms`` only; ``_fused_rmsnorm_router_fwd_kernel``
   reconstructs FP32 ``z_tilde_g`` in registers, computes FP32/TF32 grouped router GEMM (CroissAttn F3 —
   NEVER BF16!), softmax, bias lowest-ID Top-K, and atomic-free deterministic chunk stats in one pass.
3. **Zero ``dlogits_gt`` (128 MiB) & zero ``zt_gt`` (96 MiB) backward temps + zero global TF32 mutation:**
   ``_fused_router_bwd_kernel`` recomputes logits in FP32/TF32 registers, contracts ``dz_tilde_router =
   dlogits @ W_r`` in registers, and accumulates ``dW_router`` per chunk into a compact L2-resident
   ``dW_part [C, G, N', d_sub]`` buffer (~12 MiB << 115.5 MiB L2!) followed by a deterministic reduction.
   NEVER mutates process-global ``torch.backends.cuda.matmul.allow_tf32``!
4. **Full ``N' <= 2048`` & ``GMoE-FS`` (``A1`` / ``A1_fg``) support:**
   For ``N' > 256`` (e.g., 3.85B ``N'=1024``) delegates seamlessly to ``fused_rmsnorm_scale_dual`` +
   explicit-precision FP32/TF32 router GEMM + ``fused_router_sort``. Exposes ``fused_rmsnorm_gmoe_fs_router``
   supporting spatial-first ``M=32``, causal Frame-0 prefix routing, and optional prompt-weighted ``q_t``
   foreground-aware subset selection (#1197/#1198 ``SPEC_VIDEO_MOE §8.4``).

All custom ops register non-aliasing ``register_fake``, FP64-preserving ``AutocastCUDA`` (router strictly
FP32/FP64 under autocast!), zero host syncs, and pass ``ptxas-blackwell --gpu-name=sm_103a -v`` with
0 B spills and SMEM <= 99 KiB.
"""
from __future__ import annotations

import importlib
import math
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
SMEM_CAP = 99 * 1024
MAX_FUSED_ROUTER_N = 256
MAX_FUSED_ROUTER_DSUB = 512
TARGET_CTAS = 512
BWD_DW_CHUNKS = 16  # 16 * 4 * 256 * 192 * 4B = 12 MiB << 115.5 MiB GB300 L2 (vs 224 MiB dlogits_gt+zt_gt!)

NORM_NONE = 0
NORM_GLOBAL = 1
NORM_PER_GROUP = 2
NORM_MODES = {"none": NORM_NONE, "global": NORM_GLOBAL, "per_group": NORM_PER_GROUP}

_COMPILED_AUDIT: dict[Any, Any] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _is_capturing(device: torch.device | None) -> bool:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _record_compiled(key: Any, ck: Any, device: torch.device | None = None) -> None:
    if ck is not None and not _is_capturing(device):
        _COMPILED_AUDIT[key] = ck


def _resolve_neg_conj(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj()


def _cuda_device_ctx(dev: torch.device, t: torch.Tensor | None = None):
    if dev.type == "cuda" and (t is None or not _is_fake_or_compiling(t)) and torch.cuda.is_available():
        return torch.cuda.device(dev)
    return _nullcontext()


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


def get_router_prologue_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED_AUDIT)


def clear_router_prologue_caches() -> None:
    _COMPILED_AUDIT.clear()


def _num_sms(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 152


def _choose_row_chunks(t: int, g: int, bt: int, target_ctas: int = TARGET_CTAS) -> tuple[int, int]:
    n_tiles = max(1, _cdiv(t, bt))
    want = max(1, _cdiv(target_ctas, max(g, 1)))
    c = min(n_tiles, want)
    tiles_per = _cdiv(n_tiles, c)
    chunk_rows = tiles_per * bt
    c = max(1, _cdiv(t, chunk_rows))
    return c, chunk_rows


def _wdt(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _work_fdt(*tensors: torch.Tensor | None) -> torch.dtype:
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.dtype == torch.float64:
            return torch.float64
    return torch.float32


_INT32_MAX = (1 << 31) - 1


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


def _stamp_trusted_sorted_sig(d: dict[str, Any], *, n_pg: int | None = None) -> None:
    for k_name in ("sorted_tok", "sorted_slot", "inv", "offs"):
        t = d.get(k_name)
        if (
            not isinstance(t, torch.Tensor)
            or _is_fake_or_compiling(t)
            or t.is_inference()
            or t.dtype != torch.int32
            or t.ndim != 1
            or not t.is_contiguous()
            or t.is_neg()
            or t.is_conj()
        ):
            return
    perm_t = d.get("perm")
    if perm_t is not None and (
        not isinstance(perm_t, torch.Tensor)
        or perm_t.ndim != 1
        or not perm_t.is_contiguous()
        or perm_t.dtype not in (torch.int32, torch.int64)
        or perm_t.is_neg()
        or perm_t.is_conj()
    ):
        return
    idx_ref = d.get("flat_idx")
    if idx_ref is None:
        idx_ref = d.get("compact_idx") if d.get("sort_is_compact", False) else d.get("global_idx")
    if idx_ref is None:
        idx_ref = d.get("idx")
    if (
        not isinstance(idx_ref, torch.Tensor)
        or idx_ref.ndim != 2
        or not isinstance(idx_ref.shape[0], int)
        or not isinstance(idx_ref.shape[1], int)
        or not isinstance(d["offs"].shape[0], int)
    ):
        return
    sigs: dict[str, tuple[Any, ...]] = {}
    for k_name in _ROUTE_SIG_KEYS:
        val = d.get(k_name)
        if val is not None:
            tsig = _tensor_trust_sig(val)
            if tsig is None:
                return
            sigs[k_name] = tsig
    geom = (int(idx_ref.shape[0]), int(idx_ref.shape[1]), int(d["offs"].shape[0]))
    is_compact = bool(d.get("sort_is_compact", False))
    n_pg_i = int(n_pg) if n_pg is not None else None
    sig_tuple = (geom, is_compact, n_pg_i, tuple(sorted(sigs.items())))
    d["_gmoe_fast_sorted_geom"] = geom
    d["_gmoe_fast_sorted_sig"] = sig_tuple
    d["_gmoe_fast_sorted_meta"] = {
        "sigs": sigs,
        "s": geom[0],
        "k": geom[1],
        "e_sort": geom[2],
        "sort_is_compact": is_compact,
        "n_pg": n_pg_i,
        "sig_tuple": sig_tuple,
    }
    ae_sig = sigs.get("active_experts")
    if n_pg_i is not None and ae_sig is not None:
        d["_gmoe_fast_ae_sig"] = (*ae_sig, n_pg_i)


def _ensure_last_contig(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy for strided horizontal slices (``stride(-1) == 1``); only copies if inner dim is strided."""
    t = _resolve_neg_conj(t)
    return t if (t.ndim == 0 or t.stride(-1) == 1) else t.contiguous()


def _ensure_last_contig_16b(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy for 16-elem/16B-aligned horizontal slices (``stride(-1) == 1``); copies only when unaligned."""
    t = _resolve_neg_conj(t)
    if _is_fake_or_compiling(t):
        return t if (t.ndim == 0 or t.stride(-1) == 1) else t.contiguous()
    elem_align = max(16 // max(t.element_size(), 1), 16)
    if (
        t.ndim == 0
        or (
            t.stride(-1) == 1
            and (t.data_ptr() & 15) == 0
            and (t.ndim < 2 or (t.stride(0) % elem_align) == 0)
        )
    ):
        return t
    c = t.contiguous()
    return c if (c.data_ptr() & 15) == 0 else c.clone(memory_format=torch.contiguous_format)


def _stable_topk_idx(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Exact lowest-index tie-breaking Top-K (NaN mapped to -inf)."""
    clean = torch.where(torch.isnan(scores), torch.full_like(scores, float("-inf")), scores)
    return torch.sort(clean, dim=-1, descending=True, stable=True).indices[..., :k]


_SUPPORTED_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_args(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    norm_mode: int,
    k: int,
):
    if z_pre.ndim != 2:
        raise ValueError(f"z_pre must be 2D [T, D], got {tuple(z_pre.shape)}")
    if router_w.ndim != 3:
        raise ValueError(f"router_w must be 3D [G, N', d_sub], got {tuple(router_w.shape)}")
    if z_pre.dtype not in _SUPPORTED_FLOATS or router_w.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"Unsupported dtypes: z_pre={z_pre.dtype}, router_w={router_w.dtype}")
    if router_w.device != z_pre.device:
        raise ValueError(f"router_w device {router_w.device} != z_pre device {z_pre.device}")
    t, d = z_pre.shape[0], int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    if g <= 0 or n <= 0 or d_sub <= 0:
        raise ValueError(f"router_w must have positive dims, got {tuple(router_w.shape)}")
    if g * n > _INT32_MAX:
        raise ValueError(f"G*N'={g}*{n} exceeds int32 expert index limit ({_INT32_MAX})")
    if d != g * d_sub:
        raise ValueError(f"z_pre width {d} != G*d_sub ({g}*{d_sub})")
    if not (1 <= k <= n):
        raise ValueError(f"top_k={k} must be in [1, {n}]")
    if norm_mode not in (NORM_NONE, NORM_GLOBAL, NORM_PER_GROUP):
        raise ValueError(f"invalid norm_mode={norm_mode}")
    if has_norm_w:
        if norm_w.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"norm_w expects float16/bfloat16/float32/float64, got {norm_w.dtype}")
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != d:
            raise ValueError(f"norm_w must have shape ({d},), got {tuple(norm_w.shape)}")
        if norm_w.device != z_pre.device:
            raise ValueError(f"norm_w device {norm_w.device} != z_pre device {z_pre.device}")
    if has_bias:
        if route_bias.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"route_bias expects float16/bfloat16/float32/float64, got {route_bias.dtype}")
        if route_bias.ndim != 2 or tuple(route_bias.shape) != (g, n):
            raise ValueError(f"route_bias must have shape ({g}, {n}), got {tuple(route_bias.shape)}")
        if route_bias.device != z_pre.device:
            raise ValueError(f"route_bias device {route_bias.device} != z_pre device {z_pre.device}")
    return t, d, g, n, d_sub


# =============================================================================
# Triton Kernels (Blackwell sm_103, 0 B spills, SMEM <= 99 KiB)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _pick_lowest_live(sel_clean, live, ids, BIG: tl.constexpr):
        v = tl.where(live, sel_clean, -float("inf"))
        mx = tl.max(v, axis=1)
        return tl.min(tl.where(live & (v == mx[:, None]), ids, BIG), axis=1)

    @triton.jit(do_not_specialize=["T", "D", "G", "d_sub"])
    def _rmsnorm_scale_bf16_kernel(
        z_pre_ptr, norm_w_ptr, z_out_ptr, inv_rms_ptr, zt_g_ptr,
        T, D, G, d_sub, scale, eps,
        stride_zp, stride_zo,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        WRITE_ZOUT: tl.constexpr,
        WRITE_ZTG: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-copy strided-row RMSNorm·√G -> z_out (input dtype) + inv_rms (FP32) + optional zt_g [G, T, d_sub] (FP32)."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), 0, tl.int64) + T
        dsub64 = tl.full((), 0, tl.int64) + d_sub
        if NORM_MODE == 2:
            g = (pid % G).to(tl.int64)
            pt = pid // G
            rows = pt * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            rm = rows < T64
            cols = tl.arange(0, BLOCK_D)
            cm = cols < d_sub
            m2 = rm[:, None] & cm[None, :]
            g_col = g * d_sub + cols
            zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
            if WRITE_ZOUT:
                ms = tl.sum(zp * zp, axis=1) / d_sub
                inv_r = tl.rsqrt(ms + eps)
                tl.store(inv_rms_ptr + rows * G + g, inv_r, mask=rm)
            else:
                inv_r = tl.load(inv_rms_ptr + rows * G + g, mask=rm, other=0.0).to(tl.float32)
            if HAS_NORM_W:
                nw = tl.load(norm_w_ptr + g_col, mask=cm, other=1.0).to(tl.float32)
                zs = tl.where(zp == 0.0, 0.0, (zp * inv_r[:, None]) * scale)
                zo = tl.where((zs == 0.0) | (nw[None, :] == 0.0), 0.0, zs * nw[None, :])
            else:
                zo = tl.where(zp == 0.0, 0.0, (zp * inv_r[:, None]) * scale)
            if WRITE_ZOUT:
                tl.store(z_out_ptr + rows[:, None] * stride_zo + g_col[None, :], zo.to(z_out_ptr.dtype.element_ty), mask=m2)
            if WRITE_ZTG:
                tl.store(zt_g_ptr + (g * T64 + rows[:, None]) * dsub64 + cols[None, :], zo, mask=m2)
        else:
            rows = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
            rm = rows < T64
            cols = tl.arange(0, BLOCK_D)
            cm = cols < D
            m2 = rm[:, None] & cm[None, :]
            zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            if NORM_MODE == 1:
                if WRITE_ZOUT:
                    ms = tl.sum(zp * zp, axis=1) / D
                    inv_r = tl.rsqrt(ms + eps)
                    tl.store(inv_rms_ptr + rows, inv_r, mask=rm)
                else:
                    inv_r = tl.load(inv_rms_ptr + rows, mask=rm, other=0.0).to(tl.float32)
                if HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + cols, mask=cm, other=1.0).to(tl.float32)
                    zs = tl.where(zp == 0.0, 0.0, (zp * inv_r[:, None]) * scale)
                    zo = tl.where((zs == 0.0) | (nw[None, :] == 0.0), 0.0, zs * nw[None, :])
                else:
                    zo = tl.where(zp == 0.0, 0.0, (zp * inv_r[:, None]) * scale)
            else:
                if WRITE_ZOUT:
                    tl.store(inv_rms_ptr + rows, tl.full([BLOCK_T], 1.0, dtype=tl.float32), mask=rm)
                # Match moe_layers.py:252: when inner_norm is None, z = z_pre * scale rounds in z_pre.dtype BEFORE .float()!
                zo_low = (zp * scale).to(z_pre_ptr.dtype.element_ty)
                zo = zo_low.to(tl.float32)
            if WRITE_ZOUT:
                tl.store(z_out_ptr + rows[:, None] * stride_zo + cols[None, :], zo.to(z_out_ptr.dtype.element_ty), mask=m2)
            if WRITE_ZTG:
                g_id = (cols // d_sub).to(tl.int64)
                c_sub = (cols % d_sub).to(tl.int64)
                tl.store(zt_g_ptr + (g_id[None, :] * T64 + rows[:, None]) * dsub64 + c_sub[None, :], zo, mask=m2)

    @triton.jit(do_not_specialize=["T", "G", "N", "d_sub", "K", "chunk_rows"])
    def _fused_rmsnorm_router_fwd_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, router_w_ptr, bias_ptr,
        idx_ptr, gate_ptr, lse_ptr, psum_ptr, pcnt_ptr,
        T, G, N, d_sub, K, scale, chunk_rows,
        stride_zp, stride_rw_g, stride_rw_n,
        HAS_NORM_W: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        NORM_MODE: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        WITH_STATS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """Fused RMSNorm·√G + FP32/TF32 Grouped Router GEMM + Softmax + Bias Top-K + Chunk Stats."""
        c64 = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        T64 = tl.full((), 0, tl.int64) + T
        cr64 = tl.full((), 0, tl.int64) + chunk_rows
        dsub64 = tl.full((), 0, tl.int64) + d_sub

        n = tl.arange(0, N_PAD)
        nm = n < N
        rr64 = tl.arange(0, BT).to(tl.int64)
        g_col_base = g64 * dsub64
        rw_base = router_w_ptr + g64 * stride_rw_g

        if HAS_BIAS:
            b = tl.load(bias_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
        else:
            b = tl.zeros([N_PAD], dtype=tl.float32)

        p_acc = tl.zeros([N_PAD], dtype=tl.float32)
        c_acc = tl.zeros([N_PAD], dtype=tl.int32)
        pmax_acc = 0.0
        ent_acc = 0.0

        t0 = c64 * cr64
        t1 = tl.minimum(t0 + cr64, T64)
        tb = t0
        while tb < t1:
            rows64 = tb + rr64
            rm = rows64 < t1
            m2 = rm[:, None] & nm[None, :]
            if NORM_MODE == 2:
                ir = tl.load(inv_rms_ptr + rows64 * G64 + g64, mask=rm, other=0.0).to(tl.float32) * scale
            elif NORM_MODE == 1:
                ir = tl.load(inv_rms_ptr + rows64, mask=rm, other=0.0).to(tl.float32) * scale
            else:
                ir = tl.where(rm, scale, 0.0)

            logits = tl.zeros([BT, N_PAD], dtype=tl.float32)
            for k0 in range(0, d_sub, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < d_sub
                z_raw = tl.load(
                    z_pre_ptr + rows64[:, None] * stride_zp + (g_col_base + kk)[None, :],
                    mask=rm[:, None] & km[None, :],
                    other=0.0,
                )
                zf = z_raw.to(tl.float32)
                if NORM_MODE == 0 and z_pre_ptr.dtype.element_ty != tl.float32:
                    z_tile = (zf * ir[:, None]).to(z_pre_ptr.dtype.element_ty).to(tl.float32)
                elif HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col_base + kk, mask=km, other=1.0).to(tl.float32)
                    z_tile = (zf * ir[:, None]) * nw[None, :]
                else:
                    z_tile = zf * ir[:, None]
                w_tile = tl.load(
                    rw_base + n[None, :].to(tl.int64) * stride_rw_n + kk[:, None].to(tl.int64),
                    mask=km[:, None] & nm[None, :],
                    other=0.0,
                ).to(tl.float32)
                if ALLOW_TF32:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="tf32")
                else:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="ieee")

            logits = tl.where(m2, logits, -float("inf"))
            s_row = rows64 * G64 + g64
            rmax_raw = tl.max(logits, axis=1)
            rmax = tl.where(rm & (rmax_raw > -float("inf")) & (rmax_raw < float("inf")), rmax_raw, 0.0)
            ex = tl.where(m2, tl.exp(logits - rmax[:, None]), 0.0)
            se_raw = tl.sum(ex, axis=1)
            tl.store(lse_ptr + s_row, rmax + tl.log(se_raw), mask=rm)
            se = tl.where(rm, tl.where(se_raw == float("inf"), float("nan"), se_raw), 1.0)
            p = tl.where(m2, ex / se[:, None], 0.0)

            if WITH_STATS:
                bad_z = (se_raw - se_raw) + tl.where(se_raw == 0.0, float("nan"), 0.0)
                p_acc += tl.sum(p, axis=0)
                pmax_acc += tl.sum(tl.where(rm, tl.max(p, axis=1) + bad_z, 0.0), axis=0)
                ent_row = -tl.sum(tl.where(m2, p * tl.log(tl.maximum(p, 1e-20)), 0.0), axis=1)
                ent_acc += tl.sum(tl.where(rm, ent_row + bad_z, 0.0), axis=0)

            raw_sel = p + b[None, :]
            sel_clean = tl.where(raw_sel != raw_sel, -float("inf"), raw_sel)
            live = m2
            gsum = tl.zeros([BT], dtype=tl.float32)
            out_row = s_row * K64
            for j in range(0, K):
                bi = tl.minimum(_pick_lowest_live(sel_clean, live, n[None, :], N_PAD), N - 1)
                hit = (n[None, :] == bi[:, None]) & live
                if WITH_STATS:
                    c_acc += tl.sum(hit.to(tl.int32), axis=0)
                gv = tl.sum(tl.where(hit, p, 0.0), axis=1)
                live = live & (~hit)
                tl.store(idx_ptr + out_row + j, bi + g * N, mask=rm)
                tl.store(gate_ptr + out_row + j, gv, mask=rm)
                if NORM_TOPK:
                    gsum += gv
            if NORM_TOPK:
                inv_gs = 1.0 / tl.maximum(gsum, 1e-20)
                for j in range(0, K):
                    gv = tl.load(gate_ptr + out_row + j, mask=rm, other=0.0)
                    tl.store(gate_ptr + out_row + j, gv * inv_gs, mask=rm)
            tb += BT

        if WITH_STATS:
            po_s = (c64 * G64 + g64) * (N64 + 2)
            po_c = (c64 * G64 + g64) * N64
            tl.store(psum_ptr + po_s + n, p_acc, mask=nm)
            tl.store(psum_ptr + po_s + N64, pmax_acc)
            tl.store(psum_ptr + po_s + N64 + 1, ent_acc)
            tl.store(pcnt_ptr + po_c + n, c_acc, mask=nm)

    @triton.jit
    def _reduce_stats_partials_kernel(
        psum_ptr, pcnt_ptr, pmean_ptr, cnt_ptr,
        C, G, N, inv_T,
        BLOCK_C: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        bn = tl.program_id(1)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        N2_64 = N64 + 2
        n = bn * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = n < N
        cr = tl.arange(0, BLOCK_C)
        p_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        c_acc = tl.zeros([BLOCK_N], dtype=tl.int32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + cr
            m2 = (cc < C)[:, None] & nm[None, :]
            cg = cc.to(tl.int64)[:, None] * G64 + g
            p_acc += tl.sum(tl.load(psum_ptr + cg * N2_64 + n[None, :], mask=m2, other=0.0), axis=0)
            c_acc += tl.sum(tl.load(pcnt_ptr + cg * N64 + n[None, :], mask=m2, other=0), axis=0)
        out_off = g * N64 + n
        tl.store(pmean_ptr + out_off, p_acc * inv_T, mask=nm)
        tl.store(cnt_ptr + out_off, c_acc.to(tl.int64), mask=nm)

    @triton.jit(do_not_specialize=["T", "G", "N", "d_sub", "K", "chunk_rows"])
    def _fused_router_bwd_zero_temp_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, router_w_ptr,
        idx_ptr, gate_ptr, dgate_ptr, dlse_ptr, dpm_ptr,
        dz_tilde_ptr, dw_part_ptr,
        T, G, N, d_sub, K, scale, chunk_rows,
        stride_zp, stride_rw_g, stride_rw_n, stride_dzt,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        HAS_DGATE: tl.constexpr,
        HAS_DLSE: tl.constexpr,
        HAS_DPMEAN: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BT: tl.constexpr,
        BK: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """Zero-dlogits-HBM backward: recomputes logits in FP32/TF32 registers, writes dz_tilde_router,
        and accumulates dW_router directly into L2-resident dw_part [C, G, N, d_sub] (~12 MiB << 115.5 MiB L2)!
        Zero dlogits_gt (128 MiB), zero zt_gt (96 MiB), zero atomics, zero global TF32 mutation!
        """
        c64 = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1)
        g64 = g.to(tl.int64)
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        T64 = tl.full((), 0, tl.int64) + T
        cr64 = tl.full((), 0, tl.int64) + chunk_rows
        dsub64 = tl.full((), 0, tl.int64) + d_sub

        n = tl.arange(0, N_PAD)
        nm = n < N
        rr64 = tl.arange(0, BT).to(tl.int64)
        g_col_base = g64 * dsub64
        rw_base = router_w_ptr + g64 * stride_rw_g
        dw_base = dw_part_ptr + (c64 * G64 + g64) * N64 * dsub64

        t0 = c64 * cr64
        t1 = tl.minimum(t0 + cr64, T64)
        tb = t0
        while tb < t1:
            rows64 = tb + rr64
            rm = rows64 < t1
            m2 = rm[:, None] & nm[None, :]
            if NORM_MODE == 2:
                ir = tl.load(inv_rms_ptr + rows64 * G64 + g64, mask=rm, other=0.0).to(tl.float32) * scale
            elif NORM_MODE == 1:
                ir = tl.load(inv_rms_ptr + rows64, mask=rm, other=0.0).to(tl.float32) * scale
            else:
                ir = tl.where(rm, scale, 0.0)

            # 1. Recompute exact logits in registers
            logits = tl.zeros([BT, N_PAD], dtype=tl.float32)
            for k0 in range(0, d_sub, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < d_sub
                z_raw = tl.load(
                    z_pre_ptr + rows64[:, None] * stride_zp + (g_col_base + kk)[None, :],
                    mask=rm[:, None] & km[None, :],
                    other=0.0,
                )
                zf = z_raw.to(tl.float32)
                if NORM_MODE == 0 and z_pre_ptr.dtype.element_ty != tl.float32:
                    z_tile = (zf * ir[:, None]).to(z_pre_ptr.dtype.element_ty).to(tl.float32)
                elif HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col_base + kk, mask=km, other=1.0).to(tl.float32)
                    z_tile = (zf * ir[:, None]) * nw[None, :]
                else:
                    z_tile = zf * ir[:, None]
                w_tile = tl.load(
                    rw_base + n[None, :].to(tl.int64) * stride_rw_n + kk[:, None].to(tl.int64),
                    mask=km[:, None] & nm[None, :],
                    other=0.0,
                ).to(tl.float32)
                if ALLOW_TF32:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="tf32")
                else:
                    logits = tl.dot(z_tile, w_tile, logits, input_precision="ieee")

            logits = tl.where(m2, logits, -float("inf"))
            rmax = tl.where(rm, tl.max(logits, axis=1), 0.0)
            ex = tl.where(m2, tl.exp(logits - rmax[:, None]), 0.0)
            se = tl.sum(ex, axis=1)
            se_den = tl.where(rm, se, 1.0)
            p = tl.where(m2, ex / se_den[:, None], 0.0)

            # 2. Exact FP32 softmax + topk + aux + lse backward -> dlogits [BT, N_PAD]
            s_row = rows64 * G64 + g64
            if HAS_DGATE or HAS_DPMEAN:
                if HAS_DPMEAN:
                    dpm = tl.load(dpm_ptr + g64 * N64 + n, mask=nm, other=0.0).to(tl.float32)
                    dp = tl.where(m2, tl.broadcast_to(dpm[None, :], [BT, N_PAD]), 0.0)
                else:
                    dp = tl.zeros([BT, N_PAD], dtype=tl.float32)

                if HAS_DGATE:
                    in_row = s_row * K64
                    if NORM_TOPK:
                        dg_dot_g = tl.zeros([BT], dtype=tl.float32)
                        raw_sum = tl.zeros([BT], dtype=tl.float32)
                        for j in range(0, K):
                            gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                            gv = tl.load(gate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                            dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                            dg_dot_g += tl.where((dgv == 0.0) | (gv == 0.0), 0.0, dgv * gv)
                            hit = (n[None, :] == gi[:, None]) & m2
                            raw_sum += tl.sum(tl.where(hit, p, 0.0), axis=1)
                        above = raw_sum > 1e-20
                        inv_s = 1.0 / tl.maximum(raw_sum, 1e-20)
                        for j in range(0, K):
                            gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                            dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                            dg_num = tl.where(above, dgv - dg_dot_g, dgv)
                            dg_raw = tl.where(dg_num == 0.0, 0.0, dg_num * inv_s)
                            hit = (n[None, :] == gi[:, None]) & m2
                            dp = tl.where(hit, dp + dg_raw[:, None], dp)
                    else:
                        for j in range(0, K):
                            gi = tl.load(idx_ptr + in_row + j, mask=rm, other=0) - g * N
                            dgv = tl.load(dgate_ptr + in_row + j, mask=rm, other=0.0).to(tl.float32)
                            hit = (n[None, :] == gi[:, None]) & m2
                            dp = tl.where(hit, dp + dgv[:, None], dp)

                dp_nz = tl.max((dp != 0.0).to(tl.int32), axis=1) != 0
                dot_p = tl.where(dp_nz, tl.sum(tl.where((p != 0.0) & (dp != 0.0), p * dp, 0.0), axis=1), 0.0)
                dlogits = tl.where(m2 & dp_nz[:, None] & (p != 0.0), p * (dp - dot_p[:, None]), 0.0)
            else:
                dlogits = tl.zeros([BT, N_PAD], dtype=tl.float32)
            if HAS_DLSE:
                dl = tl.load(dlse_ptr + s_row, mask=rm, other=0.0).to(tl.float32)
                dl_live = m2 & (dl[:, None] != 0.0) & (p != 0.0)
                dlogits = tl.where(m2, dlogits + tl.where(dl_live, dl[:, None] * p, 0.0), 0.0)

            # 3. Contract BOTH dz_tilde_router = dlogits @ W_r AND dW_part += dlogits^T @ z_tile (L2-hot!)
            dlogits_t = tl.trans(dlogits)  # [N_PAD, BT]
            for k0 in range(0, d_sub, BK):
                kk = k0 + tl.arange(0, BK)
                km = kk < d_sub
                w_tile = tl.load(
                    rw_base + n[:, None].to(tl.int64) * stride_rw_n + kk[None, :].to(tl.int64),
                    mask=nm[:, None] & km[None, :],
                    other=0.0,
                ).to(tl.float32)
                if ALLOW_TF32:
                    dz_tile = tl.dot(dlogits, w_tile, input_precision="tf32")
                else:
                    dz_tile = tl.dot(dlogits, w_tile, input_precision="ieee")
                tl.store(
                    dz_tilde_ptr + rows64[:, None] * stride_dzt + (g_col_base + kk)[None, :],
                    dz_tile,
                    mask=rm[:, None] & km[None, :],
                )
                z_raw = tl.load(
                    z_pre_ptr + rows64[:, None] * stride_zp + (g_col_base + kk)[None, :],
                    mask=rm[:, None] & km[None, :],
                    other=0.0,
                )
                zf = z_raw.to(tl.float32)
                if NORM_MODE == 0 and z_pre_ptr.dtype.element_ty != tl.float32:
                    z_tile = (zf * ir[:, None]).to(z_pre_ptr.dtype.element_ty).to(tl.float32)
                elif HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col_base + kk, mask=km, other=1.0).to(tl.float32)
                    z_tile = (zf * ir[:, None]) * nw[None, :]
                else:
                    z_tile = zf * ir[:, None]
                dw_p = dw_base + n[:, None].to(tl.int64) * dsub64 + kk[None, :].to(tl.int64)
                dw_m = nm[:, None] & km[None, :]
                dw_cur = tl.load(dw_p, mask=dw_m, other=0.0)
                if ALLOW_TF32:
                    dw_cur = tl.dot(dlogits_t, z_tile, dw_cur, input_precision="tf32")
                else:
                    dw_cur = tl.dot(dlogits_t, z_tile, dw_cur, input_precision="ieee")
                tl.store(dw_p, dw_cur, mask=dw_m)
            tb += BT

    @triton.jit
    def _reduce_dw_part_kernel(
        dw_part_ptr, dw_out_ptr, C, G, N, d_sub,
        BLOCK_C: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Deterministic fixed-order reduction of L2-resident dw_part [C, G*N*d_sub] -> [G, N, d_sub]."""
        pid = tl.program_id(0).to(tl.int64)
        total = (tl.full((), 0, tl.int64) + G) * N * d_sub
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        om = offs < total
        acc = tl.zeros([BLOCK_E], dtype=tl.float32)
        for c in range(0, C):
            acc += tl.load(dw_part_ptr + c * total + offs, mask=om, other=0.0)
        tl.store(dw_out_ptr + offs, acc.to(dw_out_ptr.dtype.element_ty), mask=om)

    @triton.jit(do_not_specialize=["T", "D", "G", "d_sub"])
    def _rmsnorm_scale_bwd_dual_kernel(
        z_pre_ptr, inv_rms_ptr, norm_w_ptr, dz_bf16_ptr, dz_router_ptr,
        dz_pre_ptr, dw_part_ptr,
        T, D, G, d_sub, scale,
        stride_zp, stride_dzb, stride_dzr, stride_dzp, stride_dwp,
        HAS_NORM_W: tl.constexpr,
        NORM_MODE: tl.constexpr,
        HAS_DZ_BF16: tl.constexpr,
        HAS_DZ_ROUTER: tl.constexpr,
        DZR_IS_GT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Persistent atomic-free single-pass RMSNorm·√G backward combining dz_bf16 + dz_router."""
        cta = tl.program_id(0).to(tl.int64)
        n_ctas = tl.num_programs(0).to(tl.int64)
        T64 = tl.full((), 0, tl.int64) + T
        dsub64 = tl.full((), 0, tl.int64) + d_sub

        if NORM_MODE == 2:
            cols = tl.arange(0, BLOCK_D)
            cm = cols < d_sub
            for g in range(0, G):
                g64 = tl.full((), 0, tl.int64) + g
                g_col = g64 * d_sub + cols
                if HAS_NORM_W:
                    nw = tl.load(norm_w_ptr + g_col, mask=cm, other=1.0).to(tl.float32)
                else:
                    nw = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
                dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
                t0 = cta * BLOCK_T
                while t0 < T64:
                    rows = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
                    rm = rows < T64
                    m2 = rm[:, None] & cm[None, :]
                    dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                    if HAS_DZ_BF16:
                        dy += tl.load(dz_bf16_ptr + rows[:, None] * stride_dzb + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    if HAS_DZ_ROUTER:
                        if DZR_IS_GT:
                            dy += tl.load(dz_router_ptr + (g64 * T64 + rows[:, None]) * dsub64 + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                        else:
                            dy += tl.load(dz_router_ptr + rows[:, None] * stride_dzr + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    dy_s = dy * scale
                    zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + g_col[None, :], mask=m2, other=0.0).to(tl.float32)
                    ir = tl.load(inv_rms_ptr + rows * G + g64, mask=rm, other=0.0).to(tl.float32)
                    z_hat = zp * ir[:, None]
                    if HAS_NORM_W:
                        dw_acc += tl.sum(tl.where(m2, dy_s * z_hat, 0.0), axis=0)
                    gv_ir = (dy_s * ir[:, None]) * nw[None, :]
                    dot = tl.sum(tl.where(m2, gv_ir * z_hat, 0.0), axis=1) / d_sub
                    dzp = gv_ir - z_hat * dot[:, None]
                    tl.store(dz_pre_ptr + rows[:, None] * stride_dzp + g_col[None, :], dzp.to(dz_pre_ptr.dtype.element_ty), mask=m2)
                    t0 += n_ctas * BLOCK_T
                if HAS_NORM_W:
                    tl.store(dw_part_ptr + cta * stride_dwp + g_col, dw_acc, mask=cm)
        else:
            cols = tl.arange(0, BLOCK_D)
            cm = cols < D
            g_id = (cols // d_sub).to(tl.int64)
            c_sub = (cols % d_sub).to(tl.int64)
            if HAS_NORM_W and NORM_MODE == 1:
                nw = tl.load(norm_w_ptr + cols, mask=cm, other=1.0).to(tl.float32)
            else:
                nw = tl.full([BLOCK_D], 1.0, dtype=tl.float32)
            dw_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            t0 = cta * BLOCK_T
            while t0 < T64:
                rows = t0 + tl.arange(0, BLOCK_T).to(tl.int64)
                rm = rows < T64
                m2 = rm[:, None] & cm[None, :]
                if NORM_MODE == 1:
                    dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                    if HAS_DZ_BF16:
                        dy += tl.load(dz_bf16_ptr + rows[:, None] * stride_dzb + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    if HAS_DZ_ROUTER:
                        if DZR_IS_GT:
                            dy += tl.load(dz_router_ptr + (g_id[None, :] * T64 + rows[:, None]) * dsub64 + c_sub[None, :], mask=m2, other=0.0).to(tl.float32)
                        else:
                            dy += tl.load(dz_router_ptr + rows[:, None] * stride_dzr + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dy_s = dy * scale
                    zp = tl.load(z_pre_ptr + rows[:, None] * stride_zp + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ir = tl.load(inv_rms_ptr + rows, mask=rm, other=0.0).to(tl.float32)
                    z_hat = zp * ir[:, None]
                    if HAS_NORM_W:
                        dw_acc += tl.sum(tl.where(m2, dy_s * z_hat, 0.0), axis=0)
                    gv_ir = (dy_s * ir[:, None]) * nw[None, :]
                    dot = tl.sum(tl.where(m2, gv_ir * z_hat, 0.0), axis=1) / D
                    dzp = gv_ir - z_hat * dot[:, None]
                    tl.store(dz_pre_ptr + rows[:, None] * stride_dzp + cols[None, :], dzp.to(dz_pre_ptr.dtype.element_ty), mask=m2)
                else:
                    # Match PyTorch autograd of z = z_pre * scale (moe_layers.py:252):
                    # z_exp = z (in z_pre.dtype), z_router = z.float() -> fan-out sums in z_pre.dtype before * scale!
                    out_ty = dz_pre_ptr.dtype.element_ty
                    dy = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                    if HAS_DZ_BF16:
                        dy += tl.load(dz_bf16_ptr + rows[:, None] * stride_dzb + cols[None, :], mask=m2, other=0.0).to(out_ty).to(tl.float32)
                    if HAS_DZ_ROUTER:
                        if DZR_IS_GT:
                            dzr_v = tl.load(dz_router_ptr + (g_id[None, :] * T64 + rows[:, None]) * dsub64 + c_sub[None, :], mask=m2, other=0.0)
                        else:
                            dzr_v = tl.load(dz_router_ptr + rows[:, None] * stride_dzr + cols[None, :], mask=m2, other=0.0)
                        dy += dzr_v.to(out_ty).to(tl.float32)
                    dz_tot = dy.to(out_ty).to(tl.float32)
                    tl.store(dz_pre_ptr + rows[:, None] * stride_dzp + cols[None, :], (dz_tot * scale).to(out_ty), mask=m2)
                t0 += n_ctas * BLOCK_T
            if HAS_NORM_W and NORM_MODE == 1:
                tl.store(dw_part_ptr + cta * stride_dwp + cols, dw_acc, mask=cm)

    @triton.jit
    def _softmax_topk_lse_gt_bwd_kernel(
        logits_gt_ptr,
        flat_idx_ptr,
        gate_ptr,
        dgate_ptr,
        dlse_ptr,
        dpm_ptr,
        dlogits_gt_ptr,
        T, G, N, K,
        HAS_DGATE: tl.constexpr,
        HAS_DLSE: tl.constexpr,
        HAS_DPMEAN: tl.constexpr,
        NORM_TOPK: tl.constexpr,
        BS: tl.constexpr,
        N_PAD: tl.constexpr,
    ):
        """High-occupancy coalesced Softmax+TopK+LSE+pmean backward directly in [G, T, N] layout (0 permutes!)."""
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BS + tl.arange(0, BS).to(tl.int64)
        S = (tl.full((), 0, tl.int64) + G) * T
        T64 = tl.full((), 0, tl.int64) + T
        G64 = tl.full((), 0, tl.int64) + G
        N64 = tl.full((), 0, tl.int64) + N
        K64 = tl.full((), 0, tl.int64) + K
        rm = rows < S
        g = rows // T64
        tok = rows % T64
        s_row = tok * G64 + g
        n = tl.arange(0, N_PAD)
        nm = n < N
        m2 = rm[:, None] & nm[None, :]

        x = tl.load(logits_gt_ptr + rows[:, None] * N64 + n[None, :], mask=m2, other=-float("inf")).to(tl.float32)
        rmax = tl.where(rm, tl.max(x, axis=1), 0.0)
        ex = tl.where(m2, tl.exp(x - rmax[:, None]), 0.0)
        se = tl.sum(ex, axis=1)
        se_den = tl.where(rm, se, 1.0)
        p = tl.where(m2, ex / se_den[:, None], 0.0)

        if HAS_DGATE or HAS_DPMEAN:
            if HAS_DGATE:
                in_base = s_row * K64
                goff = (g * N64).to(tl.int32)
                r_sum = tl.zeros([BS], dtype=tl.float32)
                dg_dot = tl.zeros([BS], dtype=tl.float32)
                if NORM_TOPK:
                    for j in range(0, K):
                        fi = tl.load(flat_idx_ptr + in_base + j, mask=rm, other=0)
                        li = tl.minimum(tl.maximum(fi - goff, 0), N - 1)
                        hit = (n[None, :] == li[:, None]) & m2
                        pj = tl.sum(tl.where(hit, p, 0.0), axis=1)
                        r_sum += pj
                        gv = tl.load(gate_ptr + in_base + j, mask=rm, other=0.0).to(tl.float32)
                        dgv = tl.load(dgate_ptr + in_base + j, mask=rm, other=0.0).to(tl.float32)
                        dg_dot += tl.where((dgv == 0.0) | (gv == 0.0), 0.0, dgv * gv)
                if HAS_DPMEAN:
                    dp = tl.load(dpm_ptr + g[:, None] * N64 + n[None, :], mask=m2, other=0.0).to(tl.float32)
                else:
                    dp = tl.zeros([BS, N_PAD], dtype=tl.float32)
                above = r_sum > 1e-20
                inv_s = 1.0 / tl.maximum(r_sum, 1e-20)
                for j in range(0, K):
                    fi = tl.load(flat_idx_ptr + in_base + j, mask=rm, other=0)
                    li = tl.minimum(tl.maximum(fi - goff, 0), N - 1)
                    dgv = tl.load(dgate_ptr + in_base + j, mask=rm, other=0.0).to(tl.float32)
                    if NORM_TOPK:
                        dgr = tl.where(above, dgv - dg_dot, dgv) * inv_s
                    else:
                        dgr = dgv
                    hit = (n[None, :] == li[:, None]) & m2
                    dp += tl.where(hit, dgr[:, None], 0.0)
            else:
                dp = tl.load(dpm_ptr + g[:, None] * N64 + n[None, :], mask=m2, other=0.0).to(tl.float32)

            dot_p = tl.sum(tl.where((p != 0.0) & (dp != 0.0), p * dp, 0.0), axis=1)
            dp_adj = dp - dot_p[:, None]
            dx = tl.where(m2 & (p != 0.0) & (dp_adj != 0.0), p * dp_adj, 0.0)
        else:
            dx = tl.zeros([BS, N_PAD], dtype=tl.float32)
        if HAS_DLSE:
            dl = tl.load(dlse_ptr + s_row, mask=rm, other=0.0).to(tl.float32)
            dx = dx + tl.where(m2 & (dl[:, None] != 0.0) & (p != 0.0), dl[:, None] * p, 0.0)
        tl.store(dlogits_gt_ptr + rows[:, None] * N64 + n[None, :], dx, mask=m2)

    @triton.jit(do_not_specialize=["stride_am"])
    def _grouped_fp32_gemm_kernel(
        a_ptr, b_ptr, out_ptr,
        G, M, N, K,
        stride_ag, stride_am, stride_ak,
        stride_bg, stride_bn, stride_bk,
        stride_og, stride_om,
        ALLOW_TF32: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Explicit-precision FP32/TF32 grouped matmul (zero process-global TF32 state mutation!) for N' > 256."""
        g = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1)
        nt_n = tl.cdiv(N, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        offs_m = (pm * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pn * BN + tl.arange(0, BN)).to(tl.int64)
        mm = offs_m < M
        nm = offs_n < N
        ab = a_ptr + g * stride_ag
        bb = b_ptr + g * stride_bg
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = (k0 + tl.arange(0, BK)).to(tl.int64)
            km = kk < K
            a = tl.load(ab + offs_m[:, None] * stride_am + kk[None, :] * stride_ak, mask=mm[:, None] & km[None, :], other=0.0).to(tl.float32)
            b = tl.load(bb + offs_n[None, :] * stride_bn + kk[:, None] * stride_bk, mask=km[:, None] & nm[None, :], other=0.0).to(tl.float32)
            if ALLOW_TF32:
                acc = tl.dot(a, b, acc, input_precision="tf32")
            else:
                acc = tl.dot(a, b, acc, input_precision="ieee")
        tl.store(
            out_ptr + g * stride_og + offs_m[:, None] * stride_om + offs_n[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mm[:, None] & nm[None, :],
        )

    @triton.jit(do_not_specialize=["Bf", "Nf", "G", "N", "M"])
    def _logits_metrics_kernel(
        logits_ptr, active_ptr, part_ptr, tok_miss_ptr,
        Bf, Nf, G, N, M,
        stride_bf, stride_nf, stride_g,
        HAS_FS_MISS: tl.constexpr,
        N_PAD: tl.constexpr,
        M_PAD: tl.constexpr,
    ):
        """Coalesced 1-row/iter persistent router metrics pass (pmax, entropy, & optional GMoE-FS token_subset_miss)."""
        pid = tl.program_id(0).to(tl.int64)
        n_ctas = tl.num_programs(0).to(tl.int64)
        total_tok = (tl.full((), 0, tl.int64) + Bf) * Nf
        Nf64 = tl.full((), 0, tl.int64) + Nf
        G64 = tl.full((), 0, tl.int64) + G
        M64 = tl.full((), 0, tl.int64) + M
        cols = tl.arange(0, N_PAD)
        nm = cols < N
        m_cols = tl.arange(0, M_PAD)
        mm = m_cols < M

        pmax_acc = 0.0
        ent_acc = 0.0
        inv_g = 1.0 / G

        tok = pid
        while tok < total_tok:
            bf = tok // Nf64
            nf = tok % Nf64
            miss_g = 0
            for g in range(0, G):
                g64 = tl.full((), 0, tl.int64) + g
                base = logits_ptr + bf * stride_bf + nf * stride_nf + g64 * stride_g
                x = tl.load(base + cols, mask=nm, other=-float("inf")).to(tl.float32)
                rmax_raw = tl.max(x, axis=0)
                rmax = tl.where((rmax_raw > -float("inf")) & (rmax_raw < float("inf")), rmax_raw, 0.0)
                ex = tl.where(nm, tl.exp(x - rmax), 0.0)
                se = tl.sum(ex, axis=0)
                row_bad = (se != se) | (se <= 0.0) | (se == float("inf"))
                p = ex / tl.maximum(se, 1e-20)
                pm = tl.where(row_bad, float("nan"), tl.max(tl.where(nm, p, 0.0), axis=0))
                pmax_acc += pm
                ent_row = -tl.sum(tl.where(nm, p * tl.log(tl.maximum(p, 1e-20)), 0.0), axis=0)
                ent_acc += tl.where(row_bad, float("nan"), ent_row)
                if HAS_FS_MISS:
                    # Match PyTorch unbiased logits.argmax(dim=-1) consistently across all branches (#1635 P2)!
                    has_x_nan = (se != se) & (rmax_raw < float("inf"))
                    top1_nan = tl.min(tl.where(nm & (x != x), cols, N_PAD), axis=0)
                    top1_val = tl.min(tl.where(nm & (x == rmax_raw), cols, N_PAD), axis=0)
                    top1 = tl.minimum(tl.where(has_x_nan, top1_nan, top1_val), N - 1)
                    ae = tl.load(active_ptr + (bf * G64 + g64) * M64 + m_cols, mask=mm, other=-1)
                    in_sub = tl.sum((ae == top1).to(tl.int32), axis=0) > 0
                    miss_g += tl.where(in_sub, 0, 1)
            if HAS_FS_MISS:
                tl.store(tok_miss_ptr + tok, miss_g.to(tl.float32) * inv_g)
            tok += n_ctas

        tl.store(part_ptr + pid * 2, pmax_acc)
        tl.store(part_ptr + pid * 2 + 1, ent_acc)


@torch.no_grad()
def _compute_logits_metrics(
    logits_4d: torch.Tensor,
    *,
    B: int = 1,
    Tf: int = 1,
    N_frame: int = 0,
    active_experts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute detached ``(metrics [2] fp32 = [mean_pmax, router_entropy], token_subset_miss [B, Tf, N_frame] | None)``."""
    bf, nf, g, n = (int(logits_4d.shape[0]), int(logits_4d.shape[1]), int(logits_4d.shape[2]), int(logits_4d.shape[3]))
    dev = logits_4d.device
    has_fs = active_experts is not None
    if bf == 0 or nf == 0 or g == 0 or n == 0:
        tm = torch.empty((B, Tf, N_frame), device=dev, dtype=torch.float32) if has_fs else None
        return torch.zeros((2,), device=dev, dtype=torch.float32), tm
    if (
        _HAS_TRITON
        and logits_4d.is_cuda
        and not _is_fake_or_compiling(logits_4d)
        and torch.cuda.is_available()
        and logits_4d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and n <= 2048
    ):
        x4 = _ensure_last_contig(logits_4d)
        n_pad = max(16, _next_pow2(n))
        fm = int(active_experts.shape[-1]) if has_fs else 1
        m_pad = max(16, _next_pow2(fm))
        ae_c = _resolve_neg_conj(active_experts).to(torch.int32).contiguous() if has_fs else x4
        tok_miss = torch.empty((bf * nf,), device=dev, dtype=torch.float32) if has_fs else x4
        n_ctas = min(bf * nf, 256)
        part = torch.empty((n_ctas, 2), device=dev, dtype=torch.float32)
        nw = 16 if n_pad >= 2048 else (8 if n_pad > 512 else 4)
        with torch.cuda.device(dev):
            ck = _logits_metrics_kernel[(n_ctas,)](
                x4, ae_c, part, tok_miss,
                bf, nf, g, n, fm,
                x4.stride(0), x4.stride(1), x4.stride(2),
                HAS_FS_MISS=has_fs, N_PAD=n_pad, M_PAD=m_pad,
                num_warps=nw, num_stages=1,
            )
            _record_compiled(("logits_metrics", has_fs, n_pad, m_pad), ck, dev)
        metrics = (part.sum(dim=0) * (1.0 / float(bf * nf * g))).contiguous()
        return metrics, (tok_miss.view(B, Tf, N_frame) if has_fs else None)
    lf = logits_4d.detach().float()
    pf = torch.softmax(lf, dim=-1)
    pmax_v = pf.max(dim=-1).values.mean()
    ent_v = -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean()
    metrics = torch.stack((pmax_v, ent_v)).contiguous()
    if not has_fs:
        return metrics, None
    assert active_experts is not None
    top1 = lf.argmax(dim=-1, keepdim=True)
    ae_exp = active_experts.detach().view(bf, 1, g, int(active_experts.shape[-1])).to(top1.dtype)
    tok_miss = (~(top1 == ae_exp).any(dim=-1)).float().mean(dim=-1).reshape(B, Tf, N_frame)
    return metrics, tok_miss


def _grouped_fp32_matmul_no_grad(a: torch.Tensor, b_nt: torch.Tensor, allow_tf32: bool) -> torch.Tensor:
    a = _resolve_neg_conj(a)
    b_nt = _resolve_neg_conj(b_nt)
    g, m, k = a.shape[0], a.shape[1], a.shape[2]
    n = b_nt.shape[1]
    out_dt = torch.float64 if (a.dtype == torch.float64 or b_nt.dtype == torch.float64) else torch.float32
    if a.dtype != out_dt:
        a = a.to(out_dt)
    if b_nt.dtype != out_dt:
        b_nt = b_nt.to(out_dt)
    if (
        (isinstance(g, int) and g == 0)
        or (isinstance(m, int) and m == 0)
        or (isinstance(n, int) and n == 0)
    ):
        return torch.empty((g, m, n), device=a.device, dtype=out_dt)
    if isinstance(k, int) and k == 0:
        return torch.zeros((g, m, n), device=a.device, dtype=out_dt)
    dev = a.device
    if a.is_cuda and out_dt == torch.float32:
        if bool(allow_tf32) == bool(torch.backends.cuda.matmul.allow_tf32):
            with _cuda_device_ctx(dev, a), torch.amp.autocast("cuda", enabled=False):
                return torch.bmm(a, b_nt.transpose(1, 2))
        if (
            _HAS_TRITON
            and not _is_fake_or_compiling(a)
            and torch.cuda.is_available()
            and isinstance(g, int)
            and isinstance(m, int)
            and isinstance(n, int)
            and isinstance(k, int)
        ):
            bm, bn, bk = (32, 64, 32) if allow_tf32 else (32, 64, 16)
            out = torch.empty((g, m, n), device=dev, dtype=torch.float32)
            # st=1 (+ 8 warps for IEEE transA) eliminates spills on both aligned & unaligned transA + contigB (#1636 #4b)!
            st = 1 if (not allow_tf32 or a.stride(1) == 1) else 2
            nw_g = 8 if (not allow_tf32 and a.stride(1) == 1) else 4
            n_max = 65535 * bn
            with torch.cuda.device(dev):
                for g0 in range(0, g, _INT32_MAX):
                    g_cur = min(g - g0, _INT32_MAX)
                    for n0 in range(0, n, n_max):
                        n_cur = min(n - n0, n_max)
                        nt_n = _cdiv(n_cur, bn)
                        m_max = max(1, 65535 // max(nt_n, 1)) * bm
                        for m0 in range(0, m, m_max):
                            m_cur = min(m - m0, m_max)
                            n_tiles = _cdiv(m_cur, bm) * nt_n
                            a_sl = a[g0 : g0 + g_cur, m0 : m0 + m_cur, :]
                            b_sl = b_nt[g0 : g0 + g_cur, n0 : n0 + n_cur, :]
                            o_sl = out[g0 : g0 + g_cur, m0 : m0 + m_cur, n0 : n0 + n_cur]
                            ck = _grouped_fp32_gemm_kernel[(g_cur, n_tiles)](
                                a_sl, b_sl, o_sl, g_cur, m_cur, n_cur, k,
                                a_sl.stride(0), a_sl.stride(1), a_sl.stride(2),
                                b_sl.stride(0), b_sl.stride(1), b_sl.stride(2),
                                o_sl.stride(0), o_sl.stride(1),
                                ALLOW_TF32=bool(allow_tf32), BM=bm, BN=bn, BK=bk, num_warps=nw_g, num_stages=st,
                            )
                            _record_compiled(("grouped_fp32_gemm", bool(allow_tf32), bm, bn, bk), ck, dev)
            return out
    dev_type = dev.type
    if dev_type in ("cuda", "cpu"):
        with _cuda_device_ctx(dev, a), torch.amp.autocast(dev_type, enabled=False):
            return torch.bmm(a, b_nt.transpose(1, 2))
    return torch.bmm(a, b_nt.transpose(1, 2))


def _validate_grouped_matmul_args(a: torch.Tensor, b_nt: torch.Tensor):
    if a.ndim != 3 or b_nt.ndim != 3:
        raise ValueError(f"grouped_router_matmul expects 3D tensors, got {tuple(a.shape)} and {tuple(b_nt.shape)}")
    if a.dtype not in _SUPPORTED_FLOATS or b_nt.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"grouped_router_matmul expects supported float dtypes, got a={a.dtype}, b_nt={b_nt.dtype}")
    if a.device != b_nt.device:
        raise ValueError(f"device mismatch: a={a.device} vs b_nt={b_nt.device}")
    if a.shape[0] != b_nt.shape[0] or a.shape[2] != b_nt.shape[2]:
        raise ValueError(f"shape mismatch: a={tuple(a.shape)} vs b_nt={tuple(b_nt.shape)}")
    out_dt = torch.float64 if (a.dtype == torch.float64 or b_nt.dtype == torch.float64) else torch.float32
    return a.shape[0], a.shape[1], b_nt.shape[1], out_dt


def _validate_grouped_matmul_bwd_args(dout: torch.Tensor, a: torch.Tensor, b_nt: torch.Tensor):
    g, m, n, out_dt = _validate_grouped_matmul_args(a, b_nt)
    if dout.ndim != 3:
        raise ValueError(f"grouped_router_matmul_bwd expects 3D dout, got {tuple(dout.shape)}")
    if dout.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"grouped_router_matmul_bwd expects supported float dout, got {dout.dtype}")
    if dout.device != a.device:
        raise ValueError(f"device mismatch: dout={dout.device} vs a={a.device}")
    if dout.shape[0] != g or dout.shape[1] != m or dout.shape[2] != n:
        raise ValueError(f"dout shape {tuple(dout.shape)} != expected ({g}, {m}, {n})")
    return g, m, n, out_dt


@torch.library.custom_op(f"{NS}::grouped_router_matmul_fwd", mutates_args=())
def _grouped_router_matmul_fwd_op(a: torch.Tensor, b_nt: torch.Tensor, allow_tf32: bool) -> torch.Tensor:
    _validate_grouped_matmul_args(a, b_nt)
    return _grouped_fp32_matmul_no_grad(a, b_nt, bool(allow_tf32)).contiguous()


@_grouped_router_matmul_fwd_op.register_fake
def _(a, b_nt, allow_tf32):
    g, m, n, out_dt = _validate_grouped_matmul_args(a, b_nt)
    return torch.empty((g, m, n), device=a.device, dtype=out_dt)


@torch.library.custom_op(f"{NS}::grouped_router_matmul_bwd", mutates_args=())
def _grouped_router_matmul_bwd_op(
    dout: torch.Tensor,
    a: torch.Tensor,
    b_nt: torch.Tensor,
    allow_tf32: bool,
    need_da: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_grouped_matmul_bwd_args(dout, a, b_nt)
    dev_type = a.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    has_f64 = dout.dtype == torch.float64 or a.dtype == torch.float64 or b_nt.dtype == torch.float64
    dout_w = dout.to(torch.float64) if (has_f64 and dout.dtype != torch.float64) else dout
    a_w = a.to(torch.float64) if (has_f64 and a.dtype != torch.float64) else a
    b_w = b_nt.to(torch.float64) if (has_f64 and b_nt.dtype != torch.float64) else b_nt
    tf32_use = False if has_f64 else bool(allow_tf32)
    with ac_off:
        da = (
            _grouped_fp32_matmul_no_grad(dout_w, b_w.transpose(1, 2), tf32_use).to(a.dtype).contiguous()
            if need_da
            else torch.empty((0,), device=a.device, dtype=a.dtype)
        )
        db = (
            _grouped_fp32_matmul_no_grad(dout_w.transpose(1, 2), a_w.transpose(1, 2), tf32_use).to(b_nt.dtype).contiguous()
            if need_db
            else torch.empty((0,), device=b_nt.device, dtype=b_nt.dtype)
        )
    return da, db


@_grouped_router_matmul_bwd_op.register_fake
def _(dout, a, b_nt, allow_tf32, need_da, need_db):
    _validate_grouped_matmul_bwd_args(dout, a, b_nt)
    da = torch.empty(a.shape, device=a.device, dtype=a.dtype) if need_da else torch.empty((0,), device=a.device, dtype=a.dtype)
    db = torch.empty(b_nt.shape, device=b_nt.device, dtype=b_nt.dtype) if need_db else torch.empty((0,), device=b_nt.device, dtype=b_nt.dtype)
    return da, db


def _gmm_bwd_setup_ctx(ctx, inputs, output):
    dout, a, b_nt, allow_tf32, need_da, need_db = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(dout, a, b_nt)
    ctx.allow_tf32 = bool(allow_tf32)
    ctx.need_da = bool(need_da)
    ctx.need_db = bool(need_db)


def _gmm_bwd_bwd(ctx, d_da, d_db):
    dout, a, b_nt = ctx.saved_tensors
    has_dda = ctx.need_da and d_da is not None
    has_ddb = ctx.need_db and d_db is not None
    if not (has_dda or has_ddb):
        return None, None, None, None, None, None
    want_ddout = bool(ctx.needs_input_grad[0])
    want_da = bool(ctx.needs_input_grad[1])
    want_db = bool(ctx.needs_input_grad[2])
    if not (want_ddout or want_da or want_db):
        return None, None, None, None, None, None
    has_f64 = (
        dout.dtype == torch.float64
        or a.dtype == torch.float64
        or b_nt.dtype == torch.float64
        or (has_dda and d_da.dtype == torch.float64)
        or (has_ddb and d_db.dtype == torch.float64)
    )
    wdt = torch.float64 if has_f64 else torch.float32
    tf32_use = False if has_f64 else ctx.allow_tf32
    dev_type = a.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with ac_off:
        dout_w = dout.to(wdt)
        a_w = a.to(wdt)
        b_w = b_nt.to(wdt)
        ddout = None
        if want_ddout:
            if has_dda:
                ddout = _grouped_fp32_matmul(d_da.to(wdt), b_w, tf32_use)
            if has_ddb:
                term = _grouped_fp32_matmul(a_w, d_db.to(wdt), tf32_use)
                ddout = term if ddout is None else (ddout + term)
            if ddout is None:
                ddout = torch.zeros_like(dout)
            else:
                ddout = ddout.to(dout.dtype).contiguous()
        da_out = None
        if want_da:
            if has_ddb:
                da_out = _grouped_fp32_matmul(dout_w, d_db.to(wdt).transpose(1, 2), tf32_use).to(a.dtype).contiguous()
            else:
                da_out = torch.zeros_like(a)
        db_out = None
        if want_db:
            if has_dda:
                db_out = _grouped_fp32_matmul(dout_w.transpose(1, 2), d_da.to(wdt).transpose(1, 2), tf32_use).to(b_nt.dtype).contiguous()
            else:
                db_out = torch.zeros_like(b_nt)
    return ddout, da_out, db_out, None, None, None


_grouped_router_matmul_bwd_op.register_autograd(_gmm_bwd_bwd, setup_context=_gmm_bwd_setup_ctx)


def _gmm_setup_ctx(ctx, inputs, output):
    a, b_nt, allow_tf32 = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(a, b_nt)
    ctx.allow_tf32 = bool(allow_tf32)


def _gmm_bwd(ctx, dout):
    if dout is None:
        return None, None, None
    a, b_nt = ctx.saved_tensors
    need_da = bool(ctx.needs_input_grad[0])
    need_db = bool(ctx.needs_input_grad[1])
    if not (need_da or need_db):
        return None, None, None
    da, db = _grouped_router_matmul_bwd_op(dout, a, b_nt, ctx.allow_tf32, need_da, need_db)
    return (da if need_da else None), (db if need_db else None), None


_grouped_router_matmul_fwd_op.register_autograd(_gmm_bwd, setup_context=_gmm_setup_ctx)


def _grouped_fp32_matmul(a: torch.Tensor, b_nt: torch.Tensor, allow_tf32: bool) -> torch.Tensor:
    """Compute ``out[g] = a[g] @ b_nt[g]^T`` strictly in FP32/FP64 with per-call TF32/IEEE control
    (ZERO global allow_tf32 mutation, compiled-AMP backward-safe, grid.y > 65535 chunked!)."""
    if torch.compiler.is_compiling() or (torch.is_grad_enabled() and (a.requires_grad or b_nt.requires_grad)):
        return _grouped_router_matmul_fwd_op(a, b_nt, bool(allow_tf32))
    return _grouped_fp32_matmul_no_grad(a, b_nt, bool(allow_tf32))


# =============================================================================
# Reference & Large-N' (N' <= 2048) Paths (Zero Global TF32 Mutation!)
# =============================================================================


def _finite_zero_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Smooth ``a * b`` when operands are finite, avoiding ``0 * Inf -> NaN`` when an operand is non-finite."""
    a_safe = torch.where(torch.isfinite(a), a, torch.where(b == 0.0, torch.zeros_like(a), a))
    b_safe = torch.where(torch.isfinite(b), b, torch.where(a == 0.0, torch.zeros_like(b), b))
    return a_safe * b_safe


def _ref_rmsnorm_grouped_router_fwd(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    scale: float,
    eps: float,
    norm_mode: int,
    k: int,
    norm_topk: bool,
    with_stats: bool,
    allow_tf32: bool,
    with_metrics: bool = False,
):
    t_sym, d, g, n, d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    t = int(t_sym)
    dev = z_pre.device
    fdt = _work_fdt(z_pre, router_w, norm_w if has_norm_w else None, route_bias if has_bias else None)
    s = t * g
    if t == 0:
        sn = n if with_stats else 0
        msz = 2 if with_metrics else 0
        ir_shape = (0, g) if norm_mode == NORM_PER_GROUP else (0,)
        return (
            torch.empty((0, d), device=dev, dtype=z_pre.dtype),
            torch.empty((0, k), device=dev, dtype=torch.int32),
            torch.empty((0, k), device=dev, dtype=fdt),
            torch.empty((0,), device=dev, dtype=fdt),
            torch.zeros((g, sn), device=dev, dtype=fdt),
            torch.zeros((g, sn), device=dev, dtype=torch.int64),
            torch.empty(ir_shape, device=dev, dtype=fdt),
            torch.zeros((msz,), device=dev, dtype=torch.float32),
        )
    zf = z_pre.to(fdt)
    if norm_mode == NORM_GLOBAL:
        inv_rms = torch.rsqrt(zf.pow(2).mean(dim=-1) + eps)
        zt = _finite_zero_mul(zf, inv_rms.unsqueeze(-1))
        if has_norm_w:
            zt = _finite_zero_mul(zt, norm_w.to(fdt).unsqueeze(0))
        zt = zt * float(scale)
        z_out = zt.clone() if zt.dtype == z_pre.dtype else zt.to(z_pre.dtype)
    elif norm_mode == NORM_PER_GROUP:
        zv = zf.view(t, g, d_sub)
        inv_rms = torch.rsqrt(zv.pow(2).mean(dim=-1) + eps)
        zt = _finite_zero_mul(zv, inv_rms.unsqueeze(-1)).reshape(t, d)
        if has_norm_w:
            zt = _finite_zero_mul(zt, norm_w.to(fdt).unsqueeze(0))
        zt = zt * float(scale)
        z_out = zt.clone() if zt.dtype == z_pre.dtype else zt.to(z_pre.dtype)
    else:
        inv_rms = torch.ones((t,), device=dev, dtype=fdt)
        if z_pre.dtype in (torch.bfloat16, torch.float16):
            # Match moe_layers.py:252: z = z_pre * scale runs in BF16/FP16 BEFORE .float()!
            z_scaled = z_pre * float(scale)
            z_out = z_scaled.contiguous()
            zt = z_scaled.to(fdt)
        else:
            zt = zf * float(scale)
            z_out = zt.clone() if zt.dtype == z_pre.dtype else zt.to(z_pre.dtype)

    zt_g = zt.view(t, g, d_sub).permute(1, 0, 2)  # [G, T, d_sub]
    rw_f = router_w.to(fdt)
    logits = _grouped_fp32_matmul(zt_g, rw_f, allow_tf32=allow_tf32).permute(1, 0, 2).contiguous()  # [T, G, N]

    # For large-N' CUDA (256 < N' <= 2048, e.g. 3.85B N'=1024), delegate softmax+topk+stats to peer fused_router_sort!
    if z_pre.is_cuda and not _is_fake_or_compiling(z_pre) and torch.cuda.is_available() and fdt == torch.float32 and n <= 2048:
        try:
            fused_grouped_topk_route = _import_moe_bench_submodule("kernels.fused_router_sort").fused_grouped_topk_route

            with torch.cuda.device(dev):
                rr = fused_grouped_topk_route(
                    logits, k, bias=(route_bias if has_bias else None),
                    norm_topk=norm_topk, with_stats=with_stats, compute_sort=False,
                )
                pmean = rr["probs_mean"] if with_stats else torch.empty((g, 0), device=dev, dtype=fdt)
                counts = rr["counts"].to(torch.int64) if with_stats else torch.empty((g, 0), device=dev, dtype=torch.int64)
                metrics = (
                    _compute_logits_metrics(logits.detach().view(1, t, g, n))[0]
                    if with_metrics
                    else torch.empty((0,), device=dev, dtype=torch.float32)
                )
            return z_out.contiguous(), rr["flat_idx"], rr["gate"], rr["lse"], pmean, counts, inv_rms.contiguous(), metrics
        except Exception:
            pass

    lse = torch.logsumexp(logits, dim=-1).reshape(s)
    probs = torch.softmax(logits, dim=-1)
    sel = probs + route_bias.to(fdt).unsqueeze(0) if has_bias else probs
    loc_idx = _stable_topk_idx(sel, k)
    gate = probs.gather(-1, loc_idx)
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    goff = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
    flat_idx = (loc_idx + goff).to(torch.int32).reshape(s, k).contiguous()
    gate = gate.reshape(s, k).contiguous()
    if with_stats:
        pmean = probs.mean(dim=0).contiguous()
        flat_l = flat_idx.reshape(-1).long()
        counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(
            0, flat_l, torch.ones_like(flat_l)
        ).view(g, n).contiguous()
    else:
        pmean = torch.empty((g, 0), device=dev, dtype=fdt)
        counts = torch.empty((g, 0), device=dev, dtype=torch.int64)
    if with_metrics:
        with torch.no_grad():
            pf = probs.detach().float()
            metrics = torch.stack(
                (pf.max(dim=-1).values.mean(), -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean())
            ).contiguous()
    else:
        metrics = torch.empty((0,), device=dev, dtype=torch.float32)
    return z_out.contiguous(), flat_idx, gate, lse.contiguous(), pmean, counts, inv_rms.contiguous(), metrics


def _ref_rmsnorm_grouped_router_bwd(
    dz_bf16: torch.Tensor,
    has_dz_bf16: bool,
    dgate: torch.Tensor,
    has_dgate: bool,
    dlse: torch.Tensor,
    has_dlse: bool,
    d_pmean: torch.Tensor,
    has_dpmean: bool,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    flat_idx: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    norm_mode: int,
    norm_topk: bool,
    allow_tf32: bool,
    *,
    out_of_place: bool = False,
):
    t, d = int(z_pre.shape[0]), int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    dev = z_pre.device
    fdt = _work_fdt(
        z_pre,
        router_w,
        norm_w if has_norm_w else None,
        gate,
        inv_rms,
        dz_bf16 if has_dz_bf16 else None,
        dgate if has_dgate else None,
        dlse if has_dlse else None,
        d_pmean if has_dpmean else None,
    )
    if t == 0:
        dnw = (
            torch.zeros(norm_w.shape, device=dev, dtype=norm_w.dtype)
            if has_norm_w
            else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        return (
            torch.zeros(z_pre.shape, device=dev, dtype=z_pre.dtype),
            dnw,
            torch.zeros(router_w.shape, device=dev, dtype=router_w.dtype),
        )

    zf = z_pre.to(fdt)
    nw_f = norm_w.to(fdt) if (has_norm_w and norm_mode != NORM_NONE) else None
    if norm_mode == NORM_GLOBAL:
        ir_u = inv_rms.to(fdt).unsqueeze(-1)
        z_hat = (zf * ir_u) if out_of_place else torch.where(zf == 0.0, torch.zeros_like(zf), zf * ir_u)
        if nw_f is not None:
            nw_u = nw_f.unsqueeze(0)
            zh_nw = (z_hat * nw_u) if out_of_place else torch.where((z_hat == 0.0) | (nw_u == 0.0), torch.zeros_like(z_hat), z_hat * nw_u)
        else:
            zh_nw = z_hat
        zt = zh_nw * float(scale)
    elif norm_mode == NORM_PER_GROUP:
        zv = zf.view(t, g, d_sub)
        ir_u = inv_rms.to(fdt).unsqueeze(-1)
        z_hat = ((zv * ir_u) if out_of_place else torch.where(zv == 0.0, torch.zeros_like(zv), zv * ir_u)).reshape(t, d)
        if nw_f is not None:
            nw_u = nw_f.unsqueeze(0)
            zh_nw = (z_hat * nw_u) if out_of_place else torch.where((z_hat == 0.0) | (nw_u == 0.0), torch.zeros_like(z_hat), z_hat * nw_u)
        else:
            zh_nw = z_hat
        zt = zh_nw * float(scale)
    else:
        z_hat = zf
        zt = (z_pre * float(scale)).to(fdt) if z_pre.dtype in (torch.bfloat16, torch.float16) else (zf * float(scale))

    zt_gt = zt.view(t, g, d_sub).permute(1, 0, 2)
    rw_f = router_w.to(fdt)

    has_router_grad = has_dgate or has_dlse or has_dpmean
    if has_router_grad:
        logits = _grouped_fp32_matmul(zt_gt, rw_f, allow_tf32=allow_tf32).permute(1, 0, 2)
        if has_dgate or has_dpmean:
            p = torch.softmax(logits, dim=-1)
            dp = torch.zeros_like(p)
            if has_dpmean:
                dp = dp + (d_pmean.to(fdt) / float(t)).unsqueeze(0)
            if has_dgate:
                k = int(flat_idx.shape[1])
                goff = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, g, 1)
                loc_idx = (flat_idx.view(t, g, k).long() - goff).clamp(0, n - 1)
                dg = dgate.to(fdt).view(t, g, k)
                if norm_topk:
                    raw_g = p.gather(-1, loc_idx)
                    raw_sum = raw_g.sum(dim=-1, keepdim=True)
                    above = raw_sum > 1e-20
                    inv_s = 1.0 / raw_sum.clamp_min(1e-20)
                    gv_ref = gate.to(fdt).view(t, g, k)
                    if out_of_place:
                        dg_dot_g = (dg * gv_ref).sum(dim=-1, keepdim=True)
                        dg_num = torch.where(above, dg - dg_dot_g, dg)
                        dg_raw = dg_num * inv_s
                    else:
                        dg_dot_g = torch.where((dg == 0.0) | (gv_ref == 0.0), torch.zeros_like(dg), dg * gv_ref).sum(dim=-1, keepdim=True)
                        dg_num = torch.where(above, dg - dg_dot_g, dg)
                        dg_raw = torch.where(dg_num == 0.0, torch.zeros_like(dg_num), dg_num * inv_s)
                else:
                    dg_raw = dg
                if out_of_place:
                    dp = dp.scatter_add(-1, loc_idx, dg_raw)
                else:
                    dp.scatter_add_(-1, loc_idx, dg_raw)
            if out_of_place:
                dot_p = (p * dp).sum(dim=-1, keepdim=True)
                dlogits = p * (dp - dot_p)
            else:
                p_dp = torch.where((dp == 0.0) | (p == 0.0), torch.zeros_like(p), p * dp)
                dot_p = p_dp.sum(dim=-1, keepdim=True)
                dlogits = torch.where(
                    (p == 0.0) | ((dp == 0.0) & (dot_p == 0.0)),
                    torch.zeros_like(p),
                    p * (dp - dot_p),
                )
        else:
            dlogits = torch.zeros_like(logits)
        if has_dlse:
            lse_b = torch.logsumexp(logits, dim=-1, keepdim=True)
            p_lse = torch.exp(logits - lse_b)
            dl_v = dlse.to(fdt).view(t, g, 1)
            dl_term = (dl_v * p_lse) if out_of_place else torch.where((dl_v == 0.0) | (p_lse == 0.0), torch.zeros_like(p_lse), dl_v * p_lse)
            dlogits = dlogits + dl_term
        dlogits_gt = dlogits.permute(1, 0, 2)  # [G, T, N]
        dz_router = _grouped_fp32_matmul(dlogits_gt, rw_f.transpose(1, 2), allow_tf32=allow_tf32).permute(1, 0, 2).reshape(t, d)
        d_router_w = _grouped_fp32_matmul(dlogits_gt.transpose(1, 2), zt_gt.transpose(1, 2), allow_tf32=allow_tf32).to(router_w.dtype)
    else:
        dz_router = None
        d_router_w = torch.zeros(router_w.shape, device=dev, dtype=router_w.dtype)

    if norm_mode == NORM_NONE and z_pre.dtype in (torch.bfloat16, torch.float16):
        # Match PyTorch autograd of z = z_pre * scale in moe_layers.py:252 (#1635 P1 #3a)!
        d_norm_w = (
            torch.zeros(norm_w.shape, device=dev, dtype=norm_w.dtype)
            if has_norm_w
            else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        dz_z = torch.zeros((t, d), device=dev, dtype=z_pre.dtype)
        if has_dz_bf16:
            dz_z = dz_z + dz_bf16.to(z_pre.dtype)
        if dz_router is not None:
            dz_z = dz_z + dz_router.to(z_pre.dtype)
        dz_pre = (dz_z * float(scale)).to(z_pre.dtype)
        return dz_pre.contiguous(), d_norm_w.contiguous(), d_router_w.contiguous()

    dy = torch.zeros((t, d), device=dev, dtype=fdt)
    if has_dz_bf16:
        dy = dy + dz_bf16.to(fdt)
    if dz_router is not None:
        dy = dy + dz_router
    dy_s = dy * float(scale)

    if norm_mode == NORM_GLOBAL:
        if out_of_place:
            d_norm_w = (
                (dy_s * z_hat).sum(dim=0).to(norm_w.dtype)
                if has_norm_w
                else torch.empty((0,), device=dev, dtype=norm_w.dtype)
            )
            gv = dy_s * nw_f.unsqueeze(0) if nw_f is not None else dy_s
            dot = (gv * z_hat).mean(dim=-1, keepdim=True)
            dz_pre = (inv_rms.to(fdt).unsqueeze(-1) * (gv - z_hat * dot)).to(z_pre.dtype)
        else:
            dy_zh = torch.where((dy_s == 0.0) | (z_hat == 0.0), torch.zeros_like(dy_s), dy_s * z_hat)
            d_norm_w = (
                dy_zh.sum(dim=0).to(norm_w.dtype)
                if has_norm_w
                else torch.empty((0,), device=dev, dtype=norm_w.dtype)
            )
            if nw_f is not None:
                nw_u = nw_f.unsqueeze(0)
                gv = torch.where((dy_s == 0.0) | (nw_u == 0.0), torch.zeros_like(dy_s), dy_s * nw_u)
            else:
                gv = dy_s
            gv_zh = torch.where((gv == 0.0) | (z_hat == 0.0), torch.zeros_like(gv), gv * z_hat)
            dot = gv_zh.mean(dim=-1, keepdim=True)
            zh_dot = torch.where((z_hat == 0.0) | (dot == 0.0), torch.zeros_like(z_hat), z_hat * dot)
            gv_sub = gv - zh_dot
            ir_u = inv_rms.to(fdt).unsqueeze(-1)
            dz_pre = torch.where((ir_u == 0.0) | (gv_sub == 0.0), torch.zeros_like(gv_sub), ir_u * gv_sub).to(z_pre.dtype)
    elif norm_mode == NORM_PER_GROUP:
        if out_of_place:
            d_norm_w = (
                (dy_s * z_hat).sum(dim=0).to(norm_w.dtype)
                if has_norm_w
                else torch.empty((0,), device=dev, dtype=norm_w.dtype)
            )
            gv = (dy_s * nw_f.unsqueeze(0) if nw_f is not None else dy_s).view(t, g, d_sub)
            zh_g = z_hat.view(t, g, d_sub)
            dot = (gv * zh_g).mean(dim=-1, keepdim=True)
            dz_pre = (inv_rms.to(fdt).unsqueeze(-1) * (gv - zh_g * dot)).reshape(t, d).to(z_pre.dtype)
        else:
            dy_zh = torch.where((dy_s == 0.0) | (z_hat == 0.0), torch.zeros_like(dy_s), dy_s * z_hat)
            d_norm_w = (
                dy_zh.sum(dim=0).to(norm_w.dtype)
                if has_norm_w
                else torch.empty((0,), device=dev, dtype=norm_w.dtype)
            )
            if nw_f is not None:
                nw_u = nw_f.unsqueeze(0)
                gv_flat = torch.where((dy_s == 0.0) | (nw_u == 0.0), torch.zeros_like(dy_s), dy_s * nw_u)
            else:
                gv_flat = dy_s
            gv = gv_flat.view(t, g, d_sub)
            zh_g = z_hat.view(t, g, d_sub)
            gv_zh = torch.where((gv == 0.0) | (zh_g == 0.0), torch.zeros_like(gv), gv * zh_g)
            dot = gv_zh.mean(dim=-1, keepdim=True)
            zh_dot = torch.where((zh_g == 0.0) | (dot == 0.0), torch.zeros_like(zh_g), zh_g * dot)
            gv_sub = gv - zh_dot
            ir_u = inv_rms.to(fdt).unsqueeze(-1)
            dz_pre = torch.where((ir_u == 0.0) | (gv_sub == 0.0), torch.zeros_like(gv_sub), ir_u * gv_sub).reshape(t, d).to(z_pre.dtype)
    else:
        d_norm_w = (
            torch.zeros(norm_w.shape, device=dev, dtype=norm_w.dtype)
            if has_norm_w
            else torch.empty((0,), device=dev, dtype=norm_w.dtype)
        )
        dz_pre = dy_s.to(z_pre.dtype)

    return dz_pre.contiguous(), d_norm_w.contiguous(), d_router_w.contiguous()


# =============================================================================
# Custom Ops + Autograd + AutocastCUDA
# =============================================================================


def _can_use_fused_triton(
    z_pre: torch.Tensor,
    router_w: torch.Tensor,
    d: int,
    n: int,
    d_sub: int,
    *,
    norm_w: torch.Tensor | None = None,
    has_norm_w: bool = False,
    route_bias: torch.Tensor | None = None,
    has_bias: bool = False,
    extra_f64: tuple[torch.Tensor | None, ...] = (),
) -> bool:
    if _work_fdt(
        z_pre,
        router_w,
        norm_w if has_norm_w else None,
        route_bias if has_bias else None,
        *extra_f64,
    ) == torch.float64:
        return False
    return bool(
        _HAS_TRITON
        and z_pre.is_cuda
        and not _is_fake_or_compiling(z_pre)
        and torch.cuda.is_available()
        and z_pre.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and router_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= n <= MAX_FUSED_ROUTER_N
        and 16 <= d_sub <= MAX_FUSED_ROUTER_DSUB
        and (d_sub % 16 == 0)
        and (d % 16 == 0)
        and d <= 2048
    )


def _router_fwd_tile_cfg(
    n_pad: int,
    allow_tf32: bool = True,
    z_dtype: torch.dtype = torch.bfloat16,
    norm_mode: int = NORM_GLOBAL,
    *,
    with_stats: bool = True,
    has_bias: bool = True,
    norm_topk: bool = True,
) -> tuple[int, int, int, int]:
    """Return (BT, BK, num_warps, num_stages) guaranteed 0/0 B spills & SMEM <= 99 KiB across all 2,880 sm_103a specs (#1730 #1)."""
    _ = norm_mode
    if n_pad <= 16:
        if not allow_tf32 and not has_bias and not with_stats:
            return 16, 16, 8, 1
        return 16, (32 if allow_tf32 else 16), 4, 1
    if n_pad <= 32:
        if allow_tf32:
            if not norm_topk and with_stats:
                return 16, 32, 8, 1
            return (16, 32, 16, 2) if with_stats else (16, 32, 4, 1)
        if with_stats:
            return 16, 16, (16 if (not has_bias or not norm_topk) else 8), 1
        return 16, 16, 4, 1
    if n_pad <= 64:
        if not allow_tf32 and not norm_topk and has_bias and with_stats:
            return 16, 32, 8, 1
        if allow_tf32 and not norm_topk and z_dtype == torch.float32:
            return 16, 16, 8, 1
        return 16, (32 if allow_tf32 else 16), 8, 1
    if n_pad <= 128:
        if allow_tf32:
            if not norm_topk or z_dtype == torch.float32:
                return 16, 16, 8, 1
            return 16, 32, 4, 1
        if not norm_topk and with_stats:
            return 16, 32, 8, 1
        return 16, 16, 8, 1
    if allow_tf32:
        return 16, 32, (8 if norm_topk else 16), 1
    return 16, 16, 4, 1


def _router_bwd_tile_cfg(
    n_pad: int,
    allow_tf32: bool = True,
    z_dtype: torch.dtype = torch.bfloat16,
    norm_mode: int = NORM_GLOBAL,
    *,
    norm_topk: bool = True,
) -> tuple[int, int, int, int]:
    """Return (BT, BK, num_warps, num_stages) guaranteed 0/0 B spills under both -O3 & optLevel=2 (#1637 #1)."""
    if n_pad <= 16:
        if allow_tf32:
            return (16, 16, 4, 1) if norm_topk else (16, 16, 8, 2)
        return 16, 16, (8 if (norm_mode == NORM_PER_GROUP or norm_topk) else 4), 1
    if n_pad <= 32:
        if not allow_tf32 and norm_topk:
            return 32, 16, 8, 1
        if allow_tf32 or (z_dtype == torch.float32 and norm_mode == NORM_NONE and not norm_topk):
            return 16, 16, 4, 1
        return 16, 16, 4, 2
    if n_pad <= 64:
        if not allow_tf32 and norm_mode == NORM_NONE and not norm_topk:
            return 16, 16, 16, 1
        if allow_tf32:
            return 16, 16, 8, 1
        return 16, 16, 4, 1
    if n_pad <= 128:
        return (16, 16, 16, 1) if allow_tf32 else (32, 16, 8, 1)
    if allow_tf32 and norm_mode == NORM_NONE and norm_topk:
        return 16, 16, 8, 2
    return 16, 16, 8, 1


@torch.library.custom_op(f"{NS}::fused_rmsnorm_grouped_router_fwd", mutates_args=())
def _fused_rmsnorm_grouped_router_fwd_op(
    z_pre: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    route_bias: torch.Tensor,
    has_bias: bool,
    scale: float,
    eps: float,
    norm_mode: int,
    k: int,
    norm_topk: bool,
    with_stats: bool,
    allow_tf32: bool,
    with_metrics: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_sym, d, g, n, d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    t = int(t_sym)
    if (
        t == 0
        or not math.isfinite(float(scale))
        or (norm_mode != NORM_NONE and not (float(eps) > 0.0 and math.isfinite(float(eps))))
        or not _can_use_fused_triton(
            z_pre, router_w, d, n, d_sub, norm_w=norm_w, has_norm_w=has_norm_w, route_bias=route_bias, has_bias=has_bias,
        )
    ):
        return _ref_rmsnorm_grouped_router_fwd(
            z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias,
            scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32, with_metrics,
        )

    dev = z_pre.device
    with torch.cuda.device(dev):
        # Zero-copy for 16B-aligned strided horizontal slices (z_pre.stride(1) == 1)!
        zp = _ensure_last_contig_16b(z_pre)
        nw = _resolve_neg_conj(norm_w).float().contiguous() if has_norm_w else zp
        rw = _resolve_neg_conj(router_w).float().contiguous()
        rb = _resolve_neg_conj(route_bias).float().contiguous() if has_bias else rw
        s = t * g
        use_fast_bmm = t > 128

        # 1. Single-pass zero-copy RMSNorm·√G -> z_out (input dtype) + inv_rms (FP32) + optional zt_g [G, T, d_sub] (FP32)
        z_out = torch.empty((t, d), device=dev, dtype=zp.dtype)
        inv_rms = torch.empty((t, g) if norm_mode == NORM_PER_GROUP else (t,), device=dev, dtype=torch.float32)
        zt_g = torch.empty((g, t, d_sub), device=dev, dtype=torch.float32) if use_fast_bmm else inv_rms
        bd_norm = _next_pow2(max(d_sub if norm_mode == NORM_PER_GROUP else d, 32))
        bt_norm = 1 if bd_norm >= 2048 else (2 if bd_norm >= 1024 else 4)
        nw_norm = 8 if bd_norm >= 1024 else 4
        grid_norm = (_cdiv(t, bt_norm) * g,) if norm_mode == NORM_PER_GROUP else (_cdiv(t, bt_norm),)
        ck_n = _rmsnorm_scale_bf16_kernel[grid_norm](
            zp, nw, z_out, inv_rms, zt_g,
            t, d, g, d_sub, float(scale), float(eps),
            zp.stride(0), z_out.stride(0),
            HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
            NORM_MODE=int(norm_mode),
            WRITE_ZOUT=True,
            WRITE_ZTG=bool(use_fast_bmm),
            BLOCK_T=bt_norm,
            BLOCK_D=bd_norm,
            num_warps=nw_norm,
        )
        _record_compiled(("rmsnorm_scale_bf16", zp.dtype, norm_mode, bool(has_norm_w), True, bool(use_fast_bmm), bt_norm, bd_norm), ck_n, dev)

        if use_fast_bmm:
            # High-T training/prefill: cuBLASLt tcgen05 batched GEMM (40 us!) + zero-copy fused_router_sort._launch_router_fwd
            _launch_router_fwd = _import_moe_bench_submodule("kernels.fused_router_sort")._launch_router_fwd

            logits_gt = _grouped_fp32_matmul(zt_g, rw, allow_tf32=bool(allow_tf32))
            l3_view = logits_gt.permute(1, 0, 2)
            flat_idx, gate, lse, pmean, counts = _launch_router_fwd(
                l3_view, rb, bool(has_bias), k,
                softmax=True, norm_topk=bool(norm_topk), with_stats=bool(with_stats),
                store_gate=True, flat_ids=True,
            )
            metrics = (
                _compute_logits_metrics(l3_view.detach().unsqueeze(0))[0]
                if with_metrics
                else torch.empty((0,), device=dev, dtype=torch.float32)
            )
            return z_out, flat_idx, gate, lse, pmean, counts, inv_rms, metrics

        # 2. Low-batch decode (T <= 128): single-kernel zero-logits-HBM FP32/TF32 Grouped Router + Softmax + Top-K
        eff_stats = bool(with_stats or with_metrics)
        n_pad = max(16, _next_pow2(n))
        bt, bk, nwarps, nstages = _router_fwd_tile_cfg(
            n_pad, bool(allow_tf32), zp.dtype, int(norm_mode),
            with_stats=eff_stats, has_bias=bool(has_bias), norm_topk=bool(norm_topk),
        )
        c, chunk_rows = _choose_row_chunks(t, g, bt) if eff_stats else (_cdiv(t, bt), bt)
        flat_idx = torch.empty((s, k), device=dev, dtype=torch.int32)
        gate = torch.empty((s, k), device=dev, dtype=torch.float32)
        lse = torch.empty((s,), device=dev, dtype=torch.float32)
        if eff_stats:
            psum = torch.empty((c, g, n + 2), device=dev, dtype=torch.float32)
            pcnt = torch.empty((c, g, n), device=dev, dtype=torch.int32)
        else:
            psum = torch.empty((1,), device=dev, dtype=torch.float32)
            pcnt = torch.empty((1,), device=dev, dtype=torch.int32)

        ck_r = _fused_rmsnorm_router_fwd_kernel[(c, g)](
            zp, inv_rms, nw, rw, rb,
            flat_idx, gate, lse, psum, pcnt,
            t, g, n, d_sub, k, float(scale), chunk_rows,
            zp.stride(0), rw.stride(0), rw.stride(1),
            HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
            HAS_BIAS=bool(has_bias),
            NORM_MODE=int(norm_mode),
            NORM_TOPK=bool(norm_topk),
            WITH_STATS=eff_stats,
            ALLOW_TF32=bool(allow_tf32),
            BT=bt,
            BK=bk,
            N_PAD=n_pad,
            num_warps=nwarps,
            num_stages=nstages,
        )
        _record_compiled(
            ("fused_router_fwd", zp.dtype, norm_mode, bool(has_norm_w), bool(has_bias), bool(norm_topk),
             eff_stats, bool(allow_tf32), n_pad, bt, bk),
            ck_r, dev,
        )

        if with_stats:
            pmean = torch.empty((g, n), device=dev, dtype=torch.float32)
            counts = torch.empty((g, n), device=dev, dtype=torch.int64)
            bn_red = min(128, _next_pow2(max(n, 16)))
            ck_s = _reduce_stats_partials_kernel[(g, _cdiv(n, bn_red))](
                psum, pcnt, pmean, counts,
                c, g, n, 1.0 / float(t),
                BLOCK_C=32,
                BLOCK_N=bn_red,
                num_warps=4,
            )
            _record_compiled(("reduce_stats_partials", bn_red), ck_s, dev)
        else:
            pmean = torch.empty((g, 0), device=dev, dtype=torch.float32)
            counts = torch.empty((g, 0), device=dev, dtype=torch.int64)
        metrics = (
            (psum[:, :, n:].sum(dim=(0, 1)) * (1.0 / float(s))).contiguous()
            if with_metrics
            else torch.empty((0,), device=dev, dtype=torch.float32)
        )

        return z_out, flat_idx, gate, lse, pmean, counts, inv_rms, metrics


@_fused_rmsnorm_grouped_router_fwd_op.register_fake
def _(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32, with_metrics=False):
    t, d, g, n, _d_sub = _validate_args(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias, norm_mode, k)
    dev = z_pre.device
    fdt = _work_fdt(z_pre, router_w, norm_w if has_norm_w else None, route_bias if has_bias else None)
    s = t * g
    sn = n if with_stats else 0
    msz = 2 if with_metrics else 0
    ir_shape = (t, g) if norm_mode == NORM_PER_GROUP else (t,)
    return (
        torch.empty((t, d), device=dev, dtype=z_pre.dtype),
        torch.empty((s, k), device=dev, dtype=torch.int32),
        torch.empty((s, k), device=dev, dtype=fdt),
        torch.empty((s,), device=dev, dtype=fdt),
        torch.empty((g, sn), device=dev, dtype=fdt),
        torch.empty((g, sn), device=dev, dtype=torch.int64),
        torch.empty(ir_shape, device=dev, dtype=fdt),
        torch.empty((msz,), device=dev, dtype=torch.float32),
    )


def _validate_bwd_args(
    dz_bf16: torch.Tensor,
    has_dz_bf16: bool,
    dgate: torch.Tensor,
    has_dgate: bool,
    dlse: torch.Tensor,
    has_dlse: bool,
    d_pmean: torch.Tensor,
    has_dpmean: bool,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    flat_idx: torch.Tensor,
    gate: torch.Tensor,
    norm_mode: int,
):
    if z_pre.ndim != 2:
        raise ValueError(f"z_pre must be 2D [T, D], got {tuple(z_pre.shape)}")
    if router_w.ndim != 3:
        raise ValueError(f"router_w must be 3D [G, N', d_sub], got {tuple(router_w.shape)}")
    if z_pre.dtype not in _SUPPORTED_FLOATS or router_w.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"Unsupported dtypes: z_pre={z_pre.dtype}, router_w={router_w.dtype}")
    if router_w.device != z_pre.device:
        raise ValueError(f"router_w device {router_w.device} != z_pre device {z_pre.device}")
    t, d = z_pre.shape[0], int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    if g <= 0 or n <= 0 or d_sub <= 0:
        raise ValueError(f"router_w must have positive dims, got {tuple(router_w.shape)}")
    if g * n > _INT32_MAX:
        raise ValueError(f"G*N'={g}*{n} exceeds int32 expert index limit ({_INT32_MAX})")
    if d != g * d_sub:
        raise ValueError(f"z_pre width {d} != G*d_sub ({g}*{d_sub})")
    if norm_mode not in (NORM_NONE, NORM_GLOBAL, NORM_PER_GROUP):
        raise ValueError(f"invalid norm_mode={norm_mode}")
    if has_norm_w:
        if norm_w.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"norm_w expects float16/bfloat16/float32/float64, got {norm_w.dtype}")
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != d or norm_w.device != z_pre.device:
            raise ValueError(f"norm_w mismatch: got {tuple(norm_w.shape)} on {norm_w.device}, expected ({d},) on {z_pre.device}")
    if inv_rms.device != z_pre.device or inv_rms.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"inv_rms mismatch: dtype={inv_rms.dtype} device={inv_rms.device}, expected float on {z_pre.device}")
    if norm_mode == NORM_PER_GROUP:
        if inv_rms.ndim != 2 or inv_rms.shape[0] != t or int(inv_rms.shape[1]) != g:
            raise ValueError(f"inv_rms shape {tuple(inv_rms.shape)} != expected ({t}, {g})")
    else:
        if inv_rms.ndim != 1 or inv_rms.shape[0] != t:
            raise ValueError(f"inv_rms shape {tuple(inv_rms.shape)} != expected ({t},)")
    s = t * g
    if flat_idx.ndim != 2 or flat_idx.device != z_pre.device or flat_idx.dtype != torch.int32 or flat_idx.shape[0] != s:
        raise ValueError(
            f"flat_idx mismatch: shape={tuple(flat_idx.shape)} dtype={flat_idx.dtype} device={flat_idx.device}, "
            f"expected ({s}, K) int32 on {z_pre.device}"
        )
    k = int(flat_idx.shape[1])
    if not (1 <= k <= n):
        raise ValueError(f"flat_idx K={k} must be in [1, {n}]")
    if gate.ndim != 2 or gate.device != z_pre.device or gate.dtype not in _SUPPORTED_FLOATS or gate.shape[0] != s or int(gate.shape[1]) != k:
        raise ValueError(
            f"gate mismatch: shape={tuple(gate.shape)} dtype={gate.dtype} device={gate.device}, "
            f"expected ({s}, {k}) float on {z_pre.device}"
        )
    if has_dz_bf16:
        if dz_bf16.ndim != 2 or dz_bf16.device != z_pre.device or dz_bf16.dtype not in _SUPPORTED_FLOATS or dz_bf16.shape[0] != t or int(dz_bf16.shape[1]) != d:
            raise ValueError(
                f"dz_bf16 mismatch: shape={tuple(dz_bf16.shape)} dtype={dz_bf16.dtype} device={dz_bf16.device}, "
                f"expected ({t}, {d}) float on {z_pre.device}"
            )
    if has_dgate:
        if dgate.ndim != 2 or dgate.device != z_pre.device or dgate.dtype not in _SUPPORTED_FLOATS or dgate.shape[0] != s or int(dgate.shape[1]) != k:
            raise ValueError(
                f"dgate mismatch: shape={tuple(dgate.shape)} dtype={dgate.dtype} device={dgate.device}, "
                f"expected ({s}, {k}) float on {z_pre.device}"
            )
    if has_dlse:
        if dlse.ndim != 1 or dlse.device != z_pre.device or dlse.dtype not in _SUPPORTED_FLOATS or dlse.shape[0] != s:
            raise ValueError(
                f"dlse mismatch: shape={tuple(dlse.shape)} dtype={dlse.dtype} device={dlse.device}, "
                f"expected ({s},) float on {z_pre.device}"
            )
    if has_dpmean:
        if d_pmean.ndim != 2 or d_pmean.device != z_pre.device or d_pmean.dtype not in _SUPPORTED_FLOATS or int(d_pmean.shape[0]) != g or int(d_pmean.shape[1]) != n:
            raise ValueError(
                f"d_pmean mismatch: shape={tuple(d_pmean.shape)} dtype={d_pmean.dtype} device={d_pmean.device}, "
                f"expected ({g}, {n}) float on {z_pre.device}"
            )
    return t, d, g, n, d_sub, k


@torch.library.custom_op(f"{NS}::fused_rmsnorm_grouped_router_bwd", mutates_args=())
def _fused_rmsnorm_grouped_router_bwd_op(
    dz_bf16: torch.Tensor,
    has_dz_bf16: bool,
    dgate: torch.Tensor,
    has_dgate: bool,
    dlse: torch.Tensor,
    has_dlse: bool,
    d_pmean: torch.Tensor,
    has_dpmean: bool,
    z_pre: torch.Tensor,
    inv_rms: torch.Tensor,
    norm_w: torch.Tensor,
    has_norm_w: bool,
    router_w: torch.Tensor,
    flat_idx: torch.Tensor,
    gate: torch.Tensor,
    scale: float,
    norm_mode: int,
    norm_topk: bool,
    allow_tf32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_sym, d, g, n, d_sub, k = _validate_bwd_args(
        dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
        z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, norm_mode,
    )
    t = int(t_sym)
    if t == 0 or not math.isfinite(float(scale)) or not _can_use_fused_triton(
        z_pre,
        router_w,
        d,
        n,
        d_sub,
        norm_w=norm_w,
        has_norm_w=has_norm_w,
        extra_f64=(
            gate,
            inv_rms,
            dz_bf16 if has_dz_bf16 else None,
            dgate if has_dgate else None,
            dlse if has_dlse else None,
            d_pmean if has_dpmean else None,
        ),
    ):
        return _ref_rmsnorm_grouped_router_bwd(
            dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
            z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate,
            scale, norm_mode, norm_topk, allow_tf32,
        )

    dev = z_pre.device
    with torch.cuda.device(dev):
        zp = _ensure_last_contig_16b(z_pre)
        ir = _resolve_neg_conj(inv_rms).float().contiguous()
        nw = _resolve_neg_conj(norm_w).float().contiguous() if has_norm_w else zp
        rw = _resolve_neg_conj(router_w).float().contiguous()
        fidx_c = _resolve_neg_conj(flat_idx).contiguous()
        gate_c = _resolve_neg_conj(gate).float().contiguous()
        has_router_grad = bool(has_dgate or has_dlse or has_dpmean)
        use_fast_bmm_bwd = t > 128
        dzr_is_gt = False

        if has_router_grad:
            n_pad = max(16, _next_pow2(n))
            if use_fast_bmm_bwd:
                # Recompute zt_g [G, T, d_sub] from saved inv_rms (0 reduction/rsqrt!), then run cuBLASLt tcgen05 GEMMs!
                zt_g = torch.empty((g, t, d_sub), device=dev, dtype=torch.float32)
                bd_r = _next_pow2(max(d_sub if norm_mode == NORM_PER_GROUP else d, 32))
                bt_r = 1 if bd_r >= 2048 else (2 if bd_r >= 1024 else 4)
                nw_r = 8 if bd_r >= 1024 else 4
                grid_r = (_cdiv(t, bt_r) * g,) if norm_mode == NORM_PER_GROUP else (_cdiv(t, bt_r),)
                ck_zr = _rmsnorm_scale_bf16_kernel[grid_r](
                    zp, nw, zp, ir, zt_g,
                    t, d, g, d_sub, float(scale), 0.0,
                    zp.stride(0), zp.stride(0),
                    HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
                    NORM_MODE=int(norm_mode),
                    WRITE_ZOUT=False,
                    WRITE_ZTG=True,
                    BLOCK_T=bt_r,
                    BLOCK_D=bd_r,
                    num_warps=nw_r,
                )
                _record_compiled(("rmsnorm_scale_bf16", zp.dtype, norm_mode, bool(has_norm_w), False, True, bt_r, bd_r), ck_zr, dev)
                logits_gt = _grouped_fp32_matmul(zt_g, rw, allow_tf32=bool(allow_tf32))
                dlogits_gt = torch.empty((g, t, n), device=dev, dtype=torch.float32)
                dpm_scaled = (_resolve_neg_conj(d_pmean).float() * (1.0 / float(t))).contiguous() if has_dpmean else dlogits_gt
                dg_in = _resolve_neg_conj(dgate).float().contiguous() if has_dgate else dlogits_gt
                gate_sm = torch.where(dg_in == 0.0, torch.zeros_like(gate_c), gate_c) if has_dgate else gate_c
                dl_in = _resolve_neg_conj(dlse).float().contiguous() if has_dlse else dlogits_gt
                bs_sm = 4 if n_pad >= 256 else 8  # BS=4 at N_PAD=256 guarantees 0/0 B spills on T=1 (#1555)
                nw_sm = (
                    16
                    if (n_pad == 128 and has_dgate and not has_dlse and not has_dpmean)
                    else (4 if n_pad <= 64 else 8)
                )
                ck_sm = _softmax_topk_lse_gt_bwd_kernel[(_cdiv(g * t, bs_sm),)](
                    logits_gt, fidx_c, gate_sm, dg_in, dl_in, dpm_scaled, dlogits_gt,
                    t, g, n, k,
                    HAS_DGATE=bool(has_dgate),
                    HAS_DLSE=bool(has_dlse),
                    HAS_DPMEAN=bool(has_dpmean),
                    NORM_TOPK=bool(norm_topk),
                    BS=bs_sm,
                    N_PAD=n_pad,
                    num_warps=nw_sm,
                )
                _record_compiled(
                    ("softmax_topk_lse_gt_bwd", bool(has_dgate), bool(has_dlse), bool(has_dpmean), bool(norm_topk), bs_sm, n_pad),
                    ck_sm, dev,
                )
                dz_router = _grouped_fp32_matmul(dlogits_gt, rw.transpose(1, 2), allow_tf32=bool(allow_tf32))
                d_router_w = _grouped_fp32_matmul(
                    dlogits_gt.transpose(1, 2), zt_g.transpose(1, 2), allow_tf32=bool(allow_tf32),
                ).to(router_w.dtype)
                dzr_is_gt = True
            else:
                bt, bk, nwarps, nstages = _router_bwd_tile_cfg(
                    n_pad,
                    bool(allow_tf32),
                    zp.dtype,
                    int(norm_mode),
                    norm_topk=bool(norm_topk),
                )
                c, chunk_rows = _choose_row_chunks(t, g, bt, target_ctas=BWD_DW_CHUNKS * g)
                dz_router = torch.empty((t, d), device=dev, dtype=torch.float32)
                # Compact L2-resident dW_part (~12 MiB << 115.5 MiB L2 vs 224 MiB dlogits_gt + zt_gt!)
                dw_part = torch.zeros((c, g, n, d_sub), device=dev, dtype=torch.float32)
                s_rows = t * g
                # Always specialize HAS_DGATE=HAS_DLSE=HAS_DPMEAN=True on T<=128 (zero buffers <=32 KiB L1-hot,
                # eliminating 6x partial-cotangent specialization variants & keeping 100% 0/0 B sm_103a spills).
                dpm_scaled = (
                    (_resolve_neg_conj(d_pmean).float() * (1.0 / float(t))).contiguous()
                    if has_dpmean
                    else torch.zeros((g, n), device=dev, dtype=torch.float32)
                )
                dg_in = (
                    _resolve_neg_conj(dgate).float().contiguous()
                    if has_dgate
                    else torch.zeros((s_rows, k), device=dev, dtype=torch.float32)
                )
                dl_in = (
                    _resolve_neg_conj(dlse).float().contiguous()
                    if has_dlse
                    else torch.zeros((s_rows,), device=dev, dtype=torch.float32)
                )
                ck_rb = _fused_router_bwd_zero_temp_kernel[(c, g)](
                    zp, ir, nw, rw,
                    fidx_c, gate_c, dg_in, dl_in, dpm_scaled,
                    dz_router, dw_part,
                    t, g, n, d_sub, k, float(scale), chunk_rows,
                    zp.stride(0), rw.stride(0), rw.stride(1), dz_router.stride(0),
                    HAS_NORM_W=bool(has_norm_w and norm_mode != NORM_NONE),
                    NORM_MODE=int(norm_mode),
                    HAS_DGATE=True,
                    HAS_DLSE=True,
                    HAS_DPMEAN=True,
                    NORM_TOPK=bool(norm_topk),
                    ALLOW_TF32=bool(allow_tf32),
                    BT=bt,
                    BK=bk,
                    N_PAD=n_pad,
                    num_warps=nwarps,
                    num_stages=nstages,
                )
                _record_compiled(
                    ("fused_router_bwd_zero_temp", zp.dtype, norm_mode, bool(has_norm_w), True,
                     True, bool(norm_topk), bool(allow_tf32), n_pad, bt, bk),
                    ck_rb, dev,
                )
                d_router_w = torch.empty((g, n, d_sub), device=dev, dtype=router_w.dtype)
                tot_w = g * n * d_sub
                be = 256
                ck_rw = _reduce_dw_part_kernel[(_cdiv(tot_w, be),)](
                    dw_part, d_router_w, c, g, n, d_sub, BLOCK_C=16, BLOCK_E=be, num_warps=4,
                )
                _record_compiled(("reduce_dw_part", router_w.dtype), ck_rw, dev)
        else:
            dz_router = torch.empty((1, d), device=dev, dtype=torch.float32)
            d_router_w = torch.zeros(router_w.shape, device=dev, dtype=router_w.dtype)

        # Single-pass RMSNorm·√G backward combining dz_bf16 + dz_router (zero-copy [G, T, d_sub] when dzr_is_gt=True!)
        dz_pre = torch.empty((t, d), device=dev, dtype=zp.dtype)
        bd = _next_pow2(max(d_sub if norm_mode == NORM_PER_GROUP else d, 32))
        bt_b = 1 if (bd >= 2048 or (bd >= 1024 and zp.dtype == torch.float32)) else (2 if bd >= 1024 else 4)
        nw_b = 8 if bd >= 1024 else 4
        n_ctas = min(_cdiv(t, bt_b), _num_sms(dev))
        need_dnw = bool(has_norm_w and norm_mode != NORM_NONE)
        dw_part_n = torch.empty((n_ctas, d), device=dev, dtype=torch.float32) if need_dnw else torch.empty((1, d), device=dev, dtype=torch.float32)
        dzb_in = _ensure_last_contig_16b(dz_bf16) if has_dz_bf16 else dz_pre
        stride_dzr = d_sub if dzr_is_gt else (dz_router.stride(0) if has_router_grad else d)

        ck_nb = _rmsnorm_scale_bwd_dual_kernel[(n_ctas,)](
            zp, ir, nw, dzb_in, dz_router,
            dz_pre, dw_part_n,
            t, d, g, d_sub, float(scale),
            zp.stride(0), dzb_in.stride(0) if has_dz_bf16 else d,
            stride_dzr,
            dz_pre.stride(0), dw_part_n.stride(0),
            HAS_NORM_W=need_dnw,
            NORM_MODE=int(norm_mode),
            HAS_DZ_BF16=bool(has_dz_bf16),
            HAS_DZ_ROUTER=bool(has_router_grad),
            DZR_IS_GT=bool(dzr_is_gt),
            BLOCK_T=bt_b,
            BLOCK_D=bd,
            num_warps=nw_b,
        )
        _record_compiled(
            ("rmsnorm_scale_bwd_dual", zp.dtype, norm_mode, need_dnw, bool(has_dz_bf16), bool(has_router_grad), bool(dzr_is_gt), bt_b, bd),
            ck_nb, dev,
        )
        if need_dnw:
            d_norm_w = dw_part_n.sum(dim=0).to(norm_w.dtype)
        elif has_norm_w:
            d_norm_w = torch.zeros(norm_w.shape, device=dev, dtype=norm_w.dtype)
        else:
            d_norm_w = torch.empty((0,), device=dev, dtype=norm_w.dtype)
        return dz_pre, d_norm_w, d_router_w


@_fused_rmsnorm_grouped_router_bwd_op.register_fake
def _(dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
      z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, scale, norm_mode, norm_topk, allow_tf32):
    _validate_bwd_args(
        dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
        z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, norm_mode,
    )
    dev = z_pre.device
    dnw = torch.empty(norm_w.shape, device=dev, dtype=norm_w.dtype) if has_norm_w else torch.empty((0,), device=dev, dtype=norm_w.dtype)
    return (
        torch.empty(z_pre.shape, device=dev, dtype=z_pre.dtype),
        dnw,
        torch.empty(router_w.shape, device=dev, dtype=router_w.dtype),
    )


def _router_bwd_setup_ctx(ctx, inputs, output):
    (
        dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
        z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate,
        scale, norm_mode, norm_topk, allow_tf32,
    ) = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(dz_bf16, dgate, dlse, d_pmean, z_pre, inv_rms, norm_w, router_w, flat_idx, gate)
    ctx.has_dz_bf16 = bool(has_dz_bf16)
    ctx.has_dgate = bool(has_dgate)
    ctx.has_dlse = bool(has_dlse)
    ctx.has_dpmean = bool(has_dpmean)
    ctx.has_norm_w = bool(has_norm_w)
    ctx.scale = float(scale)
    ctx.norm_mode = int(norm_mode)
    ctx.norm_topk = bool(norm_topk)
    ctx.allow_tf32 = bool(allow_tf32)


def _router_bwd_bwd(ctx, d_dz_pre, d_dnw, d_drw):
    if d_dz_pre is None and d_dnw is None and d_drw is None:
        return (None,) * 19
    dz_bf16, dgate, dlse, d_pmean, z_pre, inv_rms, norm_w, router_w, flat_idx, gate = ctx.saved_tensors
    # Argument positions in _fused_rmsnorm_grouped_router_bwd_op:
    # 0:dz_bf16, 2:dgate, 4:dlse, 6:d_pmean, 8:z_pre, 9:inv_rms, 10:norm_w, 12:router_w, 14:gate
    diff_specs = (
        (0, dz_bf16, ctx.has_dz_bf16),
        (2, dgate, ctx.has_dgate),
        (4, dlse, ctx.has_dlse),
        (6, d_pmean, ctx.has_dpmean),
        (8, z_pre, True),
        (9, inv_rms, True),
        (10, norm_w, ctx.has_norm_w),
        (12, router_w, True),
        (14, gate, ctx.has_dgate and ctx.norm_topk),
    )
    req_pos: list[int] = []
    req_tensors: list[torch.Tensor] = []
    arg_map: dict[int, torch.Tensor] = {}
    for pos, ten, active in diff_specs:
        want = bool(active and ctx.needs_input_grad[pos] and ten.is_floating_point())
        t_det = ten.detach().clone().requires_grad_(want) if want else ten.detach()
        arg_map[pos] = t_det
        if want:
            req_pos.append(pos)
            req_tensors.append(t_det)
    if not req_tensors:
        return (None,) * 19
    if int(z_pre.shape[0]) == 0:
        out_zero = [None] * 19
        for pos, ten in zip(req_pos, req_tensors):
            out_zero[pos] = torch.zeros_like(ten)
        return tuple(out_zero)

    create_g = torch.is_grad_enabled()
    dev_type = z_pre.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with torch.enable_grad(), ac_off:
        dz_p, d_nw, d_rw = _ref_rmsnorm_grouped_router_bwd(
            arg_map[0], ctx.has_dz_bf16,
            arg_map[2], ctx.has_dgate,
            arg_map[4], ctx.has_dlse,
            arg_map[6], ctx.has_dpmean,
            arg_map[8], arg_map[9], arg_map[10], ctx.has_norm_w, arg_map[12], flat_idx.detach(), arg_map[14],
            ctx.scale, ctx.norm_mode, ctx.norm_topk, ctx.allow_tf32,
            out_of_place=True,
        )
        outs: list[torch.Tensor] = []
        g_outs: list[torch.Tensor] = []
        if d_dz_pre is not None:
            outs.append(dz_p)
            g_outs.append(d_dz_pre)
        if ctx.has_norm_w and d_dnw is not None and d_nw.numel() > 0:
            outs.append(d_nw)
            g_outs.append(d_dnw)
        if d_drw is not None:
            outs.append(d_rw)
            g_outs.append(d_drw)
        if not outs:
            grads = tuple(torch.zeros_like(t) for t in req_tensors)
        else:
            raw_grads = torch.autograd.grad(
                outs, req_tensors, g_outs, create_graph=create_g, allow_unused=True,
            )
            grads = tuple(torch.zeros_like(t) if g is None else g.contiguous() for t, g in zip(req_tensors, raw_grads))
    res = [None] * 19
    for pos, g in zip(req_pos, grads):
        res[pos] = g
    return tuple(res)


_fused_rmsnorm_grouped_router_bwd_op.register_autograd(_router_bwd_bwd, setup_context=_router_bwd_setup_ctx)


def _setup_ctx(ctx, inputs, output):
    z_pre, norm_w, has_norm_w, router_w, _rb, _hb, scale, _eps, norm_mode, _k, norm_topk, _ws, allow_tf32, _wm = inputs
    _z_out, flat_idx, gate, _lse, _pmean, _cnt, inv_rms, _metrics = output
    ctx.mark_non_differentiable(flat_idx, _cnt, inv_rms, _metrics)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(z_pre, inv_rms.detach(), norm_w, router_w, flat_idx, gate.detach())
    ctx.has_norm_w = bool(has_norm_w)
    ctx.scale = float(scale)
    ctx.eps = float(_eps)
    ctx.norm_mode = int(norm_mode)
    ctx.norm_topk = bool(norm_topk)
    ctx.allow_tf32 = bool(allow_tf32)


def _backward(ctx, dz_bf16, _didx, dgate, dlse, d_pmean, _dcnt, _dir, _dmet):
    z_pre, inv_rms, norm_w, router_w, flat_idx, gate = ctx.saved_tensors
    has_dzb = dz_bf16 is not None
    has_dg = dgate is not None
    has_dl = dlse is not None
    has_dp = d_pmean is not None and d_pmean.numel() > 0
    if not (has_dzb or has_dg or has_dl or has_dp):
        return (None,) * 14
    fdt = _work_fdt(z_pre, router_w, norm_w if ctx.has_norm_w else None, gate, inv_rms)
    inv_rms_use = inv_rms
    gate_use = gate
    if torch.is_grad_enabled() and int(z_pre.shape[0]) > 0:
        dev_type = z_pre.device.type
        ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
        with ac_off:
            t_cur, d_cur = int(z_pre.shape[0]), int(z_pre.shape[1])
            g_cur, n_cur, d_sub_cur = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
            zf = z_pre.to(fdt)
            if ctx.norm_mode == NORM_GLOBAL:
                inv_rms_use = torch.rsqrt(zf.pow(2).mean(dim=-1) + ctx.eps)
            elif ctx.norm_mode == NORM_PER_GROUP:
                inv_rms_use = torch.rsqrt(zf.view(t_cur, g_cur, d_sub_cur).pow(2).mean(dim=-1) + ctx.eps)
            if has_dg and ctx.norm_topk:
                nw_f = norm_w.to(fdt) if (ctx.has_norm_w and ctx.norm_mode != NORM_NONE) else None
                if ctx.norm_mode == NORM_GLOBAL:
                    zh = zf * inv_rms_use.unsqueeze(-1)
                    zt = (zh * nw_f.unsqueeze(0) if nw_f is not None else zh) * ctx.scale
                elif ctx.norm_mode == NORM_PER_GROUP:
                    zh = (zf.view(t_cur, g_cur, d_sub_cur) * inv_rms_use.unsqueeze(-1)).reshape(t_cur, d_cur)
                    zt = (zh * nw_f.unsqueeze(0) if nw_f is not None else zh) * ctx.scale
                else:
                    zt = (z_pre * ctx.scale).to(fdt) if z_pre.dtype in (torch.bfloat16, torch.float16) else (zf * ctx.scale)
                logits_d = _grouped_fp32_matmul(
                    zt.view(t_cur, g_cur, d_sub_cur).permute(1, 0, 2),
                    router_w.to(fdt),
                    allow_tf32=ctx.allow_tf32,
                ).permute(1, 0, 2)
                p_d = torch.softmax(logits_d, dim=-1)
                k_cur = int(flat_idx.shape[1])
                goff = (torch.arange(g_cur, device=z_pre.device, dtype=torch.int64) * n_cur).view(1, g_cur, 1)
                loc_idx = (flat_idx.view(t_cur, g_cur, k_cur).long() - goff).clamp(0, n_cur - 1)
                raw_g = p_d.gather(-1, loc_idx)
                gate_use = (raw_g / raw_g.sum(dim=-1, keepdim=True).clamp_min(1e-20)).reshape(gate.shape)

    empty_b = z_pre.new_empty((0, z_pre.shape[1]))
    empty_f = z_pre.new_empty((0,), dtype=fdt)
    dz_pre, d_norm_w, d_router_w = _fused_rmsnorm_grouped_router_bwd_op(
        dz_bf16 if has_dzb else empty_b, has_dzb,
        dgate if has_dg else empty_f, has_dg,
        dlse if has_dl else empty_f, has_dl,
        d_pmean if has_dp else empty_f, has_dp,
        z_pre, inv_rms_use, norm_w, ctx.has_norm_w, router_w, flat_idx, gate_use,
        ctx.scale, ctx.norm_mode, ctx.norm_topk, ctx.allow_tf32,
    )
    return (
        dz_pre,
        d_norm_w if ctx.has_norm_w else None,
        None,
        d_router_w,
        None, None, None, None, None, None, None, None, None, None,
    )


_fused_rmsnorm_grouped_router_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)

# Public AutocastCUDA registrations: z_pre keeps full input precision; router_w / route_bias / norm_w stay >= FP32!
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_f32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


def _make_router_autocast_impls(dev_type: str):
    def _fwd_autocast(z_pre, norm_w, has_norm_w, router_w, route_bias, has_bias,
                      scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32, with_metrics=False):
        # NEVER downcast z_pre before RMSNorm+Router under autocast (#1545 :1429)!
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_rmsnorm_grouped_router_fwd_op(
                z_pre,
                _ac_f32(norm_w) if has_norm_w else norm_w,
                has_norm_w,
                _ac_f32(router_w),
                _ac_f32(route_bias) if has_bias else route_bias,
                has_bias,
                scale, eps, norm_mode, k, norm_topk, with_stats, allow_tf32, with_metrics,
            )

    def _bwd_autocast(dz_bf16, has_dz_bf16, dgate, has_dgate, dlse, has_dlse, d_pmean, has_dpmean,
                      z_pre, inv_rms, norm_w, has_norm_w, router_w, flat_idx, gate, scale, norm_mode, norm_topk, allow_tf32):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_rmsnorm_grouped_router_bwd_op(
                dz_bf16, has_dz_bf16,
                _ac_f32(dgate) if has_dgate else dgate, has_dgate,
                _ac_f32(dlse) if has_dlse else dlse, has_dlse,
                _ac_f32(d_pmean) if has_dpmean else d_pmean, has_dpmean,
                z_pre, inv_rms,
                _ac_f32(norm_w) if has_norm_w else norm_w, has_norm_w,
                _ac_f32(router_w), flat_idx, _ac_f32(gate),
                scale, norm_mode, norm_topk, allow_tf32,
            )

    def _gmm_fwd_ac(a, b_nt, allow_tf32):
        with torch.amp.autocast(dev_type, enabled=False):
            return _grouped_router_matmul_fwd_op(_ac_f32(a), _ac_f32(b_nt), allow_tf32)

    def _gmm_bwd_ac(dout, a, b_nt, allow_tf32, need_da, need_db):
        with torch.amp.autocast(dev_type, enabled=False):
            return _grouped_router_matmul_bwd_op(_ac_f32(dout), _ac_f32(a), _ac_f32(b_nt), allow_tf32, need_da, need_db)

    return _fwd_autocast, _bwd_autocast, _gmm_fwd_ac, _gmm_bwd_ac


for _ac_dev, _ac_key in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _rf_ac, _rb_ac, _gf_ac, _gb_ac = _make_router_autocast_impls(_ac_dev)
    _AUTOCAST_LIB.impl("fused_rmsnorm_grouped_router_fwd", _rf_ac, _ac_key)
    _AUTOCAST_LIB.impl("fused_rmsnorm_grouped_router_bwd", _rb_ac, _ac_key)
    _AUTOCAST_LIB.impl("grouped_router_matmul_fwd", _gf_ac, _ac_key)
    _AUTOCAST_LIB.impl("grouped_router_matmul_bwd", _gb_ac, _ac_key)


# =============================================================================
# Public APIs (Standard GMoE + GMoE-FS Frame-Subset with Causal Prefix & Optional q_t)
# =============================================================================


def fused_rmsnorm_grouped_router(
    z_pre: torch.Tensor,
    router_w: torch.Tensor,
    top_k: int,
    *,
    norm_w: torch.Tensor | None = None,
    route_bias: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    norm_mode: str = "global",
    norm_topk: bool = False,
    aux_coef_base: float = 0.0,
    recalibrate_aux: bool = True,
    with_stats: bool = True,
    allow_tf32: bool | None = None,
    compute_sort: bool = False,
    with_metrics: bool = False,
) -> dict[str, torch.Tensor]:
    """Fused RMSNorm·√G + FP32/TF32 Grouped Router + Softmax + Bias Top-K + Deterministic Stats.

    Supports arbitrary strided ``z_pre`` with ``stride(-1) == 1`` (zero copy!), ``N' <= 2048`` (single-kernel
    zero-logits-HBM path for ``T <= 128, N' <= 256``, ``cuBLASLt`` ``tcgen05`` + ``fused_router_sort`` for ``T > 128``).
    When ``compute_sort=True``, runs single-pass counting sort so routed experts skip duplicate sorting (#1197).
    """
    nm_id = NORM_MODES.get(norm_mode)
    if nm_id is None:
        raise ValueError(f"norm_mode must be one of {tuple(NORM_MODES)}, got {norm_mode!r}")
    if z_pre.ndim != 2 or router_w.ndim != 3:
        raise ValueError(f"Expected 2D z_pre and 3D router_w, got {tuple(z_pre.shape)} and {tuple(router_w.shape)}")
    if z_pre.dtype not in _SUPPORTED_FLOATS or router_w.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"Unsupported dtypes: z_pre={z_pre.dtype}, router_w={router_w.dtype}")
    t = z_pre.shape[0]
    d = int(z_pre.shape[1])
    g, n = int(router_w.shape[0]), int(router_w.shape[1])
    if norm_w is not None:
        if norm_w.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"norm_w expects float16/bfloat16/float32/float64, got {norm_w.dtype}")
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != d:
            raise ValueError(f"norm_w must have shape ({d},), got {tuple(norm_w.shape)}")
        if norm_w.device != z_pre.device:
            raise ValueError(f"norm_w device {norm_w.device} != z_pre device {z_pre.device}")
    if route_bias is not None and route_bias.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"route_bias expects float16/bfloat16/float32/float64, got {route_bias.dtype}")
    eff_scale = math.sqrt(g) if scale is None else float(scale)
    has_nw = norm_w is not None and nm_id != NORM_NONE
    fdt = _work_fdt(z_pre, router_w, norm_w if has_nw else None, route_bias)
    nw = norm_w if has_nw else z_pre.new_empty((0,), dtype=fdt)
    has_b = route_bias is not None
    rb = route_bias.detach() if has_b else z_pre.new_empty((0,), dtype=fdt)
    coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
    stats = bool(with_stats or coef > 0.0 or with_metrics)
    if allow_tf32 is None:
        tf32_flag = bool(torch.backends.cuda.matmul.allow_tf32) if fdt != torch.float64 else False
    else:
        tf32_flag = bool(allow_tf32) if fdt != torch.float64 else False

    z_out, flat_idx, gate, lse, pmean, counts, _inv_rms, metrics = _fused_rmsnorm_grouped_router_fwd_op(
        z_pre, nw, has_nw, router_w, rb, has_b,
        eff_scale, float(eps), nm_id, int(top_k), bool(norm_topk), stats, tf32_flag, bool(with_metrics),
    )
    out: dict[str, Any] = {
        "z_out": z_out,
        "flat_idx": flat_idx,
        "gate": gate,
        "lse": lse,
    }
    if stats:
        if coef > 0.0:
            if isinstance(t, int):
                aux = (coef * float(n)) * ((counts.to(pmean.dtype) / float(t)) * pmean).sum() if t > 0 else (pmean.sum() * 0.0)
            else:
                denom = torch.clamp_min(counts.sum(dim=-1, keepdim=True).to(pmean.dtype) / float(max(int(top_k), 1)), 1.0)
                aux = (coef * float(n)) * ((counts.to(pmean.dtype) / denom) * pmean).sum()
        else:
            aux = pmean.new_zeros(())
        if with_stats or coef > 0.0:
            out["probs_mean"] = pmean
            out["counts"] = counts
            out["aux_loss"] = aux
        if with_metrics:
            out["mean_pmax"] = metrics[0]
            out["router_entropy"] = metrics[1]
    if compute_sort:
        fused_counting_sort_route_meta = _import_moe_bench_submodule("kernels.fused_router_sort").fused_counting_sort_route_meta
        with _cuda_device_ctx(z_pre.device, z_pre):
            perm, st, ss, inv, offs, c32 = fused_counting_sort_route_meta(flat_idx, g * n)
        out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=c32, _gmoe_internal_fresh_sort=True)
        _stamp_trusted_sorted_sig(out)
    return out


def _compute_subset_churn(active_bt_gm: torch.Tensor, B, Tf: int, g: int, fm: int) -> torch.Tensor:
    with torch.no_grad():
        if Tf > 1 and (not isinstance(B, int) or B > 0):
            ae4 = active_bt_gm.detach().view(B, Tf, g, fm)
            kept = (ae4[:, 1:, :, :, None] == ae4[:, :-1, :, None, :]).any(dim=-1)
            return 1.0 - kept.float().mean()
        return torch.zeros((), device=active_bt_gm.device, dtype=torch.float32)


def fused_rmsnorm_gmoe_fs_router(
    z_pre: torch.Tensor,
    router_w: torch.Tensor,
    frame_m: int,
    top_k: int,
    *,
    num_frames: int = 1,
    num_prefix: int = 0,
    batch_size: int = 1,
    norm_w: torch.Tensor | None = None,
    norm_mode: str = "global",
    tok_bias: torch.Tensor | None = None,
    frame_bias: torch.Tensor | None = None,
    scale: float | None = None,
    eps: float = 1e-6,
    norm_topk: bool = False,
    aux_coef_base: float = 0.0,
    recalibrate_aux: bool = True,
    compute_sort: bool = False,
    sort_compact: bool = True,
    fg_weights: torch.Tensor | None = None,
    with_metrics: bool = True,
    allow_tf32: bool | None = None,
) -> dict[str, Any]:
    """Streaming-legal ``GMoE-FS`` prologue supporting ``N' <= 2048``, causal Frame-0 prefix tokens, and
    optional prompt-weighted foreground-aware frame-subset selection (``SPEC_VIDEO_MOE §8.4`` / #1197/#1198).

    Input ``z_pre`` has shape ``[B * (R + T_f * N_frame), D]``.
    """
    nm_id = NORM_MODES.get(norm_mode)
    if nm_id is None:
        raise ValueError(f"norm_mode must be one of {tuple(NORM_MODES)}, got {norm_mode!r}")
    if z_pre.ndim != 2 or router_w.ndim != 3:
        raise ValueError(f"Expected 2D z_pre and 3D router_w, got {tuple(z_pre.shape)} and {tuple(router_w.shape)}")
    if z_pre.dtype not in _SUPPORTED_FLOATS or router_w.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"Unsupported dtypes: z_pre={z_pre.dtype}, router_w={router_w.dtype}")
    if router_w.device != z_pre.device:
        raise ValueError(f"router_w device {router_w.device} != z_pre device {z_pre.device}")
    t_tot, d = z_pre.shape[0], int(z_pre.shape[1])
    g, n, d_sub = int(router_w.shape[0]), int(router_w.shape[1]), int(router_w.shape[2])
    if g <= 0 or n <= 0 or d_sub <= 0:
        raise ValueError(f"router_w must have positive dims, got {tuple(router_w.shape)}")
    if g * n > _INT32_MAX:
        raise ValueError(f"G*N'={g}*{n} exceeds int32 expert index limit ({_INT32_MAX})")
    if g * d_sub != d:
        raise ValueError(f"d={d} != G*d_sub={g}*{d_sub}")
    if norm_w is not None:
        if norm_w.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"norm_w expects float16/bfloat16/float32/float64, got {norm_w.dtype}")
        if norm_w.ndim != 1 or int(norm_w.shape[0]) != d:
            raise ValueError(f"norm_w must have shape ({d},), got {tuple(norm_w.shape)}")
        if norm_w.device != z_pre.device:
            raise ValueError(f"norm_w device {norm_w.device} != z_pre device {z_pre.device}")
    if tok_bias is not None:
        if tok_bias.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"tok_bias expects float16/bfloat16/float32/float64, got {tok_bias.dtype}")
        if tok_bias.ndim != 2 or tuple(tok_bias.shape) != (g, n):
            raise ValueError(f"tok_bias must have shape ({g}, {n}), got {tuple(tok_bias.shape)}")
        if tok_bias.device != z_pre.device:
            raise ValueError(f"tok_bias device {tok_bias.device} != z_pre device {z_pre.device}")
    if frame_bias is not None:
        if frame_bias.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"frame_bias expects float16/bfloat16/float32/float64, got {frame_bias.dtype}")
        if frame_bias.ndim != 2 or tuple(frame_bias.shape) != (g, n):
            raise ValueError(f"frame_bias must have shape ({g}, {n}), got {tuple(frame_bias.shape)}")
        if frame_bias.device != z_pre.device:
            raise ValueError(f"frame_bias device {frame_bias.device} != z_pre device {z_pre.device}")

    B = batch_size if isinstance(batch_size, torch.SymInt) else int(batch_size)
    Tf = int(num_frames)
    R = int(num_prefix)
    fm, tk = int(frame_m), int(top_k)
    if (isinstance(B, int) and B <= 0) or Tf <= 0 or R < 0:
        raise ValueError(f"Invalid geometry: batch_size={B}, num_frames={Tf}, num_prefix={R}")
    if not (1 <= tk <= fm <= n):
        raise ValueError(f"Require 1 <= top_k ({tk}) <= frame_m ({fm}) <= n ({n})")
    if isinstance(t_tot, int) and isinstance(B, int):
        if t_tot % B != 0:
            raise ValueError(f"t_tot={t_tot} not divisible by batch_size={B}")
        L_tot = t_tot // B
        if t_tot > 0:
            L_sp = L_tot - R
            if L_sp <= 0 or (L_sp % Tf) != 0:
                raise ValueError(
                    f"GMoE-FS requires positive spatial tokens per frame (N_frame={L_sp // Tf}, t_tot={t_tot}, R={R})"
                )
            N_frame = L_sp // Tf
        else:
            N_frame = 0
    else:
        L_tot = t_tot // B
        L_sp = L_tot - R
        N_frame = L_sp // Tf

    if fg_weights is not None:
        if fg_weights.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"fg_weights expects float16/bfloat16/float32/float64, got {fg_weights.dtype}")
        if fg_weights.device != z_pre.device:
            raise ValueError(f"fg_weights device {fg_weights.device} != z_pre device {z_pre.device}")
        if (not (isinstance(t_tot, int) and t_tot == 0)) and fg_weights.numel() != B * Tf * N_frame:
            raise ValueError(
                f"fg_weights numel {fg_weights.numel()} != B*Tf*N_frame ({B}*{Tf}*{N_frame})"
            )

    eff_scale = math.sqrt(g) if scale is None else float(scale)
    dev = z_pre.device
    has_nw = bool(norm_w is not None and nm_id != NORM_NONE)
    fdt = _work_fdt(z_pre, router_w, norm_w if has_nw else None, tok_bias, frame_bias, fg_weights)
    eff_tf32 = (
        (bool(torch.backends.cuda.matmul.allow_tf32) if allow_tf32 is None else bool(allow_tf32))
        if fdt == torch.float32
        else False
    )
    # Preserve z_pre.dtype in z_out (never prematurely downcast FP32 z_pre under autocast! #1545 :1429)
    out_dt = z_pre.dtype
    ac_ctx = torch.amp.autocast(dev.type, enabled=False) if dev.type in ("cuda", "cpu") else _nullcontext()

    with ac_ctx:
        if isinstance(t_tot, int) and t_tot == 0:
            need_tie = torch.is_grad_enabled() and (
                z_pre.requires_grad or router_w.requires_grad or (has_nw and norm_w is not None and norm_w.requires_grad)
            )
            if need_tie:
                tie = z_pre[:0].sum().to(fdt) + router_w[:0].sum().to(fdt)
                if has_nw and norm_w is not None and norm_w.requires_grad:
                    tie = tie + norm_w[:0].sum().to(fdt)
            else:
                tie = None
            z_out_e = torch.zeros((0, d), device=dev, dtype=out_dt)
            gate_e = torch.zeros((0, tk), device=dev, dtype=fdt)
            lse_e = torch.zeros((0,), device=dev, dtype=fdt)
            pbar_e = torch.zeros((B * Tf, g, n), device=dev, dtype=fdt)
            aux_e = torch.zeros((), device=dev, dtype=fdt)
            if tie is not None:
                z_out_e = z_out_e + tie.to(out_dt)
                gate_e = gate_e + tie
                lse_e = lse_e + tie
                pbar_e = pbar_e + tie
                aux_e = aux_e + tie
            sel_f0 = pbar_e.detach() if frame_bias is None else (pbar_e.detach() + frame_bias.detach().to(fdt).view(1, g, n))
            active0 = _stable_topk_idx(sel_f0, fm).to(torch.int32).contiguous()
            # Empty T_tot == 0 must return zero frame_counts (never scatter fictitious active0 counts! #1635 P1 #3b)
            fc0 = torch.zeros((g, n), device=dev, dtype=torch.int64)
            out0: dict[str, Any] = {
                "z_out": z_out_e,
                "global_idx": torch.empty((0, tk), device=dev, dtype=torch.int32),
                "compact_idx": torch.empty((0, tk), device=dev, dtype=torch.int32),
                "active_experts": active0,
                "gate": gate_e,
                "lse": lse_e,
                "frame_pbar": pbar_e,
                "tok_counts": torch.zeros((g, n), device=dev, dtype=torch.int64),
                "frame_counts": fc0,
                "aux_loss": aux_e,
                "subset_miss_count": torch.zeros((), device=dev, dtype=torch.int64),
                "subset_miss_rate": torch.zeros((), device=dev, dtype=torch.float32),
                "token_subset_miss": torch.empty((B, Tf, 0), device=dev, dtype=torch.float32),
                "subset_churn": _compute_subset_churn(active0, B, Tf, g, fm),
                "mean_pmax": torch.zeros((), device=dev, dtype=torch.float32),
                "router_entropy": torch.zeros((), device=dev, dtype=torch.float32),
            }
            if compute_sort:
                fused_counting_sort_route_meta = _import_moe_bench_submodule("kernels.fused_router_sort").fused_counting_sort_route_meta

                is_c0 = bool(sort_compact and isinstance(B, int) and B * Tf == 1)
                e_s0 = g * fm if is_c0 else g * n
                idx_s0 = out0["compact_idx"] if is_c0 else out0["global_idx"]
                with _cuda_device_ctx(dev, idx_s0):
                    perm0, st0, ss0, inv0, offs0, c32_0 = fused_counting_sort_route_meta(idx_s0, e_s0)
                out0.update(
                    sort_is_compact=is_c0, sort_num_experts=e_s0,
                    perm=perm0, sorted_tok=st0, sorted_slot=ss0, inv=inv0, offs=offs0, sort_counts=c32_0,
                    _gmoe_internal_fresh_sort=True,
                )
                _stamp_trusted_sorted_sig(out0, n_pg=n)
            return out0

        # Fast 1-kernel Triton RMSNorm·√G + cuBLASLt tcgen05 bmm for inference (replaces 10 eager launches!)
        can_fs_triton_norm = (
            (not torch.is_grad_enabled())
            and _HAS_TRITON
            and z_pre.is_cuda
            and not _is_fake_or_compiling(z_pre)
            and torch.cuda.is_available()
            and isinstance(t_tot, int)
            and isinstance(B, int)
            and z_pre.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and router_w.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and fdt == torch.float32
            and d_sub >= 16
            and (d_sub % 16 == 0)
            and (d % 16 == 0)
            and d <= 2048
        )
        if can_fs_triton_norm:
            with torch.cuda.device(dev):
                zp = _ensure_last_contig_16b(z_pre)
                nw_t = _resolve_neg_conj(norm_w).float().contiguous() if has_nw else zp
                rw_t = _resolve_neg_conj(router_w).float().contiguous()
                z_out = torch.empty((t_tot, d), device=dev, dtype=out_dt)
                ir_tmp = torch.empty((t_tot, g) if nm_id == NORM_PER_GROUP else (t_tot,), device=dev, dtype=torch.float32)
                zt_g = torch.empty((g, t_tot, d_sub), device=dev, dtype=torch.float32)
                bd_fs = _next_pow2(max(d_sub if nm_id == NORM_PER_GROUP else d, 32))
                bt_fs = 1 if bd_fs >= 2048 else (2 if bd_fs >= 1024 else 4)
                nw_fs = 8 if bd_fs >= 1024 else 4
                grid_fs = (_cdiv(t_tot, bt_fs) * g,) if nm_id == NORM_PER_GROUP else (_cdiv(t_tot, bt_fs),)
                ck_fs = _rmsnorm_scale_bf16_kernel[grid_fs](
                    zp, nw_t, z_out, ir_tmp, zt_g,
                    t_tot, d, g, d_sub, float(eff_scale), float(eps),
                    zp.stride(0), z_out.stride(0),
                    HAS_NORM_W=has_nw,
                    NORM_MODE=int(nm_id),
                    WRITE_ZOUT=True,
                    WRITE_ZTG=True,
                    BLOCK_T=bt_fs,
                    BLOCK_D=bd_fs,
                    num_warps=nw_fs,
                )
                _record_compiled(("rmsnorm_scale_bf16", zp.dtype, int(nm_id), has_nw, True, True, bt_fs, bd_fs), ck_fs, dev)
                logits_gt = _grouped_fp32_matmul(zt_g, rw_t, allow_tf32=eff_tf32)
                if R == 0 and fg_weights is None:
                    fused_gmoe_fs_route = _import_moe_bench_submodule("kernels.fused_router_sort").fused_gmoe_fs_route

                    # Zero-copy strided [B*Tf, N_frame, G, N] view (stride(-1) == 1)!
                    l4 = logits_gt.view(g, B * Tf, N_frame, n).permute(1, 2, 0, 3)
                    rr = fused_gmoe_fs_route(
                        l4, fm, tk,
                        tok_bias=tok_bias, frame_bias=frame_bias, norm_topk=norm_topk,
                        aux_coef_base=aux_coef_base, recalibrate_aux=recalibrate_aux,
                        compute_sort=compute_sort, sort_compact=sort_compact,
                    )
                    rr["z_out"] = z_out
                    if with_metrics or tok_bias is not None:
                        metrics, tok_miss = _compute_logits_metrics(
                            l4.detach(), B=B, Tf=Tf, N_frame=N_frame, active_experts=rr["active_experts"],
                        )
                        assert tok_miss is not None
                        rr["subset_miss_rate"] = tok_miss.mean()
                        rr["subset_miss_count"] = (tok_miss * float(g)).round().to(torch.int64).sum()
                        if with_metrics:
                            rr["mean_pmax"] = metrics[0]
                            rr["router_entropy"] = metrics[1]
                            rr["token_subset_miss"] = tok_miss
                            rr["subset_churn"] = _compute_subset_churn(rr["active_experts"], B, Tf, g, fm)
                    if compute_sort:
                        _stamp_trusted_sorted_sig(rr, n_pg=n)
                    return rr
                logits = logits_gt.permute(1, 0, 2)
        else:
            zf = z_pre.to(fdt)
            if nm_id == NORM_GLOBAL:
                inv_rms = torch.rsqrt(zf.pow(2).mean(dim=-1, keepdim=True) + eps)
                zt = _finite_zero_mul(zf, inv_rms)
                if has_nw and norm_w is not None:
                    zt = _finite_zero_mul(zt, norm_w.to(fdt).unsqueeze(0))
                zt = zt * float(eff_scale)
                z_out = zt.to(out_dt).contiguous()
            elif nm_id == NORM_PER_GROUP:
                zv = zf.view(t_tot, g, d_sub)
                inv_rms = torch.rsqrt(zv.pow(2).mean(dim=-1, keepdim=True) + eps)
                zt = _finite_zero_mul(zv, inv_rms).reshape(t_tot, d)
                if has_nw and norm_w is not None:
                    zt = _finite_zero_mul(zt, norm_w.to(fdt).unsqueeze(0))
                zt = zt * float(eff_scale)
                z_out = zt.to(out_dt).contiguous()
            else:
                if z_pre.dtype in (torch.bfloat16, torch.float16):
                    z_scaled = z_pre * float(eff_scale)
                    z_out = z_scaled.to(out_dt).contiguous()
                    zt = z_scaled.to(fdt)
                else:
                    zt = zf * float(eff_scale)
                    z_out = zt.to(out_dt).contiguous()
            logits = _grouped_fp32_matmul(
                zt.view(t_tot, g, d_sub).permute(1, 0, 2).contiguous(),
                router_w.to(fdt).contiguous(),
                allow_tf32=eff_tf32,
            ).permute(1, 0, 2)

        # Dedented to 4 spaces (inside ac_ctx) so BOTH R == 0 AND R > 0 CUDA inference & training use fused_gmoe_fs_route (#1637 #5)!
        if (
            fg_weights is None
            and z_pre.is_cuda
            and fdt == torch.float32
            and not _is_fake_or_compiling(z_pre)
            and torch.cuda.is_available()
            and isinstance(t_tot, int)
            and isinstance(B, int)
        ):
            _frs = _import_moe_bench_submodule("kernels.fused_router_sort")
            fused_counting_sort_route_meta = _frs.fused_counting_sort_route_meta
            fused_gmoe_fs_route = _frs.fused_gmoe_fs_route

            with torch.cuda.device(dev):
                if R == 0:
                    l4 = logits.reshape(B * Tf, N_frame, g, n)
                    rr = fused_gmoe_fs_route(
                        l4, fm, tk,
                        tok_bias=tok_bias, frame_bias=frame_bias, norm_topk=norm_topk,
                        aux_coef_base=aux_coef_base, recalibrate_aux=recalibrate_aux,
                        compute_sort=compute_sort, sort_compact=sort_compact,
                    )
                    rr["z_out"] = z_out
                    if with_metrics or tok_bias is not None:
                        metrics, tok_miss = _compute_logits_metrics(
                            l4.detach(), B=B, Tf=Tf, N_frame=N_frame, active_experts=rr["active_experts"],
                        )
                        assert tok_miss is not None
                        rr["subset_miss_rate"] = tok_miss.mean()
                        rr["subset_miss_count"] = (tok_miss * float(g)).round().to(torch.int64).sum()
                        if with_metrics:
                            rr["mean_pmax"] = metrics[0]
                            rr["router_entropy"] = metrics[1]
                            rr["token_subset_miss"] = tok_miss
                            rr["subset_churn"] = _compute_subset_churn(rr["active_experts"], B, Tf, g, fm)
                    if compute_sort:
                        _stamp_trusted_sorted_sig(rr, n_pg=n)
                    return rr

                # R > 0: run zero-HBM-probs Triton fused_gmoe_fs_route on all B*Tf*N_frame spatial tokens + stitch R prefix!
                logits_4 = logits.reshape(B, L_tot, g, n)
                l4_sp = logits_4[:, R:, :, :].reshape(B * Tf, N_frame, g, n).contiguous()
                rr_sp = fused_gmoe_fs_route(
                    l4_sp, fm, tk,
                    tok_bias=tok_bias, frame_bias=frame_bias, norm_topk=norm_topk,
                    aux_coef_base=0.0, recalibrate_aux=False, compute_sort=False,
                )
                logits_pre = logits_4[:, :R, :, :]
                lse_pre = torch.logsumexp(logits_pre, dim=-1)
                probs_pre = torch.softmax(logits_pre, dim=-1)
                active_0 = rr_sp["active_experts"].view(B, Tf, g, fm)[:, 0:1, :, :].long()
                id_ord_0 = torch.argsort(active_0, dim=-1, stable=True)
                a_asc_0 = active_0.gather(-1, id_ord_0)
                a_asc_pre = a_asc_0.expand(B, R, g, fm)
                p_pre_asc = probs_pre.gather(-1, a_asc_pre)
                b_tok_0 = (
                    tok_bias.detach().to(fdt).view(1, 1, g, n).expand(B, 1, g, n).gather(-1, a_asc_0)
                    if tok_bias is not None else None
                )
                sel_pre = p_pre_asc.detach() if b_tok_0 is None else (p_pre_asc.detach() + b_tok_0)
                pick_pre = _stable_topk_idx(sel_pre, tk)
                loc_pre = a_asc_pre.gather(-1, pick_pre)
                c_loc_pre = id_ord_0.expand(B, R, g, fm).gather(-1, pick_pre)
                gate_pre = p_pre_asc.gather(-1, pick_pre)
                if norm_topk:
                    gate_pre = gate_pre / gate_pre.sum(dim=-1, keepdim=True).clamp_min(1e-20)
                goff_n_i32 = (torch.arange(g, device=dev, dtype=torch.int64) * n).to(torch.int32).view(1, 1, g, 1)
                goff_m_i32 = (torch.arange(g, device=dev, dtype=torch.int64) * fm).to(torch.int32).view(1, 1, g, 1)
                gidx_pre = loc_pre.to(torch.int32) + goff_n_i32
                cidx_pre = c_loc_pre.to(torch.int32) + goff_m_i32
                global_idx = torch.cat((gidx_pre, rr_sp["global_idx"].view(B, Tf * N_frame, g, tk)), dim=1).reshape(t_tot * g, tk).contiguous()
                compact_idx = torch.cat((cidx_pre, rr_sp["compact_idx"].view(B, Tf * N_frame, g, tk)), dim=1).reshape(t_tot * g, tk).contiguous()
                gate_flat = torch.cat((gate_pre, rr_sp["gate"].view(B, Tf * N_frame, g, tk)), dim=1).reshape(t_tot * g, tk).contiguous()
                lse_all = torch.cat((lse_pre, rr_sp["lse"].view(B, Tf * N_frame, g)), dim=1).reshape(t_tot * g).contiguous()
                pre_fl = gidx_pre.reshape(-1).long()
                pre_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, pre_fl, torch.ones_like(pre_fl)).view(g, n)
                tok_counts = rr_sp["tok_counts"] + pre_counts
                coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
                if coef > 0.0:
                    if t_tot > 0:
                        p_sum_all = probs_pre.sum(dim=(0, 1)) + rr_sp["frame_pbar"].sum(dim=0) * float(N_frame)
                        aux = (coef * float(n)) * ((tok_counts.to(fdt) / float(t_tot)) * (p_sum_all / float(t_tot))).sum()
                    else:
                        aux = (probs_pre.sum() + gate_flat.sum()) * 0.0
                else:
                    aux = gate_flat.new_zeros(())
                out_r: dict[str, Any] = {
                    "z_out": z_out,
                    "global_idx": global_idx,
                    "compact_idx": compact_idx,
                    "active_experts": rr_sp["active_experts"],
                    "gate": gate_flat,
                    "lse": lse_all,
                    "frame_pbar": rr_sp["frame_pbar"],
                    "tok_counts": tok_counts,
                    "frame_counts": rr_sp["frame_counts"],
                    "aux_loss": aux,
                    "subset_miss_count": rr_sp["subset_miss_count"],
                    "subset_miss_rate": rr_sp["subset_miss_rate"],
                    "subset_churn": _compute_subset_churn(rr_sp["active_experts"], B, Tf, g, fm),
                }
                if with_metrics or tok_bias is not None:
                    m_sp, tok_miss = _compute_logits_metrics(
                        l4_sp.detach(), B=B, Tf=Tf, N_frame=N_frame, active_experts=rr_sp["active_experts"],
                    )
                    assert tok_miss is not None
                    out_r["subset_miss_rate"] = tok_miss.mean()
                    out_r["subset_miss_count"] = (tok_miss * float(g)).round().to(torch.int64).sum()
                    if with_metrics:
                        pf_pre = probs_pre.detach().float()
                        pmax_pre = pf_pre.max(dim=-1).values.sum()
                        ent_pre = -(pf_pre * pf_pre.clamp_min(1e-20).log()).sum(dim=-1).sum()
                        n_sp = float(B * Tf * N_frame * g)
                        n_all = float(t_tot * g)
                        out_r["mean_pmax"] = (m_sp[0] * n_sp + pmax_pre) / n_all
                        out_r["router_entropy"] = (m_sp[1] * n_sp + ent_pre) / n_all
                        out_r["token_subset_miss"] = tok_miss
                if compute_sort:
                    is_compact = bool(sort_compact and B * Tf == 1)
                    idx_s = compact_idx if is_compact else global_idx
                    e_s = g * fm if is_compact else g * n
                    perm, st, ss, inv, offs, c32 = fused_counting_sort_route_meta(idx_s, e_s)
                    out_r.update(
                        sort_is_compact=is_compact, sort_num_experts=e_s,
                        perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=c32,
                        _gmoe_internal_fresh_sort=True,
                    )
                    _stamp_trusted_sorted_sig(out_r, n_pg=n)
                return out_r

        # General exact path with causal Frame-0 prefix tokens AND optional prompt-weighted fg_weights q_t
        logits_4_all = logits.reshape(B, L_tot, g, n)
        lse_all = torch.logsumexp(logits, dim=-1).reshape(t_tot * g).contiguous()
        probs_all = torch.softmax(logits_4_all, dim=-1)
        probs_sp = probs_all[:, R:, :, :].reshape(B, Tf, N_frame, g, n)
        p_bar = probs_sp.mean(dim=2)  # [B, Tf, G, N] — keep differentiable (#1545 :1673)!
        p_bar_det = p_bar.detach()
        if fg_weights is not None:
            # #1197/#1198/#1549 §2c prompt-weighted affinity: 0.5*pbar + 0.5*(sum_t q_t p_t / sum_t q_t) when q_sum > 1e-12
            q = fg_weights.detach().to(fdt).reshape(B, Tf, N_frame, 1, 1).clamp_min(0.0)
            q_sum = q.sum(dim=2)  # [B, Tf, 1, 1]
            p_fg = (q * probs_sp.detach()).sum(dim=2) / q_sum.clamp_min(1e-12)
            score_f = torch.where(q_sum > 1e-12, 0.5 * p_bar_det + 0.5 * p_fg, p_bar_det)
        else:
            score_f = p_bar_det
        if frame_bias is not None:
            score_f = score_f + frame_bias.detach().to(fdt).view(1, 1, g, n)
        # Keep active in descending frame-affinity order + break token ties by lowest global ID (#1545 :1686, :1731)
        active = _stable_topk_idx(score_f, fm)  # [B, Tf, G, M]
        id_order_f = torch.argsort(active, dim=-1, stable=True)  # [B, Tf, G, M] (1024x smaller than [B, Tf, N_frame, G, M]!)
        a_asc = active.gather(-1, id_order_f)  # [B, Tf, G, M] sorted ascending by global ID
        b_tok_asc = (
            tok_bias.detach().to(fdt).view(1, 1, g, n).expand(B, Tf, g, n).gather(-1, a_asc)
            if tok_bias is not None else None
        )
        a_sp_asc = a_asc.unsqueeze(2).expand(B, Tf, N_frame, g, fm)
        p_sp_asc = probs_sp.gather(-1, a_sp_asc)
        sel_sp_asc = p_sp_asc.detach() if b_tok_asc is None else (p_sp_asc.detach() + b_tok_asc.unsqueeze(2))
        pick_sp = _stable_topk_idx(sel_sp_asc, tk)
        idx_sp = a_sp_asc.gather(-1, pick_sp).reshape(B, Tf * N_frame, g, tk)
        gate_sp = p_sp_asc.gather(-1, pick_sp).reshape(B, Tf * N_frame, g, tk)
        cidx_sp = id_order_f.unsqueeze(2).expand(B, Tf, N_frame, g, fm).gather(-1, pick_sp).reshape(B, Tf * N_frame, g, tk)

        if R > 0:
            probs_pre = probs_all[:, :R, :, :]
            a_pre_asc = a_asc[:, 0:1, :, :].expand(B, R, g, fm)
            p_pre_asc = probs_pre.gather(-1, a_pre_asc)
            sel_pre_asc = p_pre_asc.detach() if b_tok_asc is None else (p_pre_asc.detach() + b_tok_asc[:, 0:1, :, :])
            pick_pre = _stable_topk_idx(sel_pre_asc, tk)
            idx_pre = a_pre_asc.gather(-1, pick_pre)
            gate_pre = p_pre_asc.gather(-1, pick_pre)
            cidx_pre = id_order_f[:, 0:1, :, :].expand(B, R, g, fm).gather(-1, pick_pre)
            loc_all = torch.cat((idx_pre, idx_sp), dim=1)
            gate_all = torch.cat((gate_pre, gate_sp), dim=1)
            cidx_all = torch.cat((cidx_pre, cidx_sp), dim=1)
        else:
            loc_all, gate_all, cidx_all = idx_sp, gate_sp, cidx_sp

        if norm_topk:
            gate_all = gate_all / gate_all.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        goff_n = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, 1, g, 1)
        goff_m = (torch.arange(g, device=dev, dtype=torch.int64) * fm).view(1, 1, g, 1)
        global_idx = (loc_all + goff_n).to(torch.int32).reshape(t_tot * g, tk).contiguous()
        compact_idx = (cidx_all + goff_m).to(torch.int32).reshape(t_tot * g, tk).contiguous()
        gate_flat = gate_all.reshape(t_tot * g, tk).contiguous()
        active_i32 = active.reshape(B * Tf, g, fm).to(torch.int32).contiguous()

        tfl = global_idx.reshape(-1).long()
        tok_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, tfl, torch.ones_like(tfl)).view(g, n)
        ffl = (active + goff_n).reshape(-1).long()
        frame_counts = torch.zeros(g * n, device=dev, dtype=torch.int64).scatter_add_(0, ffl, torch.ones_like(ffl)).view(g, n)
        coef = (float(aux_coef_base) / math.sqrt(float(max(g, 1)))) if recalibrate_aux else float(aux_coef_base)
        if coef > 0.0:
            if isinstance(t_tot, int):
                aux = (
                    (coef * float(n)) * ((tok_counts.to(fdt) / float(t_tot)) * probs_all.reshape(t_tot, g, n).mean(0)).sum()
                    if t_tot > 0
                    else (probs_all.sum() + gate_flat.sum()) * 0.0
                )
            else:
                aux = (coef * float(n)) * ((tok_counts.to(fdt) / t_tot) * probs_all.reshape(t_tot, g, n).mean(0)).sum()
        else:
            aux = gate_flat.new_zeros(())
        with torch.no_grad():
            pf_all = probs_all.detach().float()
            mean_pmax = pf_all.max(dim=-1).values.mean()
            router_entropy = -(pf_all * pf_all.clamp_min(1e-20).log()).sum(dim=-1).mean()
            logits_sp = logits_4_all.detach()[:, R:, :, :].reshape(B, Tf, N_frame, g, n)
            top1_sp = logits_sp.argmax(dim=-1, keepdim=True)
            miss_sp = ~(top1_sp == active.unsqueeze(2)).any(dim=-1)
            subset_miss_count = miss_sp.to(torch.int64).sum()
            token_subset_miss = miss_sp.float().mean(dim=-1)
            subset_miss_rate = token_subset_miss.mean()
            subset_churn = _compute_subset_churn(active_i32, B, Tf, g, fm)

        out: dict[str, Any] = {
            "z_out": z_out,
            "global_idx": global_idx,
            "compact_idx": compact_idx,
            "active_experts": active_i32,
            "gate": gate_flat,
            "lse": lse_all,
            "frame_pbar": p_bar.reshape(B * Tf, g, n).contiguous(),
            "tok_counts": tok_counts,
            "frame_counts": frame_counts,
            "aux_loss": aux,
            "subset_miss_count": subset_miss_count,
            "subset_miss_rate": subset_miss_rate,
            "token_subset_miss": token_subset_miss,
            "subset_churn": subset_churn,
            "mean_pmax": mean_pmax,
            "router_entropy": router_entropy,
        }
        if compute_sort:
            fused_counting_sort_route_meta = _import_moe_bench_submodule("kernels.fused_router_sort").fused_counting_sort_route_meta

            is_compact = bool(sort_compact and isinstance(B, int) and B * Tf == 1)
            idx_s = compact_idx if is_compact else global_idx
            e_s = g * fm if is_compact else g * n
            with _cuda_device_ctx(dev, idx_s):
                perm, st, ss, inv, offs, c32 = fused_counting_sort_route_meta(idx_s, e_s)
            out.update(
                sort_is_compact=is_compact, sort_num_experts=e_s,
                perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=c32,
                _gmoe_internal_fresh_sort=True,
            )
            _stamp_trusted_sorted_sig(out, n_pg=n)
        return out


__all__ = [
    "NS",
    "NORM_GLOBAL",
    "NORM_MODES",
    "NORM_NONE",
    "NORM_PER_GROUP",
    "clear_router_prologue_caches",
    "fused_rmsnorm_gmoe_fs_router",
    "fused_rmsnorm_grouped_router",
    "get_router_prologue_compiled_kernels",
]
