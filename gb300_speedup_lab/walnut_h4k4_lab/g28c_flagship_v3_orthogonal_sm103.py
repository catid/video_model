#!/usr/bin/env python3
"""Wave G28-C1: Flagship-v3 400M orthogonal sm_103a speedups (beyond G27 + G28-A1), cleanroom drop-in.

Profile-first (FV3 400M `2H:2G:4A`, `d_ff=384`, `d_g=512`, 1024:16, mbs2/ga2, full G27 + G28-A1 stack): the routed
GMoE expert backward (`second_opt.vos.gmoe.expert_ops.expert_ffn_fast_bwd`, the `_should_use_gmm_fast` branch taken by
all 4 GMoE layers: E=256 experts, R=2,097,408 routed rows, Dout=512, F=384, 7.9x max/mean expert skew) costs
~177 ms/step in two Triton kernels that run at 4-8% of the GB300 tensor-core peak:

  * `triton_grouped.wgrad_exact` (`_wgrad_exact_kernel`, dW2 5.2 ms + dW1 9.6 ms per layer-microstep);
  * `triton_grouped.gather_dau_dswiglu_fast` (`_fast_dau_chunked_kernel` + `_dgate_reduce_scatter_kernel`, 9.4 ms).

This module replaces both, *bit-identically* (every output bit of dW1 / dW2 / dH / Aw / src_w2 / dgate is equal on every
tested geometry, adversarial input and the real FV3 call; for dgate this relies on the epilogue's 64-column partial-sum
reduction order matching the reference's, see `G28C_DGATE_NOTE`), by:

  T-5 (skew-aware wgrad): Walnut's audited warp-specialized tcgen05 gather-fused K-grouped wgrad
      (`sm103_speedups.g14_gmoe_wgrad_gather_v2_sm103`, LPT expert order, 1 CTA/SM, FP32 out, 0 atomics / split-K).
      Its per-element instruction sequence (128x128x64 tcgen05, k-chunks in row order) equals `_wgrad_exact_kernel`'s,
      so outputs are bitwise equal.  The one semantic difference -- `wgrad_exact` zeroes BOTH operands of a dead row
      (src < 0) while G14 zero-fills only the gathered operand -- is closed by a provenance gate: the G14 path is only
      taken for (src_w2, Aw / dH, offs) triples emitted by this module's dAu kernel (identity + `_version` checked),
      whose dead rows are exact +0 in Aw and dH by construction.  Any other call falls through to the original.
  T-4 (dAu + dSwiGLU): Walnut's persistent tcgen05 gather dAu (`g14_gmoe_bwd_sm103.launch_dau32`, FP32 dAu written
      into the dH allocation exactly like G8) + a new Triton epilogue that reproduces `_fast_dau_chunked_kernel`'s
      element math verbatim (dead-row detection via a per-token nonzero bitmap, gate[src*K+slot], dSwiGLU, Aw, src_w2,
      64-column dgate partials), in place over the dH bytes (all loads of a CTA's rows precede a CTA barrier, then the
      stores; rows never straddle CTAs), followed by the unchanged `_dgate_reduce_scatter_kernel`.

T-1 (`acv_q2_sm103` BT-chunked tcgen05): not on the gemini1 stack (AnchorCV runs G25-B2 `_g25_acv_*`, ~25 ms/step);
T-3 / T-6 (yg_softcap / v_rmsnorm fusions): already landed by G28-A1 (`_g28_yg_softcap_*`, `_g28_v_rmsnorm_*`);
T-7 (8-GPU ZeRO-1 opt-step fallback): multi-GPU only (opt step is 9 ms/step on 1 GPU).  See the bench JSON.

Install: `h = install_g28c1(model)` (process-wide, refcounted, reversible; patches the two `triton_grouped` module
attributes, which `expert_ops` imports lazily at call time); `h.uninstall()`.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import hashlib
import os
import sys
import threading
import types
import weakref
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

_HERE = Path(__file__).resolve().parent
OWN_FILES = ("g28c_flagship_v3_orthogonal_sm103.py", "tests/test_g28c_flagship_v3_orthogonal_sm103.py")
AUDITED_CC = (10, 3)
G28C_DGATE_NOTE = ("dgate = sum over F/64 chunk partials (same chunking, same sequential chunk order, same reduce-scatter "
                   "kernel as the reference); each partial is a 64-term FP32 tl.sum whose association order follows the "
                   "Triton layout: with the shipped epilogue config (8 rows x 4 warps) it is bitwise equal to the "
                   "reference (re-verified by the parity gate); other configs can differ by a few FP32 ULPs")

_TG_MOD = "second_opt.vos.gmoe.triton_grouped"
_G14W_MOD = "second_opt.vos.sm103_speedups.g14_gmoe_wgrad_gather_v2_sm103"
_G14B_MOD = "second_opt.vos.sm103_speedups.g14_gmoe_bwd_sm103"


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


G28C1_STATS: dict[str, int] = {}
_SLOCK = threading.Lock()


def _stat(key: str, n: int = 1) -> None:
    if not torch.compiler.is_compiling():
        with _SLOCK:
            G28C1_STATS[key] = G28C1_STATS.get(key, 0) + n


def reset_g28c1_stats() -> None:
    with _SLOCK:
        G28C1_STATS.clear()


# =====================================================================================================================
# Triton kernels
# =====================================================================================================================


@triton.jit(do_not_specialize=["S", "D", "stride_dy"])
def _g28c_rownz_kernel(dy_ptr, nz_ptr, S, D, stride_dy, BR: tl.constexpr, BD: tl.constexpr):
    """nz[s] = any(dy[s, :] != 0) (NaN counts as nonzero), == `_fast_dau_chunked_kernel`'s `dy_nz` per gathered row."""
    pid = tl.program_id(0)
    rows = pid.to(tl.int64) * BR + tl.arange(0, BR).to(tl.int64)
    rm = rows < S
    nz = tl.zeros([BR], dtype=tl.int32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        v = tl.load(dy_ptr + rows[:, None] * stride_dy + cols[None, :], mask=rm[:, None] & (cols < D)[None, :],
                    other=0.0)
        nz = nz | tl.max((v != 0.0).to(tl.int32), axis=1)
    tl.store(nz_ptr + rows, nz.to(tl.int8), mask=rm)


@triton.jit(do_not_specialize=["E", "Rd"])
def _g28c_lpt_order_kernel(offs_ptr, order_ptr, E, Rd, BI: tl.constexpr, BJ: tl.constexpr):
    """order = experts by clamped row count, descending, stable (== G14 `_lpt_order`): rank_i = #{j: c_j > c_i} +
    #{j < i: c_j == c_i}; order[rank_i] = i.  A permutation for ANY offs (ties broken by index); 0 atomics."""
    pid = tl.program_id(0)
    i = pid * BI + tl.arange(0, BI)
    im = i < E
    oi = tl.minimum(tl.maximum(tl.load(offs_ptr + i, mask=im, other=0), 0), Rd)
    pi = tl.minimum(tl.maximum(tl.load(offs_ptr + i - 1, mask=im & (i > 0), other=0), 0), Rd)
    ci = tl.maximum(oi - pi, 0)
    rank = tl.zeros([BI], dtype=tl.int32)
    for j0 in range(0, E, BJ):
        j = j0 + tl.arange(0, BJ)
        jm = j < E
        oj = tl.minimum(tl.maximum(tl.load(offs_ptr + j, mask=jm, other=0), 0), Rd)
        pj = tl.minimum(tl.maximum(tl.load(offs_ptr + j - 1, mask=jm & (j > 0), other=0), 0), Rd)
        cj = tl.maximum(oj - pj, 0)
        before = (cj[None, :] > ci[:, None]) | ((cj[None, :] == ci[:, None]) & (j[None, :] < i[:, None]))
        rank += tl.sum((before & jm[None, :]).to(tl.int32), axis=1)
    tl.store(order_ptr + rank, i, mask=im)


@triton.jit
def _g28c_epi_load(dh_ptr, h_ptr, rows64, rm, FDIM: tl.constexpr, C0: tl.constexpr, NC: tl.constexpr):
    """Load dAu fp32 / gate pre-act / up pre-act for 64-column chunks [C0, C0 + NC) of the CTA's rows (no column mask:
    FDIM % 64 == 0, so every load is a full, vectorizable row segment)."""
    cc = C0 + tl.arange(0, NC)
    n = cc[None, :, None] * 64 + tl.arange(0, 64)[None, None, :]
    om = rm[:, None, None] & (n >= 0)
    r3 = rows64[:, None, None]
    d32_ptr = dh_ptr.to(tl.pointer_type(tl.float32))
    acc = tl.load(d32_ptr + r3 * FDIM + n, mask=om, other=0.0)
    hp = h_ptr + r3 * (2 * FDIM) + n
    g = tl.load(hp, mask=om, other=0.0).to(tl.float32)
    u = tl.load(hp + FDIM, mask=om, other=0.0).to(tl.float32)
    return acc, g, u


@triton.jit
def _g28c_epi_store(acc, g, u, dh_ptr, aw_ptr, dgp_ptr, rows64, rm, row_dead, gr,
                    FDIM: tl.constexpr, NCH: tl.constexpr, C0: tl.constexpr, NC: tl.constexpr):
    """Verbatim `_fast_dau_chunked_kernel` (ACT == 0) element math + stores for chunks [C0, C0 + NC)."""
    cc = C0 + tl.arange(0, NC)
    n = cc[None, :, None] * 64 + tl.arange(0, 64)[None, None, :]
    om = rm[:, None, None] & (n >= 0)
    r3 = rows64[:, None, None]
    acc = tl.where(row_dead[:, None, None], 0.0, acc)
    gr3 = gr[:, None, None]
    gr0 = gr3 == 0.0
    da_ = tl.where(gr0 | (acc == 0.0), 0.0, acc * gr3)
    s_v = tl.sigmoid(g)
    silu = g * s_v
    a = silu * u
    dg_f = u * (s_v * (1.0 + g * (1.0 - s_v)))
    dg = tl.where((da_ == 0.0) | (dg_f == 0.0), 0.0, da_ * dg_f)
    du = tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu)
    dhp = dh_ptr + r3 * (2 * FDIM) + n
    tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=om)
    tl.store(dhp + FDIM, du.to(dh_ptr.dtype.element_ty), mask=om)
    a_rnd = a.to(dh_ptr.dtype.element_ty).to(tl.float32)
    aw_val = tl.where(gr0 | (a_rnd == 0.0), 0.0, a_rnd * gr3)
    tl.store(aw_ptr + r3 * FDIM + n, aw_val.to(aw_ptr.dtype.element_ty), mask=om)
    part = tl.sum(tl.where(om & (a_rnd != 0.0) & (acc != 0.0), acc * a_rnd, 0.0), axis=2)
    tl.store(dgp_ptr + rows64[:, None] * NCH + cc[None, :], tl.where(row_dead[:, None], 0.0, part),
             mask=rm[:, None] & (cc >= 0)[None, :])


@triton.jit(do_not_specialize=["S", "R", "E", "K_slots"])
def _g28c_dswiglu_epi_kernel(
    dh_ptr, h_ptr, aw_ptr, dgp_ptr, srcw2_ptr, srcg_ptr, g01_ptr,
    src_ptr, slot_ptr, gate_ptr, nz_ptr, offs_ptr, te_ptr, ts_ptr,
    S, R, E, K_slots,
    FDIM: tl.constexpr, NCH: tl.constexpr, NA: tl.constexpr, NB: tl.constexpr, BR: tl.constexpr, SUB: tl.constexpr,
):
    """In-place dSwiGLU epilogue over FP32 dAu stored in the dH bytes (row r: dAu fp32 [F] == dH bf16 [2F]).

    Element math is a verbatim copy of `triton_grouped._fast_dau_chunked_kernel` (ACT == 0).  Rows are visited over the
    same production 128-row tile map the dAu kernel used (so exactly the rows it wrote); every CTA owns whole rows, loads
    all of them, barriers, then stores (cross-thread WAR safety for the aliased bytes).  No early exit before the
    barrier (padding tiles run fully masked)."""
    pid = tl.program_id(0)
    tile = pid // SUB
    sub = pid - tile * SUB
    e = tl.load(te_ptr + tile)
    e_ok = (e >= 0) & (e < E)
    e_c = tl.where(e_ok, e, 0)
    r0 = tl.minimum(tl.maximum(tl.load(ts_ptr + tile), 0), R)
    r1 = tl.minimum(tl.maximum(tl.load(offs_ptr + e_c), r0), R)
    rows = r0 + sub * BR + tl.arange(0, BR)
    rm = e_ok & (rows >= 0) & (rows < r1) & (rows < R)
    rows64 = rows.to(tl.int64)
    src32 = tl.load(src_ptr + rows64, mask=rm, other=-1)
    slot32 = tl.load(slot_ptr + rows64, mask=rm, other=-1)
    valid_r = rm & (src32 >= 0) & (src32 < S) & (slot32 >= 0) & (slot32 < K_slots)
    src = tl.where(valid_r, src32, 0).to(tl.int64)
    slot64 = tl.where(valid_r, slot32, 0).to(tl.int64)
    g_idx = src * (tl.full((), 0, tl.int64) + K_slots) + slot64
    nzr = tl.load(nz_ptr + src, mask=valid_r, other=0)
    row_dead = (nzr == 0) | (~valid_r)
    gr = tl.where(row_dead, 0.0, tl.load(gate_ptr + g_idx, mask=valid_r, other=0.0).to(tl.float32))
    live = (gr != 0.0) & (~row_dead)
    acc_a, g_a, u_a = _g28c_epi_load(dh_ptr, h_ptr, rows64, rm, FDIM, 0, NA)
    if NB > 0:
        acc_b, g_b, u_b = _g28c_epi_load(dh_ptr, h_ptr, rows64, rm, FDIM, NA, NB)
    tl.debug_barrier()  # every dAu fp32 load of this CTA's rows is complete before any dH bf16 store overwrites them
    tl.store(srcw2_ptr + rows64, tl.where(live, src32, -1), mask=rm)
    tl.store(srcg_ptr + rows64, tl.where(live, src32, 0), mask=rm)
    tl.store(g01_ptr + rows64, tl.where(live, 1.0, 0.0), mask=rm)
    _g28c_epi_store(acc_a, g_a, u_a, dh_ptr, aw_ptr, dgp_ptr, rows64, rm, row_dead, gr, FDIM, NCH, 0, NA)
    if NB > 0:
        _g28c_epi_store(acc_b, g_b, u_b, dh_ptr, aw_ptr, dgp_ptr, rows64, rm, row_dead, gr, FDIM, NCH, NA, NB)


# =====================================================================================================================
# Provenance registry: (src_w2, Aw, dH, offs) emitted by our dAu kernel
# =====================================================================================================================


class _DauRecord:
    __slots__ = ("src_ref", "aw_ref", "dh_ref", "offs_ref", "v_src", "v_aw", "v_dh", "v_offs", "src_g", "g01", "order",
                 "S", "R", "E", "F", "dout", "stream_id", "device", "capture_id", "__weakref__")


_CUDART_CAP_INFO: Any = None


def _stream_capture_id(stream_ptr: int) -> Any:
    """Return `None` when the active device's current stream is NOT capturing, else a per-capture-session identifier
    (`int > 0` from `cudaStreamGetCaptureInfo` on initialized CUDA; `'mock_cap'` for uninitialized CPU mocks; `-1` on
    invalid/errored capture status so `_wgrad_fast` fails closed).  Caller MUST already hold `torch.cuda.device(dev)`."""
    if not torch.cuda.is_current_stream_capturing():
        return None
    if not torch.cuda.is_initialized():
        return "mock_cap"
    global _CUDART_CAP_INFO
    if _CUDART_CAP_INFO is None:
        try:
            fn = ctypes.CDLL(None).cudaStreamGetCaptureInfo
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulonglong),
                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            _CUDART_CAP_INFO = fn
        except Exception:
            _CUDART_CAP_INFO = False
    if not _CUDART_CAP_INFO:
        return -1
    st, cid = ctypes.c_int(0), ctypes.c_ulonglong(0)
    rc = _CUDART_CAP_INFO(ctypes.c_void_p(int(stream_ptr)), ctypes.byref(st), ctypes.byref(cid), None, None, None, None)
    return int(cid.value) if (rc == 0 and st.value == 1 and cid.value > 0) else -1


_REG: dict[int, _DauRecord] = {}
_RLOCK = threading.Lock()
_REG_MAX = 64
_DROPS: collections.deque = collections.deque()   # filled by GC finalizers (lock-free), drained under _RLOCK


def _reg_drop(key: int, rec_ref: Any) -> None:
    """weakref.finalize callback: may run inside cyclic GC at ANY allocation point (even while `_RLOCK` is held by
    this thread), so it never takes a lock and never touches `_REG`; deque.append is atomic."""
    _DROPS.append((key, rec_ref))


def _drain_locked() -> None:
    while True:
        try:
            key, rec_ref = _DROPS.popleft()
        except IndexError:
            return
        cur = _REG.get(key)
        if cur is not None and cur is rec_ref():
            del _REG[key]


def _register(src_w2, aw, dh, offs, src_g, g01, order, s, r, e, f, dout) -> None:
    if torch.compiler.is_compiling() or any(t.is_inference() for t in (src_w2, aw, dh, offs)):
        return  # inference tensors carry no version counter -> never trusted (the wgrad call takes the original path)
    rec = _DauRecord()
    rec.src_ref, rec.aw_ref, rec.dh_ref, rec.offs_ref = (weakref.ref(src_w2), weakref.ref(aw), weakref.ref(dh),
                                                         weakref.ref(offs))
    rec.v_src, rec.v_aw, rec.v_dh, rec.v_offs = src_w2._version, aw._version, dh._version, offs._version
    rec.src_g, rec.g01, rec.order = src_g, g01, order
    rec.S, rec.R, rec.E, rec.F, rec.dout = int(s), int(r), int(e), int(f), int(dout)
    rec.device = src_w2.device
    if src_w2.is_cuda:
        with torch.cuda.device(src_w2.device):
            rec.stream_id = torch.cuda.current_stream(src_w2.device).cuda_stream
            rec.capture_id = _stream_capture_id(rec.stream_id)
    else:
        rec.stream_id, rec.capture_id = None, None
    key = id(src_w2)
    with _RLOCK:
        _drain_locked()
        if len(_REG) >= _REG_MAX:
            for k in list(_REG.keys())[: len(_REG) - _REG_MAX + 1]:   # snapshot first: no iteration during mutation
                _REG.pop(k, None)
        _REG[key] = rec
    weakref.finalize(src_w2, _reg_drop, key, weakref.ref(rec))


def _lookup(src: torch.Tensor) -> _DauRecord | None:
    if src.is_inference():
        return None
    with _RLOCK:
        _drain_locked()
        rec = _REG.get(id(src))
    if rec is None or rec.src_ref() is not src or src._version != rec.v_src:
        return None
    return rec


def registry_size() -> int:
    with _RLOCK:
        _drain_locked()
        return len(_REG)


# =====================================================================================================================
# Fast paths
# =====================================================================================================================

try:  # bound at import (no dynamic imports on the compile path); None on trees without the GMoE package
    import second_opt.vos.gmoe.triton_grouped as _TG0  # noqa: E402
except Exception:  # pragma: no cover - incompatible tree (e.g. b300_400m_scratch/src)
    _TG0 = None


def _mods() -> tuple[Any, Any, Any]:
    import importlib

    return (importlib.import_module(_TG_MOD), importlib.import_module(_G14W_MOD), importlib.import_module(_G14B_MOD))


def _orig_fn(name: str) -> Any:
    """The original `triton_grouped` function (recorded at install; the live module attribute when never installed)."""
    o = _ORIG.get(name)
    if o is not None:
        return o
    return getattr(_TG0, name) if _TG0 is not None else getattr(_mods()[0], name)


def _inert() -> bool:
    """True after an install -> buried uninstall: a foreign wrapper still forwards to us, but we must be inactive."""
    return bool(_ORIG) and _ISTATE["refs"] <= 0


def _cc_ok(dev: torch.device) -> bool:
    return torch.cuda.get_device_capability(dev) == AUDITED_CC


def _plain(t: Any) -> bool:
    """A real, dense CUDA tensor we may hand to raw kernels (plain Tensor / Parameter; no zerotensor / neg / conj)."""
    return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_cuda and t.layout == torch.strided
            and not t.is_neg() and not t.is_conj() and not t._is_zerotensor())


def _g14_rows_ok(t: torch.Tensor) -> bool:
    """Row-gathered G14 operand: unit column stride, 16-element (32 B) row stride, 16 B base (cp.async 16 B lanes).
    Checked explicitly because `is_contiguous()` ignores the dim-0 stride when shape[0] == 1."""
    return t.dim() == 2 and t.stride(1) == 1 and t.stride(0) % 16 == 0 and t.data_ptr() % 16 == 0


def _dau_fast_ok(dy, src, slot, w2, offs, h, gate, s, k_slots, act) -> bool:
    if torch.compiler.is_compiling() or act != 0:
        return False
    ts = (dy, src, slot, w2, offs, h, gate)
    if not all(_plain(t) for t in ts):
        return False
    dev = h.device
    if any(t.device != dev for t in ts) or not _cc_ok(dev):
        return False
    if not (dy.dtype == w2.dtype == h.dtype == torch.bfloat16 and gate.dtype in (torch.float32, torch.bfloat16,
                                                                                  torch.float16)):
        return False
    if not (src.dtype == slot.dtype == offs.dtype == torch.int32 and src.dim() == slot.dim() == offs.dim() == 1):
        return False
    if not (src.is_contiguous() and slot.is_contiguous() and offs.is_contiguous()):
        return False
    if w2.dim() != 3 or h.dim() != 2 or dy.dim() != 2 or not _g14_rows_ok(dy):
        return False
    e, dout, f = (int(v) for v in w2.shape)
    r = int(src.numel())
    if not (1 <= e <= 65535 and int(offs.numel()) == e and slot.numel() == r and r >= 1):
        return False
    if f % 128 or not 128 <= f <= 512 or tuple(h.shape) != (r, 2 * f) or not h.is_contiguous():
        return False
    if int(dy.shape[1]) != dout or int(s) != int(dy.shape[0]) or int(s) < 1 or int(k_slots) < 1:
        return False
    if gate.numel() != int(s) * int(k_slots) or not w2.is_contiguous():
        return False
    if r >= 2 ** 31 - 4096 or int(s) * int(k_slots) >= 2 ** 31 - 1 or int(s) >= 2 ** 31 - 1:
        return False
    _, _, G14B = _mods()
    return bool(G14B.dau32_supported(dy, w2))


_EPI_CFG = {"BR": 8, "num_warps": 4}   # swept on the real FV3 call: (4|8|16|32 rows) x (4|8 warps); 8 x 4 is fastest


def _materialize(t: Any) -> Any:
    """ZeroTensor -> real zeros, neg / conj views -> resolved (raw kernels read storage and ignore these flags);
    any tensor whose innermost stride is not 1 -> contiguous copy (every raw kernel here and in `triton_grouped`
    assumes unit column / element stride).  Applies to Parameters and other Tensor subclasses too."""
    if not isinstance(t, torch.Tensor):
        return t
    if t._is_zerotensor():
        return torch.zeros(t.shape, dtype=t.dtype, device=t.device)
    if t.is_neg():
        t = t.resolve_neg()
    if t.is_conj():
        t = t.resolve_conj()
    if t.dim() >= 1 and t.numel() > 1 and t.stride(-1) != 1:
        t = t.contiguous()
    return t


def _needs_materialize(*ts: Any) -> bool:
    return any(isinstance(t, torch.Tensor) and (t._is_zerotensor() or t.is_neg() or t.is_conj()
                                                or (t.dim() >= 1 and t.numel() > 1 and t.stride(-1) != 1)) for t in ts)


def _dev_ctx(*ts: Any) -> Any:
    for t in ts:
        if isinstance(t, torch.Tensor) and t.is_cuda:
            return torch.cuda.device(t.device)
    return contextlib.nullcontext()


def g28c_gather_dau_dswiglu_fast(dy, src, slot, w2, offs, h, gate, s: int, k_slots: int, act: int = 0):
    """Drop-in for `triton_grouped.gather_dau_dswiglu_fast` (same signature / outputs).

    Precondition inherited from the producer (`_route_meta_full` / fused router sort): `offs` is non-decreasing with
    offs[-1] <= R.  Malformed offs are memory-safe here (the tile map is built from clamp+cummax'ed offs, every kernel
    clamps rows to [0, R)) but, as with the original, their outputs are unspecified."""
    orig = _orig_fn("gather_dau_dswiglu_fast")
    if torch.compiler.is_compiling() or _inert():
        return orig(dy, src, slot, w2, offs, h, gate, s, k_slots, act=act)
    if _needs_materialize(dy, src, slot, w2, offs, h, gate):
        _stat("dau_materialized")
        dy, src, slot, w2, offs, h, gate = (_materialize(t) for t in (dy, src, slot, w2, offs, h, gate))
    if not _dau_fast_ok(dy, src, slot, w2, offs, h, gate, s, k_slots, act):
        _stat("dau_fallback")
        with _dev_ctx(h, dy):
            return orig(dy, src, slot, w2, offs, h, gate, s, k_slots, act=act)
    TG, _, G14B = _mods()
    dev = h.device
    r = int(src.numel())
    e, dout, f = (int(v) for v in w2.shape)
    nch = f // 64
    with torch.cuda.device(dev):
        dh = torch.empty((r, 2 * f), device=dev, dtype=h.dtype)
        aw = torch.empty((r, f), device=dev, dtype=h.dtype)
        dgate_out = torch.zeros((int(s), int(k_slots)), device=dev, dtype=torch.float32)
        src_w2 = torch.full((r,), -1, device=dev, dtype=torch.int32)
        offs_tm = torch.cummax(offs.clamp(0, r), 0).values.to(torch.int32).contiguous()
        te, ts = TG.build_tile_map(offs_tm, r, 128)
        if te.numel() == 0:                                     # == upstream's empty-tile-map branch
            dh.zero_()
            aw.zero_()
            _stat("dau_empty")
            return dh, aw, dgate_out, src_w2
        src_g = torch.zeros((r,), device=dev, dtype=torch.int32)
        g01 = torch.zeros((r,), device=dev, dtype=torch.float32)
        dgp = torch.empty((r, nch), device=dev, dtype=torch.float32)
        nz = torch.empty((int(s),), device=dev, dtype=torch.int8)
        order = torch.empty((e,), device=dev, dtype=torch.int32)
        gate_f32 = (gate if gate.dtype == torch.float32 else gate.float()).reshape(-1).contiguous()
        _g28c_rownz_kernel[(triton.cdiv(int(s), 32),)](dy, nz, int(s), dout, dy.stride(0), BR=32, BD=128,
                                                       num_warps=4)
        G14B.launch_dau32(dy, w2, offs, (te, ts), dh.view(torch.float32), src)
        na = 1 << (nch.bit_length() - 1)
        br, nw = _EPI_CFG["BR"], _EPI_CFG["num_warps"]
        sub = 128 // br
        _g28c_dswiglu_epi_kernel[(int(te.numel()) * sub,)](
            dh, h, aw, dgp, src_w2, src_g, g01, src, slot, gate_f32, nz, offs, te, ts,
            int(s), r, e, int(k_slots), FDIM=f, NCH=nch, NA=na, NB=nch - na, BR=br, SUB=sub, num_warps=nw,
        )
        TG._dgate_reduce_scatter_kernel[(triton.cdiv(r, 256),)](
            dgp, src, slot, offs, dgate_out, int(s), r, e, int(k_slots), nch,
            BLOCK_R=256, MAX_NCH=max(4, triton.next_power_of_2(nch)), num_warps=4,
        )
        _g28c_lpt_order_kernel[(triton.cdiv(e, 64),)](offs, order, e, r, BI=64, BJ=32, num_warps=4)
    _register(src_w2, aw, dh, offs, src_g, g01, order, s, r, e, f, dout)
    _stat("dau_fast")
    return dh, aw, dgate_out, src_w2


def _wgrad_fast(a, b, offs, e, src_a, src_b, out_dtype):
    """Returns the G14 result, or None when the call is not provably equivalent to `wgrad_exact`."""
    if torch.compiler.is_compiling() or out_dtype != torch.float32 or (src_a is None) == (src_b is None):
        return None
    src = src_a if src_a is not None else src_b
    if type(src) is not torch.Tensor:
        return None
    rec = _lookup(src)
    if rec is None:
        return None
    direct, gath = (b, a) if src_a is not None else (a, b)
    want = rec.aw_ref() if src_a is not None else rec.dh_ref()
    v_want = rec.v_aw if src_a is not None else rec.v_dh
    if want is None or direct is not want or direct._version != v_want:
        return None
    if rec.offs_ref() is not offs or offs._version != rec.v_offs or int(e) != rec.E:
        return None
    if not (_plain(gath) and _plain(direct) and gath.dtype == direct.dtype == torch.bfloat16):
        return None
    if gath.device != direct.device or direct.device != rec.device or gath.dim() != 2 or int(gath.shape[0]) < rec.S:
        return None
    if not _g14_rows_ok(gath) or int(direct.shape[0]) != rec.R or int(src.numel()) != rec.R:
        return None
    _, G14W, _ = _mods()
    with torch.cuda.device(direct.device):
        cur = torch.cuda.current_stream(direct.device)
        cur_cap = _stream_capture_id(cur.cuda_stream)
        if cur_cap is not None:
            # only a dAu captured in the EXACT SAME active capture session on the SAME stream may feed a captured G14
            # wgrad (its private buffers then live in that graph's pool and are recomputed on every replay)
            if cur_cap == -1 or rec.capture_id != cur_cap or cur.cuda_stream != rec.stream_id:
                return None
        elif rec.capture_id is not None:
            return None                     # graph-pool buffers of a capture-time dAu are never used eagerly
        elif cur.cuda_stream != rec.stream_id:
            for t in (rec.src_g, rec.g01, rec.order):
                t.record_stream(cur)        # private buffers stay allocated until this stream's G14 kernel is done
            _stat("wgrad_cross_stream")
        if src_a is not None:
            if int(gath.shape[1]) != rec.dout or not G14W.supported_dw2(gath, rec.src_g, rec.g01, direct, offs, int(e)):
                return None
            out = G14W.g14_wgrad_dw2_gather(gath, rec.src_g, rec.g01, direct, offs, int(e), order=rec.order,
                                            _trusted_order=True)
        else:
            if not G14W.supported_dw1(direct, gath, rec.src_g, rec.g01, offs, int(e)):
                return None
            out = G14W.g14_wgrad_dw1_gather(direct, gath, rec.src_g, rec.g01, offs, int(e), order=rec.order,
                                            _trusted_order=True)
    return out


def g28c_wgrad_exact(a, b, offs, e: int, src_a=None, src_b=None, out_dtype=None):
    """Drop-in for `triton_grouped.wgrad_exact` (same signature / outputs)."""
    orig = _orig_fn("wgrad_exact")
    if torch.compiler.is_compiling() or _inert():
        return orig(a, b, offs, e, src_a=src_a, src_b=src_b, out_dtype=out_dtype)
    if _needs_materialize(a, b, offs, src_a, src_b):
        _stat("wgrad_materialized")
        a, b, offs, src_a, src_b = (_materialize(t) for t in (a, b, offs, src_a, src_b))
    out = _wgrad_fast(a, b, offs, e, src_a, src_b, out_dtype)
    if out is not None:
        _stat("wgrad_fast_dw2" if src_a is not None else "wgrad_fast_dw1")
        return out
    _stat("wgrad_fallback")
    with _dev_ctx(b, a):
        return orig(a, b, offs, e, src_a=src_a, src_b=src_b, out_dtype=out_dtype)


# =====================================================================================================================
# Install / uninstall (process-wide, refcounted, reversible)
# =====================================================================================================================

_TARGETS = (("wgrad_exact", g28c_wgrad_exact), ("gather_dau_dswiglu_fast", g28c_gather_dau_dswiglu_fast))
_ORIG: dict[str, Any] = {}
_ILOCK = threading.Lock()            # non-reentrant on purpose: GC finalizers only ever try-acquire it
_ISTATE: dict[str, Any] = {"refs": 0}
_PENDING_REL: collections.deque = collections.deque()


def _is_original_function(fn: Any, module_name: str, name: str) -> bool:
    mod = sys.modules.get(module_name)
    code = getattr(fn, "__code__", None)
    return (type(fn) is types.FunctionType and not hasattr(fn, "__wrapped__") and code is not None
            and code.co_name == name and getattr(fn, "__qualname__", None) == name and fn.__name__ == name
            and mod is not None and fn.__module__ == module_name and fn.__globals__ is mod.__dict__
            and getattr(mod, "__file__", None) is not None
            and os.path.abspath(code.co_filename) == os.path.abspath(mod.__file__))


def _handle_gc(tok: list) -> None:
    """weakref.finalize for a dropped live handle: release its ref now if the install lock is free, else defer to the
    next lifecycle call (never blocks inside GC)."""
    if not tok[0]:
        return
    tok[0] = False
    if _ILOCK.acquire(blocking=False):
        try:
            _release_locked(clear_reg=False)
        finally:
            _ILOCK.release()
    else:
        _PENDING_REL.append(1)


def _drain_releases_locked() -> None:
    while True:
        try:
            _PENDING_REL.popleft()
        except IndexError:
            return
        _release_locked(clear_reg=False)


class G28C1Handle:
    """One install reference.  `uninstall()` is idempotent; copies / deep copies / unpickled handles are inert (they
    never own a reference); a live handle that is garbage-collected releases its reference."""

    def __init__(self, report: dict[str, Any], live: bool = True):
        self.report = report
        self._tok = [bool(live)]
        self._fin = weakref.finalize(self, _handle_gc, self._tok) if live else None

    @property
    def active(self) -> bool:
        return self._tok[0]

    def uninstall(self) -> dict[str, Any]:
        with _ILOCK:
            if not self._tok[0]:
                return {"uninstalled": False, "reason": "already uninstalled or inert handle"}
            self._tok[0] = False
            if self._fin is not None:
                self._fin.detach()
            _drain_releases_locked()
            return _release_locked(clear_reg=True)

    def __copy__(self) -> "G28C1Handle":
        return G28C1Handle(dict(self.report, inert_copy=True), live=False)

    def __deepcopy__(self, memo: dict) -> "G28C1Handle":
        return self.__copy__()

    def __reduce__(self):
        return (_inert_handle, (dict(self.report),))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.uninstall()


def _inert_handle(report: dict[str, Any]) -> G28C1Handle:
    return G28C1Handle(dict(report, inert_copy=True), live=False)


def install_g28c1(model: Any = None, *, optimizer: Any = None) -> G28C1Handle:
    """Patch `triton_grouped.{wgrad_exact, gather_dau_dswiglu_fast}` (model / optimizer are accepted for API symmetry;
    the patch is process-wide because expert_ops resolves both names from the module at call time).  On a tree without
    the GMoE package / Walnut G14 kernels an explicit inactive handle is returned."""
    try:
        TG, _, _ = _mods()
    except Exception as ex:  # incompatible tree: nothing to patch
        return G28C1Handle({"installed": False, "reason": f"targets unavailable: {type(ex).__name__}: {ex}"},
                           live=False)
    with _ILOCK:
        _drain_releases_locked()
        if _ISTATE["refs"] == 0:
            bad = []
            for n, fn in _TARGETS:
                cur = TG.__dict__.get(n)
                resurfaced = cur is fn and _is_original_function(_ORIG.get(n), _TG_MOD, n)  # our buried wrapper is back
                if not (_is_original_function(cur, _TG_MOD, n) or resurfaced):
                    bad.append(n)
            if bad:
                raise RuntimeError(f"G28-C1: refusing to patch non-pristine triton_grouped attrs {bad}")
            for n, fn in _TARGETS:
                cur = TG.__dict__.get(n)
                if cur is not fn:
                    _ORIG[n] = cur
                    setattr(TG, n, fn)
        else:
            drift = [n for n, fn in _TARGETS if TG.__dict__.get(n) is not fn]
            if drift:
                raise RuntimeError(f"G28-C1: triton_grouped attrs {drift} were re-patched by a foreign wrapper")
        _ISTATE["refs"] += 1
        rep = {"installed": True, "refs": _ISTATE["refs"], "targets": [f"{_TG_MOD}.{n}" for n, _ in _TARGETS]}
    return G28C1Handle(rep)


def _release_locked(clear_reg: bool = True) -> dict[str, Any]:
    """Caller holds `_ILOCK`."""
    if _ISTATE["refs"] <= 0:
        return {"uninstalled": False, "reason": "not installed"}
    _ISTATE["refs"] -= 1
    if _ISTATE["refs"] > 0:
        return {"uninstalled": True, "refs": _ISTATE["refs"], "restored": []}
    TG = sys.modules.get(_TG_MOD)
    restored, buried = [], []
    for n, fn in _TARGETS:
        if TG is not None and TG.__dict__.get(n) is fn:
            setattr(TG, n, _ORIG[n])
            restored.append(n)
        else:
            buried.append(n)  # a foreign wrapper sits on top: leave it; `_inert()` makes our forwarded fn a pass-through
    if not buried:
        _ORIG.clear()
    if clear_reg and _RLOCK.acquire(blocking=False):
        try:
            _REG.clear()
        finally:
            _RLOCK.release()
    return {"uninstalled": True, "refs": 0, "restored": restored, "buried": buried}


def _release() -> dict[str, Any]:
    with _ILOCK:
        _drain_releases_locked()
        return _release_locked(clear_reg=True)


def g28c1_state() -> dict[str, Any]:
    TG = sys.modules.get(_TG_MOD)
    with _ILOCK:
        _drain_releases_locked()
        st = {"refs": _ISTATE["refs"], "inert": _inert(), "patched": {n: (TG is not None and TG.__dict__.get(n) is fn)
                                                                      for n, fn in _TARGETS}}
    st.update(registry=registry_size(), stats=dict(G28C1_STATS))
    return st
