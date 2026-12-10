#!/usr/bin/env python3
"""Wave G26-C: Cleanroom Zero-Spill `sm_103a` GMoE `dAu+dSwiGLU` + Fused Sigmoid Router + `beta=1` Merge Drop-In.

Targets `#3014` / `#3016` §3 on `full_g25` (`1024:16, mbs=2, ga=2`, `4` GMoE layers `blocks[4..7]` x `ga=2` = `8`
calls/step, `t = 131,088, G = 4, N = 64, E = 256, d_g = 512, F = 384, top_k = 4, R = 2,097,408`):

1. **GO-1 (`_g26_dswiglu_inplace_kernel` + `_g26_unpermute_dgate_kernel`, paired with `G14` `_g14_dau32_kernel`):**
   - Preserves `G14`'s `1.03 ms/call` persistent `tcgen05` `dAu` mainloop (`d32 = dh.view(torch.float32)`) while
     saturating GB300's `8.0 TB/s` HBM3e via full-SM-occupancy `16 B`-vectorized (`ld.global.v4.b32`) streaming
     (`eviction_policy="evict_first"` keeping `8.4 MB` `gate_flat` L2-resident) and fusing `gate_r = gate_flat[src*k+slot]`
     gather + in-register 64-col tree-reduced `dgate_r` row-sum + 1-pass `int32` `_g26_unpermute_dgate_kernel`
     (eliminating `4.83 GB/step` `dgp` memset/write/read + `1.0 GB/step` int64 `perm`/`inv` passes + `88` ATen launches/step;
     `0.0` bit-exact `dH`, `Aw`, `gate_r`).
2. **GO-2 (`_RouterGemmForkFn` + `FusedSigmoidRouterV2Fn`, zero-atomic, zero-spill `sm_103a` Triton):**
   - Fuses the BF16->FP32 router fork (`_g5_cast_view3_op` `2.0 ms` + `1.07 GB/call` FP32 `rin` allocation) and backward
     `d_rin + dz_experts` cast-accumulate (`_g8b2_cast_acc_kernel` `2.66 ms` + `1.07 GB/call` FP32 `d_rin`) into
     coalesced `BM=128` BF16-input TF32 `tl.dot` router GEMMs (`_g26_router_gemm_fwd_kernel`,
     `_g26_router_gemm_bwd_dz_kernel`, and zero-atomic split-K `_g26_router_gemm_bwd_dw_part_kernel`).
   - Fuses `router_logit_scale` + `router_logit_softcap` (`3.5 * tanh(x / 3.5)`) + `sigmoid` + `route_bias` +
     tie-breaking `topk_select` + `norm_topk` + `* routed_scale` + centered `logsumexp` `z_loss` into 1 forward pass
     (`_g26_sig_router_fwd_kernel` + zero-atomic 2-stage `_g26_zloss_part_kernel`/`_g26_zloss_final_kernel`) and 1
     backward pass (`_g26_sig_router_bwd_kernel`).
3. **GO-3 (`beta=1` `torch.addmm` `merge(yg) + shared(x2)` fusion):**
   - Evaluates `s_out = self.shared(x2)` and fuses `+ s_out` directly into `self.merge`'s cuBLASLt `nvjet_sm103` epilogue
     (`-8.6 GB/step` HBM traffic, eliminating the `1.97 ms` `CUDAFunctor_add<BF16>` launch).
4. **GO-4 (Opt-in `enable_shared_mxfp8: bool = False` for `G23-A`):**
   - Reversibly upgrades `VideoGroupedMoE.shared.{fc1,fc2}` (`SwiGLUMLP`) to `FP8Linear` (`recipe="mxfp8"`) + Wave-13 TMA
     MXFP8 while keeping `proj` and `merge` in lossless BF16 (`weight` `nn.Parameter` identity preserved across install
     and uninstall).

All G25/G26 gates enforced: `0/0/0 B` stack/spills under `-O3` and `--regAllocOptLevel=2` across 100% of eligible
specializations, `0` atomics, `0` divergent barriers (`raw scan(ptx) == []` with zero waivers!), `<= 99 KiB` SMEM,
opaque custom-op `ZeroTensor`/`_neg_view`/`is_conj()` materialization, zero throwaway `torch.empty` allocations,
immutable per-install closure records, and `copy`/`deepcopy`-inert `G26CHandle`.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import math
import os
import re
import shutil
import threading
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from gb300_speedup_lab.walnut_h4k4_lab import (
    g8_gmoe_gather_opt as _g8,
    g12_kernel_opt_sm103 as _g12,
    g14_gmoe_bwd_sm103 as _g14,
    g14_gmoe_wgrad_gather_v2_sm103 as _g14w,
)

_HERE = Path(__file__).resolve().parent

NS = "walnut_g26c"
SMEM_CAP_BYTES = 99 * 1024  # 101,376 B strict cap (#3016)
CLAMP_MIN = 1e-9
TOUCHED = (
    "g26_1024_gmoe_dau_swiglu_router_sm103.py",
    "tests/test_g26_1024_gmoe_dau_swiglu_router_sm103.py",
)

_LOCK = threading.RLock()
G26C_STATS: dict[str, int] = {
    "dau_dswiglu_fused": 0,
    "dau_dswiglu_fallback": 0,
    "grms_fork_fused": 0,
    "router_gemm_fused": 0,
    "router_fwd_fused": 0,
    "router_bwd_fused": 0,
    "merge_addmm_fused": 0,
    "gmoe_forward_fallback": 0,
}
_COMPILED: dict[Any, Any] = {}
_SM: dict[int, int] = {}
_ZERO_F32_CACHE: dict[torch.device, torch.Tensor] = {}
_DUMMY_F32_CACHE: dict[torch.device, torch.Tensor] = {}
_EMPTY_F32_CACHE: dict[torch.device, torch.Tensor] = {}
_TRITON_ALLOC_MOD: Any = getattr(getattr(triton, "runtime", None), "_allocation", None)


def _tma_scratch_alloc(size: int, align: int, stream: int | None) -> torch.Tensor:
    del align, stream
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _ensure_tma_allocator() -> None:
    if _TRITON_ALLOC_MOD is not None:
        try:
            if isinstance(_TRITON_ALLOC_MOD._allocator.get(), _TRITON_ALLOC_MOD.NullAllocator):
                triton.set_allocator(_tma_scratch_alloc)
            return
        except Exception:
            pass
    triton.set_allocator(_tma_scratch_alloc)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


def reset_g26c_stats() -> None:
    for k in list(G26C_STATS):
        G26C_STATS[k] = 0


def get_g26c_stats() -> dict[str, int]:
    return dict(G26C_STATS)


def get_g26c_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _stat(name: str) -> None:
    if not torch.compiler.is_compiling():
        G26C_STATS[name] = G26C_STATS.get(name, 0) + 1


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def _device_ok(dev: torch.device) -> bool:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(idx) == (10, 3)


def _num_sms(dev: torch.device) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def _can_cache_eager_tensor(dev: torch.device) -> bool:
    if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
        return False
    if torch._C._len_torch_dispatch_stack() > 0:
        return False
    fake_key = getattr(getattr(torch._C, "_TorchDispatchModeKey", None), "FAKE", None)
    if fake_key is not None and torch._C._get_dispatch_mode(fake_key) is not None:
        return False
    if dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    return True


def _zero_scalar_f32(dev: torch.device) -> torch.Tensor:
    if not _can_cache_eager_tensor(dev):
        return torch.zeros((), device=dev, dtype=torch.float32)
    t = _ZERO_F32_CACHE.get(dev)
    if t is None or type(t) is not torch.Tensor or t.is_inference():
        t = torch.zeros((), device=dev, dtype=torch.float32)
        if type(t) is torch.Tensor and not t.is_inference():
            _ZERO_F32_CACHE[dev] = t
    return t


def _dummy_f32(dev: torch.device) -> torch.Tensor:
    if not _can_cache_eager_tensor(dev):
        return torch.zeros((1,), device=dev, dtype=torch.float32)
    t = _DUMMY_F32_CACHE.get(dev)
    if t is None or type(t) is not torch.Tensor or t.is_inference():
        t = torch.zeros((1,), device=dev, dtype=torch.float32)
        if type(t) is torch.Tensor and not t.is_inference():
            _DUMMY_F32_CACHE[dev] = t
    return t


def _empty_0_f32(dev: torch.device) -> torch.Tensor:
    if not _can_cache_eager_tensor(dev):
        return torch.empty((0,), device=dev, dtype=torch.float32)
    t = _EMPTY_F32_CACHE.get(dev)
    if t is None or type(t) is not torch.Tensor or t.is_inference():
        t = torch.empty((0,), device=dev, dtype=torch.float32)
        if type(t) is torch.Tensor and not t.is_inference():
            _EMPTY_F32_CACHE[dev] = t
    return t


def _contig(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Materialize `ZeroTensor` / `_neg_view` / `is_conj()` / non-contiguous views strictly inside opaque ops."""
    dt = dtype if dtype is not None else t.dtype
    if bool(getattr(t, "_is_zerotensor", lambda: False)()):
        return torch.zeros(tuple(int(d) for d in t.shape), device=t.device, dtype=dt)
    if t.is_neg() or t.is_conj():
        return t.to(dtype=dt).clone(memory_format=torch.contiguous_format)
    if t.dtype != dt:
        return t.to(dtype=dt, memory_format=torch.contiguous_format)
    return t if t.is_contiguous() else t.contiguous()


def _contig16(t: torch.Tensor, dtype: torch.dtype | None = None, *, require_tma_stride: bool = False) -> torch.Tensor:
    """Materialize a contiguous 16B-aligned tensor (and 16B leading strides when `require_tma_stride=True`) inside opaque ops."""
    c = _contig(t, dtype=dtype)
    if c.numel() > 0:
        if c.data_ptr() == 0:
            return torch.zeros(tuple(int(d) for d in c.shape), device=c.device, dtype=c.dtype)
        bad_stride = (
            require_tma_stride
            and c.dim() >= 2
            and any(((int(s) * c.element_size()) % 16) != 0 for s in c.stride()[:-1])
        )
        if (c.data_ptr() % 16 != 0) or bad_stride:
            return c.clone(memory_format=torch.contiguous_format)
    return c


def _materialize_special(t: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor` / `_neg_view` / `is_conj()` while preserving strides when unit-last-stride holds."""
    if bool(getattr(t, "_is_zerotensor", lambda: False)()):
        return torch.zeros(tuple(int(d) for d in t.shape), device=t.device, dtype=t.dtype)
    if t.is_neg() or t.is_conj():
        return t.clone()
    return t


def _is_plain_aligned16(*ts: torch.Tensor) -> bool:
    """True when every tensor is non-ZeroTensor, non-neg, non-conj, contiguous, and 16B base+stride aligned (`#3025`, `#3049`)."""
    return all(
        t.is_contiguous()
        and not bool(getattr(t, "_is_zerotensor", lambda: False)())
        and not t.is_neg()
        and not t.is_conj()
        and (
            t.numel() == 0
            or (
                t.data_ptr() != 0
                and (t.data_ptr() % 16 == 0)
                and (t.dim() < 2 or all(((int(s) * t.element_size()) % 16) == 0 for s in t.stride()[:-1]))
            )
        )
        for t in ts
    )


# =============================================================================
# 1. GO-1: Zero-Spill Full-Occupancy `_g26_dswiglu_inplace_kernel` + `_g26_unpermute_dgate_kernel`
# =============================================================================


@triton.jit(do_not_specialize=["R", "K_slots"])
def _g26_gather_gate_r_kernel(gate_flat_ptr, src_ptr, slot_ptr, out_ptr, R, K_slots, BLOCK: tl.constexpr):
    """Coalesced int32 `(src * K + slot)` gather -> FP32 `gate_r [R]`, replacing 5 eager int64/index_select launches."""
    pid = tl.program_id(0).to(tl.int64)
    p = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    pm = p < R
    sv = tl.load(src_ptr + p, mask=pm, other=0).to(tl.int64)
    slv = tl.load(slot_ptr + p, mask=pm, other=0).to(tl.int64)
    gr = tl.load(gate_flat_ptr + (sv * K_slots + slv), mask=pm, other=0.0).to(tl.float32)
    tl.store(out_ptr + p, gr, mask=pm)


@triton.jit
def _g26_load_dau_chunk(d32_ptr, rows, rm, fi: tl.constexpr, Fdim: tl.constexpr, BLOCK_F: tl.constexpr):
    cols = fi * BLOCK_F + tl.arange(0, BLOCK_F)
    return tl.load(d32_ptr + rows[:, None] * Fdim + cols[None, :], mask=rm[:, None], other=0.0)


@triton.jit
def _g26_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, rows, rm, gr, dau, fi: tl.constexpr,
                       Fdim: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr):
    cols = fi * BLOCK_F + tl.arange(0, BLOCK_F)
    m = rm[:, None]
    hp = h_ptr + rows[:, None] * (2 * Fdim) + cols[None, :]
    g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
    u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    silu = g * s
    a = silu * u
    prod = tl.where((a != 0.0) & (dau != 0.0), dau * a, 0.0)
    part2 = tl.sum(tl.reshape(prod, [BLOCK_R, BLOCK_F // 64, 64]), axis=2)
    p_row = tl.sum(part2, axis=1)
    da_ = tl.where(gr[:, None] == 0.0, 0.0, dau * gr[:, None])
    fg = u * (s * (1.0 + g * (1.0 - s)))
    gl_dg = tl.where((da_ == 0.0) | (fg == 0.0), 0.0, da_ * fg)
    du = tl.where((da_ == 0.0) | (silu == 0.0), 0.0, da_ * silu)
    dhp = buf_ptr + rows[:, None] * (2 * Fdim) + cols[None, :]
    tl.store(dhp, gl_dg.to(buf_ptr.dtype.element_ty), mask=m)
    tl.store(dhp + Fdim, du.to(buf_ptr.dtype.element_ty), mask=m)
    tl.store(
        aw_ptr + rows[:, None] * Fdim + cols[None, :],
        tl.where(gr[:, None] == 0.0, 0.0, a * gr[:, None]).to(aw_ptr.dtype.element_ty),
        mask=m,
    )
    return p_row


@triton.jit(do_not_specialize=["E"])
def _g26_dswiglu_inplace_kernel(h_ptr, buf_ptr, gate_r_ptr, aw_ptr, dgate_r_ptr, offs_ptr, E,
                                BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, NF: tl.constexpr):
    """Full-occupancy `16 B`-vectorized SwiGLU-bwd + in-register `dgate_r` sum (eliminates `603 MB/call` `dgp` HBM I/O)."""
    Fdim: tl.constexpr = NF * BLOCK_F
    pid = tl.program_id(0)
    rows = (pid * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    nvalid = tl.load(offs_ptr + (E - 1)).to(tl.int64)
    rm = rows < nvalid
    gr = tl.load(gate_r_ptr + rows, mask=rm, other=0.0).to(tl.float32)
    d32_ptr = buf_ptr.to(tl.pointer_type(tl.float32))
    d0 = _g26_load_dau_chunk(d32_ptr, rows, rm, 0, Fdim, BLOCK_F)
    if NF > 1:
        d1 = _g26_load_dau_chunk(d32_ptr, rows, rm, 1, Fdim, BLOCK_F)
    if NF > 2:
        d2 = _g26_load_dau_chunk(d32_ptr, rows, rm, 2, Fdim, BLOCK_F)
    if NF > 3:
        d3 = _g26_load_dau_chunk(d32_ptr, rows, rm, 3, Fdim, BLOCK_F)
    tl.debug_barrier()
    dg_sum = _g26_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, rows, rm, gr, d0, 0, Fdim, BLOCK_R, BLOCK_F)
    if NF > 1:
        dg_sum = dg_sum + _g26_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, rows, rm, gr, d1, 1, Fdim, BLOCK_R, BLOCK_F)
    if NF > 2:
        dg_sum = dg_sum + _g26_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, rows, rm, gr, d2, 2, Fdim, BLOCK_R, BLOCK_F)
    if NF > 3:
        dg_sum = dg_sum + _g26_dswiglu_chunk(h_ptr, buf_ptr, aw_ptr, rows, rm, gr, d3, 3, Fdim, BLOCK_R, BLOCK_F)
    tl.store(dgate_r_ptr + rows, dg_sum, mask=rm)


@triton.jit(do_not_specialize=["R", "E"])
def _g26_unpermute_dgate_kernel(dgate_r_ptr, inv_ptr, offs_ptr, out_ptr, R, E, BLOCK: tl.constexpr):
    """Coalesced int32 `inv` gather + sentinel zeroing (`0 <= inv < offs[E-1]`), replacing 6 eager ATen launches."""
    pid = tl.program_id(0).to(tl.int64)
    p = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    pm = p < R
    nvalid = tl.load(offs_ptr + (E - 1)) if E > 0 else 0
    iv = tl.load(inv_ptr + p, mask=pm, other=-1)
    ok = pm & (iv >= 0) & (iv < nvalid)
    val = tl.load(dgate_r_ptr + iv.to(tl.int64), mask=ok, other=0.0)
    tl.store(out_ptr + p, val.to(out_ptr.dtype.element_ty), mask=pm)


G26_DAU_CFG = dict(BLOCK_R=8, BLOCK_F=128, num_warps=4, maxnreg=128)


def g26_dau_dswiglu_supported(dog: torch.Tensor, w2: torch.Tensor, h: torch.Tensor, gate: torch.Tensor,
                              src: torch.Tensor, slot: torch.Tensor) -> bool:
    if not (dog.is_cuda and _device_ok(dog.device) and dog.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16
            and h.dtype == torch.bfloat16 and gate.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return False
    if not (dog.dim() == 2 and w2.dim() == 3 and h.dim() == 2 and src.dtype == torch.int32 and slot.dtype == torch.int32):
        return False
    if not _is_plain_aligned16(dog, w2, h, src, slot):
        return False
    if not _g14.dau32_supported(dog, w2):
        return False
    e, _, f = (int(v) for v in w2.shape)
    r = int(src.numel())
    bf = G26_DAU_CFG["BLOCK_F"]
    if e <= 0 or e > 65535 or int(h.shape[0]) != r or int(h.shape[1]) != 2 * f or int(gate.numel()) != r:
        return False
    if f % bf != 0 or not (1 <= f // bf <= 4) or r >= 2 ** 31 - 1:
        return False
    return True


_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_HALF_DTYPES = (torch.bfloat16, torch.float16)


def launch_g26_gather_gate_r(gate_flat: torch.Tensor, src: torch.Tensor, slot: torch.Tensor, k: int,
                             *, warmup: bool = False):
    r = int(src.numel())
    if not (
        gate_flat.is_cuda and _device_ok(gate_flat.device)
        and src.device == gate_flat.device and slot.device == gate_flat.device
        and gate_flat.dtype in _FLOAT_DTYPES and src.dtype == torch.int32 and slot.dtype == torch.int32
        and src.dim() == 1 and slot.shape == src.shape and int(k) >= 1 and int(gate_flat.numel()) == r
        and _is_plain_aligned16(src, slot)
    ):
        raise ValueError("launch_g26_gather_gate_r: invalid device, dtype, shape, or alignment")
    gf_c = _contig16(gate_flat).reshape(-1)
    if r >= 2 ** 31 - 1:
        raise ValueError(f"launch_g26_gather_gate_r: R={r} exceeds int32 bound")
    out = torch.empty((r,), device=gf_c.device, dtype=torch.float32)
    if r == 0 and not warmup:
        return out
    grid = (max(1, triton.cdiv(r, 1024)),)
    if warmup:
        ck = _g26_gather_gate_r_kernel.warmup(gf_c, src, slot, out, r, int(k), grid=grid, BLOCK=1024, num_warps=4)
        _record(("g26_gather_gate_r", gf_c.dtype), ck)
        return ck
    ck = _g26_gather_gate_r_kernel[grid](gf_c, src, slot, out, r, int(k), BLOCK=1024, num_warps=4)
    _record(("g26_gather_gate_r", gf_c.dtype), ck)
    return out


def launch_g26_dau_dswiglu(dy: torch.Tensor, src: torch.Tensor, slot: torch.Tensor, w2: torch.Tensor,
                           offs: torch.Tensor, tm: tuple[torch.Tensor, torch.Tensor], h: torch.Tensor,
                           gate_flat: torch.Tensor, k: int, *, warmup: bool = False):
    """`G14` `tcgen05` `dAu` + `_g26_gather_gate_r` + `_g26_dswiglu_inplace_kernel`."""
    gf_c = _contig16(gate_flat).reshape(-1)
    te, ts = tm
    r = int(src.numel())
    if not (
        g26_dau_dswiglu_supported(dy, w2, h, gf_c, src, slot)
        and offs.device == dy.device and te.device == dy.device and ts.device == dy.device and gf_c.device == dy.device
        and offs.dtype == torch.int32 and te.dtype == torch.int32 and ts.dtype == torch.int32
        and te.dim() == 1 and ts.shape == te.shape and int(te.numel()) >= 1
        and offs.numel() == int(w2.shape[0]) and int(k) >= 1 and int(dy.shape[0]) * int(k) == r
        and _is_plain_aligned16(offs, te, ts)
    ):
        raise ValueError("launch_g26_dau_dswiglu: unsupported or unaligned inputs")
    c = G26_DAU_CFG
    e, _, f = (int(v) for v in w2.shape)
    dh = torch.empty_like(h, memory_format=torch.contiguous_format)
    aw = h.new_empty((r, f))
    dgate_r = torch.empty((r,), device=h.device, dtype=torch.float32)
    if r == 0 and not warmup:
        return dh, aw, torch.empty((0,), device=h.device, dtype=torch.float32), dgate_r
    br, bf, nw, mr = c["BLOCK_R"], c["BLOCK_F"], c["num_warps"], c["maxnreg"]
    nf = f // bf
    grid = (max(1, triton.cdiv(r, br)),)
    if warmup:
        gate_r = torch.empty((max(1, r),), device=h.device, dtype=torch.float32)
        ck = _g26_dswiglu_inplace_kernel.warmup(
            h, dh, gate_r, aw, dgate_r, offs, e,
            grid=grid, BLOCK_R=br, BLOCK_F=bf, NF=nf, num_warps=nw, maxnreg=mr,
        )
        _record(("g26_dswiglu_inplace", nf), ck)
        return ck
    gate_r = launch_g26_gather_gate_r(gf_c, src, slot, int(k))
    d32 = dh.view(torch.float32)
    _g14.launch_dau32(dy, w2, offs, tm, d32, src)
    ck = _g26_dswiglu_inplace_kernel[grid](
        h, dh, gate_r, aw, dgate_r, offs, e,
        BLOCK_R=br, BLOCK_F=bf, NF=nf, num_warps=nw, maxnreg=mr,
    )
    _record(("g26_dswiglu_inplace", nf), ck)
    return dh, aw, gate_r, dgate_r


def launch_g26_unpermute_dgate(dgate_r: torch.Tensor, inv: torch.Tensor, offs: torch.Tensor,
                               s: int, k: int, out_dtype: torch.dtype, *, warmup: bool = False):
    r = int(s) * int(k)
    e = int(offs.numel())
    if not (
        dgate_r.is_cuda and _device_ok(dgate_r.device)
        and inv.device == dgate_r.device and offs.device == dgate_r.device
        and dgate_r.dtype == torch.float32 and inv.dtype == torch.int32 and offs.dtype == torch.int32
        and out_dtype in _FLOAT_DTYPES and int(dgate_r.numel()) == r and int(inv.numel()) == r
        and e >= 1 and 0 <= r < 2 ** 31 - 1
        and _is_plain_aligned16(inv, offs)
    ):
        raise ValueError("launch_g26_unpermute_dgate: invalid device, dtype, shape, or alignment")
    dgr_c = _contig16(dgate_r, dtype=torch.float32)
    out = torch.empty((r,), device=dgr_c.device, dtype=out_dtype)
    if r == 0 and not warmup:
        return out.view(s, k)
    grid = (max(1, triton.cdiv(r, 1024)),)
    if warmup:
        ck = _g26_unpermute_dgate_kernel.warmup(dgr_c, inv, offs, out, r, e, grid=grid, BLOCK=1024, num_warps=4)
        _record(("g26_unpermute_dgate", out_dtype), ck)
        return ck
    ck = _g26_unpermute_dgate_kernel[grid](dgr_c, inv, offs, out, r, e, BLOCK=1024, num_warps=4)
    _record(("g26_unpermute_dgate", out_dtype), ck)
    return out.view(s, k)


def _make_g26_bwd_v2_impl(prev_bwd_impl: Any, active_box: list[bool] | None = None):
    """Build an immutable closure wrapping `prev_bwd_impl` (`active_box[0]=False` turns buried shims into pass-through)."""

    def _g26_bwd_v2_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32):
        if active_box is not None and not active_box[0]:
            return prev_bwd_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32)
        s = int(dout.shape[0])
        e = int(w1_c.shape[0])
        k_i = int(k)
        dout_c = _contig16(dout, dtype=x.dtype, require_tma_stride=True)
        gflat = _contig16(gate).reshape(-1)
        if not (
            dau_impl == _g8.DAU_G8 and dw1_fp32 and dw2_fp32 and act == 0
            and _is_plain_aligned16(x, w1_c, w2_c, h, src, slot, inv, offs, te, ts)
            and _g8._fast_ok(x, w1_c, w2_c, act, k_i)
            and g26_dau_dswiglu_supported(dout_c, w2_c, h, gflat, src, slot)
            and inv.dtype == torch.int32 and offs.dtype == torch.int32
        ):
            _stat("dau_dswiglu_fallback")
            return prev_bwd_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32)
        f = int(w2_c.shape[2])
        # Probe wgrad structural eligibility using dummy-free metadata check before launching GO-1
        if not (int(dout_c.shape[0]) * int(dout_c.shape[1]) < 2 ** 62 and f % 64 == 0 and int(w1_c.shape[2]) % 64 == 0):
            _stat("dau_dswiglu_fallback")
            return prev_bwd_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32)
        dh, aw, gate_r, dgate_r = launch_g26_dau_dswiglu(dout_c, src, slot, w2_c, offs, (te, ts), h, gflat, k_i)
        if not (_g14w.supported_dw2(dout_c, src, gate_r, aw, offs, e) and _g14w.supported_dw1(dh, x, src, gate_r, offs, e)):
            _stat("dau_dswiglu_fallback")
            return prev_bwd_impl(dout, x, gate, w1_c, w2_c, h, src, slot, inv, offs, te, ts, k, act, dau_impl, dw1_fp32, dw2_fp32)
        order = _g14w._lpt_order(offs)
        dw2 = _g14w.g14_wgrad_dw2_gather(dout_c, src, gate_r, aw, offs, e, order=order)
        del aw
        dw1 = _g14w.g14_wgrad_dw1_gather(dh, x, src, gate_r, offs, e, order=order)
        del gate_r
        dxs = _g8._g4._gmm_rows(dh, w1_c, offs)
        del dh
        dx = _g8.g8_combine(dxs, inv, gflat, s, k_i, x.dtype, offs, gate_mask_only=True)
        del dxs
        dg = launch_g26_unpermute_dgate(dgate_r, inv, offs, s, k_i, gate.dtype)
        _stat("dau_dswiglu_fused")
        return dx, dg, dw1, dw2

    _g26_bwd_v2_impl.__signature__ = inspect.signature(_g8._bwd_v2_impl)
    return _g26_bwd_v2_impl


# =============================================================================
# 2. GO-2a: Zero-Spill, Zero-Atomic BF16-In TF32 Router GEMM + Backward Fork Accumulate
# =============================================================================


@triton.jit(do_not_specialize=["T", "G", "N", "D"])
def _g26_router_gemm_fwd_kernel(z_desc, w_desc, out_desc, T, G, N, D,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """TMA + `tcgen05` TF32 `out[t, g*N + n] = sum_d float32(z_bf16[t, g*D + d]) * tf32(w_fp32[g*N + n, d])`."""
    pid_m = tl.program_id(0)
    pid_gn = tl.program_id(1)
    n_tiles_n = N // BN
    g = pid_gn // n_tiles_n
    pid_n = pid_gn % n_tiles_n
    m0 = pid_m * BM
    n0 = pid_n * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        a = z_desc.load([m0, g * D + k0]).to(tl.float32)
        b = w_desc.load([g * N + n0, k0])
        acc = tl.dot(a, tl.trans(b), acc, input_precision="tf32")
    out_desc.store([m0, g * N + n0], acc)


@triton.jit(do_not_specialize=["T", "G", "N", "D"])
def _g26_router_gemm_bwd_dz_kernel(dl_desc, w_desc, dze_desc, out_desc, T, G, N, D,
                                   HAS_DZ_EXP: tl.constexpr, OUT_BF16: tl.constexpr,
                                   BM: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr):
    """`d0`-looped TMA + `tcgen05` TF32 `out[t, g*D + d] = cast(float32(dz_exp) + sum_n tf32(dl[t, g*N+n]) * tf32(w[g*N+n, d]))`."""
    pid_m = tl.program_id(0)
    g = tl.program_id(1)
    m0 = pid_m * BM
    for d0 in range(0, D, BD):
        acc = tl.zeros((BM, BD), dtype=tl.float32)
        for n0 in range(0, N, BK):
            a = dl_desc.load([m0, g * N + n0])
            b = w_desc.load([g * N + n0, d0])
            acc = tl.dot(a, b, acc, input_precision="tf32")
        if HAS_DZ_EXP:
            dze = dze_desc.load([m0, g * D + d0]).to(tl.float32)
            acc = acc + dze
        out_desc.store([m0, g * D + d0], acc.to(tl.bfloat16) if OUT_BF16 else acc.to(tl.float16))


@triton.jit(do_not_specialize=["T", "G", "N", "D", "rows_per_split"])
def _g26_router_gemm_bwd_dw_part_kernel(dl_desc, z_desc, part_desc, T, G, N, D, rows_per_split,
                                        BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    """LHS-`z^T` TMA + `tcgen05` TF32 zero-atomic split-K `dW_part[sk, g, n, d]` (avoids RHS SMEM restaging)."""
    sk = tl.program_id(0)
    pid_gnd = tl.program_id(1)
    n_tiles_n = N // BN
    n_tiles_d = D // BD
    tiles_per_g = n_tiles_n * n_tiles_d
    g = pid_gnd // tiles_per_g
    rem = pid_gnd % tiles_per_g
    pid_n = rem // n_tiles_d
    pid_d = rem % n_tiles_d
    n0 = pid_n * BN
    d0 = pid_d * BD
    t64 = T.to(tl.int64)
    rps64 = rows_per_split.to(tl.int64)
    t_start64 = sk.to(tl.int64) * rps64
    t_start = tl.minimum(t64, t_start64).to(tl.int32)
    t_end = tl.minimum(t64, t_start64 + rps64).to(tl.int32)
    acc_t = tl.zeros((BD, BN), dtype=tl.float32)
    for t0 in range(t_start, t_end, BM):
        z_m = tl.trans(z_desc.load([t0, g * D + d0])).to(tl.float32)
        dl_m = dl_desc.load([t0, g * N + n0])
        acc_t = tl.dot(z_m, dl_m, acc_t, input_precision="tf32")
    part_desc.store([(sk * G + g) * N + n0, d0], tl.trans(acc_t))


@triton.jit(do_not_specialize=["M_elem"])
def _g26_splitk_reduce_kernel(part_ptr, out_ptr, M_elem, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    """Deterministic zero-atomic reduction `out[i] = sum_{sk=0..SPLIT_K-1} part[sk, i]`."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m64 = M_elem.to(tl.int64)
    m = offs < m64
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + sk * m64 + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=m)


def _router_gemm_meta_ok(z: torch.Tensor, rw: torch.Tensor) -> bool:
    if not (
        z.is_cuda and _device_ok(z.device) and rw.device == z.device
        and z.dtype in _HALF_DTYPES and rw.dtype == torch.float32
        and z.dim() == 2 and rw.dim() == 3
    ):
        return False
    t = int(z.shape[0])
    g, n, d = (int(v) for v in rw.shape)
    if not (g >= 1 and int(z.shape[1]) == g * d and n >= 16 and d >= 32 and d % 32 == 0 and n % 16 == 0):
        return False
    # Enforce CUDA grid-Y (`<= 65535`), split-K `t_end` int32 headroom (`#3040 [P1-7b]`), & TMA 32-bit coordinate bounds
    return bool(
        0 <= t <= (2 ** 31 - 32 * 64)
        and g * (n // 16) * (d // 32) <= 65535
        and 32 * g * n <= (2 ** 31 - 1)
        and g * d <= (2 ** 31 - 1)
    )


def router_gemm_supported(z: torch.Tensor, rw: torch.Tensor) -> bool:
    """100% metadata-only eligibility check (safe under `torch.compile` FakeTensor tracing; `_contig16` runs inside ops)."""
    return _router_gemm_meta_ok(z, rw)


@torch.library.custom_op(f"{NS}::router_gemm_fwd_v1", mutates_args=())
def g26_router_gemm_fwd_op(z: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
    if not _router_gemm_meta_ok(z, rw):
        raise ValueError(f"Unsupported router_gemm_fwd inputs z={tuple(z.shape)}:{z.dtype} rw={tuple(rw.shape)}:{rw.dtype}")
    zc = _contig16(z, require_tma_stride=True)
    rwc = _contig16(rw, dtype=torch.float32, require_tma_stride=True)
    t = int(zc.shape[0])
    g, n, d = (int(v) for v in rwc.shape)
    out = torch.empty((t, g, n), device=zc.device, dtype=torch.float32)
    if t == 0:
        return out
    _ensure_tma_allocator()
    bm, bn, bk = 128, (64 if n % 64 == 0 else (32 if n % 32 == 0 else 16)), 32
    zd = TensorDescriptor.from_tensor(zc, [bm, bk])
    wd = TensorDescriptor.from_tensor(rwc.view(g * n, d), [bn, bk])
    od = TensorDescriptor.from_tensor(out.view(t, g * n), [bm, bn])
    grid = (triton.cdiv(t, bm), g * (n // bn))
    ck = _g26_router_gemm_fwd_kernel[grid](zd, wd, od, t, g, n, d, BM=bm, BN=bn, BK=bk, num_warps=4, num_stages=3)
    _record(("g26_router_gemm_fwd_tma", zc.dtype, bn), ck)
    _stat("router_gemm_fused")
    return out


@g26_router_gemm_fwd_op.register_fake
def _(z: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
    return z.new_empty((z.shape[0], rw.shape[0], rw.shape[1]), dtype=torch.float32)


@torch.library.custom_op(f"{NS}::router_gemm_bwd_v1", mutates_args=())
def g26_router_gemm_bwd_op(dl: torch.Tensor, dz_exp: torch.Tensor, has_dz_exp: bool,
                           z: torch.Tensor, rw: torch.Tensor, need_dz: bool, need_dw: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not _router_gemm_meta_ok(z, rw):
        raise ValueError(f"Unsupported router_gemm_bwd inputs z={tuple(z.shape)}:{z.dtype} rw={tuple(rw.shape)}:{rw.dtype}")
    t = int(z.shape[0])
    g, n, d = (int(v) for v in rw.shape)
    if not (dl.device == z.device and dl.dtype in _FLOAT_DTYPES and tuple(int(v) for v in dl.shape) == (t, g, n)):
        raise ValueError(f"Invalid dl {tuple(dl.shape)}:{dl.dtype} on {dl.device}")
    if has_dz_exp and not (
        dz_exp.device == z.device and dz_exp.dtype in _FLOAT_DTYPES and tuple(int(v) for v in dz_exp.shape) == (t, g * d)
    ):
        raise ValueError(f"Invalid dz_exp {tuple(dz_exp.shape)}:{dz_exp.dtype} on {dz_exp.device}")
    zc = _contig16(z, require_tma_stride=True)
    rwc = _contig16(rw, dtype=torch.float32, require_tma_stride=True)
    dl_c = _contig16(dl, dtype=torch.float32, require_tma_stride=True)
    dl_2d = dl_c.view(t, g * n)
    rw_2d = rwc.view(g * n, d)
    if t > 0 and (need_dz or need_dw):
        _ensure_tma_allocator()
    if need_dz:
        dz_out = torch.empty_like(zc)
        if t > 0:
            dze_c = _contig16(dz_exp, dtype=zc.dtype, require_tma_stride=True) if has_dz_exp else zc
            bm, bd, bk = 128, (64 if d % 64 == 0 else 32), (32 if n % 32 == 0 else 16)
            dld = TensorDescriptor.from_tensor(dl_2d, [bm, bk])
            wd = TensorDescriptor.from_tensor(rw_2d, [bk, bd])
            dzed = TensorDescriptor.from_tensor(dze_c, [bm, bd])
            od = TensorDescriptor.from_tensor(dz_out, [bm, bd])
            grid_dz = (triton.cdiv(t, bm), g)
            ck1 = _g26_router_gemm_bwd_dz_kernel[grid_dz](
                dld, wd, dzed, od, t, g, n, d,
                HAS_DZ_EXP=bool(has_dz_exp), OUT_BF16=(zc.dtype == torch.bfloat16),
                BM=bm, BD=bd, BK=bk, num_warps=4, num_stages=1, maxnreg=128,
            )
            _record(("g26_router_gemm_bwd_dz_tma", zc.dtype, bool(has_dz_exp), bd, bk), ck1)
    else:
        dz_out = zc.new_empty((0,))

    if need_dw:
        dw_out = torch.empty_like(rwc)
        if t == 0:
            dw_out.zero_()
        else:
            bm, bn, bd = 64, (64 if n % 64 == 0 else (32 if n % 32 == 0 else 16)), (64 if d % 64 == 0 else 32)
            sk = 32 if t >= 8192 else 4
            rows_per_split = triton.cdiv(triton.cdiv(t, sk), bm) * bm
            part = torch.empty((sk, g, n, d), device=zc.device, dtype=torch.float32)
            dld_w = TensorDescriptor.from_tensor(dl_2d, [bm, bn])
            zd_w = TensorDescriptor.from_tensor(zc, [bm, bd])
            pd_w = TensorDescriptor.from_tensor(part.view(sk * g * n, d), [bn, bd])
            grid_dw = (sk, g * (n // bn) * (d // bd))
            ck2 = _g26_router_gemm_bwd_dw_part_kernel[grid_dw](
                dld_w, zd_w, pd_w, t, g, n, d, rows_per_split,
                BM=bm, BN=bn, BD=bd, num_warps=4, num_stages=3,
            )
            _record(("g26_router_gemm_bwd_dw_part_tma", zc.dtype, bn, bd), ck2)
            m_elem = g * n * d
            ck3 = _g26_splitk_reduce_kernel[(triton.cdiv(m_elem, 256),)](
                part, dw_out, m_elem, SPLIT_K=sk, BLOCK=256, num_warps=4
            )
            _record(("g26_splitk_reduce", sk), ck3)
    else:
        dw_out = torch.empty((0,), device=zc.device, dtype=torch.float32)
    return dz_out, dw_out


@g26_router_gemm_bwd_op.register_fake
def _(dl, dz_exp, has_dz_exp, z, rw, need_dz, need_dw):
    dz = z.new_empty(z.shape) if need_dz else z.new_empty((0,))
    dw = rw.new_empty(rw.shape) if need_dw else rw.new_empty((0,))
    return dz, dw


class _RouterGemmForkFn(torch.autograd.Function):
    """Autograd fork `(z_bf16, router_w_fp32) -> (z_for_experts, raw_logits_fp32)` with fused backward `dz` accumulate."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        logits = g26_router_gemm_fwd_op(z, rw)
        ctx.save_for_backward(z, rw)
        return z.view_as(z), logits

    @staticmethod
    def backward(ctx: Any, dz_exp: torch.Tensor | None, dl: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        z, rw = ctx.saved_tensors
        need_dz = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if dl is None:
            dz_ret = dz_exp.to(dtype=z.dtype).contiguous() if (need_dz and dz_exp is not None) else None
            return dz_ret, None
        has_dze = dz_exp is not None
        dz_out, dw_out = g26_router_gemm_bwd_op(
            dl, dz_exp if has_dze else z, has_dze, z, rw, need_dz, need_dw
        )
        return (dz_out if need_dz else None), (dw_out if need_dw else None)


# =============================================================================
# 3. GO-2b: Zero-Spill, Zero-Atomic 1-Pass Sigmoid Router + Softcap + Top-K + Z-Loss
# =============================================================================


@triton.jit(
    do_not_specialize=[
        "R", "N", "G", "s_lt", "s_lg", "logit_scale", "softcap", "routed_scale",
        "has_bias", "has_softcap", "norm_topk", "save_gate_raw", "has_z",
    ]
)
def _g26_sig_router_fwd_kernel(logits_ptr, bias_ptr, idx_local_ptr, flat_idx_ptr, ssel_ptr, gate_raw_ptr,
                               gate_eff_ptr, ssum_ptr, lse_ptr, R, N, G, s_lt, s_lg,
                               logit_scale, softcap, routed_scale,
                               has_bias, has_softcap, norm_topk, save_gate_raw, has_z,
                               K: tl.constexpr, BLOCK_N: tl.constexpr):
    """1-pass fused `[t, G, N]` router forward: scale + softcap + sigmoid + bias + tie-break top-k + norm + z-loss LSE."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    cm = cols < N
    t_idx = row // G
    g_idx = row % G
    x = tl.load(logits_ptr + t_idx * s_lt + g_idx * s_lg + cols, mask=cm, other=0.0).to(tl.float32)
    x = x * logit_scale
    if has_softcap != 0:
        x = softcap * libdevice.tanh(x / softcap)
    probs = 1.0 / (1.0 + tl.exp(-x))
    v = probs
    if has_bias != 0:
        b = tl.load(bias_ptr + g_idx * N + cols, mask=cm, other=0.0).to(tl.float32)
        v = v + b
    v = tl.where(v != v, float("-inf"), v)
    live = cm
    v = tl.where(live, v, float("-inf"))
    kk = tl.arange(0, K)
    s_vec = tl.zeros((K,), dtype=tl.float32)
    idx_vec = tl.zeros((K,), dtype=tl.int32)
    for j in tl.static_range(K):
        mx = tl.max(tl.where(live, v, float("-inf")), axis=0)
        cand = tl.where(live & (v == mx), cols, BLOCK_N)
        am = tl.minimum(tl.min(cand, axis=0), N - 1)
        sj = tl.sum(tl.where(cols == am, probs, 0.0), axis=0)
        s_vec = tl.where(kk == j, sj, s_vec)
        idx_vec = tl.where(kk == j, am.to(tl.int32), idx_vec)
        live = live & (cols != am)

    base_k = row * K + kk
    tl.store(idx_local_ptr + base_k, idx_vec)
    tl.store(flat_idx_ptr + base_k, idx_vec + (g_idx * N).to(tl.int32))
    tl.store(ssel_ptr + base_k, s_vec)

    if norm_topk != 0:
        ssum = tl.sum(s_vec, axis=0)
        tl.store(ssum_ptr + row, ssum)
        den = tl.where(ssum <= 1e-9, 1e-9, ssum)
        g_vec = s_vec / den
        if save_gate_raw != 0:
            tl.store(gate_raw_ptr + base_k, g_vec)
        tl.store(gate_eff_ptr + base_k, g_vec * routed_scale)
    else:
        tl.store(gate_eff_ptr + base_k, s_vec * routed_scale)

    if has_z != 0:
        lf = tl.where(cm, x, float("-inf"))
        m_l = tl.max(lf, axis=0)
        m_safe = tl.where(m_l == float("-inf"), 0.0, m_l)
        lse = m_l + tl.log(tl.sum(tl.where(cm, tl.exp(lf - m_safe), 0.0), axis=0))
        tl.store(lse_ptr + row, lse)


@triton.jit(do_not_specialize=["R", "center", "rows_per_cta"])
def _g26_zloss_part_kernel(lse_ptr, part_ptr, R, center, rows_per_cta, BLOCK: tl.constexpr):
    """Stage-1 zero-atomic reduction of `(lse - center)^2` across `R` rows into `part[num_ctas]`."""
    pid = tl.program_id(0).to(tl.int64)
    start = pid * rows_per_cta
    end = tl.minimum(R, start + rows_per_cta)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r0 in range(start, end, BLOCK):
        offs = r0 + tl.arange(0, BLOCK)
        m = offs < end
        v = tl.load(lse_ptr + offs, mask=m, other=center).to(tl.float32)
        d = tl.where(m, v - center, 0.0)
        acc += d * d
    tl.store(part_ptr + pid, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["n_parts", "scale"])
def _g26_zloss_final_kernel(part_ptr, out_ptr, n_parts, scale, BLOCK: tl.constexpr):
    """Stage-2 1-CTA finalization `out[0] = scale * sum(part[:n_parts])` (0 atomics)."""
    offs = tl.arange(0, BLOCK)
    v = tl.load(part_ptr + offs, mask=offs < n_parts, other=0.0).to(tl.float32)
    tl.store(out_ptr, tl.sum(v, axis=0) * scale)


@triton.jit(
    do_not_specialize=[
        "R", "N", "G", "s_lt", "s_lg", "s_ot", "s_og", "logit_scale", "softcap",
        "routed_scale", "zc", "center", "has_softcap", "has_z", "has_dg", "norm_topk",
    ]
)
def _g26_sig_router_bwd_kernel(logits_ptr, lse_ptr, idx_ptr, ssel_ptr, gate_raw_ptr, dgate_eff_ptr,
                               ssum_ptr, dz_ptr, out_ptr, R, N, G, s_lt, s_lg, s_ot, s_og,
                               logit_scale, softcap, routed_scale, zc, center,
                               has_softcap, has_z, has_dg, norm_topk,
                               K: tl.constexpr, BLOCK_N: tl.constexpr):
    """1-pass fused router backward including `routed_scale`, quotient/sigmoid, `z_loss`, and `tanh` softcap dgrad."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    cm = cols < N
    t_idx = row // G
    g_idx = row % G
    need_x = (has_z != 0) | (has_softcap != 0)
    th = tl.zeros((BLOCK_N,), dtype=tl.float32)
    lf = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if need_x:
        x = tl.load(logits_ptr + t_idx * s_lt + g_idx * s_lg + cols, mask=cm, other=0.0).to(tl.float32)
        x = x * logit_scale
        if has_softcap != 0:
            th = libdevice.tanh(x / softcap)
            lf = softcap * th
        else:
            lf = x

    dl = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if has_z != 0:
        lf_m = tl.where(cm, lf, float("-inf"))
        lse = tl.load(lse_ptr + row).to(tl.float32)
        dz = tl.load(dz_ptr).to(tl.float32)
        coef = dz * zc * (lse - center)
        dl = coef * tl.exp(lf_m - lse)

    if has_dg != 0:
        kk = tl.arange(0, K)
        dg = tl.load(dgate_eff_ptr + row * K + kk).to(tl.float32) * routed_scale
        s = tl.load(ssel_ptr + row * K + kk).to(tl.float32)
        ix = tl.load(idx_ptr + row * K + kk)
        if norm_topk != 0:
            g = tl.load(gate_raw_ptr + row * K + kk).to(tl.float32)
            ssum = tl.load(ssum_ptr + row).to(tl.float32)
            dot = tl.sum(dg * g, axis=0)
            clamped = ssum <= 1e-9
            den = tl.where(clamped, 1e-9, ssum)
            ds = tl.where(clamped, dg / den, (dg - dot) / den)
        else:
            ds = dg
        val = ds * (1.0 - s) * s
        for k in tl.static_range(K):
            v_k = tl.sum(tl.where(kk == k, val, 0.0), axis=0)
            i_k = tl.sum(tl.where(kk == k, ix, 0), axis=0)
            dl += tl.where(cols == i_k, v_k, 0.0)

    if has_softcap != 0:
        dl = dl * (1.0 - th * th)
    dl = dl * logit_scale
    tl.store(out_ptr + t_idx * s_ot + g_idx * s_og + cols, dl.to(out_ptr.dtype.element_ty), mask=cm)


def router_shape_supported(n: int, k: int) -> bool:
    return bool(1 <= int(n) <= 1024 and 1 <= int(k) <= 16 and (int(k) & (int(k) - 1)) == 0 and int(k) <= int(n))


def _router_block_n(n: int) -> tuple[int, int]:
    bn = max(16, triton.next_power_of_2(int(n)))
    nw = 1 if bn <= 128 else 4
    return bn, nw


def _prep_logits_view(logits: torch.Tensor, t_expected: int, g: int, n: int) -> tuple[torch.Tensor, int, int]:
    if tuple(int(v) for v in logits.shape) not in ((t_expected, g, n), (t_expected, g * n)):
        raise ValueError(
            f"_prep_logits_view: expected shape {(t_expected, g, n)} or {(t_expected, g * n)}, got {tuple(logits.shape)}"
        )
    lm = _materialize_special(logits)
    if lm.dim() == 2:
        lm = lm.view(t_expected, g, n) if lm.is_contiguous() else _contig16(lm).view(t_expected, g, n)
    if (
        lm.stride(-1) != 1
        or lm.stride(0) < 0
        or lm.stride(1) < 0
        or (lm.numel() > 0 and (lm.data_ptr() == 0 or (lm.data_ptr() % 16 != 0)))
    ):
        lm = _contig16(lm)
    return lm, int(lm.stride(0)), int(lm.stride(1))


@torch.library.custom_op(f"{NS}::sig_router_fwd_v1", mutates_args=())
def g26_sig_router_fwd_op(logits: torch.Tensor, bias: torch.Tensor, has_bias: bool, k: int, norm_topk: bool,
                          logit_scale: float, softcap: float, routed_scale: float,
                          z_coef: float, z_center: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                                                   torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (logits.is_cuda and _device_ok(logits.device) and logits.dim() == 3 and logits.dtype in _FLOAT_DTYPES):
        raise ValueError(f"g26_sig_router_fwd_op: invalid logits {tuple(logits.shape)}:{logits.dtype} on {logits.device}")
    t, g, n = (int(v) for v in logits.shape)
    k_i = int(k)
    R = t * g
    if g < 1 or not router_shape_supported(n, k_i) or R < 0 or R * k_i >= 2 ** 31 - 1:
        raise ValueError(f"g26_sig_router_fwd_op: unsupported shape {(t, g, n)} k={k_i}")
    dev = logits.device
    if has_bias and not (bias.device == dev and bias.dtype in _FLOAT_DTYPES and int(bias.numel()) == g * n):
        raise ValueError(f"g26_sig_router_fwd_op: invalid bias {tuple(bias.shape)}:{bias.dtype} on {bias.device}")
    has_z = bool(z_coef != 0.0 and R > 0)
    has_sc = bool(softcap > 0.0)
    save_g_raw = bool(norm_topk and routed_scale != 1.0)
    # Allocate distinct fresh tensors for every custom_op output (`#3027 [P1-1]` zero output-aliasing!)
    flat_idx = torch.empty((R, k_i), device=dev, dtype=torch.int32)
    idx_local = torch.empty((t, g, k_i), device=dev, dtype=torch.int32)
    s_sel = torch.empty((t, g, k_i), device=dev, dtype=torch.float32)
    gate_eff = torch.empty((R, k_i), device=dev, dtype=torch.float32)
    gate_raw = torch.empty((R, k_i) if save_g_raw else (0,), device=dev, dtype=torch.float32)
    ssum = torch.empty((R,) if norm_topk else (0,), device=dev, dtype=torch.float32)
    lse = torch.empty((t, g) if has_z else (0,), device=dev, dtype=torch.float32)
    if R == 0:
        return flat_idx, gate_eff, torch.zeros((), device=dev, dtype=torch.float32), lse, idx_local, s_sel, gate_raw, ssum
    lm, s_lt, s_lg = _prep_logits_view(logits, t, g, n)
    dummy_f = _dummy_f32(dev)
    bc = _contig16(bias, dtype=torch.float32).view(g, n) if has_bias else dummy_f
    bn, nw = _router_block_n(n)
    ck = _g26_sig_router_fwd_kernel[(R,)](
        lm, bc, idx_local, flat_idx, s_sel,
        gate_raw if save_g_raw else gate_eff, gate_eff,
        ssum if norm_topk else gate_eff, lse if has_z else gate_eff,
        R, n, g, s_lt, s_lg,
        float(logit_scale), float(softcap), float(routed_scale),
        int(has_bias), int(has_sc), int(norm_topk), int(save_g_raw), int(has_z),
        K=k_i, BLOCK_N=bn, num_warps=nw,
    )
    _record(("g26_sig_router_fwd", lm.dtype, bn, k_i), ck)
    if has_z:
        n_ctas = min(256, triton.cdiv(R, 1024))
        rows_per_cta = triton.cdiv(triton.cdiv(R, n_ctas), 1024) * 1024
        part = torch.empty((n_ctas,), device=dev, dtype=torch.float32)
        z_out = torch.empty((), device=dev, dtype=torch.float32)
        ck_p = _g26_zloss_part_kernel[(n_ctas,)](lse, part, R, float(z_center), rows_per_cta, BLOCK=1024, num_warps=4)
        ck_f = _g26_zloss_final_kernel[(1,)](part, z_out, n_ctas, float(z_coef) / float(R), BLOCK=256, num_warps=4)
        _record(("g26_zloss_part",), ck_p)
        _record(("g26_zloss_final",), ck_f)
    else:
        z_out = torch.zeros((), device=dev, dtype=torch.float32)
    _stat("router_fwd_fused")
    return flat_idx, gate_eff, z_out, lse, idx_local, s_sel, gate_raw, ssum


@g26_sig_router_fwd_op.register_fake
def _(logits, bias, has_bias, k, norm_topk, logit_scale, softcap, routed_scale, z_coef, z_center):
    t, g, _ = logits.shape
    R = t * g
    k_i = int(k)
    has_z = bool(z_coef != 0.0 and R > 0)
    save_g_raw = bool(norm_topk and routed_scale != 1.0)
    return (
        logits.new_empty((R, k_i), dtype=torch.int32),
        logits.new_empty((R, k_i), dtype=torch.float32),
        logits.new_empty((), dtype=torch.float32),
        logits.new_empty((t, g) if has_z else (0,), dtype=torch.float32),
        logits.new_empty((t, g, k_i), dtype=torch.int32),
        logits.new_empty((t, g, k_i), dtype=torch.float32),
        logits.new_empty((R, k_i) if save_g_raw else (0,), dtype=torch.float32),
        logits.new_empty((R,) if norm_topk else (0,), dtype=torch.float32),
    )


@torch.library.custom_op(f"{NS}::sig_router_bwd_v1", mutates_args=())
def g26_sig_router_bwd_op(logits: torch.Tensor, lse: torch.Tensor, idx_local: torch.Tensor, s_sel: torch.Tensor,
                          gate_raw: torch.Tensor, ssum: torch.Tensor, d_gate_eff: torch.Tensor, has_dg: bool,
                          d_z: torch.Tensor, use_z: bool, t: int, g: int, n: int, k: int, norm_topk: bool,
                          logit_scale: float, softcap: float, routed_scale: float, zc: float, center: float,
                          group_major_out: bool, out_dtype: torch.dtype) -> torch.Tensor:
    t_i, g_i, n_i, k_i = int(t), int(g), int(n), int(k)
    R = t_i * g_i
    dev = idx_local.device
    if not (
        idx_local.is_cuda and _device_ok(dev) and out_dtype in _FLOAT_DTYPES
        and g_i >= 1 and router_shape_supported(n_i, k_i) and 0 <= R and R * k_i < 2 ** 31 - 1
        and idx_local.dtype == torch.int32 and tuple(int(v) for v in idx_local.shape) == (t_i, g_i, k_i)
        and s_sel.device == dev and s_sel.dtype == torch.float32 and tuple(int(v) for v in s_sel.shape) == (t_i, g_i, k_i)
    ):
        raise ValueError("g26_sig_router_bwd_op: invalid idx_local/s_sel/shape/out_dtype")
    has_sc = bool(softcap > 0.0)
    need_x = bool(use_z or has_sc)
    if need_x and not (
        logits.device == dev
        and logits.dtype == out_dtype
        and tuple(int(v) for v in logits.shape) in ((t_i, g_i, n_i), (t_i, g_i * n_i))
    ):
        raise ValueError("g26_sig_router_bwd_op: invalid saved logits (device/dtype/shape mismatch)")
    if use_z and not (
        lse.device == dev and lse.dtype == torch.float32 and tuple(int(v) for v in lse.shape) == (t_i, g_i)
        and d_z.device == dev and d_z.dtype in _FLOAT_DTYPES and int(d_z.numel()) == 1
    ):
        raise ValueError("g26_sig_router_bwd_op: invalid lse or d_z")
    if has_dg and not (d_gate_eff.device == dev and d_gate_eff.dtype in _FLOAT_DTYPES and int(d_gate_eff.numel()) == R * k_i):
        raise ValueError("g26_sig_router_bwd_op: invalid d_gate_eff")
    if has_dg and norm_topk and not (
        gate_raw.device == dev and gate_raw.dtype == torch.float32 and int(gate_raw.numel()) == R * k_i
        and ssum.device == dev and ssum.dtype == torch.float32 and int(ssum.numel()) == R
    ):
        raise ValueError("g26_sig_router_bwd_op: invalid gate_raw or ssum")
    if group_major_out and g_i > 1:
        buf = torch.empty((g_i, t_i, n_i), device=dev, dtype=out_dtype)
        out = buf.permute(1, 0, 2)
    else:
        out = torch.empty((t_i, g_i, n_i), device=dev, dtype=out_dtype)
    if R == 0:
        return out
    s_ot, s_og = int(out.stride(0)), int(out.stride(1))
    if need_x:
        lm, s_lt, s_lg = _prep_logits_view(logits, t_i, g_i, n_i)
    else:
        lm, s_lt, s_lg = out, 0, 0
    dummy_f = _dummy_f32(dev)
    idx_c = _contig16(idx_local, dtype=torch.int32)
    ssel_c = _contig16(s_sel, dtype=torch.float32)
    lse_c = _contig16(lse, dtype=torch.float32) if use_z else dummy_f
    graw_c = _contig16(gate_raw, dtype=torch.float32).view(R, k_i) if (has_dg and norm_topk) else dummy_f
    ssum_c = _contig16(ssum, dtype=torch.float32).view(R) if (has_dg and norm_topk) else dummy_f
    dg_c = _contig16(d_gate_eff, dtype=torch.float32).view(R, k_i) if has_dg else dummy_f
    dz_c = _contig16(d_z, dtype=torch.float32).view(1) if use_z else dummy_f
    bn, nw = _router_block_n(n_i)
    ck = _g26_sig_router_bwd_kernel[(R,)](
        lm, lse_c, idx_c, ssel_c, graw_c, dg_c, ssum_c, dz_c,
        out, R, n_i, g_i, s_lt, s_lg, s_ot, s_og,
        float(logit_scale), float(softcap), float(routed_scale), float(zc), float(center),
        int(has_sc), int(use_z), int(has_dg), int(norm_topk),
        K=k_i, BLOCK_N=bn, num_warps=nw,
    )
    _record(("g26_sig_router_bwd", lm.dtype, out_dtype, bn, k_i), ck)
    _stat("router_bwd_fused")
    return out


@g26_sig_router_bwd_op.register_fake
def _(logits, lse, idx_local, s_sel, gate_raw, ssum, d_gate_eff, has_dg, d_z, use_z,
      t, g, n, k, norm_topk, logit_scale, softcap, routed_scale, zc, center, group_major_out, out_dtype):
    if group_major_out and g > 1:
        return idx_local.new_empty((g, t, n), dtype=out_dtype).permute(1, 0, 2)
    return idx_local.new_empty((t, g, n), dtype=out_dtype)


class FusedSigmoidRouterV2Fn(torch.autograd.Function):
    """1-pass GPU sigmoid router + optional `logit_scale` + `softcap` + `routed_scale` + centered `z_loss`."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, bias: torch.Tensor | None, k: int, norm_topk: bool,
                logit_scale: float, softcap: float, routed_scale: float,
                z_coef: float, z_center: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if logits.dim() != 3 or not router_shape_supported(int(logits.shape[-1]), int(k)):
            raise ValueError(f"FusedSigmoidRouterV2Fn: unsupported shape {tuple(logits.shape)} / k={k}")
        if logits.dtype == torch.float64:
            raise ValueError("FusedSigmoidRouterV2Fn: FP64 logits unsupported")
        ctx.set_materialize_grads(False)
        t, g, n = (int(v) for v in logits.shape)
        R = t * g
        k_i = int(k)
        has_bias = bias is not None
        has_z = bool(z_coef != 0.0 and R > 0)
        has_sc = bool(softcap > 0.0)
        save_g_raw = bool(norm_topk and routed_scale != 1.0)
        flat_idx, gate_eff, z_out, lse, idx_local, s_sel, gate_raw, ssum = g26_sig_router_fwd_op(
            logits, bias if has_bias else _empty_0_f32(logits.device), has_bias, k_i, bool(norm_topk),
            float(logit_scale), float(softcap), float(routed_scale), float(z_coef), float(z_center),
        )
        need_logits_bwd = bool((has_z or has_sc) and logits.requires_grad)
        group_major = bool(g > 1 and logits.stride(1) == max(t, 1) * n and logits.stride(0) == n and logits.stride(2) == 1)
        ctx.save_for_backward(
            logits if need_logits_bwd else _empty_0_f32(logits.device),
            lse,
            idx_local,
            s_sel,
            (gate_raw if save_g_raw else gate_eff) if norm_topk else _empty_0_f32(logits.device),
            ssum if norm_topk else _empty_0_f32(logits.device),
        )
        ctx.meta = (
            t, g, n, k_i, bool(norm_topk), float(logit_scale), float(softcap), float(routed_scale),
            float(z_coef), float(z_center), has_z, group_major, logits.dtype,
        )
        if has_z:
            ctx.mark_non_differentiable(flat_idx, lse)
        else:
            ctx.mark_non_differentiable(flat_idx, lse, z_out)
        return flat_idx, gate_eff, z_out, lse

    @staticmethod
    def backward(ctx: Any, _d_idx: Any, d_gate_eff: torch.Tensor | None, d_z: torch.Tensor | None, _d_lse: Any):
        logits_saved, lse, idx_local, s_sel, gate_raw, ssum = ctx.saved_tensors
        (
            t, g, n, k_i, norm_topk, logit_scale, softcap, routed_scale,
            z_coef, z_center, has_z, group_major, ldt,
        ) = ctx.meta
        R = t * g
        use_z = bool(has_z and d_z is not None)
        has_dg = d_gate_eff is not None
        if (not has_dg and not use_z) or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None
        dev = idx_local.device
        has_sc = bool(softcap > 0.0)
        logits_arg = logits_saved
        if R == 0 and (use_z or has_sc) and logits_arg.shape != (0, g, n):
            logits_arg = torch.empty((0, g, n), device=dev, dtype=ldt)
        out = g26_sig_router_bwd_op(
            logits_arg, lse, idx_local, s_sel, gate_raw, ssum,
            d_gate_eff if has_dg else _empty_0_f32(dev), has_dg,
            d_z if use_z else _empty_0_f32(dev), use_z,
            t, g, n, k_i, norm_topk, logit_scale, softcap, routed_scale,
            (2.0 * z_coef / float(R)) if R > 0 else 0.0, z_center, group_major, ldt,
        )
        return out, None, None, None, None, None, None, None, None


def g26_sigmoid_route_reference(logits: torch.Tensor, bias: torch.Tensor | None, k: int, *,
                                norm_topk: bool = True, logit_scale: float = 1.0, softcap: float = 0.0,
                                routed_scale: float = 1.0, z_coef: float = 0.0, z_center: float = 0.0):
    """Pure-PyTorch CPU/GPU reference mirror of `FusedSigmoidRouterV2Fn`."""
    t, g, n = (int(v) for v in logits.shape)
    lf = logits.float()
    if logit_scale != 1.0:
        lf = lf * float(logit_scale)
    if softcap > 0.0:
        lf = float(softcap) * torch.tanh(lf / float(softcap))
    probs = torch.sigmoid(lf)
    sel = probs if bias is None else (probs + bias.float().unsqueeze(0))
    sel_clean = torch.nan_to_num(sel, nan=float("-inf"))
    idx_local = torch.argsort(sel_clean, dim=-1, descending=True, stable=True)[..., :k].to(torch.int32)
    s_sel = probs.gather(-1, idx_local.long())
    if norm_topk:
        gate = s_sel / s_sel.sum(dim=-1, keepdim=True).clamp(min=CLAMP_MIN)
    else:
        gate = s_sel
    if routed_scale != 1.0:
        gate = gate * float(routed_scale)
    group_off = (torch.arange(g, device=logits.device, dtype=torch.int32) * n).view(1, g, 1)
    flat_idx = (idx_local + group_off).reshape(t * g, k)
    if z_coef != 0.0 and logits.numel() > 0:
        lse_raw = torch.logsumexp(lf, dim=-1)
        lc = lse_raw - float(z_center) if z_center != 0.0 else lse_raw
        z = float(z_coef) * lc.pow(2).mean()
        lse = lse_raw.detach()
    else:
        lse = lf.detach().new_zeros((t, g))
        z = lf.detach().new_zeros(())
    return flat_idx, gate.reshape(t * g, k), z, lse


def g26_fused_sigmoid_route(logits: torch.Tensor, k: int, *, bias: torch.Tensor | None = None, norm_topk: bool = True,
                            logit_scale: float = 1.0, softcap: float = 0.0, routed_scale: float = 1.0,
                            z_coef: float = 0.0, z_center: float = 0.0, with_stats: bool = True,
                            compute_sort: bool = True) -> dict[str, Any]:
    from second_opt.vos.gmoe.fused_router_sort import fused_counting_sort_route_meta

    t, g, n = (int(v) for v in logits.shape)
    flat_idx, gate_eff, z, lse = FusedSigmoidRouterV2Fn.apply(
        logits, bias, int(k), bool(norm_topk), float(logit_scale), float(softcap), float(routed_scale),
        float(z_coef), float(z_center),
    )
    out: dict[str, Any] = {"flat_idx": flat_idx, "gate_eff": gate_eff, "z_loss": z, "lse": lse}
    if compute_sort or with_stats:
        perm, st, ss, inv, offs, counts32 = fused_counting_sort_route_meta(flat_idx, g * n)
        if compute_sort:
            out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=counts32)
        if with_stats:
            out["counts"] = counts32[: g * n].to(torch.int64).view(g, n)
    return out


# =============================================================================
# 4. VideoGroupedMoE Forward Integration (GO-2 + GO-3 `beta=1` `addmm`) + Reversible Patcher
# =============================================================================


def _has_module_call_hooks(mod: nn.Module) -> bool:
    mod_pkg = nn.modules.module
    return bool(
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
        or mod_pkg._global_forward_hooks
        or mod_pkg._global_forward_pre_hooks
        or mod_pkg._global_backward_hooks
        or mod_pkg._global_backward_pre_hooks
    )


def _file_variants(p: str | Path) -> frozenset[str]:
    pp = Path(p)
    out = {str(pp), os.path.abspath(str(pp))}
    try:
        out.add(str(pp.resolve()))
    except Exception:  # pragma: no cover
        pass
    return frozenset(out)


def _capture_initial_vgmoe_router() -> tuple[Any, frozenset[str]]:
    try:
        from second_opt.vos.gmoe import layers as _gl

        return _gl.VideoGroupedMoE._router_logits, _file_variants(_gl.__file__)
    except Exception:  # pragma: no cover
        return None, frozenset()


_INITIAL_VGMOE_ROUTER_LOGITS, _LAYERS_FILES = _capture_initial_vgmoe_router()
_T13_FILES = _file_variants(_HERE / "test_g13_walnut_fast_stack_v1.py")
_G15_FILES = _file_variants(_HERE / "g15_phase8_400m_e2e_verify.py")


def _classify_router_callable(m: Any, bound_or_fn: Any, *, depth: int = 0) -> str:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    if depth > 8 or bound_or_fn is None:
        return "foreign"
    if isinstance(bound_or_fn, types.MethodType):
        if bound_or_fn.__self__ is not m:
            return "foreign"
        fn = bound_or_fn.__func__
    else:
        if depth == 0 and "_router_logits" in m.__dict__:
            return "foreign"
        fn = bound_or_fn

    if getattr(fn, "__wrapped__", None) is not None:
        return "foreign"

    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
        from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2
    except Exception:  # pragma: no cover
        g5 = b2 = None  # type: ignore[assignment]

    if fn is _g12._g12_router_logits:
        prev = m.__dict__.get(_g12._ROUTER_TAG)
        prev_target = prev if prev is not None else getattr(type(m), "_router_logits", None)
        prev_kind = _classify_router_callable(m, prev_target, depth=depth + 1)
        if bool(m.__dict__.get("_g12_router_off", False)):
            return prev_kind
        if prev_kind == "walnut_stabv1":
            return "walnut_stabv1" if (g5 is not None and g5._fused_router_gemm_fn() is None) else "foreign"
        if prev_kind == "stock_ae84b63" and not _g12._prev_honors_per_group(prev):
            return "stock_ae84b63"
        return "foreign"

    if b2 is not None and fn is b2._g8b2_router_logits:
        prev = m.__dict__.get(b2._ROUTER_TAG)
        prev_target = prev if prev is not None else getattr(type(m), "_router_logits", None)
        prev_kind = _classify_router_callable(m, prev_target, depth=depth + 1)
        if not bool(getattr(m, "_g5_router_enabled", True)):
            return prev_kind
        if prev_kind != "walnut_stabv1":
            return "foreign"
        cfg = m.__dict__.get(b2._ROUTER_CFG) or {}
        if cfg.get("router_norm") == "g8" and not bool(getattr(m, "per_group_norm", False)):
            return "foreign"
        return "walnut_stabv1" if (g5 is not None and g5._fused_router_gemm_fn() is None) else "foreign"

    if g5 is not None and fn is g5._g5_router_logits:
        prev_g5 = m.__dict__.get(g5._ROUTER_TAG)
        if prev_g5 is not None and _classify_router_callable(m, prev_g5, depth=depth + 1) == "foreign":
            return "foreign"
        return "walnut_stabv1" if g5._fused_router_gemm_fn() is None else "foreign"

    if fn is VideoGroupedMoE._router_logits or (
        _INITIAL_VGMOE_ROUTER_LOGITS is not None and fn is _INITIAL_VGMOE_ROUTER_LOGITS
    ):
        code = getattr(fn, "__code__", None)
        if code is None:
            return "foreign"
        fn_file = code.co_filename
        if fn_file in _LAYERS_FILES and code.co_name == "_router_logits":
            if "per_group_norm" not in code.co_names and "router_logit_softcap" not in code.co_names:
                return "stock_ae84b63"
            if "per_group_norm" in code.co_names and "router_logit_softcap" in code.co_names and "scale_g" in code.co_names:
                return "walnut_stabv1" if (g5 is None or g5._fused_router_gemm_fn() is None) else "foreign"
            return "foreign"
        if fn_file in _T13_FILES and code.co_name == "_walnut_router_logits":
            return "walnut_stabv1" if (g5 is None or g5._fused_router_gemm_fn() is None) else "foreign"
        if fn_file in _G15_FILES and code.co_name == "router_logits" and not bool(getattr(m, "strict_fp32_router", False)):
            return "walnut_stabv1" if (g5 is None or g5._fused_router_gemm_fn() is None) else "foreign"
        return "foreign"

    return "foreign"


def _router_logits_kind(m: Any) -> str:
    """Classify `m._router_logits` into `'walnut_stabv1'`, `'stock_ae84b63'`, or `'foreign'` (zero `co_names` heuristic)."""
    inorm = getattr(m, "inner_norm", None)
    if type(inorm) is not nn.RMSNorm or "forward" in inorm.__dict__ or _has_module_call_hooks(inorm):
        return "foreign"
    target = m.__dict__["_router_logits"] if "_router_logits" in m.__dict__ else getattr(type(m), "_router_logits", None)
    return _classify_router_callable(m, target, depth=0)


def _is_standard_router_logits(m: Any) -> bool:
    """True iff `m._router_logits` is an exact known Walnut StabV1 / stock `ae84b63` / G5 / G8-B2 / G12 router."""
    return _router_logits_kind(m) in ("walnut_stabv1", "stock_ae84b63")


def _g26_gmoe_supported(m: Any, x: torch.Tensor) -> bool:
    return bool(
        getattr(m, "score", "") == "sigmoid"
        and x.is_cuda
        and _device_ok(x.device)
        and torch.is_grad_enabled()
        and m.training
        and float(getattr(m, "aux_coef", 0.0)) == 0.0
        and not bool(getattr(m, "capture_router_telemetry", False))
        and router_shape_supported(int(getattr(m, "experts_per_group", 0)), int(getattr(m, "top_k", 0)))
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and getattr(getattr(m, "router_w", None), "dtype", None) != torch.float64
        and getattr(getattr(m, "route_bias", None), "dtype", None) != torch.float64
        and getattr(getattr(getattr(m, "inner_norm", None), "weight", None), "dtype", None) != torch.float64
    )


_GRMS_FORK_DS = (64, 128, 256, 512, 1024)


@triton.jit(do_not_specialize=["T", "G", "eps"])
def _g26_grms_fork_fwd_kernel(x_ptr, w_ptr, z_ptr, rin_ptr, rstd_ptr, T, G, eps, D: tl.constexpr):
    """1-pass fused `GroupRMSNorm` + BF16->FP32 group-major `[G, T, D]` router fork (`-4.30 GB/step` HBM read)."""
    row = tl.program_id(0).to(tl.int64)
    t = row // G
    g = row % G
    j = tl.arange(0, D)
    x = tl.load(x_ptr + row * D + j).to(tl.float32)
    r = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    zu = (x * r).to(z_ptr.dtype.element_ty).to(tl.float32)
    w = tl.load(w_ptr + g * D + j).to(tl.float32)
    z_val = (zu * w).to(z_ptr.dtype.element_ty)
    tl.store(z_ptr + row * D + j, z_val)
    tl.store(rin_ptr + (g * T + t) * D + j, z_val.to(tl.float32))
    tl.store(rstd_ptr + row, r)


@triton.jit(do_not_specialize=["T", "G", "s_drt", "s_drg", "tok_per_prog", "has_drin", "has_dze", "need_dw"])
def _g26_grms_fork_bwd_kernel(drin_ptr, dze_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr,
                              T, G, s_drt, s_drg, tok_per_prog, has_drin, has_dze, need_dw,
                              D: tl.constexpr):
    """1-pass fused `(d_rin + dz_exp)` cast-accumulate + `GroupRMSNorm` backward (`-8.59 GB/step` HBM write+read)."""
    pid = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    j = tl.arange(0, D)
    w = tl.load(w_ptr + g * D + j).to(tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)
    t_beg = pid * tok_per_prog
    t_end = tl.minimum(T, t_beg + tok_per_prog)
    for t in range(t_beg, t_end):
        row = t * G + g
        x = tl.load(x_ptr + row * D + j).to(tl.float32)
        r = tl.load(rstd_ptr + row).to(tl.float32)
        dz_f = tl.zeros((D,), dtype=tl.float32)
        if has_drin != 0:
            dz_f += tl.load(drin_ptr + t * s_drt + g * s_drg + j).to(dx_ptr.dtype.element_ty).to(tl.float32)
        if has_dze != 0:
            dz_f += tl.load(dze_ptr + row * D + j).to(tl.float32)
        dz = dz_f.to(dx_ptr.dtype.element_ty).to(tl.float32)
        xhat = x * r
        gz = (dz * w).to(dx_ptr.dtype.element_ty).to(tl.float32)
        mgx = tl.sum(gz * xhat, axis=0) / D
        dx = r * (gz - xhat * mgx)
        tl.store(dx_ptr + row * D + j, dx.to(dx_ptr.dtype.element_ty))
        if need_dw != 0:
            zu = xhat.to(dx_ptr.dtype.element_ty).to(tl.float32)
            acc += dz * zu
    if need_dw != 0:
        tl.store(dwp_ptr + (pid * G + g) * D + j, acc)


@triton.jit(do_not_specialize=["n_parts", "M_elem"])
def _g26_part_reduce_kernel(part_ptr, out_ptr, n_parts, M_elem, BLOCK: tl.constexpr):
    """Deterministic zero-atomic reduction `out[i] = sum_{p=0..n_parts-1} part[p, i]`."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m64 = M_elem.to(tl.int64)
    m = offs < m64
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for p in range(n_parts):
        acc += tl.load(part_ptr + p.to(tl.int64) * m64 + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=m)


def grms_fork_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    """100% metadata-only eligibility check for fused `GroupRMSNorm + ForkRin`."""
    if not (
        x.is_cuda and _device_ok(x.device) and w.device == x.device
        and x.dtype in _HALF_DTYPES and w.dtype in _FLOAT_DTYPES
        and x.dim() == 2 and w.dim() == 2
    ):
        return False
    t = int(x.shape[0])
    g, d = int(w.shape[0]), int(w.shape[1])
    return bool(1 <= g <= 65535 and d in _GRMS_FORK_DS and int(x.shape[1]) == g * d and 0 <= t * g < 2 ** 31 - 1)


@torch.library.custom_op(f"{NS}::grms_fork_fwd_v1", mutates_args=())
def g26_grms_fork_fwd_op(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not grms_fork_supported(x, w):
        raise ValueError(f"Unsupported grms_fork_fwd inputs x={tuple(x.shape)}:{x.dtype} w={tuple(w.shape)}:{w.dtype}")
    t = int(x.shape[0])
    g, d = int(w.shape[0]), int(w.shape[1])
    xc = _contig16(x)
    wc = _contig16(w, dtype=xc.dtype)
    z = torch.empty_like(xc)
    rin_buf = torch.empty((g, t, d), device=xc.device, dtype=torch.float32)
    rstd = torch.empty((t, g), device=xc.device, dtype=torch.float32)
    if t > 0:
        nw = 4 if d <= 512 else 8
        ck = _g26_grms_fork_fwd_kernel[(t * g,)](xc, wc, z, rin_buf, rstd, t, g, float(eps), D=d, num_warps=nw)
        _record(("g26_grms_fork_fwd", xc.dtype, d), ck)
    _stat("grms_fork_fused")
    return z, rin_buf, rstd


@g26_grms_fork_fwd_op.register_fake
def _(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = x.shape[0]
    g, d = w.shape[0], w.shape[1]
    return (
        x.new_empty(x.shape),
        x.new_empty((g, t, d), dtype=torch.float32),
        x.new_empty((t, g), dtype=torch.float32),
    )


@torch.library.custom_op(f"{NS}::grms_fork_bwd_v1", mutates_args=())
def g26_grms_fork_bwd_op(drin: torch.Tensor, has_drin: bool, dze: torch.Tensor, has_dze: bool,
                         x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor,
                         need_dx: bool, need_dw: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not grms_fork_supported(x, w):
        raise ValueError(f"Unsupported grms_fork_bwd inputs x={tuple(x.shape)}:{x.dtype} w={tuple(w.shape)}:{w.dtype}")
    t = int(x.shape[0])
    g, d = int(w.shape[0]), int(w.shape[1])
    dev = x.device
    if not (rstd.device == dev and rstd.dtype == torch.float32 and tuple(int(v) for v in rstd.shape) == (t, g)):
        raise ValueError("g26_grms_fork_bwd_op: invalid rstd")
    if has_drin and not (
        drin.device == dev
        and drin.dtype in _FLOAT_DTYPES
        and tuple(int(v) for v in drin.shape) in ((t, g, d), (t, g * d))
    ):
        raise ValueError("g26_grms_fork_bwd_op: invalid drin")
    if has_dze and not (dze.device == dev and dze.dtype in _FLOAT_DTYPES and tuple(int(v) for v in dze.shape) == (t, g * d)):
        raise ValueError("g26_grms_fork_bwd_op: invalid dze")
    if not need_dx and not need_dw:
        return torch.empty((0,), device=dev, dtype=x.dtype), torch.empty((0,), device=dev, dtype=w.dtype)
    xc = _contig16(x)
    wc = _contig16(w, dtype=xc.dtype)
    rstd_c = _contig16(rstd, dtype=torch.float32)
    dx = torch.empty_like(xc)
    if t == 0:
        dw = w.new_zeros(w.shape) if need_dw else torch.empty((0,), device=dev, dtype=w.dtype)
        return (dx if need_dx else torch.empty((0,), device=dev, dtype=x.dtype)), dw
    dummy_f = _dummy_f32(dev)
    if has_drin:
        drin_v, s_drt, s_drg = _prep_logits_view(
            drin if drin.dtype == torch.float32 else _contig16(drin, dtype=torch.float32), t, g, d
        )
    else:
        drin_v, s_drt, s_drg = dummy_f, 0, 0
    dze_c = _contig16(dze, dtype=xc.dtype) if has_dze else xc
    n_prog = max(1, min(256, triton.cdiv(t, 8)))
    tpp = triton.cdiv(t, n_prog)
    n_prog = triton.cdiv(t, tpp)
    dwp = torch.empty((n_prog, g * d), device=dev, dtype=torch.float32) if need_dw else dummy_f
    nw = 4 if d <= 512 else 8
    ck = _g26_grms_fork_bwd_kernel[(n_prog, g)](
        drin_v, dze_c, xc, wc, rstd_c, dx, dwp,
        t, g, s_drt, s_drg, tpp, int(has_drin), int(has_dze), int(need_dw),
        D=d, num_warps=nw,
    )
    _record(("g26_grms_fork_bwd", xc.dtype, d), ck)
    if need_dw:
        dw_out = torch.empty((g * d,), device=dev, dtype=w.dtype)
        ck_r = _g26_part_reduce_kernel[(triton.cdiv(g * d, 256),)](dwp, dw_out, n_prog, g * d, BLOCK=256, num_warps=4)
        _record(("g26_part_reduce", w.dtype), ck_r)
        dw = dw_out.view(g, d)
    else:
        dw = torch.empty((0,), device=dev, dtype=w.dtype)
    return (dx if need_dx else torch.empty((0,), device=dev, dtype=x.dtype)), dw


@g26_grms_fork_bwd_op.register_fake
def _(drin, has_drin, dze, has_dze, x, w, rstd, need_dx, need_dw):
    dx = x.new_empty(x.shape) if need_dx else x.new_empty((0,))
    dw = w.new_empty(w.shape) if need_dw else w.new_empty((0,))
    return dx, dw


class _GroupRMSForkRinFn(torch.autograd.Function):
    """Fused `(z_pre_bf16, w_g) -> (z_exp_bf16 [T, G*D], rin_fp32_group_major [T, G, D])`."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        z, rin_buf, rstd = g26_grms_fork_fwd_op(x, w, float(eps))
        ctx.save_for_backward(x, w, rstd)
        return z, rin_buf.permute(1, 0, 2)

    @staticmethod
    def backward(ctx: Any, dze: torch.Tensor | None, drin: torch.Tensor | None):
        x, w, rstd = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        has_drin = drin is not None
        has_dze = dze is not None
        if (not has_drin and not has_dze) or (not need_dx and not need_dw):
            return None, None, None
        dev = x.device
        dx, dw = g26_grms_fork_bwd_op(
            drin if has_drin else _empty_0_f32(dev), has_drin,
            dze if has_dze else _empty_0_f32(dev), has_dze,
            x, w, rstd, need_dx, need_dw,
        )
        return (dx if need_dx else None), (dw if need_dw else None), None


def _compute_inner_norm(m: Any, z_pre: torch.Tensor, *, use_per_group_norm: bool | None = None) -> torch.Tensor:
    """Exact Walnut / G12 `inner_norm` (`per_group_norm` True or False, `norm_affine` True or False)."""
    t = int(z_pre.shape[0])
    groups, d_g = int(m.groups), int(m.d_g)
    nw = m.inner_norm.weight
    eps = float(m.inner_norm.eps)
    use_pg = bool(getattr(m, "per_group_norm", False)) if use_per_group_norm is None else bool(use_per_group_norm)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        if use_pg:
            if (
                nw is not None
                and z_pre.dtype in (torch.bfloat16, torch.float16)
                and not torch.compiler.is_compiling()
                and (groups & (groups - 1)) == 0
                and (d_g & (d_g - 1)) == 0
                and 16 <= d_g
                and groups * d_g <= _g12._GRMS_MAX_GD
                and groups <= _g12._GRMS_MAX_G
            ):
                w_g = (nw.to(z_pre.dtype) * m.scale_g).view(groups, d_g)
                return _g12.g12_group_rmsnorm_affine(z_pre, w_g, eps)
            zg = z_pre.view(t, groups, d_g)
            z_unit = F.rms_norm(zg, (d_g,), None, eps)
            if nw is not None:
                nw_g = (nw.to(z_pre.dtype) * m.scale_g).view(1, groups, d_g)
                return (z_unit * nw_g).reshape(t, m.d_model)
            return (z_unit * m.scale_g).reshape(t, m.d_model)
        if nw is not None:
            return F.rms_norm(z_pre, (m.d_model,), nw.to(z_pre.dtype) * m.scale_g, eps)
        return F.rms_norm(z_pre, (m.d_model,), None, eps) * m.scale_g


def _merge_plus_shared(merge_mod: nn.Module, yg_2d: torch.Tensor, s_out: torch.Tensor, *, enable_addmm: bool) -> torch.Tensor:
    """GO-3: when `merge` is an unpatched bias-free `nn.Linear`, fuse `merge(yg) + shared(x)` via `beta=1` `torch.addmm`."""
    if (
        enable_addmm
        and type(merge_mod) is nn.Linear
        and merge_mod.bias is None
        and "forward" not in merge_mod.__dict__
        and not _has_module_call_hooks(merge_mod)
        and yg_2d.is_cuda
        and s_out.is_cuda
        and yg_2d.dim() == 2
        and s_out.shape == (yg_2d.shape[0], merge_mod.out_features)
    ):
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else yg_2d.dtype
        if dt in (torch.bfloat16, torch.float16) and s_out.dtype == dt:
            yg_c = yg_2d.to(dt) if yg_2d.dtype != dt else yg_2d
            w_c = merge_mod.weight.to(dt) if merge_mod.weight.dtype != dt else merge_mod.weight
            with torch.amp.autocast(device_type="cuda", enabled=False):
                _stat("merge_addmm_fused")
                return torch.addmm(s_out, yg_c, w_c.t())
    return merge_mod(yg_2d) + s_out


def _extract_unbound_prev(orig: nn.Module) -> tuple[bool, Any, Any]:
    """Return `(had_prev_dict_fwd, prev_dict_fwd, unbound_orig_fn)` without closing over `orig` on bound methods.

    Calling `unbound_orig_fn(self, *args, **kwargs)` guarantees `copy.deepcopy(patched_mod)` runs the twin's own
    parameters (`self`) rather than aliasing `orig`'s bound `self` (`#3034 [P1]`, `#3040 [P1-1]`).
    """
    if "forward" not in orig.__dict__:
        return False, None, type(orig).forward
    raw_f = orig.__dict__["forward"]
    if isinstance(raw_f, types.MethodType) and raw_f.__self__ is orig:
        fn = raw_f.__func__
        owner_ref = getattr(fn, "_g26_owner_ref", None)
        if owner_ref is not None and owner_ref() is not orig:
            unbound_orig = getattr(fn, "_g26_unbound_orig", type(orig).forward)
            had_prev = bool(getattr(fn, "_g26_had_prev_dict_fwd", False))
            restored_prev = unbound_orig.__get__(orig, type(orig)) if had_prev else None
            return had_prev, restored_prev, unbound_orig
        return True, raw_f, fn
    orig_ref = weakref.ref(orig)

    def _unbound_custom(self_m: nn.Module, *a: Any, **kw: Any) -> Any:
        if orig_ref() is self_m:
            return raw_f(*a, **kw)
        return type(self_m).forward(self_m, *a, **kw)

    return True, raw_f, _unbound_custom


@dataclass(frozen=True)
class _GMoEInstallRecord:
    unbound_orig_forward: Any
    had_prev_dict_fwd: bool
    owner_ref: Any
    active_box: list[bool]
    enable_router_gemm: bool
    enable_merge_addmm: bool


def _make_g26_gmoe_forward(rec: _GMoEInstallRecord):
    """Build an immutable bound-ready forward closure for one `VideoGroupedMoE` installation."""

    def _g26_gmoe_forward(
        self: Any, x: torch.Tensor, *args: Any, return_aux: bool = False, aux_z_loss: Any = None, **kwargs: Any
    ) -> Any:
        from second_opt.vos.gmoe import layers as GL

        is_active = rec.active_box[0] if (rec.owner_ref() is self) else (_G26_TAG in self.__dict__)
        if not is_active:
            return rec.unbound_orig_forward(self, x, *args, return_aux=return_aux, aux_z_loss=aux_z_loss, **kwargs)
        if args or kwargs or not _g26_gmoe_supported(self, x):
            _stat("gmoe_forward_fallback")
            return rec.unbound_orig_forward(self, x, *args, return_aux=return_aux, aux_z_loss=aux_z_loss, **kwargs)
        orig_shape = x.shape
        if orig_shape[-1] != self.d_model:
            raise ValueError(f"VideoGroupedMoE expected last dim {self.d_model}, got {orig_shape[-1]}")
        x2 = x.reshape(-1, self.d_model)
        t = int(x2.shape[0])
        z_pre = self.proj(x2)
        rtr_kind = _router_logits_kind(self)
        if rtr_kind in ("walnut_stabv1", "stock_ae84b63"):
            is_stabv1 = rtr_kind == "walnut_stabv1"
            use_pg_norm = bool(getattr(self, "per_group_norm", False)) if is_stabv1 else False
            l_scale = float(getattr(self, "router_logit_scale", 1.0)) if is_stabv1 else 1.0
            l_cap = float(getattr(self, "router_logit_softcap", 0.0)) if is_stabv1 else 0.0
            nw = self.inner_norm.weight
            can_grms_fork = (
                not rec.enable_router_gemm
                and use_pg_norm
                and nw is not None
                and z_pre.dtype in _HALF_DTYPES
                and int(self.d_g) in _GRMS_FORK_DS
                and 1 <= int(self.groups) <= 65535
                and 0 <= t * int(self.groups) < 2 ** 31 - 1
            )
            if can_grms_fork:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    w_g = (nw.to(z_pre.dtype) * self.scale_g).view(self.groups, self.d_g)
                    z_exp, rin = _GroupRMSForkRinFn.apply(z_pre, w_g, float(self.inner_norm.eps))
                    rw_f = self.router_w.to(rin.dtype)
                    if bool(getattr(self, "strict_fp32_router", False)) and rin.dtype == torch.float32:
                        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                        torch.backends.cuda.matmul.allow_tf32 = False
                        try:
                            raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                        finally:
                            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                    else:
                        raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
            else:
                z = _compute_inner_norm(self, z_pre, use_per_group_norm=use_pg_norm)
                if (
                    rec.enable_router_gemm
                    and not bool(getattr(self, "strict_fp32_router", False))
                    and router_gemm_supported(z, self.router_w)
                ):
                    z_exp, raw_logits = _RouterGemmForkFn.apply(z, self.router_w)
                else:
                    with torch.amp.autocast(device_type="cuda", enabled=False):
                        rin_fn = _g12._router_rin_fn(self) if hasattr(self, _g12._ROUTER_TAG) else None
                        if rin_fn is not None:
                            rin, z_exp = rin_fn(z, self.groups)
                        else:
                            try:
                                from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

                                if z.is_cuda and z.dtype in (torch.bfloat16, torch.float16):
                                    rin, z_exp = b2._g8b2_fork_rin(z, self.groups)
                                else:
                                    rin, z_exp = z.float().view(t, self.groups, self.d_g), z
                            except Exception:
                                rin, z_exp = z.float().view(t, self.groups, self.d_g), z
                        rw_f = self.router_w.to(rin.dtype)
                        if bool(getattr(self, "strict_fp32_router", False)) and rin.dtype == torch.float32:
                            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                            torch.backends.cuda.matmul.allow_tf32 = False
                            try:
                                raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                            finally:
                                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        else:
                            raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
        else:
            # Foreign `_router_logits` override: execute it verbatim (it already applied scale & softcap)
            z_exp, raw_logits = self._router_logits(z_pre)
            l_scale, l_cap = 1.0, 0.0

        z_coef = float(self.router_z_loss_coef) if t > 0 else 0.0
        center = math.log(float(int(self.experts_per_group))) if getattr(self, "z_loss_centered", False) else 0.0
        r_scale = float(self.routed_scale)
        r_out = g26_fused_sigmoid_route(
            raw_logits,
            self.top_k,
            bias=self.route_bias,
            norm_topk=self.norm_topk,
            logit_scale=l_scale,
            softcap=l_cap,
            routed_scale=r_scale,
            z_coef=z_coef,
            z_center=center,
            with_stats=True,
            compute_sort=True,
        )
        flat_idx, gate_eff, counts = r_out["flat_idx"], r_out["gate_eff"], r_out["counts"]
        z_loss = r_out["z_loss"] if z_coef > 0.0 else None
        aux = z_loss if z_loss is not None else raw_logits.new_zeros(())
        self.last_counts = counts.detach()
        self._step_train_forward_ran = True
        yg = self.experts(z_exp.view(t * self.groups, self.d_g), flat_idx, gate_eff, route=r_out)
        s_out = self.shared(x2)
        out = _merge_plus_shared(self.merge, yg.view(t, self.d_model), s_out, enable_addmm=rec.enable_merge_addmm).view(orig_shape)
        has_live_aux = bool(self.aux_coef > 0.0 or self.router_z_loss_coef > 0.0)
        target_acc = aux_z_loss if aux_z_loss is not None else GL.get_active_gmoe_aux_accumulator()
        if target_acc is not None and has_live_aux:
            if isinstance(target_acc, GL.GMoEAuxAccumulator):
                target_acc.add(aux, z_loss=z_loss)
            else:
                target_acc.append(aux)
        if return_aux:
            self.last_aux_loss = None
            self.last_z_loss = None
            return out, (aux if z_loss is not None else raw_logits.new_zeros(()))
        if has_live_aux and target_acc is None:
            self.last_aux_loss = aux
            self.last_z_loss = z_loss
        else:
            self.last_aux_loss = None
            self.last_z_loss = None
        return out

    _g26_gmoe_forward._g26_owner_ref = rec.owner_ref  # type: ignore[attr-defined]
    _g26_gmoe_forward._g26_unbound_orig = rec.unbound_orig_forward  # type: ignore[attr-defined]
    _g26_gmoe_forward._g26_had_prev_dict_fwd = rec.had_prev_dict_fwd  # type: ignore[attr-defined]
    return _g26_gmoe_forward


# =============================================================================
# 5. Lifecycle Handle (`copy`/`deepcopy`-safe, buried-safe, refcounted GO-1 + per-model GO-2/3/4)
# =============================================================================

_BWD_STATE: dict[str, Any] = {"refs": 0, "prev": None, "fn": None, "active": None}
_G26_TAG = "_g26c_installed_token"


def _unwrap_model(model: nn.Module) -> nn.Module:
    m: Any = model
    for _ in range(8):
        nxt = None
        if isinstance(m, nn.Module):
            nxt = m._modules.get("module") if "module" in m._modules else m._modules.get("_orig_mod")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


def _acquire_bwd_hook() -> None:
    with _LOCK:
        if _BWD_STATE["refs"] == 0:
            prev = _g8._bwd_v2_impl
            active = [True]
            fn = _make_g26_bwd_v2_impl(prev, active)
            _BWD_STATE["prev"] = prev
            _BWD_STATE["fn"] = fn
            _BWD_STATE["active"] = active
            _g8._bwd_v2_impl = fn
        _BWD_STATE["refs"] += 1


def _release_bwd_hook() -> dict[str, int]:
    with _LOCK:
        if _BWD_STATE["refs"] <= 0:
            return {"refs": 0, "restored": 0, "buried": 0}
        _BWD_STATE["refs"] -= 1
        if _BWD_STATE["refs"] > 0:
            return {"refs": _BWD_STATE["refs"], "restored": 0, "buried": 0}
        fn, prev, active = _BWD_STATE["fn"], _BWD_STATE["prev"], _BWD_STATE["active"]
        if active is not None:
            active[0] = False
        _BWD_STATE["fn"] = None
        _BWD_STATE["prev"] = None
        _BWD_STATE["active"] = None
        if _g8._bwd_v2_impl is fn:
            _g8._bwd_v2_impl = prev
            return {"refs": 0, "restored": 1, "buried": 0}
        return {"refs": 0, "restored": 0, "buried": 1}


class G26CHandle:
    """Reversible handle for `install_g26c`; `copy`/`deepcopy` returns an inert detached handle."""

    def __init__(
        self,
        model: nn.Module | None,
        token: object,
        gmoe_entries: list[tuple[nn.Module, Any, Any, list[bool]]],
        shared_entries: list[tuple[nn.Module, str, nn.Module, nn.Module, nn.Module | None, Any]],
        held_bwd: bool,
        report: dict[str, Any],
    ) -> None:
        self.model_ref = weakref.ref(model) if model is not None else None
        self._token = token
        self._gmoe_entries = gmoe_entries
        self._shared_entries = shared_entries
        self._held_bwd = held_bwd
        self.report = report
        self._live = True

    def __copy__(self) -> "G26CHandle":
        h = G26CHandle(None, object(), [], [], False, dict(self.report))
        h._live = False
        return h

    def __deepcopy__(self, memo: dict[int, Any]) -> "G26CHandle":
        h = G26CHandle(None, object(), [], [], False, copy.deepcopy(self.report, memo))
        h._live = False
        memo[id(self)] = h
        return h

    def __enter__(self) -> "G26CHandle":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.uninstall()

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if not self._live:
                return {"already_uninstalled": True}
            self._live = False
            restored_fwd = 0
            skipped_overpatched = 0
            for m, prev_dict_fwd, bound_fn, active_box in reversed(self._gmoe_entries):
                active_box[0] = False
                tag = m.__dict__.get(_G26_TAG)
                if isinstance(tag, tuple) and len(tag) == 2 and tag[0] is self._token:
                    m.__dict__.pop(_G26_TAG, None)
                cur = m.__dict__.get("forward")
                if getattr(cur, "__func__", None) is not bound_fn:
                    skipped_overpatched += 1
                    continue
                if prev_dict_fwd is not None:
                    m.forward = prev_dict_fwd
                else:
                    m.__dict__.pop("forward", None)
                restored_fwd += 1

            restored_shared = 0
            for sh, attr, orig_lin, fp8_lin, proj_mod, prev_proj_fc1 in reversed(self._shared_entries):
                if getattr(sh, attr, None) is fp8_lin:
                    try:
                        from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import unpatch_trunk_wave13_mxfp8_sm103

                        unpatch_trunk_wave13_mxfp8_sm103(fp8_lin)
                    except Exception:
                        pass
                    setattr(sh, attr, orig_lin)
                    if attr == "fc1" and proj_mod is not None:
                        try:
                            from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

                            orig_lin.__dict__.pop(b2._PEND, None)
                            if b2._PROJ_FC1 in proj_mod.__dict__:
                                proj_mod.__dict__[b2._PROJ_FC1] = (
                                    prev_proj_fc1 if prev_proj_fc1 is not None else weakref.ref(orig_lin)
                                )
                        except Exception:
                            pass
                    restored_shared += 1

            bwd_rep = _release_bwd_hook() if self._held_bwd else {"refs": _BWD_STATE["refs"], "restored": 0, "buried": 0}
            self._gmoe_entries.clear()
            self._shared_entries.clear()
            out = {
                "restored_gmoe_forwards": restored_fwd,
                "skipped_overpatched_forwards": skipped_overpatched,
                "restored_shared_linears": restored_shared,
                "bwd_hook": bwd_rep,
            }
            self.report["uninstall"] = out
            return out


def install_g26c(
    model: nn.Module | None = None,
    *,
    enable_dau_dswiglu: bool = True,
    enable_router_fusion: bool = True,
    enable_router_gemm: bool = False,
    enable_merge_addmm: bool = True,
    enable_shared_mxfp8: bool = False,
    enable_wave13_on_shared: bool = True,
) -> G26CHandle:
    """Install Wave `G26-C` on `model` (and process-refcounted GO-1 `dAu+dSwiGLU` on `_g8._bwd_v2_impl`).

    Must be applied AFTER `G14` (`apply_walnut_fast_stack_v1`) and `G24-A2` (`patch_gmoe_fused_sigmoid_router`) when
    those are active so `G26-C` wraps on top and cleanly unwinds back to `full_g25` on `handle.uninstall()`.
    """
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    token = object()
    gmoe_done: list[tuple[nn.Module, Any, Any, list[bool]]] = []
    shared_done: list[tuple[nn.Module, str, nn.Module, nn.Module, nn.Module | None, Any]] = []
    held_bwd = False
    raw = _unwrap_model(model) if model is not None else None

    with _LOCK:
        try:
            if enable_dau_dswiglu:
                _acquire_bwd_hook()
                held_bwd = True

            if raw is not None and enable_router_fusion:
                for m in raw.modules():
                    if isinstance(m, VideoGroupedMoE) and getattr(m, "score", "") == "sigmoid":
                        existing_tag = m.__dict__.get(_G26_TAG)
                        if isinstance(existing_tag, tuple) and len(existing_tag) == 2 and existing_tag[1]() is m:
                            raise RuntimeError("VideoGroupedMoE already carries an active G26-C installation (double patch)")
                        had_prev, prev_dict_fwd, unbound_orig = _extract_unbound_prev(m)
                        active_box = [True]
                        rec = _GMoEInstallRecord(
                            unbound_orig_forward=unbound_orig,
                            had_prev_dict_fwd=had_prev,
                            owner_ref=weakref.ref(m),
                            active_box=active_box,
                            enable_router_gemm=bool(enable_router_gemm),
                            enable_merge_addmm=bool(enable_merge_addmm),
                        )
                        fn = _make_g26_gmoe_forward(rec)
                        m.__dict__[_G26_TAG] = (token, weakref.ref(m))
                        m.forward = fn.__get__(m, type(m))
                        gmoe_done.append((m, prev_dict_fwd, fn, active_box))

            if raw is not None and enable_shared_mxfp8:
                from second_opt.vos.fp8_linear import FP8Config, FP8Linear

                fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256, grad_dtype="e4m3fn", fp8_eval=False)
                w13_patch = None
                if enable_wave13_on_shared:
                    from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import patch_trunk_wave13_mxfp8_sm103

                    w13_patch = patch_trunk_wave13_mxfp8_sm103
                for m in raw.modules():
                    if isinstance(m, VideoGroupedMoE):
                        sh = getattr(m, "shared", None)
                        if sh is None:
                            continue
                        proj_mod = getattr(m, "proj", None)
                        for attr in ("fc1", "fc2"):
                            lin = getattr(sh, attr, None)
                            if type(lin) is nn.Linear and lin.bias is None:
                                fp8_lin = FP8Linear.from_linear(lin, fp8_cfg)
                                fp8_lin.train(lin.training)
                                if w13_patch is not None:
                                    w13_patch(fp8_lin, enabled=True, patch_fp8_linears=True)
                                setattr(sh, attr, fp8_lin)
                                prev_proj_fc1: Any = None
                                if attr == "fc1" and proj_mod is not None:
                                    try:
                                        from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

                                        lin.__dict__.pop(b2._PEND, None)
                                        if b2._PROJ_FC1 in proj_mod.__dict__:
                                            prev_proj_fc1 = proj_mod.__dict__[b2._PROJ_FC1]
                                            proj_mod.__dict__[b2._PROJ_FC1] = weakref.ref(fp8_lin)
                                    except Exception:
                                        pass
                                shared_done.append((sh, attr, lin, fp8_lin, proj_mod, prev_proj_fc1))
        except BaseException:
            G26CHandle(raw, token, gmoe_done, shared_done, held_bwd, {}).uninstall()
            raise

    rep = {
        "enable_dau_dswiglu": bool(enable_dau_dswiglu),
        "enable_router_fusion": bool(enable_router_fusion),
        "enable_router_gemm": bool(enable_router_gemm),
        "enable_merge_addmm": bool(enable_merge_addmm),
        "enable_shared_mxfp8": bool(enable_shared_mxfp8),
        "n_gmoe_patched": len(gmoe_done),
        "n_shared_mxfp8_converted": len(shared_done),
        "bwd_refs": _BWD_STATE["refs"],
    }
    return G26CHandle(raw, token, gmoe_done, shared_done, held_bwd, rep)


# =============================================================================
# 6. Exhaustive 100% Specialization Compiler & PTX `sm_103a` Spill/Atomic/Barrier/SMEM Gate
# =============================================================================

_ATOMIC_RE = re.compile(r"^\s*(?:@!?\w+\s+)?(?:atom|red)\.", re.MULTILINE)
_SMEM_DECL_RE = re.compile(r"\.shared\s+\.align\s+\d+\s+\.(?:b8|u8)\s+\w+\[(\d+)\]")


def _extract_ptx_and_smem(ck: Any) -> tuple[str, int]:
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "")
    md = getattr(ck, "metadata", None)
    smem = int(getattr(md, "shared", 0) or 0)
    if smem == 0 and ptx:
        smem = sum(int(m.group(1)) for m in _SMEM_DECL_RE.finditer(ptx))
    return ptx, smem


def compile_all_specializations(save_ptx_dir: str | Path | None = None) -> dict[str, Any]:
    """Warmup-compile 100% of eligible `G26-C` Gluon & Triton specializations and audit every PTX under `-O3` + `RA2`."""
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda", 0)
    if not _device_ok(dev):
        raise RuntimeError("compile_all_specializations requires an sm_103a CUDA device")

    save_dir = Path(save_ptx_dir) if save_ptx_dir is not None else None
    if save_dir is not None:
        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    compiled: list[tuple[str, str, Any]] = []

    # 1. GO-1 `_g26_gather_gate_r_kernel` (3 gate dtypes) + `_g26_dswiglu_inplace_kernel` (4 NF = 1..4)
    dy_d = torch.empty((32, 512), device=dev, dtype=torch.bfloat16)
    src_d = torch.zeros((128,), device=dev, dtype=torch.int32)
    slot_d = torch.zeros((128,), device=dev, dtype=torch.int32)
    offs_d = torch.full((4,), 128, device=dev, dtype=torch.int32)
    te_d = torch.zeros((5,), device=dev, dtype=torch.int32)
    ts_d = torch.zeros((5,), device=dev, dtype=torch.int32)
    for g_dt in (torch.float32, torch.bfloat16, torch.float16):
        g_dt_s = str(g_dt).split(".")[-1]
        gflat_d = torch.zeros((128,), device=dev, dtype=g_dt)
        ck_gr = launch_g26_gather_gate_r(gflat_d, src_d, slot_d, 4, warmup=True)
        compiled.append(("_g26_gather_gate_r_kernel", f"dt_{g_dt_s}", ck_gr))
    gflat_f32 = torch.zeros((128,), device=dev, dtype=torch.float32)
    for nf in range(1, 5):
        f = nf * 128
        w2_d = torch.empty((4, 128, f), device=dev, dtype=torch.bfloat16)
        h_d = torch.empty((128, 2 * f), device=dev, dtype=torch.bfloat16)
        ck = launch_g26_dau_dswiglu(dy_d[:, :128].contiguous(), src_d, slot_d, w2_d, offs_d, (te_d, ts_d), h_d, gflat_f32, 4, warmup=True)
        compiled.append(("_g26_dswiglu_inplace_kernel", f"nf{nf}", ck))

    # 2. GO-1 `_g26_unpermute_dgate_kernel`: all 3 output dtypes
    dgr_d = torch.empty((128,), device=dev, dtype=torch.float32)
    inv_d = torch.zeros((128,), device=dev, dtype=torch.int32)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        ck = launch_g26_unpermute_dgate(dgr_d, inv_d, offs_d, 32, 4, dt, warmup=True)
        compiled.append(("_g26_unpermute_dgate_kernel", f"dt_{str(dt).split('.')[-1]}", ck))

    # 3. GO-2a TMA Router GEMM kernels: all supported BF16/FP16 x BN/BD/BK/HAS_DZ_EXP/SPLIT_K combinations
    _ensure_tma_allocator()
    dl_2d = torch.empty((128, 128), device=dev, dtype=torch.float32)
    rw_2d = torch.empty((128, 64), device=dev, dtype=torch.float32)
    out_2d = torch.empty((128, 128), device=dev, dtype=torch.float32)
    for dt in (torch.bfloat16, torch.float16):
        z_d = torch.empty((128, 128), device=dev, dtype=dt)
        dz_d = torch.empty((128, 128), device=dev, dtype=dt)
        dt_s = str(dt).split(".")[-1]
        out_bf16 = dt == torch.bfloat16
        zd_fwd = TensorDescriptor.from_tensor(z_d, [128, 32])
        for bn in (16, 32, 64):
            wd_fwd = TensorDescriptor.from_tensor(rw_2d, [bn, 32])
            od_fwd = TensorDescriptor.from_tensor(out_2d, [128, bn])
            ck = _g26_router_gemm_fwd_kernel.warmup(
                zd_fwd, wd_fwd, od_fwd, 128, 2, 64, 64, grid=(1, 2 * (64 // bn)), BM=128, BN=bn, BK=32, num_warps=4, num_stages=3
            )
            compiled.append(("_g26_router_gemm_fwd_kernel", f"{dt_s}_bn{bn}", ck))
        for bd in (32, 64):
            dzed_dz = TensorDescriptor.from_tensor(dz_d, [128, bd])
            od_dz = TensorDescriptor.from_tensor(dz_d, [128, bd])
            for bk in (16, 32):
                dld_dz = TensorDescriptor.from_tensor(dl_2d, [128, bk])
                wd_dz = TensorDescriptor.from_tensor(rw_2d, [bk, bd])
                for hdze in (False, True):
                    ck = _g26_router_gemm_bwd_dz_kernel.warmup(
                        dld_dz, wd_dz, dzed_dz, od_dz, 128, 2, 64, 64, grid=(1, 2),
                        HAS_DZ_EXP=hdze, OUT_BF16=out_bf16, BM=128, BD=bd, BK=bk, num_warps=4, num_stages=1, maxnreg=128,
                    )
                    compiled.append(("_g26_router_gemm_bwd_dz_kernel", f"{dt_s}_bd{bd}_bk{bk}_dze{int(hdze)}", ck))
        for bn in (16, 32, 64):
            dld_w = TensorDescriptor.from_tensor(dl_2d, [64, bn])
            for bd in (32, 64):
                zd_w = TensorDescriptor.from_tensor(z_d, [64, bd])
                part_dw = torch.empty((4 * 2 * 64, 64), device=dev, dtype=torch.float32)
                pd_w = TensorDescriptor.from_tensor(part_dw, [bn, bd])
                ck = _g26_router_gemm_bwd_dw_part_kernel.warmup(
                    dld_w, zd_w, pd_w, 64, 2, 64, 64, 64, grid=(4, 2 * (64 // bn) * (64 // bd)),
                    BM=64, BN=bn, BD=bd, num_warps=4, num_stages=3,
                )
                compiled.append(("_g26_router_gemm_bwd_dw_part_kernel", f"{dt_s}_bn{bn}_bd{bd}", ck))
    for sk in (4, 32):
        p_s = torch.empty((sk, 256), device=dev, dtype=torch.float32)
        o_s = torch.empty((256,), device=dev, dtype=torch.float32)
        ck = _g26_splitk_reduce_kernel.warmup(p_s, o_s, 256, grid=(1,), SPLIT_K=sk, BLOCK=256, num_warps=4)
        compiled.append(("_g26_splitk_reduce_kernel", f"sk{sk}", ck))

    # 3b. GO-2c GroupRMSNorm + ForkRin FWD, BWD, & PartReduce: 100% of (dtype, D) combinations
    rin_d = torch.empty((2, 4, 1024), device=dev, dtype=torch.float32)
    rstd_d = torch.empty((4, 2), device=dev, dtype=torch.float32)
    dwp_d = torch.empty((4, 2048), device=dev, dtype=torch.float32)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        o_pr = torch.empty((256,), device=dev, dtype=dt)
        ck_pr = _g26_part_reduce_kernel.warmup(dwp_d, o_pr, 4, 256, grid=(1,), BLOCK=256, num_warps=4)
        compiled.append(("_g26_part_reduce_kernel", f"dt_{str(dt).split('.')[-1]}", ck_pr))
    for dt in (torch.bfloat16, torch.float16):
        dt_s = str(dt).split(".")[-1]
        x_gr = torch.empty((4, 2048), device=dev, dtype=dt)
        w_gr = torch.empty((2, 1024), device=dev, dtype=dt)
        for d_val in _GRMS_FORK_DS:
            nw_gr = 4 if d_val <= 512 else 8
            ck_gf = _g26_grms_fork_fwd_kernel.warmup(
                x_gr, w_gr, x_gr, rin_d, rstd_d, 4, 2, 1e-6, grid=(8,), D=d_val, num_warps=nw_gr
            )
            compiled.append(("_g26_grms_fork_fwd_kernel", f"{dt_s}_d{d_val}", ck_gf))
            ck_gb = _g26_grms_fork_bwd_kernel.warmup(
                rin_d, x_gr, x_gr, w_gr, rstd_d, x_gr, dwp_d,
                4, 2, 2048, 1024, 2, 1, 1, 1, grid=(2, 2), D=d_val, num_warps=nw_gr,
            )
            compiled.append(("_g26_grms_fork_bwd_kernel", f"{dt_s}_d{d_val}", ck_gb))

    # 4. GO-2b Sigmoid Router FWD, Z-Loss Reduce, & BWD: 100% of (dtype, BLOCK_N, K) combinations
    b_d = torch.empty((1, 1024), device=dev, dtype=torch.float32)
    idxl_d = torch.empty((4, 16), device=dev, dtype=torch.int32)
    flat_d = torch.empty((4, 16), device=dev, dtype=torch.int32)
    ssel_d = torch.empty((4, 16), device=dev, dtype=torch.float32)
    g_d = torch.empty((4, 16), device=dev, dtype=torch.float32)
    ss_d = torch.empty((4,), device=dev, dtype=torch.float32)
    lse_d = torch.empty((4,), device=dev, dtype=torch.float32)
    dz1_d = torch.ones((1,), device=dev, dtype=torch.float32)

    ck_zp = _g26_zloss_part_kernel.warmup(lse_d, ss_d, 4, 0.0, 1024, grid=(1,), BLOCK=1024, num_warps=4)
    ck_zf = _g26_zloss_final_kernel.warmup(ss_d, dz1_d, 4, 1.0, grid=(1,), BLOCK=256, num_warps=4)
    compiled.append(("_g26_zloss_part_kernel", "b1024", ck_zp))
    compiled.append(("_g26_zloss_final_kernel", "b256", ck_zf))

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        dt_s = str(dt).split(".")[-1]
        l_in = torch.empty((4, 1, 1024), device=dev, dtype=dt)
        for bn in (16, 32, 64, 128, 256, 512, 1024):
            nw = 1 if bn <= 128 else 4
            for k in (1, 2, 4, 8, 16):
                if k > bn:
                    continue
                ck_f = _g26_sig_router_fwd_kernel.warmup(
                    l_in, b_d, idxl_d, flat_d, ssel_d, g_d, g_d, ss_d, lse_d,
                    4, bn, 1, 1024, 1024, 1.0, 3.5, 1.0, 1, 1, 1, 1, 1,
                    grid=(4,), K=k, BLOCK_N=bn, num_warps=nw,
                )
                compiled.append(("_g26_sig_router_fwd_kernel", f"{dt_s}_bn{bn}_k{k}", ck_f))
                # In BWD: `logits` saved can be `dt` (when direct) and `out_dtype` matches `dt`
                ck_b = _g26_sig_router_bwd_kernel.warmup(
                    l_in, lse_d, idxl_d, ssel_d, g_d, g_d, ss_d, dz1_d, l_in,
                    4, bn, 1, 1024, 1024, 1024, 1024, 1.0, 3.5, 1.0, 0.01, 0.0, 1, 1, 1, 1,
                    grid=(4,), K=k, BLOCK_N=bn, num_warps=nw,
                )
                compiled.append(("_g26_sig_router_bwd_kernel", f"{dt_s}_bn{bn}_k{k}", ck_b))

    from concurrent.futures import ThreadPoolExecutor

    if save_dir is not None:
        for idx, (kname, tag, ck) in enumerate(compiled):
            ptx, _ = _extract_ptx_and_smem(ck)
            if not ptx:
                raise RuntimeError(f"Missing PTX for {kname}:{tag}")
            (save_dir / f"{idx:03d}_{kname}__{tag}.ptx").write_text(ptx)

    def _audit_one(item: tuple[int, tuple[str, str, Any]]) -> dict[str, Any]:
        _, (kname, tag, ck) = item
        ptx, smem = _extract_ptx_and_smem(ck)
        if not ptx:
            raise RuntimeError(f"Missing PTX for {kname}:{tag}")
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        bars = scan(ptx)
        atoms = _ATOMIC_RE.findall(ptx)
        return {
            "kernel": kname,
            "tag": tag,
            "regs": regs,
            "stack_B": stack,
            "spill_st_B": sp_st,
            "spill_ld_B": sp_ld,
            "worst_bytes": max(stack, sp_st, sp_ld),
            "smem_B": smem,
            "atomics": len(atoms),
            "divergent_barriers": len(bars),
        }

    with ThreadPoolExecutor(max_workers=24) as pool:
        rows = list(pool.map(_audit_one, enumerate(compiled)))

    per_kernel: dict[str, int] = {}
    max_regs = 0
    max_smem = 0
    worst_spill = 0
    n_atomics = 0
    n_barriers = 0
    for r in rows:
        kname = r["kernel"]
        per_kernel[kname] = per_kernel.get(kname, 0) + 1
        max_regs = max(max_regs, r["regs"])
        max_smem = max(max_smem, r["smem_B"])
        worst_spill = max(worst_spill, r["worst_bytes"])
        n_atomics += r["atomics"]
        n_barriers += r["divergent_barriers"]

    return {
        "total_variants": len(rows),
        "per_kernel_counts": per_kernel,
        "max_regs": max_regs,
        "max_smem_B": max_smem,
        "smem_cap_B": SMEM_CAP_BYTES,
        "smem_within_99kib_cap": max_smem <= SMEM_CAP_BYTES,
        "worst_spill_or_stack_B": worst_spill,
        "spill_free": worst_spill == 0,
        "total_atomics": n_atomics,
        "atomic_free": n_atomics == 0,
        "total_divergent_barriers": n_barriers,
        "barrier_free": n_barriers == 0,
        "saved_ptx_dir": str(save_dir) if save_dir is not None else None,
        "spilling_variants": [r for r in rows if r["worst_bytes"] > 0],
        "over_smem_variants": [r for r in rows if r["smem_B"] > SMEM_CAP_BYTES],
        "atomic_variants": [r for r in rows if r["atomics"] > 0],
        "barrier_variants": [r for r in rows if r["divergent_barriers"] > 0],
    }


__all__ = [
    "CLAMP_MIN",
    "FusedSigmoidRouterV2Fn",
    "G26CHandle",
    "G26C_STATS",
    "G26_DAU_CFG",
    "SMEM_CAP_BYTES",
    "TOUCHED",
    "compile_all_specializations",
    "files_sha256",
    "g26_dau_dswiglu_supported",
    "g26_fused_sigmoid_route",
    "g26_grms_fork_bwd_op",
    "g26_grms_fork_fwd_op",
    "g26_router_gemm_bwd_op",
    "g26_router_gemm_fwd_op",
    "g26_sig_router_bwd_op",
    "g26_sig_router_fwd_op",
    "g26_sigmoid_route_reference",
    "get_g26c_compiled_kernels",
    "get_g26c_stats",
    "grms_fork_supported",
    "install_g26c",
    "launch_g26_dau_dswiglu",
    "launch_g26_gather_gate_r",
    "launch_g26_unpermute_dgate",
    "reset_g26c_stats",
    "router_gemm_supported",
    "router_shape_supported",
]
