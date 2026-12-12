#!/usr/bin/env python3
"""Task G9-B #1: bit-exact `sm_103a` speedup for the 400M H4-K4 fused (Add+)RMSNorm(+quant) BACKWARD.

Profile (400M PATHA HHAAHHAA, 8x16x512, D=2048, R=131072; #2270): every (Add+)RMSNorm site is already fused with
its NVFP4/MXFP8 quant (two-stage stats + 128x128 quantizer). The stats kernels stream at ~6.5 TB/s and the 128x128
quantizers are compute-bound: every num_warps/maxnreg variant is slower than the shipped config, and running the
stats kernel concurrently with the quantizer on two streams is no faster than serial (0.508 vs 0.509 ms), so a
one-stage stats+quant fusion can only save the L2-missing `x_sum` re-read (~0.08 ms/call, < the 1 ms bar).

The remaining memory-bound headroom is `second_opt.vos.fp8_fused._rmsnorm_bwd_multi_kernel` (3.42 ms/step: the
`_S14AddRMSNorm*Fn` attention-input bwd + NVFP4 MLP bwd), whose row loop is a non-pipelined `while row < end_row`.
This module ships a copy with the IDENTICAL per-row op order, 1-D BLOCK_D reduction layout, rows-per-program
partition and num_warps; the only change is `tl.range(..., num_stages=3)` software pipelining of the row loop
([131072, 2048] bf16: dsum-only 0.429 -> 0.353 ms, dy2+dsum 0.489 -> 0.436 ms). dx and dw are `torch.equal` to the
original (test_g9_fused_rmsnorm_quant_sm103.py). (The AsymKV `_wave7_rmsnorm_bwd_asym_kv_dsum_kernel` was tried
too: its index-gathered K/V rows defeat the pipeliner, 0.512 -> 0.639 ms, so it is left alone.)

Drop-in (process-wide, refcounted, reversible, buried-safe): `patch_walnut_h4k4_g9_rmsnorm_quant()` /
`unpatch_walnut_h4k4_g9_rmsnorm_quant()` swaps
  - `fp8_fused._rmsnorm_bwd_multi_kernel` (launched with plain `kernel[grid]` by the `rmsnorm_bwd_multi_v1` op body,
    used by the NVFP4 MLP backward) for a `kernel[grid]`-compatible shim, and
  - `nvfp4_qkv._exec_rmsnorm_bwd_multi` (which caches its CompiledKernel under a fixed key) for a copy that launches
    the pipelined kernel under a DISTINCT cache key (`"g9rnbwd"`), so patch/unpatch never share a cached kernel.
FP32 activations and short (<16 rows/program) partitions keep the ORIGINAL kernel (FMA-contraction sensitivity, cf.
G8 GN). No forward kernel, no quantizer and no file under `b300_400m_scratch/` is changed; NVFP4/MXFP8 numerics
(global scales, RHT, SR seeds, swizzles) are untouched by construction.
"""

from __future__ import annotations

import threading
from typing import Any

import torch

import triton
import triton.language as tl

from second_opt.vos import fp8_fused as _f8
from second_opt.vos import nvfp4_qkv as _nq

NS_BWD = 3  # row-loop pipelining depth (GB300 [131072, 2048] bf16: dsum-only 0.415 -> 0.334 ms, bit-exact)
# Pipelining a 1-2 row loop changes the code shape enough for ptxas to contract the per-row reduction differently
# (seen at N=77, ROWS_PER_PROG=1); the launchers' N>=4096 partitions (16/32 rows per program) are where the win is.
MIN_RPP = 16

# =============================================================================
# 1. Kernel (pipelined copy; per-row math identical to the original)
# =============================================================================


@triton.jit
def _g9_rmsnorm_bwd_multi_kernel(
    x_ptr, w_ptr, dy1_ptr, dy2_ptr, dy3_ptr, dy4_ptr, dsum_ptr, rstd_ptr, dx_ptr, dw_part_ptr,
    N,
    D: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_DY2: tl.constexpr,
    HAS_DY3: tl.constexpr,
    HAS_DY4: tl.constexpr,
    HAS_DSUM: tl.constexpr,
    NS: tl.constexpr = NS_BWD,
):
    """== `fp8_fused._rmsnorm_bwd_multi_kernel` with a software-pipelined row loop."""
    pid = tl.program_id(0).to(tl.int64)
    N64 = tl.full((), N, tl.int64)
    cols = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = cols < D
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    start_row = pid * ROWS_PER_PROG
    end_row = tl.minimum(start_row + ROWS_PER_PROG, N64)
    for row in tl.range(start_row, end_row, num_stages=NS):
        off = row * D + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy1_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_DY2:
            dy = dy + tl.load(dy2_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_DY3:
            dy = dy + tl.load(dy3_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_DY4:
            dy = dy + tl.load(dy4_ptr + off, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xhat = x * rstd
        dw_acc += dy * xhat
        wdy = dy * w
        c = tl.sum(wdy * xhat, axis=0) / D
        dx_val = (wdy - xhat * c) * rstd
        if HAS_DSUM:
            dx_val = dx_val + tl.load(dsum_ptr + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + off, dx_val, mask=mask)
    tl.store(dw_part_ptr + pid * D + cols, dw_acc, mask=mask)


# =============================================================================
# 2. Launch shims / launcher copy
# =============================================================================


def _pipelined_ok(*tensors: torch.Tensor) -> bool:
    """Pipelined copy only when every activation stream is 16-bit (FP32 / mixed keep the original kernel)."""
    return all(t.dtype in (torch.bfloat16, torch.float16) for t in tensors)


def _multi_streams_ok(args: tuple[Any, ...]) -> bool:
    return _pipelined_ok(args[0], *args[2:7])


class _BwdShim:
    """`kernel[grid](...)`-compatible stand-in: pipelined copy for 16-bit activations, the original otherwise."""

    def __init__(self, kernel: Any, n_act: int) -> None:
        self.kernel = kernel
        self.n_act = n_act  # leading activation tensors that decide the regime
        self.orig: Any = None  # bound at patch time
        self.fn = kernel.fn

    def __getitem__(self, grid: Any) -> Any:
        def run(*args: Any, **kw: Any) -> Any:
            if (
                int(kw.get("num_warps", 4)) == 4
                and int(kw.get("ROWS_PER_PROG", 1)) >= MIN_RPP
                and _multi_streams_ok(args)
            ):
                return self.kernel[grid](*args, **kw)
            return self.orig[grid](*args, **kw)

        return run


# (x, w, dy1, dy2, dy3, dy4, dsum, ...): EVERY activation stream must be 16-bit (#2286: mixed fp32 dy/dsum doubles the
# cp.async staging -> 180 KB SMEM at D=4096, and its contraction is unverified); w (args[1]) may be any dtype.
_MULTI_SHIM = _BwdShim(_g9_rmsnorm_bwd_multi_kernel, 7)
_ORIG_EXEC_MULTI = _nq._exec_rmsnorm_bwd_multi                      # captured at import (before any swap)


def g9_exec_rmsnorm_bwd_multi(
    x: torch.Tensor, weight: torch.Tensor, dy1: torch.Tensor, dy2: torch.Tensor, dy3: torch.Tensor, dy4: torch.Tensor,
    dsum: torch.Tensor, rstd: torch.Tensor, has_dy2: bool, has_dy3: bool, has_dy4: bool, has_dsum: bool,
):
    """Drop-in for `nvfp4_qkv._exec_rmsnorm_bwd_multi` (same guards, partition, num_warps, outputs)."""
    q = _nq
    if not (q._use_eager_fastpath(x) and x.shape[1] <= 8192 and x.shape[0] > 0):
        return _ORIG_EXEC_MULTI(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum)
    target_dtype = q._resolve_cuda_compute_dtype(x)
    if target_dtype not in (torch.bfloat16, torch.float16):
        return _ORIG_EXEC_MULTI(x, weight, dy1, dy2, dy3, dy4, dsum, rstd, has_dy2, has_dy3, has_dy4, has_dsum)
    xc = (x.to(dtype=target_dtype) if x.dtype != target_dtype else x).contiguous()
    wc = weight.contiguous()
    dy1c = dy1.contiguous()
    dy2c = dy2.contiguous() if has_dy2 else dy1c
    dy3c = dy3.contiguous() if has_dy3 else dy1c
    dy4c = dy4.contiguous() if has_dy4 else dy1c
    dsumc = dsum.contiguous() if has_dsum else dy1c
    rstdc = rstd.contiguous()
    N, D = xc.shape
    dx = torch.empty((N, D), device=xc.device, dtype=target_dtype)
    BLOCK_D = triton.next_power_of_2(D)
    rpp = max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32)
    n_progs = triton.cdiv(N, rpp)
    dw_part = torch.empty((n_progs, D), device=xc.device, dtype=torch.float32)
    nw = 4 if BLOCK_D <= 4096 else 16
    use_g9 = nw == 4 and rpp >= MIN_RPP and _pipelined_ok(xc, dy1c, dy2c, dy3c, dy4c, dsumc)
    kernel = _g9_rmsnorm_bwd_multi_kernel if use_g9 else _f8_orig_multi()
    rb_args = (xc, wc, dy1c, dy2c, dy3c, dy4c, dsumc, rstdc, dx, dw_part, N)
    rb_kw = {
        "D": D, "ROWS_PER_PROG": rpp, "BLOCK_D": BLOCK_D, "HAS_DY2": has_dy2, "HAS_DY3": has_dy3,
        "HAS_DY4": has_dy4, "HAS_DSUM": has_dsum, "num_warps": nw,
    }
    ptr_or = (xc.data_ptr() | wc.data_ptr() | dy1c.data_ptr() | dy2c.data_ptr() | dy3c.data_ptr() | dy4c.data_ptr()
              | dsumc.data_ptr() | rstdc.data_ptr())
    if N >= 16 and (N % 16 == 0) and (ptr_or & 15) == 0:
        rb_key = (
            "g9rnbwd" if use_g9 else "rnbwd", xc.device.index, xc.dtype, wc.dtype, dy1c.dtype, dy2c.dtype, dy3c.dtype,
            dy4c.dtype, dsumc.dtype, rstdc.dtype, D, rpp, BLOCK_D, bool(has_dy2), bool(has_dy3), bool(has_dy4),
            bool(has_dsum), nw,
        )
        q._fast_triton_launch(kernel, rb_key, (n_progs,), rb_args, rb_kw, xc.device)
    else:
        kernel[(n_progs,)](*rb_args, **rb_kw)
    return dx, dw_part.sum(dim=0).to(dtype=wc.dtype)


def _f8_orig_multi() -> Any:
    return _MULTI_SHIM.orig if _MULTI_SHIM.orig is not None else _f8._rmsnorm_bwd_multi_kernel


# =============================================================================
# 3. Reversible, refcounted, buried-safe process-wide drop-in
# =============================================================================

_SWAPS = (
    (_f8, "_rmsnorm_bwd_multi_kernel", _MULTI_SHIM),
    (_nq, "_exec_rmsnorm_bwd_multi", g9_exec_rmsnorm_bwd_multi),
)
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "orig": None, "buried": {}}


def patch_walnut_h4k4_g9_rmsnorm_quant(model: Any = None) -> dict[str, Any]:
    """Install the pipelined RMSNorm-backward kernels process-wide (refcounted; `model` is unused).

    Composes with G5-B / G8-A / G8-B1 (`g8_rmsnorm_sm103`, `g8_gn_sm103`) / G8-B2 in any order: none of them touches
    these three globals, and each swap here is identity-guarded on unpatch.
    """
    with _LOCK:
        if _STATE["refs"] == 0:
            buried = _STATE["buried"]
            orig: list[tuple[Any, str, Any]] = list(buried.values())
            for mod, name, fn in _SWAPS:
                if name in buried:
                    continue
                prev = getattr(mod, name)
                if isinstance(fn, _BwdShim):
                    fn.orig = prev
                orig.append((mod, name, prev))
                setattr(mod, name, fn)
            _STATE["orig"], _STATE["buried"] = orig, {}
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "swapped": [f"{m.__name__.rsplit('.', 1)[-1]}.{n}" for m, n, _ in _STATE["orig"]]}


def unpatch_walnut_h4k4_g9_rmsnorm_quant() -> int:
    """Drop one reference; the last restores every global that still holds OUR replacement. A global buried under a
    later wrapper is left to that wrapper (our replacements only delegate to the import/patch-time originals) and its
    record is kept so a re-patch neither re-wraps the outer patcher nor loses the original."""
    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            ours = {name: fn for _m, name, fn in _SWAPS}
            for mod, name, orig_fn in _STATE["orig"]:
                if getattr(mod, name) is ours[name]:
                    setattr(mod, name, orig_fn)
                else:
                    _STATE["buried"][name] = (mod, name, orig_fn)
            _STATE["orig"] = None
        return _STATE["refs"]


def g9_rmsnorm_quant_patched() -> bool:
    return _STATE["refs"] > 0


__all__ = [
    "g9_exec_rmsnorm_bwd_multi",
    "patch_walnut_h4k4_g9_rmsnorm_quant",
    "unpatch_walnut_h4k4_g9_rmsnorm_quant",
    "g9_rmsnorm_quant_patched",
]
