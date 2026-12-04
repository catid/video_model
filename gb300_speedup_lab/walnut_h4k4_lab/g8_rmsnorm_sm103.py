#!/usr/bin/env python3
"""Task G8 Part B-1 (RMSNorm half): `sm_103a` RMSNorm / add+RMSNorm fwd+bwd Triton kernels + reversible drop-in.

Bit-exact, faster replacements for the 5b eager RMSNorm fast paths (`compile_stem/fused_resid_add_and_memset_sm103`
`_fast_rmsnorm_{fwd,bwd}_cuda`, `_fast_add_rmsnorm_{fwd,bwd}_cuda`, used by `_EagerRMSNormZmFn` /
`_EagerAddRMSNormZmFn` / the 5b-patched `RMSNorm.forward` / `add_norm`), plus eager-exact fused ops for G8 B-2:

  - Row-loop kernels with the EXACT per-row op order + 1-D BLOCK_D reduction layout + num_warps of the kernels they
    replace (`second_opt.model._rmsnorm_fwd_kernel` / `_rmsnorm_bwd_kernel` / `_add_rmsnorm_bwd_kernel`, 5b
    `_add_rmsnorm_exact_fwd_kernel`) -> `torch.equal` outputs; the speedup comes from `tl.range` software
    pipelining (`num_stages=3`) of the row loop and stride-addressed rows (GB300 [131072, 2048] bf16:
    fwd 6.14 -> 6.45 TB/s, bwd 5.43 -> 6.2 TB/s; [16400, 2048] bwd 3.46 -> 5.4 TB/s).
  - `g8_rmsnorm(x, w, eps) -> y` and `g8_add_rmsnorm(x, res, w, eps) -> (s, y)` (`s = round(x + res)` FIRST,
    norm on the ROUNDED `s` == eager `s = x + res; y = rmsnorm(s)`), whose backward writes
    `ds_total = round(round(dnorm) + ds)` in ONE pass (== autograd's sum of the two branch grads).
"""

from __future__ import annotations

import threading
from typing import Any

import torch
import torch.nn as nn

import triton
import triton.language as tl

# =============================================================================
# 1. Triton kernels
# =============================================================================


@triton.jit
def _g8_rmsnorm_fwd_row_kernel(
    x_ptr, r_ptr, w_ptr, s_ptr, y_ptr, rstd_ptr,
    N, stride_x, stride_r, stride_s, stride_y,
    D: tl.constexpr, eps: tl.constexpr, RPP: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_RES: tl.constexpr, INV_D_MUL: tl.constexpr, NS: tl.constexpr,
):
    """Per-row op order == `second_opt.model._rmsnorm_fwd_kernel` (HAS_RES=False, `sum/D`) or 5b
    `_add_rmsnorm_exact_fwd_kernel` (HAS_RES=True, INV_D_MUL=True: `sum*(1/D)`); `s` rounded before the norm."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    start = pid * RPP
    end = tl.minimum(start + RPP, N)
    for row in tl.range(start, end, num_stages=NS):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_RES:
            r = tl.load(r_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
            s_round = (x + r).to(s_ptr.dtype.element_ty)
            tl.store(s_ptr + row * stride_s + cols, s_round, mask=mask)
            x = s_round.to(tl.float32)
        if INV_D_MUL:
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / D) + eps)
        else:
            rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * stride_y + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _g8_rmsnorm_bwd_row_kernel(
    x_ptr, w_ptr, dy_ptr, rstd_ptr, dres_ptr, dx_ptr, dwp_ptr,
    N, stride_x, stride_dy, stride_dres, stride_dx,
    D: tl.constexpr, RPP: tl.constexpr, BLOCK_D: tl.constexpr, DRES_MODE: tl.constexpr, NS: tl.constexpr,
    RT_BITS: tl.constexpr,
):
    """Per-row op order == `second_opt.model._rmsnorm_bwd_kernel` (DRES_MODE=0) / `_add_rmsnorm_bwd_kernel`
    (DRES_MODE=1: `dx = ds + dnorm` in fp32); DRES_MODE=2: eager autograd sum `round(round(dnorm) + ds)`."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    start = pid * RPP
    end = tl.minimum(start + RPP, N)
    for row in tl.range(start, end, num_stages=NS):
        if DRES_MODE == 1:
            ds = tl.load(dres_ptr + row * stride_dres + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xhat = x * rstd
        dw_acc += dy * xhat
        wdy = dy * w
        c = tl.sum(wdy * xhat, axis=0) / D
        # The FMA contraction of `wdy - xhat*c` is what makes two kernels bit-identical. `_rmsnorm_bwd_kernel`
        # contracts it (explicit `tl.fma` reproduces it in modes 0/2 regardless of the extra DRES code), while
        # `_add_rmsnorm_bwd_kernel` keeps the plain expression feeding `ds + dnorm` (mode 1, verified torch.equal).
        if DRES_MODE == 1:
            dxn = (wdy - xhat * c) * rstd
        else:
            dxn = tl.fma(-xhat, c, wdy) * rstd
        if DRES_MODE == 1:
            dxn = ds + dxn
        if DRES_MODE == 2:
            dres = tl.load(dres_ptr + row * stride_dres + cols, mask=mask, other=0.0)
            if RT_BITS == 16:
                # round(dnorm) to the grad dtype first (bitcast round-trip pins the rounding), then the fp32 add
                dxr = dxn.to(dx_ptr.dtype.element_ty)
                dxr = dxr.to(tl.int16, bitcast=True).to(dx_ptr.dtype.element_ty, bitcast=True)
                dxn = dxr.to(tl.float32) + dres.to(tl.float32)
            else:
                # fp32 grads: `add.rn` cannot be FMA-contracted with the `* rstd` (== eager separate add kernel)
                dxn = tl.inline_asm_elementwise(
                    "add.rn.f32 $0, $1, $2;", "=f,f,f", [dxn, dres.to(tl.float32)],
                    dtype=tl.float32, is_pure=True, pack=1,
                )
        tl.store(dx_ptr + row * stride_dx + cols, dxn.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dwp_ptr + pid * D + cols, dw_acc, mask=mask)


# =============================================================================
# 2. Launchers (configs mirror the replaced kernels' layout -> bit-exact; static, no autotune)
# =============================================================================


def _rows2d(t: torch.Tensor, D: int) -> torch.Tensor:
    t2 = t.reshape(-1, D)
    if t2.stride(-1) != 1 or (t2.shape[0] > 1 and t2.stride(0) < D):
        t2 = t2.contiguous()
    return t2


def _fwd_nw(BLOCK_D: int) -> int:
    return 4 if BLOCK_D <= 2048 else 8                  # == upstream / 5b fwd


def _bwd_rpp_nw(N: int, BLOCK_D: int) -> tuple[int, int]:
    rpp = max(1, N // 128) if N < 4096 else (16 if N <= 32768 else 32)   # == upstream / 5b bwd (dW partition)
    return rpp, (4 if BLOCK_D <= 4096 else 16)


_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)   # raw launchers
_PUBLIC_DTYPES = (torch.bfloat16, torch.float16)                  # public API / 5b swap fast path (G9 #4 guard)


def _check_raw(x: torch.Tensor, w: torch.Tensor, *others: tuple[str, torch.Tensor | None]) -> int:
    """Raw-launcher contract (raises ValueError): CUDA, supported dtypes, D>0, w.shape==(D,), every other row tensor
    exactly x.shape on x's device (no broadcasting -> no out-of-bounds row reads). Returns D."""
    if x.dim() < 1 or int(x.shape[-1]) <= 0:
        raise ValueError(f"g8 rmsnorm: need D > 0, got x.shape={tuple(x.shape)}")
    D = int(x.shape[-1])
    if not x.is_cuda or x.dtype not in _KERNEL_DTYPES:
        raise ValueError(f"g8 rmsnorm: x must be CUDA {_KERNEL_DTYPES}, got {x.device} {x.dtype}")
    if tuple(w.shape) != (D,) or w.device != x.device or w.dtype not in _KERNEL_DTYPES:
        raise ValueError(f"g8 rmsnorm: w must be ({D},) {_KERNEL_DTYPES} on {x.device}, got {tuple(w.shape)} {w.dtype} {w.device}")
    for name, t in others:
        if t is not None and (tuple(t.shape) != tuple(x.shape) or t.device != x.device or t.dtype not in _KERNEL_DTYPES):
            raise ValueError(f"g8 rmsnorm: {name} must match x {tuple(x.shape)} on {x.device}, got {tuple(t.shape)} {t.dtype} {t.device}")
    return D


def _fast_ok(x: torch.Tensor, w: torch.Tensor, *others: torch.Tensor | None) -> bool:
    """Public-API / swap fast-path guard: CUDA BF16/FP16 x, 0 < D <= MAX_D, w (D,) float on the same device, every
    other row tensor same shape+dtype+device as x. Anything else takes the eager / original path."""
    if x.dim() < 1 or not x.is_cuda or x.dtype not in _PUBLIC_DTYPES:
        return False
    D = int(x.shape[-1])
    if not (0 < D <= MAX_D) or tuple(w.shape) != (D,) or w.device != x.device or w.dtype not in _KERNEL_DTYPES:
        return False
    return all(t is None or (t.shape == x.shape and t.dtype == x.dtype and t.device == x.device) for t in others)


def g8_rmsnorm_fwd_raw(
    x: torch.Tensor, w: torch.Tensor, eps: float, res: torch.Tensor | None = None, *, inv_d_mul: bool = False
) -> tuple[torch.Tensor, ...]:
    """`(y, rstd)` or, with `res`, `(s, y, rstd)`; contiguous outputs in `x.dtype`, rstd fp32 [N].

    Raises ValueError unless x is CUDA bf16/fp16/fp32 with D > 0, w.shape == (D,), res.shape == x.shape."""
    D = _check_raw(x, w, ("res", res))
    x2 = _rows2d(x, D)
    N = int(x2.shape[0])
    y = torch.empty((N, D), device=x.device, dtype=x.dtype)
    rstd = torch.empty((N,), device=x.device, dtype=torch.float32)
    if res is not None:
        r2 = _rows2d(res if res.dtype == x.dtype else res.to(x.dtype), D)
        s = torch.empty((N, D), device=x.device, dtype=x.dtype)
    else:
        r2, s = x2, y
    if N > 0 and D > 0:
        BLOCK_D = triton.next_power_of_2(D)
        rpp, ns = (1, 1) if N >= 65536 else (2, 3)
        if inv_d_mul or (res is not None and x.dtype == torch.float32):
            # 5b exact add-norm form: `sum*(1/D) + eps` is FMA-contractible and ptxas contracts it differently once the
            # row loop is pipelined (fp32 rstd off by 1 ulp) -> keep the 1-row/no-pipelining structure: bit-exact.
            rpp, ns = 1, 1
        _g8_rmsnorm_fwd_row_kernel[(triton.cdiv(N, rpp),)](
            x2, r2, w.contiguous(), s, y, rstd, N, x2.stride(0), r2.stride(0), s.stride(0), y.stride(0),
            D=D, eps=float(eps), RPP=rpp, BLOCK_D=BLOCK_D, HAS_RES=res is not None, INV_D_MUL=bool(inv_d_mul),
            NS=ns, num_warps=_fwd_nw(BLOCK_D),
        )
    shp = tuple(x.shape)
    if res is not None:
        return s.view(shp), y.view(shp), rstd
    return y.view(shp), rstd


_SMEM_CAP = 99 * 1024 - 1024  # fixed-tile SMEM budget (99 KB rule) minus headroom for reduction scratch


def g8_rmsnorm_bwd_raw(
    x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor,
    dres: torch.Tensor | None = None, *, dres_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(dx, dw)`; `dres_mode` 0 none / 1 upstream fp32 `ds + dnorm` / 2 eager `round(round(dnorm) + ds)`.

    Raises ValueError unless x/dy/dres share x.shape (CUDA, supported dtypes, D > 0), w.shape == (D,) and rstd is
    fp32 with one entry per row."""
    D = _check_raw(x, w, ("dy", dy), ("dres", dres))
    x2 = _rows2d(x, D)
    N = int(x2.shape[0])
    if rstd.dtype != torch.float32 or rstd.numel() != N or rstd.device != x.device:
        raise ValueError(f"g8 rmsnorm: rstd must be fp32 with {N} entries on {x.device}, got {tuple(rstd.shape)} {rstd.dtype}")
    dy2 = _rows2d(dy if dy.dtype == x.dtype else dy.to(x.dtype), D)
    if dres is not None:
        if dres_mode == 2 and dres.dtype != x.dtype:
            raise ValueError(f"dres_mode=2 needs dres.dtype == x.dtype (got {dres.dtype} vs {x.dtype})")
        d2 = _rows2d(dres if (dres_mode == 2 or dres.dtype == x.dtype) else dres.to(x.dtype), D)
        dx_dtype = d2.dtype if dres_mode == 2 else x.dtype
    else:
        d2, dres_mode, dx_dtype = dy2, 0, x.dtype
    dx = torch.empty((N, D), device=x.device, dtype=dx_dtype)
    if N == 0 or D == 0:
        return dx.view(tuple(x.shape)), torch.zeros_like(w)
    BLOCK_D = triton.next_power_of_2(D)
    rpp, nw = _bwd_rpp_nw(N, BLOCK_D)
    P = triton.cdiv(N, rpp)
    dwp = torch.empty((P, D), device=x.device, dtype=torch.float32)
    # Pipelining stages (NS-1) row buffers of x/dy(/dres) in SMEM: keep it <= 99 KB (fp32 D=8192 -> NS=2, 96 KB).
    row_bytes = BLOCK_D * (x2.element_size() + dy2.element_size() + (d2.element_size() if dres_mode else 0))
    ns = 3 if 2 * row_bytes <= _SMEM_CAP else (2 if row_bytes <= _SMEM_CAP else 1)
    _g8_rmsnorm_bwd_row_kernel[(P,)](
        x2, w.contiguous(), dy2, rstd.contiguous(), d2, dx, dwp, N,
        x2.stride(0), dy2.stride(0), d2.stride(0), dx.stride(0),
        D=D, RPP=rpp, BLOCK_D=BLOCK_D, DRES_MODE=int(dres_mode), NS=ns, RT_BITS=8 * dx.element_size(), num_warps=nw,
    )
    return dx.view(tuple(x.shape)), dwp.sum(dim=0).to(w.dtype)       # == upstream `dw_part.sum(dim=0)`


# =============================================================================
# 3. Custom ops (exact fakes, autocast passthrough, autograd) for G8 B-2 / direct use
# =============================================================================


@torch.library.custom_op("g8_rms::rmsnorm_fwd", mutates_args=())
def _rmsnorm_fwd_op(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    y, rstd = g8_rmsnorm_fwd_raw(x, w, eps)
    return y, rstd


@_rmsnorm_fwd_op.register_fake
def _(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    n = x.numel() // x.shape[-1] if x.shape[-1] != 0 else 0
    return torch.empty(x.shape, device=x.device, dtype=x.dtype), x.new_empty((n,), dtype=torch.float32)


@torch.library.custom_op("g8_rms::add_rmsnorm_fwd", mutates_args=())
def _add_rmsnorm_fwd_op(
    x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s, y, rstd = g8_rmsnorm_fwd_raw(x, w, eps, res, inv_d_mul=False)
    return s, y, rstd


@_add_rmsnorm_fwd_op.register_fake
def _(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float):
    n = x.numel() // x.shape[-1] if x.shape[-1] != 0 else 0
    return (torch.empty(x.shape, device=x.device, dtype=x.dtype), torch.empty(x.shape, device=x.device, dtype=x.dtype),
            x.new_empty((n,), dtype=torch.float32))


@torch.library.custom_op("g8_rms::rmsnorm_bwd", mutates_args=())
def _rmsnorm_bwd_op(
    x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, dres: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    return g8_rmsnorm_bwd_raw(x, w, dy, rstd, dres, dres_mode=(2 if dres is not None else 0))


@_rmsnorm_bwd_op.register_fake
def _(x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor, dy: torch.Tensor, dres: torch.Tensor | None):
    return (torch.empty(x.shape, device=x.device, dtype=(dres.dtype if dres is not None else x.dtype)),
            torch.empty(w.shape, device=w.device, dtype=w.dtype))


def _rms_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, w, _eps = inputs
    ctx.save_for_backward(x, w, output[1])


def _rms_bwd(ctx: Any, dy: torch.Tensor | None, _drstd: Any):
    x, w, rstd = ctx.saved_tensors
    if dy is None:
        return None, None, None
    dx, dw = _rmsnorm_bwd_op(x, w, rstd, dy, None)
    return dx, dw, None


_rmsnorm_fwd_op.register_autograd(_rms_bwd, setup_context=_rms_setup)


def _add_rms_setup(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, res, w, _eps = inputs
    ctx.res_dtype = res.dtype
    ctx.save_for_backward(output[0], w, output[2])


def _add_rms_bwd(ctx: Any, ds: torch.Tensor | None, dy: torch.Tensor | None, _drstd: Any):
    s, w, rstd = ctx.saved_tensors
    if dy is None:
        return ds, (ds.to(ctx.res_dtype) if ds is not None else None), None, None
    if ds is None:
        dx, dw = _rmsnorm_bwd_op(s, w, rstd, dy, None)
    else:
        dx, dw = _rmsnorm_bwd_op(s, w, rstd, dy, ds)  # ONE pass: round(round(dnorm) + ds) == autograd sum
    return dx, (dx if dx.dtype == ctx.res_dtype else dx.to(ctx.res_dtype)), dw, None


_add_rmsnorm_fwd_op.register_autograd(_add_rms_bwd, setup_context=_add_rms_setup)

_AC_LIB = torch.library.Library("g8_rms", "IMPL")


def _rms_fwd_ac(x, w, eps):
    with torch.amp.autocast("cuda", enabled=False):
        return _rmsnorm_fwd_op(x, w, eps)


def _add_rms_fwd_ac(x, res, w, eps):
    with torch.amp.autocast("cuda", enabled=False):
        return _add_rmsnorm_fwd_op(x, res if res.dtype == x.dtype else res.to(x.dtype), w, eps)


# Autocast policy == upstream `RMSNorm` (norm runs in the INPUT dtype; weight kept as-is).
_AC_LIB.impl("rmsnorm_fwd", _rms_fwd_ac, "AutocastCUDA")
_AC_LIB.impl("add_rmsnorm_fwd", _add_rms_fwd_ac, "AutocastCUDA")


MAX_D = 8192


def g8_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Drop-in for `F.rms_norm(x, (D,), w, eps)` / upstream `RMSNorm.forward` (same per-row math as upstream).

    `eps` is a `tl.constexpr` (one kernel specialization per distinct eps). D > 8192 / non-CUDA -> `F.rms_norm`."""
    if not _fast_ok(x, w):  # fp32/fp64, D==0 or > MAX_D, mismatched / broadcast w, non-CUDA -> aten (raises if invalid)
        return torch.nn.functional.rms_norm(x, (int(x.shape[-1]),), w.to(x.dtype), float(eps))
    return _rmsnorm_fwd_op(x, w, float(eps))[0]


def g8_add_rmsnorm(x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """`(s, y)` with `s = x + res` (eager rounding) and `y = rmsnorm(s)`; bwd emits `ds_total` in one pass.

    Returns the SAME `dx` tensor for both `x` and `res` grads when dtypes match (autograd accumulates by reference)."""
    if not _fast_ok(x, w, res):
        s = x + res                                      # eager broadcasting / type promotion / guard fallback
        return s, g8_rmsnorm(s, w, eps)
    s, y, _rstd = _add_rmsnorm_fwd_op(x, res, w, float(eps))
    return s, y


# =============================================================================
# 4. Reversible drop-in: swap the 5b eager RMSNorm fast paths (process-wide, refcounted)
# =============================================================================


def _rstd_ok(rstd: torch.Tensor, x: torch.Tensor) -> bool:
    return rstd.dtype == torch.float32 and rstd.device == x.device and rstd.numel() == x.numel() // int(x.shape[-1])


def _g8_fast_rmsnorm_fwd_cuda(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    if x.numel() == 0 or not _fast_ok(x, weight):
        return _ORIG["fwd"](x, weight, eps)
    return g8_rmsnorm_fwd_raw(x, weight, eps)  # type: ignore[return-value]


def _g8_fast_rmsnorm_bwd_cuda(
    x: torch.Tensor, weight: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.numel() == 0 or not _fast_ok(x, weight, dy) or not _rstd_ok(rstd, x):
        return _ORIG["bwd"](x, weight, dy, rstd)
    return g8_rmsnorm_bwd_raw(x, weight, dy, rstd)


def _g8_fast_add_rmsnorm_fwd_cuda(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.numel() == 0 or not _fast_ok(x, weight, residual):
        return _ORIG["add_fwd"](x, residual, weight, eps)
    return g8_rmsnorm_fwd_raw(x, weight, eps, residual, inv_d_mul=True)  # type: ignore[return-value]


def _g8_fast_add_rmsnorm_bwd_cuda(
    x_sum: torch.Tensor, weight: torch.Tensor, dsum: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_sum.numel() == 0 or not _fast_ok(x_sum, weight, dy) or not _rstd_ok(rstd, x_sum) or not (
        dsum.shape == x_sum.shape and dsum.device == x_sum.device and dsum.dtype in _KERNEL_DTYPES
    ):
        return _ORIG["add_bwd"](x_sum, weight, dsum, dy, rstd)
    return g8_rmsnorm_bwd_raw(x_sum, weight, dy, rstd, dsum, dres_mode=1)


_SWAPS = {
    "fwd": ("_fast_rmsnorm_fwd_cuda", _g8_fast_rmsnorm_fwd_cuda),
    "bwd": ("_fast_rmsnorm_bwd_cuda", _g8_fast_rmsnorm_bwd_cuda),
    "add_fwd": ("_fast_add_rmsnorm_fwd_cuda", _g8_fast_add_rmsnorm_fwd_cuda),
    "add_bwd": ("_fast_add_rmsnorm_bwd_cuda", _g8_fast_add_rmsnorm_bwd_cuda),
}
_ORIG: dict[str, Any] = {}
_REF = [0]
_LOCK = threading.Lock()


def patch_walnut_h4k4_g8_rmsnorm(model: nn.Module | None = None) -> dict[str, Any]:
    """Swap the 4 5b eager RMSNorm fast paths for the bit-exact pipelined g8 kernels.

    PROCESS-WIDE (module-global swap, refcounted): affects every model using 5b eager norms in this process.
    `model` is accepted for API symmetry and is not modified."""
    from gb300_speedup_lab.compile_stem import fused_resid_add_and_memset_sm103 as f5b

    with _LOCK:
        if _REF[0] == 0:
            for key, (attr, fn) in _SWAPS.items():
                if key in _ORIG:  # buried by a later patcher at the last unpatch: g8 is still in that chain
                    continue
                _ORIG[key] = getattr(f5b, attr)
                setattr(f5b, attr, fn)
        _REF[0] += 1
        return {"swapped": [a for a, _ in _SWAPS.values()], "refcount": _REF[0]}


def unpatch_walnut_h4k4_g8_rmsnorm(model: nn.Module | None = None) -> dict[str, Any]:
    from gb300_speedup_lab.compile_stem import fused_resid_add_and_memset_sm103 as f5b

    with _LOCK:
        if _REF[0] == 0:
            return {"restored": [], "refcount": 0}
        _REF[0] -= 1
        restored = []
        if _REF[0] == 0:
            for key, (attr, fn) in _SWAPS.items():
                if getattr(f5b, attr) is fn:             # only restore if still ours
                    setattr(f5b, attr, _ORIG.pop(key))
                    restored.append(attr)
                # else: buried under a later wrapper that still calls g8 -> keep _ORIG[key] for g8's fallbacks
        return {"restored": restored, "refcount": _REF[0]}


__all__ = [
    "g8_rmsnorm",
    "g8_add_rmsnorm",
    "g8_rmsnorm_fwd_raw",
    "g8_rmsnorm_bwd_raw",
    "patch_walnut_h4k4_g8_rmsnorm",
    "unpatch_walnut_h4k4_g8_rmsnorm",
]
