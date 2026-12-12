#!/usr/bin/env python3
"""Task G14-B lever 1: optimizer-phase speedups for the 400M H4-K4 `walnut_fast_stack_v1` (sm_103a, bit-exact).

1. Bit-exact persistent warp-specialized Gluon tcgen05 batched SYRK / NS-poly (`syrk=True`).
   Drop-ins for `triton_batched_syrk_bf16(X)` (`out[k] = X[k] X[k]^T`, upper-tile + mirrored) and
   `triton_batched_ns_poly_from_A(A, a, b, c)` (`out[k] = a I + b A[k] + c A[k]^2`), used by the NorMuon / aux-conv
   Newton-Schulz buckets of `hyb_norokls_normuon_v3` (module globals of `gb300_speedup_lab.opt_ema.opt_wave3_syrk_ns`
   and `second_opt.optimizers.muon`, resolved at call time).
   - Production shapes (K, R, C): syrk (8,2048,7680) (4,2048,4352) (4,2048,2176); poly (8|4,2048,2048).
   - The Triton originals run a 128x128 tile `tc_gen5_mma` 128x128x64 (BLOCK_K=64, 3 stages, 2 CTAs/SM).
     This kernel computes a 128x256 tile (two 128-col blocks of the same 256-row operand chunk) per CTA with a
     4-stage TMA ring, a 1-warp TMA loader, a 1-warp tcgen05 issuer and a double-buffered TMEM accumulator
     (2 x 256 cols), so the 8-warp epilogue overlaps the next tile's mainloop.
   - Bit-exactness: every output element is accumulated by the SAME `tcgen05.mma.cta_group::1.kind::f16` K=16
     instruction sequence in the same k order (k-steps of 64, first step `use_acc=False`), so the FP32 accumulator
     is identical; the epilogues replicate the originals op-for-op:
       * syrk off-diagonal block: `acc -> bf16` stored at (tm, tn) and transposed at (tn, tm);
       * syrk diagonal block: `(0.5 * (acc + acc^T)) -> bf16` (acc^T read back through a per-CTA FP32 workspace);
       * poly off-diagonal: `b * A_tile + c * acc` -> bf16, contracted exactly like the Triton kernel
         (`fma(A_tile, b, c * acc)` when Triton FP fusion is enabled, the default; plain mul/add otherwise);
       * poly diagonal: `b * 0.5 (A + A^T) + c * 0.5 (acc + acc^T) + where(i == j, a, 0)`, same contraction rule.
   - Upper-triangle tile schedule: per matrix, row-block pairs (2i, 2i+1) own the 256-col chunks j >= i
     (NC (NC + 1) tiles, NC = R / 256; 6% of the computed sub-blocks are below-diagonal and discarded).
   - Used only where the original takes its 2D-TMA (128, 64, 3, 4) path and the persistent grid is full:
     `use_tma=True`, no explicit tile overrides, bf16, contiguous, 16 B aligned, R % 256 == 0, R >= 512,
     C % 64 == 0, C >= 128, K * NC (NC + 1) >= #SMs. Anything else calls the recorded original.
   - SMEM (persistent 1 CTA/SM, #2392): syrk 4 x (16 + 32) KB ring (diagonal transpose through a per-CTA global
     FP32 workspace); poly 3 x 48 KB ring + 64 KB FP32 SMEM transpose scratch. TMEM 512 cols.
2. Fused bit-exact LongCat proportional route-bias update (`route_bias=True`).
   Drop-in for `second_opt.vos.gmoe.routing.update_lossfree_bias_prop` (bound by name in `gmoe.layers`): one Triton
   the production `counts.to(fp32)` + `.sum(-1)` (verbatim, so totals are exact for any count magnitude, e.g.
   DDP all-reduced counts) and ONE fused Triton launch for the remaining where / div / rsub / mul / add_ / clamp_
   chain, instead of ~9 tiny aten kernels per layer. After `optimizer.step()`'s device sync these launches are
   host-bound, so this shortens the serialized opt-phase tail. Op-for-op identical FP32 math (fp fusion disabled,
   IEEE `div_rn`); bumps `bias._version` like `add_`.

API: `install_g14_opt_step(model=None, optimizer=None, *, syrk=True, route_bias=True)` /
`uninstall_g14_opt_step()`. Refcounted, buried-safe module-attribute swaps; fallbacks always call the recorded
original. Pass `optimizer` so the NS CUDA graphs it already captured are invalidated (re-captured on the next
steps with the active kernels); otherwise install before the optimizer's first step.
Zero edits to the upstream `second_opt` sources or to any committed module.
"""
from __future__ import annotations

import importlib
import inspect
import threading
import weakref
from typing import Any, Callable

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.blackwell import TensorDescriptor

# =============================================================================
# 1. Gluon tcgen05 batched SYRK / NS-poly
# =============================================================================


@gluon.jit
def _decode(p, T, NC: gl.constexpr):
    """Tile p -> (matrix k, row block tm, 256-col chunk j). Per matrix, row-block pair i = (2i, 2i+1) owns the
    NC - i chunks j = i .. NC-1 for each of its two rows; pairs are laid out back to back."""
    k = p // T
    q = p - k * T
    i = q * 0
    cum = q * 0
    for ii in gl.static_range(1, NC):
        c_ii = 2 * ii * NC - ii * (ii - 1)  # tiles owned by pairs 0 .. ii-1
        take = q >= c_ii
        i = gl.where(take, ii, i)
        cum = gl.where(take, c_ii, cum)
    r = q - cum
    n_i = NC - i
    tm = 2 * i + r // n_i
    j = i + r % n_i
    return k, tm, j


@gluon.jit
def _syrk_loader(x_desc, y_desc, a_s, b_s, ready, empty, n_tiles, T, R, ksteps,
                 NC: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, ST: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    it = 0
    for p in range(pid, n_tiles, npg):
        k, tm, j = _decode(p, T, NC)
        row_a = k * R + tm * BM
        row_b = k * R + j * BN
        for ki in range(ksteps):
            s = it % ST
            mbarrier.wait(empty.index(s), ((it // ST) & 1) ^ 1)
            mbarrier.expect(ready.index(s), (BM + BN) * BK * 2)
            tma.async_load(x_desc, [row_a, ki * BK], ready.index(s), a_s.index(s))
            tma.async_load(y_desc, [row_b, ki * BK], ready.index(s), b_s.index(s))
            it += 1


@gluon.jit
def _syrk_mma(a_s, b_s, acc, ready, empty, acc_full, acc_empty, n_tiles, ksteps, ST: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    it = 0
    t = 0
    for p in range(pid, n_tiles, npg):
        a = t % 2
        mbarrier.wait(acc_empty.index(a), ((t // 2) & 1) ^ 1)
        acc_a = acc.index(a)
        for ki in range(ksteps):
            s = it % ST
            mbarrier.wait(ready.index(s), (it // ST) & 1)
            # same instruction + k order as the Triton `tc_gen5_mma` 128x128x64 (first step overwrites)
            tcgen05_mma(a_s.index(s), b_s.index(s).permute((1, 0)), acc_a, use_acc=ki > 0,
                        mbarriers=[empty.index(s)])
            it += 1
        tcgen05_commit(acc_full.index(a))
        t += 1


@gluon.jit
def _syrk_epilogue(acc, acc_full, acc_empty, scratch, ws_ptr, out_ptr, a_ptr, n_tiles, T, R, ca, cb, cc,
                   NC: gl.constexpr, BM: gl.constexpr, EPN: gl.constexpr, POLY: gl.constexpr, FM: gl.constexpr,
                   DIAG_SMEM: gl.constexpr):
    pid = gl.program_id(0)
    npg = gl.num_programs(0)
    lay: gl.constexpr = acc.index(0).slice(0, EPN).get_reg_layout()  # tcgen05.ld 32x32b: thread == row
    ar_r = gl.arange(0, BM, layout=gl.SliceLayout(1, lay))
    ar_c = gl.arange(0, EPN, layout=gl.SliceLayout(0, lay))
    R64 = R.to(gl.int64)
    ws = ws_ptr + pid.to(gl.int64) * (BM * BM)  # private FP32 [BM, BM] diagonal-transpose workspace
    t = 0
    for p in range(pid, n_tiles, npg):
        k, tm, j = _decode(p, T, NC)
        a = t % 2
        mbarrier.wait(acc_full.index(a), (t // 2) & 1)
        acc_a = acc.index(a)
        base = k.to(gl.int64) * R64 * R64
        rows_m = (tm * BM + ar_r).to(gl.int64)
        for h in gl.static_range(2):
            tn = 2 * j + h
            if tn > tm:  # strictly upper block: store (tm, tn) and mirror to (tn, tm)
                for c0 in gl.static_range(0, BM, EPN):
                    v = acc_a.slice(h * BM + c0, EPN).load(lay)
                    cols_n = (tn * BM + c0 + ar_c).to(gl.int64)
                    if POLY:
                        at = gl.load(a_ptr + base + rows_m[:, None] * R64 + cols_n[None, :]).to(gl.float32)
                        if FM == 1:
                            res = gl.fma(at, cb, cc * v).to(gl.bfloat16)
                        else:
                            res = (cb * at + cc * v).to(gl.bfloat16)
                    else:
                        res = v.to(gl.bfloat16)
                    gl.store(out_ptr + base + rows_m[:, None] * R64 + cols_n[None, :], res)
                    gl.store(out_ptr + base + cols_n[None, :] * R64 + rows_m[:, None], res)
            elif tn == tm:  # diagonal block: symmetrize in FP32 exactly like the original
                for c0 in gl.static_range(0, BM, EPN):
                    v = acc_a.slice(h * BM + c0, EPN).load(lay)
                    if DIAG_SMEM:
                        scratch.slice(c0, EPN, dim=1).store(v)
                    else:
                        gl.store(ws + ar_r[:, None] * BM + (c0 + ar_c)[None, :], v)
                gl.barrier()
                for c0 in gl.static_range(0, BM, EPN):
                    v = acc_a.slice(h * BM + c0, EPN).load(lay)
                    if DIAG_SMEM:
                        vt = scratch.permute((1, 0)).slice(c0, EPN, dim=1).load(lay)
                    else:
                        vt = gl.load(ws + (c0 + ar_c)[None, :] * BM + ar_r[:, None])
                    cols_n = (tm * BM + c0 + ar_c).to(gl.int64)
                    if POLY:
                        at = gl.load(a_ptr + base + rows_m[:, None] * R64 + cols_n[None, :]).to(gl.float32)
                        att = gl.load(a_ptr + base + cols_n[None, :] * R64 + rows_m[:, None]).to(gl.float32)
                        a_sym = 0.5 * at + 0.5 * att
                        acc_sym = 0.5 * v + 0.5 * vt
                        dg = gl.where(rows_m[:, None] == cols_n[None, :], ca, 0.0)
                        if FM == 1:
                            res = (gl.fma(a_sym, cb, cc * acc_sym) + dg).to(gl.bfloat16)
                        else:
                            res = (cb * a_sym + cc * acc_sym + dg).to(gl.bfloat16)
                    else:
                        res = (0.5 * v + 0.5 * vt).to(gl.bfloat16)
                    gl.store(out_ptr + base + rows_m[:, None] * R64 + cols_n[None, :], res)
                gl.barrier()  # workspace reads done before the next diagonal tile overwrites it
        mbarrier.arrive(acc_empty.index(a))
        t += 1


@gluon.jit
def _g14_syrk_kernel(x_desc, y_desc, ws_ptr, out_ptr, a_ptr, n_tiles, T, R, ksteps, ca, cb, cc,
                     NC: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, ST: gl.constexpr,
                     EPN: gl.constexpr, POLY: gl.constexpr, FM: gl.constexpr, DIAG_SMEM: gl.constexpr,
                     LOAD_REGS: gl.constexpr, MMA_REGS: gl.constexpr):
    a_s = gl.allocate_shared_memory(gl.bfloat16, [ST, BM, BK], x_desc.layout)
    SCR: gl.constexpr = BM if DIAG_SMEM else 8  # FP32 diagonal-transpose scratch (SMEM) or global workspace
    scratch = gl.allocate_shared_memory(gl.float32, [SCR, SCR], gl.SwizzledSharedLayout(1, 1, 32, [1, 0]))
    b_s = gl.allocate_shared_memory(gl.bfloat16, [ST, BN, BK], y_desc.layout)
    ready = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [ST, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(ST):
        mbarrier.init(ready.index(s), count=1)
        mbarrier.init(empty.index(s), count=1)
    acc_full = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    acc_empty = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(acc_full.index(i), count=1)
        mbarrier.init(acc_empty.index(i), count=1)
    tl_acc: gl.constexpr = TensorMemoryLayout([BM, BN], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [2, BM, BN], tl_acc)
    gl.warp_specialize(
        [
            (_syrk_epilogue, (acc, acc_full, acc_empty, scratch, ws_ptr, out_ptr, a_ptr, n_tiles, T, R, ca, cb,
                              cc, NC, BM, EPN, POLY, FM, DIAG_SMEM)),
            (_syrk_loader, (x_desc, y_desc, a_s, b_s, ready, empty, n_tiles, T, R, ksteps, NC, BM, BN, BK, ST)),
            (_syrk_mma, (a_s, b_s, acc, ready, empty, acc_full, acc_empty, n_tiles, ksteps, ST)),
        ],
        worker_num_warps=[1, 1],
        worker_num_regs=[LOAD_REGS, MMA_REGS],
    )
    for s in gl.static_range(ST):
        mbarrier.invalidate(ready.index(s))
        mbarrier.invalidate(empty.index(s))
    for i in gl.static_range(2):
        mbarrier.invalidate(acc_full.index(i))
        mbarrier.invalidate(acc_empty.index(i))


# syrk (long K): 4-stage ring + global FP32 diagonal workspace; poly (K = R): 3-stage ring + 64 KB SMEM scratch
SYRK_CFG = dict(BK=64, ST=4, EPN=32, EPI_WARPS=8, LOAD_REGS=40, MMA_REGS=40, DIAG_SMEM=False)
POLY_CFG = dict(BK=64, ST=3, EPN=32, EPI_WARPS=8, LOAD_REGS=40, MMA_REGS=40, DIAG_SMEM=True)
_BM, _BN = 128, 256
_SM: dict[int, int] = {}


def _num_sms(dev: torch.device) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _SM:
        _SM[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _SM[i]


def triton_fp_fusion_enabled() -> bool:
    """Whether the Triton originals were compiled with FP contraction (Triton 3.9 default: enabled)."""
    kn = getattr(getattr(triton, "knobs", None), "language", None)
    if kn is not None and hasattr(kn, "fp_fusion_enabled"):
        return bool(kn.fp_fusion_enabled(None))
    return True


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when `a` and `b` share overlapping memory ranges on the same device (unsafe for in-place SYRK/NS-poly)."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_lo = int(a.data_ptr())
    a_hi = a_lo + int(a.element_size()) * (sum((int(s) - 1) * abs(int(st)) for s, st in zip(a.shape, a.stride())) + 1)
    b_lo = int(b.data_ptr())
    b_hi = b_lo + int(b.element_size()) * (sum((int(s) - 1) * abs(int(st)) for s, st in zip(b.shape, b.stride())) + 1)
    return (a_lo < b_hi) and (b_lo < a_hi)


def syrk_supported(X: torch.Tensor, out: torch.Tensor | None, *, square: bool) -> bool:
    if not (torch.is_tensor(X) and X.is_cuda and X.dtype == torch.bfloat16 and X.dim() == 3 and X.is_contiguous()):
        return False
    if torch.cuda.get_device_capability(X.device)[0] != 10:
        return False
    K, R, C = (int(v) for v in X.shape)
    if square and R != C:
        return False
    # R >= 512 (NC >= 2) and C >= 128 (>= 2 k-steps): the NC=1 and single-k-step specializations spill (#2486)
    if K < 1 or R % _BN or C % SYRK_CFG["BK"] or R < 2 * _BN or C < 2 * SYRK_CFG["BK"] or X.data_ptr() % 16:
        return False
    if out is not None and (tuple(out.shape) != (K, R, R) or out.dtype != X.dtype or out.device != X.device
                            or not out.is_contiguous() or out.data_ptr() % 16 or _tensors_overlap(X, out)):
        return False
    nc = R // _BN
    if K * nc * (nc + 1) < min(72, _num_sms(X.device)):  # SU-3: allow K=1,2 at R=2048 (72, 144 tiles) under 8-GPU ZeRO-1
        return False
    if K * R * max(R, C) >= 2 ** 31:
        return False
    return True


def _launch_syrk(X, out, poly=None, cfg=None, nsm=None, warmup=False):
    cfg = cfg or (POLY_CFG if poly is not None else SYRK_CFG)
    K, R, C = (int(v) for v in X.shape)
    BK = cfg["BK"]
    NC = R // _BN
    T = NC * (NC + 1)
    n_tiles = K * T
    lay_a = gl.NVMMASharedLayout.get_default_for([_BM, BK], gl.bfloat16)
    lay_b = gl.NVMMASharedLayout.get_default_for([_BN, BK], gl.bfloat16)
    x2 = X.view(K * R, C)
    x_desc = TensorDescriptor.from_tensor(x2, [_BM, BK], lay_a)
    y_desc = TensorDescriptor.from_tensor(x2, [_BN, BK], lay_b)
    grid0 = min(n_tiles, nsm or (160 if warmup else _num_sms(X.device)))
    ws = X if cfg["DIAG_SMEM"] else torch.empty((grid0, _BM, _BM), device=X.device, dtype=torch.float32)
    ca, cb, cc = (float(v) for v in poly) if poly is not None else (0.0, 0.0, 0.0)
    fm = 1 if (poly is not None and triton_fp_fusion_enabled()) else 0
    args = (x_desc, y_desc, ws, out, X, n_tiles, T, R, C // BK, ca, cb, cc)
    kw = dict(NC=NC, BM=_BM, BN=_BN, BK=BK, ST=cfg["ST"], EPN=cfg["EPN"], POLY=poly is not None, FM=fm,
              DIAG_SMEM=cfg["DIAG_SMEM"], LOAD_REGS=cfg["LOAD_REGS"], MMA_REGS=cfg["MMA_REGS"], num_warps=cfg["EPI_WARPS"],
              enable_fp_fusion=False)
    if warmup:
        return _g14_syrk_kernel.warmup(*args, grid=(grid0,), **kw)
    return _g14_syrk_kernel[(grid0,)](*args, **kw)


def _validate_syrk_out(X: torch.Tensor, out: torch.Tensor | None, *, square: bool) -> torch.Tensor:
    if X.dim() != 3 or (square and int(X.shape[1]) != int(X.shape[2])):
        kind = "square 3D [K, R, R]" if square else "3D [K, R, C]"
        raise ValueError(f"Expected {kind}, got {tuple(X.shape)}")
    K, R = int(X.shape[0]), int(X.shape[1])
    if out is None:
        return torch.empty((K, R, R), device=X.device, dtype=X.dtype)
    if tuple(out.shape) != (K, R, R) or out.dtype != X.dtype or out.device != X.device:
        raise ValueError(
            f"out must have shape {(K, R, R)}, dtype {X.dtype}, device {X.device}; "
            f"got {tuple(out.shape)}, {out.dtype}, {out.device}"
        )
    return out


def _bmm_gram_fp32(X: torch.Tensor) -> torch.Tensor:
    """Compute `X @ X^T` into a fresh FP32 (or FP64 for FP64 input) tensor using BF16/FP16 Tensor Cores on CUDA."""
    if X.is_cuda and X.dtype in (torch.bfloat16, torch.float16):
        return torch.bmm(X, X.transpose(1, 2), out_dtype=torch.float32)
    xf = X.float() if X.dtype in (torch.bfloat16, torch.float16) else X
    return torch.bmm(xf, xf.transpose(1, 2))


def _syrk_exact_fallback(X: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Alias-safe, overflow-safe fallback SYRK: computes into a fresh tensor and halves BEFORE summing."""
    out = _validate_syrk_out(X, out, square=False)
    g = _bmm_gram_fp32(X)
    g = 0.5 * g + 0.5 * g.transpose(1, 2)
    out.copy_(g.to(out.dtype))
    return out


def _poly_exact_fallback(A: torch.Tensor, a: float, b: float, c: float,
                         out: torch.Tensor | None = None) -> torch.Tensor:
    """Alias-safe, overflow-safe fallback NS-poly: computes into fresh buffers and halves BEFORE summing."""
    out = _validate_syrk_out(A, out, square=True)
    R = int(A.shape[1])
    af = A.float() if A.dtype in (torch.bfloat16, torch.float16) else A
    a_sym = 0.5 * af + 0.5 * af.transpose(1, 2)
    a2 = _bmm_gram_fp32(A)
    a2_sym = 0.5 * a2 + 0.5 * a2.transpose(1, 2)
    eye = torch.eye(R, device=A.device, dtype=af.dtype).unsqueeze(0)
    # Match kernel L186 & Muon order: combine b*A + c*A^2 FIRST, then add a*I LAST on the diagonal.
    out.copy_(((float(b) * a_sym + float(c) * a2_sym) + float(a) * eye).to(out.dtype))
    return out


def g14_batched_syrk_bf16(X: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    out = _validate_syrk_out(X, out, square=False)
    K, R, _ = X.shape
    aliased = _tensors_overlap(X, out)
    dst = torch.empty((K, R, R), device=X.device, dtype=out.dtype) if aliased else out
    if not syrk_supported(X, dst, square=False):
        return _syrk_exact_fallback(X, out=out)
    _record("syrk", _launch_syrk(X, dst))
    if aliased:
        out.copy_(dst)
    return out


def g14_batched_ns_poly_from_A(A: torch.Tensor, a: float, b: float, c: float,
                               out: torch.Tensor | None = None) -> torch.Tensor:
    out = _validate_syrk_out(A, out, square=True)
    K, R, _ = A.shape
    aliased = _tensors_overlap(A, out)
    dst = torch.empty((K, R, R), device=A.device, dtype=out.dtype) if aliased else out
    if not syrk_supported(A, dst, square=True):
        return _poly_exact_fallback(A, a, b, c, out=out)
    _record("poly", _launch_syrk(A, dst, poly=(a, b, c)))
    if aliased:
        out.copy_(dst)
    return out


def compile_only(poly: bool = False, K: int = 8, R: int = 2048, C: int = 7680, cfg=None):
    """CPU-side compile (warmup) for the ptxas / barrier audit (no GPU needed)."""
    X = torch.empty(K, R, R if poly else C, dtype=torch.bfloat16)
    out = torch.empty(K, R, R, dtype=torch.bfloat16)
    return _launch_syrk(X, out, poly=(1.0, 2.0, 3.0) if poly else None, cfg=cfg, warmup=True)


# =============================================================================
# 2. Fused proportional route-bias update
# =============================================================================


@triton.jit
def _g14_bias_prop_kernel(bias_ptr, c_ptr, tot_ptr, n, stride_b, stride_c, inv_n, rate, clip,
                          HAS_CLIP: tl.constexpr, BLOCK: tl.constexpr):
    """c = counts.to(fp32) and total = c.sum(-1) come from the same two aten ops as production (exact for any
    magnitude); this kernel fuses the remaining where / div / rsub / mul / add_ / clamp_ chain."""
    g = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < n
    c = tl.load(c_ptr + g * stride_c + offs, mask=m, other=0.0)
    total = tl.load(tot_ptr + g)
    frac = tl.where(total > 0, tl.div_rn(c, tl.maximum(total, 1.0)), inv_n)
    b = tl.load(bias_ptr + g * stride_b + offs, mask=m, other=0.0)
    nb = b + (inv_n - frac) * rate  # fp fusion disabled at launch: rsub, mul, add each rounded like aten
    if HAS_CLIP:
        nb = tl.minimum(tl.maximum(nb, -clip, propagate_nan=tl.PropagateNan.ALL), clip,
                        propagate_nan=tl.PropagateNan.ALL)
    tl.store(bias_ptr + g * stride_b + offs, nb, mask=m)


_COUNT_DTYPES = (torch.int64, torch.int32, torch.int16, torch.uint8, torch.float32)


def bias_prop_supported(bias: torch.Tensor, counts: torch.Tensor) -> bool:
    if not (torch.is_tensor(bias) and torch.is_tensor(counts) and bias.is_cuda and counts.device == bias.device):
        return False
    if bias.dtype != torch.float32 or counts.dtype not in _COUNT_DTYPES or bias.dim() != 2:
        return False
    if counts.shape != bias.shape or bias.stride(1) != 1 or counts.stride(1) != 1:
        return False
    if bias.shape[1] < 1 or bias.shape[1] > 4096 or bias.shape[0] < 1:
        return False
    return True


def g14_update_lossfree_bias_prop(bias: torch.Tensor, counts: torch.Tensor, rate: float = 1e-2,
                                  clip: float = 0.0) -> None:
    """Direct (unpatched) entry point; identical to the installed drop-in's active path."""
    return _bias_impl(_SLOTS["layers_bias_prop"])(bias, counts, rate=rate, clip=clip)


# =============================================================================
# 3. Refcounted, buried-safe patch slots
# =============================================================================

G14O_STATS: dict[str, int] = {}
_COMPILED: dict[Any, Any] = {}


def _stat(name: str) -> None:
    G14O_STATS[name] = G14O_STATS.get(name, 0) + 1


def _record(key: str, ck: Any) -> None:
    _stat(key)
    if ck is not None and not torch.cuda.is_current_stream_capturing():
        _COMPILED.setdefault((key, getattr(ck, "hash", id(ck))), ck)


def get_g14o_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


class _Slot:
    """One module attribute swapped for a drop-in that dispatches to `impl` while active, else to the original."""

    def __init__(self, name: str, module: str, attr: str, make_impl: Callable[["_Slot"], Callable[..., Any]]):
        self.name, self.module, self.attr = name, module, attr
        self.orig: Any = None
        self.true_orig: Any = None  # first original ever recorded; never cleared (stale aliases of the drop-in)
        self.active = False
        self.dropin: Any = None
        self._make_impl = make_impl

    def mod(self) -> Any:
        return importlib.import_module(self.module)

    def original(self) -> Any:
        o = self.orig if self.orig is not None else self.true_orig
        if o is None:
            o = getattr(self.mod(), self.attr)
            if o is self.dropin:  # pragma: no cover - only if state was cleared while installed
                raise RuntimeError(f"g14_opt_step: original {self.module}.{self.attr} not recorded")
        return o

    def build(self) -> None:
        if self.dropin is not None:
            return
        impl = self._make_impl(self)
        slot = self

        def dropin(*args: Any, **kw: Any) -> Any:
            if slot.active:
                return impl(*args, **kw)
            _stat(slot.name + "_passthrough")
            return slot.original()(*args, **kw)

        dropin.__signature__ = inspect.signature(getattr(self.mod(), self.attr))  # callers may probe it
        dropin.__name__ = self.attr
        dropin.__qualname__ = self.attr
        dropin.__wrapped_g14__ = True
        self.dropin = dropin

    def install(self) -> str:
        self.build()
        m = self.mod()
        cur = getattr(m, self.attr)
        status = "buried"
        if cur is not self.dropin and (self.orig is None or cur is self.orig):
            if self.true_orig is None:
                self.true_orig = cur
            self.orig = cur
            setattr(m, self.attr, self.dropin)
            status = "patched"
        elif cur is self.dropin:
            status = "patched"
        self.active = True
        return status

    def uninstall(self) -> str:
        self.active = False
        m = self.mod()
        if getattr(m, self.attr) is self.dropin:
            setattr(m, self.attr, self.orig)
            self.orig = None
            return "restored"
        return "buried"


def _syrk_impl(slot: _Slot) -> Callable[..., Any]:
    def impl(X, *, out=None, use_tma=True, block_size=None, block_k=None, num_stages=None, num_warps=None):
        default_cfg = (use_tma and block_size is None and block_k is None and num_stages is None and num_warps is None)
        if default_cfg and torch.is_tensor(X) and X.dim() == 3:
            check_out = None if (out is not None and _tensors_overlap(X, out)) else out
            if syrk_supported(X, check_out, square=False):
                return g14_batched_syrk_bf16(X, out=out)
        _stat("syrk_fallback")
        if out is not None and torch.is_tensor(X) and _tensors_overlap(X, out):
            return _syrk_exact_fallback(X, out=out)
        return slot.original()(
            X, out=out, use_tma=use_tma, block_size=block_size,
            block_k=block_k, num_stages=num_stages, num_warps=num_warps,
        )
    return impl


def _poly_impl(slot: _Slot) -> Callable[..., Any]:
    def impl(A, a, b, c, *, out=None, use_tma=True, block_size=None, block_k=None, num_stages=None,
             num_warps=None):
        default_cfg = (use_tma and block_size is None and block_k is None and num_stages is None and num_warps is None)
        if default_cfg and torch.is_tensor(A) and A.dim() == 3:
            check_out = None if (out is not None and _tensors_overlap(A, out)) else out
            if syrk_supported(A, check_out, square=True):
                return g14_batched_ns_poly_from_A(A, a, b, c, out=out)
        _stat("poly_fallback")
        if out is not None and torch.is_tensor(A) and _tensors_overlap(A, out):
            return _poly_exact_fallback(A, a, b, c, out=out)
        return slot.original()(
            A, a, b, c, out=out, use_tma=use_tma, block_size=block_size,
            block_k=block_k, num_stages=num_stages, num_warps=num_warps,
        )
    return impl


def _bias_impl(slot: _Slot) -> Callable[..., Any]:
    def impl(bias, counts, rate=1e-2, clip=0.0):
        if rate == 0.0:
            return None
        if not bias_prop_supported(bias, counts):
            _stat("bias_prop_fallback")
            return slot.original()(bias, counts, rate=rate, clip=clip)
        g, n = bias.shape
        c = counts.to(bias.dtype)  # verbatim production ops: exact row totals for any count magnitude
        total = c.sum(dim=-1, keepdim=True)
        if c.stride(1) != 1:  # pragma: no cover - .to() of a unit-stride view keeps unit stride
            c = c.contiguous()
        _g14_bias_prop_kernel[(g,)](bias, c, total, n, bias.stride(0), c.stride(0), 1.0 / float(n),
                                    float(rate), float(clip), HAS_CLIP=clip > 0.0,
                                    BLOCK=triton.next_power_of_2(n), num_warps=1, enable_fp_fusion=False)
        torch.autograd.graph.increment_version(bias)  # like aten add_ (in-place version bump)
        _stat("bias_prop")
        return None
    return impl


_MU = "second_opt.optimizers.muon"
_SLOTS: dict[str, _Slot] = {
    "mu_syrk": _Slot("mu_syrk", _MU, "triton_batched_syrk_bf16", _syrk_impl),
    "mu_poly": _Slot("mu_poly", _MU, "triton_batched_ns_poly_from_A", _poly_impl),
    "layers_bias_prop": _Slot("layers_bias_prop", "second_opt.vos.gmoe.layers", "update_lossfree_bias_prop",
                              _bias_impl),
    "routing_bias_prop": _Slot("routing_bias_prop", "second_opt.vos.gmoe.routing", "update_lossfree_bias_prop",
                               _bias_impl),
}
_GROUPS = {"syrk": ("mu_syrk", "mu_poly"),
           "route_bias": ("layers_bias_prop", "routing_bias_prop")}
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"syrk": 0, "route_bias": 0}
_SEEN_OPTS: "weakref.WeakSet[Any]" = weakref.WeakSet()  # optimizers whose NS graphs must re-capture on toggles


def _invalidate_muon_cudagraphs(muon_opt: Any) -> None:
    """Invalidate all monolithic and phased CUDAGraph slots on a `MuonOptimizer` instance cleanly."""
    inv_fn = getattr(muon_opt, "_invalidate_cudagraphs", None)
    if callable(inv_fn):
        inv_fn()
    for pl in getattr(muon_opt, "_group_plans", {}).values():
        pl.cg_graph = None
        pl.cg_phase_graphs = None
        if hasattr(pl, "cg_key"):
            pl.cg_key = None
        if hasattr(pl, "cg_phase_key"):
            pl.cg_phase_key = None
        if hasattr(pl, "cg_warmup_done"):
            pl.cg_warmup_done = False
        if hasattr(pl, "_canon_warmed_streams"):
            pl._canon_warmed_streams = set()
        if hasattr(pl, "_sb_warmed_streams"):
            pl._sb_warmed_streams = set()
        if hasattr(pl, "cg_warmed_streams"):
            pl.cg_warmed_streams.clear()


def invalidate_optimizer_graphs(optimizer: Any) -> int:
    """Drop every NorMuon / aux-conv NS CUDA graph under `optimizer` (they re-capture on the next steps), so a
    syrk-lane toggle takes effect immediately. Returns the number of `MuonOptimizer` instances invalidated."""
    if optimizer is None:
        return 0
    from second_opt.optimizers.muon import MuonOptimizer

    seen: set[int] = set()
    hits: list[Any] = []

    def visit(obj: Any, depth: int) -> None:
        if obj is None or id(obj) in seen or depth > 6 or isinstance(obj, (torch.Tensor, torch.nn.Module, type)):
            return
        seen.add(id(obj))
        if isinstance(obj, MuonOptimizer):
            hits.append(obj)
            return
        if isinstance(obj, (list, tuple)):
            for v in obj:
                visit(v, depth + 1)
            return
        if isinstance(obj, dict):
            for v in list(obj.values()):
                visit(v, depth + 1)
            return
        d = getattr(obj, "__dict__", None)
        if isinstance(d, dict) and isinstance(obj, torch.optim.Optimizer) or (
                isinstance(d, dict) and type(obj).__module__.startswith("second_opt.")):
            for k, v in list(d.items()):
                if k not in ("state", "param_groups", "defaults"):
                    visit(v, depth + 1)

    visit(optimizer, 0)
    for m in hits:
        _invalidate_muon_cudagraphs(m)
    return len(hits)


def _remember(optimizer: Any, _seen: set[int] | None = None) -> None:
    if optimizer is None:
        return
    if _seen is None:
        _seen = set()
    oid = id(optimizer)
    if oid in _seen:
        return
    _seen.add(oid)
    if isinstance(optimizer, (list, tuple)):
        for v in optimizer:
            _remember(v, _seen)
        return
    if isinstance(optimizer, dict):
        for v in optimizer.values():
            _remember(v, _seen)
        return
    try:
        _SEEN_OPTS.add(optimizer)
    except TypeError:  # pragma: no cover - not weak-referenceable
        pass


def _invalidate_all(optimizer: Any) -> int:
    """Invalidate `optimizer` plus every optimizer seen by an earlier install/uninstall (so an uninstall without
    `optimizer`, or a second optimizer, never keeps replaying graphs captured with the other kernels)."""
    if optimizer is not None:
        _remember(optimizer)
    return sum(invalidate_optimizer_graphs(o) for o in list(_SEEN_OPTS))


def install_g14_opt_step(model: Any = None, optimizer: Any = None, *, syrk: bool = True,
                         route_bias: bool = True) -> dict[str, Any]:
    """Refcounted per lane. Install before the optimizer's first step (CUDA-graph capture)."""
    rep: dict[str, Any] = {}
    with _LOCK:
        for lane, want in (("syrk", syrk), ("route_bias", route_bias)):
            if not want:
                continue
            if _STATE[lane] == 0:
                rep[lane] = {n: _SLOTS[n].install() for n in _GROUPS[lane]}
                if lane == "syrk":
                    rep["graphs_invalidated"] = _invalidate_all(optimizer)
            elif lane == "syrk" and optimizer is not None:
                _remember(optimizer)
            _STATE[lane] += 1
        rep["refs"] = dict(_STATE)
    return rep


def uninstall_g14_opt_step(model: Any = None, optimizer: Any = None, *, syrk: bool = True,
                           route_bias: bool = True) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    with _LOCK:
        for lane, want in (("syrk", syrk), ("route_bias", route_bias)):
            if not want or _STATE[lane] == 0:
                continue
            _STATE[lane] -= 1
            if _STATE[lane] == 0:
                rep[lane] = {n: _SLOTS[n].uninstall() for n in _GROUPS[lane]}
                if lane == "syrk":
                    rep["graphs_invalidated"] = _invalidate_all(optimizer)
            elif lane == "syrk" and optimizer is not None:
                _remember(optimizer)
        rep["refs"] = dict(_STATE)
    return rep


def g14_opt_step_state() -> dict[str, Any]:
    return {"refs": dict(_STATE),
            "slots": {n: {"active": s.active, "patched": getattr(s.mod(), s.attr) is s.dropin} for n, s in
                      _SLOTS.items()}}


__all__ = [
    "G14O_STATS",
    "SYRK_CFG",
    "bias_prop_supported",
    "compile_only",
    "g14_batched_ns_poly_from_A",
    "g14_batched_syrk_bf16",
    "g14_opt_step_state",
    "g14_update_lossfree_bias_prop",
    "get_g14o_compiled_kernels",
    "install_g14_opt_step",
    "invalidate_optimizer_graphs",
    "syrk_supported",
    "triton_fp_fusion_enabled",
    "uninstall_g14_opt_step",
]
