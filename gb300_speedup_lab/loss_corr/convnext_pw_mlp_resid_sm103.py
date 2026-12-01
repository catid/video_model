"""Blackwell (sm_103) ConvNeXt pointwise MLP + residual: `y = x + pw2(GELU(pw1(h)))` fwd + fused bwd.

Drop-in replacement for upstream `second_opt.vos.fused_gn_gelu.fused_convnext_pw_mlp_resid` on its persistent
fast path (`C <= 64`, `M_mid <= 128`, BF16/FP16): `_convnext_pw_mlp_resid_persist_{fwd,bwd}_kernel`.

Why the upstream kernels are slow on GB300: bwd uses `BM=32` row tiles (`mma.sync`, no `tcgen05` at M < 64), the
persistent loops run at `num_stages=1` (no load prefetch), and the unsplit bwd keeps full `MID` staging live.
Here: `BM=64` row tiles (`tcgen05` MMAs at 2 CTAs/SM), register double-buffered persistent loops, split-`MID` bwd
fitting `SMEM <= 99 KiB` with `0/0 B` register spills, and a 1-launch deterministic partial-`dW` reduction.

Numerics are identical to upstream by construction (only GEMM accumulation order differs):
  * exact-GELU uses upstream's fast rational erf (`_fast_gelu_exact_fwd[_bwd]_f32`: 1 `ex2` + `rcp.approx` + 5 FMA),
    tanh-GELU uses upstream's `_fast_gelu_tanh_fwd_bwd_f32`;
  * `a` is quantized to the compute dtype before `pw2` (fwd) and before `dW2` (bwd); `dz = da * gelu'(z)` is
    quantized before `dW1` / `dh`; `y = a_q @ W2^T + x` is accumulated in FP32 and stored in the compute dtype.

`patch_convnext_pw_mlp_resid_sm103()` swaps the module attribute `fused_gn_gelu.fused_convnext_pw_mlp_resid`
(every upstream `ConvNeXtBlock2D.forward` resolves it at call time), so it composes with instance-level patches
(Gen 9 `_g9_convnext_s2_forward`, S19 `_s19_convnext_forward`) in any order; unsupported shapes / dtypes defer to
the original upstream function (bit-identical).
"""

from __future__ import annotations

import os
import sys
from typing import Any
import weakref

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_GELU_EXACT = 1
_GELU_TANH = 2
_CODE_TO_DTYPE = {0: torch.float32, 1: torch.bfloat16, 2: torch.float16}
_DTYPE_TO_CODE = {v: k for k, v in _CODE_TO_DTYPE.items()}
_SUPPORTED_C = (32, 64)
_SUPPORTED_MID = (64, 128)
_TENSOR_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_VALID_OP_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_MAX_M = 1 << 30

# Launch configuration (overridable for the pilot sweep).
# Defaults = best GB300 configs that pass the offline sm_103a gate (0/0 B spills, SMEM <= 99 KiB), from the pilot
# sweep `/home/catid/gb300_runs/cnx103/sweep_v2.json`: BM=64 tcgen05 tiles, register double-buffered prefetch (no
# SMEM stages), 2 CTAs/SM; bwd processes MID in two halves (halves the GELU/dz staging so 2 CTAs fit TMEM + SMEM).
# Only these defaults are shipped / spill-audited; the dict is mutable solely for the bench sweep (no env overrides).
CFG: dict[str, int] = {
    "fwd_bm": 64,
    "fwd_warps": 8,
    "fwd_stages": 1,
    "fwd_ctas_per_sm": 2,
    "fwd_prefetch": 1,
    "bwd_bm": 64,
    "bwd_warps": 4,
    "bwd_stages": 1,
    "bwd_ctas_per_sm": 2,
    "bwd_prefetch": 1,
}

_COMPILED_KERNELS: dict[str, Any] = {}


def get_cnx_compiled_kernels() -> dict[str, Any]:
    return dict(_COMPILED_KERNELS)


def _record(name: str, ck: Any) -> None:
    if ck is not None:
        _COMPILED_KERNELS.setdefault(f"{name}#{id(ck):x}", ck)


# =============================================================================
# PyTorch reference of the exact upstream kernel math (CPU fallback + FP64 gradcheck target)
# =============================================================================


def _gelu_fast_exact_torch(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    e = torch.exp2((-0.5 * 1.4426950408889634) * (z * z))
    au = z.abs() * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * au)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
    pe = 0.5 * poly * e
    cdf = torch.where(z >= 0.0, 1.0 - pe, pe)
    pdf = 0.3989422804014327 * e
    return z * cdf, cdf + z * pdf


def _gelu_tanh_torch(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k0 = 0.7978845608028654
    k1 = 0.044715
    z2 = z * z
    t = torch.tanh(k0 * (z + k1 * z * z2))
    return 0.5 * z * (1.0 + t), 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2)


def _gelu_torch(z: torch.Tensor, mode: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _gelu_fast_exact_torch(z) if mode == _GELU_EXACT else _gelu_tanh_torch(z)


def cnx_pw_mlp_resid_fwd_torch(h2, x2, w1, w2, mode: int, out_dt: torch.dtype) -> torch.Tensor:
    """`h2, x2 [M, C]`, `w1 [MID, C]`, `w2 [C, MID]` -> `y [M, C]` (out_dt) with upstream quantization points."""
    use_f64 = out_dt == torch.float64 or h2.dtype == torch.float64 or x2.dtype == torch.float64 or w1.dtype == torch.float64
    acc = torch.float64 if use_f64 else torch.float32
    z = h2.to(acc) @ w1.to(acc).t()
    a, _ = _gelu_torch(z, mode)
    a_q = a.to(out_dt).to(acc)
    return (a_q @ w2.to(acc).t() + x2.to(acc)).to(out_dt)


def cnx_pw_mlp_resid_bwd_torch(dy2, h2, w1, w2, mode: int, out_dt: torch.dtype):
    use_f64 = out_dt == torch.float64 or h2.dtype == torch.float64 or dy2.dtype == torch.float64 or w1.dtype == torch.float64
    acc = torch.float64 if use_f64 else torch.float32
    hf = h2.to(acc)
    dyf = dy2.to(acc)
    w1f = w1.to(acc)
    w2f = w2.to(acc)
    z = hf @ w1f.t()
    a, gp = _gelu_torch(z, mode)
    a_q = a.to(out_dt).to(acc)
    dw2 = dyf.t() @ a_q
    da = dyf @ w2f
    dz_q = (da * gp).to(out_dt).to(acc)
    dw1 = dz_q.t() @ hf
    dh = dz_q @ w1f
    return dh, dw1, dw2


# =============================================================================
# Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _cnx_rcp_approx(x):
        return tl.inline_asm_elementwise(
            asm="rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _cnx_gelu_exact_fwd(z):
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = _cnx_rcp_approx(1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        return z * cdf

    @triton.jit
    def _cnx_gelu_exact_fwd_bwd(z):
        e = tl.math.exp2((-0.5 * 1.4426950408889634) * (z * z))
        au = tl.abs(z) * 0.7071067811865476
        t = _cnx_rcp_approx(1.0 + 0.3275911 * au)
        poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t)
        pe = 0.5 * poly * e
        cdf = tl.where(z >= 0.0, 1.0 - pe, pe)
        pdf = 0.3989422804014327 * e
        return z * cdf, cdf + z * pdf

    @triton.jit
    def _cnx_stable_tanh(x):
        ax = tl.abs(x)
        e = tl.math.exp2(-2.0 * 1.4426950408889634 * ax)
        t = (1.0 - e) / (1.0 + e)
        return tl.where(x >= 0.0, t, -t)

    @triton.jit
    def _cnx_gelu_tanh_fwd_bwd(z):
        k0 = 0.7978845608028654
        k1 = 0.044715
        z2 = z * z
        u = k0 * (z + k1 * z * z2)
        t = _cnx_stable_tanh(u)
        val = 0.5 * z * (1.0 + t)
        deriv = 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2)
        return val, deriv

    @triton.jit(do_not_specialize=("NUM_CTAS",), do_not_specialize_on_alignment=("NUM_CTAS",))
    def _cnx_fwd_kernel(
        h_ptr, x_ptr, w1_ptr, w2_ptr, y_ptr,
        M, NUM_CTAS,
        C: tl.constexpr,
        MID: tl.constexpr,
        BM: tl.constexpr,
        GELU_MODE: tl.constexpr,
        STAGES: tl.constexpr,
        PREFETCH: tl.constexpr = False,
    ):
        """Persistent `y = x + gelu(h @ W1^T)_q @ W2^T` with W1/W2 pinned (BM=64 -> tcgen05)."""
        pid = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, MID)
        w1 = tl.load(w1_ptr + offs_k[:, None] * C + offs_c[None, :])  # [MID, C]
        w2 = tl.load(w2_ptr + offs_c[:, None] * MID + offs_k[None, :])  # [C, MID]
        w1t = tl.trans(w1)  # [C, MID]
        w2t = tl.trans(w2)  # [MID, C]
        num_tiles = tl.cdiv(M, BM)
        rloc = tl.arange(0, BM)
        offs = rloc[:, None] * C + offs_c[None, :]
        if PREFETCH:
            rm0 = (pid * BM + rloc) < M
            h_n = tl.load(h_ptr + pid.to(tl.int64) * BM * C + offs, mask=rm0[:, None], other=0.0)
            x_n = tl.load(x_ptr + pid.to(tl.int64) * BM * C + offs, mask=rm0[:, None], other=0.0)
        for tile in tl.range(pid, num_tiles, NUM_CTAS, num_stages=STAGES):
            base = tile.to(tl.int64) * BM * C
            rm = (tile * BM + rloc) < M
            if PREFETCH:
                h = h_n
                x = x_n.to(tl.float32)
                nt = tile + NUM_CTAS
                rmn = (nt * BM + rloc) < M
                h_n = tl.load(h_ptr + nt.to(tl.int64) * BM * C + offs, mask=rmn[:, None], other=0.0)
                x_n = tl.load(x_ptr + nt.to(tl.int64) * BM * C + offs, mask=rmn[:, None], other=0.0)
            else:
                h = tl.load(h_ptr + base + offs, mask=rm[:, None], other=0.0)
            z = tl.dot(h, w1t)
            if GELU_MODE == 1:
                a = _cnx_gelu_exact_fwd(z)
            else:
                a, _gp = _cnx_gelu_tanh_fwd_bwd(z)
            a_q = a.to(h.dtype)
            if not PREFETCH:
                x = tl.load(x_ptr + base + offs, mask=rm[:, None], other=0.0).to(tl.float32)
            y = tl.dot(a_q, w2t, x)
            tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=rm[:, None])

    @triton.jit
    def _cnx_bwd_half(h, dy, w1j, w2j, dw1j, dw2j, dh, rm, NEEDS_DH: tl.constexpr, NEEDS_DW: tl.constexpr,
                      GELU_MODE: tl.constexpr):
        """One MID half: `z_j = h W1_j^T`, `dz_j = (dy W2_j) * gelu'(z_j)`, dW partials, `dh += dz_j W1_j`."""
        z = tl.dot(h, tl.trans(w1j))
        if GELU_MODE == 1:
            a, gp = _cnx_gelu_exact_fwd_bwd(z)
        else:
            a, gp = _cnx_gelu_tanh_fwd_bwd(z)
        da = tl.dot(dy, w2j)
        dz_q = tl.where(rm[:, None], da * gp, 0.0).to(h.dtype)
        if NEEDS_DW:
            a_q = tl.where(rm[:, None], a, 0.0).to(h.dtype)
            dw2j = tl.dot(tl.trans(dy), a_q, dw2j)
            dw1j = tl.dot(tl.trans(dz_q), h, dw1j)
        if NEEDS_DH:
            dh = tl.dot(dz_q, w1j, dh)
        return dw1j, dw2j, dh

    @triton.jit(do_not_specialize=("NUM_CTAS",), do_not_specialize_on_alignment=("NUM_CTAS",))
    def _cnx_bwd_split_kernel(
        h_ptr, dy_ptr, w1_ptr, w2_ptr, dh_ptr, dw1p_ptr, dw2p_ptr,
        M, NUM_CTAS,
        C: tl.constexpr,
        MID: tl.constexpr,
        BM: tl.constexpr,
        GELU_MODE: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        STAGES: tl.constexpr,
        PREFETCH: tl.constexpr = False,
    ):
        """MID processed in 2 halves (halves the GELU / dz staging footprint) -> fits SMEM <= 99 KiB with prefetch."""
        HM: tl.constexpr = MID // 2
        pid = tl.program_id(0)
        offs_c = tl.arange(0, C)
        offs_k = tl.arange(0, HM)
        w1a = tl.load(w1_ptr + offs_k[:, None] * C + offs_c[None, :])  # [HM, C]
        w1b = tl.load(w1_ptr + (HM + offs_k)[:, None] * C + offs_c[None, :])
        w2a = tl.load(w2_ptr + offs_c[:, None] * MID + offs_k[None, :])  # [C, HM]
        w2b = tl.load(w2_ptr + offs_c[:, None] * MID + (HM + offs_k)[None, :])
        dw1a = tl.zeros([HM, C], dtype=tl.float32)
        dw1b = tl.zeros([HM, C], dtype=tl.float32)
        dw2a = tl.zeros([C, HM], dtype=tl.float32)
        dw2b = tl.zeros([C, HM], dtype=tl.float32)
        num_tiles = tl.cdiv(M, BM)
        rloc = tl.arange(0, BM)
        offs = rloc[:, None] * C + offs_c[None, :]
        if PREFETCH:
            rm0 = (pid * BM + rloc) < M
            h_n = tl.load(h_ptr + pid.to(tl.int64) * BM * C + offs, mask=rm0[:, None], other=0.0)
            dy_n = tl.load(dy_ptr + pid.to(tl.int64) * BM * C + offs, mask=rm0[:, None], other=0.0)
        for tile in tl.range(pid, num_tiles, NUM_CTAS, num_stages=STAGES):
            base = tile.to(tl.int64) * BM * C
            rm = (tile * BM + rloc) < M
            if PREFETCH:
                # register double-buffer: issue the next tile's loads before this tile's math (no SMEM stages)
                h = h_n
                dy = dy_n
                nt = tile + NUM_CTAS
                rmn = (nt * BM + rloc) < M
                h_n = tl.load(h_ptr + nt.to(tl.int64) * BM * C + offs, mask=rmn[:, None], other=0.0)
                dy_n = tl.load(dy_ptr + nt.to(tl.int64) * BM * C + offs, mask=rmn[:, None], other=0.0)
            else:
                h = tl.load(h_ptr + base + offs, mask=rm[:, None], other=0.0)
                dy = tl.load(dy_ptr + base + offs, mask=rm[:, None], other=0.0)
            dh = tl.zeros([BM, C], dtype=tl.float32)
            dw1a, dw2a, dh = _cnx_bwd_half(h, dy, w1a, w2a, dw1a, dw2a, dh, rm, NEEDS_DH, NEEDS_DW, GELU_MODE)
            dw1b, dw2b, dh = _cnx_bwd_half(h, dy, w1b, w2b, dw1b, dw2b, dh, rm, NEEDS_DH, NEEDS_DW, GELU_MODE)
            if NEEDS_DH:
                tl.store(dh_ptr + base + offs, dh.to(dh_ptr.dtype.element_ty), mask=rm[:, None])
        if NEEDS_DW:
            p1 = dw1p_ptr + pid * MID * C
            tl.store(p1 + offs_k[:, None] * C + offs_c[None, :], dw1a)
            tl.store(p1 + (HM + offs_k)[:, None] * C + offs_c[None, :], dw1b)
            p2 = dw2p_ptr + pid * C * MID
            tl.store(p2 + offs_c[:, None] * MID + offs_k[None, :], dw2a)
            tl.store(p2 + offs_c[:, None] * MID + (HM + offs_k)[None, :], dw2b)

    @triton.jit(do_not_specialize=("NP",), do_not_specialize_on_alignment=("NP",))
    def _cnx_reduce_kernel(p1_ptr, p2_ptr, o1_ptr, o2_ptr, NP, NE, BLOCK: tl.constexpr, RP: tl.constexpr):
        """Deterministic fixed-order reduction of the per-CTA dW partials (both weights in one launch)."""
        pid = tl.program_id(0)
        which = tl.program_id(1)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        em = offs < NE
        acc = tl.zeros([RP, BLOCK], dtype=tl.float32)
        src = p1_ptr if which == 0 else p2_ptr
        for p0 in range(0, NP, RP):
            rows = p0 + tl.arange(0, RP)
            m = (rows < NP)[:, None] & em[None, :]
            acc += tl.load(src + rows[:, None].to(tl.int64) * NE + offs[None, :], mask=m, other=0.0)
        out = tl.sum(acc, axis=0)
        if which == 0:
            tl.store(o1_ptr + offs, out.to(o1_ptr.dtype.element_ty), mask=em)
        else:
            tl.store(o2_ptr + offs, out.to(o2_ptr.dtype.element_ty), mask=em)


def _n_sm(dev: torch.device) -> int:
    if dev.type == "cuda":
        return int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return 148


def _can_triton_fwd(h2: torch.Tensor, dt: torch.dtype, C: int, MID: int, M: int) -> bool:
    return (
        _HAS_TRITON
        and h2.is_cuda
        and dt in (torch.bfloat16, torch.float16)
        and C in _SUPPORTED_C
        and MID in _SUPPORTED_MID
        and 0 < M <= _MAX_M
        and (M % 16 == 0)
    )


def _can_triton_bwd(
    h2: torch.Tensor,
    dt: torch.dtype,
    C: int,
    MID: int,
    M: int,
    h_dtype: torch.dtype,
    w1_dtype: torch.dtype,
    w2_dtype: torch.dtype,
    needs_dh: bool,
    needs_dw: bool,
) -> bool:
    if not _can_triton_fwd(h2, dt, C, MID, M) or not (needs_dh or needs_dw):
        return False
    if needs_dh and h_dtype not in _TENSOR_DTYPES:
        return False
    if needs_dw and (w1_dtype not in _TENSOR_DTYPES or w2_dtype not in _TENSOR_DTYPES):
        return False
    return True


def _cfg_ctas(M: int, BM: int, cps: int, dev: torch.device) -> int:
    return max(1, min(triton.cdiv(M, BM), cps * _n_sm(dev)))


def _cnx_fwd_triton(h2, x2, w1, w2, mode: int, out_dt: torch.dtype) -> torch.Tensor:
    M, C = h2.shape
    MID = int(w1.shape[0])
    dev = h2.device
    y2 = torch.empty((M, C), device=dev, dtype=out_dt)
    BM = CFG["fwd_bm"]
    nct = _cfg_ctas(M, BM, CFG["fwd_ctas_per_sm"], dev)
    with torch.cuda.device(dev):
        ck = _cnx_fwd_kernel[(nct,)](
            h2, x2, w1, w2, y2, M, nct,
            C=C, MID=MID, BM=BM, GELU_MODE=int(mode), STAGES=CFG["fwd_stages"],
            PREFETCH=bool(CFG["fwd_prefetch"]) and M > nct * BM, num_warps=CFG["fwd_warps"],
        )
    _record(f"fwd_c{C}_m{MID}_{out_dt}_g{mode}", ck)
    return y2


def _cnx_bwd_triton(dy2, h2, w1, w2, mode: int, needs_dh: bool, needs_dw: bool, dh_dtype: torch.dtype):
    M, C = h2.shape
    MID = int(w1.shape[0])
    dev = h2.device
    BM = CFG["bwd_bm"]
    nct = _cfg_ctas(M, BM, CFG["bwd_ctas_per_sm"], dev)
    dh2 = torch.empty((M, C), device=dev, dtype=dh_dtype) if needs_dh else torch.empty((1,), device=dev, dtype=h2.dtype)
    if needs_dw:
        p1 = torch.empty((nct, MID * C), device=dev, dtype=torch.float32)
        p2 = torch.empty((nct, C * MID), device=dev, dtype=torch.float32)
    else:
        p1 = p2 = torch.empty((1,), device=dev, dtype=torch.float32)
    pf = bool(CFG["bwd_prefetch"]) and M > nct * BM and not (needs_dh and dh_dtype == torch.float32 and int(mode) == _GELU_TANH)
    with torch.cuda.device(dev):
        ck = _cnx_bwd_split_kernel[(nct,)](
            h2, dy2, w1, w2, dh2, p1, p2, M, nct,
            C=C, MID=MID, BM=BM, GELU_MODE=int(mode),
            NEEDS_DH=bool(needs_dh), NEEDS_DW=bool(needs_dw), STAGES=CFG["bwd_stages"],
            PREFETCH=pf, num_warps=CFG["bwd_warps"],
        )
    _record(f"bwd_split_c{C}_m{MID}_{h2.dtype}_dh{dh2.dtype}_g{mode}_dh{int(needs_dh)}_dw{int(needs_dw)}", ck)
    return dh2, p1, p2, nct


def _to_nhwc_2d(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """`[N, C, H, W]` -> contiguous `[N*H*W, C]` in `dt` (zero-copy when already 16B-aligned channels_last + dtype)."""
    N, C, H, W = t.shape
    if t.dtype != dt:
        t = t.to(dtype=dt)
    v = t.permute(0, 2, 3, 1)
    if not v.is_contiguous() or (v.data_ptr() % 16) != 0:
        # kernels are compiled/audited for 16B-aligned operands (vectorized, 0-spill): copy misaligned views
        v = v.clone(memory_format=torch.contiguous_format)
    return v.reshape(N * H * W, C)


def _w2d(w: torch.Tensor, rows: int, cols: int, dt: torch.dtype) -> torch.Tensor:
    wc = w.reshape(rows, cols).to(dtype=dt).contiguous()
    return wc if wc.data_ptr() % 16 == 0 else wc.clone()


def _is_strict_channels_last(t: torch.Tensor) -> bool:
    if t.ndim != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        return False
    _, c, h, w = t.shape
    return t.stride() == (c * h * w, 1, c * w, c)


def _from_2d(y2: torch.Tensor, shape: torch.Size, channels_last: bool) -> torch.Tensor:
    """`[N*H*W, C]` -> 4D `[N, C, H, W]` matching `torch.empty(shape, memory_format=...)` strides exactly."""
    N, C, H, W = shape
    if channels_last:
        y = y2.view(N, H, W, C).permute(0, 3, 1, 2)
        if C == 1 and (H * W > 1):
            ref_st = torch.empty(shape, device="meta", dtype=y2.dtype, memory_format=torch.channels_last).stride()
            if y.stride() != ref_st:
                y = y.as_strided(shape, ref_st)
        return y
    if C == 1 or (H == 1 and W == 1):
        return y2.reshape(N, C, H, W)
    return y2.view(N, H, W, C).permute(0, 3, 1, 2).contiguous()


def _validate_cnx_args(
    h: torch.Tensor,
    other: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_mode: int,
    comp_dtype_code: int,
    other_name: str,
):
    if h.ndim != 4 or other.ndim != 4 or h.shape != other.shape:
        raise ValueError(f"Expected matching 4D (N, C, H, W) h and {other_name}, got {tuple(h.shape)} and {tuple(other.shape)}")
    if w1.ndim != 4 or w2.ndim != 4 or w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1):
        raise ValueError(f"Expected 1x1 conv weights, got {tuple(w1.shape)} and {tuple(w2.shape)}")
    N, C, H, W = h.shape
    MID = w1.shape[0]
    if w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != MID:
        raise ValueError(f"Channel mismatch: C={C}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}")
    if not (other.device == h.device and w1.device == h.device and w2.device == h.device):
        raise ValueError(f"Device mismatch: h={h.device}, {other_name}={other.device}, w1={w1.device}, w2={w2.device}")
    if not (
        h.dtype in _VALID_OP_DTYPES
        and other.dtype in _VALID_OP_DTYPES
        and w1.dtype in _VALID_OP_DTYPES
        and w2.dtype in _VALID_OP_DTYPES
    ):
        raise ValueError(f"Unsupported tensor dtypes: {h.dtype}, {other.dtype}, {w1.dtype}, {w2.dtype}")
    if int(gelu_mode) not in (_GELU_EXACT, _GELU_TANH):
        raise ValueError(f"Unsupported gelu_mode={gelu_mode}")
    code = int(comp_dtype_code)
    if code not in _CODE_TO_DTYPE:
        raise ValueError(f"Unsupported comp_dtype_code={comp_dtype_code}")
    return N, C, H, W, MID, _CODE_TO_DTYPE[code]


@torch.library.custom_op("gb300_cnx103::pw_mlp_resid_fwd", mutates_args=())
def _cnx_fwd_op(
    h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    gelu_mode: int, comp_dtype_code: int, out_channels_last: bool, gen9_bwd: bool = False,
) -> torch.Tensor:
    """Upstream `convnext_pw_mlp_resid_fwd` contract: `h, x [N,C,H,W]`, `w1 [MID,C,1,1]`, `w2 [C,MID,1,1]`."""
    N_s, C_s, H_s, W_s, MID_s, dt = _validate_cnx_args(h, x, w1, w2, gelu_mode, comp_dtype_code, "x")
    N, C, H, W, MID = int(N_s), int(C_s), int(H_s), int(W_s), int(MID_s)
    fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    M = N * H * W
    if M == 0 or C == 0 or MID == 0:
        return torch.empty((N, C, H, W), device=h.device, dtype=dt, memory_format=fmt)
    h2 = _to_nhwc_2d(h, dt)
    x2 = _to_nhwc_2d(x, dt)
    w1c = _w2d(w1, MID, C, dt)
    w2c = _w2d(w2, C, MID, dt)
    if _can_triton_fwd(h2, dt, C, MID, M):
        y2 = _cnx_fwd_triton(h2, x2, w1c, w2c, int(gelu_mode), dt)
    else:
        y2 = cnx_pw_mlp_resid_fwd_torch(h2, x2, w1c, w2c, int(gelu_mode), dt)
    return _from_2d(y2.contiguous(), h.shape, bool(out_channels_last))


@_cnx_fwd_op.register_fake
def _cnx_fwd_fake(h, x, w1, w2, gelu_mode, comp_dtype_code, out_channels_last, gen9_bwd=False):
    _, _, _, _, _, dt = _validate_cnx_args(h, x, w1, w2, gelu_mode, comp_dtype_code, "x")
    fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    return torch.empty(h.shape, device=h.device, dtype=dt, memory_format=fmt)


@torch.library.custom_op("gb300_cnx103::pw_mlp_resid_bwd", mutates_args=())
def _cnx_bwd_op(
    dy: torch.Tensor, h: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
    gelu_mode: int, comp_dtype_code: int, needs_dh: bool, needs_dw1: bool, needs_dw2: bool,
    dh_channels_last: bool, w1_channels_last: bool, w2_channels_last: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream `convnext_pw_mlp_resid_bwd` contract -> `(dh, dw1, dw2)` (zero-size when not needed)."""
    N_s, C_s, H_s, W_s, MID_s, dt = _validate_cnx_args(h, dy, w1, w2, gelu_mode, comp_dtype_code, "dy")
    N, C, H, W, MID = int(N_s), int(C_s), int(H_s), int(W_s), int(MID_s)
    dev = h.device
    M = N * H * W
    dh_fmt = torch.channels_last if dh_channels_last else torch.contiguous_format
    w1_fmt = torch.channels_last if w1_channels_last else torch.contiguous_format
    w2_fmt = torch.channels_last if w2_channels_last else torch.contiguous_format
    needs_dw = bool(needs_dw1 or needs_dw2)
    if M == 0 or C == 0 or MID == 0:
        dh = torch.empty(h.shape, device=dev, dtype=h.dtype, memory_format=dh_fmt).zero_() if needs_dh else torch.empty((0,), device=dev, dtype=h.dtype)
        dw1 = torch.empty(w1.shape, device=dev, dtype=w1.dtype, memory_format=w1_fmt).zero_() if needs_dw1 else torch.empty((0,), device=dev, dtype=w1.dtype)
        dw2 = torch.empty(w2.shape, device=dev, dtype=w2.dtype, memory_format=w2_fmt).zero_() if needs_dw2 else torch.empty((0,), device=dev, dtype=w2.dtype)
        return dh, dw1, dw2
    if not (needs_dh or needs_dw):
        return (
            torch.empty((0,), device=dev, dtype=h.dtype),
            torch.empty((0,), device=dev, dtype=w1.dtype),
            torch.empty((0,), device=dev, dtype=w2.dtype),
        )
    h2 = _to_nhwc_2d(h, dt)
    dy2 = _to_nhwc_2d(dy, dt)
    w1c = _w2d(w1, MID, C, dt)
    w2c = _w2d(w2, C, MID, dt)
    if _can_triton_bwd(h2, dt, C, MID, M, h.dtype, w1.dtype, w2.dtype, bool(needs_dh), needs_dw):
        dh2, p1, p2, nct = _cnx_bwd_triton(dy2, h2, w1c, w2c, int(gelu_mode), bool(needs_dh), needs_dw, h.dtype)
        if needs_dw:
            # 1x1 conv weights have identical memory order in contiguous and channels_last: reduce straight into
            # the final (w.dtype, w-format) gradient tensors (no extra copy launches).
            w1_dt = w1.dtype if needs_dw1 else w2.dtype
            w2_dt = w2.dtype if needs_dw2 else w1.dtype
            dw1o = torch.empty(w1.shape, device=dev, dtype=w1_dt, memory_format=w1_fmt)
            dw2o = torch.empty(w2.shape, device=dev, dtype=w2_dt, memory_format=w2_fmt)
            ne = MID * C
            with torch.cuda.device(dev):
                ck = _cnx_reduce_kernel[(triton.cdiv(ne, 256), 2)](
                    p1, p2, dw1o.view(-1), dw2o.view(-1), nct, ne, BLOCK=256, RP=8, num_warps=4
                )
            _record(f"reduce_{w1_dt}_{w2_dt}", ck)
            dw1f = dw2f = None
    else:
        dhf, dw1f, dw2f = cnx_pw_mlp_resid_bwd_torch(dy2, h2, w1c, w2c, int(gelu_mode), dt)
        dh2 = dhf.to(h.dtype)
        dw1f = dw1f.to(w1.dtype)
        dw2f = dw2f.to(w2.dtype)
    if needs_dh:
        dh = _from_2d(dh2.contiguous(), h.shape, bool(dh_channels_last))
    else:
        dh = torch.empty((0,), device=dev, dtype=h.dtype)
    if needs_dw1:
        if dw1f is None:
            dw1 = dw1o
        else:
            dw1 = torch.empty(w1.shape, device=dev, dtype=w1.dtype, memory_format=w1_fmt)
            dw1.copy_(dw1f.view(MID, C, 1, 1))
    else:
        dw1 = torch.empty((0,), device=dev, dtype=w1.dtype)
    if needs_dw2:
        if dw2f is None:
            dw2 = dw2o
        else:
            dw2 = torch.empty(w2.shape, device=dev, dtype=w2.dtype, memory_format=w2_fmt)
            dw2.copy_(dw2f.view(C, MID, 1, 1))
    else:
        dw2 = torch.empty((0,), device=dev, dtype=w2.dtype)
    return dh, dw1, dw2


@_cnx_bwd_op.register_fake
def _cnx_bwd_fake(dy, h, w1, w2, gelu_mode, comp_dtype_code, needs_dh, needs_dw1, needs_dw2, dh_cl, w1_cl, w2_cl):
    _validate_cnx_args(h, dy, w1, w2, gelu_mode, comp_dtype_code, "dy")
    dh_fmt = torch.channels_last if dh_cl else torch.contiguous_format
    w1_fmt = torch.channels_last if w1_cl else torch.contiguous_format
    w2_fmt = torch.channels_last if w2_cl else torch.contiguous_format
    dh = torch.empty(h.shape, device=h.device, dtype=h.dtype, memory_format=dh_fmt) if needs_dh else torch.empty((0,), device=h.device, dtype=h.dtype)
    dw1 = torch.empty(w1.shape, device=w1.device, dtype=w1.dtype, memory_format=w1_fmt) if needs_dw1 else torch.empty((0,), device=w1.device, dtype=w1.dtype)
    dw2 = torch.empty(w2.shape, device=w2.device, dtype=w2.dtype, memory_format=w2_fmt) if needs_dw2 else torch.empty((0,), device=w2.device, dtype=w2.dtype)
    return dh, dw1, dw2


def _cnx_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    h, x, w1, w2, gelu_mode, code, _out_cl, gen9_bwd = inputs
    ctx.save_for_backward(h, w1, w2)
    ctx.gelu_mode = int(gelu_mode)
    ctx.code = int(code)
    ctx.gen9_bwd = bool(gen9_bwd)
    cl_fn = _gen9_out_channels_last if ctx.gen9_bwd else _is_strict_channels_last
    ctx.dh_cl = cl_fn(h)
    ctx.dx_cl = _is_strict_channels_last(x)
    ctx.x_dtype = x.dtype
    ctx.w1_cl = cl_fn(w1)
    ctx.w2_cl = cl_fn(w2)


def _cnx_autograd_bwd(ctx: Any, dy: torch.Tensor):
    h, w1, w2 = ctx.saved_tensors
    needs_dh, needs_dx, needs_dw1, needs_dw2 = (bool(ctx.needs_input_grad[i]) for i in range(4))
    dh = dw1 = dw2 = None
    if needs_dh or needs_dw1 or needs_dw2:
        dh, dw1, dw2 = _cnx_bwd_op(
            dy, h, w1, w2, ctx.gelu_mode, ctx.code, needs_dh, needs_dw1, needs_dw2, ctx.dh_cl, ctx.w1_cl, ctx.w2_cl
        )
    dx = None
    if needs_dx:
        if ctx.gen9_bwd:
            dx = dy if dy.dtype == ctx.x_dtype else dy.to(dtype=ctx.x_dtype)
        elif dy.dtype == ctx.x_dtype and _is_strict_channels_last(dy) == ctx.dx_cl:
            dx = dy
        else:
            dx = dy.to(dtype=ctx.x_dtype, memory_format=torch.channels_last if ctx.dx_cl else torch.contiguous_format)
    return (dh if needs_dh else None), dx, (dw1 if needs_dw1 else None), (dw2 if needs_dw2 else None), None, None, None, None


_cnx_fwd_op.register_autograd(_cnx_autograd_bwd, setup_context=_cnx_setup_ctx)

_CNX_AUTOCAST_LIB = torch.library.Library("gb300_cnx103", "IMPL")


def _cnx_fwd_ac(h, x, w1, w2, gelu_mode, code, out_cl, gen9_bwd=False):
    with torch.amp.autocast("cuda", enabled=False):
        return _cnx_fwd_op(h, x, w1, w2, gelu_mode, code, out_cl, gen9_bwd)


def _cnx_bwd_ac(dy, h, w1, w2, gelu_mode, code, needs_dh, needs_dw1, needs_dw2, dh_cl, w1_cl, w2_cl):
    with torch.amp.autocast("cuda", enabled=False):
        return _cnx_bwd_op(dy, h, w1, w2, gelu_mode, code, needs_dh, needs_dw1, needs_dw2, dh_cl, w1_cl, w2_cl)


_CNX_AUTOCAST_LIB.impl("pw_mlp_resid_fwd", _cnx_fwd_ac, "AutocastCUDA")
_CNX_AUTOCAST_LIB.impl("pw_mlp_resid_bwd", _cnx_bwd_ac, "AutocastCUDA")


# =============================================================================
# Public drop-in + module-attribute patch
# =============================================================================


def _resolve_out_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return x.dtype


def _supported(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, comp_dtype: torch.dtype) -> bool:
    if not (_HAS_TRITON and h.is_cuda):
        return False
    if not (x.device == h.device and w1.device == h.device and w2.device == h.device):
        return False
    if comp_dtype not in (torch.bfloat16, torch.float16):
        return False
    if h.ndim != 4 or x.ndim != 4 or h.shape != x.shape or w1.ndim != 4 or w2.ndim != 4:
        return False
    if not (h.dtype in _TENSOR_DTYPES and x.dtype in _TENSOR_DTYPES and w1.dtype in _TENSOR_DTYPES and w2.dtype in _TENSOR_DTYPES):
        return False
    N, C, H, W = h.shape
    MID = w1.shape[0]
    if w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1) or w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != MID:
        return False
    M = N * H * W
    return C in _SUPPORTED_C and MID in _SUPPORTED_MID and 0 <= M <= _MAX_M and (M % 16 == 0)


_IMPORT_ORIG_FUSED: Any = None
_FUSED_META: weakref.WeakKeyDictionary[Any, tuple[Any, list[bool]]] = weakref.WeakKeyDictionary()


def _unwrap_orig_fused(fn: Any) -> Any:
    seen: set[int] = set()
    while fn in _FUSED_META and id(fn) not in seen:
        seen.add(id(fn))
        fn = _FUSED_META[fn][0]
    return fn


def _run_fused_impl(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    gelu_approximate: str,
    orig_fn: Any,
    enabled: bool = True,
) -> torch.Tensor:
    if h.ndim != 4 or x.ndim != 4 or h.shape != x.shape:
        raise ValueError(f"Expected matching 4D (N, C, H, W) h and x, got {tuple(h.shape)} and {tuple(x.shape)}")
    if w1.ndim != 4 or w2.ndim != 4 or w1.shape[2:] != (1, 1) or w2.shape[2:] != (1, 1):
        raise ValueError(f"Expected 1x1 conv weights, got {tuple(w1.shape)} and {tuple(w2.shape)}")
    N, C, H, W = h.shape
    MID = w1.shape[0]
    if w1.shape[1] != C or w2.shape[0] != C or w2.shape[1] != MID:
        raise ValueError(f"Channel mismatch: C={C}, w1={tuple(w1.shape)}, w2={tuple(w2.shape)}")
    if not enabled:
        return orig_fn(h, x, w1, w2, gelu_approximate=gelu_approximate)
    comp_dtype = _resolve_out_dtype(h)
    s = str(gelu_approximate).lower().strip() if gelu_approximate is not None else "none"
    if s not in ("none", "exact", "tanh") or not _supported(h, x, w1, w2, comp_dtype):
        return orig_fn(h, x, w1, w2, gelu_approximate=gelu_approximate)
    gmode = _GELU_TANH if s == "tanh" else _GELU_EXACT
    return _cnx_fwd_op(h, x, w1, w2, gmode, _DTYPE_TO_CODE[comp_dtype], _is_strict_channels_last(h), False)


def fused_convnext_pw_mlp_resid_sm103(
    h: torch.Tensor,
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    gelu_approximate: str = "none",
) -> torch.Tensor:
    """Drop-in for upstream `fused_gn_gelu.fused_convnext_pw_mlp_resid` (stateless, always-enabled direct entrypoint)."""
    return _run_fused_impl(h, x, w1, w2, gelu_approximate, _orig_fused(), True)


def _orig_fused() -> Any:
    global _IMPORT_ORIG_FUSED
    from second_opt.vos import fused_gn_gelu as fgn

    if _IMPORT_ORIG_FUSED is None and fgn.fused_convnext_pw_mlp_resid is not fused_convnext_pw_mlp_resid_sm103:
        cand = _unwrap_orig_fused(fgn.fused_convnext_pw_mlp_resid)
        if cand is not fused_convnext_pw_mlp_resid_sm103:
            _IMPORT_ORIG_FUSED = cand
    fn = _unwrap_orig_fused(fgn.fused_convnext_pw_mlp_resid)
    return _IMPORT_ORIG_FUSED if fn is fused_convnext_pw_mlp_resid_sm103 else fn


def _make_fused_closure(orig_fn: Any):
    active = [True]

    def _wrapped(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, *, gelu_approximate: str = "none"):
        return _run_fused_impl(h, x, w1, w2, gelu_approximate, orig_fn, active[0])

    _FUSED_META[_wrapped] = (orig_fn, active)
    return _wrapped


_GEN9_MOD = "gb300_speedup_lab.loss_corr.gen9_decoder_2tap_ic2_fast"
_IMPORT_ORIG_GEN9: Any = None
_GEN9_META: weakref.WeakKeyDictionary[Any, tuple[Any, list[bool]]] = weakref.WeakKeyDictionary()


def _unwrap_orig_gen9(fn: Any) -> Any:
    seen: set[int] = set()
    while fn in _GEN9_META and id(fn) not in seen:
        seen.add(id(fn))
        fn = _GEN9_META[fn][0]
    return fn


def _gen9_out_channels_last(x: torch.Tensor) -> bool:
    """Gen 9 `_target_4d_memory_format(x) == torch.channels_last` rule (pure tensor metadata, Dynamo fullgraph-safe)."""
    if x.ndim != 4 or not x.is_contiguous(memory_format=torch.channels_last):
        return False
    if not x.is_contiguous():
        return True
    return x.stride(1) == 1 and (
        (x.shape[1] > 1 and (x.stride(2) >= x.shape[1] or x.stride(3) >= x.shape[1]))
        or (x.shape[1] == 1 and (x.shape[2] * x.shape[3] > 1))
    )


def _orig_gen9() -> Any:
    global _IMPORT_ORIG_GEN9
    g9 = sys.modules.get(_GEN9_MOD)
    if g9 is None:
        import importlib

        g9 = importlib.import_module(_GEN9_MOD)
    if _IMPORT_ORIG_GEN9 is None and g9.triton_convnext_pw_mlp_resid is not _gen9_triton_convnext_pw_mlp_resid_sm103:
        cand = _unwrap_orig_gen9(g9.triton_convnext_pw_mlp_resid)
        if cand is not _gen9_triton_convnext_pw_mlp_resid_sm103:
            _IMPORT_ORIG_GEN9 = cand
    fn = _unwrap_orig_gen9(g9.triton_convnext_pw_mlp_resid)
    return _IMPORT_ORIG_GEN9 if fn is _gen9_triton_convnext_pw_mlp_resid_sm103 else fn


def _run_gen9_impl(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, orig_fn: Any, enabled: bool = True):
    if not enabled:
        return orig_fn(h, x, w1, w2)
    ac = bool(x.is_cuda and torch.is_autocast_enabled("cuda"))
    comp_dtype = torch.get_autocast_dtype("cuda") if ac else x.dtype
    # Gen 9 only runs its quantized Triton fastpath on (C=64, MID=128); other shapes run Gen 9's FP32 fallback.
    if (
        not _supported(h, x, w1, w2, comp_dtype)
        or h.shape[1] != 64
        or w1.shape[0] != 128
        or (h.shape[0] * h.shape[2] * h.shape[3]) == 0
    ):
        return orig_fn(h, x, w1, w2)
    if ac:
        # Mirror Gen 9 `_convnext_pw_fwd_ac`: cast inputs to autocast dtype first, then derive output layout from `xc`.
        with torch.amp.autocast("cuda", enabled=False):
            hc = h.to(dtype=comp_dtype) if h.dtype != comp_dtype else h
            xc = x.to(dtype=comp_dtype) if x.dtype != comp_dtype else x
            w1c = w1.to(dtype=comp_dtype) if w1.dtype != comp_dtype else w1
            w2c = w2.to(dtype=comp_dtype) if w2.dtype != comp_dtype else w2
            return _cnx_fwd_op(hc, xc, w1c, w2c, _GELU_EXACT, _DTYPE_TO_CODE[comp_dtype], _gen9_out_channels_last(xc), True)
    if h.dtype != comp_dtype and torch.is_grad_enabled() and (h.requires_grad or w1.requires_grad or w2.requires_grad):
        # Autocast-off mixed FP32 `h` + BF16/FP16 `x` with grad: Gen 9 runs its FP32 analytical backward.
        return orig_fn(h, x, w1, w2)
    return _cnx_fwd_op(h, x, w1, w2, _GELU_EXACT, _DTYPE_TO_CODE[comp_dtype], _gen9_out_channels_last(x), True)


def _gen9_triton_convnext_pw_mlp_resid_sm103(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
    """Adapter honoring the Gen 9 `triton_convnext_pw_mlp_resid(h, x, w1, w2)` contract (stateless direct entrypoint)."""
    return _run_gen9_impl(h, x, w1, w2, _orig_gen9(), True)


def _make_gen9_closure(orig_fn: Any):
    active = [True]

    def _wrapped(h: torch.Tensor, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor):
        return _run_gen9_impl(h, x, w1, w2, orig_fn, active[0])

    _GEN9_META[_wrapped] = (orig_fn, active)
    return _wrapped


def is_patched_convnext_pw_mlp_resid_sm103(fn: Any) -> bool:
    """True iff `fn` is an active per-install wrapper created by `patch_convnext_pw_mlp_resid_sm103`."""
    if fn in _FUSED_META:
        return bool(_FUSED_META[fn][1][0])
    if fn in _GEN9_META:
        return bool(_GEN9_META[fn][1][0])
    return False


def patch_convnext_pw_mlp_resid_sm103(*, include_gen9: bool = True) -> bool:
    """Route ConvNeXt pointwise-MLP callers through the sm_103 kernels. Returns True if anything was newly patched.

    * upstream `fused_gn_gelu.fused_convnext_pw_mlp_resid` (every upstream `ConvNeXtBlock2D.forward` resolves it at
      call time), and
    * (`include_gen9`) the Gen 9 module global `triton_convnext_pw_mlp_resid` that walnut's `_g9_convnext_s2_forward`
      resolves at call time for its C=64 blocks (no edit to the Gen 9 file; any patch order works).
    Unsupported shapes/dtypes defer to the original function, bit-identically.
    """
    global _IMPORT_ORIG_FUSED, _IMPORT_ORIG_GEN9
    from second_opt.vos import fused_gn_gelu as fgn

    if _IMPORT_ORIG_FUSED is None and fgn.fused_convnext_pw_mlp_resid is not fused_convnext_pw_mlp_resid_sm103:
        cand = _unwrap_orig_fused(fgn.fused_convnext_pw_mlp_resid)
        if cand is not fused_convnext_pw_mlp_resid_sm103:
            _IMPORT_ORIG_FUSED = cand
    changed = False
    cur_fgn = fgn.fused_convnext_pw_mlp_resid
    if cur_fgn not in _FUSED_META or not _FUSED_META[cur_fgn][1][0]:
        while cur_fgn in _FUSED_META and not _FUSED_META[cur_fgn][1][0]:
            cur_fgn = _FUSED_META[cur_fgn][0]
        if cur_fgn is fused_convnext_pw_mlp_resid_sm103:
            cur_fgn = _orig_fused()
        fgn.fused_convnext_pw_mlp_resid = _make_fused_closure(cur_fgn)
        changed = True
    if include_gen9:
        g9 = sys.modules.get(_GEN9_MOD)
        if g9 is None:
            try:
                import importlib

                g9 = importlib.import_module(_GEN9_MOD)
            except Exception:  # pragma: no cover
                g9 = None
        cur = getattr(g9, "triton_convnext_pw_mlp_resid", None) if g9 is not None else None
        if cur is not None and _IMPORT_ORIG_GEN9 is None and cur is not _gen9_triton_convnext_pw_mlp_resid_sm103:
            cand = _unwrap_orig_gen9(cur)
            if cand is not _gen9_triton_convnext_pw_mlp_resid_sm103:
                _IMPORT_ORIG_GEN9 = cand
        if cur is not None and (cur not in _GEN9_META or not _GEN9_META[cur][1][0]):
            while cur in _GEN9_META and not _GEN9_META[cur][1][0]:
                cur = _GEN9_META[cur][0]
            if cur is _gen9_triton_convnext_pw_mlp_resid_sm103:
                cur = _orig_gen9()
            g9.triton_convnext_pw_mlp_resid = _make_gen9_closure(cur)  # type: ignore[union-attr]
            changed = True
    return changed


def unpatch_convnext_pw_mlp_resid_sm103() -> bool:
    from second_opt.vos import fused_gn_gelu as fgn

    changed = False
    cur_fgn = fgn.fused_convnext_pw_mlp_resid
    if cur_fgn in _FUSED_META:
        orig_fn, active = _FUSED_META[cur_fgn]
        active[0] = False
        fgn.fused_convnext_pw_mlp_resid = orig_fn
        changed = True
    for _, (_, act) in list(_FUSED_META.items()):
        if act[0]:
            act[0] = False
            changed = True

    g9 = sys.modules.get(_GEN9_MOD)
    cur_g9 = getattr(g9, "triton_convnext_pw_mlp_resid", None) if g9 is not None else None
    if g9 is not None and cur_g9 in _GEN9_META:
        orig_fn, active = _GEN9_META[cur_g9]
        active[0] = False
        g9.triton_convnext_pw_mlp_resid = orig_fn
        changed = True
    for _, (_, act) in list(_GEN9_META.items()):
        if act[0]:
            act[0] = False
            changed = True
    return changed


__all__ = [
    "CFG",
    "cnx_pw_mlp_resid_bwd_torch",
    "cnx_pw_mlp_resid_fwd_torch",
    "fused_convnext_pw_mlp_resid_sm103",
    "get_cnx_compiled_kernels",
    "is_patched_convnext_pw_mlp_resid_sm103",
    "patch_convnext_pw_mlp_resid_sm103",
    "unpatch_convnext_pw_mlp_resid_sm103",
]
