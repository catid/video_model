"""Task G11-A #3: Hyena 2D spatial long conv as a tensor-core Toeplitz GEMM (sm_103a), replacing the owned fp16
CUDA-core FFT conv (`hyena_nvsubq_sm103.nvsubq_fused_fftconv2d_btchw`).

For an H x W grid (H*W <= 1024) and a full-support kernel K_k [KH, KW] (KH <= 2H-1, KW <= 2W-1; Walnut 400M H4-K4 at
512^2: 32 x 32 grid, 63 x 63 kernel, C_k = 256 groups of GS = 8 channels), the zero-padded "fft" conv used by HyenaND is
exactly a dense linear map per channel group:

    y[r, (h, w)] = sum_{(i, j)} x[r, (i, j)] * K_k[h - i + crop_h, w - j + crop_w]   (+ shortcut[c] * x[r, (h, w)])

with r = (b, t, g) running over the GS channels of group k. So the forward is ONE grouped GEMM per group
([B*T*GS, HW] x [HW, HW]) and the backward is two more (dX = dY T, dT = dY^T X) plus a diagonal sum dT -> dK.
Operand T: on the main (3D-TMA, H*W % 64 == 0: 512^2 / 384^2 grids) path T is materialized per call as
[C_k*HW, HW] in the activation dtype (512 MiB at 32x32 / C_k=256, +512 MiB with `use_lo`; the backward also holds an
FP32 dT [C_k, HW, HW] = 1 GiB transiently) -- all freed before the call returns; the 400M A/B shows no peak-VRAM
change. The pointer fallback path instead gathers B tiles from a compact table [C_k, 2H-1, W, W].
Precision: default `use_lo=False` rounds the kernel taps to the activation dtype (BF16: y/dx rel. error 2.5e-3 vs an
FP32 torch.fft reference, ~1.14x the owned fp16 FFT's 2.2e-3; dK 3.6e-7, ~3000x better than the FFT's 1.2e-3 since dT
uses exact activations). `use_lo=True` adds a second (hi/lo split) GEMM: y/dx 1.1e-4 at ~1.5x the GEMM cost.
BF16 and FP16 activations are both supported (tables are built in the activation dtype).

All kernels: plain Triton (no proprietary deps), fixed configs, deterministic (no atomics; dK / dsc reductions are
fixed-order two-pass), SMEM <= 99 KiB.

Public API:
    g11_toeplitz_fftconv2d_btchw(z, kern_hw, shortcut, crop_h, crop_w, fft_size) -> y  (drop-in signature)
    patch_walnut_h4k4_g11_toeplitz_conv(model=None) / unpatch_walnut_h4k4_g11_toeplitz_conv(model=None)
"""
from __future__ import annotations

import threading
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

NS = "walnut_g11"
_COMPILED: dict[Any, Any] = {}


def get_g11_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED:
        _COMPILED[key] = ck


# =============================================================================
# 1. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g11_toe_table_kernel(k_ptr, hi_ptr, lo_ptr, KH, KW, crop_h, crop_w,
                              H: tl.constexpr, W: tl.constexpr, WP: tl.constexpr):
        """tab[k, dh, j, w] = K[k, dh - (H-1) + crop_h, w - j + crop_w] (0 outside the kernel), split hi/lo BF16."""
        k = tl.program_id(0)
        dh = tl.program_id(1)
        jj = tl.arange(0, WP)
        ww = tl.arange(0, WP)
        a = dh - (H - 1) + crop_h
        b = ww[None, :] - jj[:, None] + crop_w
        m = (jj[:, None] < W) & (ww[None, :] < W) & (b >= 0) & (b < KW) & (a >= 0) & (a < KH)
        v = tl.load(k_ptr + k.to(tl.int64) * KH * KW + a * KW + b, mask=m, other=0.0).to(tl.float32)
        hi = v.to(hi_ptr.dtype.element_ty)
        lo = (v - hi.to(tl.float32)).to(lo_ptr.dtype.element_ty)
        off = (k.to(tl.int64) * (2 * H - 1) + dh) * (W * W) + jj[:, None] * W + ww[None, :]
        sm = (jj[:, None] < W) & (ww[None, :] < W)
        tl.store(hi_ptr + off, hi, mask=sm)
        tl.store(lo_ptr + off, lo, mask=sm)

    @triton.jit
    def _g11_toe_gemm_kernel(a_ptr, hi_ptr, lo_ptr, sc_ptr, out_ptr, R, C, GS,
                             H: tl.constexpr, W: tl.constexpr, TRANS_T: tl.constexpr, USE_LO: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CW: tl.constexpr,
                             RALIGN: tl.constexpr):
        """out[r, n] = sum_kk a[r, kk] * T[kk, n] (+ sc[c] * a[r, n]) for one channel group (program_id(1)).

        Rows r = (bt, g) of group k live at a_ptr + bt*C*HW + (k*GS + g)*HW (BTCHW, contiguous HW).
        TRANS_T=False (forward):  T[kk=(i,j), n=(h,w)] = tab[k, h-i+H-1, j, w]
        TRANS_T=True  (dX):       T[kk=(h,w), n=(i,j)] = tab[k, h-i+H-1, j, w]   (the transpose)."""
        HW: tl.constexpr = H * W
        pid = tl.program_id(0)
        k = tl.program_id(1)
        nt_n = tl.cdiv(HW, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        rows = pm * BM + tl.arange(0, BM)
        rm = rows < R
        bt = rows // GS
        g = rows - bt * GS
        roff = bt.to(tl.int64) * C * HW + (k * GS + g).to(tl.int64) * HW
        roff = tl.multiple_of(roff, RALIGN)  # roff is a multiple of HW -> of HW's largest power-of-two divisor
        n = pn * BN + tl.arange(0, BN)
        nm = n < HW
        tab_k = k.to(tl.int64) * (2 * H - 1) * (W * W)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, HW, BK):
            kk = tl.max_contiguous(tl.multiple_of(k0 + tl.arange(0, BK), BK), BK)
            km = kk < HW
            av = tl.load(a_ptr + roff[:, None] + kk[None, :], mask=rm[:, None] & km[None, :], other=0.0)
            if TRANS_T:
                hh = kk // W
                ww = kk - hh * W
                ii = n // W
                jj = n - ii * W
                toff = (hh[:, None] - ii[None, :] + (H - 1)) * (W * W) + jj[None, :] * W + ww[:, None]
                toff = tl.max_contiguous(tl.multiple_of(toff, [CW, 1]), [CW, 1])
            else:
                ii = kk // W
                jj = kk - ii * W
                hh = n // W
                ww = n - hh * W
                toff = (hh[None, :] - ii[:, None] + (H - 1)) * (W * W) + jj[:, None] * W + ww[None, :]
                toff = tl.max_contiguous(tl.multiple_of(toff, [1, CW]), [1, CW])
            tm = km[:, None] & nm[None, :]
            th = tl.load(hi_ptr + tab_k + toff, mask=tm, other=0.0)
            acc = tl.dot(av, th, acc)
            if USE_LO:
                tlo = tl.load(lo_ptr + tab_k + toff, mask=tm, other=0.0)
                acc = tl.dot(av, tlo, acc)
        om = rm[:, None] & nm[None, :]
        c = k * GS + g
        scv = tl.load(sc_ptr + c, mask=rm, other=0.0).to(tl.float32)
        xs = tl.load(a_ptr + roff[:, None] + n[None, :], mask=om, other=0.0).to(tl.float32)
        acc = acc + xs * scv[:, None]
        tl.store(out_ptr + roff[:, None] + n[None, :], acc.to(out_ptr.dtype.element_ty), mask=om)

    @triton.jit
    def _g11_toe_dt_kernel(dy_ptr, x_ptr, dt_ptr, R, C, GS,
                           H: tl.constexpr, W: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           RALIGN: tl.constexpr):
        """dT[k, m=(h,w), n=(i,j)] = sum_r dy[r, m] * x[r, n]  (FP32 out, fixed row order -> deterministic)."""
        HW: tl.constexpr = H * W
        pid = tl.program_id(0)
        k = tl.program_id(1)
        nt_n = tl.cdiv(HW, BN)
        pm = pid // nt_n
        pn = pid % nt_n
        m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
        n = tl.max_contiguous(tl.multiple_of(pn * BN + tl.arange(0, BN), BN), BN)
        mm = m < HW
        nm = n < HW
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for r0 in range(0, R, BK):
            rows = r0 + tl.arange(0, BK)
            rk = rows < R
            bt = rows // GS
            g = rows - bt * GS
            roff = tl.multiple_of(bt.to(tl.int64) * C * HW + (k * GS + g).to(tl.int64) * HW, RALIGN)
            at = tl.load(dy_ptr + roff[None, :] + m[:, None], mask=mm[:, None] & rk[None, :], other=0.0)
            bv = tl.load(x_ptr + roff[:, None] + n[None, :], mask=rk[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(at, bv, acc)
        tl.store(dt_ptr + k.to(tl.int64) * HW * HW + m.to(tl.int64)[:, None] * HW + n[None, :], acc,
                 mask=mm[:, None] & nm[None, :])

    @triton.jit
    def _g11_toe_diag_kernel(dt_ptr, dk_ptr, KH, KW, crop_h, crop_w,
                             H: tl.constexpr, W: tl.constexpr, WP: tl.constexpr, W2P: tl.constexpr):
        """dK[k, a, b] = sum_{h-i = a-crop_h, w-j = b-crop_w} dT[k, (h,w), (i,j)]; one program per (k, a).
        Coalesced [W, W] block loads summed over h first (fixed order), then ONE in-register diagonal gather."""
        HW: tl.constexpr = H * W
        k = tl.program_id(0)
        a = tl.program_id(1)
        dh = a - crop_h  # h - i
        ww = tl.arange(0, WP)
        jj = tl.arange(0, WP)
        bm = (ww[:, None] < W) & (jj[None, :] < W)
        base = dt_ptr + k.to(tl.int64) * HW * HW
        acc = tl.zeros([WP, WP], dtype=tl.float32)
        for h in range(0, H):
            i = h - dh
            ok = (i >= 0) & (i < H)
            acc += tl.load(base + (h * W + ww[:, None]).to(tl.int64) * HW + i * W + jj[None, :], mask=bm & ok,
                           other=0.0)
        tt = tl.arange(0, W2P)  # t = w - j + (W - 1)
        jx = ww[:, None] - tt[None, :] + (W - 1)
        vm = (ww[:, None] < W) & (jx >= 0) & (jx < W) & (tt[None, :] < 2 * W - 1)
        e = tl.gather(acc, tl.where(vm, jx, 0), axis=1)
        s = tl.sum(tl.where(vm, e, 0.0), axis=0)
        b = tt - (W - 1) + crop_w
        om = (tt < 2 * W - 1) & (b >= 0) & (b < KW)
        tl.store(dk_ptr + (k.to(tl.int64) * KH + a) * KW + b, s, mask=om)

    @triton.jit
    def _g11_dsc_partial_kernel(dy_ptr, x_ptr, part_ptr, BT, C, HW, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        """part[chunk, c] = sum_{bt in chunk} sum_hw dy*x (fixed order)."""
        c = tl.program_id(0)
        ch = tl.program_id(1)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for t in range(0, ROWS):
            bt = ch * ROWS + t
            ok = bt < BT
            base = bt.to(tl.int64) * C * HW + c.to(tl.int64) * HW
            for h0 in range(0, HW, BLOCK):
                o = h0 + tl.arange(0, BLOCK)
                mk = (o < HW) & ok
                acc += tl.load(dy_ptr + base + o, mask=mk, other=0.0).to(tl.float32) * \
                    tl.load(x_ptr + base + o, mask=mk, other=0.0).to(tl.float32)
        tl.store(part_ptr + ch.to(tl.int64) * C + c, tl.sum(acc, axis=0))


if _HAS_TRITON:

    @triton.jit
    def _g11_toe_build_kernel(k_ptr, hi_ptr, lo_ptr, KH, KW, crop_h, crop_w,
                              H: tl.constexpr, W: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, LO: tl.constexpr):
        """Tt[k, kk=(i,j), n=(h,w)] = K[k, h-i+crop_h, w-j+crop_w] (0 outside), BF16 hi (+ lo residual)."""
        HW: tl.constexpr = H * W
        k = tl.program_id(1)
        pr = tl.program_id(0)
        kk = pr * BR + tl.arange(0, BR)
        ii = kk // W
        jj = kk - ii * W
        base = k.to(tl.int64) * HW * HW
        for n0 in range(0, HW, BC):
            n = n0 + tl.arange(0, BC)
            hh = n // W
            ww = n - hh * W
            a = hh[None, :] - ii[:, None] + crop_h
            b = ww[None, :] - jj[:, None] + crop_w
            inb = (kk[:, None] < HW) & (n[None, :] < HW)
            m = inb & (a >= 0) & (a < KH) & (b >= 0) & (b < KW)
            v = tl.load(k_ptr + k.to(tl.int64) * KH * KW + a * KW + b, mask=m, other=0.0).to(tl.float32)
            hi = v.to(hi_ptr.dtype.element_ty)
            off = base + kk.to(tl.int64)[:, None] * HW + n[None, :]
            tl.store(hi_ptr + off, hi, mask=inb)
            if LO:
                tl.store(lo_ptr + off, (v - hi.to(tl.float32)).to(lo_ptr.dtype.element_ty), mask=inb)


if _HAS_TRITON:

    @triton.jit
    def _g11_toe_g3_gemm_kernel(a_desc, th_desc, tl_desc, a_ptr, sc_ptr, out_ptr, BT, C,
                                GS: tl.constexpr, HW: tl.constexpr, TRANS_T: tl.constexpr, USE_LO: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Group-major variant: rows r = (bt, g) of group k = program_id(1) via a 3D TMA view [BT, C, HW] with box
        [BM // GS, GS, BK] (row-major merge == the [BM, BK] tile)."""
        pid = tl.program_id(0)
        k = tl.program_id(1)
        nt_n = HW // BN
        pm = pid // nt_n
        pn = pid % nt_n
        bt0 = pm * (BM // GS)
        n0 = pn * BN
        trow = k * HW
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, HW, BK):
            av = a_desc.load([bt0, k * GS, k0]).reshape([BM, BK])
            if TRANS_T:
                bh = th_desc.load([trow + n0, k0])
                acc = tl.dot(av, tl.trans(bh), acc)
                if USE_LO:
                    bl = tl_desc.load([trow + n0, k0])
                    acc = tl.dot(av, tl.trans(bl), acc)
            else:
                bh = th_desc.load([trow + k0, n0])
                acc = tl.dot(av, bh, acc)
                if USE_LO:
                    bl = tl_desc.load([trow + k0, n0])
                    acc = tl.dot(av, bl, acc)
        r = tl.arange(0, BM)
        bt = bt0 + r // GS
        g = r % GS
        n = n0 + tl.arange(0, BN)
        om = (bt < BT)[:, None] & (n < HW)[None, :]
        c = k * GS + g
        off = bt.to(tl.int64)[:, None] * C * HW + c.to(tl.int64)[:, None] * HW + n[None, :]
        scv = tl.load(sc_ptr + c).to(tl.float32)
        xs = tl.load(a_ptr + off, mask=om, other=0.0).to(tl.float32)
        acc = acc + xs * scv[:, None]
        tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty), mask=om)

    @triton.jit
    def _g11_toe_g3_dt_kernel(dy_desc, x_desc, dt_ptr, BT, GS: tl.constexpr, HW: tl.constexpr,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """dT via 3D TMA: K-dim rows (bt, g) of group k, box [BK // GS, GS, BM|BN] -> [BK, BM|BN] (fixed order)."""
        pid = tl.program_id(0)
        k = tl.program_id(1)
        nt_n = HW // BN
        pm = pid // nt_n
        pn = pid % nt_n
        m0 = pm * BM
        n0 = pn * BN
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for b0 in range(0, BT, BK // GS):
            at = dy_desc.load([b0, k * GS, m0]).reshape([BK, BM])
            bv = x_desc.load([b0, k * GS, n0]).reshape([BK, BN])
            acc = tl.dot(tl.trans(at), bv, acc)
        m = m0 + tl.arange(0, BM)
        n = n0 + tl.arange(0, BN)
        tl.store(dt_ptr + k.to(tl.int64) * HW * HW + m.to(tl.int64)[:, None] * HW + n[None, :], acc)


# Fixed configs (sm_103a, 0 B spills, SMEM <= 99 KiB): see module tests.
_GEMM_CFG = dict(BM=128, BN=128, BK=32, num_warps=8, num_stages=3)
_DT_CFG = dict(BM=128, BN=128, BK=64, num_warps=8, num_stages=3)
_DSC_ROWS = 16


def _contig(w: int) -> int:
    """Largest power of two dividing W (<= 32): run length of contiguous / aligned table elements along w."""
    c = 1
    while c < 32 and w % (2 * c) == 0:
        c *= 2
    return c


def _p2div(n: int) -> int:
    """Largest power of two dividing n (capped at 16)."""
    c = 1
    while c < 16 and n % (2 * c) == 0:
        c *= 2
    return c


def _np2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _supported_shape(H: int, W: int, gs: int) -> bool:
    """Audited spill-free set (0/0/0 B -O3 & RA2): the 3D-TMA path (H*W % 64 == 0, power-of-two GS <= 64) or the
    pointer path with W % 4 == 0 and H*W % 16 == 0; always W <= 32 and 16 <= H*W <= 1024. (Odd W, HW = 900 and
    W >= 128 spill on the pointer / diag kernels and are excluded -> the drop-in falls back to the FFT op.)"""
    HW = H * W
    if not (16 <= HW <= 1024 and 1 <= W <= 32 and H >= 1 and gs >= 1):
        return False
    return _tma_ok(H, W, gs) or (W % 4 == 0 and HW % 16 == 0)


def _eligible(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int,
              fft_size: int) -> bool:
    """BTCHW 16-bit (or FP32 under CUDA autocast) CUDA input, shared (Bk == 1) kernel, H*W <= 1024, and an original
    fft conv that never wraps around (then it equals the linear conv computed here exactly)."""
    if not (_HAS_TRITON and z.is_cuda and z.dim() == 5 and kern_hw.is_cuda and kern_hw.dim() == 4):
        return False
    if z.dtype not in (torch.bfloat16, torch.float16) and not (z.dtype == torch.float32
                                                                and torch.is_autocast_enabled("cuda")):
        return False
    B, T, C, H, W = (int(v) for v in z.shape)
    Bk, CK, KH, KW = (int(v) for v in kern_hw.shape)
    if Bk != 1 or CK == 0 or C % CK != 0 or B * T == 0 or not _supported_shape(H, W, C // CK):
        return False
    if shortcut.numel() not in (0, C) or not kern_hw.is_floating_point():
        return False
    n = int(fft_size)
    for crop, K_, L in ((crop_h, KH, H), (crop_w, KW, W)):
        if not (0 <= crop < K_ and crop <= n - L and K_ - 1 - crop <= n - L):
            return False
    return True


def _tables(kern_hw: torch.Tensor, H: int, W: int, crop_h: int, crop_w: int,
            dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    CK, KH, KW = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    kc = kern_hw.contiguous()
    hi = torch.empty((CK, 2 * H - 1, W, W), device=kern_hw.device, dtype=dtype)
    lo = torch.empty_like(hi)
    ck = _g11_toe_table_kernel[(CK, 2 * H - 1)](kc, hi, lo, KH, KW, int(crop_h), int(crop_w), H=H, W=W, WP=_np2(W),
                                                 num_warps=4)
    _record(("table", W, dtype), ck)
    return hi, lo


def _gemm(a: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, sc: torch.Tensor, ck_: int, trans: bool,
          use_lo: bool) -> torch.Tensor:
    B, T, C, H, W = (int(v) for v in a.shape)
    gs = C // ck_
    R = B * T * gs
    out = torch.empty_like(a)
    c = _GEMM_CFG
    grid = (triton.cdiv(R, c["BM"]) * triton.cdiv(H * W, c["BN"]), ck_)
    k = _g11_toe_gemm_kernel[grid](a, hi, lo, sc, out, R, C, gs, H=H, W=W, TRANS_T=bool(trans), USE_LO=bool(use_lo),
                                   BM=c["BM"], BN=c["BN"], BK=c["BK"], CW=_contig(W), RALIGN=_p2div(H * W),
                                   num_warps=c["num_warps"],
                                   num_stages=c["num_stages"])
    _record(("gemm", H, W, bool(trans), bool(use_lo), a.dtype), k)
    return out


# Fixed spill-free configs (GB300 sm_103a, B=8 T=16 C=2048 32x32: 0/0/0 B -O3 & RA2, SMEM <= 99 KiB):
#   hi only : BM=64,  BN=128, BK=64, nw=4, ns=3 -> 0.76 ms / GEMM, 73,808 B SMEM
#   hi + lo : BM=128, BN=64,  BK=32, nw=4, ns=4 -> 1.17 ms / GEMM, 65,664 B SMEM
# (BM=128 x BN=128 x nw=4 is ~10% faster but spills 60-88 B: excluded.)
_G3_GEMM_CFG = dict(BM=64, BN=128, BK=64, num_warps=4, num_stages=3)
_G3_GEMM_LO_CFG = dict(BM=128, BN=64, BK=32, num_warps=4, num_stages=4)
_G3_DT_CFG = dict(BK=64, num_warps=4, num_stages=3)                 # 96 KiB SMEM


def _tma_ok(H: int, W: int, gs: int) -> bool:
    """3D-TMA group-major path: HW multiple of 64 and GS a power of two dividing the 128-row tile."""
    return (H * W) % 64 == 0 and 1 <= gs <= 64 and (gs & (gs - 1)) == 0


def _bn(HW: int) -> int:
    return 128 if HW % 128 == 0 else 64


def _build_T(kern_hw: torch.Tensor, H: int, W: int, crop_h: int, crop_w: int, use_lo: bool,
             dtype: torch.dtype = torch.bfloat16):
    CK, KH, KW = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    HW = H * W
    th = torch.empty((CK * HW, HW), device=kern_hw.device, dtype=dtype)
    tlo = torch.empty_like(th) if use_lo else th
    BR, BC = 16, min(256, _np2(HW))
    k = _g11_toe_build_kernel[(triton.cdiv(HW, BR), CK)](kern_hw.contiguous(), th, tlo, KH, KW, int(crop_h),
                                                          int(crop_w), H=H, W=W, BR=BR, BC=BC, LO=bool(use_lo),
                                                          num_warps=4)
    _record(("build", H, W, bool(use_lo), dtype), k)
    return th, tlo


def _gemm_tma(a: torch.Tensor, th: torch.Tensor, tlo: torch.Tensor, sc: torch.Tensor, gs: int, trans: bool,
              use_lo: bool) -> torch.Tensor:
    B, T, C, H, W = (int(v) for v in a.shape)
    HW, BT = H * W, B * T
    c = _G3_GEMM_LO_CFG if use_lo else _G3_GEMM_CFG
    BM, BK, BN = c["BM"], c["BK"], min(c["BN"], _bn(HW))
    if BN < c["BN"]:
        BM = 128
    out = torch.empty_like(a)
    ad = TensorDescriptor.from_tensor(a.view(BT, C, HW), block_shape=[BM // gs, gs, BK])
    tb = [BN, BK] if trans else [BK, BN]
    hd = TensorDescriptor.from_tensor(th, block_shape=tb)
    ld = TensorDescriptor.from_tensor(tlo, block_shape=tb)
    grid = (triton.cdiv(BT * gs, BM) * (HW // BN), C // gs)
    k = _g11_toe_g3_gemm_kernel[grid](ad, hd, ld, a, sc, out, BT, C, GS=gs, HW=HW, TRANS_T=bool(trans),
                                      USE_LO=bool(use_lo), BM=BM, BN=BN, BK=BK, num_warps=c["num_warps"],
                                      num_stages=c["num_stages"])
    _record(("g3_gemm", HW, gs, bool(trans), bool(use_lo), a.dtype), k)
    return out


def _dt_tma(dy: torch.Tensor, x: torch.Tensor, ck_: int) -> torch.Tensor:
    B, T, C, H, W = (int(v) for v in x.shape)
    HW, BT, gs = H * W, B * T, C // ck_
    c = _G3_DT_CFG
    BMN, BK = _bn(HW), c["BK"]
    dd = TensorDescriptor.from_tensor(dy.view(BT, C, HW), block_shape=[BK // gs, gs, BMN])
    xd = TensorDescriptor.from_tensor(x.view(BT, C, HW), block_shape=[BK // gs, gs, BMN])
    dt = torch.empty((ck_, HW, HW), device=x.device, dtype=torch.float32)
    grid = ((HW // BMN) * (HW // BMN), ck_)
    k = _g11_toe_g3_dt_kernel[grid](dd, xd, dt, BT, GS=gs, HW=HW, BM=BMN, BN=BMN, BK=BK,
                                    num_warps=c["num_warps"], num_stages=c["num_stages"])
    _record(("g3_dt", HW, gs, x.dtype), k)
    return dt


def _check_supported(z: torch.Tensor, kern_hw: torch.Tensor) -> None:
    B, T, C, H, W = (int(v) for v in z.shape)
    CK = int(kern_hw.shape[1])
    if z.dtype not in (torch.bfloat16, torch.float16) or CK == 0 or C % CK or not _supported_shape(H, W, C // CK):
        raise ValueError(f"g11 Toeplitz conv: unsupported shape/dtype {tuple(z.shape)} {z.dtype} (C_k={CK}); "
                         "use the drop-in, which falls back to the FFT op")


def _fwd_impl(z, kern_hw, shortcut, crop_h, crop_w, use_lo=True):
    _check_supported(z, kern_hw)
    B, T, C, H, W = (int(v) for v in z.shape)
    CK = int(kern_hw.shape[1])
    z = z.contiguous()
    sc = shortcut.float().contiguous() if shortcut.numel() else torch.zeros(C, device=z.device, dtype=torch.float32)
    if _tma_ok(H, W, C // CK):
        th, tlo = _build_T(kern_hw, H, W, crop_h, crop_w, use_lo, z.dtype)
        return _gemm_tma(z, th, tlo, sc, C // CK, False, use_lo)
    hi, lo = _tables(kern_hw, H, W, crop_h, crop_w, z.dtype)
    return _gemm(z, hi, lo, sc, CK, False, use_lo)


def _bwd_impl(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo=True):
    _check_supported(z, kern_hw)
    B, T, C, H, W = (int(v) for v in z.shape)
    CK, KH, KW = int(kern_hw.shape[1]), int(kern_hw.shape[2]), int(kern_hw.shape[3])
    z = z.contiguous()
    dy = dy.to(z.dtype).contiguous()
    has_sc = shortcut.numel() > 0
    sc = shortcut.float().contiguous() if has_sc else torch.zeros(C, device=z.device, dtype=torch.float32)
    gs = C // CK
    HW = H * W
    if _tma_ok(H, W, gs):
        th, tlo = _build_T(kern_hw, H, W, crop_h, crop_w, use_lo, z.dtype)
        dx = _gemm_tma(dy, th, tlo, sc, gs, True, use_lo)
        del th, tlo
        dt = _dt_tma(dy, z, CK)
    else:
        hi, lo = _tables(kern_hw, H, W, crop_h, crop_w, z.dtype)
        dx = _gemm(dy, hi, lo, sc, CK, True, use_lo)
        R = B * T * gs
        dt = torch.empty((CK, HW, HW), device=z.device, dtype=torch.float32)
        c = _DT_CFG
        grid = (triton.cdiv(HW, c["BM"]) * triton.cdiv(HW, c["BN"]), CK)
        k = _g11_toe_dt_kernel[grid](dy, z, dt, R, C, gs, H=H, W=W, BM=c["BM"], BN=c["BN"], BK=c["BK"],
                                     RALIGN=_p2div(HW), num_warps=c["num_warps"], num_stages=c["num_stages"])
        _record(("dt", H, W, z.dtype), k)
    dk = torch.zeros((1, CK, KH, KW), device=z.device, dtype=torch.float32)
    k = _g11_toe_diag_kernel[(CK, KH)](dt, dk, KH, KW, int(crop_h), int(crop_w), H=H, W=W, WP=_np2(W),
                                        W2P=_np2(2 * W - 1), num_warps=4)
    _record(("diag", H, W), k)
    del dt
    if has_sc:
        n_ch = triton.cdiv(B * T, _DSC_ROWS)
        part = torch.empty((n_ch, C), device=z.device, dtype=torch.float32)
        k = _g11_dsc_partial_kernel[(C, n_ch)](dy, z, part, B * T, C, HW, ROWS=_DSC_ROWS, BLOCK=min(1024, _np2(HW)),
                                               num_warps=4)
        _record(("dsc", HW), k)
        dsc = part.sum(0).to(shortcut.dtype)
    else:
        dsc = torch.empty((0,), device=z.device, dtype=shortcut.dtype)
    return dx, dk.to(kern_hw.dtype), dsc


# =============================================================================
# 2. Custom ops (exact fakes, explicit autocast contract) + autograd
# =============================================================================


@torch.library.custom_op(f"{NS}::toeplitz_conv2d_fwd_v1", mutates_args=())
def g11_toeplitz_conv2d_fwd(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int,
                            crop_w: int, use_lo: bool) -> torch.Tensor:
    return _fwd_impl(z, kern_hw, shortcut, crop_h, crop_w, use_lo)


@g11_toeplitz_conv2d_fwd.register_fake
def _(z, kern_hw, shortcut, crop_h, crop_w, use_lo):
    return torch.empty_like(z, memory_format=torch.contiguous_format)


@torch.library.custom_op(f"{NS}::toeplitz_conv2d_bwd_v1", mutates_args=())
def g11_toeplitz_conv2d_bwd(z: torch.Tensor, dy: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor,
                            crop_h: int, crop_w: int, use_lo: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _bwd_impl(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo)


@g11_toeplitz_conv2d_bwd.register_fake
def _(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo):
    return (torch.empty_like(z, memory_format=torch.contiguous_format),
            kern_hw.new_empty(kern_hw.shape), shortcut.new_empty(shortcut.shape))


def _setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    z, kern_hw, shortcut, crop_h, crop_w, use_lo = inputs
    ctx.save_for_backward(z, kern_hw, shortcut)
    ctx.meta = (int(crop_h), int(crop_w), bool(use_lo))


def _backward(ctx: Any, dy: torch.Tensor | None):
    if dy is None:
        return None, None, None, None, None, None
    z, kern_hw, shortcut = ctx.saved_tensors
    crop_h, crop_w, use_lo = ctx.meta
    dx, dk, dsc = g11_toeplitz_conv2d_bwd(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo)
    return (dx if ctx.needs_input_grad[0] else None, dk if ctx.needs_input_grad[1] else None,
            (dsc if (ctx.needs_input_grad[2] and shortcut.numel()) else None), None, None, None)


g11_toeplitz_conv2d_fwd.register_autograd(_backward, setup_context=_setup_ctx)

_AC_LIB = torch.library.Library(NS, "IMPL")


def _fwd_ac(z, kern_hw, shortcut, crop_h, crop_w, use_lo):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        zz = z.to(dt) if z.dtype in (torch.float32, torch.float16, torch.bfloat16) and z.dtype != dt else z
        return g11_toeplitz_conv2d_fwd(zz, kern_hw, shortcut, crop_h, crop_w, use_lo)


def _bwd_ac(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo):
    with torch.amp.autocast("cuda", enabled=False):
        return g11_toeplitz_conv2d_bwd(z, dy, kern_hw, shortcut, crop_h, crop_w, use_lo)


_AC_LIB.impl("toeplitz_conv2d_fwd_v1", _fwd_ac, "AutocastCUDA")
_AC_LIB.impl("toeplitz_conv2d_bwd_v1", _bwd_ac, "AutocastCUDA")

# =============================================================================
# 3. Drop-in + reversible process-wide patcher
# =============================================================================

_STATE: dict[str, Any] = {"refs": 0, "orig": None, "use_lo": False, "buried": False}
_LOCK = threading.Lock()
G11_STATS = {"toeplitz": 0, "fallback": 0}


def _upstream_conv():
    from second_opt.vos.sm103_speedups.hyena_nvsubq_sm103 import nvsubq_fused_fftconv2d_btchw

    return nvsubq_fused_fftconv2d_btchw


def g11_toeplitz_fftconv2d_btchw(z: torch.Tensor, kern_hw: torch.Tensor, shortcut: torch.Tensor, crop_h: int,
                                 crop_w: int, fft_size: int) -> torch.Tensor:
    """Drop-in for `nvsubq_fused_fftconv2d_btchw` (same signature and semantics; ineligible calls fall through).
    After an unpatch that left it inside a later wrapper's chain ("buried"), it is a pure pass-through until re-patched."""
    passthrough = _STATE["buried"] and _STATE["refs"] == 0
    if (not passthrough) and _eligible(z, kern_hw, shortcut, int(crop_h), int(crop_w), int(fft_size)):
        G11_STATS["toeplitz"] += 1
        return g11_toeplitz_conv2d_fwd(z, kern_hw, shortcut, int(crop_h), int(crop_w), bool(_STATE["use_lo"]))
    G11_STATS["fallback"] += 1
    orig = _STATE["orig"] or _upstream_conv()
    return orig(z, kern_hw, shortcut, crop_h, crop_w, fft_size)


def patch_walnut_h4k4_g11_toeplitz_conv(model: Any = None, *, use_lo: bool = False) -> dict[str, Any]:
    """Swap `second_opt.vos.hyena_nd.nvsubq_fused_fftconv2d_btchw` (the only HyenaND / G1 call site) process-wide.
    Refcounted and reversible; buried-safe (if another wrapper was installed on top of ours, unpatch leaves our
    function in its chain as a pass-through and re-patch re-activates it in place instead of re-wrapping)."""
    from second_opt.vos import hyena_nd as hnd

    with _LOCK:
        if _STATE["refs"] == 0:
            cur = hnd.nvsubq_fused_fftconv2d_btchw
            if cur is not g11_toeplitz_fftconv2d_btchw and _STATE["orig"] is None:
                _STATE["orig"] = cur
                hnd.nvsubq_fused_fftconv2d_btchw = g11_toeplitz_fftconv2d_btchw
            elif cur is not g11_toeplitz_fftconv2d_btchw:
                pass  # buried: our function is still inside `cur`'s chain -> re-activate in place
            elif _STATE["orig"] is None:
                _STATE["orig"] = _upstream_conv()
            _STATE["use_lo"] = bool(use_lo)
            _STATE["buried"] = False
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "use_lo": _STATE["use_lo"]}


def unpatch_walnut_h4k4_g11_toeplitz_conv(model: Any = None) -> int:
    from second_opt.vos import hyena_nd as hnd

    with _LOCK:
        if _STATE["refs"] == 0:
            return 0
        _STATE["refs"] -= 1
        if _STATE["refs"] == 0:
            if hnd.nvsubq_fused_fftconv2d_btchw is g11_toeplitz_fftconv2d_btchw:
                hnd.nvsubq_fused_fftconv2d_btchw = _STATE["orig"] or _upstream_conv()
                _STATE["orig"] = None
            else:  # buried: keep the `orig` record; the drop-in is a pass-through until re-patched
                _STATE["buried"] = True
        return _STATE["refs"]


__all__ = [
    "G11_STATS",
    "g11_toeplitz_conv2d_bwd",
    "g11_toeplitz_conv2d_fwd",
    "g11_toeplitz_fftconv2d_btchw",
    "get_g11_compiled_kernels",
    "patch_walnut_h4k4_g11_toeplitz_conv",
    "unpatch_walnut_h4k4_g11_toeplitz_conv",
]
