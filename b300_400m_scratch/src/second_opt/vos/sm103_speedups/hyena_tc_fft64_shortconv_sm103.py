"""Walnut CUPTI Priority 3 (P3a'): HyenaND3D 2D spatial FFT-conv as a direct, frame-batched Toeplitz tensor-core GEMM.

Upstream (bb0530a / b6a1e0c) runs the 512^2 SlimB Hyena spatial long conv (`32x32` grid, `32x32` kernel, crop 31)
through the 64x64 Nyquist-split DFT kernels `_fftconv2d_64_s32_{fused_fwd,dx_ds}` (+ `dK_hat` from cached spectra):
one CTA per frame issuing 12 tiny legacy `mma.sync` TF32 dots (255 regs + ~1 KB spills at `num_warps=2`), plus a
~0.5 GiB/block X/G spectrum cache for backward.

Here the conv is computed DIRECTLY: all `B*gs*T` frames of a kernel group share the same (block-)Toeplitz operator
`M_ck[(h,w),(h',w')] = k_ck[h+ch-h', w+cw-w']`, so each group is ONE dense GEMM (M = H*W, N = frames, K = H*W) whose
A tiles are generated on-chip from the `KH x KW` taps (no HBM operator, dead h-tiles skipped):

* fwd  `y  = M x + s*x`                       (`_toep_conv2d_fwd_kernel`, TRANS=False)
* bwd  `dx = M^T dy + s*dy`, `ds_part`        (same kernel, TRANS=True, COMPUTE_DS)
* bwd  `Q[dh,w',w] = sum_{f,h} x[h+ch-dh,w'] dy[h,w]` -> `dk` = deterministic Toeplitz-diagonal sums of Q
       (`_toep_conv2d_dk_v2_kernel`: native 16-bit `tcgen05` MMA for BF16/FP16 inputs, `tf32x3` for FP32, dead-h skip)

FP64-checked accuracy is equal or better than upstream (dk ~200x better: no spectral round-trip). Zero atomics ->
bitwise deterministic. Nothing beyond inputs `(x, k, shortcut)` is saved for backward (eliminates the spectrum cache).
`patch_hyena_toeplitz_fftconv()` routes upstream's training-path `hyena_nd._hyena_fftconv2d_v1_fwd_op` (and any loaded
lab shim holding a by-value import) on alias-free non-FiLM `W in {16, 32}, H <= 32` shapes to
`gb300_hyena_tc::toep_conv2d_fwd`; every other shape and the eval spectra cache stay on upstream.
Zero edits to `b300_400m_scratch/`.
"""
from __future__ import annotations

import sys
from typing import Any

import torch
import triton
import triton.language as tl

_MAX_TOTAL_FRAMES = 1 << 30
_MAX_GRID_Y = 65535
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_LAB_V1_HOLDER_MODULES: tuple[str, ...] = (
    "gb300_speedup_lab.loss_corr.corr_hyena_fast",
    "gb300_speedup_lab.loss_corr.hyena_q3_wave7",
    "gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock",
    "gb300_speedup_lab.fp8_trunk.fused_rmsnorm_qkv_mxfp8",
)


def _contig16(t: torch.Tensor) -> torch.Tensor:
    """Contiguous tensor with 16-byte-aligned data_ptr (guarantees `tt.divisibility=16` -> 0 spills on sm_103a)."""
    tc = t.contiguous()
    if tc.is_cuda and (tc.data_ptr() & 15) != 0:
        return tc.clone(memory_format=torch.contiguous_format)
    return tc


@triton.jit(do_not_specialize=("C", "T", "F_per_g", "GT", "NF_TOT"))
def _toep_conv2d_fwd_kernel(
    x_ptr,                          # [B*C*T, S] (S = H*W) contiguous, 16B-aligned
    k_ptr,                          # [C_k, KH, KW] FP32 spatial kernel
    shortcut_ptr,                   # [C]
    out_ptr,                        # [B*C*T, S]
    aux_ptr,                        # [B*C*T, S]  (bwd: x, for ds_part)  | unused when not COMPUTE_DS
    ds_part_ptr,                    # [n_m_tiles, B*C*T] FP32 (bwd when COMPUTE_DS)
    C, T, F_per_g, GT, NF_TOT,      # F_per_g = B*gs*T frames per group, GT = gs*T, NF_TOT = B*C*T
    H: tl.constexpr, W: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    CROP_H: tl.constexpr, CROP_W: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TRANS: tl.constexpr,            # False: y = M x (fwd) | True: dx = M^T dy (bwd)
    COMPUTE_DS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    PREC: tl.constexpr,
):
    S: tl.constexpr = H * W
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    ck = tl.program_id(2).to(tl.int64)
    C64 = tl.full((), C, tl.int64)
    T64 = tl.full((), T, tl.int64)

    m_o = pid_m * BM + tl.arange(0, BM)                     # output spatial index
    n_o = pid_n * BN + tl.arange(0, BN)                     # frame index within group
    n_ok = n_o < F_per_g
    b_n = (n_o // GT).to(tl.int64)
    r_n = (n_o % GT).to(tl.int64)
    frame = b_n * C64 * T64 + ck * GROUP_SIZE * T64 + r_n   # global frame row
    h_m = m_o // W
    w_m = m_o % W
    m_ok = m_o < S

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    k_base = ck * (KH * KW)
    h_lo = (pid_m * BM) // W
    for k0 in range(0, S, BK):
        hp_hi = (k0 + BK - 1) // W
        hp_lo = k0 // W
        h_hi = (pid_m * BM + BM - 1) // W
        if TRANS:
            live = (hp_hi + CROP_H - h_lo >= 0) & (hp_lo + CROP_H - h_hi < KH)
        else:
            live = (h_hi + CROP_H - hp_lo >= 0) & (h_lo + CROP_H - hp_hi < KH)
        if live:
            kk = k0 + tl.arange(0, BK)
            hp = kk // W
            wp = kk % W
            if TRANS:
                dh = hp[None, :] + CROP_H - h_m[:, None]
                dw = wp[None, :] + CROP_W - w_m[:, None]
            else:
                dh = h_m[:, None] + CROP_H - hp[None, :]
                dw = w_m[:, None] + CROP_W - wp[None, :]
            a_ok = (dh >= 0) & (dh < KH) & (dw >= 0) & (dw < KW) & m_ok[:, None] & (kk < S)[None, :]
            a = tl.load(k_ptr + k_base + dh * KW + dw, mask=a_ok, other=0.0)            # [BM, BK] FP32
            b = tl.load(x_ptr + frame[None, :] * S + kk[:, None], mask=n_ok[None, :] & (kk < S)[:, None], other=0.0)
            acc = tl.dot(a, b.to(tl.float32), acc, input_precision=PREC)
    c_n = (frame // T64) % C64
    s_c = tl.load(shortcut_ptr + c_n, mask=n_ok, other=0.0).to(tl.float32)
    o_off = frame[None, :] * S + m_o[:, None]
    o_m = m_ok[:, None] & n_ok[None, :]
    x_res = tl.load(x_ptr + o_off, mask=o_m, other=0.0).to(tl.float32)
    tl.store(out_ptr + o_off, (acc + s_c[None, :] * x_res).to(out_ptr.dtype.element_ty), mask=o_m)
    if COMPUTE_DS:
        xa = tl.load(aux_ptr + o_off, mask=o_m, other=0.0).to(tl.float32)
        tl.store(ds_part_ptr + pid_m.to(tl.int64) * NF_TOT + frame, tl.sum(x_res * xa, axis=0), mask=n_ok)


@triton.jit(do_not_specialize=("C", "T", "F_per_g", "GT", "F_PER_SPLIT"))
def _toep_conv2d_dk_v2_kernel(
    x_ptr, dy_ptr,                  # [B*C*T, S], 16B-aligned
    q_ptr,                          # [N_SPLIT, C_k, KH, W, W] FP32 partials
    C, T, F_per_g, GT, F_PER_SPLIT,
    H: tl.constexpr, W: tl.constexpr, KH: tl.constexpr,
    CROP_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DHB: tl.constexpr,              # dh values per program (M = DHB * W)
    BH: tl.constexpr, BF: tl.constexpr,   # K step = BH rows x BF frames, K ordered (h, f) so dead h-chunks are skipped
    NATIVE_16: tl.constexpr,        # True for BF16/FP16 inputs -> native tcgen05 16-bit MMA into FP32
    PREC: tl.constexpr,
):
    S: tl.constexpr = H * W
    BK: tl.constexpr = BH * BF
    BMQ: tl.constexpr = DHB * W
    pid_d = tl.program_id(0)
    ck = tl.program_id(1).to(tl.int64)
    pid_s = tl.program_id(2)
    C64 = tl.full((), C, tl.int64)
    T64 = tl.full((), T, tl.int64)
    d0 = pid_d * DHB
    m_o = tl.arange(0, BMQ)
    dh = d0 + m_o // W
    wq = m_o % W
    w_o = tl.arange(0, W)
    kk = tl.arange(0, BK)
    h_l = kk // BF
    f_l = kk % BF
    f_lo = pid_s * F_PER_SPLIT
    f_hi = tl.minimum(f_lo + F_PER_SPLIT, F_per_g)
    h_start = tl.maximum(d0 - CROP_H, 0)
    h_end = tl.minimum(d0 + DHB - 1 - CROP_H + H, H)
    acc = tl.zeros((BMQ, W), dtype=tl.float32)
    for h0 in range((h_start // BH) * BH, h_end, BH):
        h = h0 + h_l
        h_ok = h < H
        for f0 in range(f_lo, f_hi, BF):
            n = f0 + f_l
            n_ok = (n < f_hi) & h_ok
            frame = (n // GT).to(tl.int64) * C64 * T64 + ck * GROUP_SIZE * T64 + (n % GT).to(tl.int64)
            hx = h[None, :] + CROP_H - dh[:, None]
            a_ok = (hx >= 0) & (hx < H) & n_ok[None, :] & (dh < KH)[:, None]
            a = tl.load(x_ptr + frame[None, :] * S + hx * W + wq[:, None], mask=a_ok, other=0.0)
            b = tl.load(dy_ptr + frame[:, None] * S + h[:, None] * W + w_o[None, :], mask=n_ok[:, None], other=0.0)
            if NATIVE_16:
                acc = tl.dot(a, b, acc)
            else:
                acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision=PREC)
    q_off = (((pid_s.to(tl.int64) * tl.num_programs(1) + ck) * KH + dh[:, None]) * W + wq[:, None]) * W + w_o[None, :]
    tl.store(q_ptr + q_off, acc, mask=(dh < KH)[:, None])


@triton.jit(do_not_specialize=("T",))
def _toep_dsc_only_kernel(
    x_ptr, dy_ptr, ds_bc_ptr,       # x, dy: [B*C*T, S] 16B-aligned; ds_bc: [B*C] FP32
    T,
    S: tl.constexpr, BS: tl.constexpr,
):
    bc = tl.program_id(0).to(tl.int64)
    T64 = tl.full((), T, tl.int64)
    acc = tl.zeros((BS,), dtype=tl.float32)
    for t in range(0, T):
        base = (bc * T64 + t) * S
        for s0 in range(0, S, BS):
            so = s0 + tl.arange(0, BS)
            m = so < S
            xv = tl.load(x_ptr + base + so, mask=m, other=0.0).to(tl.float32)
            dyv = tl.load(dy_ptr + base + so, mask=m, other=0.0).to(tl.float32)
            acc += xv * dyv
    tl.store(ds_bc_ptr + bc, tl.sum(acc, axis=0))


def _toep_q_to_dk(q: torch.Tensor, KW: int, crop_w: int) -> torch.Tensor:
    """dk[ck, dh, dw] = sum_{w'} Q[ck, dh, w', w' + dw - crop_w]  (deterministic; `where` avoids Inf*0 -> NaN)."""
    C_k, KH, W, _ = q.shape
    dw = torch.arange(KW, device=q.device)
    wp = torch.arange(W, device=q.device)
    w_idx = wp[:, None] + dw[None, :] - int(crop_w)                         # [W(w'), KW]
    valid = (w_idx >= 0) & (w_idx < W)
    g = torch.gather(q, 3, w_idx.clamp(0, W - 1).view(1, 1, W, KW).expand(C_k, KH, W, KW))
    return torch.where(valid.view(1, 1, W, KW), g, 0.0).sum(dim=2)          # [C_k, KH, KW]


def _validate_toep_args(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    dy: torch.Tensor | None = None,
) -> tuple[int, int, int, int, int, int, int, int]:
    if x.ndim != 5 or k.ndim != 4 or shortcut.ndim != 1:
        raise ValueError(f"Expected 5D x, 4D k, 1D shortcut; got {x.ndim}D, {k.ndim}D, {shortcut.ndim}D")
    if not (x.is_cuda and k.is_cuda and shortcut.is_cuda):
        raise ValueError("Toeplitz conv2d requires CUDA tensors")
    if x.device != k.device or x.device != shortcut.device:
        raise ValueError(f"Device mismatch: x={x.device}, k={k.device}, shortcut={shortcut.device}")
    if x.dtype not in _SUPPORTED_DTYPES or k.dtype not in _SUPPORTED_DTYPES or shortcut.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"Unsupported dtypes x={x.dtype}, k={k.dtype}, shortcut={shortcut.dtype}; expected bf16, fp16, or fp32"
        )
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    if B < 0 or C < 0 or T < 0 or Bk != 1 or not (0 < C_k < 65536) or C % C_k != 0:
        raise ValueError(f"Invalid channel/group shapes: x={tuple(x.shape)}, k={tuple(k.shape)}")
    if shortcut.shape[0] != C:
        raise ValueError(f"shortcut shape {tuple(shortcut.shape)} does not match C={C}")
    if W not in (16, 32) or not (1 <= H <= 32) or not (1 <= KH <= 64) or not (1 <= KW <= 64):
        raise ValueError(f"Unsupported spatial/kernel dims: H={H}, W={W}, KH={KH}, KW={KW}")
    ch, cw = int(crop_h), int(crop_w)
    if not (0 <= ch < 64 and 0 <= cw < 64):
        raise ValueError(f"crop_h={ch}, crop_w={cw} must be in [0, 64)")
    if B * C * T > _MAX_TOTAL_FRAMES or (C // C_k) * T > _MAX_GRID_Y * 64:
        raise ValueError(f"Frame count exceeds kernel grid limits: x={tuple(x.shape)}, C_k={C_k}")
    if dy is not None:
        if (not dy.is_cuda or dy.device != x.device or dy.ndim != 5
                or dy.shape != x.shape or dy.dtype != x.dtype):
            raise ValueError(
                f"dy mismatch: expected {tuple(x.shape)} {x.dtype} on {x.device}, "
                f"got {tuple(dy.shape)} {dy.dtype} on {dy.device}"
            )
    return int(B), int(C), int(T), int(H), int(W), int(C_k), int(KH), int(KW)


def _toep_alias_free_upstream(H: int, W: int, KH: int, KW: int, crop_h: int, crop_w: int) -> bool:
    """True iff upstream `_hyena_fftconv2d_v1_fwd_op` at (H, W, KH, KW, crop_h, crop_w) equals exact linear conv."""
    ch, cw = int(crop_h), int(crop_w)
    if ch < 0 or cw < 0:
        return False
    fh, fw = 2 * H, 2 * W
    if fh <= 64 and fw <= 64 and (fh > 32 or fw > 32):
        return (
            1 <= KH <= 64 and 1 <= KW <= 64
            and (H + KH - 1 - 64) < ch and (W + KW - 1 - 64) < cw
            and (ch + H - 1) < 64 and (cw + W - 1) < 64
        )
    if fh <= 32 and fw <= 32:
        return (
            1 <= KH <= fh and 1 <= KW <= fw
            and (H + KH - 1 - fh) < ch and (W + KW - 1 - fw) < cw
            and (ch + H) <= fh and (cw + W) <= fw
        )
    return False


def toep_conv2d_fwd(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int, *,
    BM: int | None = None, BN: int | None = None, BK: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None,
    prec: str | None = None,
) -> torch.Tensor:
    """Low-level non-autograd launcher (`toeplitz_conv2d` wraps the differentiable custom op)."""
    B, C, T, H, W, C_k, KH, KW = _validate_toep_args(x, k, shortcut, crop_h, crop_w)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if B == 0 or C == 0 or T == 0:
        return out
    fcfg = _toep_fwd_cfg(x)
    BM = fcfg["BM"] if BM is None else int(BM)
    BN = fcfg["BN"] if BN is None else int(BN)
    BK = fcfg["BK"] if BK is None else int(BK)
    num_warps = fcfg["num_warps"] if num_warps is None else int(num_warps)
    num_stages = fcfg["num_stages"] if num_stages is None else int(num_stages)
    gs = C // C_k
    S = H * W
    xc = _contig16(x)
    kf = _contig16(k.contiguous().float()).view(C_k, KH, KW)
    sc = _contig16(shortcut.contiguous().float())
    gt = gs * T
    if prec is None:
        prec = "tf32" if x.dtype in (torch.bfloat16, torch.float16) else "tf32x3"
    if gt > _MAX_GRID_Y * BN:
        raise ValueError(f"(C//C_k)*T={gt} exceeds gridDim.y limit {_MAX_GRID_Y} * BN={BN}")
    b_step = max(1, (_MAX_GRID_Y * BN) // max(1, gt))
    n_m = triton.cdiv(S, BM)
    with torch.cuda.device(x.device):
        for b0 in range(0, B, b_step):
            bs = min(b_step, B - b0)
            f_sub = bs * gt
            nf_sub = bs * C * T
            _toep_conv2d_fwd_kernel[(n_m, triton.cdiv(f_sub, BN), C_k)](
                xc[b0:b0 + bs].view(nf_sub, S), kf, sc, out[b0:b0 + bs].view(nf_sub, S),
                out, out, C, T, f_sub, gt, nf_sub,
                H=H, W=W, KH=KH, KW=KW, CROP_H=int(crop_h), CROP_W=int(crop_w), GROUP_SIZE=gs,
                TRANS=False, COMPUTE_DS=False,
                BM=BM, BN=BN, BK=BK, PREC=prec, num_warps=num_warps, num_stages=num_stages,
            )
    return out


def toep_conv2d_bwd(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, dy: torch.Tensor, crop_h: int, crop_w: int, *,
    need_dx: bool = True, need_dk: bool = True, need_dsc: bool = True,
    BM: int | None = None, BN: int | None = None, BK: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None,
    DHB: int | None = None, dk_warps: int | None = None, dk_stages: int | None = None,
    dk_split: int | None = None, dk_bh: int | None = None, dk_bf: int | None = None, dk_maxnreg: int | None = None,
    prec: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-level `(dx, dk, dshortcut)` launcher; skips unneeded kernels/buffers per `need_{dx,dk,dsc}`."""
    B, C, T, H, W, C_k, KH, KW = _validate_toep_args(x, k, shortcut, crop_h, crop_w, dy=dy)
    dx = torch.empty(x.shape if need_dx else (0,), dtype=x.dtype, device=x.device)
    dk = torch.empty(k.shape if need_dk else (0,), dtype=k.dtype, device=k.device)
    dsc = torch.empty(shortcut.shape if need_dsc else (0,), dtype=shortcut.dtype, device=shortcut.device)
    if B == 0 or C == 0 or T == 0:
        if need_dk:
            dk.zero_()
        if need_dsc:
            dsc.zero_()
        return dx, dk, dsc
    bcfg = _toep_bwd_cfg(x, k)
    BM = bcfg["BM"] if BM is None else int(BM)
    BN = bcfg["BN"] if BN is None else int(BN)
    BK = bcfg["BK"] if BK is None else int(BK)
    num_warps = bcfg["num_warps"] if num_warps is None else int(num_warps)
    num_stages = bcfg["num_stages"] if num_stages is None else int(num_stages)
    DHB = bcfg["DHB"] if DHB is None else int(DHB)
    dk_warps = bcfg["dk_warps"] if dk_warps is None else int(dk_warps)
    dk_stages = bcfg["dk_stages"] if dk_stages is None else int(dk_stages)
    dk_split = bcfg["dk_split"] if dk_split is None else int(dk_split)
    dk_bh = bcfg["dk_bh"] if dk_bh is None else int(dk_bh)
    dk_bf = bcfg["dk_bf"] if dk_bf is None else int(dk_bf)
    dk_maxnreg = bcfg["dk_maxnreg"] if dk_maxnreg is None else int(dk_maxnreg)
    gs = C // C_k
    S = H * W
    NF = B * C * T
    F_per_g = B * gs * T
    is_16 = x.dtype in (torch.bfloat16, torch.float16)
    if prec is None:
        prec = "tf32" if is_16 else "tf32x3"
    xc = _contig16(x) if need_dsc or need_dk else x
    dyc = _contig16(dy) if need_dx or need_dsc or need_dk else dy
    with torch.cuda.device(x.device):
        if need_dx:
            gt = gs * T
            if gt > _MAX_GRID_Y * BN:
                raise ValueError(f"(C//C_k)*T={gt} exceeds gridDim.y limit {_MAX_GRID_Y} * BN={BN}")
            b_step = max(1, (_MAX_GRID_Y * BN) // max(1, gt))
            n_m = triton.cdiv(S, BM)
            kf = _contig16(k.contiguous().float()).view(C_k, KH, KW)
            sc = _contig16(shortcut.contiguous().float())
            if need_dsc and b_step < B:
                dsc_acc = torch.zeros(C, device=x.device, dtype=torch.float32)
            for b0 in range(0, B, b_step):
                bs = min(b_step, B - b0)
                f_sub = bs * gt
                nf_sub = bs * C * T
                ds_part = torch.empty((n_m, nf_sub), device=x.device, dtype=torch.float32) if need_dsc else dx
                _toep_conv2d_fwd_kernel[(n_m, triton.cdiv(f_sub, BN), C_k)](
                    dyc[b0:b0 + bs].view(nf_sub, S), kf, sc, dx[b0:b0 + bs].view(nf_sub, S),
                    xc[b0:b0 + bs].view(nf_sub, S) if need_dsc else dx, ds_part,
                    C, T, f_sub, gt, nf_sub,
                    H=H, W=W, KH=KH, KW=KW, CROP_H=int(crop_h), CROP_W=int(crop_w), GROUP_SIZE=gs,
                    TRANS=True, COMPUTE_DS=bool(need_dsc),
                    BM=BM, BN=BN, BK=BK, PREC=prec, num_warps=num_warps, num_stages=num_stages,
                )
                if need_dsc:
                    chunk_ds = ds_part.sum(dim=0).view(bs, C, T).sum(dim=(0, 2))
                    if b_step < B:
                        dsc_acc.add_(chunk_ds)
                    else:
                        dsc.copy_(chunk_ds.to(shortcut.dtype))
            if need_dsc and b_step < B:
                dsc.copy_(dsc_acc.to(shortcut.dtype))
        elif need_dsc:
            ds_bc = torch.empty((B, C), device=x.device, dtype=torch.float32)
            _toep_dsc_only_kernel[(B * C,)](
                xc.view(NF, S), dyc.view(NF, S), ds_bc, T, S=S, BS=min(256, triton.next_power_of_2(S)), num_warps=4,
            )
            dsc.copy_(ds_bc.sum(dim=0).to(shortcut.dtype))
        if need_dk:
            n_split = min(max(1, int(dk_split)), 65535)
            f_per_split = triton.cdiv(F_per_g, n_split)
            n_split = triton.cdiv(F_per_g, f_per_split)
            qp = torch.empty((n_split, C_k, KH, W, W), device=x.device, dtype=torch.float32)
            _toep_conv2d_dk_v2_kernel[(triton.cdiv(KH, DHB), C_k, n_split)](
                xc.view(NF, S), dyc.view(NF, S), qp, C, T, F_per_g, gs * T, f_per_split,
                H=H, W=W, KH=KH, CROP_H=int(crop_h), GROUP_SIZE=gs,
                DHB=DHB, BH=int(dk_bh), BF=int(dk_bf), NATIVE_16=is_16, PREC=prec,
                num_warps=dk_warps, num_stages=dk_stages,
                maxnreg=int(dk_maxnreg),
            )
            q = qp.sum(dim=0) if n_split > 1 else qp[0]
            dk.copy_(_toep_q_to_dk(q, KW, crop_w).view(1, C_k, KH, KW).to(k.dtype))
    return dx, dk, dsc


# =============================================================================
# Drop-in: custom op + AutocastCUDA + autograd + patcher routing `_hyena_fftconv2d_v1_fwd_op`
# =============================================================================
TOEP_FWD_CFG: dict[str, int] = {"BM": 128, "BN": 128, "BK": 64, "num_warps": 4, "num_stages": 2}
TOEP_FWD_CFG_FP32: dict[str, int] = {"BM": 128, "BN": 64, "BK": 64, "num_warps": 8, "num_stages": 2}
TOEP_BWD_CFG: dict[str, Any] = {"BM": 128, "BN": 64, "BK": 64, "num_warps": 4, "num_stages": 2,
                                "dk_warps": 4, "dk_stages": 3, "dk_split": 4, "dk_bh": 4, "dk_bf": 16}
TOEP_BWD_CFG_FP32: dict[str, Any] = {**TOEP_BWD_CFG, "BN": 64, "num_warps": 8, "dk_bh": 8, "dk_bf": 8}


def _toep_fwd_cfg(x: torch.Tensor) -> dict[str, int]:
    return TOEP_FWD_CFG_FP32 if x.dtype == torch.float32 else TOEP_FWD_CFG


def _toep_bwd_cfg(x: torch.Tensor, k: torch.Tensor | None = None) -> dict[str, Any]:
    cfg = dict(TOEP_BWD_CFG_FP32 if x.dtype == torch.float32 else TOEP_BWD_CFG)
    w = int(x.shape[-1]) if x.ndim >= 1 and int(x.shape[-1]) > 0 else 32
    dhb = max(1, 128 // w)                            # dk GEMM M = DHB * W = 128
    cfg["DHB"] = dhb
    cfg["dk_maxnreg"] = 255 if x.dtype == torch.float32 else 224
    # When base dk grid (cdiv(KH, DHB) * C_k) already saturates all 148 GB300 SMs (>=1024 CTAs), skip split-K reduction
    if k is not None and k.ndim == 4 and triton.cdiv(max(1, int(k.shape[2])), dhb) * int(k.shape[1]) >= 1024:
        cfg["dk_split"] = 1
    return cfg


def toep_eligible(
    x: torch.Tensor, k: torch.Tensor, crop_h: int, crop_w: int, shortcut: torch.Tensor | None = None,
) -> bool:
    """True iff Toeplitz covers `(x, k, crop_h, crop_w[, shortcut])` AND matches upstream `_hyena_fftconv2d_v1_fwd_op`."""
    if not (isinstance(x, torch.Tensor) and isinstance(k, torch.Tensor)):
        return False
    if not (x.is_cuda and k.is_cuda and x.ndim == 5 and k.ndim == 4 and x.device == k.device):
        return False
    if x.dtype not in _SUPPORTED_DTYPES or k.dtype not in _SUPPORTED_DTYPES:
        return False
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    if shortcut is not None:
        if (not isinstance(shortcut, torch.Tensor) or not shortcut.is_cuda or shortcut.device != x.device
                or shortcut.ndim != 1 or shortcut.shape[0] != C or shortcut.dtype not in _SUPPORTED_DTYPES):
            return False
    if B <= 0 or C <= 0 or T <= 0 or Bk != 1 or not (0 < C_k < 65536) or C % C_k != 0:
        return False
    if B * C * T > _MAX_TOTAL_FRAMES or (C // C_k) * T > _MAX_GRID_Y * 64 or W not in (16, 32) or not (1 <= H <= 32):
        return False
    return _toep_alias_free_upstream(int(H), int(W), int(KH), int(KW), int(crop_h), int(crop_w))


@torch.library.custom_op("gb300_hyena_tc::toep_conv2d_fwd", mutates_args=())
def _toep_conv2d_fwd_op(x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    return toep_conv2d_fwd(x, k, shortcut, crop_h, crop_w)


@_toep_conv2d_fwd_op.register_fake
def _toep_conv2d_fwd_fake(x, k, shortcut, crop_h, crop_w):
    _validate_toep_args(x, k, shortcut, crop_h, crop_w)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("gb300_hyena_tc::toep_conv2d_bwd", mutates_args=())
def _toep_conv2d_bwd_op(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, dy: torch.Tensor, crop_h: int, crop_w: int,
    need_dx: bool = True, need_dk: bool = True, need_dsc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return toep_conv2d_bwd(x, k, shortcut, dy, crop_h, crop_w, need_dx=need_dx, need_dk=need_dk, need_dsc=need_dsc)


@_toep_conv2d_bwd_op.register_fake
def _toep_conv2d_bwd_fake(
    x, k, shortcut, dy, crop_h, crop_w, need_dx: bool = True, need_dk: bool = True, need_dsc: bool = True,
):
    _validate_toep_args(x, k, shortcut, crop_h, crop_w, dy=dy)
    return (
        torch.empty(x.shape if need_dx else (0,), dtype=x.dtype, device=x.device),
        torch.empty(k.shape if need_dk else (0,), dtype=k.dtype, device=k.device),
        torch.empty(shortcut.shape if need_dsc else (0,), dtype=shortcut.dtype, device=shortcut.device),
    )


def _toep_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, k, shortcut, crop_h, crop_w = inputs
    ctx.save_for_backward(x, k, shortcut)
    ctx.crops = (int(crop_h), int(crop_w))


def _toep_bwd(ctx: Any, dy: torch.Tensor | None):
    x, k, shortcut = ctx.saved_tensors
    need_dx, need_dk, need_dsc = (bool(g) for g in ctx.needs_input_grad[:3])
    if dy is None or not (need_dx or need_dk or need_dsc):
        return None, None, None, None, None
    dx, dk, dsc = _toep_conv2d_bwd_op(x, k, shortcut, dy, *ctx.crops, need_dx, need_dk, need_dsc)
    return (dx if need_dx else None), (dk if need_dk else None), (dsc if need_dsc else None), None, None


_toep_conv2d_fwd_op.register_autograd(_toep_bwd, setup_context=_toep_setup_ctx)

_TOEP_AUTOCAST_LIB = torch.library.Library("gb300_hyena_tc", "IMPL")


def _toep_fwd_autocast(x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _toep_conv2d_fwd_op(x, k, shortcut, crop_h, crop_w)


def _toep_bwd_autocast(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, dy: torch.Tensor, crop_h: int, crop_w: int,
    need_dx: bool = True, need_dk: bool = True, need_dsc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _toep_conv2d_bwd_op(x, k, shortcut, dy, crop_h, crop_w, need_dx, need_dk, need_dsc)


_TOEP_AUTOCAST_LIB.impl("toep_conv2d_fwd", _toep_fwd_autocast, "AutocastCUDA")
_TOEP_AUTOCAST_LIB.impl("toep_conv2d_bwd", _toep_bwd_autocast, "AutocastCUDA")


def toeplitz_conv2d(x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    """Differentiable `y = crop(conv_full_2d(x, k_group)) + shortcut * x` custom op (`gb300_hyena_tc::toep_conv2d_fwd`)."""
    return _toep_conv2d_fwd_op(x, k, shortcut, int(crop_h), int(crop_w))


_TOEP_TAG = object()
_TOEP_PATCHED_MODS: list[Any] = []
_TOEP_DISPATCHERS: list[tuple[Any, list[bool]]] = []


def _make_toep_v1_dispatch(orig_fn: Any):
    """Per-install closure capturing `orig_fn` + mutable `active` flag (disarms cleanly under foreign wrappers)."""
    active = [True]

    def _toep_v1_dispatch(
        x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int, save_cache: bool = True,
    ) -> torch.Tensor:
        if active[0] and toep_eligible(x, k, crop_h, crop_w, shortcut):
            return _toep_conv2d_fwd_op(x, k, shortcut, int(crop_h), int(crop_w))
        return orig_fn(x, k, shortcut, crop_h, crop_w, save_cache)

    _toep_v1_dispatch._is_hyena_toeplitz = True  # type: ignore[attr-defined]
    _toep_v1_dispatch._toep_tag = _TOEP_TAG      # type: ignore[attr-defined]
    _toep_v1_dispatch._toep_orig_v1 = orig_fn    # type: ignore[attr-defined]
    _TOEP_DISPATCHERS.append((_toep_v1_dispatch, active))
    return _toep_v1_dispatch


def patch_hyena_toeplitz_fftconv() -> bool:
    """Route `hyena_nd._hyena_fftconv2d_v1_fwd_op` (and loaded lab holders) to Toeplitz when eligible.

    Idempotent; marks dispatchers `_is_hyena_toeplitz = True` so `fused_resid_add_and_memset_sm103` preserves Toeplitz
    in both patch orders (`memset -> toeplitz` and `toeplitz -> memset`).
    """
    from second_opt.vos import hyena_nd as hnd

    cur_hnd = getattr(hnd, "_hyena_fftconv2d_v1_fwd_op", None)
    if cur_hnd is None:
        raise RuntimeError("upstream hyena_nd has no `_hyena_fftconv2d_v1_fwd_op`; Toeplitz patch not applicable")
    targets = [hnd, *(sys.modules[m] for m in _LAB_V1_HOLDER_MODULES if m in sys.modules)]
    patched_any = False
    for mod in targets:
        cur = getattr(mod, "_hyena_fftconv2d_v1_fwd_op", None)
        if cur is None:
            continue
        if getattr(cur, "_toep_tag", None) is _TOEP_TAG:
            if getattr(cur, "_is_hyena_toeplitz", False):
                continue
            cur = cur._toep_orig_v1
        setattr(mod, "_hyena_fftconv2d_v1_fwd_op", _make_toep_v1_dispatch(cur))
        if all(mod is not m for m in _TOEP_PATCHED_MODS):
            _TOEP_PATCHED_MODS.append(mod)
        patched_any = True
    return patched_any


def unpatch_hyena_toeplitz_fftconv() -> bool:
    """Identity-checked restore across `hyena_nd` and lab holders; disarms any foreign-captured dispatchers."""
    from second_opt.vos import hyena_nd as hnd

    for disp, active in _TOEP_DISPATCHERS:
        active[0] = False
        disp._is_hyena_toeplitz = False
    _TOEP_DISPATCHERS.clear()
    seen_mods: list[Any] = []
    for mod in (hnd, *_TOEP_PATCHED_MODS, *(sys.modules[n] for n in _LAB_V1_HOLDER_MODULES if n in sys.modules)):
        if all(mod is not s for s in seen_mods):
            seen_mods.append(mod)
    _TOEP_PATCHED_MODS.clear()
    restored_hnd = False
    for mod in seen_mods:
        cur = getattr(mod, "_hyena_fftconv2d_v1_fwd_op", None)
        if getattr(cur, "_toep_tag", None) is _TOEP_TAG:
            setattr(mod, "_hyena_fftconv2d_v1_fwd_op", cur._toep_orig_v1)
            if mod is hnd:
                restored_hnd = True
    return restored_hnd


__all__ = [
    "patch_hyena_toeplitz_fftconv",
    "toep_conv2d_bwd",
    "toep_conv2d_fwd",
    "toep_eligible",
    "toeplitz_conv2d",
    "unpatch_hyena_toeplitz_fftconv",
]
