"""Task G4 Part A-2: W28-P3 gather-only, atomic-free Triton `LocalCorr` + `MaskWarp` ported onto Walnut `4H:4A` H4-K4.

Origin: `origin/main:hyena_attn_128m/src/models/triton_sm120_ops.py` (`triton_local_corr4d` /
`triton_local_mask_warp`, L2076-2414 kernels, L3049+ wrappers). Ported cleanroom under the `walnut_w28p3::`
namespace (zero edits to `b300_400m_scratch/` or `hyena_attn_128m/`, zero proprietary deps).

What H4-K4 actually runs (logged from one real fwd+bwd of the 964.5M/398.3M H4-K4 model, mbs=1 T=8 512^2):

| call site                       | op (b300 `corr_gdn2_v3`)                     | shape (per sample)          | r | W28-P3 analog          |
|---------------------------------|----------------------------------------------|-----------------------------|---|------------------------|
| `DecoderIterCorr2Pass` (FastIC2)| `fgn.triton_local_2d_corr_only(phi, phi_prev)` | `[1,8,64,64,64]` bf16, s8 | 2 | `local_corr4d` (c2d)   |
| `DecoderIterCorr2Pass` (FastIC2)| `ck.triton_ic2_c2d_stats_warp(c2d, p1_s8)`     | `[1,8,64,64,25]`, p1 detached | 2 | `local_mask_warp` (K=1) |
| `Fast2Tap-v2` (bidir, 2 calls)  | `ck.triton_local_4d_corr(phi, r=3)` (c4d+c2d) | `[1,8,32,32,192]` bf16, s16 | 3 | `local_corr4d` + 3x3 gather |

Head-to-head (isolated, GB300, mbs=8, fwd+bwd kernel time): W28-P3's CUDA-core per-offset reduction beats the
b300 Tensor-Core banded-halo kernel for the small-C FastIC2 `c2d` (C=64, r=2: the TC halo tile wastes 2x MMA on
`W_HALO_PAD=64` vs `BLOCK_W=32` and issues tiny dots), but loses for Fast2Tap (C=192, r=3) where the TC halo wins.
The `ic2` softmax warp is already fused with top-2 stats and atomic-free (`p1_s8` is detached -> `NEED_DP1=False`),
so `MaskWarp` is architecturally a non-match for H4-K4 (ported + parity-tested here for completeness only).

Hence the drop-in (`patch_walnut_h4k4_w28p3_localcorr`) swaps ONLY the FastIC2 `c2d` op
(`fused_gn_gelu.triton_local_2d_corr_only` with explicit `phi_b`), writing bf16 NHWC `[N, H, W, K2]` directly with
coalesced tile stores (no FP32 NCHW round trip) and an atomic-free gather-only backward. Everything else keeps the
existing b300 kernels.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_W28_LIB = torch.library.Library("walnut_w28p3", "IMPL")


# =============================================================================
# 1. Gather-only LocalCorr (`c2d[n, y, x, p] = <a[n, y, x, :], b[n, y + dy_p, x + dx_p, :]>`), NHWC in/out
# =============================================================================
@triton.jit
def _w28_lc_fwd_kernel(
    a_ptr,          # [N, H, W, C] contiguous
    b_ptr,          # [N, H, W, C] contiguous
    out_ptr,        # [N, H, W, K2] contiguous (bf16 / fp16 / fp32)
    H,
    W,
    C,
    RADIUS: tl.constexpr,
    WS: tl.constexpr,
    P: tl.constexpr,
    P_PAD: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SINGLE_C_TILE: tl.constexpr,
):
    bh = tl.program_id(0)
    bx = tl.program_id(1)
    n = bh // H
    y = bh - n * H
    x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = x_offs < W
    p_idx = tl.arange(0, P_PAD)

    n64 = n.to(tl.int64)
    h64 = tl.full((), H, tl.int64)
    w64 = tl.full((), W, tl.int64)
    c64 = tl.full((), C, tl.int64)
    y64 = y.to(tl.int64)
    x64 = x_offs.to(tl.int64)

    tile = tl.zeros((BLOCK_W, P_PAD), dtype=tl.float32)
    if SINGLE_C_TILE:
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        a_base = ((n64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
        a_tile = tl.load(a_ptr + a_base, mask=w_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
        for wy in range(WS):
            yp = y + (wy - RADIUS)
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                xp = x_offs + (wx - RADIUS)
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                b_base = ((n64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
                b_tile = tl.load(b_ptr + b_base, mask=valid[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                acc = tl.sum(a_tile * b_tile, axis=1)
                tile = tl.where(p_idx[None, :] == p, acc[:, None], tile)
    else:
        for wy in range(WS):
            yp = y + (wy - RADIUS)
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                xp = x_offs + (wx - RADIUS)
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
                for c0 in range(0, C, BLOCK_C):
                    c_offs = c0 + tl.arange(0, BLOCK_C)
                    c_mask = c_offs < C
                    c_offs64 = c_offs.to(tl.int64)
                    a_base = ((n64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
                    b_base = ((n64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
                    a_t = tl.load(a_ptr + a_base, mask=w_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                    b_t = tl.load(b_ptr + b_base, mask=valid[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                    acc += tl.sum(a_t * b_t, axis=1)
                tile = tl.where(p_idx[None, :] == p, acc[:, None], tile)

    # One coalesced [BLOCK_W, K2] row-block store (NHWC c2d, no FP32 NCHW round trip / permute)
    p64 = tl.full((), P, tl.int64)
    out_offs = ((n64 * h64 + y64) * w64 + x64)[:, None] * p64 + p_idx.to(tl.int64)[None, :]
    tl.store(out_ptr + out_offs, tile.to(out_ptr.dtype.element_ty), mask=w_mask[:, None] & (p_idx[None, :] < P))


@triton.jit
def _w28_lc_bwd_kernel(
    ds_ptr,         # [N, H, W, K2] contiguous (dc2d)
    other_ptr,      # [N, H, W, C] contiguous (b for IS_B=False; a for IS_B=True)
    out_ptr,        # [N, H, W, C] contiguous (grad dtype)
    H,
    W,
    C,
    RADIUS: tl.constexpr,
    WS: tl.constexpr,
    P: tl.constexpr,
    IS_B: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Gather-only adjoint (ZERO atomics): `d_a[y,x] = sum_p ds[y,x,p] b[y+d_p, x+d_p]`,
    `d_b[y,x] = sum_p ds[y-d_p, x-d_p, p] a[y-d_p, x-d_p]`."""
    bh = tl.program_id(0)
    bx = tl.program_id(1)
    bc = tl.program_id(2)
    n = bh // H
    y = bh - n * H
    x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
    c_offs = bc * BLOCK_C + tl.arange(0, BLOCK_C)
    w_mask = x_offs < W
    c_mask = c_offs < C

    n64 = n.to(tl.int64)
    h64 = tl.full((), H, tl.int64)
    w64 = tl.full((), W, tl.int64)
    c64 = tl.full((), C, tl.int64)
    p64 = tl.full((), P, tl.int64)
    y64 = y.to(tl.int64)
    x64 = x_offs.to(tl.int64)
    c_offs64 = c_offs.to(tl.int64)

    acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
    for wy in range(WS):
        dy = wy - RADIUS
        yp = (y - dy) if IS_B else (y + dy)
        in_y = (yp >= 0) & (yp < H)
        yp64 = yp.to(tl.int64)
        for wx in range(WS):
            p = wy * WS + wx
            dx = wx - RADIUS
            xp = (x_offs - dx) if IS_B else (x_offs + dx)
            valid = w_mask & in_y & (xp >= 0) & (xp < W)
            xp64 = xp.to(tl.int64)
            if IS_B:
                ds_offs = ((n64 * h64 + yp64) * w64 + xp64) * p64 + p
            else:
                ds_offs = ((n64 * h64 + y64) * w64 + x64) * p64 + p
            ds = tl.load(ds_ptr + ds_offs, mask=valid, other=0.0).to(tl.float32)
            oth_offs = ((n64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
            oth = tl.load(other_ptr + oth_offs, mask=valid[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
            acc += ds[:, None] * oth

    out_offs = ((n64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
    tl.store(out_ptr + out_offs, acc.to(out_ptr.dtype.element_ty), mask=w_mask[:, None] & c_mask[None, :])


def _lc_fwd_cfg(c: int) -> tuple[bool, int, int, int]:
    single_c = c <= 128
    block_c = max(16, triton.next_power_of_2(c)) if single_c else 64
    block_w = 16 if (single_c and block_c >= 128) else 32
    nw = 4 if (block_w * block_c) <= 2048 else 8
    return single_c, block_c, block_w, nw


def _local_2d_corr_ref(phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int) -> torch.Tensor:
    """FP32 PyTorch reference: `[N, H, W, C] x2 -> [N, H, W, K2]` (same layout as `triton_local_2d_corr_only`)."""
    n, h, w, c = phi_a.shape
    r = int(radius)
    ws = 2 * r + 1
    a = phi_a.permute(0, 3, 1, 2).float()
    b_cols = F.unfold(phi_b.permute(0, 3, 1, 2).float(), kernel_size=ws, padding=r).reshape(n, c, ws * ws, h * w)
    sim = (a.reshape(n, c, 1, h * w) * b_cols).sum(dim=1).reshape(n, ws * ws, h, w)
    return sim.permute(0, 2, 3, 1).contiguous()


@torch.library.custom_op("walnut_w28p3::local_2d_corr_fwd", mutates_args=())
def _w28_lc_fwd_op(phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int) -> torch.Tensor:
    n, h, w, c = phi_a.shape
    r = int(radius)
    k2 = (2 * r + 1) ** 2
    out = torch.empty((n, h, w, k2), device=phi_a.device, dtype=phi_a.dtype)
    if n == 0 or h == 0 or w == 0:
        return out
    if c == 0:
        return out.zero_()
    if not phi_a.is_cuda:
        return _local_2d_corr_ref(phi_a, phi_b, r).to(phi_a.dtype)
    a = phi_a.contiguous()
    b = phi_b.contiguous()
    single_c, block_c, block_w, nw = _lc_fwd_cfg(c)
    _w28_lc_fwd_kernel[(n * h, triton.cdiv(w, block_w))](
        a, b, out, h, w, c,
        RADIUS=r, WS=2 * r + 1, P=k2, P_PAD=max(16, triton.next_power_of_2(k2)),
        BLOCK_W=block_w, BLOCK_C=block_c, SINGLE_C_TILE=single_c, num_warps=nw,
    )
    return out


@_w28_lc_fwd_op.register_fake
def _w28_lc_fwd_fake(phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int) -> torch.Tensor:
    n, h, w, _ = phi_a.shape
    k2 = (2 * int(radius) + 1) ** 2
    return torch.empty((n, h, w, k2), device=phi_a.device, dtype=phi_a.dtype)


@torch.library.custom_op("walnut_w28p3::local_2d_corr_bwd", mutates_args=())
def _w28_lc_bwd_op(
    dc2d: torch.Tensor, phi_a: torch.Tensor, phi_b: torch.Tensor, radius: int, need_a: bool, need_b: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    n, h, w, c = phi_a.shape
    r = int(radius)
    k2 = (2 * r + 1) ** 2
    d_a = torch.empty(phi_a.shape, device=phi_a.device, dtype=phi_a.dtype) if need_a else phi_a.new_empty((0,))
    d_b = torch.empty(phi_b.shape, device=phi_b.device, dtype=phi_b.dtype) if need_b else phi_b.new_empty((0,))
    if n == 0 or h == 0 or w == 0 or c == 0:
        if need_a:
            d_a.zero_()
        if need_b:
            d_b.zero_()
        return d_a, d_b
    if not phi_a.is_cuda:
        # Analytic adjoint (custom-op impls run below the autograd key): unfold for d_a, exact fold for d_b.
        ws = 2 * r + 1
        ds = dc2d.float().permute(0, 3, 1, 2).reshape(n, 1, k2, h * w)
        if need_a:
            b_cols = F.unfold(phi_b.permute(0, 3, 1, 2).float(), kernel_size=ws, padding=r).reshape(n, c, k2, h * w)
            d_a.copy_((ds * b_cols).sum(dim=2).reshape(n, c, h, w).permute(0, 2, 3, 1))
        if need_b:
            cols = (ds * phi_a.permute(0, 3, 1, 2).float().reshape(n, c, 1, h * w)).reshape(n, c * k2, h * w)
            d_b.copy_(F.fold(cols, output_size=(h, w), kernel_size=ws, padding=r).permute(0, 2, 3, 1))
        return d_a, d_b
    ds = dc2d.contiguous()
    a = phi_a.contiguous()
    b = phi_b.contiguous()
    block_w = 32
    block_c = 32 if c <= 32 else 64
    grid = (n * h, triton.cdiv(w, block_w), triton.cdiv(c, block_c))
    # `maxnreg=128` stops ptxas's occupancy heuristic from trading 8-16 B local spills at 39-55 regs
    # (bf16 r=1 C>=64, fp16 r=3/4 C=32, fp32 r=4 C=32); 0/0/0 B on every r in [1,4] x C x dtype (#2102).
    if need_a:
        _w28_lc_bwd_kernel[grid](ds, b, d_a, h, w, c, RADIUS=r, WS=2 * r + 1, P=k2, IS_B=False,
                                 BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4, maxnreg=128)
    if need_b:
        _w28_lc_bwd_kernel[grid](ds, a, d_b, h, w, c, RADIUS=r, WS=2 * r + 1, P=k2, IS_B=True,
                                 BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4, maxnreg=128)
    return d_a, d_b


@_w28_lc_bwd_op.register_fake
def _w28_lc_bwd_fake(dc2d, phi_a, phi_b, radius, need_a, need_b):
    return (
        torch.empty(phi_a.shape, device=phi_a.device, dtype=phi_a.dtype) if need_a else phi_a.new_empty((0,)),
        torch.empty(phi_b.shape, device=phi_b.device, dtype=phi_b.dtype) if need_b else phi_b.new_empty((0,)),
    )


def _w28_lc_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    phi_a, phi_b, radius = inputs
    ctx.save_for_backward(phi_a, phi_b)
    ctx.radius = int(radius)


def _w28_lc_backward(ctx: Any, dc2d: torch.Tensor):
    phi_a, phi_b = ctx.saved_tensors
    need_a, need_b = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
    d_a, d_b = _w28_lc_bwd_op(dc2d.contiguous(), phi_a, phi_b, ctx.radius, need_a, need_b)
    return (d_a if need_a else None), (d_b if need_b else None), None


_w28_lc_fwd_op.register_autograd(_w28_lc_backward, setup_context=_w28_lc_setup_ctx)


def _register_autocast_passthrough(op_name: str, op_fn: Any) -> None:
    def _ac_cuda(*args: Any):
        with torch.amp.autocast("cuda", enabled=False):
            return op_fn(*args)

    def _ac_cpu(*args: Any):
        with torch.amp.autocast("cpu", enabled=False):
            return op_fn(*args)

    _W28_LIB.impl(op_name, _ac_cuda, "AutocastCUDA")
    _W28_LIB.impl(op_name, _ac_cpu, "AutocastCPU")


_register_autocast_passthrough("local_2d_corr_fwd", _w28_lc_fwd_op)
_register_autocast_passthrough("local_2d_corr_bwd", _w28_lc_bwd_op)


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if (not x.is_cuda) and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


def w28p3_local_2d_corr_only(
    phi_a: torch.Tensor, phi_b: torch.Tensor | None = None, radius: int = 2
) -> torch.Tensor:
    """Drop-in for `fused_gn_gelu.triton_local_2d_corr_only` (explicit `phi_b`): `[B,T,H,W,C] -> [B,T,H,W,K2]`.

    `phi_b is None` (same-temporal pairing), unsupported dtypes or radius outside `[1, 4]` delegate to the original
    b300 op so semantics are bit-identical to production on every path the W28-P3 kernel does not own.
    """
    r = int(radius)
    orig = _ORIG.get("triton_local_2d_corr_only")
    if (
        phi_b is None
        or phi_a.ndim != phi_b.ndim
        or phi_a.ndim not in (4, 5)
        or r < 1
        or r > 4
        or phi_a.dtype not in _SUPPORTED_DTYPES
        or phi_b.dtype not in _SUPPORTED_DTYPES
    ):
        if orig is None:
            import second_opt.vos.fused_gn_gelu as fgn

            orig = fgn.triton_local_2d_corr_only
        return orig(phi_a, phi_b, radius=r)
    dt = _compute_dtype(phi_a)
    if dt not in _SUPPORTED_DTYPES:
        dt = phi_a.dtype
    if phi_a.ndim == 5:
        bsz, t_len, h, w, c = phi_a.shape
        pb = phi_b.expand(bsz, t_len, h, w, c) if (phi_b.shape[1] == 1 and t_len > 1) else phi_b
        a4 = phi_a.to(dt).reshape(bsz * t_len, h, w, c)
        b4 = pb.to(dt).reshape(bsz * t_len, h, w, c)
        return _w28_lc_fwd_op(a4, b4, r).view(bsz, t_len, h, w, (2 * r + 1) ** 2)
    return _w28_lc_fwd_op(phi_a.to(dt), phi_b.to(dt), r)


# =============================================================================
# 2. Gather-only MaskWarp (verbatim W28-P3 semantics, NCHW API; NOT used by H4-K4, see module docstring)
# =============================================================================
@triton.jit
def _w28_mw_fwd_kernel(
    attn_ptr, asim_ptr, mo_ptr, out_mo_ptr, out_fg_ptr,
    H, W, K, TWO_K,
    RADIUS: tl.constexpr, DILATION: tl.constexpr, WS: tl.constexpr, P: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_CH: tl.constexpr,
):
    bh = tl.program_id(0)
    bx = tl.program_id(1)
    bc = tl.program_id(2)
    b = bh // H
    y = bh - b * H
    x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
    ch_offs = bc * BLOCK_CH + tl.arange(0, BLOCK_CH)
    w_mask = x_offs < W
    ch_mask = ch_offs < TWO_K
    fg_mask = ch_offs < K
    b64 = b.to(tl.int64)
    h64 = tl.full((), H, tl.int64)
    w64 = tl.full((), W, tl.int64)
    k64 = tl.full((), K, tl.int64)
    twok64 = tl.full((), TWO_K, tl.int64)
    p64 = tl.full((), P, tl.int64)
    y64 = y.to(tl.int64)
    x64 = x_offs.to(tl.int64)
    ch64 = ch_offs.to(tl.int64)
    acc_mo = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)
    acc_fg = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)
    for wy in range(WS):
        yp = y + (wy - RADIUS) * DILATION
        in_y = (yp >= 0) & (yp < H)
        yp64 = yp.to(tl.int64)
        for wx in range(WS):
            p = wy * WS + wx
            xp = x_offs + (wx - RADIUS) * DILATION
            valid = w_mask & in_y & (xp >= 0) & (xp < W)
            xp64 = xp.to(tl.int64)
            a_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
            a_val = tl.load(attn_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
            as_val = tl.load(asim_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
            mo_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
            mv = tl.load(mo_ptr + mo_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
            acc_mo += a_val[:, None] * mv
            acc_fg += as_val[:, None] * mv
    out_mo_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
    tl.store(out_mo_ptr + out_mo_offs, acc_mo, mask=w_mask[:, None] & ch_mask[None, :])
    out_fg_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * k64 + ch64[None, :]
    tl.store(out_fg_ptr + out_fg_offs, acc_fg, mask=w_mask[:, None] & fg_mask[None, :])


@triton.jit
def _w28_mw_bwd_attn_kernel(
    dwmo_ptr, dfg_ptr, mo_ptr, dattn_ptr, dasim_ptr,
    H, W, K, TWO_K,
    RADIUS: tl.constexpr, DILATION: tl.constexpr, WS: tl.constexpr, P: tl.constexpr,
    NEED_ATTN: tl.constexpr, NEED_ASIM: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_CH: tl.constexpr,
):
    bh = tl.program_id(0)
    bx = tl.program_id(1)
    b = bh // H
    y = bh - b * H
    x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = x_offs < W
    b64 = b.to(tl.int64)
    h64 = tl.full((), H, tl.int64)
    w64 = tl.full((), W, tl.int64)
    k64 = tl.full((), K, tl.int64)
    twok64 = tl.full((), TWO_K, tl.int64)
    p64 = tl.full((), P, tl.int64)
    y64 = y.to(tl.int64)
    x64 = x_offs.to(tl.int64)
    for wy in range(WS):
        yp = y + (wy - RADIUS) * DILATION
        in_y = (yp >= 0) & (yp < H)
        yp64 = yp.to(tl.int64)
        for wx in range(WS):
            p = wy * WS + wx
            xp = x_offs + (wx - RADIUS) * DILATION
            valid = w_mask & in_y & (xp >= 0) & (xp < W)
            xp64 = xp.to(tl.int64)
            da = tl.zeros((BLOCK_W,), dtype=tl.float32)
            das = tl.zeros((BLOCK_W,), dtype=tl.float32)
            for c0 in range(0, TWO_K, BLOCK_CH):
                ch_offs = c0 + tl.arange(0, BLOCK_CH)
                ch_mask = ch_offs < TWO_K
                fg_mask = ch_offs < K
                ch64 = ch_offs.to(tl.int64)
                mo_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
                mv = tl.load(mo_ptr + mo_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
                if NEED_ATTN:
                    dw_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
                    dwv = tl.load(dwmo_ptr + dw_offs, mask=w_mask[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
                    da += tl.sum(dwv * mv, axis=1)
                if NEED_ASIM:
                    df_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * k64 + ch64[None, :]
                    dfv = tl.load(dfg_ptr + df_offs, mask=w_mask[:, None] & fg_mask[None, :], other=0.0).to(tl.float32)
                    das += tl.sum(dfv * mv, axis=1)
            out_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
            if NEED_ATTN:
                tl.store(dattn_ptr + out_offs, da, mask=w_mask)
            if NEED_ASIM:
                tl.store(dasim_ptr + out_offs, das, mask=w_mask)


@triton.jit
def _w28_mw_bwd_mo_kernel(
    dwmo_ptr, dfg_ptr, attn_ptr, asim_ptr, dmo_ptr,
    H, W, K, TWO_K,
    RADIUS: tl.constexpr, DILATION: tl.constexpr, WS: tl.constexpr, P: tl.constexpr,
    BLOCK_W: tl.constexpr, BLOCK_CH: tl.constexpr,
):
    bh = tl.program_id(0)
    bx = tl.program_id(1)
    bc = tl.program_id(2)
    b = bh // H
    y = bh - b * H
    x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
    ch_offs = bc * BLOCK_CH + tl.arange(0, BLOCK_CH)
    w_mask = x_offs < W
    ch_mask = ch_offs < TWO_K
    fg_mask = ch_offs < K
    b64 = b.to(tl.int64)
    h64 = tl.full((), H, tl.int64)
    w64 = tl.full((), W, tl.int64)
    k64 = tl.full((), K, tl.int64)
    twok64 = tl.full((), TWO_K, tl.int64)
    p64 = tl.full((), P, tl.int64)
    y64 = y.to(tl.int64)
    x64 = x_offs.to(tl.int64)
    ch64 = ch_offs.to(tl.int64)
    acc = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)
    for wy in range(WS):
        yp = y - (wy - RADIUS) * DILATION
        in_y = (yp >= 0) & (yp < H)
        yp64 = yp.to(tl.int64)
        for wx in range(WS):
            p = wy * WS + wx
            xp = x_offs - (wx - RADIUS) * DILATION
            valid = w_mask & in_y & (xp >= 0) & (xp < W)
            xp64 = xp.to(tl.int64)
            a_offs = ((b64 * p64 + p) * h64 + yp64) * w64 + xp64
            a_val = tl.load(attn_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
            as_val = tl.load(asim_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
            dw_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
            dwv = tl.load(dwmo_ptr + dw_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
            df_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * k64 + ch64[None, :]
            dfv = tl.load(dfg_ptr + df_offs, mask=valid[:, None] & fg_mask[None, :], other=0.0).to(tl.float32)
            acc += a_val[:, None] * dwv + as_val[:, None] * dfv
    out_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
    tl.store(dmo_ptr + out_offs, acc, mask=w_mask[:, None] & ch_mask[None, :])


def _local_mask_warp_ref(attn, attn_sim, mo_cat, radius: int, dilation: int):
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    ws = 2 * int(radius) + 1
    p = ws * ws
    pad = int(radius) * int(dilation)
    mo_win = F.unfold(mo_cat.float(), kernel_size=ws, dilation=int(dilation), padding=pad).reshape(b, two_k, p, h, w)
    warped = (attn.float().unsqueeze(1) * mo_win).sum(dim=2)
    fg_num = (attn_sim.float().unsqueeze(1) * mo_win[:, :k]).sum(dim=2)
    return warped.contiguous(), fg_num.contiguous()


def _nhwc_f32(t: torch.Tensor) -> torch.Tensor:
    return t.float().permute(0, 2, 3, 1).contiguous()


@torch.library.custom_op("walnut_w28p3::local_mask_warp_fwd", mutates_args=())
def _w28_mw_fwd_op(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    r, dil = int(radius), int(dilation)
    ws = 2 * r + 1
    if b == 0 or k == 0 or h == 0 or w == 0:
        return (torch.zeros((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32),
                torch.zeros((b, k, h, w), device=mo_cat.device, dtype=torch.float32))
    if not mo_cat.is_cuda:
        return _local_mask_warp_ref(attn, attn_sim, mo_cat, r, dil)
    attn_c = attn.float().contiguous()
    asim_c = attn_sim.float().contiguous()
    mo_nhwc = _nhwc_f32(mo_cat)
    out_mo = torch.empty((b, h, w, two_k), device=mo_cat.device, dtype=torch.float32)
    out_fg = torch.empty((b, h, w, k), device=mo_cat.device, dtype=torch.float32)
    block_w = 32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1)))
    block_ch = min(32, max(16, triton.next_power_of_2(two_k)))
    _w28_mw_fwd_kernel[(b * h, triton.cdiv(w, block_w), triton.cdiv(two_k, block_ch))](
        attn_c, asim_c, mo_nhwc, out_mo, out_fg, h, w, k, two_k,
        RADIUS=r, DILATION=dil, WS=ws, P=ws * ws, BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
    )
    return out_mo.permute(0, 3, 1, 2).contiguous(), out_fg.permute(0, 3, 1, 2).contiguous()


@_w28_mw_fwd_op.register_fake
def _w28_mw_fwd_fake(attn, attn_sim, mo_cat, radius, dilation):
    b, two_k, h, w = mo_cat.shape
    return (torch.empty((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32),
            torch.empty((b, two_k // 2, h, w), device=mo_cat.device, dtype=torch.float32))


@torch.library.custom_op("walnut_w28p3::local_mask_warp_bwd", mutates_args=())
def _w28_mw_bwd_op(
    d_mo: torch.Tensor, d_fg: torch.Tensor, attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor,
    radius: int, dilation: int, need_attn: bool, need_asim: bool, need_mo: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    r, dil = int(radius), int(dilation)
    ws = 2 * r + 1
    p = ws * ws
    dev = mo_cat.device
    empty = b == 0 or k == 0 or h == 0 or w == 0
    if empty or not mo_cat.is_cuda:
        # Analytic adjoint (W28-P3 fallback formulas; unfold for d_attn/d_asim, exact fold for d_mo)
        pad = r * dil
        dwmo_f = d_mo.float()
        dfg_f = d_fg.float()
        mo_win = None
        if (need_attn or need_asim) and not empty:
            mo_win = F.unfold(mo_cat.float(), kernel_size=ws, dilation=dil, padding=pad).reshape(b, two_k, p, h, w)
        if need_attn:
            d_attn = (torch.zeros((b, p, h, w), device=dev) if empty else (dwmo_f.unsqueeze(2) * mo_win).sum(dim=1)).to(attn.dtype)
        else:
            d_attn = attn.new_empty((0,))
        if need_asim:
            d_asim = (torch.zeros((b, p, h, w), device=dev) if empty else (dfg_f.unsqueeze(2) * mo_win[:, :k]).sum(dim=1)).to(attn_sim.dtype)
        else:
            d_asim = attn_sim.new_empty((0,))
        if need_mo:
            if empty:
                d_mo_out = torch.zeros(mo_cat.shape, device=dev, dtype=mo_cat.dtype)
            else:
                d_cols = (dwmo_f.unsqueeze(2) * attn.float().unsqueeze(1)).clone()
                d_cols[:, :k] = d_cols[:, :k] + dfg_f.unsqueeze(2) * attn_sim.float().unsqueeze(1)
                d_mo_out = F.fold(d_cols.reshape(b, two_k * p, h * w), output_size=(h, w), kernel_size=ws,
                                  dilation=dil, padding=pad).to(mo_cat.dtype)
        else:
            d_mo_out = mo_cat.new_empty((0,))
        return d_attn, d_asim, d_mo_out
    dwmo = _nhwc_f32(d_mo)
    dfg = _nhwc_f32(d_fg)
    block_w = 32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1)))
    block_ch = min(32, max(16, triton.next_power_of_2(two_k)))
    d_attn_f = torch.empty((1,), device=dev)
    d_asim_f = torch.empty((1,), device=dev)
    if need_attn or need_asim:
        mo_nhwc = _nhwc_f32(mo_cat)
        d_attn_f = torch.empty((b, p, h, w), device=dev, dtype=torch.float32) if need_attn else torch.empty((1,), device=dev)
        d_asim_f = torch.empty((b, p, h, w), device=dev, dtype=torch.float32) if need_asim else torch.empty((1,), device=dev)
        _w28_mw_bwd_attn_kernel[(b * h, triton.cdiv(w, block_w))](
            dwmo, dfg, mo_nhwc, d_attn_f, d_asim_f, h, w, k, two_k,
            RADIUS=r, DILATION=dil, WS=ws, P=p, NEED_ATTN=need_attn, NEED_ASIM=need_asim,
            BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
        )
    d_attn = d_attn_f.to(attn.dtype) if need_attn else attn.new_empty((0,))
    d_asim = d_asim_f.to(attn_sim.dtype) if need_asim else attn_sim.new_empty((0,))
    if need_mo:
        dmo = torch.empty((b, h, w, two_k), device=dev, dtype=torch.float32)
        _w28_mw_bwd_mo_kernel[(b * h, triton.cdiv(w, block_w), triton.cdiv(two_k, block_ch))](
            dwmo, dfg, attn.float().contiguous(), attn_sim.float().contiguous(), dmo, h, w, k, two_k,
            RADIUS=r, DILATION=dil, WS=ws, P=p, BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
        )
        d_mo_out = dmo.permute(0, 3, 1, 2).to(mo_cat.dtype).contiguous()
    else:
        d_mo_out = mo_cat.new_empty((0,))
    return d_attn, d_asim, d_mo_out


@_w28_mw_bwd_op.register_fake
def _w28_mw_bwd_fake(d_mo, d_fg, attn, attn_sim, mo_cat, radius, dilation, need_attn, need_asim, need_mo):
    return (
        torch.empty(attn.shape, device=attn.device, dtype=attn.dtype) if need_attn else attn.new_empty((0,)),
        torch.empty(attn_sim.shape, device=attn_sim.device, dtype=attn_sim.dtype) if need_asim else attn_sim.new_empty((0,)),
        torch.empty(mo_cat.shape, device=mo_cat.device, dtype=mo_cat.dtype) if need_mo else mo_cat.new_empty((0,)),
    )


def _w28_mw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    attn, attn_sim, mo_cat, radius, dilation = inputs
    ctx.save_for_backward(attn, attn_sim, mo_cat)
    ctx.radius, ctx.dilation = int(radius), int(dilation)


def _w28_mw_backward(ctx: Any, d_mo: torch.Tensor, d_fg: torch.Tensor):
    attn, attn_sim, mo_cat = ctx.saved_tensors
    na, ns, nm = (bool(ctx.needs_input_grad[i]) for i in range(3))
    if d_mo is None:
        d_mo = torch.zeros(mo_cat.shape, device=mo_cat.device, dtype=torch.float32)
    if d_fg is None:
        b, two_k, h, w = mo_cat.shape
        d_fg = torch.zeros((b, two_k // 2, h, w), device=mo_cat.device, dtype=torch.float32)
    da, ds, dm = _w28_mw_bwd_op(d_mo.contiguous(), d_fg.contiguous(), attn, attn_sim, mo_cat,
                                ctx.radius, ctx.dilation, na, ns, nm)
    return (da if na else None), (ds if ns else None), (dm if nm else None), None, None


_w28_mw_fwd_op.register_autograd(_w28_mw_backward, setup_context=_w28_mw_setup_ctx)
_register_autocast_passthrough("local_mask_warp_fwd", _w28_mw_fwd_op)
_register_autocast_passthrough("local_mask_warp_bwd", _w28_mw_bwd_op)


def w28p3_local_mask_warp(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """W28-P3 `([B,2K,H,W] warped masks, [B,K,H,W] FG cosine numerator)` FP32, gather-only atomic-free bwd."""
    b, two_k, h, w = mo_cat.shape
    ws = 2 * int(radius) + 1
    if two_k % 2 != 0 or attn.shape != (b, ws * ws, h, w) or attn_sim.shape != attn.shape:
        raise ValueError(f"bad shapes attn={tuple(attn.shape)} attn_sim={tuple(attn_sim.shape)} mo_cat={tuple(mo_cat.shape)}")
    return _w28_mw_fwd_op(attn, attn_sim, mo_cat, int(radius), int(dilation))


# =============================================================================
# 3. Reversible H4-K4 drop-in
# =============================================================================
_ORIG: dict[str, Any] = {}


def patch_walnut_h4k4_w28p3_localcorr() -> dict[str, Any]:
    """Route FastIC2 `fused_gn_gelu.triton_local_2d_corr_only(phi, phi_prev)` through the W28-P3 gather-only op.

    Process-global & idempotent (models resolve `fgn.triton_local_2d_corr_only` at call time). Call before
    `torch.compile` / `apply_regional_compile`. Returns a small report.
    """
    import second_opt.vos.fused_gn_gelu as fgn

    if "triton_local_2d_corr_only" not in _ORIG:
        _ORIG["triton_local_2d_corr_only"] = fgn.triton_local_2d_corr_only
        fgn.triton_local_2d_corr_only = w28p3_local_2d_corr_only
    return {"patched": ["second_opt.vos.fused_gn_gelu.triton_local_2d_corr_only"], "ops": ["walnut_w28p3::local_2d_corr_fwd/bwd"]}


def unpatch_walnut_h4k4_w28p3_localcorr() -> None:
    import second_opt.vos.fused_gn_gelu as fgn

    orig = _ORIG.pop("triton_local_2d_corr_only", None)
    if orig is not None:
        fgn.triton_local_2d_corr_only = orig


def is_walnut_h4k4_w28p3_localcorr_patched() -> bool:
    return "triton_local_2d_corr_only" in _ORIG


__all__ = [
    "w28p3_local_2d_corr_only",
    "w28p3_local_mask_warp",
    "patch_walnut_h4k4_w28p3_localcorr",
    "unpatch_walnut_h4k4_w28p3_localcorr",
    "is_walnut_h4k4_w28p3_localcorr_patched",
]
