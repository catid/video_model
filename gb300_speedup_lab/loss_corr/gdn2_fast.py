"""Milestone 2 (`P0-3` + `P1-K5c`): Fast Zero-Copy Prefix `FrameChunkGatedDeltaNet2`.

Drop-in patcher (`patch_gdn2_fast(model)`) for `second_opt.vos.gdn2.FrameChunkGatedDeltaNet2`
that composes seamlessly with BOTH standalone `FrameChunkGatedDeltaNet2` AND stacked
`fp8_trunk` (`P0-K3` via `_forward_from_qkv`) AND `compile_stem` (`regional_compile`,
signaled via `_gdn2_fast_patched = True`):

1. **Zero-Copy Full-Sequence Prefix Fwd+Bwd (`R > 0`, e.g. `R = 8` registers):**
   - Eliminates all 5 `[:, R:]` / `[:, :R]` eager `slice_backward` (`zeros(134 MB) + scatter`)
     copies across `q_all`, `k_all`, `v_all`, `x_flat`, and `sal_all` (`> 2.5 GB` HBM/step cut!).
   - Fuses `dv_skip` (from `out_norm_skip_bwd`) directly into `dv_all[:, R:]` and accumulates
     `dv_prep` (from `qkv_prep_bwd`) IN-PLACE in registers — eliminating the `134 MB` `dv_skip`
     intermediate and `134 MB` eager `dv_skip + dv_prep` add completely!
2. **Symmetric `G = K_w^T K_w` Backward GEMM Halving + Fused `baddbmm_` Epilogue:**
   - Computes `dG_sym = dG + dG^T` on the tiny `[B, T, H, D, D]` matrix, cutting `k_w @ dG + k_w @ dG^T`
     from 2 large `[B*T*H, N, D]` GEMMs to 1, and fuses `+ v_w @ dU^T` via in-place `baddbmm_`.
3. **Fused Prologue Kernels (eliminating Diag B's `3.8 ms` small-op launch bubbles):**
   - Zero-copy `_gdn2_x_pool_zero_copy` (`x_flat[:, R:].mean(dim=2)` fwd + direct full-seq bwd).
   - 1-launch `_gdn2_gate_vis_act` replacing 14 fwd + 18 bwd tiny PyTorch gate/vis ops.
   - 1-launch `_gdn2_salience_sqrt_pi` replacing `slice + float + softmax + clamp + sqrt`
     with exact cancellation-free backward (`u = 0.5 * q * g_q; ds = u - p * sum(u)`).
4. **Blackwell (`sm_103`) Guards:**
   - All Triton kernels use fixed tiles with SMEM `<= 24 KB` (`<< 99 KB` ceiling).
   - Dual eager (`torch.autograd.Function`) / compile (`@torch.library.custom_op` + exact
     non-aliasing `register_fake` + explicit `torch.is_autocast_enabled("cuda")` handling).
   - Preserves `wq, wk, wv, wo` `FP8Linear` / `NorOKLS(2048)` / `state_dict` 100% untouched!
"""
from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from second_opt.vos.gdn2 import (
    FrameChunkGatedDeltaNet2,
    _dot_prec,
    _gdn2_state_scan_bwd_d128_kernel,
    _gdn2_state_scan_bwd_small_kernel,
    _gdn2_state_scan_fwd_d128_kernel,
    _gdn2_state_scan_fwd_small_kernel,
)


# =============================================================================
# 1. Zero-Copy Spatial Frame Pool (`x_flat[:, R:].view(B, T, N, C).mean(dim=2)`)
# =============================================================================
@triton.jit
def _gdn2_x_pool_fwd_kernel(
    x_ptr,       # [B, R + T*N, C]
    out_ptr,     # [B, T, C]
    sx_b,
    sx_l,
    R,
    T,
    N,
    C,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    bt = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt - b * T

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c_offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

    base_bt = b * sx_b + (R + t * N) * sx_l
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        m = (n_offs < N)[:, None] & c_mask[None, :]
        vals = tl.load(x_ptr + base_bt + n_offs[:, None] * sx_l + c_offs[None, :], mask=m, other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)

    mean_val = acc * (1.0 / tl.full((), N, tl.float32))
    tl.store(out_ptr + bt * C + c_offs, mean_val, mask=c_mask)


@triton.jit
def _gdn2_x_pool_bwd_kernel(
    dout_ptr,    # [B, T, C]
    dx_ptr,      # [B, R + T*N, C]
    R,
    T,
    N,
    C,
    L,
    BLOCK_L: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0).to(tl.int64)
    pid_l = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    l_mask = l_offs < L
    c_mask = c_offs < C
    m = l_mask[:, None] & c_mask[None, :]

    is_sp = l_mask & (l_offs >= R)
    t_idx = tl.where(is_sp, (l_offs - R) // N, 0)
    inv_n = 1.0 / tl.full((), N, tl.float32)
    g = tl.load(
        dout_ptr + (b * T + t_idx)[:, None] * C + c_offs[None, :],
        mask=is_sp[:, None] & c_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.store(dx_ptr + (b * L + l_offs)[:, None] * C + c_offs[None, :], g * inv_n, mask=m)


def _gdn2_x_pool_fwd_impl(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    B, L, C = x_flat.shape
    xc = x_flat if x_flat.stride(2) == 1 else x_flat.contiguous()
    out = torch.empty((B, T, C), device=xc.device, dtype=xc.dtype)
    BLOCK_C = 128
    BLOCK_N = 32
    _gdn2_x_pool_fwd_kernel[(triton.cdiv(C, BLOCK_C), B * T)](
        xc, out, xc.stride(0), xc.stride(1), R, T, N, C, BLOCK_C=BLOCK_C, BLOCK_N=BLOCK_N, num_warps=4
    )
    return out


def _gdn2_x_pool_bwd_impl(dout: torch.Tensor, R: int, T: int, N: int, out_dtype: torch.dtype) -> torch.Tensor:
    B, _T, C = dout.shape
    L = R + T * N
    dc = dout.contiguous()
    dx = torch.empty((B, L, C), device=dc.device, dtype=out_dtype)
    BLOCK_L, BLOCK_C = 32, 128
    _gdn2_x_pool_bwd_kernel[(triton.cdiv(C, BLOCK_C), triton.cdiv(L, BLOCK_L), B)](
        dc, dx, R, T, N, C, L, BLOCK_L=BLOCK_L, BLOCK_C=BLOCK_C, num_warps=4
    )
    return dx


class _GDN2XPoolFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        ctx.meta = (R, T, N, x_flat.dtype)
        return _gdn2_x_pool_fwd_impl(x_flat, R, T, N)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        R, T, N, out_dtype = ctx.meta
        return _gdn2_x_pool_bwd_impl(dout, R, T, N, out_dtype), None, None, None


@torch.library.custom_op("gb300_gdn2::x_pool_fwd", mutates_args=())
def _gdn2_x_pool_fwd_op(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    _ac = torch.is_autocast_enabled("cuda") if x_flat.is_cuda else False
    del _ac  # spatial mean preserves input dtype just like PyTorch `.mean(dim=2)`
    return _gdn2_x_pool_fwd_impl(x_flat, R, T, N)


@_gdn2_x_pool_fwd_op.register_fake
def _gdn2_x_pool_fwd_fake(x_flat: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    B, _L, C = x_flat.shape
    return torch.empty((B, T, C), device=x_flat.device, dtype=x_flat.dtype)


@torch.library.custom_op("gb300_gdn2::x_pool_bwd", mutates_args=())
def _gdn2_x_pool_bwd_op(dout: torch.Tensor, R: int, T: int, N: int, target_dtype_code: int) -> torch.Tensor:
    dt = torch.bfloat16 if target_dtype_code == 1 else (torch.float16 if target_dtype_code == 2 else torch.float32)
    return _gdn2_x_pool_bwd_impl(dout, R, T, N, dt)


@_gdn2_x_pool_bwd_op.register_fake
def _gdn2_x_pool_bwd_fake(dout: torch.Tensor, R: int, T: int, N: int, target_dtype_code: int) -> torch.Tensor:
    B, _T, C = dout.shape
    dt = torch.bfloat16 if target_dtype_code == 1 else (torch.float16 if target_dtype_code == 2 else torch.float32)
    return torch.empty((B, R + T * N, C), device=dout.device, dtype=dt)


def _dtype_code(dt: torch.dtype) -> int:
    return 1 if dt == torch.bfloat16 else (2 if dt == torch.float16 else 0)


def _x_pool_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    x_flat, R, T, N = inputs
    ctx.meta = (R, T, N, _dtype_code(x_flat.dtype))


def _x_pool_bwd(ctx: Any, dout: torch.Tensor):
    R, T, N, dc = ctx.meta
    return _gdn2_x_pool_bwd_op(dout, R, T, N, dc), None, None, None


_gdn2_x_pool_fwd_op.register_autograd(_x_pool_bwd, setup_context=_x_pool_setup_ctx)


# =============================================================================
# 2. Fused 1-Launch Gate + Occlusion-Freezing Visibility Kernel
# =============================================================================
@triton.jit
def _gdn2_gate_vis_fwd_kernel(
    raw_g_ptr,    # [B*T, H, 3, D]
    vis_in_ptr,   # [B*T]
    a_out_ptr,    # [B*T, H, D] fp32
    sb_out_ptr,   # [B*T, H, D] fp32
    w_out_ptr,    # [B*T, H, D] fp32
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    PIN_T0_VIS: tl.constexpr,
    VIS_IS_LOGIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t = bt % T

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D

    if PIN_T0_VIS:
        is_t0 = t == 0
    else:
        is_t0 = False

    v_raw = tl.load(vis_in_ptr + bt).to(tl.float32)
    if VIS_IS_LOGIT:
        vis_val = tl.sigmoid(v_raw)
    else:
        vis_val = tl.minimum(tl.maximum(v_raw, 0.0), 1.0)
    vis = tl.where(is_t0, 1.0, vis_val)

    g_base = (bt * H + h) * (3 * D)
    g0 = tl.load(raw_g_ptr + g_base + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    g1 = tl.load(raw_g_ptr + g_base + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    g2 = tl.load(raw_g_ptr + g_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    a = tl.sigmoid(g0)
    sb = vis * tl.sqrt(2.0 * tl.sigmoid(g1))
    w = vis * tl.sigmoid(g2)

    out_base = (bt * H + h) * D
    tl.store(a_out_ptr + out_base + d_offs, a, mask=d_mask)
    tl.store(sb_out_ptr + out_base + d_offs, sb, mask=d_mask)
    tl.store(w_out_ptr + out_base + d_offs, w, mask=d_mask)


@triton.jit
def _gdn2_gate_vis_bwd_kernel(
    raw_g_ptr,
    vis_in_ptr,
    da_ptr,
    dsb_ptr,
    dw_ptr,
    dg_out_ptr,      # [B*T, H, 3, D]
    dvis_out_ptr,    # [B*T] fp32 (zero-initialized -> atomic add across H, only 16 heads!)
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    PIN_T0_VIS: tl.constexpr,
    VIS_IS_LOGIT: tl.constexpr,
    COMPUTE_DVIS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    t = bt % T

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D

    if PIN_T0_VIS:
        is_t0 = t == 0
    else:
        is_t0 = False

    v_raw = tl.load(vis_in_ptr + bt).to(tl.float32)
    if VIS_IS_LOGIT:
        vis_val = tl.sigmoid(v_raw)
    else:
        vis_val = tl.minimum(tl.maximum(v_raw, 0.0), 1.0)
    vis = tl.where(is_t0, 1.0, vis_val)

    g_base = (bt * H + h) * (3 * D)
    out_base = (bt * H + h) * D

    g0 = tl.load(raw_g_ptr + g_base + 0 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    g1 = tl.load(raw_g_ptr + g_base + 1 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    g2 = tl.load(raw_g_ptr + g_base + 2 * D + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    da = tl.load(da_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    dsb = tl.load(dsb_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    dw = tl.load(dw_ptr + out_base + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    a = tl.sigmoid(g0)
    sig1 = tl.sigmoid(g1)
    sb_base = tl.sqrt(2.0 * sig1)
    w_base = tl.sigmoid(g2)

    dg0 = da * a * (1.0 - a)
    dg1 = dsb * vis * (0.5 * sb_base * (1.0 - sig1))
    dg2 = dw * vis * w_base * (1.0 - w_base)

    tl.store(dg_out_ptr + g_base + 0 * D + d_offs, dg0, mask=d_mask)
    tl.store(dg_out_ptr + g_base + 1 * D + d_offs, dg1, mask=d_mask)
    tl.store(dg_out_ptr + g_base + 2 * D + d_offs, dg2, mask=d_mask)

    if COMPUTE_DVIS:
        if not is_t0:
            dv_h = tl.sum(tl.where(d_mask, dsb * sb_base + dw * w_base, 0.0))
            if VIS_IS_LOGIT:
                dv_raw = dv_h * vis_val * (1.0 - vis_val)
            else:
                in_rng = (v_raw >= 0.0) & (v_raw <= 1.0)
                dv_raw = tl.where(in_rng, dv_h, 0.0)
            tl.atomic_add(dvis_out_ptr + bt, dv_raw)


def _gdn2_gate_vis_fwd_impl(
    raw_g: torch.Tensor,
    vis_in: torch.Tensor,
    H: int,
    D: int,
    pin_t0_vis: bool,
    vis_is_logit: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = raw_g.shape[0], raw_g.shape[1]
    rgc = raw_g.contiguous()
    vic = vis_in.reshape(B * T).contiguous()
    a = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
    sb = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
    w = torch.empty((B, T, H, D), device=rgc.device, dtype=torch.float32)
    _gdn2_gate_vis_fwd_kernel[(B * T, H)](
        rgc, vic, a, sb, w, T, H=H, D=D,
        PIN_T0_VIS=pin_t0_vis, VIS_IS_LOGIT=vis_is_logit,
        BLOCK_D=triton.next_power_of_2(D), num_warps=4,
    )
    return a, sb, w


def _gdn2_gate_vis_bwd_impl(
    raw_g: torch.Tensor,
    vis_in: torch.Tensor,
    da: torch.Tensor,
    dsb: torch.Tensor,
    dw: torch.Tensor,
    H: int,
    D: int,
    pin_t0_vis: bool,
    vis_is_logit: bool,
    compute_dvis: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T = raw_g.shape[0], raw_g.shape[1]
    rgc = raw_g.contiguous()
    vic = vis_in.reshape(B * T).contiguous()
    dg = torch.empty_like(rgc)
    dvis = torch.zeros((B * T,), device=rgc.device, dtype=torch.float32) if compute_dvis else torch.empty((1,), device=rgc.device, dtype=torch.float32)
    _gdn2_gate_vis_bwd_kernel[(B * T, H)](
        rgc, vic, da.contiguous(), dsb.contiguous(), dw.contiguous(), dg, dvis,
        T, H=H, D=D, PIN_T0_VIS=pin_t0_vis, VIS_IS_LOGIT=vis_is_logit,
        COMPUTE_DVIS=compute_dvis, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
    )
    if compute_dvis:
        dvis = dvis.reshape(vis_in.shape).to(dtype=vis_in.dtype)
    return dg, dvis


class _GDN2GateVisFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, raw_g: torch.Tensor, vis_in: torch.Tensor, H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool):
        ctx.save_for_backward(raw_g, vis_in)
        ctx.meta = (H, D, pin_t0_vis, vis_is_logit)
        return _gdn2_gate_vis_fwd_impl(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit)

    @staticmethod
    def backward(ctx: Any, da: torch.Tensor | None, dsb: torch.Tensor | None, dw: torch.Tensor | None):
        raw_g, vis_in = ctx.saved_tensors
        H, D, pin_t0_vis, vis_is_logit = ctx.meta
        B, T = raw_g.shape[0], raw_g.shape[1]
        z_g = lambda t: t if t is not None else torch.zeros((B, T, H, D), device=raw_g.device, dtype=torch.float32)
        need_dvis = ctx.needs_input_grad[1]
        dg, dvis = _gdn2_gate_vis_bwd_impl(
            raw_g, vis_in, z_g(da), z_g(dsb), z_g(dw), H, D, pin_t0_vis, vis_is_logit, need_dvis
        )
        return dg, (dvis if need_dvis else None), None, None, None, None


@torch.library.custom_op("gb300_gdn2::gate_vis_fwd", mutates_args=())
def _gdn2_gate_vis_fwd_op(
    raw_g: torch.Tensor, vis_in: torch.Tensor, H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ac = torch.is_autocast_enabled("cuda") if raw_g.is_cuda else False
    del _ac
    return _gdn2_gate_vis_fwd_impl(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit)


@_gdn2_gate_vis_fwd_op.register_fake
def _gdn2_gate_vis_fwd_fake(raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit):
    B, T = raw_g.shape[0], raw_g.shape[1]
    return (
        torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
        torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
        torch.empty((B, T, H, D), device=raw_g.device, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_gdn2::gate_vis_bwd", mutates_args=())
def _gdn2_gate_vis_bwd_op(
    raw_g: torch.Tensor, vis_in: torch.Tensor, da: torch.Tensor, dsb: torch.Tensor, dw: torch.Tensor,
    H: int, D: int, pin_t0_vis: bool, vis_is_logit: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _gdn2_gate_vis_bwd_impl(raw_g, vis_in, da, dsb, dw, H, D, pin_t0_vis, vis_is_logit, True)


@_gdn2_gate_vis_bwd_op.register_fake
def _gdn2_gate_vis_bwd_fake(raw_g, vis_in, da, dsb, dw, H, D, pin_t0_vis, vis_is_logit):
    return torch.empty_like(raw_g), torch.empty_like(vis_in)


def _gate_vis_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    raw_g, vis_in, H, D, pin_t0_vis, vis_is_logit = inputs
    ctx.save_for_backward(raw_g, vis_in)
    ctx.meta = (H, D, pin_t0_vis, vis_is_logit)


def _gate_vis_bwd(ctx: Any, da: torch.Tensor | None, dsb: torch.Tensor | None, dw: torch.Tensor | None):
    raw_g, vis_in = ctx.saved_tensors
    H, D, pin_t0_vis, vis_is_logit = ctx.meta
    B, T = raw_g.shape[0], raw_g.shape[1]
    z_g = lambda t: t if t is not None else torch.zeros((B, T, H, D), device=raw_g.device, dtype=torch.float32)
    dg, dvis = _gdn2_gate_vis_bwd_op(raw_g, vis_in, z_g(da), z_g(dsb), z_g(dw), H, D, pin_t0_vis, vis_is_logit)
    return dg, dvis, None, None, None, None


_gdn2_gate_vis_fwd_op.register_autograd(_gate_vis_bwd, setup_context=_gate_vis_setup_ctx)


# =============================================================================
# 3. Fused Zero-Copy Salience `softmax + sqrt_pi` Kernel (Zero `pi` Temp & Zero Slice Bwd!)
# =============================================================================
@triton.jit
def _gdn2_sal_sqrt_pi_fwd_kernel(
    sal_ptr,     # [B, R + T*N, H]
    spi_ptr,     # [B, T, N, H] fp32
    ss_b,
    ss_l,
    R,
    T,
    N,
    H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fixed-tile (`BLOCK_N=1024`, <= 8 KB SMEM) online softmax + sqrt_pi over arbitrary N."""
    bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt - b * T

    base_s = b * ss_b + (R + t * N) * ss_l + h
    base_o = bt * (N * H) + h

    # Pass 1: online max & sum_exp
    m_max = -1.0e30
    l_sum = 0.0
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = n_offs < N
        s = tl.load(sal_ptr + base_s + n_offs * ss_l, mask=mask, other=-1.0e30).to(tl.float32)
        b_max = tl.max(s, axis=0)
        new_max = tl.maximum(m_max, b_max)
        l_sum = l_sum * tl.exp(m_max - new_max) + tl.sum(tl.where(mask, tl.exp(s - new_max), 0.0), axis=0)
        m_max = new_max

    inv_l = 1.0 / l_sum
    # Pass 2: write sqrt(max(pi, 1e-12))
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = n_offs < N
        s = tl.load(sal_ptr + base_s + n_offs * ss_l, mask=mask, other=-1.0e30).to(tl.float32)
        pi = tl.exp(s - m_max) * inv_l
        spi = tl.sqrt(tl.maximum(pi, 1.0e-12))
        tl.store(spi_ptr + base_o + n_offs * H, spi, mask=mask)


@triton.jit
def _gdn2_sal_sqrt_pi_bwd_kernel(
    spi_ptr,     # [B, T, N, H] fp32
    dspi_ptr,    # [B, T, N, H] fp32
    dsal_ptr,    # [B, R + T*N, H]
    R,
    T,
    N,
    L,
    H: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact cancellation-free softmax(sqrt_pi) backward directly into full `[B, R+T*N, H]`!
    Zeroes prefix `[:, :R, :]` cleanly on `t == 0` -> ZERO `slice_backward`!
    """
    bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt - b * T

    base_o = bt * (N * H) + h
    base_d = b * (L * H) + (R + t * N) * H + h

    # Zero prefix tokens on t == 0
    if (R > 0) & (t == 0):
        r_offs = tl.arange(0, 64).to(tl.int64)
        for r0 in range(0, R, 64):
            ro = r0 + r_offs
            tl.store(dsal_ptr + b * (L * H) + ro * H + h, 0.0, mask=ro < R)

    # Pass 1: dot = sum_j (0.5 * q_j * g_qj * I(q_j > sqrt(1e-12)))
    # Threshold 1.000001e-6 cleanly excludes clamped pi <= 1e-12
    dot = 0.0
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = n_offs < N
        q = tl.load(spi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
        gq = tl.load(dspi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
        u = tl.where(mask & (q > 1.000001e-6), 0.5 * q * gq, 0.0)
        dot += tl.sum(u, axis=0)

    # Pass 2: ds_i = u_i - pi_i * dot
    for n0 in range(0, N, BLOCK_N):
        n_offs = n0 + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = n_offs < N
        q = tl.load(spi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
        gq = tl.load(dspi_ptr + base_o + n_offs * H, mask=mask, other=0.0).to(tl.float32)
        active = q > 1.000001e-6
        u = tl.where(active, 0.5 * q * gq, 0.0)
        pi = tl.where(active, q * q, 0.0)
        ds = u - pi * dot
        tl.store(dsal_ptr + base_d + n_offs * H, ds, mask=mask)


def _gdn2_sal_sqrt_pi_fwd_impl(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    B, _L, H = sal_all.shape
    sc = sal_all if sal_all.stride(2) == 1 else sal_all.contiguous()
    spi = torch.empty((B, T, N, H), device=sc.device, dtype=torch.float32)
    BLOCK_N = min(1024, triton.next_power_of_2(max(16, N)))
    _gdn2_sal_sqrt_pi_fwd_kernel[(B * T, H)](
        sc, spi, sc.stride(0), sc.stride(1), R, T, N, H=H, BLOCK_N=BLOCK_N, num_warps=4
    )
    return spi


def _gdn2_sal_sqrt_pi_bwd_impl(
    spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype: torch.dtype
) -> torch.Tensor:
    B, T, N, H = spi.shape
    L = R + T * N
    dsal = torch.empty((B, L, H), device=spi.device, dtype=out_dtype)
    BLOCK_N = min(1024, triton.next_power_of_2(max(16, N)))
    _gdn2_sal_sqrt_pi_bwd_kernel[(B * T, H)](
        spi.contiguous(), dspi.contiguous(), dsal, R, T, N, L, H=H, BLOCK_N=BLOCK_N, num_warps=4
    )
    return dsal


class _GDN2SalSqrtPiFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
        spi = _gdn2_sal_sqrt_pi_fwd_impl(sal_all, R, T, N)
        ctx.save_for_backward(spi)
        ctx.meta = (R, sal_all.dtype)
        return spi

    @staticmethod
    def backward(ctx: Any, dspi: torch.Tensor):
        (spi,) = ctx.saved_tensors
        R, out_dtype = ctx.meta
        return _gdn2_sal_sqrt_pi_bwd_impl(spi, dspi, R, out_dtype), None, None, None


@torch.library.custom_op("gb300_gdn2::sal_sqrt_pi_fwd", mutates_args=())
def _gdn2_sal_sqrt_pi_fwd_op(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    _ac = torch.is_autocast_enabled("cuda") if sal_all.is_cuda else False
    del _ac
    return _gdn2_sal_sqrt_pi_fwd_impl(sal_all, R, T, N)


@_gdn2_sal_sqrt_pi_fwd_op.register_fake
def _gdn2_sal_sqrt_pi_fwd_fake(sal_all: torch.Tensor, R: int, T: int, N: int) -> torch.Tensor:
    B, _L, H = sal_all.shape
    return torch.empty((B, T, N, H), device=sal_all.device, dtype=torch.float32)


@torch.library.custom_op("gb300_gdn2::sal_sqrt_pi_bwd", mutates_args=())
def _gdn2_sal_sqrt_pi_bwd_op(spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype_code: int) -> torch.Tensor:
    dt = torch.bfloat16 if out_dtype_code == 1 else (torch.float16 if out_dtype_code == 2 else torch.float32)
    return _gdn2_sal_sqrt_pi_bwd_impl(spi, dspi, R, dt)


@_gdn2_sal_sqrt_pi_bwd_op.register_fake
def _gdn2_sal_sqrt_pi_bwd_fake(spi: torch.Tensor, dspi: torch.Tensor, R: int, out_dtype_code: int) -> torch.Tensor:
    B, T, N, H = spi.shape
    dt = torch.bfloat16 if out_dtype_code == 1 else (torch.float16 if out_dtype_code == 2 else torch.float32)
    return torch.empty((B, R + T * N, H), device=spi.device, dtype=dt)


def _sal_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    sal_all, R, _T, _N = inputs
    ctx.save_for_backward(output)
    ctx.meta = (R, _dtype_code(sal_all.dtype))


def _sal_bwd(ctx: Any, dspi: torch.Tensor):
    (spi,) = ctx.saved_tensors
    R, dc = ctx.meta
    return _gdn2_sal_sqrt_pi_bwd_op(spi, dspi, R, dc), None, None, None


_gdn2_sal_sqrt_pi_fwd_op.register_autograd(_sal_bwd, setup_context=_sal_setup_ctx)


# =============================================================================
# 4. Zero-Copy Full-Sequence QKV Prep + Output Norm-Skip + In-Place `dv` Accumulation!
# =============================================================================
@triton.jit
def _gdn2_qkv_prep_full_fwd_kernel(
    q_ptr, k_ptr, v_ptr,            # [B, R + T*N, H, D]
    spi_ptr,                        # [B, T, N, H] FP32
    cos_ptr, sin_ptr,               # [T*N, HALF_D] FP32
    q_out_ptr, kw_out_ptr, vw_out_ptr,  # [B, T, H, N, D] contiguous
    rstd_q_ptr, rstd_k_ptr,         # [B*T*N, H] FP32
    sq_b, sq_l, sk_b, sk_l, sv_b, sv_l,
    R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_ROPE: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    if USE_ROPE:
        cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

    q_b_base = b * sq_b + l_offs[:, None] * sq_l
    k_b_base = b * sk_b + l_offs[:, None] * sk_l
    v_b_base = b * sv_b + l_offs[:, None] * sv_l

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            q_base = q_b_base + h64 * D64
            k_base = k_b_base + h64 * D64
            v_base = v_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            sq1 = q1 * tl.sigmoid(q1)
            sq2 = q2 * tl.sigmoid(q2)
            rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq1 * sq1 + sq2 * sq2, axis=1)), 1e-6)
            tl.store(rstd_q_ptr + btn_offs * H64 + h64, rstd_q, mask=n_mask)
            uq1 = sq1 * rstd_q[:, None]
            uq2 = sq2 * rstd_q[:, None]
            if USE_ROPE:
                rq1 = uq1 * cos - uq2 * sin
                rq2 = uq1 * sin + uq2 * cos
            else:
                rq1, rq2 = uq1, uq2
            tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
            tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)

            spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            sk1 = k1 * tl.sigmoid(k1)
            sk2 = k2 * tl.sigmoid(k2)
            rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk1 * sk1 + sk2 * sk2, axis=1)), 1e-6)
            tl.store(rstd_k_ptr + btn_offs * H64 + h64, rstd_k, mask=n_mask)
            uk1 = sk1 * rstd_k[:, None]
            uk2 = sk2 * rstd_k[:, None]
            if USE_ROPE:
                rk1 = uk1 * cos - uk2 * sin
                rk2 = uk1 * sin + uk2 * cos
            else:
                rk1, rk2 = uk1, uk2
            tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
            tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)

            v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            tl.store(vw_out_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
            tl.store(vw_out_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)


@triton.jit
def _gdn2_q_recompute_fwd_kernel(
    q_ptr, rstd_q_ptr, cos_ptr, sin_ptr, q_out_ptr,
    sq_b, sq_l, R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_ROPE: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Fast no-reduction recompute of `q_f` from saved `q_all` + `rstd_q` (~45 us, saves 128 MiB!)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    if USE_ROPE:
        cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

    q_b_base = b * sq_b + l_offs[:, None] * sq_l
    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            q_base = q_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            uq1 = (q1 * tl.sigmoid(q1)) * rstd_q[:, None]
            uq2 = (q2 * tl.sigmoid(q2)) * rstd_q[:, None]
            if USE_ROPE:
                rq1 = uq1 * cos - uq2 * sin
                rq2 = uq1 * sin + uq2 * cos
            else:
                rq1, rq2 = uq1, uq2
            tl.store(q_out_ptr + out_base + d_offs[None, :], rq1, mask=m)
            tl.store(q_out_ptr + out_base + HD64 + d_offs[None, :], rq2, mask=m)


@triton.jit
def _gdn2_k_recompute_fwd_kernel(
    k_ptr, spi_ptr, rstd_k_ptr, cos_ptr, sin_ptr, kw_out_ptr,
    sk_b, sk_l, R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_ROPE: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Fast no-reduction recompute of `k_w` from saved `k_all` + `spi` + `rstd_k` (~45 us, saves 128 MiB!)."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    if USE_ROPE:
        cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

    k_b_base = b * sk_b + l_offs[:, None] * sk_l
    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            k_base = k_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            uk1 = (k1 * tl.sigmoid(k1)) * rstd_k[:, None]
            uk2 = (k2 * tl.sigmoid(k2)) * rstd_k[:, None]
            if USE_ROPE:
                rk1 = uk1 * cos - uk2 * sin
                rk2 = uk1 * sin + uk2 * cos
            else:
                rk1, rk2 = uk1, uk2
            tl.store(kw_out_ptr + out_base + d_offs[None, :], rk1 * spi[:, None], mask=m)
            tl.store(kw_out_ptr + out_base + HD64 + d_offs[None, :], rk2 * spi[:, None], mask=m)


@triton.jit
def _gdn2_q_prep_bwd_kernel(
    q_ptr, rstd_q_ptr, cos_ptr, sin_ptr, dq_out_ptr, dq_all_ptr,
    sq_b, sq_l, sda_b, R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_ROPE: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Focused Q-only zero-copy backward writing `dq_all[:, R:]` so `dq_f` can be freed immediately."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    if USE_ROPE:
        cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

    q_b_base = b * sq_b + l_offs[:, None] * sq_l
    da_b_base = b * sda_b + l_offs[:, None] * (H64 * D64)

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            q_base = q_b_base + h64 * D64
            da_base = da_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            q1 = tl.load(q_ptr + q_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            q2 = tl.load(q_ptr + q_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            sig_q1 = tl.sigmoid(q1)
            sig_q2 = tl.sigmoid(q2)
            rstd_q = tl.load(rstd_q_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            uq1 = (q1 * sig_q1) * rstd_q[:, None]
            uq2 = (q2 * sig_q2) * rstd_q[:, None]
            drq1 = tl.load(dq_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            drq2 = tl.load(dq_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            if USE_ROPE:
                duq1 = drq1 * cos + drq2 * sin
                duq2 = -drq1 * sin + drq2 * cos
            else:
                duq1, duq2 = drq1, drq2
            dot_q = tl.where(rstd_q < 999999.0, tl.sum(duq1 * uq1 + duq2 * uq2, axis=1), 0.0)
            dsq1 = (duq1 - uq1 * dot_q[:, None]) * rstd_q[:, None]
            dsq2 = (duq2 - uq2 * dot_q[:, None]) * rstd_q[:, None]
            dq1 = dsq1 * (sig_q1 * (1.0 + q1 * (1.0 - sig_q1)))
            dq2 = dsq2 * (sig_q2 * (1.0 + q2 * (1.0 - sig_q2)))
            tl.store(dq_all_ptr + da_base + d_offs[None, :], dq1, mask=m)
            tl.store(dq_all_ptr + da_base + HD64 + d_offs[None, :], dq2, mask=m)


@triton.jit
def _gdn2_v_prep_bwd_accum_inplace_vw_kernel(
    v_ptr, spi_ptr, buf_ptr, dv_all_ptr, dspi_ptr,
    sv_b, sv_l, sdv_b, R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """In-place V backward + `dv_all[:, R:] += dv_w * spi` + overwrites `buf` with `v_w = v * spi`!
    Strictly disjoint per-CTA slices -> zero races, zero extra 128 MiB allocation, zero extra `v` read!
    """
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    v_b_base = b * sv_b + l_offs[:, None] * sv_l
    dv_b_base = b * sdv_b + l_offs[:, None] * (H64 * D64)

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            v_base = v_b_base + h64 * D64
            dv_base = dv_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            v1 = tl.load(v_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            v2 = tl.load(v_ptr + v_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            dvw1 = tl.load(buf_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            dvw2 = tl.load(buf_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

            dspi = tl.sum(dvw1 * v1 + dvw2 * v2, axis=1)
            tl.store(dspi_ptr + btn_offs * H64 + h64, dspi, mask=n_mask)

            dv1 = dvw1 * spi[:, None] + tl.load(dv_all_ptr + dv_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            dv2 = dvw2 * spi[:, None] + tl.load(dv_all_ptr + dv_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            tl.store(dv_all_ptr + dv_base + d_offs[None, :], dv1, mask=m)
            tl.store(dv_all_ptr + dv_base + HD64 + d_offs[None, :], dv2, mask=m)

            # Reuse `buf` in-place to output `v_w = v * spi` for `dk_w.baddbmm_(v_w, dU^T)`!
            tl.store(buf_ptr + out_base + d_offs[None, :], v1 * spi[:, None], mask=m)
            tl.store(buf_ptr + out_base + HD64 + d_offs[None, :], v2 * spi[:, None], mask=m)


@triton.jit
def _gdn2_k_prep_bwd_accum_spi_kernel(
    k_ptr, spi_ptr, rstd_k_ptr, cos_ptr, sin_ptr, dkw_out_ptr, dk_all_ptr, dspi_ptr,
    sk_b, sk_l, sda_b, R, T, N,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    USE_ROPE: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    """Focused K-only zero-copy backward writing `dk_all[:, R:]` and accumulating `dspi += ...`."""
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), 2 * HALF_D, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_HD).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < HD64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs

    if USE_ROPE:
        cos = tl.load(cos_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + tn_offs[:, None] * HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)

    k_b_base = b * sk_b + l_offs[:, None] * sk_l
    da_b_base = b * sda_b + l_offs[:, None] * (H64 * D64)

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            k_base = k_b_base + h64 * D64
            da_base = da_b_base + h64 * D64
            out_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64

            spi = tl.load(spi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            k1 = tl.load(k_ptr + k_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            k2 = tl.load(k_ptr + k_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            sig_k1 = tl.sigmoid(k1)
            sig_k2 = tl.sigmoid(k2)
            rstd_k = tl.load(rstd_k_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            uk1 = (k1 * sig_k1) * rstd_k[:, None]
            uk2 = (k2 * sig_k2) * rstd_k[:, None]
            if USE_ROPE:
                rk1 = uk1 * cos - uk2 * sin
                rk2 = uk1 * sin + uk2 * cos
            else:
                rk1, rk2 = uk1, uk2

            dkw1 = tl.load(dkw_out_ptr + out_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            dkw2 = tl.load(dkw_out_ptr + out_base + HD64 + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            dspi_prev = tl.load(dspi_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)
            dspi_new = dspi_prev + tl.sum(dkw1 * rk1 + dkw2 * rk2, axis=1)
            tl.store(dspi_ptr + btn_offs * H64 + h64, dspi_new, mask=n_mask)

            drk1 = dkw1 * spi[:, None]
            drk2 = dkw2 * spi[:, None]
            if USE_ROPE:
                duk1 = drk1 * cos + drk2 * sin
                duk2 = -drk1 * sin + drk2 * cos
            else:
                duk1, duk2 = drk1, drk2
            dot_k = tl.where(rstd_k < 999999.0, tl.sum(duk1 * uk1 + duk2 * uk2, axis=1), 0.0)
            dsk1 = (duk1 - uk1 * dot_k[:, None]) * rstd_k[:, None]
            dsk2 = (duk2 - uk2 * dot_k[:, None]) * rstd_k[:, None]
            dk1 = dsk1 * (sig_k1 * (1.0 + k1 * (1.0 - sig_k1)))
            dk2 = dsk2 * (sig_k2 * (1.0 + k2 * (1.0 - sig_k2)))
            tl.store(dk_all_ptr + da_base + d_offs[None, :], dk1, mask=m)
            tl.store(dk_all_ptr + da_base + HD64 + d_offs[None, :], dk2, mask=m)


# =============================================================================
# 4b. 1-Launch Fused Prefix-Token Kernels (Replaces ~60 Tiny PyTorch Ops for 1 <= R <= 32!)
# =============================================================================
@triton.jit
def _gdn2_prefix_s_pre_fwd_kernel(
    k_all_ptr, v_all_ptr, init_ptr, eff_init_ptr,
    sk_b, sk_l, sv_b, sv_l,
    R,
    H: tl.constexpr,
    D: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_INIT: tl.constexpr,
    GEMM_DT: tl.constexpr,
):
    """1-launch prefix state seeding: `eff_init = (init_state +) (1/R) * kp_norm^T @ vp`."""
    pid_c = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), D, tl.int64)
    b = bh // H64
    h = bh % H64

    r_offs = tl.arange(0, R_PAD).to(tl.int64)
    d_offs = tl.arange(0, D).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    r_mask = r_offs < R

    k_base = b * sk_b + r_offs[:, None] * sk_l + h * D64
    v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64

    kp_raw = tl.load(k_all_ptr + k_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    sk = kp_raw * tl.sigmoid(kp_raw)
    rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk * sk, axis=1)), 1e-6)
    kp_f = tl.where(r_mask[:, None], (sk * rstd_k[:, None]).to(GEMM_DT).to(tl.float32), 0.0)

    vp_c = tl.load(v_all_ptr + v_base + c_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    vp_c = tl.where(r_mask[:, None], vp_c, 0.0)

    s_tile = tl.dot(tl.trans(kp_f), vp_c, input_precision="ieee") * (1.0 / tl.full((), R, tl.float32))
    out_off = bh * (D64 * D64) + d_offs[:, None] * D64 + c_offs[None, :]
    if HAS_INIT:
        s_tile += tl.load(init_ptr + out_off).to(tl.float32)
    tl.store(eff_init_ptr + out_off, s_tile)


@triton.jit
def _gdn2_prefix_readout_fwd_kernel(
    q_all_ptr, v_all_ptr, sf_ptr, w_ptr, ds_ptr, out_ptr,
    sq_b, sq_l, sv_b, sv_l, so_b,
    R,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    R_PAD: tl.constexpr,
    eps: tl.constexpr,
    PREC: tl.constexpr,
    GEMM_DT: tl.constexpr,
):
    """1-launch prefix readout + RMSNorm + skip writing directly into `out_4d[:, :R]`!"""
    bh = tl.program_id(0).to(tl.int64)
    H64 = tl.full((), H, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)
    D64 = 2 * HD64
    b = bh // H64
    h = bh % H64

    r_offs = tl.arange(0, R_PAD).to(tl.int64)
    hd_offs = tl.arange(0, HALF_D).to(tl.int64)
    d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
    r_mask = r_offs < R

    q_base = b * sq_b + r_offs[:, None] * sq_l + h * D64
    v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
    o_base = b * so_b + r_offs[:, None] * (H64 * D64) + h * D64
    sf_base = bh * (D64 * D64)

    qp_raw = tl.load(q_all_ptr + q_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    sq = qp_raw * tl.sigmoid(qp_raw)
    rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq * sq, axis=1)), 1e-6)
    qp_g = tl.where(r_mask[:, None], sq * rstd_q[:, None], 0.0).to(GEMM_DT)

    sf1 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(GEMM_DT)
    sf2 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(GEMM_DT)
    om1 = tl.dot(qp_g, sf1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
    om2 = tl.dot(qp_g, sf2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

    v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    ds = tl.load(ds_ptr + h).to(tl.float32)
    wn1 = tl.load(w_ptr + hd_offs).to(tl.float32)
    wn2 = tl.load(w_ptr + HD64 + hd_offs).to(tl.float32)

    z1 = om1 + ds * v1
    z2 = om2 + ds * v2
    rstd = tl.math.rsqrt((tl.sum(z1 * z1 + z2 * z2, axis=1)) / (2 * HALF_D) + eps)
    tl.store(out_ptr + o_base + hd_offs[None, :], z1 * rstd[:, None] * wn1[None, :], mask=r_mask[:, None])
    tl.store(out_ptr + o_base + HD64 + hd_offs[None, :], z2 * rstd[:, None] * wn2[None, :], mask=r_mask[:, None])


@triton.jit
def _gdn2_prefix_readout_bwd_kernel(
    q_all_ptr, v_all_ptr, sf_ptr, w_ptr, ds_ptr, dy_ptr, dsf_ext_ptr,
    dq_all_ptr, dv_pre_skip_ptr, dsf_tot_ptr, dw_pre_part_ptr, dds_pre_part_ptr,
    sq_b, sq_l, sv_b, sv_l, sdy_b, sdy_l, sdq_b,
    R,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    R_PAD: tl.constexpr,
    eps: tl.constexpr,
    HAS_DSF_EXT: tl.constexpr,
    PREC: tl.constexpr,
    GEMM_DT: tl.constexpr,
):
    """1-launch prefix readout backward writing `dq_all[:, :R]` & `dS_fin_tot` directly!"""
    bh = tl.program_id(0).to(tl.int64)
    H64 = tl.full((), H, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)
    D64 = 2 * HD64
    b = bh // H64
    h = bh % H64

    r_offs = tl.arange(0, R_PAD).to(tl.int64)
    hd_offs = tl.arange(0, HALF_D).to(tl.int64)
    d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
    r_mask = r_offs < R

    q_base = b * sq_b + r_offs[:, None] * sq_l + h * D64
    v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
    dy_base = b * sdy_b + r_offs[:, None] * sdy_l + h * D64
    dq_base = b * sdq_b + r_offs[:, None] * (H64 * D64) + h * D64
    dvp_base = (b * R + r_offs[:, None]) * (H64 * D64) + h * D64
    sf_base = bh * (D64 * D64)

    qp_raw = tl.load(q_all_ptr + q_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    sig_q = tl.sigmoid(qp_raw)
    sq = qp_raw * sig_q
    rstd_q = 1.0 / tl.maximum(tl.sqrt(tl.sum(sq * sq, axis=1)), 1e-6)
    uq = sq * rstd_q[:, None]
    qp_g = tl.where(r_mask[:, None], uq, 0.0).to(GEMM_DT)

    sf1 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(GEMM_DT)
    sf2 = tl.load(sf_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(GEMM_DT)
    om1 = tl.dot(qp_g, sf1, input_precision=PREC).to(GEMM_DT).to(tl.float32)
    om2 = tl.dot(qp_g, sf2, input_precision=PREC).to(GEMM_DT).to(tl.float32)

    v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    ds = tl.load(ds_ptr + h).to(tl.float32)
    wn1 = tl.load(w_ptr + hd_offs).to(tl.float32)
    wn2 = tl.load(w_ptr + HD64 + hd_offs).to(tl.float32)

    z1 = om1 + ds * v1
    z2 = om2 + ds * v2
    rstd = tl.math.rsqrt((tl.sum(z1 * z1 + z2 * z2, axis=1)) / (2 * HALF_D) + eps)
    zh1 = tl.where(r_mask[:, None], z1 * rstd[:, None], 0.0)
    zh2 = tl.where(r_mask[:, None], z2 * rstd[:, None], 0.0)

    dy1 = tl.load(dy_ptr + dy_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    dy2 = tl.load(dy_ptr + dy_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)

    tl.store(dw_pre_part_ptr + bh * D64 + hd_offs, tl.sum(dy1 * zh1, axis=0))
    tl.store(dw_pre_part_ptr + bh * D64 + HD64 + hd_offs, tl.sum(dy2 * zh2, axis=0))

    wdy1 = dy1 * wn1[None, :]
    wdy2 = dy2 * wn2[None, :]
    c = tl.sum(wdy1 * zh1 + wdy2 * zh2, axis=1) / (2 * HALF_D)
    dz1 = tl.where(r_mask[:, None], (wdy1 - zh1 * c[:, None]) * rstd[:, None], 0.0)
    dz2 = tl.where(r_mask[:, None], (wdy2 - zh2 * c[:, None]) * rstd[:, None], 0.0)

    tl.store(dds_pre_part_ptr + bh, tl.sum(dz1 * v1 + dz2 * v2))
    tl.store(dv_pre_skip_ptr + dvp_base + hd_offs[None, :], dz1 * ds, mask=r_mask[:, None])
    tl.store(dv_pre_skip_ptr + dvp_base + HD64 + hd_offs[None, :], dz2 * ds, mask=r_mask[:, None])

    dz1_g = dz1.to(GEMM_DT)
    dz2_g = dz2.to(GEMM_DT)

    # dS_fin_pre = qp_g^T @ dz_g (+ dS_fin_ext)
    dsf1 = tl.dot(tl.trans(qp_g), dz1_g, input_precision=PREC)
    dsf2 = tl.dot(tl.trans(qp_g), dz2_g, input_precision=PREC)
    if HAS_DSF_EXT:
        dsf1 += tl.load(dsf_ext_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(tl.float32)
        dsf2 += tl.load(dsf_ext_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(tl.float32)
    tl.store(dsf_tot_ptr + sf_base + d_offs[:, None] * D64 + hd_offs[None, :], dsf1)
    tl.store(dsf_tot_ptr + sf_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :], dsf2)

    # dqp = dz_g @ sf^T -> silu + l2norm backward directly into dq_all[:, :R]!
    dqp = tl.dot(dz1_g, tl.trans(sf1), input_precision=PREC) + tl.dot(dz2_g, tl.trans(sf2), input_precision=PREC)
    dot_q = tl.where(rstd_q < 999999.0, tl.sum(dqp * uq, axis=1), 0.0)
    dsq = (dqp - uq * dot_q[:, None]) * rstd_q[:, None]
    dq = dsq * (sig_q * (1.0 + qp_raw * (1.0 - sig_q)))
    tl.store(dq_all_ptr + dq_base + d_offs[None, :], dq, mask=r_mask[:, None])


@triton.jit
def _gdn2_prefix_s_pre_bwd_kernel(
    k_all_ptr, v_all_ptr, d_eff_init_ptr, dv_pre_skip_ptr,
    dk_all_ptr, dv_all_ptr,
    sk_b, sk_l, sv_b, sv_l, sdk_b, sdv_b,
    R,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    R_PAD: tl.constexpr,
    GEMM_DT: tl.constexpr,
):
    """1-launch prefix `s_pre` backward writing `dk_all[:, :R]` and `dv_all[:, :R]` directly!"""
    bh = tl.program_id(0).to(tl.int64)
    H64 = tl.full((), H, tl.int64)
    HD64 = tl.full((), HALF_D, tl.int64)
    D64 = 2 * HD64
    b = bh // H64
    h = bh % H64

    r_offs = tl.arange(0, R_PAD).to(tl.int64)
    hd_offs = tl.arange(0, HALF_D).to(tl.int64)
    d_offs = tl.arange(0, 2 * HALF_D).to(tl.int64)
    r_mask = r_offs < R

    k_base = b * sk_b + r_offs[:, None] * sk_l + h * D64
    v_base = b * sv_b + r_offs[:, None] * sv_l + h * D64
    dk_base = b * sdk_b + r_offs[:, None] * (H64 * D64) + h * D64
    dv_base = b * sdv_b + r_offs[:, None] * (H64 * D64) + h * D64
    dvp_base = (b * R + r_offs[:, None]) * (H64 * D64) + h * D64
    ds_base = bh * (D64 * D64)

    kp_raw = tl.load(k_all_ptr + k_base + d_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    sig_k = tl.sigmoid(kp_raw)
    sk = kp_raw * sig_k
    rstd_k = 1.0 / tl.maximum(tl.sqrt(tl.sum(sk * sk, axis=1)), 1e-6)
    uk = sk * rstd_k[:, None]
    kp_f = tl.where(r_mask[:, None], uk.to(GEMM_DT).to(tl.float32), 0.0)

    v1 = tl.load(v_all_ptr + v_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    v2 = tl.load(v_all_ptr + v_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(GEMM_DT).to(tl.float32)
    v1 = tl.where(r_mask[:, None], v1, 0.0)
    v2 = tl.where(r_mask[:, None], v2, 0.0)

    inv_r = 1.0 / tl.full((), R, tl.float32)
    ds1 = tl.load(d_eff_init_ptr + ds_base + d_offs[:, None] * D64 + hd_offs[None, :]).to(tl.float32) * inv_r
    ds2 = tl.load(d_eff_init_ptr + ds_base + d_offs[:, None] * D64 + HD64 + hd_offs[None, :]).to(tl.float32) * inv_r

    # dvp = dv_pre_skip + kp_f @ d_s_pre -> store directly to dv_all[:, :R]!
    dvp1 = tl.dot(kp_f, ds1, input_precision="ieee") + tl.load(dv_pre_skip_ptr + dvp_base + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    dvp2 = tl.dot(kp_f, ds2, input_precision="ieee") + tl.load(dv_pre_skip_ptr + dvp_base + HD64 + hd_offs[None, :], mask=r_mask[:, None], other=0.0).to(tl.float32)
    tl.store(dv_all_ptr + dv_base + hd_offs[None, :], dvp1, mask=r_mask[:, None])
    tl.store(dv_all_ptr + dv_base + HD64 + hd_offs[None, :], dvp2, mask=r_mask[:, None])

    # dkp = vp_f @ d_s_pre^T -> silu + l2norm backward directly into dk_all[:, :R]!
    dkp = tl.dot(v1, tl.trans(ds1), input_precision="ieee") + tl.dot(v2, tl.trans(ds2), input_precision="ieee")
    dot_k = tl.where(rstd_k < 999999.0, tl.sum(dkp * uk, axis=1), 0.0)
    dsk = (dkp - uk * dot_k[:, None]) * rstd_k[:, None]
    dk = dsk * (sig_k * (1.0 + kp_raw * (1.0 - sig_k)))
    tl.store(dk_all_ptr + dk_base + d_offs[None, :], dk, mask=r_mask[:, None])


def _triton_dtype(dt: torch.dtype):
    if dt == torch.bfloat16:
        return tl.bfloat16
    if dt == torch.float16:
        return tl.float16
    return tl.float32


@triton.jit
def _gdn2_out_norm_skip_full_fwd_kernel(
    om_ptr,                         # [B, T, H, N, D] contiguous
    v_all_ptr,                      # [B, R + T*N, H, D]
    w_ptr,                          # [D] FP32
    ds_ptr,                         # [H] FP32
    out_ptr,                        # [B, R + T*N, H, D] contiguous (writes spatial at offset R!)
    rstd_ptr,                       # [B*T*N, H] FP32
    sv_b, sv_l, so_b,
    R, T, N,
    H: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), D, tl.int64)

    b = bt // T64
    t = bt % T64

    n_offs = pid_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    n_mask = n_offs < N64
    d_mask = d_offs < D64
    m = n_mask[:, None] & d_mask[None, :]

    tn_offs = t * N64 + n_offs
    l_offs = R64 + tn_offs
    btn_offs = bt * N64 + n_offs
    wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    v_b_base = b * sv_b + l_offs[:, None] * sv_l
    out_b_base = b * so_b + l_offs[:, None] * (H64 * D64)

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            om_base = (bt * H64 + h64) * (N64 * D64) + n_offs[:, None] * D64
            v_base = v_b_base + h64 * D64
            out_base = out_b_base + h64 * D64

            om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            vs = tl.load(v_all_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
            ds = tl.load(ds_ptr + h64).to(tl.float32)

            z = om + ds * vs
            rstd = tl.math.rsqrt(tl.sum(z * z, axis=1) / D + eps)
            tl.store(rstd_ptr + btn_offs * H64 + h64, rstd, mask=n_mask)
            y = z * rstd[:, None] * wn[None, :]
            tl.store(out_ptr + out_base + d_offs[None, :], y, mask=m)


@triton.jit
def _gdn2_out_norm_skip_full_bwd_kernel(
    om_ptr, v_all_ptr, w_ptr, ds_ptr, dy_ptr, rstd_ptr,
    dom_ptr, dv_all_ptr, dw_part_ptr, dds_part_ptr,
    sv_b, sv_l, sdy_b, sdy_l, sdv_b,
    R, T, N, N_TILES, N_SPLITS_N, N_H_TILES, BT,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N_TOK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Writes `dv_skip` DIRECTLY into `dv_all[:, R:]` (at offset R) — zero intermediate `dv_skip`!"""
    pid_ns = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)

    R64 = tl.full((), R, tl.int64)
    T64 = tl.full((), T, tl.int64)
    N64 = tl.full((), N, tl.int64)
    H64 = tl.full((), H, tl.int64)
    D64 = tl.full((), D, tl.int64)
    BT64 = tl.full((), BT, tl.int64)
    NH64 = tl.full((), N_H_TILES, tl.int64)

    b = bt // T64
    t = bt % T64

    d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D64
    wn = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for dh in tl.static_range(BLOCK_H):
        h = pid_h * BLOCK_H + dh
        if h < H:
            h64 = tl.full((), 1, tl.int64) * h
            ds = tl.load(ds_ptr + h64).to(tl.float32)
            dds_h = tl.zeros((), dtype=tl.float32)
            om_head_base = (bt * H64 + h64) * (N64 * D64)

            for tile_n in range(pid_ns, N_TILES, N_SPLITS_N):
                n_offs = tl.full((), 1, tl.int64) * tile_n * BLOCK_N_TOK + tl.arange(0, BLOCK_N_TOK).to(tl.int64)
                n_mask = n_offs < N64
                m = n_mask[:, None] & d_mask[None, :]
                tn_offs = t * N64 + n_offs
                l_offs = R64 + tn_offs
                btn_offs = bt * N64 + n_offs

                om_base = om_head_base + n_offs[:, None] * D64
                v_base = b * sv_b + l_offs[:, None] * sv_l + h64 * D64
                dy_base = b * sdy_b + l_offs[:, None] * sdy_l + h64 * D64
                dv_base = b * sdv_b + l_offs[:, None] * (H64 * D64) + h64 * D64

                om = tl.load(om_ptr + om_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                vs = tl.load(v_all_ptr + v_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                dy = tl.load(dy_ptr + dy_base + d_offs[None, :], mask=m, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + btn_offs * H64 + h64, mask=n_mask, other=0.0).to(tl.float32)

                z = om + ds * vs
                zh = z * rstd[:, None]
                dw_acc += tl.sum(tl.where(m, dy * zh, 0.0), axis=0)
                wdy = dy * wn[None, :]
                c = tl.sum(wdy * zh, axis=1) / D
                dz = (wdy - zh * c[:, None]) * rstd[:, None]
                dds_h += tl.sum(tl.where(m, dz * vs, 0.0))

                tl.store(dom_ptr + om_base + d_offs[None, :], dz, mask=m)
                tl.store(dv_all_ptr + dv_base + d_offs[None, :], dz * ds, mask=m)

            tl.store(dds_part_ptr + (pid_ns * BT64 + bt) * H64 + h64, dds_h)

    prog_id = (pid_ns * BT64 + bt) * NH64 + pid_h
    tl.store(dw_part_ptr + prog_id * D64 + d_offs, dw_acc, mask=d_mask)


# =============================================================================
# 5. End-to-End Fused GDN2 Core Op (Zero-Copy Prefix Fwd+Bwd, Symmetric G Bwd!)
# =============================================================================
def _gdn2_core_fwd_impl(
    q_all: torch.Tensor,         # [B, R + T*N, H, D]
    k_all: torch.Tensor,         # [B, R + T*N, H, D]
    v_all: torch.Tensor,         # [B, R + T*N, H, D]
    sqrt_pi: torch.Tensor,       # [B, T, N, H] fp32
    a_t: torch.Tensor,           # [B, T, H, D] fp32
    sb_t: torch.Tensor,          # [B, T, H, D] fp32
    w_t: torch.Tensor,           # [B, T, H, D] fp32
    o_norm_w: torch.Tensor,      # [D]
    d_skip: torch.Tensor,        # [H]
    cos: torch.Tensor,           # [T*N, D//2] fp32
    sin: torch.Tensor,           # [T*N, D//2] fp32
    init_state: torch.Tensor,    # [B, H, D, D] or empty
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,  # 0: out_4d [B, R + T*N, H, D]
    torch.Tensor,  # 1: S_final [B, H, D, D] fp32
    # Compact saved state ONLY (zero 128 MiB q_f / k_w / v_w / o_mem saved -> -512 MiB/layer!):
    torch.Tensor,  # 2: rstd_q [B*T*N, H]
    torch.Tensor,  # 3: rstd_k [B*T*N, H]
    torch.Tensor,  # 4: G [B, T, H, D, D]
    torch.Tensor,  # 5: U [B, T, H, D, D]
    torch.Tensor,  # 6: S_all [B, T, H, D, D]
    torch.Tensor,  # 7: rstd_o [B*T*N, H]
    torch.Tensor,  # 8: eff_init [B, H, D, D] fp32 (or empty)
]:
    B, L, H, D = q_all.shape
    HALF_D = D // 2
    dev = q_all.device

    # Honor CUDA autocast for GEMMs if caller passed FP32 under autocast(bf16)
    if q_all.is_cuda and torch.is_autocast_enabled("cuda"):
        gemm_dtype = torch.get_autocast_dtype("cuda")
    else:
        gemm_dtype = q_all.dtype

    inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
    qc = q_all if inner_ok(q_all) else q_all.contiguous()
    kc = k_all if inner_ok(k_all) else k_all.contiguous()
    vc = v_all if inner_ok(v_all) else v_all.contiguous()
    spic = sqrt_pi.float().contiguous()
    cosc = cos.float().contiguous()
    sinc = sin.float().contiguous()
    ac = a_t.float().contiguous()
    sbc = sb_t.float().contiguous()
    wc = w_t.float().contiguous()
    onw_f = o_norm_w.float().contiguous()
    ds_f = d_skip.float().contiguous()

    # 1. Zero-copy spatial QKV prep
    q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
    k_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
    v_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
    rstd_q = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
    rstd_k = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)

    BLOCK_N_TOK = 16
    BLOCK_H = min(2, triton.next_power_of_2(H))
    BLOCK_HD = triton.next_power_of_2(HALF_D)
    grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), B * T)
    _gdn2_qkv_prep_full_fwd_kernel[grid_qkv](
        qc, kc, vc, spic, cosc, sinc,
        q_f, k_w, v_w, rstd_q, rstd_k,
        qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )

    # 2. Batched Tensor-Core frame summaries G = K_w^T K_w, U = K_w^T V_w -> free k_w, v_w immediately!
    k_w_t = k_w.transpose(-1, -2)
    G = torch.matmul(k_w_t, k_w)
    U = torch.matmul(k_w_t, v_w)
    del k_w, k_w_t, v_w

    # 3. Prefix init_state seeding (1-launch Triton fast path for 1 <= R <= 32, D >= 32!)
    eff_has_init = has_init or (R > 0)
    prec = _dot_prec(gemm_dtype)
    g_dt = _triton_dtype(gemm_dtype)
    if R > 0:
        if R <= 32 and D >= 32:
            eff_init = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
            R_PAD = 16 if R <= 16 else 32
            BLOCK_C = min(32, D)
            init_arg_k = init_state.float().contiguous() if has_init else eff_init
            _gdn2_prefix_s_pre_fwd_kernel[(D // BLOCK_C, B * H)](
                kc, vc, init_arg_k, eff_init,
                kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), R,
                H=H, D=D, R_PAD=R_PAD, BLOCK_C=BLOCK_C,
                HAS_INIT=has_init, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            with torch.no_grad():
                kp_raw = kc[:, :R].float()
                kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                kp = kp_norm.permute(0, 2, 1, 3)
                vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
                s_pre = torch.matmul(kp.float().transpose(-1, -2), vp_f) / float(R)
                eff_init = (init_state.float() + s_pre) if has_init else s_pre
    elif has_init:
        eff_init = init_state.float().contiguous()
    else:
        eff_init = torch.empty((1,), device=dev, dtype=torch.float32)

    # 4. Direct Triton bidirectional WY state scan
    S_all = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
    S_final = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
    BLOCK_N_SCAN = min(32, D)
    grid_scan = (triton.cdiv(D, BLOCK_N_SCAN), B * H)
    if D == 128:
        _gdn2_state_scan_fwd_d128_kernel[grid_scan](
            G, U, ac, sbc, wc, eff_init, S_all, S_final,
            T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
        )
    else:
        _gdn2_state_scan_fwd_small_kernel[grid_scan](
            G, U, ac, sbc, wc, eff_init, S_all, S_final,
            T, H, int(n_fwd_heads), D=D, HAS_INIT=eff_has_init, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
        )

    # 5. Batched Tensor-Core readout + Zero-Copy Output Norm-Skip -> free q_f, o_mem immediately!
    o_mem = torch.matmul(q_f, S_all)  # [B, T, H, N, D]
    del q_f
    out_4d = torch.empty((B, L, H, D), device=dev, dtype=gemm_dtype)

    if R > 0:
        if R <= 32 and D >= 32:
            R_PAD = 16 if R <= 16 else 32
            _gdn2_prefix_readout_fwd_kernel[(B * H,)](
                qc, vc, S_final, onw_f, ds_f, out_4d,
                qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), out_4d.stride(0), R,
                H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                PREC=prec, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            with torch.no_grad():
                qp_raw = qc[:, :R].float()
                qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
                qp = qp_norm.permute(0, 2, 1, 3)
                vp = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                o_pre_mem = torch.matmul(qp, S_final.to(dtype=gemm_dtype))
                z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
                rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
                o_pre_4d = (z_pre * rstd_pre * onw_f).to(dtype=gemm_dtype).permute(0, 2, 1, 3)
                out_4d[:, :R].copy_(o_pre_4d)

    rstd_o = torch.empty((B * T * N, H), device=dev, dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    _gdn2_out_norm_skip_full_fwd_kernel[grid_qkv](
        o_mem, vc, onw_f, ds_f, out_4d, rstd_o,
        vc.stride(0), vc.stride(1), out_4d.stride(0), R, T, N,
        H=H, D=D, eps=rms_norm_eps,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    del o_mem

    return out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init


def _silu_l2norm_bwd_fp32(x_raw: torch.Tensor, du: torch.Tensor) -> torch.Tensor:
    """Exact closed-form backward of `F.normalize(F.silu(x_raw), p=2, dim=-1, eps=1e-6)`."""
    sig = torch.sigmoid(x_raw)
    sx = x_raw * sig
    nrm = sx.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    u = sx / nrm
    dot = torch.where(nrm > 1e-6, (du * u).sum(dim=-1, keepdim=True), torch.zeros_like(nrm))
    dsx = (du - u * dot) / nrm
    return dsx * (sig * (1.0 + x_raw * (1.0 - sig)))


def _gdn2_core_bwd_impl(
    dy_4d: torch.Tensor,         # [B, R + T*N, H, D]
    dS_fin_ext: torch.Tensor,    # [B, H, D, D] fp32 (or empty if not has_dS_fin_ext)
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor,  # dq_all [B, L, H, D]
    torch.Tensor,  # dk_all [B, L, H, D]
    torch.Tensor,  # dv_all [B, L, H, D]
    torch.Tensor,  # dspi [B, T, N, H]
    torch.Tensor,  # da [B, T, H, D]
    torch.Tensor,  # dsb [B, T, H, D]
    torch.Tensor,  # dw [B, T, H, D]
    torch.Tensor,  # d_o_norm_w [D]
    torch.Tensor,  # d_d_skip [H]
    torch.Tensor,  # d_init [B, H, D, D] (or empty)
]:
    B, L, H, D = q_all.shape
    HALF_D = D // 2
    BT = B * T
    BTH = BT * H
    dev = q_all.device
    gemm_dtype = G.dtype
    prec = _dot_prec(gemm_dtype)
    g_dt = _triton_dtype(gemm_dtype)

    inner_ok = lambda t: (t.stride(3) == 1 and t.stride(2) == D)
    qc = q_all if inner_ok(q_all) else q_all.contiguous()
    kc = k_all if inner_ok(k_all) else k_all.contiguous()
    vc = v_all if inner_ok(v_all) else v_all.contiguous()
    dyc = dy_4d if inner_ok(dy_4d) else dy_4d.contiguous()
    spic = sqrt_pi.float().contiguous()
    cosc = cos.float().contiguous()
    sinc = sin.float().contiguous()
    ac = a_t.float().contiguous()
    sbc = sb_t.float().contiguous()
    wc = w_t.float().contiguous()
    onw_f = o_norm_w.float().contiguous()
    ds_f = d_skip.float().contiguous()

    BLOCK_N_TOK = 16
    BLOCK_H = min(2, triton.next_power_of_2(H))
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_HD = triton.next_power_of_2(HALF_D)
    grid_qkv = (triton.cdiv(N, BLOCK_N_TOK), triton.cdiv(H, BLOCK_H), BT)

    # 1. Recompute q_f & o_mem (~90 us total, saves 256 MiB!) -> spatial out_norm_skip backward!
    q_f = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
    _gdn2_q_recompute_fwd_kernel[grid_qkv](
        qc, rstd_q, cosc, sinc, q_f,
        qc.stride(0), qc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    o_mem = torch.matmul(q_f, S_all)

    dom = torch.empty_like(o_mem)
    dv_all = torch.empty((B, L, H, D), device=dev, dtype=v_all.dtype)
    n_tiles = triton.cdiv(N, BLOCK_N_TOK)
    n_h_tiles = triton.cdiv(H, BLOCK_H)
    n_splits_n = min(n_tiles, max(1, 592 // max(1, BT * n_h_tiles)))
    dw_part = torch.empty((n_splits_n * BT * n_h_tiles, D), device=dev, dtype=torch.float32)
    dds_part = torch.empty((n_splits_n * BT, H), device=dev, dtype=torch.float32)

    _gdn2_out_norm_skip_full_bwd_kernel[(n_splits_n, n_h_tiles, BT)](
        o_mem, vc, onw_f, ds_f, dyc, rstd_o,
        dom, dv_all, dw_part, dds_part,
        vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dv_all.stride(0),
        R, T, N, n_tiles, n_splits_n, n_h_tiles, BT,
        H=H, D=D, BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_D=BLOCK_D,
        num_warps=4,
    )
    del o_mem
    d_o_norm_w = dw_part.sum(dim=0)
    d_d_skip = dds_part.sum(dim=0)
    del dw_part, dds_part

    # 2. Readout GEMM backward -> free dom & q_f immediately -> compute dq_all[:, R:] & free dq_f!
    dS_all = torch.matmul(q_f.transpose(-1, -2), dom)
    del q_f
    dq_f = torch.matmul(dom, S_all.transpose(-1, -2))
    del dom

    dq_all = torch.empty((B, L, H, D), device=dev, dtype=q_all.dtype)
    _gdn2_q_prep_bwd_kernel[grid_qkv](
        qc, rstd_q, cosc, sinc, dq_f, dq_all,
        qc.stride(0), qc.stride(1), dq_all.stride(0), R, T, N,
        H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    del dq_f

    # 3. Prefix readout backward (writes dq_all[:, :R] and dS_fin_tot DIRECTLY in 1 launch!)
    if R > 0:
        if R <= 32 and D >= 32:
            R_PAD = 16 if R <= 16 else 32
            dv_pre_skip = torch.empty((B, R, H, D), device=dev, dtype=torch.float32)
            dS_fin_tot = torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
            dw_pre_part = torch.empty((B * H, D), device=dev, dtype=torch.float32)
            dds_pre_part = torch.empty((B, H), device=dev, dtype=torch.float32)
            dsf_ext_arg = dS_fin_ext.float().contiguous() if has_dS_fin_ext else dS_fin_tot
            _gdn2_prefix_readout_bwd_kernel[(B * H,)](
                qc, vc, S_final, onw_f, ds_f, dyc, dsf_ext_arg,
                dq_all, dv_pre_skip, dS_fin_tot, dw_pre_part, dds_pre_part,
                qc.stride(0), qc.stride(1), vc.stride(0), vc.stride(1), dyc.stride(0), dyc.stride(1), dq_all.stride(0), R,
                H=H, HALF_D=HALF_D, R_PAD=R_PAD, eps=rms_norm_eps,
                HAS_DSF_EXT=has_dS_fin_ext, PREC=prec, GEMM_DT=g_dt, num_warps=4,
            )
            d_o_norm_w = d_o_norm_w + dw_pre_part.sum(dim=0)
            d_d_skip = d_d_skip + dds_pre_part.sum(dim=0)
            del dw_pre_part, dds_pre_part
        else:
            qp_raw = qc[:, :R].float()
            vp_raw = vc[:, :R].to(dtype=gemm_dtype)
            qp_norm = F.normalize(F.silu(qp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
            qp = qp_norm.permute(0, 2, 1, 3)
            vp = vp_raw.permute(0, 2, 1, 3)
            sf_g = S_final.to(dtype=gemm_dtype)
            o_pre_mem = torch.matmul(qp, sf_g)
            z_pre = o_pre_mem.float() + ds_f.view(1, H, 1, 1) * vp.float()
            rstd_pre = torch.rsqrt(z_pre.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            zh_pre = z_pre * rstd_pre

            dy_pre = dyc[:, :R].permute(0, 2, 1, 3).float()
            dw_pre = (dy_pre * zh_pre).sum(dim=(0, 1, 2))
            wdy_pre = dy_pre * onw_f
            dz_pre = (wdy_pre - zh_pre * (wdy_pre * zh_pre).mean(dim=-1, keepdim=True)) * rstd_pre
            dds_pre = (dz_pre * vp.float()).sum(dim=(0, 2, 3))
            dv_pre_skip = (dz_pre * ds_f.view(1, H, 1, 1)).permute(0, 2, 1, 3)

            dz_pre_g = dz_pre.to(dtype=gemm_dtype)
            dqp_perm = torch.matmul(dz_pre_g, sf_g.transpose(-1, -2)).float()
            dS_fin_pre = torch.matmul(qp.transpose(-1, -2), dz_pre_g).float()
            dq_pre = _silu_l2norm_bwd_fp32(qp_raw, dqp_perm.permute(0, 2, 1, 3))

            dq_all[:, :R].copy_(dq_pre.to(dtype=q_all.dtype))
            d_o_norm_w = d_o_norm_w + dw_pre
            d_d_skip = d_d_skip + dds_pre
            dS_fin_tot = (dS_fin_pre + dS_fin_ext.float()) if has_dS_fin_ext else dS_fin_pre
        has_ds_fin_scan = True
    else:
        dv_pre_skip = None
        dS_fin_tot = dS_fin_ext.float().contiguous() if has_dS_fin_ext else torch.empty((1,), device=dev, dtype=torch.float32)
        has_ds_fin_scan = has_dS_fin_ext

    # 4. State scan backward (direct Triton kernel)
    eff_has_init = has_init or (R > 0)
    BLOCK_N_SCAN = min(32, D)
    n_col_tiles = triton.cdiv(D, BLOCK_N_SCAN)

    dU = torch.empty_like(U)
    P = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
    X = torch.empty((B, T, H, D, D), device=dev, dtype=gemm_dtype)
    da_part = torch.empty((B, T, H, n_col_tiles, D), device=dev, dtype=torch.float32)
    dsb_part = torch.empty((B, T, H, n_col_tiles, D), device=dev, dtype=torch.float32)
    dw = torch.empty((B, T, H, D), device=dev, dtype=torch.float32)
    d_eff_init = (
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32)
        if eff_has_init
        else torch.empty((1,), device=dev, dtype=torch.float32)
    )

    grid_scan = (n_col_tiles, B * H)
    if D == 128:
        _gdn2_state_scan_bwd_d128_kernel[grid_scan](
            G, U, ac, sbc, wc, eff_init, S_all, dS_all, dS_fin_tot,
            dU, P, X, da_part, dsb_part, dw, d_eff_init,
            T, H, int(n_fwd_heads), HAS_INIT=eff_has_init, HAS_DS_FIN=has_ds_fin_scan,
            N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
        )
    else:
        _gdn2_state_scan_bwd_small_kernel[grid_scan](
            G, U, ac, sbc, wc, eff_init, S_all, dS_all, dS_fin_tot,
            dU, P, X, da_part, dsb_part, dw, d_eff_init,
            T, H, int(n_fwd_heads), D=D, HAS_INIT=eff_has_init, HAS_DS_FIN=has_ds_fin_scan,
            N_COL_TILES=n_col_tiles, BLOCK_N=BLOCK_N_SCAN, PREC=prec, num_warps=4,
        )
    del dS_all, dS_fin_tot

    dG_3d = torch.bmm(P.reshape(BTH, D, D), X.reshape(BTH, D, D).transpose(-1, -2)).to(dtype=gemm_dtype)
    del P, X
    dG_sym_3d = -(dG_3d + dG_3d.transpose(-1, -2))
    del dG_3d
    da = da_part.sum(dim=-2)
    dsb = dsb_part.sum(dim=-2)
    del da_part, dsb_part

    # 5. Zero-extra-VRAM K/V backward with in-place `buf: dv_w -> v_w` buffer reuse!
    k_w = torch.empty((B, T, H, N, D), device=dev, dtype=gemm_dtype)
    _gdn2_k_recompute_fwd_kernel[grid_qkv](
        kc, spic, rstd_k, cosc, sinc, k_w,
        kc.stride(0), kc.stride(1), R, T, N, H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    k_w_3d = k_w.reshape(BTH, N, D)
    dU_3d = dU.reshape(BTH, D, D)

    # 5a. Compute dv_w into `buf`, accumulate dv_all[:, R:] += dv_w * spi, AND transform `buf` -> v_w IN-PLACE!
    buf_3d = torch.bmm(k_w_3d, dU_3d)
    dspi = torch.empty((B, T, N, H), device=dev, dtype=torch.float32)
    _gdn2_v_prep_bwd_accum_inplace_vw_kernel[grid_qkv](
        vc, spic, buf_3d, dv_all, dspi,
        vc.stride(0), vc.stride(1), dv_all.stride(0), R, T, N,
        H=H, HALF_D=HALF_D,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )

    # 5b. dk_w = k_w @ dG_sym + v_w @ dU^T (free k_w BEFORE baddbmm_, free buf_3d BEFORE dk_all!)
    dk_w_3d = torch.bmm(k_w_3d, dG_sym_3d)
    del k_w, k_w_3d, dG_sym_3d
    dk_w_3d.baddbmm_(buf_3d, dU_3d.transpose(-1, -2))
    del buf_3d, dU, dU_3d

    # 5c. K backward -> dk_all[:, R:] & dspi += ...
    dk_all = torch.empty((B, L, H, D), device=dev, dtype=k_all.dtype)
    _gdn2_k_prep_bwd_accum_spi_kernel[grid_qkv](
        kc, spic, rstd_k, cosc, sinc, dk_w_3d, dk_all, dspi,
        kc.stride(0), kc.stride(1), dk_all.stride(0), R, T, N,
        H=H, HALF_D=HALF_D, USE_ROPE=use_rope,
        BLOCK_N_TOK=BLOCK_N_TOK, BLOCK_H=BLOCK_H, BLOCK_HD=BLOCK_HD,
        num_warps=4,
    )
    del dk_w_3d

    # 6. Prefix s_pre backward (writes dk_all[:, :R] and dv_all[:, :R] DIRECTLY in 1 launch!)
    if R > 0:
        assert dv_pre_skip is not None
        if R <= 32 and D >= 32:
            R_PAD = 16 if R <= 16 else 32
            _gdn2_prefix_s_pre_bwd_kernel[(B * H,)](
                kc, vc, d_eff_init, dv_pre_skip, dk_all, dv_all,
                kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1), dk_all.stride(0), dv_all.stride(0), R,
                H=H, HALF_D=HALF_D, R_PAD=R_PAD, GEMM_DT=g_dt, num_warps=4,
            )
        else:
            kp_raw = kc[:, :R].float()
            kp_norm = F.normalize(F.silu(kp_raw), p=2.0, dim=-1, eps=1e-6).to(dtype=gemm_dtype)
            kp_f = kp_norm.permute(0, 2, 1, 3).float()
            vp_f = vc[:, :R].to(dtype=gemm_dtype).permute(0, 2, 1, 3).float()
            d_s_pre = d_eff_init * (1.0 / float(R))
            dkp_perm = torch.matmul(vp_f, d_s_pre.transpose(-1, -2))
            dvp_init = torch.matmul(kp_f, d_s_pre).permute(0, 2, 1, 3)
            dk_pre = _silu_l2norm_bwd_fp32(kp_raw, dkp_perm.permute(0, 2, 1, 3))
            dk_all[:, :R].copy_(dk_pre.to(dtype=k_all.dtype))
            dv_all[:, :R].copy_((dv_pre_skip + dvp_init).to(dtype=v_all.dtype))

    d_init_out = d_eff_init if has_init else torch.empty((1,), device=dev, dtype=torch.float32)
    return (
        dq_all,
        dk_all,
        dv_all,
        dspi,
        da,
        dsb,
        dw,
        d_o_norm_w.to(dtype=o_norm_w.dtype),
        d_d_skip.to(dtype=d_skip.dtype),
        d_init_out,
    )


class _GDN2CoreFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        sqrt_pi: torch.Tensor,
        a_t: torch.Tensor,
        sb_t: torch.Tensor,
        w_t: torch.Tensor,
        o_norm_w: torch.Tensor,
        d_skip: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        init_state: torch.Tensor,
        has_init: bool,
        R: int,
        T: int,
        N: int,
        n_fwd_heads: int,
        use_rope: bool,
        rms_norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_4d, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = _gdn2_core_fwd_impl(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        ctx.save_for_backward(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        )
        ctx.meta = (has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps)
        return out_4d, S_final

    @staticmethod
    def backward(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None):
        (
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        ) = ctx.saved_tensors
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps = ctx.meta
        dy_arg = dy_4d if dy_4d is not None else torch.zeros_like(q_all, dtype=G.dtype)
        has_dsf = dS_fin is not None
        dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_bwd_impl(
            dy_arg, dsf_arg, has_dsf,
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
            rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
            has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
        )
        return (
            dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
            (d_init if has_init else None),
            None, None, None, None, None, None, None,
        )


@torch.library.custom_op("gb300_gdn2::core_fwd", mutates_args=())
def _gdn2_core_fwd_op(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    init_state: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _gdn2_core_fwd_impl(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    )


@_gdn2_core_fwd_op.register_fake
def _gdn2_core_fwd_fake(
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, init_state,
    has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    B, L, H, D = q_all.shape
    dev = q_all.device
    dt = torch.get_autocast_dtype("cuda") if (q_all.is_cuda and torch.is_autocast_enabled("cuda")) else q_all.dtype
    eff_has_init = has_init or (R > 0)
    return (
        torch.empty((B, L, H, D), device=dev, dtype=dt),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B, T, H, D, D), device=dev, dtype=dt),
        torch.empty((B * T * N, H), device=dev, dtype=torch.float32),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if eff_has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


@torch.library.custom_op("gb300_gdn2::core_bwd", mutates_args=())
def _gdn2_core_bwd_op(
    dy_4d: torch.Tensor,
    dS_fin_ext: torch.Tensor,
    has_dS_fin_ext: bool,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sqrt_pi: torch.Tensor,
    a_t: torch.Tensor,
    sb_t: torch.Tensor,
    w_t: torch.Tensor,
    o_norm_w: torch.Tensor,
    d_skip: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rstd_q: torch.Tensor,
    rstd_k: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    S_all: torch.Tensor,
    S_final: torch.Tensor,
    rstd_o: torch.Tensor,
    eff_init: torch.Tensor,
    has_init: bool,
    R: int,
    T: int,
    N: int,
    n_fwd_heads: int,
    use_rope: bool,
    rms_norm_eps: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    return _gdn2_core_bwd_impl(
        dy_4d, dS_fin_ext, has_dS_fin_ext,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
    )


@_gdn2_core_bwd_op.register_fake
def _gdn2_core_bwd_fake(
    dy_4d, dS_fin_ext, has_dS_fin_ext, q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t,
    o_norm_w, d_skip, cos, sin, rstd_q, rstd_k, G, U, S_all, S_final,
    rstd_o, eff_init, has_init, R, T, N, n_fwd_heads, use_rope, rms_norm_eps,
):
    B, L, H, D = q_all.shape
    dev = q_all.device
    return (
        torch.empty_like(q_all),
        torch.empty_like(k_all),
        torch.empty_like(v_all),
        torch.empty((B, T, N, H), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty((B, T, H, D), device=dev, dtype=torch.float32),
        torch.empty_like(o_norm_w),
        torch.empty_like(d_skip),
        torch.empty((B, H, D, D), device=dev, dtype=torch.float32) if has_init else torch.empty((1,), device=dev, dtype=torch.float32),
    )


def _core_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin, _init, has_init, R, T, N, nf, ur, eps = inputs
    _out, S_final, rstd_q, rstd_k, G, U, S_all, rstd_o, eff_init = output
    ctx.save_for_backward(
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    )
    ctx.meta = (has_init, R, T, N, nf, ur, eps)


def _core_bwd(ctx: Any, dy_4d: torch.Tensor | None, dS_fin: torch.Tensor | None, *_unused: Any):
    (
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
    ) = ctx.saved_tensors
    has_init, R, T, N, nf, ur, eps = ctx.meta
    dy_arg = dy_4d if dy_4d is not None else torch.zeros_like(q_all, dtype=G.dtype)
    has_dsf = dS_fin is not None
    dsf_arg = dS_fin if has_dsf else torch.empty((1,), device=q_all.device, dtype=torch.float32)
    dq, dk, dv, dspi, da, dsb, dw, donw, dds, d_init = _gdn2_core_bwd_op(
        dy_arg, dsf_arg, has_dsf,
        q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, o_norm_w, d_skip, cos, sin,
        rstd_q, rstd_k, G, U, S_all, S_final, rstd_o, eff_init,
        has_init, R, T, N, nf, ur, eps,
    )
    return (
        dq, dk, dv, dspi, da, dsb, dw, donw, dds, None, None,
        (d_init if has_init else None),
        None, None, None, None, None, None, None,
    )


_gdn2_core_fwd_op.register_autograd(_core_bwd, setup_context=_core_setup_ctx)


# =============================================================================
# 6. Drop-In Patcher `patch_gdn2_fast(model)` (Stacks with `fp8_trunk` & `compile_stem`!)
# =============================================================================
# bb0530a (Gen 10A/10B) drift guard: upstream `FrameChunkGatedDeltaNet2._forward_from_qkv` natively dispatches
# the Blackwell Gluon sm103 core (`use_gluon_gdn2`) -> native Wave-6 (`cache_fwd_intermediates`) -> legacy core,
# plus `occ_logit`/`occ_logit_mid` occlusion-freeze and the NVFP4/MXFP8 `wo_fn` out-projection. Our lab paths
# mirror none of the Gluon/cache dispatch, so on such upstreams the patchers DELEGATE (install nothing and
# restore any stale lab override) instead of silently bypassing the faster upstream path.
_GDN2_LAB_SHIM_MODULES: frozenset[str] = frozenset({
    __name__,
    "gb300_speedup_lab.loss_corr.gdn2_core_wave6",
})


def gdn2_upstream_native_gen10() -> bool:
    """True when upstream GDN2 natively owns the fast path (Gluon sm103 + Wave-6 + occ-freeze + `wo_fn`)."""
    import inspect

    from second_opt.vos import gdn2 as _g

    if not hasattr(_g, "_GDN2CoreWave6Fn") or not callable(getattr(_g, "_get_gdn2_gluon_sm103", None)):
        return False
    try:
        pq = inspect.signature(FrameChunkGatedDeltaNet2._forward_from_qkv).parameters
        pf = inspect.signature(FrameChunkGatedDeltaNet2.forward).parameters
    except (TypeError, ValueError):
        return False
    return all(p in pq for p in ("occ_logit", "occ_logit_mid", "wo_fn")) and all(
        p in pf for p in ("occ_logit", "occ_logit_mid")
    )


def restore_upstream_gdn2_methods(mod: nn.Module) -> int:
    """Drop instance-level `forward`/`_forward_from_qkv` overrides installed by OUR lab GDN2 shims only."""
    restored = 0
    for attr in ("forward", "_forward_from_qkv"):
        bound = mod.__dict__.get(attr)
        if bound is None:
            continue
        fn = getattr(bound, "__func__", bound)
        if fn is getattr(type(mod), attr, None) or getattr(fn, "__module__", None) in _GDN2_LAB_SHIM_MODULES:
            del mod.__dict__[attr]
            restored += 1
    return restored


def _gdn2_needs_upstream(
    mixer: FrameChunkGatedDeltaNet2,
    occ_logit: torch.Tensor | None,
    occ_logit_mid: torch.Tensor | None,
) -> bool:
    """Features the lab GDN2 paths do NOT mirror bit-exactly -> must run the saved upstream method."""
    return (
        occ_logit is not None
        or occ_logit_mid is not None
        or bool(getattr(mixer, "use_occ_freeze", False))
        or bool(getattr(mixer, "use_m3", False))
    )


def _gdn2_delegate_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
    saved_attr: str,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int,
    frame_vis: torch.Tensor | None,
    occ_logit: torch.Tensor | None,
    occ_logit_mid: torch.Tensor | None,
    init_state: torch.Tensor | None,
    return_state: bool,
    wo_fn: Any,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    fn = getattr(mixer, saved_attr, None)
    if fn is None:
        fn = types.MethodType(type(mixer)._forward_from_qkv, mixer)
    kw: dict[str, Any] = dict(
        B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
        frame_vis=frame_vis, init_state=init_state, return_state=return_state,
    )
    # Only forward optional new-API kwargs when set, so an older upstream without them fails closed (TypeError)
    # rather than silently dropping occlusion-freeze / fused out-projection.
    if occ_logit is not None:
        kw["occ_logit"] = occ_logit
    if occ_logit_mid is not None:
        kw["occ_logit_mid"] = occ_logit_mid
    if wo_fn is not None:
        kw["wo_fn"] = wo_fn
    return fn(x_flat, q_flat, k_flat, v_flat, **kw)


def _gdn2_fast_post_qkv(
    mixer: FrameChunkGatedDeltaNet2,
    x_flat: torch.Tensor,
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    *,
    B: int,
    L: int,
    thw: tuple[int, int, int],
    is_5d: bool,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    wo_fn: Any = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if _gdn2_needs_upstream(mixer, occ_logit, occ_logit_mid):
        return _gdn2_delegate_post_qkv(
            mixer, "_orig_gdn2_fast_post_qkv", x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens, frame_vis=frame_vis,
            occ_logit=occ_logit, occ_logit_mid=occ_logit_mid, init_state=init_state,
            return_state=return_state, wo_fn=wo_fn,
        )
    T, H_sp, W_sp = int(thw[0]), int(thw[1]), int(thw[2])
    N = H_sp * W_sp
    R = int(n_prefix_tokens)
    H = mixer.n_heads
    D = mixer.head_dim

    can_fast = (
        (mixer.backend != "pytorch")
        and q_flat.is_cuda
        and q_flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and (D in (16, 32, 64, 128))
        and (D % 2 == 0)
    )
    if not can_fast:
        # Exact upstream post-QKV fallback on CPU / unsupported D (uses the PRE-PROJECTED q/k/v, so fused
        # NVFP4/MXFP8 QKV producers and `wo_fn` stay honoured instead of re-projecting x_flat).
        return _gdn2_delegate_post_qkv(
            mixer, "_orig_gdn2_fast_post_qkv", x_flat, q_flat, k_flat, v_flat,
            B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=R, frame_vis=frame_vis,
            occ_logit=None, occ_logit_mid=None, init_state=init_state,
            return_state=return_state, wo_fn=wo_fn,
        )

    compiling = torch.compiler.is_compiling()

    # 1. Zero-copy spatial mean pool
    if R > 0:
        x_pool = _gdn2_x_pool_fwd_op(x_flat, R, T, N) if compiling else _GDN2XPoolFn.apply(x_flat, R, T, N)
    else:
        x_pool = x_flat.view(B, T, N, x_flat.shape[-1]).mean(dim=2)

    # 2. Fused 1-launch Gate + Occlusion-Freezing Visibility
    raw_g = mixer.gate_up(F.silu(mixer.gate_down(x_pool)))  # [B, T, 3*H*D]
    pin_t0 = bool(mixer.pin_t0_vis and T > 0)
    if pin_t0 and T == 1:
        vis_in = torch.ones((B, 1), device=x_flat.device, dtype=torch.float32)
        if frame_vis is None and torch.is_grad_enabled():
            # Mirror upstream: touch vis_proj with zero weight so DDP(find_unused_parameters=False) never hangs at T=1.
            vis_in = vis_in + 0.0 * mixer.vis_proj(x_pool).reshape(B, 1).float()
        vis_is_logit = False
    elif frame_vis is not None:
        vis_in = frame_vis.reshape(B, T)
        vis_is_logit = False
    else:
        vis_in = mixer.vis_proj(x_pool).reshape(B, T)
        vis_is_logit = True

    if compiling:
        a_t, sb_t, w_t = _gdn2_gate_vis_fwd_op(raw_g, vis_in, H, D, pin_t0, vis_is_logit)
    else:
        a_t, sb_t, w_t = _GDN2GateVisFn.apply(raw_g, vis_in, H, D, pin_t0, vis_is_logit)

    # 3. Fused Zero-Copy Salience `softmax + sqrt_pi`
    sal_all = mixer.salience_proj(x_flat)  # [B, R + T*N, H]
    if compiling:
        sqrt_pi = _gdn2_sal_sqrt_pi_fwd_op(sal_all, R, T, N)
    else:
        sqrt_pi = _GDN2SalSqrtPiFn.apply(sal_all, R, T, N)

    # 4. Zero-Copy Full-Sequence GDN2 Core (QKV prep + G/U + WY Scan + Readout + OutNormSkip + In-Place dv!)
    q_all = q_flat.view(B, L, H, D)
    k_all = k_flat.view(B, L, H, D)
    v_all = v_flat.view(B, L, H, D)
    if mixer.use_2d_rope:
        cos, sin = mixer._get_rope(thw, x_flat.device, t_offset=0)
    else:
        cos = sin = torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    nf = mixer.n_fwd_heads if (mixer.bidirectional and T > 1) else H
    has_init = init_state is not None
    init_arg = init_state.float() if has_init else torch.empty((1,), device=x_flat.device, dtype=torch.float32)

    if compiling:
        out_4d, S_final = _gdn2_core_fwd_op(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, mixer.o_norm_w, mixer.d_skip,
            cos, sin, init_arg, has_init, R, T, N, nf, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
        )[:2]
    else:
        out_4d, S_final = _GDN2CoreFn.apply(
            q_all, k_all, v_all, sqrt_pi, a_t, sb_t, w_t, mixer.o_norm_w, mixer.d_skip,
            cos, sin, init_arg, has_init, R, T, N, nf, bool(mixer.use_2d_rope), float(mixer.rms_norm_eps),
        )

    o_flat = out_4d.reshape(B, L, mixer.d_attn)
    out = (wo_fn(o_flat) if wo_fn is not None else mixer.wo(o_flat)) if mixer.wo is not None else o_flat
    if is_5d:
        out_dim = mixer.d_model if mixer.wo is not None else mixer.d_attn
        out = out.view(B, T, H_sp, W_sp, out_dim)
    if return_state:
        return out, S_final
    return out


def _gdn2_fast_forward(
    self: FrameChunkGatedDeltaNet2,
    x: torch.Tensor,
    *,
    grid_thw: tuple[int, int, int] | None = None,
    n_prefix_tokens: int = 0,
    frame_vis: torch.Tensor | None = None,
    occ_logit: torch.Tensor | None = None,
    occ_logit_mid: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_state: bool = False,
    prompt_mask: torch.Tensor | None = None,
    conditioning: torch.Tensor | None = None,
    v0_resid: torch.Tensor | None = None,
    v_resid_lambda: torch.Tensor | float | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    del prompt_mask, conditioning, v0_resid, v_resid_lambda  # upstream also ignores these compat kwargs
    if (
        not x.is_cuda
        or self.backend == "pytorch"
        or self.head_dim not in (16, 32, 64, 128)
        or _gdn2_needs_upstream(self, occ_logit, occ_logit_mid)
    ):
        occ_kw: dict[str, Any] = {}
        if occ_logit is not None:
            occ_kw["occ_logit"] = occ_logit
        if occ_logit_mid is not None:
            occ_kw["occ_logit_mid"] = occ_logit_mid
        return self._orig_gdn2_forward(  # type: ignore[attr-defined]
            x,
            grid_thw=grid_thw,
            n_prefix_tokens=n_prefix_tokens,
            frame_vis=frame_vis,
            init_state=init_state,
            return_state=return_state,
            **occ_kw,
        )

    is_5d = x.ndim == 5
    R = int(n_prefix_tokens)
    if is_5d:
        B, T, H_sp, W_sp, C_in = x.shape
        N = H_sp * W_sp
        L = T * N
        x_flat = x.reshape(B, L, C_in)
        thw = (T, H_sp, W_sp)
        R = 0
    elif x.ndim == 3:
        B, L, C_in = x.shape
        if grid_thw is None:
            raise ValueError("grid_thw=(T, H, W) is required for 3D input [B, L, C]")
        T, H_sp, W_sp = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
        N = H_sp * W_sp
        if L != R + T * N:
            raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={grid_thw}")
        x_flat = x
        thw = (T, H_sp, W_sp)
    else:
        raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
    if C_in != self.d_in:
        raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

    q_flat = self.wq(x_flat)
    k_flat = self.wk(x_flat)
    v_flat = self.wv(x_flat)
    return _gdn2_fast_post_qkv(
        self, x_flat, q_flat, k_flat, v_flat,
        B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=R,
        frame_vis=frame_vis, init_state=init_state, return_state=return_state,
    )


def patch_gdn2_fast(model: nn.Module) -> int:
    """In-place drop-in patcher for all `FrameChunkGatedDeltaNet2` modules inside `model`.

    Installs BOTH `mixer.forward` (standalone path) AND `mixer._forward_from_qkv`
    (seamless stacking with `fp8_trunk` `P0-K3` `_gdn2_post_qkv`!) and marks
    `mixer._gdn2_fast_patched = True` (so `compile_stem`'s `_patch_gdn2_compiled_prologue`
    yields cleanly without overwriting). Returns the number of patched modules.

    bb0530a+ upstream (`gdn2_upstream_native_gen10()`): upstream ctor already sets `_gdn2_fast_patched=True`
    (-> 0 here). If that flag was cleared explicitly, the module is still covered by DELEGATION: no lab
    override is installed (any stale lab override is removed) so upstream's Gluon sm103 / Wave-6 /
    occ-freeze / `wo_fn` dispatch runs, and it is counted with `_gdn2_fast_delegated_upstream=True`.
    """
    native = gdn2_upstream_native_gen10()
    patched = 0
    for mod in model.modules():
        if isinstance(mod, FrameChunkGatedDeltaNet2):
            if native:
                # Native check FIRST (#1378 [P1-5]): a stale legacy install (marker already True) must still be
                # stripped so upstream's Gluon/W6/occ/`wo_fn` dispatch runs; pristine modules (ctor marker) -> 0.
                stripped = restore_upstream_gdn2_methods(mod)
                if getattr(mod, "_gdn2_fast_patched", False) and not stripped:
                    continue
                mod._gdn2_fast_patched = True  # type: ignore[attr-defined]
                mod._gdn2_fast_delegated_upstream = True  # type: ignore[attr-defined]
                patched += 1
                continue
            if getattr(mod, "_gdn2_fast_patched", False):
                continue
            mod._orig_gdn2_forward = mod.forward  # type: ignore[attr-defined]
            if hasattr(mod, "_forward_from_qkv"):
                mod._orig_gdn2_fast_post_qkv = mod._forward_from_qkv  # type: ignore[attr-defined]
            mod.forward = types.MethodType(_gdn2_fast_forward, mod)  # type: ignore[method-assign]

            def _bound_post_qkv(
                m: FrameChunkGatedDeltaNet2,
                x_flat: torch.Tensor,
                q_flat: torch.Tensor,
                k_flat: torch.Tensor,
                v_flat: torch.Tensor,
                *,
                B: int,
                L: int,
                thw: tuple[int, int, int],
                is_5d: bool,
                n_prefix_tokens: int = 0,
                frame_vis: torch.Tensor | None = None,
                occ_logit: torch.Tensor | None = None,
                occ_logit_mid: torch.Tensor | None = None,
                init_state: torch.Tensor | None = None,
                return_state: bool = False,
                wo_fn: Any = None,
            ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                # Full upstream signature: frame_vis/init_state/return_state were previously dropped here.
                return _gdn2_fast_post_qkv(
                    m, x_flat, q_flat, k_flat, v_flat,
                    B=B, L=L, thw=thw, is_5d=is_5d, n_prefix_tokens=n_prefix_tokens,
                    frame_vis=frame_vis, occ_logit=occ_logit, occ_logit_mid=occ_logit_mid,
                    init_state=init_state, return_state=return_state, wo_fn=wo_fn,
                )

            mod._forward_from_qkv = types.MethodType(_bound_post_qkv, mod)  # type: ignore[attr-defined]
            mod._gdn2_fast_patched = True  # type: ignore[attr-defined]
            if hasattr(mod, "_compiled_gates_and_salience"):
                delattr(mod, "_compiled_gates_and_salience")
            mod._gdn2_prologue_compiled = False  # type: ignore[attr-defined]
            patched += 1
    return patched


__all__ = [
    "gdn2_upstream_native_gen10",
    "patch_gdn2_fast",
    "restore_upstream_gdn2_methods",
]
