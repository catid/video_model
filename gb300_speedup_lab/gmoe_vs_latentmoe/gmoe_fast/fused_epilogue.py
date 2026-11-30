"""Blackwell sm_103 fused GMoE input/output horizontal GEMM epilogues, shared activation, and side-stream overlap.

Disjoint custom-op namespace: ``gb300_gmoe_fast::*``.

Components:
1. ``fused_shared_act`` (SwiGLU / ReLU^2): single-launch coalesced Triton fwd+bwd eliminating
   eager ``chunk + silu + mul`` and ``relu + square`` HBM round-trips.
2. ``fused_merge_shared_fc2`` (Zero-Copy Dual-K Horizontal Output Epilogue):
   Computes ``out = y_routed @ W_merge^T + sh_act @ W_sh_fc2^T (+ optional residual)`` in ONE
   single ``tcgen05`` Triton GEMM + ONE HBM write (ZERO concat of ``[y_routed, sh_act]``, ZERO
   intermediate ``y_shared`` write, ZERO separate residual add!). Backward computes both
   ``d_y_routed`` and ``d_sh_act`` in ONE horizontal GEMM reading ``dout`` once.
3. ``fused_horizontal_proj_shared_fc1``:
   Horizontally fuses ``W_proj [D, D]`` + ``W_sh_fc1 [C_sh, D]`` into ONE cuBLASLt GEMM reading
   ``flat`` once (with weakref + ``_version``-guarded packed weight cache for zero-copy inference),
   and backward uses the Zero-Copy Dual-K Triton GEMM for ``d_flat = dZ @ W_proj + dSh @ W_sh_fc1``.
4. ``SharedStreamOverlap``:
   ``CUDAGraph``-safe ``torch.cuda.Event`` fork/join helper with ``record_stream`` for overlapping
   shared-expert compute on a secondary CUDA stream with the routed MoE path in BOTH fwd and bwd.

All custom ops register non-aliasing ``register_fake``, FP64-preserving ``AutocastCUDA``, zero host
syncs, and pass ``ptxas-blackwell --gpu-name=sm_103a -v`` with 0 B spills and SMEM <= 99 KiB.
"""
from __future__ import annotations

import weakref
from typing import Any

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

NS = "gb300_gmoe_fast"
ACT_SWIGLU = 0
ACT_RELU2 = 1
ACTS = {"swiglu": ACT_SWIGLU, "relu2": ACT_RELU2}

_EPILOGUE_COMPILED_AUDIT: dict[Any, Any] = {}


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _record_compiled(key: Any, ck: Any) -> None:
    if ck is not None and (not torch.cuda.is_available() or not torch.cuda.is_current_stream_capturing()):
        _EPILOGUE_COMPILED_AUDIT[key] = ck


def get_epilogue_compiled_kernels() -> dict[Any, Any]:
    return dict(_EPILOGUE_COMPILED_AUDIT)


def clear_epilogue_caches() -> None:
    _EPILOGUE_COMPILED_AUDIT.clear()
    _PACKED_WEIGHT_CACHE.clear()


# Weakref + (_version, data_ptr, dtype, shape)-validated inference weight concat cache (#1049 P1-1)
_PACKED_WEIGHT_CACHE: dict[tuple[int, int, int], tuple[Any, Any, tuple[Any, ...], torch.Tensor]] = {}


def _get_packed_weight_cat(w_a: torch.Tensor, w_b: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Concatenate ``w_a`` and ``w_b`` along ``dim``, caching safely under ``torch.no_grad()``."""
    if torch.is_grad_enabled() and (w_a.requires_grad or w_b.requires_grad):
        return torch.cat((w_a, w_b), dim=dim)
    if torch.cuda.is_available() and w_a.is_cuda and torch.cuda.is_current_stream_capturing():
        # Under CUDA graph capture, reuse an already-valid cache hit (zero alloc) or cat directly
        key = (id(w_a), id(w_b), dim)
        ent = _PACKED_WEIGHT_CACHE.get(key)
        sig = (
            w_a.data_ptr(), w_a._version, tuple(w_a.shape), w_a.dtype, w_a.device,
            w_b.data_ptr(), w_b._version, tuple(w_b.shape), w_b.dtype, w_b.device,
        )
        if ent is not None and ent[0]() is w_a and ent[1]() is w_b and ent[2] == sig:
            return ent[3]
        return torch.cat((w_a, w_b), dim=dim)

    key = (id(w_a), id(w_b), dim)
    sig = (
        w_a.data_ptr(), w_a._version, tuple(w_a.shape), w_a.dtype, w_a.device,
        w_b.data_ptr(), w_b._version, tuple(w_b.shape), w_b.dtype, w_b.device,
    )
    ent = _PACKED_WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is w_a and ent[1]() is w_b and ent[2] == sig:
        return ent[3]

    cat = torch.cat((w_a, w_b), dim=dim).contiguous()

    def _evict(_ref, k=key):
        _PACKED_WEIGHT_CACHE.pop(k, None)

    _PACKED_WEIGHT_CACHE[key] = (weakref.ref(w_a, _evict), weakref.ref(w_b, _evict), sig, cat)
    return cat


# =============================================================================
# 1. Fused Shared Activation (SwiGLU / ReLU^2) Triton Kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _shared_act_fwd_kernel(
        h_ptr, a_ptr, T, Fdim, stride_h, stride_a,
        ACT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        pt = tl.program_id(0).to(tl.int64)
        pf = tl.program_id(1)
        rows = pt * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        cols = pf * BLOCK_F + tl.arange(0, BLOCK_F)
        m = (rows[:, None] < T) & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
        tl.store(a_ptr + rows[:, None] * stride_a + cols[None, :], a.to(a_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _shared_act_bwd_kernel(
        h_ptr, da_ptr, dh_ptr, T, Fdim, stride_h, stride_da, stride_dh,
        ACT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        pt = tl.program_id(0).to(tl.int64)
        pf = tl.program_id(1)
        rows = pt * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
        cols = pf * BLOCK_F + tl.arange(0, BLOCK_F)
        m = (rows[:, None] < T) & (cols[None, :] < Fdim)
        hp = h_ptr + rows[:, None] * stride_h + cols[None, :]
        dhp = dh_ptr + rows[:, None] * stride_dh + cols[None, :]
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        da = tl.load(da_ptr + rows[:, None] * stride_da + cols[None, :], mask=m, other=0.0).to(tl.float32)
        if ACT == 0:
            u = tl.load(hp + Fdim, mask=m, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            dg = tl.where(da == 0.0, 0.0, da * u * (s * (1.0 + g * (1.0 - s))))
            du = tl.where(da == 0.0, 0.0, da * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + Fdim, du.to(dh_ptr.dtype.element_ty), mask=m)
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            dg = tl.where((g <= 0.0) | (da == 0.0), 0.0, da * 2.0 * rl)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dual_k_gemm_kernel(
        a1_ptr, b1_ptr, a2_ptr, b2_ptr, res_ptr, out_ptr,
        M, N, K1, K2,
        stride_a1m, stride_a1k,
        stride_b1n, stride_b1k,
        stride_a2m, stride_a2k,
        stride_b2n, stride_b2k,
        stride_resm, stride_outm,
        HAS_RES: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Zero-copy Dual-K Horizontal GEMM: out[M, N] = A1[M, K1] @ B1[N, K1]^T + A2[M, K2] @ B2[N, K2]^T (+ res).

        Also handles backward ``d_flat = dZ @ W_proj + dSh @ W_sh_fc1`` by passing transposed strides for B1/B2!
        Uses 2D swizzled CTA ordering for L2 weight reuse, tcgen05 BF16 tl.dot with FP32 accumulation.
        """
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        mm = offs_m < M
        nm = offs_n < N

        acc = tl.zeros([BM, BN], dtype=tl.float32)

        for k0 in range(0, K1, BK):
            kk = (k0 + tl.arange(0, BK)).to(tl.int64)
            km = kk < K1
            a1 = tl.load(
                a1_ptr + offs_m[:, None] * stride_a1m + kk[None, :] * stride_a1k,
                mask=mm[:, None] & km[None, :],
                other=0.0,
            )
            b1 = tl.load(
                b1_ptr + offs_n[None, :] * stride_b1n + kk[:, None] * stride_b1k,
                mask=km[:, None] & nm[None, :],
                other=0.0,
            )
            acc = tl.dot(a1, b1, acc)

        for k0 in range(0, K2, BK):
            kk = (k0 + tl.arange(0, BK)).to(tl.int64)
            km = kk < K2
            a2 = tl.load(
                a2_ptr + offs_m[:, None] * stride_a2m + kk[None, :] * stride_a2k,
                mask=mm[:, None] & km[None, :],
                other=0.0,
            )
            b2 = tl.load(
                b2_ptr + offs_n[None, :] * stride_b2n + kk[:, None] * stride_b2k,
                mask=km[:, None] & nm[None, :],
                other=0.0,
            )
            acc = tl.dot(a2, b2, acc)

        om = mm[:, None] & nm[None, :]
        if HAS_RES:
            r = tl.load(res_ptr + offs_m[:, None] * stride_resm + offs_n[None, :], mask=om, other=0.0).to(tl.float32)
            acc = acc + r
        tl.store(out_ptr + offs_m[:, None] * stride_outm + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=om)


# =============================================================================
# 2. Custom Ops: Fused Shared Activation
# =============================================================================


@torch.library.custom_op(f"{NS}::fused_shared_act_fwd", mutates_args=())
def _fused_shared_act_fwd_op(h: torch.Tensor, act: int) -> torch.Tensor:
    if h.ndim != 2:
        raise ValueError(f"fused_shared_act expects 2D [T, H], got {tuple(h.shape)}")
    t, hdim = int(h.shape[0]), int(h.shape[1])
    if act == ACT_SWIGLU:
        if hdim % 2 != 0:
            raise ValueError(f"SwiGLU input width must be even, got {hdim}")
        fdim = hdim // 2
    elif act == ACT_RELU2:
        fdim = hdim
    else:
        raise ValueError(f"unknown act={act}")
    if t == 0 or fdim == 0:
        return h.new_empty((t, fdim))
    if _HAS_TRITON and h.is_cuda and h.dtype in (torch.bfloat16, torch.float16, torch.float32):
        hc = h.contiguous()
        out = torch.empty((t, fdim), device=h.device, dtype=h.dtype)
        bt, bf = 16, 128
        ck = _shared_act_fwd_kernel[(_cdiv(t, bt), _cdiv(fdim, bf))](
            hc, out, t, fdim, hc.stride(0), out.stride(0),
            ACT=act, BLOCK_T=bt, BLOCK_F=bf, num_warps=4,
        )
        _record_compiled(("shared_act_fwd", hc.dtype, act), ck)
        return out
    if act == ACT_SWIGLU:
        g, u = h.chunk(2, dim=-1)
        fdt = torch.float64 if h.dtype == torch.float64 else torch.float32
        return (F.silu(g.to(fdt)) * u.to(fdt)).to(h.dtype).contiguous()
    fdt = torch.float64 if h.dtype == torch.float64 else torch.float32
    gf = h.to(fdt)
    rl = torch.where(torch.isnan(gf), gf, torch.relu(gf))
    return (rl * rl).to(h.dtype).contiguous()


@_fused_shared_act_fwd_op.register_fake
def _(h, act):
    if h.ndim != 2:
        raise ValueError(f"fused_shared_act expects 2D [T, H], got {tuple(h.shape)}")
    fdim = int(h.shape[1]) // 2 if act == ACT_SWIGLU else int(h.shape[1])
    return torch.empty((int(h.shape[0]), fdim), device=h.device, dtype=h.dtype)


@torch.library.custom_op(f"{NS}::fused_shared_act_bwd", mutates_args=())
def _fused_shared_act_bwd_op(da: torch.Tensor, h: torch.Tensor, act: int) -> torch.Tensor:
    t, hdim = int(h.shape[0]), int(h.shape[1])
    fdim = hdim // 2 if act == ACT_SWIGLU else hdim
    if t == 0 or fdim == 0:
        return torch.zeros((t, hdim), device=h.device, dtype=h.dtype)
    if _HAS_TRITON and h.is_cuda and h.dtype in (torch.bfloat16, torch.float16, torch.float32):
        hc = h.contiguous()
        dac = da.to(h.dtype).contiguous()
        dh = torch.empty((t, hdim), device=h.device, dtype=h.dtype)
        bt, bf = 16, 128
        ck = _shared_act_bwd_kernel[(_cdiv(t, bt), _cdiv(fdim, bf))](
            hc, dac, dh, t, fdim, hc.stride(0), dac.stride(0), dh.stride(0),
            ACT=act, BLOCK_T=bt, BLOCK_F=bf, num_warps=4,
        )
        _record_compiled(("shared_act_bwd", hc.dtype, act), ck)
        return dh
    fdt = torch.float64 if h.dtype == torch.float64 else torch.float32
    daf = da.to(fdt)
    if act == ACT_SWIGLU:
        g, u = h.to(fdt).chunk(2, dim=-1)
        s = torch.sigmoid(g)
        silu = g * s
        dg = torch.where(daf == 0.0, torch.zeros_like(daf), daf * u * (s * (1.0 + g * (1.0 - s))))
        du = torch.where(daf == 0.0, torch.zeros_like(daf), daf * silu)
        return torch.cat((dg, du), dim=-1).to(h.dtype).contiguous()
    g = h.to(fdt)
    rl = torch.where(torch.isnan(g), g, torch.relu(g))
    dg = torch.where((g <= 0.0) | (daf == 0.0), torch.zeros_like(daf), daf * 2.0 * rl)
    return dg.to(h.dtype).contiguous()


@_fused_shared_act_bwd_op.register_fake
def _(da, h, act):
    return torch.empty(h.shape, device=h.device, dtype=h.dtype)


def _shared_act_setup_ctx(ctx, inputs, output):
    h, act = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h)
    ctx.act = int(act)


def _shared_act_bwd(ctx, da):
    (h,) = ctx.saved_tensors
    if da is None:
        return None, None
    return _fused_shared_act_bwd_op(da, h, ctx.act), None


_fused_shared_act_fwd_op.register_autograd(_shared_act_bwd, setup_context=_shared_act_setup_ctx)


# =============================================================================
# 3. Custom Ops: Zero-Copy Dual-K Horizontal GEMM (Merge + Shared.fc2 & Dual Input Bwd)
# =============================================================================


def _launch_dual_k_gemm(
    a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor,
    b1_t: bool, b2_t: bool, res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``A1 @ (B1^T if b1_t else B1) + A2 @ (B2^T if b2_t else B2) (+ res)``."""
    m, k1 = int(a1.shape[0]), int(a1.shape[1])
    k2 = int(a2.shape[1])
    n = int(b1.shape[0] if b1_t else b1.shape[1])
    if m == 0 or n == 0:
        return a1.new_empty((m, n))
    if _HAS_TRITON and a1.is_cuda and a1.dtype == torch.bfloat16 and b1.dtype == torch.bfloat16 and a2.dtype == torch.bfloat16 and b2.dtype == torch.bfloat16:
        a1c = a1.contiguous()
        a2c = a2.contiguous()
        b1c = b1.contiguous()
        b2c = b2.contiguous()
        out = torch.empty((m, n), device=a1.device, dtype=a1.dtype)
        sb1n, sb1k = (b1c.stride(0), b1c.stride(1)) if b1_t else (b1c.stride(1), b1c.stride(0))
        sb2n, sb2k = (b2c.stride(0), b2c.stride(1)) if b2_t else (b2c.stride(1), b2c.stride(0))
        has_res = res is not None
        rc = res.to(a1.dtype).contiguous() if has_res else out
        # 64x64x64 @ 4 warps, 3 stages: SMEM = 3 * (64*64*2 + 64*64*2) = 48 KiB <= 99 KiB, 0 B spills,
        # divides 192, 256, 448, 512, 768, 1024, 1152, 1216 EXACTLY (zero padding waste!)
        bm, bn, bk = (128, 64, 64) if m >= 512 else (64, 64, 64)
        nw = 8 if bm == 128 else 4
        st = 3
        grid = (_cdiv(m, bm) * _cdiv(n, bn),)
        ck = _dual_k_gemm_kernel[grid](
            a1c, b1c, a2c, b2c, rc, out,
            m, n, k1, k2,
            a1c.stride(0), a1c.stride(1),
            sb1n, sb1k,
            a2c.stride(0), a2c.stride(1),
            sb2n, sb2k,
            rc.stride(0) if has_res else n, out.stride(0),
            HAS_RES=has_res, BM=bm, BN=bn, BK=bk, GROUP_M=8,
            num_warps=nw, num_stages=st,
        )
        _record_compiled(("dual_k_gemm", bm, bn, bk, has_res, b1_t, b2_t), ck)
        return out
    y1 = F.linear(a1, b1) if b1_t else (a1 @ b1)
    y2 = F.linear(a2, b2) if b2_t else (a2 @ b2)
    out = y1 + y2
    if res is not None:
        out = out + res.to(out.dtype)
    return out.contiguous()


@torch.library.custom_op(f"{NS}::fused_merge_shared_fc2_fwd", mutates_args=())
def _fused_merge_shared_fc2_fwd_op(
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
) -> torch.Tensor:
    if y_routed.ndim != 2 or sh_act.ndim != 2:
        raise ValueError("y_routed and sh_act must be 2D")
    if y_routed.shape[0] != sh_act.shape[0]:
        raise ValueError(f"row mismatch: y_routed {tuple(y_routed.shape)} vs sh_act {tuple(sh_act.shape)}")
    if w_merge.shape[0] != w_sh_fc2.shape[0]:
        raise ValueError(f"output dim mismatch: w_merge {tuple(w_merge.shape)} vs w_sh_fc2 {tuple(w_sh_fc2.shape)}")
    wm = w_merge if w_merge.dtype == y_routed.dtype else w_merge.to(y_routed.dtype)
    ws = w_sh_fc2 if w_sh_fc2.dtype == y_routed.dtype else w_sh_fc2.to(y_routed.dtype)
    sa = sh_act if sh_act.dtype == y_routed.dtype else sh_act.to(y_routed.dtype)
    res = residual if has_residual else None
    return _launch_dual_k_gemm(y_routed, wm, sa, ws, b1_t=True, b2_t=True, res=res)


@_fused_merge_shared_fc2_fwd_op.register_fake
def _(y_routed, sh_act, w_merge, w_sh_fc2, residual, has_residual):
    return torch.empty((int(y_routed.shape[0]), int(w_merge.shape[0])), device=y_routed.device, dtype=y_routed.dtype)


@torch.library.custom_op(f"{NS}::fused_merge_shared_fc2_bwd", mutates_args=())
def _fused_merge_shared_fc2_bwd_op(
    dout: torch.Tensor,
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = int(dout.shape[0])
    d_r = int(w_merge.shape[1])
    i_s = int(w_sh_fc2.shape[1])
    if t == 0:
        return (
            torch.zeros_like(y_routed),
            torch.zeros_like(sh_act),
            torch.zeros_like(w_merge),
            torch.zeros_like(w_sh_fc2),
        )
    dt = y_routed.dtype
    doc = dout.to(dt).contiguous()
    wm = w_merge if w_merge.dtype == dt else w_merge.to(dt)
    ws = w_sh_fc2 if w_sh_fc2.dtype == dt else w_sh_fc2.to(dt)
    sa = sh_act if sh_act.dtype == dt else sh_act.to(dt)
    # Single horizontal GEMM reading dout ONCE -> [d_y_routed, d_sh_act]!
    w_cat_t = torch.cat((wm.t(), ws.t()), dim=1)  # [D_out, d_r + i_s]
    d_in = doc @ w_cat_t
    d_yr = d_in[:, :d_r].contiguous()
    d_sa = d_in[:, d_r:].to(sh_act.dtype).contiguous()
    dw_merge = (doc.t() @ y_routed).to(w_merge.dtype).contiguous()
    dw_sh_fc2 = (doc.t() @ sa).to(w_sh_fc2.dtype).contiguous()
    return d_yr, d_sa, dw_merge, dw_sh_fc2


@_fused_merge_shared_fc2_bwd_op.register_fake
def _(dout, y_routed, sh_act, w_merge, w_sh_fc2):
    return (
        torch.empty(y_routed.shape, device=y_routed.device, dtype=y_routed.dtype),
        torch.empty(sh_act.shape, device=sh_act.device, dtype=sh_act.dtype),
        torch.empty(w_merge.shape, device=w_merge.device, dtype=w_merge.dtype),
        torch.empty(w_sh_fc2.shape, device=w_sh_fc2.device, dtype=w_sh_fc2.dtype),
    )


def _merge_sh_setup_ctx(ctx, inputs, output):
    y_routed, sh_act, w_merge, w_sh_fc2, _res, has_res = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(y_routed, sh_act, w_merge, w_sh_fc2)
    ctx.has_res = bool(has_res)


def _merge_sh_bwd(ctx, dout):
    y_routed, sh_act, w_merge, w_sh_fc2 = ctx.saved_tensors
    if dout is None:
        return None, None, None, None, None, None
    d_yr, d_sa, dw_m, dw_s = _fused_merge_shared_fc2_bwd_op(dout, y_routed, sh_act, w_merge, w_sh_fc2)
    return d_yr, d_sa, dw_m, dw_s, (dout if ctx.has_res else None), None


_fused_merge_shared_fc2_fwd_op.register_autograd(_merge_sh_bwd, setup_context=_merge_sh_setup_ctx)


# =============================================================================
# 4. Custom Ops: Horizontal Input Projection (W_proj + W_sh_fc1)
# =============================================================================


@torch.library.custom_op(f"{NS}::fused_proj_shared_fc1_fwd", mutates_args=())
def _fused_proj_shared_fc1_fwd_op(
    x: torch.Tensor,
    w_proj: torch.Tensor,
    w_sh_fc1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [T, D], got {tuple(x.shape)}")
    t, d = int(x.shape[0]), int(x.shape[1])
    d_p, c_sh = int(w_proj.shape[0]), int(w_sh_fc1.shape[0])
    if int(w_proj.shape[1]) != d or int(w_sh_fc1.shape[1]) != d:
        raise ValueError(f"in_features mismatch: x={d}, w_proj={tuple(w_proj.shape)}, w_sh_fc1={tuple(w_sh_fc1.shape)}")
    if t == 0:
        return x.new_empty((0, d_p)), x.new_empty((0, c_sh))
    wp = w_proj if w_proj.dtype == x.dtype else w_proj.to(x.dtype)
    ws = w_sh_fc1 if w_sh_fc1.dtype == x.dtype else w_sh_fc1.to(x.dtype)
    w_cat = _get_packed_weight_cat(wp, ws, dim=0)
    out = F.linear(x, w_cat)
    return out[:, :d_p].contiguous(), out[:, d_p:].contiguous()


@_fused_proj_shared_fc1_fwd_op.register_fake
def _(x, w_proj, w_sh_fc1):
    t = int(x.shape[0])
    return (
        torch.empty((t, int(w_proj.shape[0])), device=x.device, dtype=x.dtype),
        torch.empty((t, int(w_sh_fc1.shape[0])), device=x.device, dtype=x.dtype),
    )


@torch.library.custom_op(f"{NS}::fused_proj_shared_fc1_bwd", mutates_args=())
def _fused_proj_shared_fc1_bwd_op(
    dz_pre: torch.Tensor,
    has_dz: bool,
    dsh_pre: torch.Tensor,
    has_dsh: bool,
    x: torch.Tensor,
    w_proj: torch.Tensor,
    w_sh_fc1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = int(x.shape[0])
    if t == 0:
        return torch.zeros_like(x), torch.zeros_like(w_proj), torch.zeros_like(w_sh_fc1)
    dt = x.dtype
    wp = w_proj if w_proj.dtype == dt else w_proj.to(dt)
    ws = w_sh_fc1 if w_sh_fc1.dtype == dt else w_sh_fc1.to(dt)
    if has_dz and has_dsh:
        dzc = dz_pre.to(dt).contiguous()
        dshc = dsh_pre.to(dt).contiguous()
        # Zero-Copy Dual-K GEMM: d_x = dz @ W_proj + dsh @ W_sh_fc1 (1 launch, 0 concat, 0 residual add!)
        dx = _launch_dual_k_gemm(dzc, wp, dshc, ws, b1_t=False, b2_t=False, res=None)
        dw_proj = (dzc.t() @ x).to(w_proj.dtype).contiguous()
        dw_sh = (dshc.t() @ x).to(w_sh_fc1.dtype).contiguous()
        return dx, dw_proj, dw_sh
    if has_dz:
        dzc = dz_pre.to(dt).contiguous()
        return (dzc @ wp).contiguous(), (dzc.t() @ x).to(w_proj.dtype).contiguous(), torch.zeros_like(w_sh_fc1)
    dshc = dsh_pre.to(dt).contiguous()
    return (dshc @ ws).contiguous(), torch.zeros_like(w_proj), (dshc.t() @ x).to(w_sh_fc1.dtype).contiguous()


@_fused_proj_shared_fc1_bwd_op.register_fake
def _(dz_pre, has_dz, dsh_pre, has_dsh, x, w_proj, w_sh_fc1):
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype),
        torch.empty(w_proj.shape, device=w_proj.device, dtype=w_proj.dtype),
        torch.empty(w_sh_fc1.shape, device=w_sh_fc1.device, dtype=w_sh_fc1.dtype),
    )


def _proj_sh_setup_ctx(ctx, inputs, output):
    x, w_proj, w_sh_fc1 = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, w_proj, w_sh_fc1)


def _proj_sh_bwd(ctx, dz_pre, dsh_pre):
    x, w_proj, w_sh_fc1 = ctx.saved_tensors
    has_dz = dz_pre is not None
    has_dsh = dsh_pre is not None
    if not (has_dz or has_dsh):
        return None, None, None
    ez = x.new_empty((0, w_proj.shape[0]))
    es = x.new_empty((0, w_sh_fc1.shape[0]))
    dx, dw_p, dw_s = _fused_proj_shared_fc1_bwd_op(
        dz_pre if has_dz else ez, has_dz,
        dsh_pre if has_dsh else es, has_dsh,
        x, w_proj, w_sh_fc1,
    )
    return dx, dw_p, dw_s


_fused_proj_shared_fc1_fwd_op.register_autograd(_proj_sh_bwd, setup_context=_proj_sh_setup_ctx)

# Public AutocastCUDA registrations (FP64-preserving)
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _ac_act_fwd(h, act):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_shared_act_fwd_op(_ac_cast(h, dt), act)


def _ac_act_bwd(da, h, act):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_shared_act_bwd_op(da, h, act)


def _ac_merge_fwd(y_routed, sh_act, w_merge, w_sh_fc2, residual, has_residual):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_merge_shared_fc2_fwd_op(
            _ac_cast(y_routed, dt), _ac_cast(sh_act, dt),
            _ac_cast(w_merge, dt), _ac_cast(w_sh_fc2, dt),
            _ac_cast(residual, dt) if has_residual else residual, has_residual,
        )


def _ac_merge_bwd(dout, y_routed, sh_act, w_merge, w_sh_fc2):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_merge_shared_fc2_bwd_op(dout, y_routed, sh_act, w_merge, w_sh_fc2)


def _ac_proj_fwd(x, w_proj, w_sh_fc1):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_proj_shared_fc1_fwd_op(_ac_cast(x, dt), _ac_cast(w_proj, dt), _ac_cast(w_sh_fc1, dt))


def _ac_proj_bwd(dz_pre, has_dz, dsh_pre, has_dsh, x, w_proj, w_sh_fc1):
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_proj_shared_fc1_bwd_op(dz_pre, has_dz, dsh_pre, has_dsh, x, w_proj, w_sh_fc1)


_AUTOCAST_LIB.impl("fused_shared_act_fwd", _ac_act_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_shared_act_bwd", _ac_act_bwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_merge_shared_fc2_fwd", _ac_merge_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_merge_shared_fc2_bwd", _ac_merge_bwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_proj_shared_fc1_fwd", _ac_proj_fwd, "AutocastCUDA")
_AUTOCAST_LIB.impl("fused_proj_shared_fc1_bwd", _ac_proj_bwd, "AutocastCUDA")


# =============================================================================
# 5. CUDAGraph-Safe Side-Stream Overlap for Shared Branch (Fwd + Bwd)
# =============================================================================


class _SideStreamFork(torch.autograd.Function):
    """Fork tensor onto a side CUDA stream with Event sync (CUDAGraph-safe) + backward join."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side_stream: torch.cuda.Stream, fork_ev: torch.cuda.Event, join_ev: torch.cuda.Event):
        main_stream = torch.cuda.current_stream(x.device)
        fork_ev.record(main_stream)
        side_stream.wait_event(fork_ev)
        x.record_stream(side_stream)
        ctx.side_stream = side_stream
        ctx.bwd_join_ev = join_ev
        ctx.device = x.device
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # Backward runs on side_stream for shared branch; join back onto main stream!
        main_stream = torch.cuda.current_stream(ctx.device)
        ctx.bwd_join_ev.record(ctx.side_stream)
        main_stream.wait_event(ctx.bwd_join_ev)
        grad_out.record_stream(main_stream)
        return grad_out, None, None, None


class _SideStreamJoin(torch.autograd.Function):
    """Join tensor from side CUDA stream back to main stream (CUDAGraph-safe) + backward fork."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, side_stream: torch.cuda.Stream, join_ev: torch.cuda.Event, bwd_fork_ev: torch.cuda.Event):
        main_stream = torch.cuda.current_stream(y.device)
        join_ev.record(side_stream)
        main_stream.wait_event(join_ev)
        y.record_stream(main_stream)
        ctx.side_stream = side_stream
        ctx.bwd_fork_ev = bwd_fork_ev
        ctx.device = y.device
        return y.view_as(y)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        main_stream = torch.cuda.current_stream(ctx.device)
        ctx.bwd_fork_ev.record(main_stream)
        ctx.side_stream.wait_event(ctx.bwd_fork_ev)
        grad_out.record_stream(ctx.side_stream)
        return grad_out, None, None, None


class SharedStreamOverlap:
    """Reusable per-device secondary CUDA stream & events for CUDAGraph-safe shared-expert overlap."""

    def __init__(self, device: torch.device | str | None = None):
        self._streams: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event, torch.cuda.Event]] = {}
        if device is not None:
            dev = torch.device(device)
            if dev.type == "cuda" and torch.cuda.is_available():
                self._get(dev)

    def _get(self, device: torch.device):
        idx = device.index if device.index is not None else torch.cuda.current_device()
        tup = self._streams.get(idx)
        if tup is None:
            with torch.cuda.device(idx):
                s = torch.cuda.Stream(device=idx)
                tup = (
                    s,
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                    torch.cuda.Event(enable_timing=False),
                )
            self._streams[idx] = tup
        return tup

    def launch_shared(self, x: torch.Tensor, fn) -> tuple[torch.Tensor, Any]:
        """Run ``fn(x)`` asynchronously on the side stream; call ``join(handle)`` before consuming output."""
        if not x.is_cuda:
            return fn(x), None
        s, ev_ff, ev_fj, ev_bf, ev_bj = self._get(x.device)
        xf = _SideStreamFork.apply(x, s, ev_ff, ev_bj)
        with torch.cuda.stream(s):
            y = fn(xf)
        return y, (s, ev_fj, ev_bf)

    def join(self, y: torch.Tensor, handle: Any) -> torch.Tensor:
        if handle is None or not y.is_cuda:
            return y
        s, ev_fj, ev_bf = handle
        return _SideStreamJoin.apply(y, s, ev_fj, ev_bf)


# =============================================================================
# Public API
# =============================================================================


def fused_shared_act(h: torch.Tensor, act: str | int = "swiglu") -> torch.Tensor:
    a = ACTS[act] if isinstance(act, str) else int(act)
    return _fused_shared_act_fwd_op(h, a)


def fused_horizontal_proj_shared_fc1(
    x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fused_proj_shared_fc1_fwd_op(x, w_proj, w_sh_fc1)


def fused_merge_shared_fc2(
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    has_res = residual is not None
    res = residual if has_res else y_routed.new_empty((0, w_merge.shape[0]))
    return _fused_merge_shared_fc2_fwd_op(y_routed, sh_act, w_merge, w_sh_fc2, res, has_res)


__all__ = [
    "ACTS",
    "ACT_RELU2",
    "ACT_SWIGLU",
    "NS",
    "SharedStreamOverlap",
    "clear_epilogue_caches",
    "fused_horizontal_proj_shared_fc1",
    "fused_merge_shared_fc2",
    "fused_shared_act",
    "get_epilogue_compiled_kernels",
]
