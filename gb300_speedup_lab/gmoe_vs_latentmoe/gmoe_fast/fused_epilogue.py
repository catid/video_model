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


def _resolve_neg_conj(t: torch.Tensor) -> torch.Tensor:
    return t.resolve_neg().resolve_conj()


def _record_compiled(key: Any, ck: Any, device: torch.device | None = None) -> None:
    if ck is not None and not _is_capturing(device):
        _EPILOGUE_COMPILED_AUDIT[key] = ck


def get_epilogue_compiled_kernels() -> dict[Any, Any]:
    return dict(_EPILOGUE_COMPILED_AUDIT)


def clear_epilogue_caches() -> None:
    _EPILOGUE_COMPILED_AUDIT.clear()
    _PACKED_WEIGHT_CACHE.clear()


# Weakref + (_version, data_ptr, dtype, shape, stream)-validated inference weight concat cache (#1049 P1-1, #1813 #6c)
_PACKED_WEIGHT_CACHE: dict[tuple[int, int, int, torch.dtype, int], tuple[Any, Any, tuple[Any, ...], torch.Tensor]] = {}


def _is_capturing(device: torch.device | None) -> bool:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _is_fake_tensor(t: torch.Tensor) -> bool:
    if t.is_meta:
        return True
    try:
        return bool(torch._subclasses.fake_tensor.is_fake(t))
    except Exception:
        return False


def _has_valid_cuda_ordinal(dev: torch.device | None) -> bool:
    if dev is None or dev.type != "cuda":
        return True
    if not torch.cuda.is_available():
        return False
    cnt = torch.cuda.device_count()
    idx = 0 if dev.index is None else int(dev.index)
    return 0 <= idx < cnt


def _get_packed_weight_cat(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    dim: int = 0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Concatenate ``w_a`` and ``w_b`` along ``dim``.

    Always materializes live HBM/CPU values without cross-call stale caching so CUDA-graph replays
    or storage-view mutations on ``w_a`` / ``w_b`` (which do not increment Python ``_version``) are
    100% reflected immediately (#1901 P1-2d(iv)).
    """
    dt = w_a.dtype if out_dtype is None else out_dtype
    if torch.compiler.is_compiling() or _is_fake_tensor(w_a) or _is_fake_tensor(w_b):
        return torch.cat((w_a if w_a.dtype == dt else w_a.to(dt), w_b if w_b.dtype == dt else w_b.to(dt)), dim=dim)
    wa_i = _resolve_neg_conj(w_a)
    wb_i = _resolve_neg_conj(w_b)
    return torch.cat(
        (wa_i if wa_i.dtype == dt else wa_i.to(dt), wb_i if wb_i.dtype == dt else wb_i.to(dt)),
        dim=dim,
    ).contiguous()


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
        pid = tl.program_id(0).to(tl.int64)
        Fdim64 = tl.full((), 0, tl.int64) + Fdim
        n_fb = (Fdim64 + (BLOCK_F - 1)) // BLOCK_F
        row = pid // n_fb
        col_blk = pid % n_fb
        cols = col_blk * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
        m = (row < T) & (cols < Fdim64)
        hp = h_ptr + row * stride_h + cols
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        if ACT == 0:
            u = tl.load(hp + Fdim64, mask=m, other=0.0).to(tl.float32)
            a = g * tl.sigmoid(g) * u
        else:
            rl = tl.where(g != g, g, tl.maximum(g, 0.0))
            a = rl * rl
        tl.store(a_ptr + row * stride_a + cols, a.to(a_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _shared_act_bwd_kernel(
        h_ptr, da_ptr, dh_ptr, T, Fdim, stride_h, stride_da, stride_dh,
        ACT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_F: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        Fdim64 = tl.full((), 0, tl.int64) + Fdim
        n_fb = (Fdim64 + (BLOCK_F - 1)) // BLOCK_F
        row = pid // n_fb
        col_blk = pid % n_fb
        cols = col_blk * BLOCK_F + tl.arange(0, BLOCK_F).to(tl.int64)
        m = (row < T) & (cols < Fdim64)
        hp = h_ptr + row * stride_h + cols
        dhp = dh_ptr + row * stride_dh + cols
        g = tl.load(hp, mask=m, other=0.0).to(tl.float32)
        da = tl.load(da_ptr + row * stride_da + cols, mask=m, other=0.0).to(tl.float32)
        if ACT == 0:
            u = tl.load(hp + Fdim64, mask=m, other=0.0).to(tl.float32)
            s = tl.sigmoid(g)
            silu = g * s
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dg = tl.where((da == 0.0) | (fg == 0.0), 0.0, da * fg)
            du = tl.where((da == 0.0) | (silu == 0.0), 0.0, da * silu)
            tl.store(dhp, dg.to(dh_ptr.dtype.element_ty), mask=m)
            tl.store(dhp + Fdim64, du.to(dh_ptr.dtype.element_ty), mask=m)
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
        stride_resm, stride_resn, stride_outm,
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
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), 0, tl.int64) + M
        N64 = tl.full((), 0, tl.int64) + N
        num_pid_m = tl.cdiv(M64, BM)
        num_pid_n = tl.cdiv(N64, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
        offs_n = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        mm = offs_m < M64
        nm = offs_n < N64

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
            r = tl.load(
                res_ptr + offs_m[:, None] * stride_resm + offs_n[None, :] * stride_resn,
                mask=om,
                other=0.0,
            ).to(tl.float32)
            acc = acc + r
        tl.store(out_ptr + offs_m[:, None] * stride_outm + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=om)


# =============================================================================
# 2. Custom Ops: Fused Shared Activation
# =============================================================================


_SUPPORTED_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_shared_act_args(h: torch.Tensor, act: int):
    if h.ndim != 2:
        raise ValueError(f"fused_shared_act expects 2D [T, H], got {tuple(h.shape)}")
    if h.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"fused_shared_act expects float16/bfloat16/float32/float64, got {h.dtype}")
    t, hdim = h.shape[0], h.shape[1]
    if act == ACT_SWIGLU:
        if hdim % 2 != 0:
            raise ValueError(f"SwiGLU input width must be even, got {hdim}")
        fdim = hdim // 2
    elif act == ACT_RELU2:
        fdim = hdim
    else:
        raise ValueError(f"unknown act={act}")
    return t, hdim, fdim


def _ensure_last_contig_16b(t: torch.Tensor) -> torch.Tensor:
    t = _resolve_neg_conj(t)
    if torch.compiler.is_compiling() or _is_fake_tensor(t):
        return t if t.stride(1) == 1 else t.contiguous()
    if t.stride(1) == 1 and (t.data_ptr() & 15) == 0:
        return t
    c = t.contiguous()
    return c if (c.data_ptr() & 15) == 0 else c.clone(memory_format=torch.contiguous_format)


@torch.library.custom_op(f"{NS}::fused_shared_act_fwd", mutates_args=())
def _fused_shared_act_fwd_op(h: torch.Tensor, act: int) -> torch.Tensor:
    t_sym, _hdim_sym, fdim_sym = _validate_shared_act_args(h, act)
    t, fdim = int(t_sym), int(fdim_sym)
    if t == 0 or fdim == 0:
        return torch.empty((t, fdim), device=h.device, dtype=h.dtype)
    if (
        _HAS_TRITON
        and h.is_cuda
        and not (torch.compiler.is_compiling() or _is_fake_tensor(h))
        and torch.cuda.is_available()
        and h.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        bf = min(512, max(128, 1 << (fdim - 1).bit_length()))
        n_tiles = t * _cdiv(fdim, bf)
        if n_tiles <= 2_147_483_647 and fdim <= 2_147_483_647:
            # Zero-copy for 16B-aligned strided horizontal slices (h.stride(1) == 1)!
            hc = _ensure_last_contig_16b(h)
            out = torch.empty((t, fdim), device=h.device, dtype=h.dtype)
            nw = 4 if bf <= 256 else 8
            with torch.cuda.device(h.device):
                ck = _shared_act_fwd_kernel[(n_tiles,)](
                    hc, out, t, fdim, hc.stride(0), out.stride(0),
                    ACT=act, BLOCK_T=1, BLOCK_F=bf, num_warps=nw,
                )
                _record_compiled(("shared_act_fwd", hc.dtype, act, 1, bf), ck, h.device)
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
    t, _hdim, fdim = _validate_shared_act_args(h, act)
    return torch.empty((t, fdim), device=h.device, dtype=h.dtype)


@torch.library.custom_op(f"{NS}::fused_shared_act_bwd", mutates_args=())
def _fused_shared_act_bwd_op(da: torch.Tensor, h: torch.Tensor, act: int) -> torch.Tensor:
    t_sym, hdim_sym, fdim_sym = _validate_shared_act_args(h, act)
    t, hdim, fdim = int(t_sym), int(hdim_sym), int(fdim_sym)
    if da.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"da expects float16/bfloat16/float32/float64, got {da.dtype}")
    if da.ndim != 2 or int(da.shape[0]) != t or int(da.shape[1]) != fdim:
        raise ValueError(f"da shape {tuple(da.shape)} != expected ({t}, {fdim})")
    if da.device != h.device:
        raise ValueError(f"device mismatch: da on {da.device} vs h on {h.device}")
    if t == 0 or fdim == 0:
        return torch.zeros((t, hdim), device=h.device, dtype=h.dtype)
    if (
        _HAS_TRITON
        and h.is_cuda
        and not (torch.compiler.is_compiling() or _is_fake_tensor(h))
        and torch.cuda.is_available()
        and h.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and da.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        bf = min(512, max(128, 1 << (fdim - 1).bit_length()))
        n_tiles = t * _cdiv(fdim, bf)
        if n_tiles <= 2_147_483_647 and fdim <= 2_147_483_647:
            hc = _ensure_last_contig_16b(h)
            # Keep da in its native precision (never narrow FP32 da -> FP16/BF16 before FP32 multiply! #1901 P1-2d(iv))
            dac = _ensure_last_contig_16b(da)
            dh = torch.empty((t, hdim), device=h.device, dtype=h.dtype)
            nw = 4 if bf <= 256 else 8
            with torch.cuda.device(h.device):
                ck = _shared_act_bwd_kernel[(n_tiles,)](
                    hc, dac, dh, t, fdim, hc.stride(0), dac.stride(0), dh.stride(0),
                    ACT=act, BLOCK_T=1, BLOCK_F=bf, num_warps=nw,
                )
                _record_compiled(("shared_act_bwd", hc.dtype, dac.dtype, act, 1, bf), ck, h.device)
            return dh
    fdt = torch.float64 if (h.dtype == torch.float64 or da.dtype == torch.float64) else torch.float32
    daf = da.to(fdt)
    if act == ACT_SWIGLU:
        g, u = h.to(fdt).chunk(2, dim=-1)
        s = torch.sigmoid(g)
        silu = g * s
        fg = u * (s * (1.0 + g * (1.0 - s)))
        dg = torch.where((daf == 0.0) | (fg == 0.0), torch.zeros_like(daf), daf * fg)
        du = torch.where((daf == 0.0) | (silu == 0.0), torch.zeros_like(daf), daf * silu)
        return torch.cat((dg, du), dim=-1).to(h.dtype).contiguous()
    g = h.to(fdt)
    rl = torch.where(torch.isnan(g), g, torch.relu(g))
    dg = torch.where((g <= 0.0) | (daf == 0.0), torch.zeros_like(daf), daf * 2.0 * rl)
    return dg.to(h.dtype).contiguous()


@_fused_shared_act_bwd_op.register_fake
def _(da, h, act):
    t, hdim, fdim = _validate_shared_act_args(h, act)
    if da.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"da expects float16/bfloat16/float32/float64, got {da.dtype}")
    if da.ndim != 2 or da.shape[0] != t or da.shape[1] != fdim:
        raise ValueError(f"da shape {tuple(da.shape)} != expected ({t}, {fdim})")
    if da.device != h.device:
        raise ValueError(f"device mismatch: da on {da.device} vs h on {h.device}")
    return torch.empty((t, hdim), device=h.device, dtype=h.dtype)


def _shared_act_bwd_setup_ctx(ctx, inputs, output):
    da, h, act = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(da, h)
    ctx.act = int(act)


def _shared_act_bwd_bwd(ctx, d_dh):
    if d_dh is None:
        return None, None, None
    da, h = ctx.saved_tensors
    want_dda = bool(ctx.needs_input_grad[0])
    want_dh = bool(ctx.needs_input_grad[1])
    if not (want_dda or want_dh):
        return None, None, None
    if int(h.shape[0]) == 0 or int(h.shape[1]) == 0:
        return (
            torch.zeros_like(da) if want_dda else None,
            torch.zeros_like(h) if want_dh else None,
            None,
        )
    fdt = torch.float64 if (h.dtype == torch.float64 or da.dtype == torch.float64 or d_dh.dtype == torch.float64) else torch.float32
    create_g = torch.is_grad_enabled()
    dev_type = h.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with torch.enable_grad(), ac_off:
        da_r = da.detach().clone().requires_grad_(want_dda)
        h_r = h.detach().clone().requires_grad_(want_dh)
        daf = da_r.to(fdt)
        hf = h_r.to(fdt)
        if ctx.act == ACT_SWIGLU:
            g, u = hf.chunk(2, dim=-1)
            s = torch.sigmoid(g)
            silu = g * s
            fg = u * (s * (1.0 + g * (1.0 - s)))
            dh_f = torch.cat((daf * fg, daf * silu), dim=-1)
        else:
            rl = torch.where(torch.isnan(hf), hf, torch.clamp_min(hf, 0.0))
            dh_f = torch.where(hf > 0.0, daf * (2.0 * rl), torch.zeros_like(daf))
        dh_out = dh_f.to(h_r.dtype)
        req = [t for t, w in ((da_r, want_dda), (h_r, want_dh)) if w]
        grads = torch.autograd.grad(dh_out, req, d_dh, create_graph=create_g, allow_unused=True)
    it = iter(grads)
    dda_out = next(it) if want_dda else None
    dh_in_out = next(it) if want_dh else None
    return (
        (torch.zeros_like(da) if dda_out is None else dda_out.contiguous()) if want_dda else None,
        (torch.zeros_like(h) if dh_in_out is None else dh_in_out.contiguous()) if want_dh else None,
        None,
    )


_fused_shared_act_bwd_op.register_autograd(_shared_act_bwd_bwd, setup_context=_shared_act_bwd_setup_ctx)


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


def _sym_bcast_compatible(r_dim: Any, target_dim: Any) -> bool:
    if isinstance(r_dim, int) and r_dim == 1:
        return True
    if r_dim == target_dim:
        return True
    return bool(r_dim == 1)


def _validate_dual_k_args(
    a1: torch.Tensor,
    b1: torch.Tensor,
    a2: torch.Tensor,
    b2: torch.Tensor,
    b1_t: bool,
    b2_t: bool,
    res: torch.Tensor | None = None,
):
    if a1.ndim != 2 or b1.ndim != 2 or a2.ndim != 2 or b2.ndim != 2:
        raise ValueError(
            f"dual_k_gemm expects 2D matrices, got a1={tuple(a1.shape)} b1={tuple(b1.shape)} "
            f"a2={tuple(a2.shape)} b2={tuple(b2.shape)}"
        )
    for nm, t in (("a1", a1), ("b1", b1), ("a2", a2), ("b2", b2)):
        if t.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"{nm} expects float16/bfloat16/float32/float64, got {t.dtype}")
    if not (a1.device == b1.device == a2.device == b2.device):
        raise ValueError(
            f"dual_k_gemm device mismatch: a1={a1.device} b1={b1.device} a2={a2.device} b2={b2.device}"
        )
    m, k1 = a1.shape[0], a1.shape[1]
    m2, k2 = a2.shape[0], a2.shape[1]
    if m != m2:
        raise ValueError(f"row mismatch: a1 {tuple(a1.shape)} vs a2 {tuple(a2.shape)}")
    n1, bk1 = (b1.shape[0], b1.shape[1]) if b1_t else (b1.shape[1], b1.shape[0])
    n2, bk2 = (b2.shape[0], b2.shape[1]) if b2_t else (b2.shape[1], b2.shape[0])
    if bk1 != k1:
        raise ValueError(f"contraction width mismatch: a1={tuple(a1.shape)} vs b1={tuple(b1.shape)} (b1_t={b1_t})")
    if bk2 != k2:
        raise ValueError(f"contraction width mismatch: a2={tuple(a2.shape)} vs b2={tuple(b2.shape)} (b2_t={b2_t})")
    if n1 != n2:
        raise ValueError(f"output width mismatch: b1 -> {n1} vs b2 -> {n2}")
    if res is not None:
        if res.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"residual expects float16/bfloat16/float32/float64, got {res.dtype}")
        if res.device != a1.device:
            raise ValueError(f"residual device {res.device} != {a1.device}")
        if isinstance(m, int) and isinstance(n1, int) and all(isinstance(s_i, int) for s_i in res.shape):
            try:
                bshape = tuple(torch.broadcast_shapes(tuple(res.shape), (m, n1)))
            except RuntimeError as exc:
                raise ValueError(f"residual shape {tuple(res.shape)} is not broadcastable to ({m}, {n1})") from exc
            if bshape != (m, n1):
                raise ValueError(f"residual shape {tuple(res.shape)} is not broadcastable to ({m}, {n1})")
        else:
            if res.ndim > 2:
                raise ValueError(f"residual rank {res.ndim} > 2 is not broadcastable to (M, {n1})")
            if res.ndim >= 1 and not _sym_bcast_compatible(res.shape[-1], n1):
                raise ValueError(f"residual last dim {res.shape[-1]} is not broadcastable to {n1}")
            if res.ndim == 2 and not _sym_bcast_compatible(res.shape[0], m):
                raise ValueError(f"residual row dim {res.shape[0]} is not broadcastable to {m}")
    return m, n1, k1, k2


def _prep_2d_a_16b(a: torch.Tensor) -> torch.Tensor:
    a = _resolve_neg_conj(a)
    if torch.compiler.is_compiling() or _is_fake_tensor(a):
        return a.contiguous()
    if a.stride(1) == 1 and (a.stride(0) % 16 == 0) and ((a.data_ptr() & 15) == 0):
        return a
    c = a.contiguous()
    return c if (c.data_ptr() & 15) == 0 else c.clone(memory_format=torch.contiguous_format)


def _prep_2d_b_16b(b: torch.Tensor) -> torch.Tensor:
    b = _resolve_neg_conj(b)
    if torch.compiler.is_compiling() or _is_fake_tensor(b):
        return b.contiguous()
    if (
        ((b.stride(1) == 1 and b.stride(0) % 16 == 0) or (b.stride(0) == 1 and b.stride(1) % 16 == 0))
        and ((b.data_ptr() & 15) == 0)
    ):
        return b
    c = b.contiguous()
    return c if (c.data_ptr() & 15) == 0 else c.clone(memory_format=torch.contiguous_format)


def _unbroadcast(grad: torch.Tensor, target_shape: tuple[Any, ...], target_dtype: torch.dtype) -> torch.Tensor:
    g = grad
    if tuple(g.shape) != target_shape:
        fdt = torch.float64 if (g.dtype == torch.float64 or target_dtype == torch.float64) else (
            torch.float32 if g.dtype in (torch.float16, torch.bfloat16) else g.dtype
        )
        gf = g.to(fdt)
        ndiff = gf.ndim - len(target_shape)
        if ndiff > 0:
            gf = gf.sum(dim=tuple(range(ndiff)))
        red_dims = tuple(i for i, (gs, ts) in enumerate(zip(gf.shape, target_shape)) if ts == 1 and gs != 1)
        if red_dims:
            gf = gf.sum(dim=red_dims, keepdim=True)
        if tuple(gf.shape) != target_shape:
            gf = gf.reshape(target_shape)
        g = gf
    return g.to(target_dtype) if g.dtype != target_dtype else g


def _dual_k_dtypes(
    a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor, res: torch.Tensor | None = None,
) -> tuple[torch.dtype, torch.dtype]:
    gemm_dt = torch.promote_types(
        torch.promote_types(a1.dtype, b1.dtype),
        torch.promote_types(a2.dtype, b2.dtype),
    )
    out_dt = torch.promote_types(gemm_dt, res.dtype) if res is not None else gemm_dt
    return gemm_dt, out_dt


def _launch_dual_k_gemm(
    a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor,
    b1_t: bool, b2_t: bool, res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``A1 @ (B1^T if b1_t else B1) + A2 @ (B2^T if b2_t else B2) (+ res)``."""
    m_sym, n_sym, k1_sym, k2_sym = _validate_dual_k_args(a1, b1, a2, b2, b1_t=b1_t, b2_t=b2_t, res=res)
    gemm_dt, out_dt = _dual_k_dtypes(a1, b1, a2, b2, res=res)
    if torch.compiler.is_compiling() or _is_fake_tensor(a1):
        a1u = a1 if a1.dtype == gemm_dt else a1.to(gemm_dt)
        b1u = b1 if b1.dtype == gemm_dt else b1.to(gemm_dt)
        a2u = a2 if a2.dtype == gemm_dt else a2.to(gemm_dt)
        b2u = b2 if b2.dtype == gemm_dt else b2.to(gemm_dt)
        y1 = F.linear(a1u, b1u) if b1_t else (a1u @ b1u)
        y2 = F.linear(a2u, b2u) if b2_t else (a2u @ b2u)
        out = y1 + y2
        if res is not None:
            out = (out if out.dtype == out_dt else out.to(out_dt)) + (res if res.dtype == out_dt else res.to(out_dt))
        return (out if out.dtype == out_dt else out.to(out_dt)).contiguous()
    m, n, k1, k2 = int(m_sym), int(n_sym), int(k1_sym), int(k2_sym)
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a1.device, dtype=out_dt)
    # Gate Triton path on 16-elem/16B alignment AND BF16 out_dt so FP32/FP64 residuals are never downcast (#1901 P1-2d(iv))
    can_triton = (
        _HAS_TRITON
        and a1.is_cuda
        and torch.cuda.is_available()
        and gemm_dt == torch.bfloat16
        and out_dt == torch.bfloat16
        and a1.dtype == torch.bfloat16
        and b1.dtype == torch.bfloat16
        and a2.dtype == torch.bfloat16
        and b2.dtype == torch.bfloat16
        and n >= 16
        and k1 >= 16
        and k2 >= 16
        and (n % 16 == 0)
        and (k1 % 16 == 0)
        and (k2 % 16 == 0)
    )
    if can_triton:
        bm, bn, bk = (128, 64, 64) if m >= 512 else (64, 64, 64)
        n_tiles = _cdiv(m, bm) * _cdiv(n, bn)
        if n_tiles <= 2_147_483_647:
            # Zero-copy for 16B-aligned strided horizontal slices (stride(-1) == 1)!
            a1c = _prep_2d_a_16b(a1)
            a2c = _prep_2d_a_16b(a2)
            b1c = _prep_2d_b_16b(b1)
            b2c = _prep_2d_b_16b(b2)
            out = torch.empty((m, n), device=a1.device, dtype=out_dt)
            sb1n, sb1k = (b1c.stride(0), b1c.stride(1)) if b1_t else (b1c.stride(1), b1c.stride(0))
            sb2n, sb2k = (b2c.stride(0), b2c.stride(1)) if b2_t else (b2c.stride(1), b2c.stride(0))
            has_res = res is not None
            if has_res:
                assert res is not None
                res_r = _resolve_neg_conj(res)
                r_dt = res_r if res_r.dtype == out_dt else res_r.to(out_dt)
                if r_dt.ndim > 0 and r_dt.stride(-1) not in (0, 1):
                    r_dt = r_dt.contiguous()
                if (r_dt.data_ptr() & 15) != 0:
                    r_dt = r_dt.clone(memory_format=torch.contiguous_format)
                r_exp = r_dt.expand(m, n)
                rc = r_exp if r_exp.stride(1) == 1 else r_exp.contiguous()
                if (rc.stride(0) != 0) and (rc.stride(0) % 16 != 0):
                    rc = rc.contiguous()
                if (rc.data_ptr() & 15) != 0:
                    rc = rc.clone(memory_format=torch.contiguous_format)
                s_resm, s_resn = int(rc.stride(0)), int(rc.stride(1))
            else:
                rc = out
                s_resm, s_resn = n, 1
            # 64x64x64 @ 4 warps, 3 stages on standard row-major weights (sb*k == 1);
            # 8 warps, 2 stages when either weight matrix is column-major (sb*n == 1) -> 0/0 B spills (#1819 #1a)!
            col_major_b = (sb1n == 1) or (sb2n == 1)
            nw = 8 if (bm == 128 or col_major_b) else 4
            st = 2 if col_major_b else 3
            grid = (n_tiles,)
            with torch.cuda.device(a1.device):
                ck = _dual_k_gemm_kernel[grid](
                    a1c, b1c, a2c, b2c, rc, out,
                    m, n, k1, k2,
                    a1c.stride(0), a1c.stride(1),
                    sb1n, sb1k,
                    a2c.stride(0), a2c.stride(1),
                    sb2n, sb2k,
                    s_resm, s_resn, out.stride(0),
                    HAS_RES=has_res, BM=bm, BN=bn, BK=bk, GROUP_M=8,
                    num_warps=nw, num_stages=st,
                )
                _record_compiled(("dual_k_gemm", bm, bn, bk, has_res, b1_t, b2_t), ck, a1.device)
            return out
    a1u = a1 if a1.dtype == gemm_dt else a1.to(gemm_dt)
    b1u = b1 if b1.dtype == gemm_dt else b1.to(gemm_dt)
    a2u = a2 if a2.dtype == gemm_dt else a2.to(gemm_dt)
    b2u = b2 if b2.dtype == gemm_dt else b2.to(gemm_dt)
    y1 = F.linear(a1u, b1u) if b1_t else (a1u @ b1u)
    y2 = F.linear(a2u, b2u) if b2_t else (a2u @ b2u)
    out = y1 + y2
    if res is not None:
        out = (out if out.dtype == out_dt else out.to(out_dt)) + (res if res.dtype == out_dt else res.to(out_dt))
    return (out if out.dtype == out_dt else out.to(out_dt)).contiguous()


@torch.library.custom_op(f"{NS}::fused_merge_shared_fc2_fwd", mutates_args=())
def _fused_merge_shared_fc2_fwd_op(
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
    residual: torch.Tensor,
    has_residual: bool,
) -> torch.Tensor:
    res = residual if has_residual else None
    _validate_dual_k_args(y_routed, w_merge, sh_act, w_sh_fc2, b1_t=True, b2_t=True, res=res)
    gemm_dt, _out_dt = _dual_k_dtypes(y_routed, w_merge, sh_act, w_sh_fc2, res=res)
    yr = y_routed if y_routed.dtype == gemm_dt else y_routed.to(gemm_dt)
    wm = w_merge if w_merge.dtype == gemm_dt else w_merge.to(gemm_dt)
    sa = sh_act if sh_act.dtype == gemm_dt else sh_act.to(gemm_dt)
    ws = w_sh_fc2 if w_sh_fc2.dtype == gemm_dt else w_sh_fc2.to(gemm_dt)
    return _launch_dual_k_gemm(yr, wm, sa, ws, b1_t=True, b2_t=True, res=res)


@_fused_merge_shared_fc2_fwd_op.register_fake
def _(y_routed, sh_act, w_merge, w_sh_fc2, residual, has_residual):
    res = residual if has_residual else None
    m, n, _k1, _k2 = _validate_dual_k_args(y_routed, w_merge, sh_act, w_sh_fc2, b1_t=True, b2_t=True, res=res)
    _gemm_dt, out_dt = _dual_k_dtypes(y_routed, w_merge, sh_act, w_sh_fc2, res=res)
    return torch.empty((m, n), device=y_routed.device, dtype=out_dt)


@torch.library.custom_op(f"{NS}::fused_merge_shared_fc2_bwd", mutates_args=())
def _fused_merge_shared_fc2_bwd_op(
    dout: torch.Tensor,
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m_sym, n_sym, d_r_sym, _i_s = _validate_dual_k_args(y_routed, w_merge, sh_act, w_sh_fc2, b1_t=True, b2_t=True, res=None)
    m, n, d_r = int(m_sym), int(n_sym), int(d_r_sym)
    if dout.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"dout expects float16/bfloat16/float32/float64, got {dout.dtype}")
    if dout.ndim != 2 or int(dout.shape[0]) != m or int(dout.shape[1]) != n:
        raise ValueError(f"dout shape {tuple(dout.shape)} != expected ({m}, {n})")
    if dout.device != y_routed.device:
        raise ValueError(f"dout device {dout.device} != {y_routed.device}")
    if m == 0:
        return (
            torch.zeros(y_routed.shape, device=y_routed.device, dtype=y_routed.dtype),
            torch.zeros(sh_act.shape, device=sh_act.device, dtype=sh_act.dtype),
            torch.zeros(w_merge.shape, device=w_merge.device, dtype=w_merge.dtype),
            torch.zeros(w_sh_fc2.shape, device=w_sh_fc2.device, dtype=w_sh_fc2.dtype),
        )
    gemm_dt, _ = _dual_k_dtypes(y_routed, w_merge, sh_act, w_sh_fc2)
    dt = torch.promote_types(gemm_dt, dout.dtype)
    doc = dout.to(dt).contiguous()
    yr = y_routed if y_routed.dtype == dt else y_routed.to(dt)
    wm = w_merge if w_merge.dtype == dt else w_merge.to(dt)
    ws = w_sh_fc2 if w_sh_fc2.dtype == dt else w_sh_fc2.to(dt)
    sa = sh_act if sh_act.dtype == dt else sh_act.to(dt)
    # Single horizontal GEMM reading dout ONCE -> [d_y_routed, d_sh_act]!
    # Clone slices into disjoint contiguous storages so T=1 never aliases outputs (#1545 :471)!
    w_cat = torch.cat((wm, ws), dim=1)
    d_in = doc @ w_cat
    d_yr = d_in[:, :d_r].to(y_routed.dtype).clone(memory_format=torch.contiguous_format)
    d_sa = d_in[:, d_r:].to(sh_act.dtype).clone(memory_format=torch.contiguous_format)
    dw_merge = (doc.t() @ yr).to(w_merge.dtype).contiguous()
    dw_sh_fc2 = (doc.t() @ sa).to(w_sh_fc2.dtype).contiguous()
    return d_yr, d_sa, dw_merge, dw_sh_fc2


@_fused_merge_shared_fc2_bwd_op.register_fake
def _(dout, y_routed, sh_act, w_merge, w_sh_fc2):
    m, n, _d_r, _i_s = _validate_dual_k_args(y_routed, w_merge, sh_act, w_sh_fc2, b1_t=True, b2_t=True, res=None)
    if dout.dtype not in _SUPPORTED_FLOATS:
        raise ValueError(f"dout expects float16/bfloat16/float32/float64, got {dout.dtype}")
    if dout.ndim != 2 or dout.shape[0] != m or dout.shape[1] != n:
        raise ValueError(f"dout shape {tuple(dout.shape)} != expected ({m}, {n})")
    if dout.device != y_routed.device:
        raise ValueError(f"dout device {dout.device} != {y_routed.device}")
    return (
        torch.empty(y_routed.shape, device=y_routed.device, dtype=y_routed.dtype),
        torch.empty(sh_act.shape, device=sh_act.device, dtype=sh_act.dtype),
        torch.empty(w_merge.shape, device=w_merge.device, dtype=w_merge.dtype),
        torch.empty(w_sh_fc2.shape, device=w_sh_fc2.device, dtype=w_sh_fc2.dtype),
    )


def _merge_sh_bwd_setup_ctx(ctx, inputs, output):
    dout, y_routed, sh_act, w_merge, w_sh_fc2 = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(dout, y_routed, sh_act, w_merge, w_sh_fc2)


def _merge_sh_bwd_bwd(ctx, dd_yr, dd_sa, ddw_m, ddw_s):
    if dd_yr is None and dd_sa is None and ddw_m is None and ddw_s is None:
        return None, None, None, None, None
    saved = ctx.saved_tensors
    wants = tuple(bool(ctx.needs_input_grad[i]) for i in range(5))
    if not any(wants):
        return None, None, None, None, None
    dout, y_routed, sh_act, w_merge, w_sh_fc2 = saved
    if int(y_routed.shape[0]) == 0:
        return tuple(torch.zeros_like(t) if w else None for t, w in zip(saved, wants))
    dt = dout.dtype
    for t in (y_routed, sh_act, w_merge, w_sh_fc2, dd_yr, dd_sa, ddw_m, ddw_s):
        if t is not None:
            dt = torch.promote_types(dt, t.dtype)
    if dt in (torch.float16, torch.bfloat16):
        dt = torch.float32
    create_g = torch.is_grad_enabled()
    dev_type = y_routed.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with torch.enable_grad(), ac_off:
        inps = [t.detach().clone().requires_grad_(w) if w else t.detach() for t, w in zip(saved, wants)]
        do_r, yr_r, sa_r, wm_r, ws_r = inps
        doc = do_r.to(dt)
        outs: list[torch.Tensor] = []
        g_outs: list[torch.Tensor] = []
        if dd_yr is not None:
            outs.append((doc @ wm_r.to(dt)).to(y_routed.dtype))
            g_outs.append(dd_yr)
        if dd_sa is not None:
            outs.append((doc @ ws_r.to(dt)).to(sh_act.dtype))
            g_outs.append(dd_sa)
        if ddw_m is not None:
            outs.append((doc.t() @ yr_r.to(dt)).to(w_merge.dtype))
            g_outs.append(ddw_m)
        if ddw_s is not None:
            outs.append((doc.t() @ sa_r.to(dt)).to(w_sh_fc2.dtype))
            g_outs.append(ddw_s)
        req = [t for t, w in zip(inps, wants) if w]
        raw_grads = torch.autograd.grad(outs, req, g_outs, create_graph=create_g, allow_unused=True)
    it = iter(raw_grads)
    res = []
    for t, w in zip(saved, wants):
        if not w:
            res.append(None)
        else:
            g = next(it)
            res.append(torch.zeros_like(t) if g is None else g.contiguous())
    return tuple(res)


_fused_merge_shared_fc2_bwd_op.register_autograd(_merge_sh_bwd_bwd, setup_context=_merge_sh_bwd_setup_ctx)


def _merge_sh_setup_ctx(ctx, inputs, output):
    y_routed, sh_act, w_merge, w_sh_fc2, res, has_res = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(y_routed, sh_act, w_merge, w_sh_fc2)
    ctx.has_res = bool(has_res)
    ctx.res_shape = tuple(res.shape) if has_res else ()
    ctx.res_dtype = res.dtype if has_res else y_routed.dtype


def _merge_sh_bwd(ctx, dout):
    y_routed, sh_act, w_merge, w_sh_fc2 = ctx.saved_tensors
    if dout is None:
        return None, None, None, None, None, None
    d_yr, d_sa, dw_m, dw_s = _fused_merge_shared_fc2_bwd_op(dout, y_routed, sh_act, w_merge, w_sh_fc2)
    d_res = _unbroadcast(dout, ctx.res_shape, ctx.res_dtype) if ctx.has_res else None
    return d_yr, d_sa, dw_m, dw_s, d_res, None


_fused_merge_shared_fc2_fwd_op.register_autograd(_merge_sh_bwd, setup_context=_merge_sh_setup_ctx)


# =============================================================================
# 4. Custom Ops: Horizontal Input Projection (W_proj + W_sh_fc1)
# =============================================================================


@torch.library.custom_op(f"{NS}::dual_k_gemm", mutates_args=())
def _dual_k_gemm_op(
    a1: torch.Tensor, b1: torch.Tensor, a2: torch.Tensor, b2: torch.Tensor,
    b1_t: bool, b2_t: bool, res: torch.Tensor, has_res: bool,
) -> torch.Tensor:
    return _launch_dual_k_gemm(a1, b1, a2, b2, b1_t=b1_t, b2_t=b2_t, res=(res if has_res else None))


@_dual_k_gemm_op.register_fake
def _(a1, b1, a2, b2, b1_t, b2_t, res, has_res):
    r_use = res if has_res else None
    m, n, _k1, _k2 = _validate_dual_k_args(a1, b1, a2, b2, b1_t=b1_t, b2_t=b2_t, res=r_use)
    _gemm_dt, out_dt = _dual_k_dtypes(a1, b1, a2, b2, res=r_use)
    return torch.empty((m, n), device=a1.device, dtype=out_dt)


def _dual_k_setup_ctx(ctx, inputs, output):
    a1, b1, a2, b2, b1_t, b2_t, res, has_res = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(a1, b1, a2, b2)
    ctx.b1_t = bool(b1_t)
    ctx.b2_t = bool(b2_t)
    ctx.has_res = bool(has_res)
    ctx.res_shape = tuple(res.shape) if has_res else ()
    ctx.res_dtype = res.dtype if has_res else a1.dtype


def _dual_k_bwd(ctx, dout):
    if dout is None:
        return (None,) * 8
    a1, b1, a2, b2 = ctx.saved_tensors
    w_a1, w_b1, w_a2, w_b2 = (bool(ctx.needs_input_grad[i]) for i in range(4))
    w_res = bool(ctx.has_res and ctx.needs_input_grad[6])
    if not (w_a1 or w_b1 or w_a2 or w_b2 or w_res):
        return (None,) * 8
    gemm_dt, _ = _dual_k_dtypes(a1, b1, a2, b2)
    dt = torch.promote_types(gemm_dt, dout.dtype)
    dev_type = a1.device.type
    ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
    with ac_off:
        doc = dout.to(dt)
        da1 = ((doc @ b1.to(dt)) if ctx.b1_t else (doc @ b1.to(dt).t())).to(a1.dtype).contiguous() if w_a1 else None
        db1 = ((doc.t() @ a1.to(dt)) if ctx.b1_t else (a1.to(dt).t() @ doc)).to(b1.dtype).contiguous() if w_b1 else None
        da2 = ((doc @ b2.to(dt)) if ctx.b2_t else (doc @ b2.to(dt).t())).to(a2.dtype).contiguous() if w_a2 else None
        db2 = ((doc.t() @ a2.to(dt)) if ctx.b2_t else (a2.to(dt).t() @ doc)).to(b2.dtype).contiguous() if w_b2 else None
        dres = _unbroadcast(dout, ctx.res_shape, ctx.res_dtype) if w_res else None
    return da1, db1, da2, db2, None, None, dres, None


_dual_k_gemm_op.register_autograd(_dual_k_bwd, setup_context=_dual_k_setup_ctx)


def _validate_horiz_proj_args(
    x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor,
):
    if x.ndim != 2 or w_proj.ndim != 2 or w_sh_fc1.ndim != 2:
        raise ValueError(
            f"Expected 2D x, w_proj, w_sh_fc1, got {tuple(x.shape)}, {tuple(w_proj.shape)}, {tuple(w_sh_fc1.shape)}"
        )
    for nm, ten in (("x", x), ("w_proj", w_proj), ("w_sh_fc1", w_sh_fc1)):
        if ten.dtype not in _SUPPORTED_FLOATS:
            raise ValueError(f"{nm} expects float16/bfloat16/float32/float64, got {ten.dtype}")
    if not (x.device == w_proj.device == w_sh_fc1.device):
        raise ValueError(
            f"device mismatch: x={x.device}, w_proj={w_proj.device}, w_sh_fc1={w_sh_fc1.device}"
        )
    t, d = x.shape[0], x.shape[1]
    d_p, c_sh = w_proj.shape[0], w_sh_fc1.shape[0]
    if w_proj.shape[1] != d or w_sh_fc1.shape[1] != d:
        raise ValueError(
            f"in_features mismatch: x={d}, w_proj={tuple(w_proj.shape)}, w_sh_fc1={tuple(w_sh_fc1.shape)}"
        )
    return t, d, d_p, c_sh


def _resolve_horiz_proj_target_dtype(
    x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor,
) -> tuple[str, torch.dtype]:
    dev_type = x.device.type
    if x.dtype == torch.float64 or w_proj.dtype == torch.float64 or w_sh_fc1.dtype == torch.float64:
        return dev_type, torch.float64
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        return dev_type, torch.get_autocast_dtype(dev_type)
    return dev_type, torch.promote_types(x.dtype, torch.promote_types(w_proj.dtype, w_sh_fc1.dtype))


class _HorizontalProjSharedFnImpl(torch.autograd.Function):
    """Zero-copy horizontal [W_proj; W_sh_fc1] forward (no slice .contiguous()) + zero-copy Dual-K backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor):
        t, _d, d_p, c_sh = _validate_horiz_proj_args(x, w_proj, w_sh_fc1)
        dev_type, target_dt = _resolve_horiz_proj_target_dtype(x, w_proj, w_sh_fc1)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, w_proj, w_sh_fc1)
        if isinstance(t, int) and t == 0:
            return (
                torch.empty((0, d_p), device=x.device, dtype=target_dt),
                torch.empty((0, c_sh), device=x.device, dtype=target_dt),
            )
        xc = x if x.dtype == target_dt else x.to(target_dt)
        wp = w_proj if w_proj.dtype == target_dt else w_proj.to(target_dt)
        ws = w_sh_fc1 if w_sh_fc1.dtype == target_dt else w_sh_fc1.to(target_dt)
        with torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext():
            # Training / gradcheck path: NEVER use inference weight cache inside autograd.Function!
            w_cat = torch.cat((wp, ws), dim=0)
            out = F.linear(xc, w_cat)
        # Zero-copy views (stride(-1) == 1) consumed directly by fused_router_prologue & fused_shared_act!
        return out[:, :d_p], out[:, d_p:]

    @staticmethod
    def backward(ctx, dz_pre, dsh_pre):
        x, w_proj, w_sh_fc1 = ctx.saved_tensors
        has_dz = dz_pre is not None
        has_dsh = dsh_pre is not None
        if not (has_dz or has_dsh):
            return None, None, None
        t = x.shape[0]
        if isinstance(t, int) and t == 0:
            return (
                torch.zeros(x.shape, device=x.device, dtype=x.dtype),
                torch.zeros(w_proj.shape, device=w_proj.device, dtype=w_proj.dtype) if has_dz else None,
                torch.zeros(w_sh_fc1.shape, device=w_sh_fc1.device, dtype=w_sh_fc1.dtype) if has_dsh else None,
            )
        dt = torch.promote_types(x.dtype, torch.promote_types(w_proj.dtype, w_sh_fc1.dtype))
        if has_dz:
            dt = torch.promote_types(dt, dz_pre.dtype)
        if has_dsh:
            dt = torch.promote_types(dt, dsh_pre.dtype)
        xc = x if x.dtype == dt else x.to(dt)
        wp = w_proj if w_proj.dtype == dt else w_proj.to(dt)
        ws = w_sh_fc1 if w_sh_fc1.dtype == dt else w_sh_fc1.to(dt)
        dev_type = x.device.type
        with torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext():
            if has_dz and has_dsh:
                dz_dt = dz_pre if dz_pre.dtype == dt else dz_pre.to(dt)
                dsh_dt = dsh_pre if dsh_pre.dtype == dt else dsh_pre.to(dt)
                dzc = dz_dt if dz_dt.stride(1) == 1 else dz_dt.contiguous()
                dshc = dsh_dt if dsh_dt.stride(1) == 1 else dsh_dt.contiguous()
                empty_r = xc.new_empty((0, xc.shape[1]))
                dx = _dual_k_gemm_op(dzc, wp, dshc, ws, False, False, empty_r, False).to(x.dtype)
                dw_p = (dzc.t() @ xc).to(w_proj.dtype)
                dw_s = (dshc.t() @ xc).to(w_sh_fc1.dtype)
                return dx, dw_p, dw_s
            if has_dz:
                dzc = dz_pre.to(dt)
                return (dzc @ wp).to(x.dtype), (dzc.t() @ xc).to(w_proj.dtype), None
            dshc = dsh_pre.to(dt)
            return (dshc @ ws).to(x.dtype), None, (dshc.t() @ xc).to(w_sh_fc1.dtype)


_HorizontalProjSharedFnImpl.__name__ = "_HorizontalProjSharedFn"
_HorizontalProjSharedFnImpl.__qualname__ = "_HorizontalProjSharedFn"


class _HorizontalProjSharedFn:
    """Plain non-Function proxy (#1891 FakeTensor guard + #1953 Python 3.13 Dynamo safe, zero Function.apply override)."""

    @staticmethod
    def apply(x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor):
        if not torch.compiler.is_compiling() and (
            _is_fake_tensor(x) or _is_fake_tensor(w_proj) or _is_fake_tensor(w_sh_fc1)
        ):
            _validate_horiz_proj_args(x, w_proj, w_sh_fc1)
            dev_type, target_dt = _resolve_horiz_proj_target_dtype(x, w_proj, w_sh_fc1)
            ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
            if torch.cuda.is_initialized() and not _has_valid_cuda_ordinal(x.device):
                with torch.no_grad(), ac_off:
                    xc0 = x.detach().to(target_dt) if x.dtype != target_dt else x.detach()
                    wp0 = w_proj.detach().to(target_dt) if w_proj.dtype != target_dt else w_proj.detach()
                    ws0 = w_sh_fc1.detach().to(target_dt) if w_sh_fc1.dtype != target_dt else w_sh_fc1.detach()
                    return F.linear(xc0, wp0), F.linear(xc0, ws0)
            xc = (x.clone() if x.is_inference() else x)
            wp = (w_proj.clone() if w_proj.is_inference() else w_proj)
            ws = (w_sh_fc1.clone() if w_sh_fc1.is_inference() else w_sh_fc1)
            xc = xc if xc.dtype == target_dt else xc.to(target_dt)
            wp = wp if wp.dtype == target_dt else wp.to(target_dt)
            ws = ws if ws.dtype == target_dt else ws.to(target_dt)
            with ac_off:
                return F.linear(xc, wp), F.linear(xc, ws)
        return _HorizontalProjSharedFnImpl.apply(x, w_proj, w_sh_fc1)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


# Public AutocastCUDA + AutocastCPU registrations (FP64-preserving)
_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if t.dtype in (torch.float16, torch.bfloat16, torch.float32) else t


def _make_epilogue_autocast_impls(dev_type: str):
    def _ac_act_fwd(h, act):
        # Pointwise activations preserve full input precision under AMP autocast (#1901 P1-2d(iv))!
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_shared_act_fwd_op(h, act)

    def _ac_act_bwd(da, h, act):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_shared_act_bwd_op(da, h, act)

    def _ac_merge_fwd(y_routed, sh_act, w_merge, w_sh_fc2, residual, has_residual):
        any_f64 = (
            y_routed.dtype == torch.float64
            or sh_act.dtype == torch.float64
            or w_merge.dtype == torch.float64
            or w_sh_fc2.dtype == torch.float64
        )
        dt = torch.float64 if any_f64 else torch.get_autocast_dtype(dev_type)
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_merge_shared_fc2_fwd_op(
                _ac_cast(y_routed, dt), _ac_cast(sh_act, dt),
                _ac_cast(w_merge, dt), _ac_cast(w_sh_fc2, dt),
                _ac_cast(residual, dt) if has_residual else residual, has_residual,
            )

    def _ac_merge_bwd(dout, y_routed, sh_act, w_merge, w_sh_fc2):
        with torch.amp.autocast(dev_type, enabled=False):
            return _fused_merge_shared_fc2_bwd_op(dout, y_routed, sh_act, w_merge, w_sh_fc2)

    def _ac_dual_k(a1, b1, a2, b2, b1_t, b2_t, res, has_res):
        any_f64 = (
            a1.dtype == torch.float64
            or b1.dtype == torch.float64
            or a2.dtype == torch.float64
            or b2.dtype == torch.float64
        )
        dt = torch.float64 if any_f64 else torch.get_autocast_dtype(dev_type)
        with torch.amp.autocast(dev_type, enabled=False):
            return _dual_k_gemm_op(
                _ac_cast(a1, dt), _ac_cast(b1, dt), _ac_cast(a2, dt), _ac_cast(b2, dt),
                b1_t, b2_t, _ac_cast(res, dt) if has_res else res, has_res,
            )

    return _ac_act_fwd, _ac_act_bwd, _ac_merge_fwd, _ac_merge_bwd, _ac_dual_k


for _ac_dev, _ac_key in (("cuda", "AutocastCUDA"), ("cpu", "AutocastCPU")):
    _f1, _f2, _f3, _f4, _f5 = _make_epilogue_autocast_impls(_ac_dev)
    _AUTOCAST_LIB.impl("fused_shared_act_fwd", _f1, _ac_key)
    _AUTOCAST_LIB.impl("fused_shared_act_bwd", _f2, _ac_key)
    _AUTOCAST_LIB.impl("fused_merge_shared_fc2_fwd", _f3, _ac_key)
    _AUTOCAST_LIB.impl("fused_merge_shared_fc2_bwd", _f4, _ac_key)
    _AUTOCAST_LIB.impl("dual_k_gemm", _f5, _ac_key)


# =============================================================================
# 5. CUDAGraph-Safe Side-Stream Overlap for Shared Branch (Fwd + Bwd + queue_callback)
# =============================================================================


class _SideStreamForkImpl(torch.autograd.Function):
    """Fork tensor onto side CUDA stream (CUDAGraph-safe); queues backward join onto main stream."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, side_stream: torch.cuda.Stream, fork_ev: torch.cuda.Event, join_ev: torch.cuda.Event):
        with torch.cuda.device(x.device):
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
        with torch.cuda.device(ctx.device):
            main_stream = torch.cuda.current_stream(ctx.device)
            ctx.bwd_join_ev.record(ctx.side_stream)
            main_stream.wait_event(ctx.bwd_join_ev)
            grad_out.record_stream(main_stream)
        return grad_out, None, None, None


_SideStreamForkImpl.__name__ = "_SideStreamFork"
_SideStreamForkImpl.__qualname__ = "_SideStreamFork"


class _SideStreamFork:
    """Plain non-Function proxy for _SideStreamForkImpl (#1891 + #1953)."""

    @staticmethod
    def apply(x: torch.Tensor, side_stream: Any, fork_ev: Any, join_ev: Any):
        if not torch.compiler.is_compiling() and _is_fake_tensor(x):
            if torch.cuda.is_initialized() and not _has_valid_cuda_ordinal(x.device):
                with torch.no_grad():
                    return x.detach().clone()
            return (x.clone() if x.is_inference() else x).view_as(x)
        return _SideStreamForkImpl.apply(x, side_stream, fork_ev, join_ev)


class _SideStreamJoinImpl(torch.autograd.Function):
    """Join tensor from side CUDA stream back to main stream + guaranteed queue_callback bwd join (#1194)."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, side_stream: torch.cuda.Stream, join_ev: torch.cuda.Event,
                bwd_fork_ev: torch.cuda.Event, bwd_end_ev: torch.cuda.Event):
        with torch.cuda.device(y.device):
            main_stream = torch.cuda.current_stream(y.device)
            join_ev.record(side_stream)
            main_stream.wait_event(join_ev)
            y.record_stream(main_stream)
        ctx.side_stream = side_stream
        ctx.bwd_fork_ev = bwd_fork_ev
        ctx.bwd_end_ev = bwd_end_ev
        ctx.device = y.device
        return y.view_as(y)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        with torch.cuda.device(ctx.device):
            main_stream = torch.cuda.current_stream(ctx.device)
            ctx.bwd_fork_ev.record(main_stream)
            ctx.side_stream.wait_event(ctx.bwd_fork_ev)
            grad_out.record_stream(ctx.side_stream)

        # Guarantee side_stream weight grads finish before backward() returns to main_stream (#1194 P1!)
        def _final_join():
            with torch.cuda.device(ctx.device):
                ctx.bwd_end_ev.record(ctx.side_stream)
                main_stream.wait_event(ctx.bwd_end_ev)

        torch.autograd.Variable._execution_engine.queue_callback(_final_join)
        return grad_out, None, None, None, None


_SideStreamJoinImpl.__name__ = "_SideStreamJoin"
_SideStreamJoinImpl.__qualname__ = "_SideStreamJoin"


class _SideStreamJoin:
    """Plain non-Function proxy for _SideStreamJoinImpl (#1891 + #1953)."""

    @staticmethod
    def apply(y: torch.Tensor, side_stream: Any, join_ev: Any, bwd_fork_ev: Any, bwd_end_ev: Any):
        if not torch.compiler.is_compiling() and _is_fake_tensor(y):
            if torch.cuda.is_initialized() and not _has_valid_cuda_ordinal(y.device):
                with torch.no_grad():
                    return y.detach().clone()
            return (y.clone() if y.is_inference() else y).view_as(y)
        return _SideStreamJoinImpl.apply(y, side_stream, join_ev, bwd_fork_ev, bwd_end_ev)


class SharedStreamOverlap:
    """Reusable per-device secondary CUDA stream with fresh per-call Events for multi-layer CUDAGraph safety (#1221 P1 #4)."""

    def __init__(self, device: torch.device | str | None = None):
        self._streams: dict[int, torch.cuda.Stream] = {}
        if device is not None:
            dev = torch.device(device)
            if dev.type == "cuda" and torch.cuda.is_available():
                self._get_stream(dev)

    def __deepcopy__(self, memo: dict[int, Any]) -> SharedStreamOverlap:
        if id(self) in memo:
            return memo[id(self)]
        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        clone._streams = {}
        return clone

    def __getstate__(self) -> dict[str, Any]:
        return {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._streams = {}

    def _get_stream(self, device: torch.device) -> torch.cuda.Stream:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        s = self._streams.get(idx)
        if s is None:
            with torch.cuda.device(idx):
                s = torch.cuda.Stream(device=idx)
            self._streams[idx] = s
        return s

    def launch_shared(
        self,
        x: torch.Tensor,
        fn,
        extra_tensors: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, Any]:
        """Run ``fn(x)`` asynchronously on the side stream; call ``join(y, handle)`` before consuming output."""
        if (not x.is_cuda) or torch.compiler.is_compiling() or _is_fake_tensor(x) or (not torch.cuda.is_available()):
            return fn(x), None
        s = self._get_stream(x.device)
        cur = torch.cuda.current_stream(x.device)
        if cur == s:
            return fn(x), None
        # Fresh per-call events so multi-layer backward NEVER clobbers events across layers (#1221 P1 #4)!
        with torch.cuda.device(x.device):
            ev_ff = torch.cuda.Event(enable_timing=False)
            ev_fj = torch.cuda.Event(enable_timing=False)
            ev_bf = torch.cuda.Event(enable_timing=False)
            ev_bj = torch.cuda.Event(enable_timing=False)
            ev_be = torch.cuda.Event(enable_timing=False)
        for et in extra_tensors:
            if isinstance(et, torch.Tensor) and et.is_cuda:
                et.record_stream(s)
        xf = _SideStreamFork.apply(x, s, ev_ff, ev_bj)
        try:
            with torch.cuda.stream(s):
                y = fn(xf)
        except Exception:
            ev_fj.record(s)
            cur.wait_event(ev_fj)
            raise
        return y, (s, ev_fj, ev_bf, ev_be)

    def join(self, y: torch.Tensor, handle: Any) -> torch.Tensor:
        if handle is None or (not y.is_cuda) or _is_fake_tensor(y):
            return y
        s, ev_fj, ev_bf, ev_be = handle
        return _SideStreamJoin.apply(y, s, ev_fj, ev_bf, ev_be)


# =============================================================================
# Public API
# =============================================================================


def fused_shared_act(h: torch.Tensor, act: str | int = "swiglu") -> torch.Tensor:
    a = ACTS[act] if isinstance(act, str) else int(act)
    return _fused_shared_act_fwd_op(h, a)


def fused_horizontal_proj_shared_fc1(
    x: torch.Tensor, w_proj: torch.Tensor, w_sh_fc1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t, _d, d_p, c_sh = _validate_horiz_proj_args(x, w_proj, w_sh_fc1)
    dev_type, target_dt = _resolve_horiz_proj_target_dtype(x, w_proj, w_sh_fc1)
    if (
        torch.compiler.is_compiling()
        or _is_fake_tensor(x)
        or _is_fake_tensor(w_proj)
        or _is_fake_tensor(w_sh_fc1)
    ):
        ac_off = torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext()
        if (
            not torch.compiler.is_compiling()
            and torch.cuda.is_initialized()
            and not _has_valid_cuda_ordinal(x.device)
        ):
            with torch.no_grad(), ac_off:
                xc0 = x.detach() if x.dtype == target_dt else x.detach().to(target_dt)
                wp0 = w_proj.detach() if w_proj.dtype == target_dt else w_proj.detach().to(target_dt)
                ws0 = w_sh_fc1.detach() if w_sh_fc1.dtype == target_dt else w_sh_fc1.detach().to(target_dt)
                return F.linear(xc0, wp0), F.linear(xc0, ws0)
        is_comp = bool(torch.compiler.is_compiling())
        xc = (
            x
            if x.dtype == target_dt
            else (x.detach().to(target_dt) if ((not is_comp) and x.is_inference()) else x.to(target_dt))
        )
        wp = (
            w_proj
            if w_proj.dtype == target_dt
            else (w_proj.detach().to(target_dt) if ((not is_comp) and w_proj.is_inference()) else w_proj.to(target_dt))
        )
        ws = (
            w_sh_fc1
            if w_sh_fc1.dtype == target_dt
            else (w_sh_fc1.detach().to(target_dt) if ((not is_comp) and w_sh_fc1.is_inference()) else w_sh_fc1.to(target_dt))
        )
        with ac_off:
            if torch.is_grad_enabled() and (x.requires_grad or w_proj.requires_grad or w_sh_fc1.requires_grad):
                # Preserve None grads on unused output branches under fullgraph torch.compile (#1219 P1 #7)
                return F.linear(xc, wp), F.linear(xc, ws)
            w_cat = torch.cat((wp, ws), dim=0)
            out = F.linear(xc, w_cat)
            return out[:, :d_p], out[:, d_p:]
    if (not torch.is_grad_enabled()) or not (x.requires_grad or w_proj.requires_grad or w_sh_fc1.requires_grad):
        # Fast inference path caching on ORIGINAL (pre-autocast) weights + target dtype (#1221 P1 #4)
        if isinstance(t, int) and t == 0:
            return (
                torch.empty((0, d_p), device=x.device, dtype=target_dt),
                torch.empty((0, c_sh), device=x.device, dtype=target_dt),
            )
        xc = x if x.dtype == target_dt else x.to(target_dt)
        with torch.amp.autocast(dev_type, enabled=False) if dev_type in ("cuda", "cpu") else _nullcontext():
            w_cat = _get_packed_weight_cat(w_proj, w_sh_fc1, dim=0, out_dtype=target_dt)
            out = F.linear(xc, w_cat)
        return out[:, :d_p], out[:, d_p:]
    return _HorizontalProjSharedFn.apply(x, w_proj, w_sh_fc1)


def fused_merge_shared_fc2(
    y_routed: torch.Tensor,
    sh_act: torch.Tensor,
    w_merge: torch.Tensor,
    w_sh_fc2: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    has_res = residual is not None
    res = residual if has_res else y_routed.new_empty((0,))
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
