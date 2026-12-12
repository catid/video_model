"""Task G5 Part B: eager-elementwise + memcpy/memset fusions for the 400M H4-K4 `4H:4A` Walnut trunk.

Attribution (torch.profiler, compiled 400M HHAA 8x8x512, TF32, stack 06c0111 + 129f9da G1 ALL + 4d453a2 G4 exact +
39a1c59 G2 loss; `walnut_h4k4_runs/g5_elem_fusions_gb300_bench.json["attribution"]`): of the ~18.9 ms eager
elementwise + ~8.6 ms memcpy/memset per step, the largest lossless-removable chunks are

  1. GMoE shared-expert SwiGLU (`SwiGLUMLP.forward`: `fc1 -> chunk -> F.silu(g) * u -> fc2`, 4 layers, [M, 2176]):
       FWD silu 1.37 + mul 1.37 ms;  BWD MulBackward0 1.90 + silu_backward 1.56 + SplitBackward0 cat 0.75 ms.
     -> ONE Triton fwd kernel (h -> a) + ONE Triton bwd kernel (dA, h -> dH written in place of the cat), recomputing
        silu from the saved fc1 output.  Bit-identical to eager BF16/FP16/FP32 autograd (same `expf` / IEEE div_rn /
        per-op BF16 rounding points), and it no longer saves the [M, 2176] silu output (-285 MB/layer at 8x8x512).
  2. G4 `_gmm_k` empty-expert masking `torch.where(counts > 0, dW, zeros_like(dW))` ([256, 768, 512] + [256, 512, 384]
     per layer, 1.37 ms + zeros_like 0.19 ms) -> a masked-store Triton kernel that writes exact +0.0 only into empty
     experts' slices (no full-tensor pass).  Bit-identical.
  3. G1 `pre_fft_{btchw,bhl}_saved` custom-op autograd materialized zero grads for its saved-only outputs
     (qs/ks/vs/inv_ql2/rstd: 12 x [B,T,H,W,2048] `aten::zeros`, 0.51 ms).  -> `ctx.set_materialize_grads(False)` via a
     setup_context wrapper (the backward already handles None for dz/dv and ignores the rest).  Bit-identical.
  4. GMoE router FP32 view: `rin = z.float().view(t, G, d)` backward = ViewBackward0 reshape copy of a permuted FP32
     grad (1.44 ms) + ToCopyBackward0 cast.  -> a cast+view op whose backward is ONE strided FP32->BF16 copy kernel
     (einsum / its autograd untouched).  Bit-identical.
  5. Opt-in (`g1_below_5b_scope=True`, default off): G1 trunk moved below the 5b root `_module_execution_scope`
     (#2118) via the G3 canonicalizer, so the 5b slab reset / root cfg brackets the whole forward; exact inverse on
     unpatch.  Bit-identical, but measured +0.4 to +0.6 ms/step wall-clock on GB300 (HHAA 8x8x384 / 8x8x512, same-
     process A/B): the scope's per-forward host work outweighs the reclaimed amax memsets in the launch-bound forward.
  6. Opt-in (`norm2_add_norm=True`, default off): blocks whose norm2 is only 5b-wrapped use the fused
     `norm2.add_norm` in the Gluon/s15c unfused norm2+MLP path instead of eager `x_base + mix_delta` + norm2
     (forward bit-identical, backward BF16-ulp level).

All pieces are reversible (`unpatch_walnut_h4k4_g5_elem_fusions`), add no parameters / buffers, keep
`torch.compile(fullgraph=True)` + `DDP(static_graph=True)` working, and never edit `b300_400m_scratch/`.

Public API: `patch_walnut_h4k4_g5_elem_fusions(model, ...)`, `unpatch_walnut_h4k4_g5_elem_fusions(model)`,
`g5_swiglu(h)`, `g5_cast_view_fp32(z, groups)`.
"""
from __future__ import annotations

import threading
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

NS = "walnut_g5"
_G5_COMPILED_KERNELS: dict[Any, Any] = {}
_LOCK = threading.RLock()


def get_g5_compiled_kernels() -> dict[Any, Any]:
    return dict(_G5_COMPILED_KERNELS)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _G5_COMPILED_KERNELS:
        _G5_COMPILED_KERNELS[key] = ck


_FLOAT_DT = (torch.bfloat16, torch.float16, torch.float32)

# =============================================================================
# 1. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g5_swiglu_fwd_kernel(h_ptr, a_ptr, M, F_, BLOCK_M: tl.constexpr, BLOCK_F: tl.constexpr):
        """a = round(round(silu(g)) * u)  with  g = h[:, :F], u = h[:, F:]  (eager BF16/FP16/FP32 op order)."""
        pm = tl.program_id(0)
        pf = tl.program_id(1)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rf = pf * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = (rm[:, None] < M) & (rf[None, :] < F_)
        row = rm[:, None].to(tl.int64)
        off_h = row * (2 * F_) + rf[None, :]
        g = tl.load(h_ptr + off_h, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(h_ptr + off_h + F_, mask=mask, other=0.0).to(tl.float32)
        dt = a_ptr.dtype.element_ty
        # aten silu: x / (1 + expf(-x)) in FP32 opmath (IEEE div, full-precision expf), rounded to the I/O dtype
        s = tl.math.div_rn(g, 1.0 + libdevice.exp(-g)).to(dt).to(tl.float32)
        a = (s * u).to(dt)  # aten mul: exact FP32 product of two I/O-dtype values, one rounding
        tl.store(a_ptr + row * F_ + rf[None, :], a, mask=mask)

    @triton.jit
    def _g5_swiglu_bwd_kernel(da_ptr, h_ptr, dh_ptr, M, F_, BLOCK_M: tl.constexpr, BLOCK_F: tl.constexpr):
        """dH = [silu_backward(round(dA*u), g), round(dA*round(silu(g)))]  (eager MulBackward0 + SiluBackward0 + cat)."""
        pm = tl.program_id(0)
        pf = tl.program_id(1)
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rf = pf * BLOCK_F + tl.arange(0, BLOCK_F)
        mask = (rm[:, None] < M) & (rf[None, :] < F_)
        row = rm[:, None].to(tl.int64)
        off_h = row * (2 * F_) + rf[None, :]
        g = tl.load(h_ptr + off_h, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(h_ptr + off_h + F_, mask=mask, other=0.0).to(tl.float32)
        da = tl.load(da_ptr + row * F_ + rf[None, :], mask=mask, other=0.0).to(tl.float32)
        dt = dh_ptr.dtype.element_ty
        e = libdevice.exp(-g)
        s = tl.math.div_rn(g, 1.0 + e).to(dt).to(tl.float32)  # saved silu output of the eager graph
        ds = (da * u).to(dt).to(tl.float32)  # MulBackward0 grad_self
        du = (da * s).to(dt)  # MulBackward0 grad_other
        sig = tl.math.div_rn(1.0, 1.0 + e)
        # aten silu_backward: dy * s * (1 + x * (1 - s))  (FP32 opmath)
        dg = ((ds * sig) * tl.fma(g, 1.0 - sig, 1.0)).to(dt)
        tl.store(dh_ptr + off_h, dg, mask=mask)
        tl.store(dh_ptr + off_h + F_, du, mask=mask)

    @triton.jit
    def _g5_zero_empty_experts_kernel(dw_ptr, offs_ptr, MN, BLOCK: tl.constexpr):
        """dW[e] := +0.0 iff expert e received no rows (offs[e] <= offs[e-1]); masked stores only, no loads of dW.

        grid = (cdiv(M*N, BLOCK), E): the long axis on grid-x (2^31-1), experts on grid-y (<= 65535)."""
        pb = tl.program_id(0)
        e = tl.program_id(1)
        hi = tl.load(offs_ptr + e)
        lo = tl.load(offs_ptr + e - 1, mask=e > 0, other=0)
        empty = hi <= lo
        cols = pb * BLOCK + tl.arange(0, BLOCK)
        m = (cols < MN) & empty
        zero = tl.zeros((BLOCK,), dtype=dw_ptr.dtype.element_ty)
        tl.store(dw_ptr + e.to(tl.int64) * MN + cols, zero, mask=m)

    @triton.jit
    def _g5_strided_cast_3d_kernel(src_ptr, dst_ptr, R, G, D, s0, s1, s2,
                                   BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
        """dst[r, g*D + d] = cast(src[r, g, d]) for an arbitrarily-strided 3D src (contiguous [R, G*D] dst)."""
        pr = tl.program_id(0)
        pgd = tl.program_id(1)
        nd = tl.cdiv(D, BLOCK_D)
        gi = pgd // nd
        rd = (pgd % nd) * BLOCK_D + tl.arange(0, BLOCK_D)
        rr = pr * BLOCK_R + tl.arange(0, BLOCK_R)
        mask = (rr[:, None] < R) & (rd[None, :] < D)
        src_off = rr[:, None].to(tl.int64) * s0 + gi.to(tl.int64) * s1 + rd[None, :].to(tl.int64) * s2
        x = tl.load(src_ptr + src_off, mask=mask, other=0.0)
        dst_off = rr[:, None].to(tl.int64) * (G * D) + gi * D + rd[None, :]
        tl.store(dst_ptr + dst_off, x.to(dst_ptr.dtype.element_ty), mask=mask)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


# Tiles measured on GB300 at [65536, 2*2176] BF16 (4 warps, 0 B spills on sm_103a): fwd 16x128 = 146 us (5.9 TB/s),
# bwd 8x128 = 246 us (5.8 TB/s; the 16x128 bwd tile spills 2 B).
_SWIGLU_FWD_BM, _SWIGLU_BWD_BM, _SWIGLU_BF = 16, 8, 128


def _swiglu_grid(m: int, f: int, bm: int) -> tuple[int, int]:
    return (triton.cdiv(m, bm), triton.cdiv(f, _SWIGLU_BF))


def _swiglu_ref(h: torch.Tensor) -> torch.Tensor:
    g, u = h.chunk(2, dim=-1)
    return F.silu(g) * u


def _swiglu_bwd_ref(da: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    g, u = h.chunk(2, dim=-1)
    s = F.silu(g)
    ds = da * u
    du = da * s
    dg = torch.ops.aten.silu_backward(ds, g)
    return torch.cat((dg, du), dim=-1)


def _swiglu_kernel_ok(h: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and h.is_cuda and h.dtype in _FLOAT_DT and h.is_contiguous() and h.numel() > 0)


# =============================================================================
# 2. Custom ops: fused SwiGLU (fwd + bwd)
# =============================================================================


@torch.library.custom_op(f"{NS}::swiglu_fwd_v1", mutates_args=())
def _g5_swiglu_fwd_op(h: torch.Tensor) -> torch.Tensor:
    f2 = int(h.shape[-1])
    f = f2 // 2
    if not _swiglu_kernel_ok(h):
        return _swiglu_ref(h).contiguous()
    m = h.numel() // f2
    a = torch.empty((*h.shape[:-1], f), device=h.device, dtype=h.dtype)
    ck = _g5_swiglu_fwd_kernel[_swiglu_grid(m, f, _SWIGLU_FWD_BM)](h, a, m, f, BLOCK_M=_SWIGLU_FWD_BM,
                                                                   BLOCK_F=_SWIGLU_BF, num_warps=4)
    _record(("g5_swiglu_fwd", h.dtype), ck)
    return a


@_g5_swiglu_fwd_op.register_fake
def _(h):
    return h.new_empty((*h.shape[:-1], int(h.shape[-1]) // 2))


@torch.library.custom_op(f"{NS}::swiglu_bwd_v1", mutates_args=())
def _g5_swiglu_bwd_op(da: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    f2 = int(h.shape[-1])
    f = f2 // 2
    da = da.to(h.dtype)
    if not (_swiglu_kernel_ok(h) and da.is_cuda):
        return _swiglu_bwd_ref(da, h).contiguous()
    da = da.contiguous()
    m = h.numel() // f2
    dh = torch.empty_like(h, memory_format=torch.contiguous_format)
    ck = _g5_swiglu_bwd_kernel[_swiglu_grid(m, f, _SWIGLU_BWD_BM)](da, h, dh, m, f, BLOCK_M=_SWIGLU_BWD_BM,
                                                                   BLOCK_F=_SWIGLU_BF, num_warps=4)
    _record(("g5_swiglu_bwd", h.dtype), ck)
    return dh


@_g5_swiglu_bwd_op.register_fake
def _(da, h):
    return h.new_empty(h.shape)


def _swiglu_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    (h,) = inputs
    ctx.save_for_backward(h)


def _swiglu_backward(ctx: Any, da):
    (h,) = ctx.saved_tensors
    if da is None:
        return None
    return _g5_swiglu_bwd_op(da, h)


_g5_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_ctx)

_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_cast(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dt) if (t.dtype in _FLOAT_DT and t.dtype != dt) else t


def _swiglu_fwd_autocast(h):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g5_swiglu_fwd_op(_ac_cast(h, dt))


def _swiglu_bwd_autocast(da, h):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _g5_swiglu_bwd_op(_ac_cast(da, dt), _ac_cast(h, dt))


_AUTOCAST_LIB.impl("swiglu_fwd_v1", _swiglu_fwd_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("swiglu_bwd_v1", _swiglu_bwd_autocast, "AutocastCUDA")


def g5_swiglu(h: torch.Tensor) -> torch.Tensor:
    """`F.silu(g) * u` for `g, u = h.chunk(2, -1)` (fused fwd/bwd; bit-identical to the eager autograd graph)."""
    if int(h.shape[-1]) % 2 != 0:
        raise ValueError(f"g5_swiglu expects an even last dim, got {tuple(h.shape)}")
    if h.dtype == torch.float64 or not h.is_cuda:
        return _swiglu_ref(h)
    return _g5_swiglu_fwd_op(h.contiguous())


# =============================================================================
# 3. Custom ops: router FP32 cast-view with a single strided-copy backward
# =============================================================================


@torch.library.custom_op(f"{NS}::cast_view3_v1", mutates_args=())
def _g5_cast_view3_op(z: torch.Tensor, groups: int, out_dtype: torch.dtype) -> torch.Tensor:
    t, d = int(z.shape[0]), int(z.shape[1])
    y = z.to(out_dtype, memory_format=torch.contiguous_format)
    if y.data_ptr() == z.data_ptr():  # custom ops must not alias their inputs
        y = y.clone(memory_format=torch.contiguous_format)
    return y.view(t, int(groups), d // int(groups))


@_g5_cast_view3_op.register_fake
def _(z, groups, out_dtype):
    return z.new_empty((z.shape[0], int(groups), z.shape[1] // int(groups)), dtype=out_dtype)


@torch.library.custom_op(f"{NS}::strided_cast3_bwd_v1", mutates_args=())
def _g5_strided_cast3_op(g3: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    r, gg, d = (int(v) for v in g3.shape)
    out = torch.empty((r, gg * d), device=g3.device, dtype=out_dtype)
    if out.numel() == 0:
        return out
    if _HAS_TRITON and g3.is_cuda and g3.dtype in _FLOAT_DT and out_dtype in _FLOAT_DT:
        block_d = min(128, _next_pow2(d))
        grid = (triton.cdiv(r, 32), gg * triton.cdiv(d, block_d))
        ck = _g5_strided_cast_3d_kernel[grid](g3, out, r, gg, d, g3.stride(0), g3.stride(1), g3.stride(2),
                                              BLOCK_R=32, BLOCK_D=block_d, num_warps=4)
        _record(("g5_strided_cast3", g3.dtype, out_dtype, block_d), ck)
        return out
    out.view(r, gg, d).copy_(g3)
    return out


@_g5_strided_cast3_op.register_fake
def _(g3, out_dtype):
    return g3.new_empty((g3.shape[0], g3.shape[1] * g3.shape[2]), dtype=out_dtype)


def _cast_view_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    z, groups, out_dtype = inputs
    ctx.in_dtype = z.dtype


def _cast_view_backward(ctx: Any, g3):
    if g3 is None:
        return None, None, None
    return _g5_strided_cast3_op(g3, ctx.in_dtype), None, None


_g5_cast_view3_op.register_autograd(_cast_view_backward, setup_context=_cast_view_setup_ctx)


def _cast_view_autocast(z, groups, out_dtype):
    # Explicit `out_dtype` contract (FP32 router by design): never a silent autocast cast.
    with torch.amp.autocast("cuda", enabled=False):
        return _g5_cast_view3_op(z, groups, out_dtype)


def _strided_cast_autocast(g3, out_dtype):
    with torch.amp.autocast("cuda", enabled=False):
        return _g5_strided_cast3_op(g3, out_dtype)


_AUTOCAST_LIB.impl("cast_view3_v1", _cast_view_autocast, "AutocastCUDA")
_AUTOCAST_LIB.impl("strided_cast3_bwd_v1", _strided_cast_autocast, "AutocastCUDA")


def g5_cast_view_fp32(z: torch.Tensor, groups: int) -> torch.Tensor:
    """`z.float().view(t, groups, d // groups)` for 2D BF16/FP16 `z`; backward = one strided FP32 -> z.dtype copy."""
    return _g5_cast_view3_op(z.contiguous(), int(groups), torch.float32)


# =============================================================================
# 4. Patched methods
# =============================================================================

_SWIGLU_TAG = "_g5_orig_swiglu_forward"
_ROUTER_TAG = "_g5_orig_router_logits"


def _swiglu_has_custom_or_nvfp4(mod: nn.Module) -> bool:
    """Return True if `mod` uses NVFP4 or a native/custom `fused_swiglu` implementation."""
    if bool(getattr(mod, "_nvfp4_enabled", False)):
        return True
    if getattr(mod, "fused_swiglu", None) is not None:
        return True
    cls_fwd = getattr(type(mod), "forward", None)
    fn_globs = getattr(cls_fwd, "__globals__", None)
    if isinstance(fn_globs, dict) and callable(fn_globs.get("fused_swiglu", None)):
        return True
    return False


def _g5_swiglu_mlp_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        bool(getattr(self, "_g5_swiglu_delegate_native", False))
        or (bool(getattr(self, "_nvfp4_enabled", False)) and bool(getattr(self, "_nvfp4_active", False)) and x.is_cuda)
        or getattr(self, "fused_swiglu", None) is not None
    ):
        prev = self.__dict__.get(_SWIGLU_TAG)
        return prev(x) if prev is not None else type(self).forward(self, x)
    h = self.fc1(x)
    if (
        bool(getattr(self, "_g5_swiglu_enabled", True))
        and _swiglu_kernel_ok(h)
        and int(h.shape[-1]) % 2 == 0
        # eager silu*mul keeps h's dtype; only take the op when its AutocastCUDA cast would be a no-op
        and ((not torch.is_autocast_enabled("cuda")) or h.dtype == torch.get_autocast_dtype("cuda"))
    ):
        a = _g5_swiglu_fwd_op(h)
    else:
        g, u = h.chunk(2, dim=-1)
        a = F.silu(g) * u
    return self.fc2(a)


_ROUTER_KNOWN_NAMES = frozenset({
    "shape", "device", "type", "torch", "amp", "autocast", "inner_norm", "weight", "to", "dtype", "scale_g", "F",
    "rms_norm", "d_model", "eps", "_atleast_fp32", "view", "groups", "d_g", "router_w", "strict_fp32_router",
    "float32", "backends", "cuda", "matmul", "allow_tf32", "einsum", "per_group_norm", "reshape", "bfloat16",
    "experts_per_group", "fused_router_gemm", "router_logit_scale", "router_logit_softcap", "tanh",
})


def router_logits_mirrorable(mod: nn.Module) -> bool:
    fn = getattr(type(mod), "_router_logits", None)
    code = getattr(fn, "__code__", None)
    return code is not None and set(code.co_names) <= _ROUTER_KNOWN_NAMES


def _fused_router_gemm_fn() -> Any | None:
    try:
        from second_opt.vos.gmoe import fused_router_sort as _frs
    except Exception:  # pragma: no cover
        return None
    return getattr(_frs, "fused_router_gemm", None)


def mirror_router_logits(
    self: nn.Module,
    z_pre: torch.Tensor,
    rin_fn: Any | None,
    rms_fn: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Walnut `VideoGroupedMoE._router_logits` (per_group_norm, fused_router_gemm, router_logit_scale/softcap)
    with the einsum branch's `_atleast_fp32(z).view(t, G, d)` supplied by `rin_fn(z, G) -> (rin_fp32, z_out)`."""
    t = z_pre.shape[0]
    dev_type = z_pre.device.type
    groups, d_g = int(self.groups), int(self.d_g)
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        nw = self.inner_norm.weight
        if bool(getattr(self, "per_group_norm", False)):
            zg = z_pre.view(t, groups, d_g)
            z_unit = F.rms_norm(zg, (d_g,), None, self.inner_norm.eps)
            if nw is not None:
                nw_g = (nw.to(z_pre.dtype) * self.scale_g).view(1, groups, d_g)
                z = (z_unit * nw_g).reshape(t, self.d_model)
            else:
                z = (z_unit * self.scale_g).reshape(t, self.d_model)
        else:
            if nw is not None:
                nw_scaled = (nw.to(z_pre.dtype) * self.scale_g)
                z = (
                    rms_fn(z_pre, nw_scaled, float(self.inner_norm.eps))
                    if rms_fn is not None
                    else F.rms_norm(z_pre, (self.d_model,), nw_scaled, self.inner_norm.eps)
                )
            else:
                z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
        frg = _fused_router_gemm_fn()
        z_out = z
        if (
            frg is not None
            and (not bool(getattr(self, "strict_fp32_router", False)))
            and dev_type == "cuda"
            and z.dtype == torch.bfloat16
            and self.router_w.dtype == torch.float32
            and d_g >= 16
            and int(getattr(self, "experts_per_group", 0)) >= 16
            and t >= 64
        ):
            logits = frg(z.view(t, groups, d_g), self.router_w)
        else:
            if rin_fn is not None and z.is_cuda and z.dtype in (torch.bfloat16, torch.float16) and z.dim() == 2:
                rin, z_out = rin_fn(z, groups)
            else:
                z_rtr = z.float() if z.dtype in (torch.bfloat16, torch.float16) else z
                rin = z_rtr.view(t, groups, d_g)
            rw_f = self.router_w.to(rin.dtype)
            if self.strict_fp32_router and dev_type == "cuda" and rin.dtype == torch.float32:
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            else:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
        r_scale = float(getattr(self, "router_logit_scale", 1.0))
        if r_scale != 1.0:
            logits = logits * r_scale
        r_cap = float(getattr(self, "router_logit_softcap", 0.0))
        if r_cap > 0.0:
            logits = r_cap * torch.tanh(logits / r_cap)
    return z_out, logits


def _g5_cast_view_rin(z: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _g5_cast_view3_op(z, groups, torch.float32), z


def _g5_router_logits(self: nn.Module, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact parity with `VideoGroupedMoE._router_logits` (incl. `per_group_norm`, `router_logit_scale`,
    and `router_logit_softcap`) with `rin = _atleast_fp32(z).view(t, G, d)` fused."""
    use = bool(getattr(self, "_g5_router_enabled", True)) and _HAS_TRITON
    return mirror_router_logits(self, z_pre, _g5_cast_view_rin if use else None)


def _legacy_g5_router_logits_compat(self: nn.Module, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Audit-only legacy Gen-22 G5 router (global D-channel RMSNorm, no softcap) for faithful eval of
    archived checkpoints trained before the per_group_norm/softcap parity fix."""
    t = z_pre.shape[0]
    dev_type = z_pre.device.type
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        nw = self.inner_norm.weight
        if nw is not None:
            nw_scaled = (nw.to(z_pre.dtype) * self.scale_g)
            z = F.rms_norm(z_pre, (self.d_model,), nw_scaled, self.inner_norm.eps)
        else:
            z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
        if (
            z.is_cuda
            and z.dtype in (torch.bfloat16, torch.float16)
            and z.dim() == 2
            and _HAS_TRITON
        ):
            rin = _g5_cast_view3_op(z, int(self.groups), torch.float32)
            rdt = torch.float32
        else:
            z_rtr = z.float() if z.dtype in (torch.bfloat16, torch.float16) else z
            rin = z_rtr.view(t, self.groups, self.d_g)
            rdt = z_rtr.dtype
        rw_f = self.router_w.to(rdt)
        if self.strict_fp32_router and dev_type == "cuda" and rdt == torch.float32:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
    return z, logits


def patch_legacy_g5_router_compat(model: nn.Module) -> int:
    """Audit-only helper: install `_legacy_g5_router_logits_compat` on every `VideoGroupedMoE` in `model`."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    raw = _unwrap(model)
    n = 0
    for mod in raw.modules():
        if isinstance(mod, VideoGroupedMoE):
            mod._router_logits = types.MethodType(_legacy_g5_router_logits_compat, mod)
            n += 1
    return n


# =============================================================================
# 5. G4 `_gmm_k` (empty-expert masked zeroing) + G1 materialize-grads wrappers (module-level, refcounted)
# =============================================================================

_GLOBAL_STATE: dict[str, Any] = {"g4_refs": 0, "g4_orig": None, "g1_refs": 0, "g1_orig": {}}


def _zero_empty_experts(dw: torch.Tensor, offs: torch.Tensor, e: int, m: int, n: int) -> torch.Tensor:
    """Explicitly write exact +0.0 into every empty expert slice (`offs[e] <= offs[e-1]`), NaN-safe."""
    if _HAS_TRITON and dw.is_cuda and dw.is_contiguous() and tuple(dw.shape) == (e, m, n) and e <= 65535:
        mn = m * n
        block = 4096
        ck = _g5_zero_empty_experts_kernel[(triton.cdiv(mn, block), e)](dw, offs, mn, BLOCK=block, num_warps=4)
        _record(("g5_zero_empty_experts", dw.dtype), ck)
        return dw
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    return torch.where((counts > 0)[:, None, None], dw, torch.zeros_like(dw))


def _g5_gmm_k(
    a_t: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    e: int,
    out_dtype: torch.dtype | None = None,
    *,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """G4 `_gmm_k` with masked +0.0 empty-expert zeroing, optional FP32 master-weight output, and `0*NaN` route masking."""
    from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as g4

    m, n = int(a_t.shape[0]), int(b.shape[1])
    odt = out_dtype if out_dtype is not None else b.dtype
    if e == 0:
        return b.new_zeros((0, m, n), dtype=odt)
    if b.shape[0] == 0:
        return b.new_zeros((e, m, n), dtype=odt)
    if active_mask is not None:
        # Select literal zero for dropped/zero-gate rows on BOTH operands before GEMM so `0 * NaN` cannot poison dW.
        act = active_mask.to(device=b.device, dtype=torch.bool)
        if act.ndim != 1 or int(act.shape[0]) != int(b.shape[0]):
            raise ValueError(f"active_mask must have shape ({b.shape[0]},), got {tuple(act.shape)}")
        a_t = torch.where(act[None, :], a_t, a_t.new_zeros(()))
        b = torch.where(act[:, None], b, b.new_zeros(()))
    if (
        e > 0
        and b.shape[0] > 0
        and _HAS_TRITON
        and b.is_cuda
        and offs.dtype == torch.int32
        and int(offs.numel()) == int(e)
    ):
        if odt == torch.float32 and b.dtype == torch.bfloat16 and a_t.dtype == torch.bfloat16:
            # PyTorch 2.15 `F.grouped_mm` requires `out_dtype == mat_a.dtype`, so emit full 23-bit FP32 wgrad
            # directly via G4's TMA `g4_wgrad_fp32` (empty experts store exact 0.0), falling back to `wgrad_exact`.
            if hasattr(g4, "g4_wgrad_fp32") and e <= 65535:
                return g4.g4_wgrad_fp32(a_t.t(), b, offs, e)
            dw: torch.Tensor | None = None
            try:
                from second_opt.vos.gmoe import triton_grouped as _tg

                if hasattr(_tg, "wgrad_exact"):
                    dw = _tg.wgrad_exact(a_t.t().contiguous(), b.contiguous(), offs, e, out_dtype=torch.float32)
            except Exception:
                dw = None
            if dw is None:
                dw = F.grouped_mm(a_t.float(), b.float(), offs=offs, out_dtype=torch.float32)
            return _zero_empty_experts(dw, offs, e, m, n)
        es_a, es_b = int(a_t.element_size()), int(b.element_size())
        aligned_16b = (
            ((m * es_a) % 16 == 0)
            and ((n * es_b) % 16 == 0)
            and (a_t.data_ptr() % 16 == 0)
            and (b.data_ptr() % 16 == 0)
            and (
                (a_t.stride(0) == 1 and (a_t.stride(1) * es_a) % 16 == 0)
                or (a_t.stride(1) == 1 and (a_t.stride(0) * es_a) % 16 == 0)
            )
            and (
                (b.stride(0) == 1 and (b.stride(1) * es_b) % 16 == 0)
                or (b.stride(1) == 1 and (b.stride(0) * es_b) % 16 == 0)
            )
        )
        if b.dtype == torch.bfloat16 and a_t.dtype == torch.bfloat16 and odt == torch.bfloat16:
            if aligned_16b:
                dw = F.grouped_mm(a_t, b, offs=offs)
                return _zero_empty_experts(dw, offs, e, m, n)
            if hasattr(g4, "g4_wgrad_fp32") and e <= 65535:
                return g4.g4_wgrad_fp32(a_t.t(), b, offs, e).to(odt)
        if b.dtype == torch.float32 and a_t.dtype == torch.float32 and odt == torch.float32 and aligned_16b:
            dw = F.grouped_mm(a_t, b, offs=offs, out_dtype=torch.float32)
            return _zero_empty_experts(dw, offs, e, m, n)
    orig = _GLOBAL_STATE["g4_orig"] or g4._gmm_k
    if out_dtype is not None:
        try:
            dw = orig(a_t, b, offs, e, out_dtype=out_dtype)
        except TypeError:
            if odt == torch.float32 and (a_t.dtype != torch.float32 or b.dtype != torch.float32):
                # Promote half-precision operands to FP32 before calling 4-arg fallback so
                # FP32 master gradients are NEVER rounded through BF16/FP16!
                dw = orig(a_t.float(), b.float(), offs, e)
                if dw.dtype != odt:
                    dw = dw.to(dtype=odt)
            else:
                dw = orig(a_t, b, offs, e).to(dtype=odt)
    else:
        dw = orig(a_t, b, offs, e)
    return _zero_empty_experts(dw, offs, e, m, n) if int(offs.numel()) == int(e) else dw


def _install_g4_gmm_k() -> bool:
    try:
        from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as g4
    except Exception:  # pragma: no cover
        return False
    with _LOCK:
        if _GLOBAL_STATE["g4_refs"] == 0 and _GLOBAL_STATE["g4_orig"] is None:  # orig kept => still in the chain
            _GLOBAL_STATE["g4_orig"] = g4._gmm_k
            g4._gmm_k = _g5_gmm_k
        _GLOBAL_STATE["g4_refs"] += 1
    return True


def _uninstall_g4_gmm_k() -> None:
    from second_opt.vos.sm103_speedups import gmoe_bf16_align128_bwd_dw as g4

    with _LOCK:
        if _GLOBAL_STATE["g4_refs"] <= 0:
            return
        _GLOBAL_STATE["g4_refs"] -= 1
        if _GLOBAL_STATE["g4_refs"] == 0:
            if g4._gmm_k is _g5_gmm_k and _GLOBAL_STATE["g4_orig"] is not None:
                g4._gmm_k = _GLOBAL_STATE["g4_orig"]
                _GLOBAL_STATE["g4_orig"] = None
            # else: buried under a later wrapper -> keep `g4_orig` (valid pass-through, no recursion) (#2224)


_G1_SAVED_OPS = ("_g1_pre_fft_btchw_saved_fwd_op", "_g1_pre_fft_bhl_saved_fwd_op")


def _make_no_materialize(orig_setup: Any) -> Any:
    def _setup_no_materialize(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        orig_setup(ctx, inputs, output)
        # Saved-only outputs (inv_ql2 / rstd / qs / ks / vs) never receive grads; the backward dispatch already maps
        # None dz / dv to zeros and ignores the rest, so skipping their zero materialization is bit-identical.
        ctx.set_materialize_grads(False)

    _setup_no_materialize._g5_wrapped = orig_setup  # type: ignore[attr-defined]
    return _setup_no_materialize


def _install_g1_no_materialize() -> int:
    """Returns the number of wrapped G1 ops, or -1 if G1 is unavailable (nothing installed, no refcount taken)."""
    try:
        from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1
    except Exception:  # pragma: no cover
        return -1
    n = 0
    with _LOCK:
        if _GLOBAL_STATE["g1_refs"] == 0:
            for name in _G1_SAVED_OPS:
                op = getattr(g1, name, None)
                fn = getattr(op, "_setup_context_fn", None)
                if op is None or fn is None or getattr(fn, "_g5_wrapped", None) is not None:
                    continue
                _GLOBAL_STATE["g1_orig"][name] = fn
                op._setup_context_fn = _make_no_materialize(fn)
                n += 1
        else:
            n = len(_GLOBAL_STATE["g1_orig"])
        _GLOBAL_STATE["g1_refs"] += 1
    return n


def _uninstall_g1_no_materialize() -> None:
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1

    with _LOCK:
        if _GLOBAL_STATE["g1_refs"] <= 0:
            return
        _GLOBAL_STATE["g1_refs"] -= 1
        if _GLOBAL_STATE["g1_refs"] == 0:
            for name, fn in list(_GLOBAL_STATE["g1_orig"].items()):
                op = getattr(g1, name, None)
                cur = getattr(op, "_setup_context_fn", None)
                if op is not None and getattr(cur, "_g5_wrapped", None) is fn:
                    op._setup_context_fn = fn
            _GLOBAL_STATE["g1_orig"].clear()


# =============================================================================
# 6. Opt-in: 5b-wrapped norm2 -> fused `add_norm` in the s15c / Gluon unfused norm2+MLP path
# =============================================================================
#
# The 5b patch binds `norm2.forward` / `norm2.add_norm` as `_BoundPatchedMethod` instances, which the Gluon/s15c
# dispatch (`_w13_has_hooks_or_custom_fwd`, `_gluon_has_custom_method`) treats as foreign custom methods. Every block
# therefore takes `_gluon_run_unfused_norm2_mlp`'s first branch: an eager `x_base + mix_delta` (BF16 add, 4+4 calls,
# ~1.0 ms fwd) + `norm2(x_sum)`, whose backward accumulates the residual-stream grad with another eager add (~1.0 ms).
# With `norm2_add_norm=True` blocks whose norm2 is *only* 5b-wrapped take the function's own fused branch
# `norm2.add_norm(x_base, mix_delta)` (5b `_EagerAddRMSNormZmFn`, the lossless 5b zero-memset fused Add+RMSNorm).
# Forward is bit-identical; the backward adds the residual grad in FP32 inside the RMSNorm-bwd kernel (one rounding
# instead of two), so grads differ at the BF16-ulp level -> opt-in (default off).

_N2_STATE: dict[str, Any] = {"refs": 0, "orig": None}


def _is_5b_bound(fn: Any, name: str) -> bool:
    return type(fn).__name__ == "_BoundPatchedMethod" and getattr(getattr(fn, "_fn", None), "__name__", "") == name


def _norm2_only_5b_wrapped(norm2: Any) -> bool:
    from second_opt import model as _sm

    if not isinstance(norm2, _sm.RMSNorm) or type(norm2).forward is not _sm.RMSNorm.forward:
        return False
    if type(norm2).add_norm is not _sm.RMSNorm.add_norm:
        return False
    if norm2._forward_hooks or norm2._forward_pre_hooks or norm2._backward_hooks or norm2._backward_pre_hooks:
        return False
    d = norm2.__dict__
    return _is_5b_bound(d.get("forward"), "_patched_rmsnorm_forward") and _is_5b_bound(
        d.get("add_norm"), "_patched_rmsnorm_add_norm"
    )


def _g5_run_unfused_norm2_mlp(self: nn.Module, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float):
    from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gh

    orig = _N2_STATE["orig"]
    if (
        bool(self.__dict__.get("_g5_norm2_add_norm", False))
        and not gh._gluon_has_global_module_hooks()
        and _norm2_only_5b_wrapped(getattr(self, "norm2", None))
        and isinstance(x_base, torch.Tensor)
        and isinstance(mix_delta, torch.Tensor)
        and x_base.shape == mix_delta.shape
        and x_base.dtype == mix_delta.dtype
    ):
        from second_opt.vos.models import _drop_path

        x_sum, h2 = self.norm2.add_norm(x_base, mix_delta)
        return x_sum, _drop_path(self.mlp(h2), dp, self.training)
    return orig(self, x_base, mix_delta, dp)


def _install_norm2_swap() -> bool:
    try:
        from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gh
    except Exception:  # pragma: no cover
        return False
    with _LOCK:
        if _N2_STATE["refs"] == 0 and _N2_STATE["orig"] is None:  # orig kept => still in the chain (buried)
            _N2_STATE["orig"] = gh._gluon_run_unfused_norm2_mlp
            gh._gluon_run_unfused_norm2_mlp = _g5_run_unfused_norm2_mlp
        _N2_STATE["refs"] += 1
    return True


def _uninstall_norm2_swap() -> None:
    from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gh

    with _LOCK:
        if _N2_STATE["refs"] <= 0:
            return
        _N2_STATE["refs"] -= 1
        if _N2_STATE["refs"] == 0:
            if gh._gluon_run_unfused_norm2_mlp is _g5_run_unfused_norm2_mlp and _N2_STATE["orig"] is not None:
                gh._gluon_run_unfused_norm2_mlp = _N2_STATE["orig"]
                _N2_STATE["orig"] = None
            # else: buried under a later layer (e.g. G8 B-2) -> keep `orig` so we stay a valid pass-through (#2222)


# =============================================================================
# 7. G1 trunk below the 5b root `_module_execution_scope` (#2118) -- reversible
# =============================================================================


def _canonicalize_g1_below_5b(raw: nn.Module) -> list[str] | None:
    """Re-layer `[G1] -> [5B_SCOPE] -> BASE` to `[5B_SCOPE] -> G1 -> BASE` (G3 canonicalizer). Returns the old chain."""
    try:
        from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as g3
    except Exception:  # pragma: no cover
        return None
    before = g3._chain_labels(raw)
    if "G1" not in before or "5B_SCOPE" not in before or before.index("G1") > before.index("5B_SCOPE"):
        return None
    if g3.canonicalize_walnut_h4k4_forward_chain(raw):
        return before
    return None


def _undo_canonicalize(raw: nn.Module, before: list[str]) -> bool:
    """Exact inverse for the G5-only case `before == [G1, 5B_SCOPE.., BASE]` (QM/ALF layering is G3's domain)."""
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as g3

    cur = g3._chain_labels(raw)
    if not before or before[0] != "G1" or any(lb in ("QM", "ALF") for lb in before + cur):
        return False
    rest = before[1:]
    lead = 0
    while lead < len(rest) and rest[lead] == "5B_SCOPE":
        lead += 1
    if cur != rest[:lead] + ["G1"] + rest[lead:]:  # someone re-layered since: leave it to its owner
        return False
    node = g3._extract(raw, g3._is_g1_trunk)
    if node is None:
        return False
    top = raw.__dict__.get("forward", None)
    node.orig_callable = top if top is not None else types.MethodType(type(raw).forward, raw)
    raw.forward = node
    return g3._chain_labels(raw) == before


# =============================================================================
# 8. Reversible patcher
# =============================================================================


def _unwrap(model: nn.Module) -> nn.Module:
    raw = model
    seen: set[int] = set()
    while id(raw) not in seen:
        seen.add(id(raw))
        nxt = getattr(raw, "module", None)
        if not isinstance(nxt, nn.Module):
            nxt = getattr(raw, "_orig_mod", None)
        if not isinstance(nxt, nn.Module):
            break
        raw = nxt
    return raw


def _bind(mod: nn.Module, name: str, tag: str, fn: Any) -> bool:
    if tag in mod.__dict__:
        return False
    mod.__dict__[tag] = mod.__dict__.get(name, None)
    setattr(mod, name, types.MethodType(fn, mod))
    return True


def _unbind(mod: nn.Module, name: str, tag: str, expected_fn: Any = None) -> bool:
    if tag not in mod.__dict__:
        return False
    cur = mod.__dict__.get(name)
    if expected_fn is not None and not (
        isinstance(cur, types.MethodType) and cur.__self__ is mod and cur.__func__ is expected_fn
    ):
        # Buried under a later instance-method wrapper (e.g. G8 B-2): never clobber the outer wrapper;
        # leave `tag` intact if needed by fallbacks so teardown in non-LIFO order stays safe.
        return False
    prev = mod.__dict__.pop(tag)
    if prev is None:
        mod.__dict__.pop(name, None)
    else:
        mod.__dict__[name] = prev
    return True


def patch_walnut_h4k4_g5_elem_fusions(
    model: nn.Module,
    *,
    swiglu: bool = True,
    router_cast: bool = True,
    g4_empty_expert_zero: bool = True,
    g1_no_materialize: bool = True,
    g1_below_5b_scope: bool = False,
    norm2_add_norm: bool = False,
) -> dict[str, Any]:
    """Install the G5 fusions on `model` (idempotent, reversible).

    Default pieces are bit-identical; `g1_below_5b_scope=True` (opt-in) is bit-identical but measured perf-negative;
    `norm2_add_norm=True` (opt-in) is BF16-ulp-level in the backward only.

    Scope: `swiglu` / `router_cast` / `g1_below_5b_scope` are per-model (instance attributes / this model's forward
    chain). `g4_empty_expert_zero` (G4 module global `_gmm_k`), `g1_no_materialize` (G1 op `_setup_context_fn`) and
    `norm2_add_norm` (Gluon module global `_gluon_run_unfused_norm2_mlp`, gated per block by `_g5_norm2_add_norm`) are
    PROCESS-WIDE swaps while their refcount > 0: the first two are bit-identical for every model in the process; the
    norm2 swap only changes blocks that carry the per-block flag.
    """
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE

    raw = _unwrap(model)
    if raw.__dict__.get("_g5_patch_cfg") is not None:
        return dict(raw.__dict__["_g5_patch_cfg"])
    rep: dict[str, Any] = {"swiglu": 0, "router_cast": 0, "g4_empty_expert_zero": False, "g1_no_materialize": -1,
                           "g1_below_5b_scope": None, "norm2_add_norm": 0}
    for mod in raw.modules():
        if (
            swiglu
            and isinstance(mod, SwiGLUMLP)
            and "forward" not in mod.__dict__
            and type(mod).forward is SwiGLUMLP.forward
        ):
            if _bind(mod, "forward", _SWIGLU_TAG, _g5_swiglu_mlp_forward):
                mod.__dict__["_g5_swiglu_delegate_native"] = _swiglu_has_custom_or_nvfp4(mod)
                rep["swiglu"] += 1
        if router_cast and isinstance(mod, VideoGroupedMoE) and "_router_logits" not in mod.__dict__:
            if type(mod)._router_logits is VideoGroupedMoE._router_logits:
                if _bind(mod, "_router_logits", _ROUTER_TAG, _g5_router_logits):
                    rep["router_cast"] += 1
    if g4_empty_expert_zero:
        rep["g4_empty_expert_zero"] = _install_g4_gmm_k()
    if g1_no_materialize:
        rep["g1_no_materialize"] = _install_g1_no_materialize()
    if g1_below_5b_scope:
        rep["g1_below_5b_scope"] = _canonicalize_g1_below_5b(raw)
    if norm2_add_norm:
        blocks = [b for b in raw.modules() if _norm2_only_5b_wrapped(getattr(b, "norm2", None))
                  and hasattr(b, "_apply_norm2_mlp_pair")]
        if blocks and _install_norm2_swap():
            for b in blocks:
                b.__dict__["_g5_norm2_add_norm"] = True
            rep["norm2_add_norm"] = len(blocks)
    raw.__dict__["_g5_patch_cfg"] = dict(rep)
    return rep


def unpatch_walnut_h4k4_g5_elem_fusions(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap(model)
    cfg = raw.__dict__.pop("_g5_patch_cfg", None)
    rep = {"swiglu": 0, "router_cast": 0}
    for mod in raw.modules():
        if _unbind(mod, "forward", _SWIGLU_TAG, expected_fn=_g5_swiglu_mlp_forward):
            mod.__dict__.pop("_g5_swiglu_delegate_native", None)
            rep["swiglu"] += 1
        if _unbind(mod, "_router_logits", _ROUTER_TAG, expected_fn=_g5_router_logits):
            rep["router_cast"] += 1
        mod.__dict__.pop("_g5_norm2_add_norm", None)
    if cfg is not None:
        if cfg.get("g4_empty_expert_zero"):
            _uninstall_g4_gmm_k()
        if int(cfg.get("g1_no_materialize", -1)) >= 0:
            _uninstall_g1_no_materialize()
        if int(cfg.get("norm2_add_norm", 0)) > 0:
            _uninstall_norm2_swap()
        if cfg.get("g1_below_5b_scope"):
            rep["g1_below_5b_scope_restored"] = _undo_canonicalize(raw, list(cfg["g1_below_5b_scope"]))
    return rep
