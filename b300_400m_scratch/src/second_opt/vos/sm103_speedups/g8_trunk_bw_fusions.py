"""Task G8 Part B-2: remove eager BF16 residual `add` / grad-accumulation kernels at 400M H4-K4 trunk seams.

Walnut port of `f216ae6:g8_trunk_bw_fusions.py` with production safety hardening:
  - Defaults: `norm2_add_norm=True`, `norm2_impl="5b"`, `router_cast_fork=False`, `gmoe_dual_linear=False`,
    `slim_walker_add_norm=False` (ALF is pruned from 400M; router & dual-linear stay opt-in).
  - If `router_cast_fork=True` is explicitly passed: preserves Walnut's full `VideoGroupedMoE._router_logits`
    semantics (`per_group_norm`, `fused_router_gemm`, `router_logit_scale`, `router_logit_softcap`,
    `strict_fp32_router`), with zero divergence between `torch.no_grad()` and grad-enabled execution.
  - If `gmoe_dual_linear=True` is explicitly passed: strictly requires exact `nn.Linear` (skips `FP8Linear`),
    auto-skips NVFP4-enabled/active modules both at patch time and runtime, validates tensor versions and autocast
    context before consuming pending cached `h`, and computes FP32 master `dW` directly via `torch.mm(..., out_dtype=fp32)`.
  - `norm2_add_norm`: refcounted, buried-unpatch safe, ownership-checked, and forward bit-exact.
"""
from __future__ import annotations

import threading
import types
import weakref
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False

_LOCK = threading.RLock()
_G8B2_COMPILED_KERNELS: dict[Any, Any] = {}
G8B2_STATS: dict[str, int] = {
    "n2_fused": 0,
    "n2_fallback": 0,
    "router_fork": 0,
    "router_fallback": 0,
    "dual_linear": 0,
    "dual_fallback": 0,
    "walker_n2": 0,
    "walker_fallback": 0,
}
_HALF_DT = (torch.bfloat16, torch.float16)


def get_g8b2_compiled_kernels() -> dict[Any, Any]:
    return dict(_G8B2_COMPILED_KERNELS)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _G8B2_COMPILED_KERNELS:
        _G8B2_COMPILED_KERNELS[key] = ck


def _g8rms() -> Any | None:
    try:
        from second_opt.vos.sm103_speedups import g8_rmsnorm_sm103 as m
    except Exception:  # pragma: no cover
        return None
    return m if hasattr(m, "g8_add_rmsnorm") and hasattr(m, "g8_rmsnorm") else None


def _global_hooks() -> bool:
    m = nn.modules.module
    return bool(
        getattr(m, "_global_forward_pre_hooks", None)
        or getattr(m, "_global_forward_hooks", None)
        or getattr(m, "_global_backward_pre_hooks", None)
        or getattr(m, "_global_backward_hooks", None)
    )


def _mod_hooks(*mods: nn.Module) -> bool:
    return any(
        m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
        for m in mods
    )


# =============================================================================
# 1. Triton: fused FP32 -> half cast + residual-grad accumulate (router fork backward)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g8b2_cast_acc_kernel(
        drin_ptr, dz_ptr, out_ptr, T, s_rt, s_rg, s_rd, s_dz,
        G: tl.constexpr, D: tl.constexpr, HAS_DZ: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        """out[t, g*D + d] = round(f32(round_half(d_rin[t, g, d])) + f32(dz[t, g*D + d]))  (cast-then-add order)."""
        pt = tl.program_id(0)
        pc = tl.program_id(1)
        g = pc // tl.cdiv(D, BLOCK_D)
        d0 = (pc % tl.cdiv(D, BLOCK_D)) * BLOCK_D
        rows = (pt * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        dd = d0 + tl.arange(0, BLOCK_D)
        m = (rows < T)[:, None] & (dd < D)[None, :]
        src = drin_ptr + rows[:, None] * s_rt + g.to(tl.int64) * s_rg + dd[None, :].to(tl.int64) * s_rd
        v = tl.load(src, mask=m, other=0.0).to(out_ptr.dtype.element_ty)
        cols = g * D + dd
        if HAS_DZ:
            dz = tl.load(dz_ptr + rows[:, None] * s_dz + cols[None, :], mask=m, other=0.0)
            v = (v.to(tl.float32) + dz.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + rows[:, None] * (G * D) + cols[None, :], v, mask=m)


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def g8b2_cast_accumulate(d_rin: torch.Tensor, dz: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor:
    """`d_rin.to(out_dtype).reshape(t, G*D) (+ dz)` in one pass; eager fallback with the same rounding sequence."""
    t, gg, d = (int(v) for v in d_rin.shape)
    ok = (
        _HAS_TRITON
        and d_rin.is_cuda
        and d_rin.dtype == torch.float32
        and out_dtype in _HALF_DT
        and (
            dz is None
            or (
                dz.is_cuda
                and dz.device == d_rin.device
                and dz.dtype == out_dtype
                and dz.dim() == 2
                and dz.stride(1) == 1
                and tuple(dz.shape) == (t, gg * d)
            )
        )
    )
    if not ok:
        r = d_rin.to(out_dtype).reshape(t, gg * d)
        return r if dz is None else (dz + r)
    out = torch.empty((t, gg * d), device=d_rin.device, dtype=out_dtype)
    if out.numel() == 0:
        return out
    block_d = min(256, _next_pow2(d))
    block_t = 8
    grid = (triton.cdiv(t, block_t), gg * triton.cdiv(d, block_d))
    dzp = dz if dz is not None else out
    with torch.cuda.device(d_rin.device):
        ck = _g8b2_cast_acc_kernel[grid](
            d_rin, dzp, out, t, d_rin.stride(0), d_rin.stride(1), d_rin.stride(2),
            dzp.stride(0), G=gg, D=d, HAS_DZ=dz is not None, BLOCK_T=block_t,
            BLOCK_D=block_d, num_warps=4,
        )
    _record(("g8b2_cast_acc", out_dtype, gg, d, dz is not None, block_d), ck)
    return out


# =============================================================================
# 2. Opt-in (default OFF): router cast fork preserving full Walnut router semantics
# =============================================================================


class _G8B2CastForkFn(torch.autograd.Function):
    """`(z.float().view(t, G, d), z_alias)`; backward = one fused cast+accumulate kernel."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        ctx.z_dtype = z.dtype
        t, c = int(z.shape[0]), int(z.shape[1])
        rin = z.to(torch.float32, memory_format=torch.contiguous_format)
        if rin.data_ptr() == z.data_ptr():
            rin = rin.clone(memory_format=torch.contiguous_format)
        return rin.view(t, int(groups), c // int(groups)), z.view(z.shape)

    @staticmethod
    def backward(ctx: Any, d_rin: torch.Tensor | None, dz: torch.Tensor | None):
        if d_rin is None:
            return dz, None
        if dz is not None and (dz.dim() != 2 or dz.stride(1) != 1):
            dz = dz.contiguous()
        return g8b2_cast_accumulate(d_rin, dz, ctx.z_dtype), None


def _g8b2_router_logits(self: nn.Module, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Walnut-safe router cast fork preserving `per_group_norm`, `fused_router_gemm`, `router_logit_scale`,
    `router_logit_softcap`, and `strict_fp32_router` identically across `no_grad` and grad-enabled execution."""
    prev = self.__dict__.get(_ROUTER_TAG)
    cfg = self.__dict__.get(_ROUTER_CFG) or {}
    if (
        torch.compiler.is_compiling()
        or not z_pre.is_cuda
        or z_pre.dim() != 2
        or z_pre.dtype not in _HALF_DT
        or not bool(getattr(self, "_g5_router_enabled", True))
        or (int(self.d_model) % int(self.groups)) != 0
    ):
        G8B2_STATS["router_fallback"] += 1
        return prev(z_pre) if prev is not None else type(self)._router_logits(self, z_pre)

    t = int(z_pre.shape[0])
    dev_type = z_pre.device.type
    nw = self.inner_norm.weight
    per_group_norm = bool(getattr(self, "per_group_norm", False))
    use_g8_norm = (cfg.get("router_norm") == "g8") and (not per_group_norm)
    rms = _g8rms() if use_g8_norm else None

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        if per_group_norm:
            zg = z_pre.view(t, self.groups, self.d_g)
            z_unit = F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
            if nw is not None:
                nw_g = (nw.to(z_pre.dtype) * self.scale_g).view(1, self.groups, self.d_g)
                z = (z_unit * nw_g).reshape(t, self.d_model)
            else:
                z = (z_unit * self.scale_g).reshape(t, self.d_model)
        else:
            if nw is not None:
                nw_scaled = nw.to(z_pre.dtype) * self.scale_g
                z = (
                    rms.g8_rmsnorm(z_pre, nw_scaled, float(self.inner_norm.eps))
                    if rms is not None
                    else F.rms_norm(z_pre, (self.d_model,), nw_scaled, self.inner_norm.eps)
                )
            else:
                z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g

        use_fused_gemm = (
            (not bool(getattr(self, "strict_fp32_router", False)))
            and dev_type == "cuda"
            and z.dtype == torch.bfloat16
            and self.router_w.dtype == torch.float32
            and int(self.d_g) >= 16
            and int(self.experts_per_group) >= 16
            and t >= 64
        )
        if use_fused_gemm:
            from second_opt.vos.gmoe.layers import fused_router_gemm

            G8B2_STATS["router_fallback"] += 1
            z_out = z
            logits = fused_router_gemm(z.view(t, self.groups, self.d_g), self.router_w)
        else:
            if cfg.get("fork", True) and torch.is_grad_enabled():
                G8B2_STATS["router_fork"] += 1
                rin, z_out = _G8B2CastForkFn.apply(z, int(self.groups))
            else:
                G8B2_STATS["router_fallback"] += 1
                rin = z.to(torch.float32, memory_format=torch.contiguous_format).view(t, int(self.groups), int(self.d_g))
                z_out = z
            rw_f = self.router_w.to(torch.float32)
            if self.strict_fp32_router and dev_type == "cuda":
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


# =============================================================================
# 3. Opt-in (default OFF): GMoE proj + shared fc1 dual linear (guarded against FP8/NVFP4)
# =============================================================================


def _ac_dtype(x: torch.Tensor) -> torch.dtype | None:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return None


def _cast(t: torch.Tensor, dt: torch.dtype | None) -> torch.Tensor:
    return t.to(dt) if (dt is not None and t.is_floating_point() and t.dtype != dt and t.dtype != torch.float64) else t


def _mm_master_wgrad(g_t: torch.Tensor, x: torch.Tensor, out_dt: torch.dtype) -> torch.Tensor:
    """Compute `g_t @ x` returning FP32 master grads directly without BF16/FP16 output truncation."""
    if out_dt == torch.float32 and g_t.dtype in _HALF_DT and x.dtype == g_t.dtype and g_t.is_cuda:
        try:
            return torch.mm(g_t, x, out_dtype=torch.float32)
        except Exception:
            return g_t.float().mm(x.float())
    return g_t.mm(x).to(out_dt)


class _G8B2DualLinearFn(torch.autograd.Function):
    """`(x @ Wp^T, x @ W1^T)` with autocast semantics of two `F.linear` calls; backward: one dx via mm + addmm_."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, wp: torch.Tensor, w1: torch.Tensor, ac_dt: torch.dtype | None):
        ctx.set_materialize_grads(False)
        with torch.amp.autocast("cuda", enabled=False):
            xc, wpc, w1c = _cast(x, ac_dt), _cast(wp, ac_dt), _cast(w1, ac_dt)
            z = F.linear(xc, wpc)
            h = F.linear(xc, w1c)
        ctx.save_for_backward(xc, wpc, w1c)
        ctx.dts = (x.dtype, wp.dtype, w1.dtype)
        return z, h

    @staticmethod
    def backward(ctx: Any, dz: torch.Tensor | None, dh: torch.Tensor | None):
        xc, wpc, w1c = ctx.saved_tensors
        x_dt, wp_dt, w1_dt = ctx.dts
        dx = dwp = dw1 = None
        with torch.amp.autocast("cuda", enabled=False):
            if dz is not None and dz.dtype != wpc.dtype:
                dz = dz.to(wpc.dtype)
            if dh is not None and dh.dtype != w1c.dtype:
                dh = dh.to(w1c.dtype)
            if ctx.needs_input_grad[0]:
                if x_dt != xc.dtype:
                    parts = [
                        p.to(x_dt)
                        for p in (
                            (dh.mm(w1c) if dh is not None else None),
                            (dz.mm(wpc) if dz is not None else None),
                        )
                        if p is not None
                    ]
                    dx = parts[0] if len(parts) == 1 else (parts[0] + parts[1] if parts else None)
                elif dh is not None:
                    dx = dh.mm(w1c)
                    if dz is not None:
                        dx.addmm_(dz, wpc)
                elif dz is not None:
                    dx = dz.mm(wpc)
            if ctx.needs_input_grad[1] and dz is not None:
                dwp = _mm_master_wgrad(dz.t(), xc, wp_dt)
            if ctx.needs_input_grad[2] and dh is not None:
                dw1 = _mm_master_wgrad(dh.t(), xc, w1_dt)
        return dx, dwp, dw1, None


_PEND = "_g8b2_pending_h"


def _nvfp4_active_on(mod: Any) -> bool:
    return bool(mod is not None and getattr(mod, "_nvfp4_enabled", False) and getattr(mod, "_nvfp4_active", False))


def _g8b2_proj_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    prev = self.__dict__.get(_PROJ_TAG)
    fc1_ref = self.__dict__.get(_PROJ_FC1)
    fc1 = fc1_ref() if fc1_ref is not None else None
    sh_ref = self.__dict__.get(_PROJ_SHARED)
    sh = sh_ref() if sh_ref is not None else None
    gmoe_ref = self.__dict__.get(_PROJ_GMOE)
    gmoe = gmoe_ref() if gmoe_ref is not None else None
    if fc1 is not None:
        fc1.__dict__.pop(_PEND, None)
    ac_dt = _ac_dtype(x)
    if (
        fc1 is None
        or type(self) is not nn.Linear
        or type(fc1) is not nn.Linear
        or _nvfp4_active_on(sh)
        or _nvfp4_active_on(gmoe)
        or torch.compiler.is_compiling()
        or not torch.is_grad_enabled()
        or not x.is_cuda
        or x.dim() != 2
        or self.bias is not None
        or getattr(fc1, "bias", None) is not None
        or fc1.__dict__.get(_FC1_TAG, _MISSING) is _MISSING
        or int(fc1.in_features) != int(self.in_features)
        or int(x.shape[1]) != int(self.in_features)
        or _global_hooks()
        or _mod_hooks(self, fc1)
        or (ac_dt is None and not (x.dtype == self.weight.dtype == fc1.weight.dtype))
    ):
        G8B2_STATS["dual_fallback"] += 1
        return prev(x) if prev is not None else nn.Linear.forward(self, x)
    G8B2_STATS["dual_linear"] += 1
    z, h = _G8B2DualLinearFn.apply(x, self.weight, fc1.weight, ac_dt)
    fc1.__dict__[_PEND] = (weakref.ref(x), x._version, fc1.weight._version, ac_dt, h)
    return z


def _g8b2_fc1_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    pend = self.__dict__.pop(_PEND, None)
    if (
        pend is not None
        and pend[0]() is x
        and x._version == pend[1]
        and self.weight._version == pend[2]
        and _ac_dtype(x) == pend[3]
        and not torch.compiler.is_compiling()
    ):
        return pend[4]
    prev = self.__dict__.get(_FC1_TAG)
    return prev(x) if prev is not None else nn.Linear.forward(self, x)


# =============================================================================
# 4. Unfused norm2 -> fused Add+RMSNorm (Gluon module global swap, gated per block)
# =============================================================================

_N2_STATE: dict[str, Any] = {"refs": 0, "orig": None}
_N2_FLAG = "_g8b2_norm2_impl"


def _g8b2_run_unfused_norm2_mlp(self: nn.Module, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float):
    orig = _N2_STATE["orig"]
    impl = self.__dict__.get(_N2_FLAG)
    if impl is not None and not torch.compiler.is_compiling():
        from second_opt.vos.sm103_speedups import g5_elem_memcpy_fusions as g5

        norm2 = getattr(self, "norm2", None)
        if (
            not _global_hooks()
            and g5._norm2_only_5b_wrapped(norm2)
            and isinstance(x_base, torch.Tensor)
            and isinstance(mix_delta, torch.Tensor)
            and x_base.shape == mix_delta.shape
            and x_base.dtype == mix_delta.dtype
            and x_base.is_cuda
            and x_base.device == mix_delta.device
            and x_base.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and norm2.weight is not None
            and int(x_base.shape[-1]) == int(norm2.weight.shape[0])
        ):
            from second_opt.vos.models import _drop_path

            rms = _g8rms() if impl == "g8" else None
            if rms is not None:
                x_sum, h2 = rms.g8_add_rmsnorm(x_base, mix_delta, norm2.weight, float(norm2.eps))
            else:
                x_sum, h2 = norm2.add_norm(x_base, mix_delta)
            G8B2_STATS["n2_fused"] += 1
            return x_sum, _drop_path(self.mlp(h2), dp, self.training)
    G8B2_STATS["n2_fallback"] += 1
    return orig(self, x_base, mix_delta, dp)


def _install_n2() -> bool:
    try:
        from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gh
    except Exception:  # pragma: no cover
        return False
    with _LOCK:
        if _N2_STATE["refs"] == 0 and _N2_STATE["orig"] is None:  # orig kept => still in the chain (buried)
            _N2_STATE["orig"] = gh._gluon_run_unfused_norm2_mlp
            gh._gluon_run_unfused_norm2_mlp = _g8b2_run_unfused_norm2_mlp
        _N2_STATE["refs"] += 1
    return True


def _uninstall_n2() -> None:
    from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gh

    with _LOCK:
        if _N2_STATE["refs"] <= 0:
            return
        _N2_STATE["refs"] -= 1
        if _N2_STATE["refs"] == 0:
            if gh._gluon_run_unfused_norm2_mlp is _g8b2_run_unfused_norm2_mlp and _N2_STATE["orig"] is not None:
                gh._gluon_run_unfused_norm2_mlp = _N2_STATE["orig"]
                _N2_STATE["orig"] = None
            # else: buried under a later layer -> keep `orig`, stay a valid pass-through (flags are gone)


# =============================================================================
# 4b. Opt-in (default OFF): slim-ALF plain flat walker hook (`alf_slim_h4k4._PLAIN_ADD_NORM2`)
# =============================================================================

_W_STATE: dict[str, Any] = {"refs": 0, "prev": None, "buried": False}
_W_FLAG = "_g8b2_walker_n2_impl"


def _g8b2_plain_add_norm2(blk: nn.Module, x: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`(x + d, blk.norm2(x + d))` as one fused Add+RMSNorm, or None (walker keeps its eager add + norm2)."""
    impl = blk.__dict__.get(_W_FLAG)
    prev = _W_STATE["prev"]
    if impl is None or torch.compiler.is_compiling():
        return prev(blk, x, d) if prev is not None else None
    from second_opt.vos.sm103_speedups import g5_elem_memcpy_fusions as g5

    norm2 = getattr(blk, "norm2", None)
    if (
        _global_hooks()
        or not g5._norm2_only_5b_wrapped(norm2)
        or not isinstance(x, torch.Tensor)
        or not isinstance(d, torch.Tensor)
        or x.shape != d.shape
        or x.dtype != d.dtype
        or not x.is_cuda
        or x.device != d.device
        or x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or norm2.weight is None
        or int(x.shape[-1]) != int(norm2.weight.shape[0])
    ):
        G8B2_STATS["walker_fallback"] += 1
        return prev(blk, x, d) if prev is not None else None
    G8B2_STATS["walker_n2"] += 1
    rms = _g8rms() if impl == "g8" else None
    if rms is not None:
        return rms.g8_add_rmsnorm(x, d, norm2.weight, float(norm2.eps))
    return norm2.add_norm(x, d)


def _install_walker() -> bool:
    try:
        from second_opt.vos.sm103_speedups import alf_slim_h4k4 as slim
    except Exception:  # pragma: no cover
        return False
    if not hasattr(slim, "_PLAIN_ADD_NORM2"):
        return False
    with _LOCK:
        if _W_STATE["refs"] == 0 and not _W_STATE["buried"]:
            _W_STATE["prev"] = slim._PLAIN_ADD_NORM2
            slim._PLAIN_ADD_NORM2 = _g8b2_plain_add_norm2
        _W_STATE["buried"] = False
        _W_STATE["refs"] += 1
    return True


def _uninstall_walker() -> None:
    try:
        from second_opt.vos.sm103_speedups import alf_slim_h4k4 as slim
    except Exception:  # pragma: no cover
        return
    if not hasattr(slim, "_PLAIN_ADD_NORM2"):
        return
    with _LOCK:
        if _W_STATE["refs"] <= 0:
            return
        _W_STATE["refs"] -= 1
        if _W_STATE["refs"] == 0:
            if slim._PLAIN_ADD_NORM2 is _g8b2_plain_add_norm2:
                slim._PLAIN_ADD_NORM2 = _W_STATE["prev"]
                _W_STATE["prev"] = None
            else:
                _W_STATE["buried"] = True


# =============================================================================
# 5. Reversible patcher
# =============================================================================

_MISSING = object()
_ROUTER_TAG = "_g8b2_orig_router_logits"
_ROUTER_CFG = "_g8b2_router_cfg"
_PROJ_TAG = "_g8b2_orig_proj_forward"
_PROJ_FC1 = "_g8b2_proj_fc1"
_PROJ_SHARED = "_g8b2_proj_shared"
_PROJ_GMOE = "_g8b2_proj_gmoe"
_FC1_TAG = "_g8b2_orig_fc1_forward"
_CFG = "_g8b2_patch_cfg"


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


def _is_g5_router(mod: nn.Module) -> bool:
    from second_opt.vos.sm103_speedups import g5_elem_memcpy_fusions as g5

    bm = mod.__dict__.get("_router_logits")
    return isinstance(bm, types.MethodType) and bm.__self__ is mod and bm.__func__ is g5._g5_router_logits


def _unbind_owned(mod: nn.Module, name: str, tag: str, expected_fn: Any) -> bool:
    if tag not in mod.__dict__:
        return False
    cur = mod.__dict__.get(name)
    if not (isinstance(cur, types.MethodType) and cur.__self__ is mod and cur.__func__ is expected_fn):
        # Buried under a later outer wrapper: do not clobber outer wrapper!
        return False
    prev = mod.__dict__.pop(tag)
    if prev is None:
        mod.__dict__.pop(name, None)
    else:
        mod.__dict__[name] = prev
    return True


def patch_walnut_h4k4_g8_trunk_bw(
    model: nn.Module,
    *,
    norm2_add_norm: bool = True,
    norm2_impl: str = "5b",
    router_cast_fork: bool = False,
    router_norm: str = "aten",
    gmoe_dual_linear: bool = False,
    slim_walker_add_norm: bool = False,
    slim_walker: bool | None = None,
) -> dict[str, Any]:
    """Install the G8 B-2 trunk fusions on `model` (idempotent, reversible).

    Production-safe defaults: `norm2_add_norm=True` (`norm2_impl="5b"`), `router_cast_fork=False`,
    `gmoe_dual_linear=False`, `slim_walker_add_norm=False` (alias `slim_walker`).
    """
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE

    if norm2_impl not in ("g8", "5b") or router_norm not in ("g8", "aten"):
        raise ValueError(f"bad impl: norm2_impl={norm2_impl!r} router_norm={router_norm!r}")
    use_slim_walker = bool(slim_walker) if slim_walker is not None else bool(slim_walker_add_norm)
    raw = _unwrap(model)
    if raw.__dict__.get(_CFG) is not None:
        return dict(raw.__dict__[_CFG])
    have_g8 = _g8rms() is not None
    rep: dict[str, Any] = {
        "norm2_add_norm": 0,
        "norm2_impl": (norm2_impl if (norm2_impl == "5b" or have_g8) else "5b"),
        "router_cast_fork": 0,
        "router_norm": (router_norm if (router_norm == "aten" or have_g8) else "aten"),
        "gmoe_dual_linear": 0,
        "slim_walker_add_norm": 0,
    }
    if use_slim_walker:
        from second_opt.vos.sm103_speedups import g5_elem_memcpy_fusions as g5

        wblocks = [
            b for b in raw.modules()
            if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None)) and _W_FLAG not in b.__dict__
        ]
        if wblocks and _install_walker():
            for b in wblocks:
                b.__dict__[_W_FLAG] = rep["norm2_impl"]
            rep["slim_walker_add_norm"] = len(wblocks)
    if norm2_add_norm:
        from second_opt.vos.sm103_speedups import g5_elem_memcpy_fusions as g5

        blocks = [
            b for b in raw.modules()
            if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None))
            and hasattr(b, "_apply_norm2_mlp_pair")
            and _N2_FLAG not in b.__dict__
        ]
        if blocks and _install_n2():
            for b in blocks:
                b.__dict__[_N2_FLAG] = rep["norm2_impl"]
            rep["norm2_add_norm"] = len(blocks)
    if router_cast_fork or gmoe_dual_linear:
        for mod in raw.modules():
            if not isinstance(mod, VideoGroupedMoE):
                continue
            if router_cast_fork and _ROUTER_TAG not in mod.__dict__ and (
                _is_g5_router(mod)
                or ("_router_logits" not in mod.__dict__ and type(mod)._router_logits is VideoGroupedMoE._router_logits)
            ):
                mod.__dict__[_ROUTER_TAG] = mod.__dict__.get("_router_logits", None)
                mod.__dict__[_ROUTER_CFG] = {"fork": True, "router_norm": rep["router_norm"]}
                mod._router_logits = types.MethodType(_g8b2_router_logits, mod)
                rep["router_cast_fork"] += 1
            proj, sh = getattr(mod, "proj", None), getattr(mod, "shared", None)
            fc1 = getattr(sh, "fc1", None) if isinstance(sh, SwiGLUMLP) else None
            if (
                gmoe_dual_linear
                and type(proj) is nn.Linear
                and type(fc1) is nn.Linear
                and not bool(getattr(sh, "_nvfp4_enabled", False))
                and not bool(getattr(mod, "_nvfp4_enabled", False))
                and _PROJ_TAG not in proj.__dict__
                and _FC1_TAG not in fc1.__dict__
                and "forward" not in proj.__dict__
                and "forward" not in fc1.__dict__
            ):
                proj.__dict__[_PROJ_TAG] = None
                proj.__dict__[_PROJ_FC1] = weakref.ref(fc1)
                proj.__dict__[_PROJ_SHARED] = weakref.ref(sh)
                proj.__dict__[_PROJ_GMOE] = weakref.ref(mod)
                proj.forward = types.MethodType(_g8b2_proj_forward, proj)
                fc1.__dict__[_FC1_TAG] = None
                fc1.forward = types.MethodType(_g8b2_fc1_forward, fc1)
                rep["gmoe_dual_linear"] += 1
    raw.__dict__[_CFG] = dict(rep)
    return rep


def unpatch_walnut_h4k4_g8_trunk_bw(model: nn.Module) -> dict[str, Any]:
    raw = _unwrap(model)
    cfg = raw.__dict__.pop(_CFG, None)
    rep = {"norm2_add_norm": 0, "router_cast_fork": 0, "gmoe_dual_linear": 0, "slim_walker_add_norm": 0}
    for mod in raw.modules():
        if mod.__dict__.pop(_N2_FLAG, None) is not None:
            rep["norm2_add_norm"] += 1
        if mod.__dict__.pop(_W_FLAG, None) is not None:
            rep["slim_walker_add_norm"] += 1
        if _unbind_owned(mod, "_router_logits", _ROUTER_TAG, _g8b2_router_logits):
            mod.__dict__.pop(_ROUTER_CFG, None)
            rep["router_cast_fork"] += 1
        if _unbind_owned(mod, "forward", _PROJ_TAG, _g8b2_proj_forward):
            mod.__dict__.pop(_PROJ_FC1, None)
            mod.__dict__.pop(_PROJ_SHARED, None)
            mod.__dict__.pop(_PROJ_GMOE, None)
            rep["gmoe_dual_linear"] += 1
        if _unbind_owned(mod, "forward", _FC1_TAG, _g8b2_fc1_forward):
            mod.__dict__.pop(_PEND, None)
    if cfg is not None and int(cfg.get("norm2_add_norm", 0)) > 0:
        _uninstall_n2()
    if cfg is not None and int(cfg.get("slim_walker_add_norm", 0)) > 0:
        _uninstall_walker()
    return rep


__all__ = [
    "G8B2_STATS",
    "g8b2_cast_accumulate",
    "get_g8b2_compiled_kernels",
    "patch_walnut_h4k4_g8_trunk_bw",
    "unpatch_walnut_h4k4_g8_trunk_bw",
]
