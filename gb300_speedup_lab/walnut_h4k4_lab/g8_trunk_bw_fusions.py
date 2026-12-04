"""Task G8 Part B-2: remove the eager BF16 residual `add` / grad-accumulation kernels at the 400M H4-K4 trunk seams.

Site map (HHAAHHAA, G1 + G4 exact + G5-B, 8x8x512; autograd-graph walk + kernel attribution): every eager BF16
`CUDAFunctor_add` in the trunk is either a forward residual join or an autograd InputBuffer accumulation of a tensor
with two grad consumers. The removable trunk ones:

  (1) `norm2_add_norm` -- every block whose 5b-wrapped `norm2` sends s15c / Gluon down `_gluon_run_unfused_norm2_mlp`
      (all GMoE blocks; dense blocks unless G7 Path-A runs) does an eager `x_sum = x_base + mix_delta` (fwd add) and a
      standalone `norm2(x_sum)`; `x_sum` then feeds norm2 AND the next block, so the backward accumulates its grad
      with a second eager add. Replaced by one fused Add+RMSNorm whose backward writes `ds_total` in the RMSNorm-bwd
      pass:
        impl "5b" (default): 5b `norm2.add_norm` (`_EagerAddRMSNormZmFn`; forward bit-identical, residual grad added
                  in FP32 inside the RMSNorm-bwd kernel);
        impl "g8": B-1's `g8_add_rmsnorm` (`s = round(x + res)` first, `dx = round(ds + round(dnorm))`, i.e. the
                  eager rounding sequence; y at B-1-RMSNorm-kernel level vs 5b).
  (2) `router_cast_fork` -- GMoE `_router_logits` (G5's fused FP32 cast-view): the RMSNorm'd `z` feeds the FP32
      router cast AND the routed experts, so the backward runs a strided FP32->BF16 cast kernel plus an eager add.
      `_G8B2CastForkFn` returns `(rin_fp32, z_alias)`; the experts consume `z_alias`; the backward is ONE Triton
      kernel `dz = round(round_bf16(d_rin) + dz_experts)` -- bit-identical to cast-then-add. The router `F.rms_norm`
      is stock aten with `router_norm="aten"` (default; whole piece bit-identical, top-k routing untouched) or B-1's
      `g8_rmsnorm` with `router_norm="g8"` (opt-in; RMSNorm-kernel-level, can flip near-tie routes); either way `_router_logits` is rebound once (no double patch).
  (3) `gmoe_dual_linear` -- GMoE `x2` feeds `proj` AND the shared-expert `fc1`: two dx GEMMs + an eager add.
      `_G8B2DualLinearFn` computes both forward GEMMs (bit-identical, same autocast casts) and the backward writes
      `dx = dh @ W1` then `dx.addmm_(dz, Wp)` (cuBLAS beta=1 epilogue, no separate add). dW are bit-identical.
      Wiring: `proj` computes both and hands `h` to `shared.fc1` through a one-shot identity-checked slot (a weakref
      to `x2` + `h`; `proj` drops any stale entry first, so a skipped `fc1` call only keeps `h` alive until the next
      `proj` call / unpatch). If autocast up-cast a non-leaf `x2` (FP32 `x2`), dx is summed in `x2`'s dtype exactly like
      eager (two per-call casts); never the case in production (x2 is the BF16 norm2 output).

  (4) `slim_walker_add_norm` -- the same Add+RMSNorm fusion inside the G5-A slim-ALF plain flat walker
      (`alf_slim_h4k4._alf_segment(alf=None)`, i.e. the SLIM6/SLIM7 shared prefix + Pass-1 tail, which never reaches
      `_gluon_run_unfused_norm2_mlp`): `x = x + mix; h = norm2(x)` -> one fused call through the walker's
      `_PLAIN_ADD_NORM2` hook (H blocks on `x_sp`, register blocks on the flat `[regs | tokens]` `x_flat`).

Numerics (defaults): forward bit-identical everywhere; (2) fully bit-identical; (1)/"5b" and (3) fuse the residual-grad
sum before rounding (one rounding instead of two) -> backward differs at the BF16-ulp level; (4) has (1)'s numerics. Opt-in (1)/"g8": eager
rounding sequence in the backward, forward y at B-1 RMSNorm-kernel level; opt-in `router_norm="g8"`: router z at B-1
RMSNorm-kernel level.

Every piece falls back to the exact production path when it does not apply (hooks, no grad, compile tracing, foreign
overrides, dtype / shape mismatch). Public API: `patch_walnut_h4k4_g8_trunk_bw(model, ...)`,
`unpatch_walnut_h4k4_g8_trunk_bw(model)`, `get_g8b2_compiled_kernels()`, `G8B2_STATS`.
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
G8B2_STATS: dict[str, int] = {"n2_fused": 0, "n2_fallback": 0, "router_fork": 0, "router_fallback": 0,
                              "dual_linear": 0, "dual_fallback": 0, "walker_n2": 0, "walker_fallback": 0}
_HALF_DT = (torch.bfloat16, torch.float16)


def get_g8b2_compiled_kernels() -> dict[Any, Any]:
    return dict(_G8B2_COMPILED_KERNELS)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _G8B2_COMPILED_KERNELS:
        _G8B2_COMPILED_KERNELS[key] = ck


def _g8rms() -> Any | None:
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g8_rmsnorm_sm103 as m
    except Exception:  # pragma: no cover
        return None
    return m if hasattr(m, "g8_add_rmsnorm") and hasattr(m, "g8_rmsnorm") else None


def _global_hooks() -> bool:
    m = nn.modules.module
    return bool(getattr(m, "_global_forward_pre_hooks", None) or getattr(m, "_global_forward_hooks", None)
                or getattr(m, "_global_backward_pre_hooks", None) or getattr(m, "_global_backward_hooks", None))


def _mod_hooks(*mods: nn.Module) -> bool:
    return any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
               for m in mods)


# =============================================================================
# 1. Triton: fused FP32 -> half cast + residual-grad accumulate (router fork backward)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g8b2_cast_acc_kernel(drin_ptr, dz_ptr, out_ptr, T, s_rt, s_rg, s_rd, s_dz,
                              G: tl.constexpr, D: tl.constexpr, HAS_DZ: tl.constexpr,
                              BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):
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
    ok = (_HAS_TRITON and d_rin.is_cuda and d_rin.dtype == torch.float32 and out_dtype in _HALF_DT
          and (dz is None or (dz.is_cuda and dz.dtype == out_dtype and dz.dim() == 2 and dz.stride(1) == 1
                              and tuple(dz.shape) == (t, gg * d))))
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
    ck = _g8b2_cast_acc_kernel[grid](d_rin, dzp, out, t, d_rin.stride(0), d_rin.stride(1), d_rin.stride(2),
                                     dzp.stride(0), G=gg, D=d, HAS_DZ=dz is not None, BLOCK_T=block_t,
                                     BLOCK_D=block_d, num_warps=4)
    _record(("g8b2_cast_acc", out_dtype, gg, d, dz is not None, block_d), ck)
    return out


# =============================================================================
# 2. (2) router cast fork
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


def _g8b2_fork_rin(z: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _G8B2CastForkFn.apply(z, int(groups))


def _g8b2_router_logits(self: nn.Module, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """G5's `mirror_router_logits` (Walnut `_router_logits`: per_group_norm, native `fused_router_gemm` when it applies,
    router_logit_scale / softcap) with the einsum branch's FP32 cast-view replaced by `_G8B2CastForkFn` (the experts
    consume the alias; backward = one fused cast+accumulate kernel) and optionally B-1's `g8_rmsnorm`.

    The same function runs for training, no_grad and eval (the fork's forward is the plain cast; only its backward
    differs), so routing / logits never depend on the grad mode. Compile tracing delegates to the previous bound method
    (G5's router: the identical mirror with the fused cast-view)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    prev = self.__dict__.get(_ROUTER_TAG)
    cfg = self.__dict__.get(_ROUTER_CFG) or {}
    if torch.compiler.is_compiling() or not bool(getattr(self, "_g5_router_enabled", True)):
        G8B2_STATS["router_fallback"] += 1
        return prev(z_pre) if prev is not None else type(self)._router_logits(self, z_pre)
    # stats only: the mirror itself decides per call (FP32 / CPU inputs take its plain `_atleast_fp32` branch)
    G8B2_STATS["router_fork" if (z_pre.is_cuda and z_pre.dtype in (torch.bfloat16, torch.float16))
               else "router_fallback"] += 1
    # router_norm="g8" replaces only the full-width affine RMSNorm; `per_group_norm=True` keeps the mirror's aten path.
    rms = _g8rms() if cfg.get("router_norm") == "g8" else None
    rms_fn = None
    if rms is not None:
        rms_fn = lambda zp, w, eps: rms.g8_rmsnorm(zp, w, eps)  # noqa: E731
    rin_fn = _g8b2_fork_rin if cfg.get("fork", True) else g5._g5_cast_view_rin
    return g5.mirror_router_logits(self, z_pre, rin_fn, rms_fn)


# =============================================================================
# 3. (3) GMoE proj + shared fc1 dual linear
# =============================================================================


def _ac_dtype(x: torch.Tensor) -> torch.dtype | None:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    return None


def _cast(t: torch.Tensor, dt: torch.dtype | None) -> torch.Tensor:
    return t.to(dt) if (dt is not None and t.is_floating_point() and t.dtype != dt and t.dtype != torch.float64) else t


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
                    # x was up-cast by autocast (e.g. FP32 x2): eager casts each branch back to x's dtype and sums
                    # there (ToCopyBackward + InputBuffer add) -> replicate exactly, no fusion (bit-identical).
                    parts = [p.to(x_dt) for p in ((dh.mm(w1c) if dh is not None else None),
                                                  (dz.mm(wpc) if dz is not None else None)) if p is not None]
                    dx = parts[0] if len(parts) == 1 else (parts[0] + parts[1] if parts else None)
                elif dh is not None:
                    dx = dh.mm(w1c)
                    if dz is not None:
                        dx.addmm_(dz, wpc)
                elif dz is not None:
                    dx = dz.mm(wpc)
            # `mm_mat2_backward` for `x.mm(W.t())` (column-major mat2): (g^T @ x^T^T)... = g.t().mm(x), contiguous
            if ctx.needs_input_grad[1] and dz is not None:
                dwp = dz.t().mm(xc).to(wp_dt)
            if ctx.needs_input_grad[2] and dh is not None:
                dw1 = dh.t().mm(xc).to(w1_dt)
        return dx, dwp, dw1, None


_PEND = "_g8b2_pending_h"


def _g8b2_proj_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    prev = self.__dict__.get(_PROJ_TAG)
    fc1_ref = self.__dict__.get(_PROJ_FC1)
    fc1 = fc1_ref() if fc1_ref is not None else None
    sh_ref = self.__dict__.get(_PROJ_SH)
    sh = sh_ref() if sh_ref is not None else None
    if fc1 is not None:
        fc1.__dict__.pop(_PEND, None)
    ac_dt = _ac_dtype(x)
    if (
        fc1 is None
        or sh is None
        or _shared_runtime_nvfp4(sh)
        or _nvfp4_flagged(fc1)
        or _nvfp4_flagged(self)
        or type(fc1) is not nn.Linear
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
    fc1.__dict__[_PEND] = (weakref.ref(x), h)
    return z


def _g8b2_fc1_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    pend = self.__dict__.pop(_PEND, None)
    if pend is not None and pend[0]() is x and not torch.compiler.is_compiling():
        return pend[1]
    prev = self.__dict__.get(_FC1_TAG)
    return prev(x) if prev is not None else nn.Linear.forward(self, x)


# =============================================================================
# 4. (1) unfused norm2 -> fused Add+RMSNorm (Gluon module global swap, gated per block)
# =============================================================================

_N2_STATE: dict[str, Any] = {"refs": 0, "orig": None}
_N2_FLAG = "_g8b2_norm2_impl"


def _g8b2_run_unfused_norm2_mlp(self: nn.Module, x_base: torch.Tensor, mix_delta: torch.Tensor, dp: float):
    orig = _N2_STATE["orig"]
    impl = self.__dict__.get(_N2_FLAG)
    if impl is not None and not torch.compiler.is_compiling():
        from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

        norm2 = getattr(self, "norm2", None)
        if (
            not _global_hooks()
            and g5._norm2_only_5b_wrapped(norm2)
            and isinstance(x_base, torch.Tensor)
            and isinstance(mix_delta, torch.Tensor)
            and x_base.shape == mix_delta.shape
            and x_base.dtype == mix_delta.dtype
            and x_base.is_cuda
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
        from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh
    except Exception:  # pragma: no cover
        return False
    with _LOCK:
        if _N2_STATE["refs"] == 0 and _N2_STATE["orig"] is None:  # orig kept => still in the chain (buried)
            _N2_STATE["orig"] = gh._gluon_run_unfused_norm2_mlp
            gh._gluon_run_unfused_norm2_mlp = _g8b2_run_unfused_norm2_mlp
        _N2_STATE["refs"] += 1
    return True


def _uninstall_n2() -> None:
    from gb300_speedup_lab.fp8_trunk import gluon_nvfp4_hyena_sm103 as gh

    with _LOCK:
        if _N2_STATE["refs"] <= 0:
            return
        _N2_STATE["refs"] -= 1
        if _N2_STATE["refs"] == 0:
            if gh._gluon_run_unfused_norm2_mlp is _g8b2_run_unfused_norm2_mlp and _N2_STATE["orig"] is not None:
                gh._gluon_run_unfused_norm2_mlp = _N2_STATE["orig"]
                _N2_STATE["orig"] = None
            # else: buried under a later layer -> keep `orig`, stay a valid pass-through (flags are gone); a later
            # re-install then only bumps the refcount (no self-referencing chain)


# =============================================================================
# 4b. (4) slim-ALF plain flat walker hook (`alf_slim_h4k4._PLAIN_ADD_NORM2`, gated per block)
# =============================================================================

_W_STATE: dict[str, Any] = {"refs": 0, "prev": None, "buried": False}
_W_FLAG = "_g8b2_walker_n2_impl"


def _g8b2_plain_add_norm2(blk: nn.Module, x: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`(x + d, blk.norm2(x + d))` as one fused Add+RMSNorm, or None (walker keeps its eager add + norm2)."""
    impl = blk.__dict__.get(_W_FLAG)
    prev = _W_STATE["prev"]
    if impl is None or torch.compiler.is_compiling():
        return prev(blk, x, d) if prev is not None else None
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    norm2 = getattr(blk, "norm2", None)
    if (
        _global_hooks()
        or not g5._norm2_only_5b_wrapped(norm2)
        or not isinstance(x, torch.Tensor)
        or not isinstance(d, torch.Tensor)
        or x.shape != d.shape
        or x.dtype != d.dtype
        or not x.is_cuda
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
        from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim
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
    from gb300_speedup_lab.walnut_h4k4_lab import alf_slim_h4k4 as slim

    with _LOCK:
        if _W_STATE["refs"] <= 0:
            return
        _W_STATE["refs"] -= 1
        if _W_STATE["refs"] == 0:
            if slim._PLAIN_ADD_NORM2 is _g8b2_plain_add_norm2:
                slim._PLAIN_ADD_NORM2 = _W_STATE["prev"]
                _W_STATE["prev"] = None
            else:  # buried under a later hook: keep `prev` (pure delegating pass-through, flags are gone)
                _W_STATE["buried"] = True


# =============================================================================
# 5. Reversible patcher
# =============================================================================

_MISSING = object()
_ROUTER_TAG = "_g8b2_orig_router_logits"
_ROUTER_CFG = "_g8b2_router_cfg"
_PROJ_TAG = "_g8b2_orig_proj_forward"
_PROJ_FC1 = "_g8b2_proj_fc1"
_FC1_TAG = "_g8b2_orig_fc1_forward"
_PROJ_SH = "_g8b2_proj_shared"


def _nvfp4_flagged(m: Any) -> bool:
    return bool(getattr(m, "_nvfp4_enabled", False)) if m is not None else False


def _shared_runtime_nvfp4(sh: Any) -> bool:
    """True when the shared SwiGLUMLP would take its NVFP4 branch (fc1 is then never called -> no dual linear)."""
    return sh is not None and bool(getattr(sh, "_nvfp4_enabled", False)) and bool(getattr(sh, "_nvfp4_active", False))


def _shared_calls_fc1_plainly(sh: nn.Module) -> bool:
    """Patch-time gate: the shared MLP's class forward must call `self.fc1(...)` (co_names fingerprint). Classes whose
    forward references NVFP4 / quantized-linear entry points are accepted only because the runtime gate
    (`_shared_runtime_nvfp4`) routes their NVFP4 branch around the dual linear; anything not referencing `fc1` is
    left unpatched."""
    fwd = getattr(type(sh), "forward", None)
    code = getattr(fwd, "__code__", None)
    if code is None:
        return False
    names = set(code.co_names) | set(code.co_freevars) | set(code.co_varnames)
    if "fc1" not in names:
        return False
    try:  # the forward must actually CALL `self.fc1(...)` (not just read `self.fc1.weight` for a quantized GEMM)
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(fwd)))
        if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "fc1"
                   for n in ast.walk(tree)):
            return False
    except (OSError, TypeError, SyntaxError):  # no source (e.g. frozen): fall back to the co_names fingerprint
        pass
    nvfp4_refs = {n for n in names if "nvfp4" in n.lower()}
    # NVFP4-referencing forwards must be gated on the documented flags, else the dual linear could compute an unused h.
    return not nvfp4_refs or {"_nvfp4_enabled", "_nvfp4_active"} <= set(code.co_consts) | names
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
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    bm = mod.__dict__.get("_router_logits")
    return isinstance(bm, types.MethodType) and bm.__self__ is mod and bm.__func__ is g5._g5_router_logits


def patch_walnut_h4k4_g8_trunk_bw(
    model: nn.Module,
    *,
    norm2_add_norm: bool = True,
    norm2_impl: str = "5b",
    router_cast_fork: bool = True,
    router_norm: str = "aten",
    gmoe_dual_linear: bool = True,
    slim_walker_add_norm: bool = True,
) -> dict[str, Any]:
    """Install the G8 B-2 trunk fusions on `model` (idempotent, reversible; see module docstring).

    `norm2_impl` in {"5b", "g8"}; `router_norm` in {"aten", "g8"}. "g8" needs B-1's `g8_rmsnorm_sm103`; without it
    the piece silently uses "5b" / "aten" (reported). `router_cast_fork` requires G5-B's router (`_g5_router_logits`)
    to be bound (it replaces that one bound method; G5's own module stays untouched). The norm2 swap is PROCESS-WIDE
    while its refcount > 0 but only changes blocks carrying this patch's per-block flag.
    """
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE

    if norm2_impl not in ("g8", "5b") or router_norm not in ("g8", "aten"):
        raise ValueError(f"bad impl: norm2_impl={norm2_impl!r} router_norm={router_norm!r}")
    raw = _unwrap(model)
    if raw.__dict__.get(_CFG) is not None:
        return dict(raw.__dict__[_CFG])
    have_g8 = _g8rms() is not None
    rep: dict[str, Any] = {"norm2_add_norm": 0, "norm2_impl": (norm2_impl if (norm2_impl == "5b" or have_g8) else "5b"),
                           "router_cast_fork": 0, "router_norm": (router_norm if (router_norm == "aten" or have_g8)
                                                                   else "aten"),
                           "gmoe_dual_linear": 0, "slim_walker_add_norm": 0}
    if slim_walker_add_norm:
        from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

        wblocks = [b for b in raw.modules() if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None))
                   and _W_FLAG not in b.__dict__]
        if wblocks and _install_walker():
            for b in wblocks:
                b.__dict__[_W_FLAG] = rep["norm2_impl"]
            rep["slim_walker_add_norm"] = len(wblocks)
    if norm2_add_norm:
        from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

        blocks = [b for b in raw.modules() if g5._norm2_only_5b_wrapped(getattr(b, "norm2", None))
                  and hasattr(b, "_apply_norm2_mlp_pair") and _N2_FLAG not in b.__dict__]
        if blocks and _install_n2():
            for b in blocks:
                b.__dict__[_N2_FLAG] = rep["norm2_impl"]
            rep["norm2_add_norm"] = len(blocks)
    for mod in raw.modules():
        if not isinstance(mod, VideoGroupedMoE):
            continue
        if router_cast_fork and _ROUTER_TAG not in mod.__dict__ and _is_g5_router(mod):
            mod.__dict__[_ROUTER_TAG] = mod.__dict__["_router_logits"]
            mod.__dict__[_ROUTER_CFG] = {"fork": True, "router_norm": rep["router_norm"]}
            mod._router_logits = types.MethodType(_g8b2_router_logits, mod)
            rep["router_cast_fork"] += 1
        proj, sh = getattr(mod, "proj", None), getattr(mod, "shared", None)
        fc1 = getattr(sh, "fc1", None) if isinstance(sh, SwiGLUMLP) else None
        if (
            gmoe_dual_linear
            and type(proj) is nn.Linear
            and type(fc1) is nn.Linear
            and not _nvfp4_flagged(fc1)
            and not _nvfp4_flagged(proj)
            and not _nvfp4_flagged(sh)
            and _shared_calls_fc1_plainly(sh)
            and _PROJ_TAG not in proj.__dict__
            and _FC1_TAG not in fc1.__dict__
            and "forward" not in proj.__dict__
            and "forward" not in fc1.__dict__
        ):
            proj.__dict__[_PROJ_TAG] = None
            proj.__dict__[_PROJ_FC1] = weakref.ref(fc1)
            proj.__dict__[_PROJ_SH] = weakref.ref(sh)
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
        if _ROUTER_TAG in mod.__dict__:
            prev = mod.__dict__.pop(_ROUTER_TAG)
            mod.__dict__.pop(_ROUTER_CFG, None)
            if prev is None:
                mod.__dict__.pop("_router_logits", None)
            else:
                mod.__dict__["_router_logits"] = prev
            rep["router_cast_fork"] += 1
        if _PROJ_TAG in mod.__dict__:
            prev = mod.__dict__.pop(_PROJ_TAG)
            mod.__dict__.pop(_PROJ_FC1, None)
            mod.__dict__.pop(_PROJ_SH, None)
            if prev is None:
                mod.__dict__.pop("forward", None)
            else:
                mod.__dict__["forward"] = prev
            rep["gmoe_dual_linear"] += 1
        if _FC1_TAG in mod.__dict__:
            prev = mod.__dict__.pop(_FC1_TAG)
            mod.__dict__.pop(_PEND, None)
            if prev is None:
                mod.__dict__.pop("forward", None)
            else:
                mod.__dict__["forward"] = prev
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
