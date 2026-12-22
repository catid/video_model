"""Task G12-B: next non-roofline hotspots of the 400M H4-K4 HHAAHHAA production stack (post G11-A), sm_103a.

Profiled at 8x16x512 (415.45 ms/step, prod + G4/G5-B + G8/G9 + G11-A); two independent drop-ins, each A/B-verified:

  (1) GMoE router per-group RMSNorm x affine (Walnut `VideoGroupedMoE._router_logits`, `per_group_norm=True`):
      `F.rms_norm(z_pre.view(t, G, d))` + a broadcast `z_unit * nw_g` (non-vectorized aten kernel) + their autograd
      (MulBackward + FusedRmsNormBackward) ran as ~9 ms/step of eager aten kernels. Replaced by ONE fused Triton fwd
      (BF16 double rounding of the reference: z = bf16(bf16(x * rstd) * w)) and ONE fused bwd (dx + deterministic
      two-pass dw). The rest of the router (G8-B2 cast fork / G5 cast-view, einsum, scale, softcap) is unchanged.
      Engages only on top of a router that itself implements `per_group_norm` (G5 / G8-B2 mirrors, Walnut's method).
  (2) Misaligned-K `nn.Linear` (`corr_to_trunk` 463 -> 2048, `adj_corr_*.mlp.0` 441 -> 256): K % 8 != 0 sends cuBLAS
      to `cutlass_75 ... align1` kernels (5.6 ms/step for 0.25 TFLOP; their dW also carries ~4x the BF16 rounding
      error). The drop-in (a class swap to `_G12PadKLinear`, compile-guard friendly) zero-pads K to a multiple of 8
      on both operands (exact: the pad column contributes 0) -> sm_103 nvjet kernels.

Kernels: plain Triton (no proprietary deps), fixed configs, deterministic (no atomics; the dw reduction is a
fixed-order two-pass), SMEM <= 99 KiB. Every custom op has an exact fake and an explicit AutocastCUDA contract.

Public API:
    patch_walnut_h4k4_g12(model, router_norm=True, padk_linear=True) -> report
    unpatch_walnut_h4k4_g12(model) -> report
    (and the per-item patch_/unpatch_ functions below)

Refcounting is per module (G17-A1): patching / unpatching model A never affects model B; `unpatch(None)` keeps the
legacy process-wide semantics. Exact rules in section 5.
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

NS = "walnut_g12"
_COMPILED: dict[Any, Any] = {}
G12_STATS = {"router_fused": 0, "router_fallback": 0, "padk": 0, "padk_fallback": 0}


def get_g12_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


# =============================================================================
# 1. Triton kernels
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _g12_grms_fwd_kernel(x_ptr, w_ptr, z_ptr, rstd_ptr, T, eps,
                             G: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
        """z[t, g, :] = rnd(rnd(x[t, g, :] * rstd[t, g]) * w[g, :]),  rstd = rsqrt(mean_d(x^2) + eps)."""
        pid = tl.program_id(0)
        t = pid * BT + tl.arange(0, BT)
        g = tl.arange(0, G)
        j = tl.arange(0, D)
        tm = t < T
        offs = t.to(tl.int64)[:, None, None] * (G * D) + (g[None, :, None] * D + j[None, None, :])
        m = tm[:, None, None]
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ss = tl.sum(x * x, axis=2)
        r = tl.math.rsqrt(ss / D + eps)
        zu = (x * r[:, :, None]).to(z_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + g[:, None] * D + j[None, :]).to(tl.float32)
        tl.store(z_ptr + offs, (zu * w[None, :, :]).to(z_ptr.dtype.element_ty), mask=m)
        tl.store(rstd_ptr + t.to(tl.int64)[:, None] * G + g[None, :], r, mask=tm[:, None])

    @triton.jit
    def _g12_grms_bwd_kernel(dz_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, T, tok_per_prog,
                             G: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, NEED_DW: tl.constexpr):
        """Reference autograd of `rnd(rms_norm(x) ) * w`: g = rnd(dz * w) (MulBackward output in the activation dtype),
        dx = rstd * (g - xhat * mean_d(g * xhat)); dw partial[pid] = sum_t dz * rnd(xhat) (FP32, fixed order)."""
        pid = tl.program_id(0)
        g = tl.arange(0, G)
        j = tl.arange(0, D)
        w = tl.load(w_ptr + g[:, None] * D + j[None, :]).to(tl.float32)
        acc = tl.zeros([G, D], dtype=tl.float32)
        t_beg = pid * tok_per_prog
        t_end = tl.minimum(t_beg + tok_per_prog, T)
        for t0 in range(t_beg, t_end, BT):
            t = t0 + tl.arange(0, BT)
            tm = t < t_end
            offs = t.to(tl.int64)[:, None, None] * (G * D) + (g[None, :, None] * D + j[None, None, :])
            m = tm[:, None, None]
            x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
            dz = tl.load(dz_ptr + offs, mask=m, other=0.0).to(tl.float32)
            r = tl.load(rstd_ptr + t.to(tl.int64)[:, None] * G + g[None, :], mask=tm[:, None], other=0.0)
            xhat = x * r[:, :, None]
            gz = (dz * w[None, :, :]).to(dx_ptr.dtype.element_ty).to(tl.float32)
            mgx = tl.sum(gz * xhat, axis=2) / D
            dx = r[:, :, None] * (gz - xhat * mgx[:, :, None])
            tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=m)
            if NEED_DW:
                zu = xhat.to(dx_ptr.dtype.element_ty).to(tl.float32)
                acc += tl.sum(dz * zu, axis=0)
        if NEED_DW:
            tl.store(dwp_ptr + pid.to(tl.int64) * (G * D) + g[:, None] * D + j[None, :], acc)


# =============================================================================
# 2. (1) Per-group RMSNorm x affine: custom ops (exact fakes, AutocastCUDA contract) + autograd
# =============================================================================

# Audited spill-free set (306 fwd/bwd x dtype x NEED_DW specializations, 0/0/0 B -O3 & RA2): G in {1, 2, 4, 8},
# D a power of two >= 16, G * D <= 8192. G >= 16 leaves 4-8 B of stack in a few bwd specializations -> excluded
# (the op raises ValueError; the router drop-in falls back to the installed router).
_GRMS_MAX_GD = 8192
_GRMS_MAX_G = 8


def _grms_fwd_cfg(gd: int) -> dict[str, int]:
    """<= 8192 elements / CTA, 8 warps (<= 32 live FP32 values per thread per tensor)."""
    return dict(BT=max(1, min(4, 8192 // gd)), num_warps=8)


def _grms_bwd_cfg(gd: int) -> dict[str, int]:
    """<= 4096 elements / CTA per 8 warps (x, dz, xhat, g, dx + the [G, D] dw accumulator live at once)."""
    return dict(BT=max(1, min(2, 4096 // gd)), num_warps=8 if gd <= 4096 else 16)


def _grms_shape_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    if x.dim() != 2 or w.dim() != 2:
        return False
    G, D = int(w.shape[0]), int(w.shape[1])
    return (int(x.shape[1]) == G * D and 1 <= G <= _GRMS_MAX_G and D >= 16 and G * D <= _GRMS_MAX_GD
            and (G & (G - 1)) == 0 and (D & (D - 1)) == 0)


@torch.library.custom_op(f"{NS}::group_rmsnorm_affine_fwd_v1", mutates_args=())
def g12_group_rmsnorm_affine_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """x [t, G*D] (BF16 / FP16 / FP32, any strides), w [G, D] -> (z [t, G*D] in x.dtype, rstd [t, G] FP32)."""
    if not _grms_shape_ok(x, w):
        raise ValueError(f"g12 group rmsnorm: unsupported shapes {tuple(x.shape)} / {tuple(w.shape)}")
    G, D = int(w.shape[0]), int(w.shape[1])
    t = int(x.shape[0])
    xc = x.contiguous()
    wc = w.to(x.dtype).contiguous()
    z = torch.empty_like(xc)
    rstd = torch.empty((t, G), device=x.device, dtype=torch.float32)
    if t:
        c = _grms_fwd_cfg(G * D)
        k = _g12_grms_fwd_kernel[(triton.cdiv(t, c["BT"]),)](xc, wc, z, rstd, t, float(eps), G=G, D=D, BT=c["BT"],
                                                             num_warps=c["num_warps"])
        _record(("grms_fwd", G, D, x.dtype), k)
    return z, rstd


@g12_group_rmsnorm_affine_fwd.register_fake
def _(x, w, eps):
    return (torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype),
            torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.float32))


@torch.library.custom_op(f"{NS}::group_rmsnorm_affine_bwd_v1", mutates_args=())
def g12_group_rmsnorm_affine_bwd(dz: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor,
                                 need_dw: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (dx [t, G*D] in x.dtype, dw [G, D] in w.dtype; empty [0] when not need_dw)."""
    G, D = int(w.shape[0]), int(w.shape[1])
    t = int(x.shape[0])
    xc = x.contiguous()
    dzc = dz.to(x.dtype).contiguous()
    wc = w.to(x.dtype).contiguous()
    dx = torch.empty_like(xc)
    c = _grms_bwd_cfg(G * D)
    n_prog = 1
    if t:
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        n_prog = max(1, min(triton.cdiv(t, c["BT"]), 4 * sms))
    tpp = triton.cdiv(triton.cdiv(max(t, 1), n_prog), c["BT"]) * c["BT"]
    n_prog = triton.cdiv(max(t, 1), tpp)
    dwp = torch.empty((n_prog, G, D) if need_dw else (1,), device=x.device, dtype=torch.float32)
    if t:
        k = _g12_grms_bwd_kernel[(n_prog,)](dzc, xc, wc, rstd.contiguous(), dx, dwp, t, tpp, G=G, D=D, BT=c["BT"],
                                            NEED_DW=bool(need_dw), num_warps=c["num_warps"])
        _record(("grms_bwd", G, D, bool(need_dw), x.dtype), k)
    if need_dw:
        dw = (dwp.sum(0) if t else torch.zeros((G, D), device=x.device, dtype=torch.float32)).to(w.dtype)
    else:
        dw = torch.empty((0,), device=x.device, dtype=w.dtype)
    return dx, dw


@g12_group_rmsnorm_affine_bwd.register_fake
def _(dz, x, w, rstd, need_dw):
    return (torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=x.dtype),
            torch.empty((w.shape[0], w.shape[1]) if need_dw else (0,), device=x.device, dtype=w.dtype))


def _grms_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    x, w, eps = inputs
    _, rstd = output
    ctx.save_for_backward(x, w, rstd)
    ctx.mark_non_differentiable(rstd)


def _grms_backward(ctx: Any, dz: torch.Tensor | None, _drstd: Any):
    if dz is None:
        return None, None, None
    x, w, rstd = ctx.saved_tensors
    need_dw = bool(ctx.needs_input_grad[1])
    dx, dw = g12_group_rmsnorm_affine_bwd(dz, x, w, rstd, need_dw)
    return (dx if ctx.needs_input_grad[0] else None), (dw if need_dw else None), None


g12_group_rmsnorm_affine_fwd.register_autograd(_grms_backward, setup_context=_grms_setup)

_AC_LIB = torch.library.Library(NS, "IMPL")


def _grms_fwd_ac(x, w, eps):
    # Contract: the op is dtype-preserving (like the reference `F.rms_norm` + mul inside the router's
    # `autocast(enabled=False)` block); under an active CUDA autocast it runs un-autocast on its inputs as given.
    with torch.amp.autocast("cuda", enabled=False):
        return g12_group_rmsnorm_affine_fwd(x, w, eps)


def _grms_bwd_ac(dz, x, w, rstd, need_dw):
    with torch.amp.autocast("cuda", enabled=False):
        return g12_group_rmsnorm_affine_bwd(dz, x, w, rstd, need_dw)


_AC_LIB.impl("group_rmsnorm_affine_fwd_v1", _grms_fwd_ac, "AutocastCUDA")
_AC_LIB.impl("group_rmsnorm_affine_bwd_v1", _grms_bwd_ac, "AutocastCUDA")


def g12_group_rmsnorm_affine(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused `(F.rms_norm(x.view(t, G, D), (D,), None, eps) * w.view(1, G, D)).reshape(t, G*D)` (reference rounding)."""
    return g12_group_rmsnorm_affine_fwd(x, w, float(eps))[0]


# =============================================================================
# 3. (1) GMoE router drop-in (instance-level, reversible)
# =============================================================================

_ROUTER_TAG = "_g12_orig_router_logits"


def _prev_honors_per_group(prev: Any) -> bool:
    """Only replace a router that itself implements Walnut StabV1 `per_group_norm` (G5 / G8-B2 mirrors of Walnut's
    method, or an exact Walnut StabV1 method reading `per_group_norm` + `scale_g` using only `g5._ROUTER_KNOWN_NAMES`);
    e.g. ae84b63 ignores `per_group_norm`, and `Patch-GMoE-StabV2` uses unit-RMS + groupwise rsqrt softcap."""
    f = getattr(prev, "__func__", prev)
    code = getattr(f, "__code__", None)
    if code is None:
        return False
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
        from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2
        if f in (g5._g5_router_logits, b2._g8b2_router_logits):
            return True
        return (
            "per_group_norm" in code.co_names
            and "scale_g" in code.co_names
            and (set(code.co_names) | set(code.co_freevars)) <= g5._ROUTER_KNOWN_NAMES
        )
    except Exception:  # pragma: no cover
        return False


def _router_eligible(self: nn.Module, z_pre: torch.Tensor) -> bool:
    if torch.compiler.is_compiling() or not _HAS_TRITON:
        return False
    if not _prev_honors_per_group(self.__dict__.get(_ROUTER_TAG)):
        return False
    nw = getattr(getattr(self, "inner_norm", None), "weight", None)
    if not (bool(getattr(self, "per_group_norm", False)) and nw is not None and z_pre.is_cuda and z_pre.dim() == 2
            and z_pre.dtype in (torch.bfloat16, torch.float16)):
        return False
    G, D = int(self.groups), int(self.d_g)
    return (int(z_pre.shape[1]) == G * D == int(self.d_model) and (G & (G - 1)) == 0 and (D & (D - 1)) == 0
            and 16 <= D and G * D <= _GRMS_MAX_GD and G <= _GRMS_MAX_G)


def _router_rin_fn(self: nn.Module) -> Any | None:
    """The einsum-branch `rin_fn` the replaced router would use: G8-B2's (cast fork, or G5's cast-view when its cfg
    disables the fork), G5's cast-view, or None (plain `.float().view`, as in Walnut's class method)."""
    prev = self.__dict__.get(_ROUTER_TAG)
    f = getattr(prev, "__func__", prev)
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

    if f is b2._g8b2_router_logits:
        if not bool(getattr(self, "_g5_router_enabled", True)):  # G8-B2 then delegates to G5's router with use=False
            return None
        cfg = self.__dict__.get(b2._ROUTER_CFG) or {}
        return b2._g8b2_fork_rin if cfg.get("fork", True) else g5._g5_cast_view_rin
    if f is g5._g5_router_logits:
        return g5._g5_cast_view_rin if (bool(getattr(self, "_g5_router_enabled", True)) and g5._HAS_TRITON) else None
    return None


def _g12_router_logits(self: nn.Module, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Walnut `_router_logits` (per_group_norm branch) with the group RMSNorm x affine fused; the remainder mirrors G5's
    `mirror_router_logits` tail (fused_router_gemm when present, else rin_fn cast + einsum; scale; softcap)."""
    prev = self.__dict__.get(_ROUTER_TAG)
    # Per-instance gate (G17-A1): the wrapper is only present while this module holds >= 1 acquisition, or buried
    # under a later wrapper (then `_g12_router_off` makes it a pass-through). No process-wide state is read here, so
    # releasing model A never flips model B (nor a `deepcopy` twin, whose inherited patch lives on the instance).
    active = not bool(self.__dict__.get("_g12_router_off", False))
    if not (active and _router_eligible(self, z_pre)):
        G12_STATS["router_fallback"] += 1
        return prev(z_pre) if prev is not None else type(self)._router_logits(self, z_pre)
    G12_STATS["router_fused"] += 1
    from gb300_speedup_lab.walnut_h4k4_lab import g5_elem_memcpy_fusions as g5

    t = int(z_pre.shape[0])
    groups, d_g = int(self.groups), int(self.d_g)
    with torch.amp.autocast(device_type="cuda", enabled=False):
        nw = self.inner_norm.weight
        w_g = (nw.to(z_pre.dtype) * self.scale_g).view(groups, d_g)  # reference: bf16 cast, then * scale_g
        z = g12_group_rmsnorm_affine(z_pre, w_g, float(self.inner_norm.eps))
        frg = g5._fused_router_gemm_fn()
        z_out = z
        if (frg is not None and (not self.strict_fp32_router) and z.dtype == torch.bfloat16
                and self.router_w.dtype == torch.float32 and d_g >= 16
                and int(getattr(self, "experts_per_group", 0)) >= 16 and t >= 64):
            logits = frg(z.view(t, groups, d_g), self.router_w)
        else:
            rin_fn = _router_rin_fn(self)
            if rin_fn is not None:
                rin, z_out = rin_fn(z, groups)
            else:
                rin = z.float().view(t, groups, d_g)
            rw_f = self.router_w.to(rin.dtype)
            if self.strict_fp32_router and rin.dtype == torch.float32:
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            else:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
        scale = float(getattr(self, "router_logit_scale", 1.0))
        if scale != 1.0:
            logits = logits * scale
        cap = float(getattr(self, "router_logit_softcap", 0.0))
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
    return z_out, logits


# =============================================================================
# 4. (2) Misaligned-K nn.Linear drop-in (instance-level, reversible)
# =============================================================================

_PADK_MIN_ROWS = 128


def _padk_eligible(mod: nn.Module) -> bool:
    return (type(mod) in (nn.Linear, _G12PadKLinear) and int(mod.in_features) % 8 != 0 and int(mod.in_features) >= 64
            and int(mod.out_features) % 8 == 0)


class _G12PadKLinear(nn.Linear):
    """Class swapped in (`mod.__class__`) for an eligible plain `nn.Linear`: parameters, state_dict, optimizer state
    and hooks are untouched; a class swap (not an instance `forward`) keeps torch.compile guards to two cached
    entries (Linear / this class) inside compiled regions."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = int(self.in_features)
        # Eight elements align 16-bit Tensor Core GEMMs to 16 bytes. Below 128 rows the copies cost more
        # than they save. In the FP32 presence head, saving padded x also lets Inductor reuse cat_28,
        # clobbering its g_max alias (view_145) before amax backward and causing 0/0 gradients.
        half_compute = self.weight.dtype != torch.float64 and (
            x.dtype in (torch.bfloat16, torch.float16)
            or (x.dtype == torch.float32 and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16))
        )
        if not (type(self) is _G12PadKLinear and x.is_cuda and k > 0 and x.dim() >= 2
                and int(x.shape[-1]) == k and x.numel() // k >= _PADK_MIN_ROWS and half_compute):
            if not torch.compiler.is_compiling():
                G12_STATS["padk_fallback"] += 1
            return nn.Linear.forward(self, x)
        if not torch.compiler.is_compiling():
            G12_STATS["padk"] += 1
        kp = (k + 7) // 8 * 8
        # zero K-padding of both operands is exact (the pad column contributes 0 * 0); F.linear keeps the reference
        # autocast semantics (casts the padded operands exactly as it would cast the unpadded ones).
        return F.linear(F.pad(x, (0, kp - k)), F.pad(self.weight, (0, kp - k)), self.bias)


# =============================================================================
# 5. Reversible, per-module refcounted patchers
# =============================================================================
#
# Refcount semantics (G17-A1 Fix #5; replaces the single process-wide refcount):
#   * Each `patch_*(model)` call is one ACQUISITION, recorded against its root `_unwrap(model)`, that holds one
#     reference on every eligible module of that model. A module stays patched while >= 1 acquisition holds it; the
#     release that drops it to 0 restores the exact original (router: the exact prior `_router_logits` object, or the
#     class method by deleting the instance attribute; padK: `__class__ = nn.Linear`), or, for the router, BURIES ours
#     as a pass-through when a later wrapper sits on top (retried on later releases that cover that module).
#     => patching / unpatching model A never touches a module of model B. Modules SHARED by A and B stay patched until
#     both have released them.
#   * `unpatch_*(model)` releases the most recent acquisition of that model, matched (in order) by root identity, by a
#     root that `model` wraps, or by an acquisition whose live modules all lie inside `model`. No match -> no-op.
#   * `unpatch_*(None)` keeps the legacy process-wide semantics bit-for-bit: it drops one process-wide reference, and
#     when the process-wide count `_STATE[kind]["refs"]` (= acquisitions - anonymous releases) reaches 0, every
#     acquisition is released, i.e. everything is restored exactly as the old global refcount did. The reported
#     `refs` is always that process-wide count (same values as before for any call sequence that uses `None`).
#   * Inherited patches that were never acquired here (e.g. a `copy.deepcopy` twin of a patched model) are
#     self-contained on the instance: the twin keeps its inherited behaviour whatever happens to the source model;
#     `patch_*(twin)` adopts them and the twin's last `unpatch_*` restores them exactly.

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    # refs: process-wide count (acquisitions - anon); acq: [{"root": weakref, "mods": [weakref, ...]}] oldest first;
    # anon: pending `unpatch(None)` releases; mods: id(module) -> [weakref(module), per-module refcount]
    "router": {"refs": 0, "acq": [], "anon": 0, "mods": {}},
    "padk": {"refs": 0, "acq": [], "anon": 0, "mods": {}},
}


def _unwrap(model: Any) -> Any:
    m = model
    for attr in ("module", "_orig_mod"):
        while hasattr(m, attr) and isinstance(getattr(m, attr), nn.Module):
            m = getattr(m, attr)
    return m


def _dead() -> None:
    return None


def _wref(obj: Any) -> Any:
    try:
        return weakref.ref(obj)
    except TypeError:  # pragma: no cover - nn.Module is always weak-referenceable
        return _dead


def _entry(st: dict[str, Any], mod: nn.Module, create: bool) -> list[Any] | None:
    """Per-module refcount entry (identity-checked: a stale entry whose module died and whose id was reused is
    discarded)."""
    e = st["mods"].get(id(mod))
    if e is not None and e[0]() is not mod:
        del st["mods"][id(mod)]
        e = None
    if e is None and create:
        e = [weakref.ref(mod), 0]
        st["mods"][id(mod)] = e
    return e


def _router_restore(mod: nn.Module) -> str | None:
    """Count reached 0: exact-original restore when ours is on top, else bury ours as a pass-through."""
    if _ROUTER_TAG not in mod.__dict__:  # already gone (removed by a third party): nothing of ours to undo
        mod.__dict__.pop("_g12_router_off", None)
        return None
    cur = mod.__dict__.get("_router_logits")
    if isinstance(cur, types.MethodType) and cur.__func__ is _g12_router_logits:
        prev = mod.__dict__.pop(_ROUTER_TAG)
        mod.__dict__.pop("_g12_router_off", None)
        if isinstance(prev, types.MethodType) and prev.__self__ is mod and prev.__func__ is type(mod)._router_logits:
            mod.__dict__.pop("_router_logits", None)
        else:
            mod._router_logits = prev
        return "restored"
    mod.__dict__["_g12_router_off"] = True  # buried under a later wrapper: stay in its chain as a pass-through
    return "buried"


def _padk_restore(mod: nn.Module) -> str | None:
    if type(mod) is _G12PadKLinear:
        mod.__class__ = nn.Linear
        return "restored"
    return None


_RESTORE = {"router": _router_restore, "padk": _padk_restore}


def _sync_refs(st: dict[str, Any]) -> None:
    st["refs"] = len(st["acq"]) - st["anon"]


def _model_refs(st: dict[str, Any], root: Any) -> int:
    return sum(1 for rec in st["acq"] if rec["root"]() is root)


def _find_acq(st: dict[str, Any], model: Any) -> int | None:
    root = _unwrap(model)
    acq = st["acq"]
    order = range(len(acq) - 1, -1, -1)
    for i in order:
        if acq[i]["root"]() is root:
            return i
    if not isinstance(root, nn.Module):
        return None
    inside = {id(m): m for m in root.modules()}
    for i in order:  # `model` wraps the acquired root (e.g. an outer container)
        r = acq[i]["root"]()
        if r is not None and inside.get(id(r)) is r:
            return i
    for i in order:  # every live module of the acquisition lies inside `model` (e.g. a fresh temporary wrapper)
        live = [m for m in (w() for w in acq[i]["mods"]) if m is not None]
        if live and all(inside.get(id(m)) is m for m in live):
            return i
    return None


def _release(kind: str, st: dict[str, Any], rec: dict[str, Any], rep: dict[str, int]) -> None:
    for w in rec["mods"]:
        mod = w()
        if mod is None:
            continue
        e = _entry(st, mod, False)
        if e is None or e[1] <= 0:
            continue
        e[1] -= 1
        if e[1] == 0:
            res = _RESTORE[kind](mod)
            if res != "buried":
                st["mods"].pop(id(mod), None)
            if res is not None:
                rep[res] = rep.get(res, 0) + 1


def _retry_buried(kind: str, st: dict[str, Any], rep: dict[str, int], scope: dict[int, Any] | None) -> None:
    """Re-attempt the exact restore of count-0 (buried) entries, restricted to `scope` (id -> module) when given.
    A buried entry is a pure pass-through, so restoring it once ours is on top again is output-identical."""
    for key, e in list(st["mods"].items()):
        mod = e[0]()
        if mod is None:
            st["mods"].pop(key, None)
            continue
        if e[1] != 0 or (scope is not None and scope.get(key) is not mod):
            continue
        if _RESTORE[kind](mod) != "buried":
            st["mods"].pop(key, None)
            rep["restored"] = rep.get("restored", 0) + 1


def _unpatch(kind: str, model: Any, rep: dict[str, int]) -> dict[str, Any]:
    st = _STATE[kind]
    if model is None:  # legacy process-wide release
        if st["refs"] <= 0:
            return dict(rep, refs=0)
        st["anon"] += 1
        scope = None
    else:
        i = _find_acq(st, model)
        root = _unwrap(model)
        if i is None:
            return dict(rep, refs=st["refs"], model_refs=_model_refs(st, root))
        _release(kind, st, st["acq"].pop(i), rep)
        scope = {id(m): m for m in root.modules()} if isinstance(root, nn.Module) else {}
    if st["anon"] and st["anon"] >= len(st["acq"]):  # process-wide count hit 0: release everything (legacy)
        for rec in reversed(st["acq"]):
            _release(kind, st, rec, rep)
        st["acq"] = []
        st["anon"] = 0
        scope = None
    _retry_buried(kind, st, rep, scope)
    _sync_refs(st)
    out = dict(rep, refs=st["refs"])
    if model is not None:
        out["model_refs"] = _model_refs(st, _unwrap(model))
    return out


def patch_walnut_h4k4_g12_router_norm(model: nn.Module) -> dict[str, Any]:
    """Install the fused per-group router norm on every `VideoGroupedMoE` (instance attribute `_router_logits`, on top
    of whatever router G5 / G8-B2 installed; that one stays the fallback). Per-module refcounted (one acquisition of
    `model`), reversible, buried-safe; see the section header for the exact semantics."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    with _LOCK:
        st = _STATE["router"]
        root = _unwrap(model)
        rec: dict[str, Any] = {"root": _wref(root), "mods": []}
        n = 0
        for mod in root.modules():
            if isinstance(mod, VideoGroupedMoE):
                if _ROUTER_TAG not in mod.__dict__:
                    mod.__dict__[_ROUTER_TAG] = mod._router_logits
                    mod._router_logits = types.MethodType(_g12_router_logits, mod)
                e = _entry(st, mod, True)  # fresh install, re-acquire, or adopt an inherited (deepcopy twin) patch
                mod.__dict__.pop("_g12_router_off", None)
                e[1] += 1
                rec["mods"].append(weakref.ref(mod))
                n += 1
        st["acq"].append(rec)
        _sync_refs(st)
        return {"router_modules": n, "refs": st["refs"], "model_refs": _model_refs(st, root)}


def unpatch_walnut_h4k4_g12_router_norm(model: nn.Module | None = None) -> dict[str, Any]:
    """Release one acquisition of `model` (or, for `None`, one process-wide reference; legacy semantics)."""
    with _LOCK:
        return _unpatch("router", model, {"restored": 0, "buried": 0})


def patch_walnut_h4k4_g12_padk_linear(model: nn.Module) -> dict[str, Any]:
    """Patch plain `nn.Linear` with K % 8 != 0, K >= 64, N % 8 == 0 (class swap).
    Pad K only for CUDA FP16/BF16 compute with at least 128 rows.
    Per-module refcounted (one acquisition of `model`); see the section header for the exact semantics."""
    with _LOCK:
        st = _STATE["padk"]
        root = _unwrap(model)
        rec: dict[str, Any] = {"root": _wref(root), "mods": []}
        names = []
        for name, mod in root.named_modules():
            if _padk_eligible(mod):
                if type(mod) is nn.Linear:
                    mod.__class__ = _G12PadKLinear
                e = _entry(st, mod, True)  # fresh swap, re-acquire, or adopt an inherited (deepcopy twin) swap
                e[1] += 1
                rec["mods"].append(weakref.ref(mod))
                names.append(f"{name}({mod.in_features}->{mod.out_features})")
        st["acq"].append(rec)
        _sync_refs(st)
        return {"padk_linears": names, "refs": st["refs"], "model_refs": _model_refs(st, root)}


def unpatch_walnut_h4k4_g12_padk_linear(model: nn.Module | None = None) -> dict[str, Any]:
    """Release one acquisition of `model` (or, for `None`, one process-wide reference; legacy semantics)."""
    with _LOCK:
        return _unpatch("padk", model, {"restored": 0})


def patch_walnut_h4k4_g12(model: nn.Module, *, router_norm: bool = True, padk_linear: bool = True) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    if router_norm:
        rep["router_norm"] = patch_walnut_h4k4_g12_router_norm(model)
    if padk_linear:
        rep["padk_linear"] = patch_walnut_h4k4_g12_padk_linear(model)
    rep["_enabled"] = {"router_norm": bool(router_norm), "padk_linear": bool(padk_linear)}
    return rep


def unpatch_walnut_h4k4_g12(model: nn.Module | None = None, report: dict[str, Any] | None = None) -> dict[str, Any]:
    en = (report or {}).get("_enabled", {"router_norm": True, "padk_linear": True})
    rep: dict[str, Any] = {}
    if en.get("router_norm"):
        rep["router_norm"] = unpatch_walnut_h4k4_g12_router_norm(model)
    if en.get("padk_linear"):
        rep["padk_linear"] = unpatch_walnut_h4k4_g12_padk_linear(model)
    return rep


__all__ = [
    "G12_STATS",
    "g12_group_rmsnorm_affine",
    "g12_group_rmsnorm_affine_bwd",
    "g12_group_rmsnorm_affine_fwd",
    "get_g12_compiled_kernels",
    "patch_walnut_h4k4_g12",
    "patch_walnut_h4k4_g12_padk_linear",
    "patch_walnut_h4k4_g12_router_norm",
    "unpatch_walnut_h4k4_g12",
    "unpatch_walnut_h4k4_g12_padk_linear",
    "unpatch_walnut_h4k4_g12_router_norm",
]
