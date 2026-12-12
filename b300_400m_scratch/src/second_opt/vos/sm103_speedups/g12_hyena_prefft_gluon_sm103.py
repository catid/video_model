"""Task G12-B increment: Hyena pre-FFT memory-bound kernels as explicit-layout Gluon kernels (sm_103a).

The upstream Triton kernels of the HyenaND "pre-FFT" seam (temporal 3-tap depthwise conv + inner gate + spatial 3x3
depthwise conv, fwd/bwd) are register-occupancy bound: Triton's C-vectorized layouts make every thread hold 8 channel
columns, so the per-channel [BLOCK_C] state (taps, inner-norm weight, dw accumulators) costs ~8 registers each and
the S-axis reductions cross warps every step (e.g. `_nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel`: 240 regs/thread ->
8 warps/SM -> 1.3 TB/s). Gluon lets us pick a column-per-thread layout instead:

    BlockedLayout([1, RS, 2], [1, 1, 32], [WS, 1, WC], [2, 1, 0])   over a [WS, RS, 64*WC] (S, S, C) tile

each thread owns RS consecutive S rows x 2 consecutive channels: per-channel state costs 2 registers, every S
reduction is intra-thread (the only cross-warp reduction is the final [WS] -> 1), loads/stores stay coalesced
(128 B per warp row along C), and the next step's tiles are software-prefetched one iteration ahead.

Kernels (each a launch shim on the exact upstream launch contract; anything else falls through to the original):
  * dw1d_qk_bwd : `hyena_nvsubq_sm103._nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel` (QK inner-gate + dw1d_t backward).
                  Same per-element math / op order; dw_t / d_inw partials keep the caller's 16-row-block layout.

All kernels: plain Gluon/Triton (no proprietary deps), fixed configs, deterministic (no atomics, fixed-order
reductions), SMEM <= 99 KiB.

Public API:
    patch_walnut_h4k4_g12_hyena_prefft(model=None, kernels=None) -> report
    unpatch_walnut_h4k4_g12_hyena_prefft(model=None) -> report
"""
from __future__ import annotations

import threading
from typing import Any

import torch

try:
    import triton
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    _HAS_GLUON = True
except Exception:  # pragma: no cover
    _HAS_GLUON = False

_COMPILED: dict[Any, Any] = {}
G12H_STATS: dict[str, int] = {}


def get_g12h_compiled_kernels() -> dict[Any, Any]:
    return dict(_COMPILED)


def _record(key: Any, ck: Any) -> None:
    if ck is not None and key not in _COMPILED and not torch.cuda.is_current_stream_capturing():
        _COMPILED[key] = ck


def _stat(name: str) -> None:
    G12H_STATS[name] = G12H_STATS.get(name, 0) + 1


# =============================================================================
# 1. Gluon kernels
# =============================================================================

if _HAS_GLUON:

    @gluon.jit
    def _g12h_sigmoid(x):
        return 1.0 / (1.0 + gl.exp(-x))

    @gluon.jit
    def _g12h_dw1d_qk_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C] (rows 0..2 q taps, 3..5 k taps)
        inw_ptr,                        # [C]
        dz_ptr,                         # [B, T, C, S] (BTCHW)
        iq_ptr, rs_ptr, cr_ptr, dqs_ptr,  # [B, T*S] FP32 stats (inv_ql2, rstd, crms, dotq)
        dq_out_ptr, dk_out_ptr,         # [B, T, S, C]
        dwt_part_ptr,                   # [B * n_s16, 2, 3, C] FP32
        dinw_part_ptr,                  # [B * n_s16, C] FP32
        T, S, C, n_s16,
        T_SHIFT: gl.constexpr, RS: gl.constexpr, WS: gl.constexpr, WC: gl.constexpr,
    ):
        """One CTA = 16 S rows (WS x RS) x 64*WC channels of one batch, looping over all T (window taps
        t - T_SHIFT .. t - T_SHIFT + 2); the upstream kernel's per-element math and op order."""
        BC: gl.constexpr = 64 * WC
        BS: gl.constexpr = RS * WS
        L3: gl.constexpr = gl.BlockedLayout([1, RS, 2], [1, 1, 32], [WS, 1, WC], [2, 1, 0])
        LW: gl.constexpr = gl.SliceLayout(1, L3)        # [WS, BC]
        LC: gl.constexpr = gl.SliceLayout(0, LW)        # [BC]
        LR2: gl.constexpr = gl.SliceLayout(2, L3)       # [WS, RS]
        LR: gl.constexpr = gl.SliceLayout(0, LR2)       # [RS]
        LRW: gl.constexpr = gl.SliceLayout(1, LR2)      # [WS]

        pid_s = gl.program_id(0)
        pid_c = gl.program_id(1)
        pid_b = gl.program_id(2).to(gl.int64)
        SC = S * C

        w_i = gl.arange(0, WS, layout=LRW)
        r_i = gl.arange(0, RS, layout=LR)
        s2 = pid_s * BS + w_i[:, None] * RS + r_i[None, :]
        c1 = pid_c * BC + gl.arange(0, BC, layout=LC)
        s3 = s2[:, :, None]
        c3 = c1[None, None, :]
        sm2 = s2 < S
        cm1 = c1 < C
        m3 = sm2[:, :, None] & cm1[None, None, :]
        sc = s3 * C + c3
        cs = c3 * S + s3
        bstride = pid_b * T * SC
        qs_b = qs_ptr + bstride
        ks_b = ks_ptr + bstride
        dq_b = dq_out_ptr + bstride
        dk_b = dk_out_ptr + bstride
        dz_b = dz_ptr + bstride
        st_b = pid_b * T * S

        wq0 = gl.load(wt_ptr + 0 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        wq1 = gl.load(wt_ptr + 1 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        wq2 = gl.load(wt_ptr + 2 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        wk0 = gl.load(wt_ptr + 3 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        wk1 = gl.load(wt_ptr + 4 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        wk2 = gl.load(wt_ptr + 5 * C + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]
        inw = gl.load(inw_ptr + c1, mask=cm1, other=0.0).to(gl.float32)[None, None, :]

        # NB: every loop-carried tensor gets its OWN initializer (sharing one zeros value between several carried
        # variables miscompiles the loop carries in the Gluon frontend)
        aq0 = gl.zeros([WS, BC], gl.float32, layout=LW)
        aq1 = gl.zeros([WS, BC], gl.float32, layout=LW)
        aq2 = gl.zeros([WS, BC], gl.float32, layout=LW)
        ak0 = gl.zeros([WS, BC], gl.float32, layout=LW)
        ak1 = gl.zeros([WS, BC], gl.float32, layout=LW)
        ak2 = gl.zeros([WS, BC], gl.float32, layout=LW)
        ainw = gl.zeros([WS, BC], gl.float32, layout=LW)
        adq_p = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        adq_c = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        adk_p = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        adk_c = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        q1 = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        k1 = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        if T_SHIFT == 1:
            q2 = gl.load(qs_b + sc, mask=m3, other=0.0).to(gl.float32)
            k2 = gl.load(ks_b + sc, mask=m3, other=0.0).to(gl.float32)
        else:
            q2 = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
            k2 = gl.zeros([WS, RS, BC], gl.float32, layout=L3)
        n0 = 2 - T_SHIFT
        pm = m3 & (n0 < T)
        qn = gl.load(qs_b + n0 * SC + sc, mask=pm, other=0.0)
        kn = gl.load(ks_b + n0 * SC + sc, mask=pm, other=0.0)
        dzn = gl.load(dz_b + cs, mask=m3, other=0.0)
        iqn = gl.load(iq_ptr + st_b + s2, mask=sm2, other=0.0)
        rsn = gl.load(rs_ptr + st_b + s2, mask=sm2, other=0.0)
        crn = gl.load(cr_ptr + st_b + s2, mask=sm2, other=0.0)
        dqn = gl.load(dqs_ptr + st_b + s2, mask=sm2, other=0.0)
        for t in range(0, T):
            q0 = q1
            k0 = k1
            q1 = q2
            k1 = k2
            q2 = qn.to(gl.float32)
            k2 = kn.to(gl.float32)
            dz_t = dzn.to(gl.float32)
            iq = iqn[:, :, None]
            rs = rsn[:, :, None]
            cr = crn[:, :, None]
            dq_s = dqn[:, :, None]
            # software prefetch of step t + 1 (newest tap t + 3 - T_SHIFT)
            n1 = t + 3 - T_SHIFT
            pm = m3 & (n1 < T)
            qn = gl.load(qs_b + n1 * SC + sc, mask=pm, other=0.0)
            kn = gl.load(ks_b + n1 * SC + sc, mask=pm, other=0.0)
            dzn = gl.load(dz_b + (t + 1) * SC + cs, mask=m3 & (t + 1 < T), other=0.0)
            sm_n = sm2 & (t + 1 < T)
            so = st_b + (t + 1) * S + s2
            iqn = gl.load(iq_ptr + so, mask=sm_n, other=0.0)
            rsn = gl.load(rs_ptr + so, mask=sm_n, other=0.0)
            crn = gl.load(cr_ptr + so, mask=sm_n, other=0.0)
            dqn = gl.load(dqs_ptr + so, mask=sm_n, other=0.0)

            qv = q0 * wq0 + q1 * wq1 + q2 * wq2
            kv = k0 * wk0 + k1 * wk1 + k2 * wk2
            sig = _g12h_sigmoid(kv)
            sk = kv * sig
            qh = qv * iq
            uh = qh * sk * rs
            ainw += gl.sum(dz_t * uh, axis=1)
            du = (dz_t * inw - uh * cr) * rs
            dq_t = (du * sk - qh * dq_s) * iq
            dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))
            aq0 += gl.sum(dq_t * q0, axis=1)
            aq1 += gl.sum(dq_t * q1, axis=1)
            aq2 += gl.sum(dq_t * q2, axis=1)
            ak0 += gl.sum(dk_t * k0, axis=1)
            ak1 += gl.sum(dk_t * k1, axis=1)
            ak2 += gl.sum(dk_t * k2, axis=1)

            te = t - T_SHIFT
            om = m3 & (te >= 0)
            gl.store(dq_b + te * SC + sc, (adq_p + dq_t * wq0).to(dq_out_ptr.dtype.element_ty), mask=om)
            gl.store(dk_b + te * SC + sc, (adk_p + dk_t * wk0).to(dk_out_ptr.dtype.element_ty), mask=om)
            adq_p = adq_c + dq_t * wq1
            adq_c = dq_t * wq2
            adk_p = adk_c + dk_t * wk1
            adk_c = dk_t * wk2

        te = T - T_SHIFT
        om = m3 & (te >= 0)
        gl.store(dq_b + te * SC + sc, adq_p.to(dq_out_ptr.dtype.element_ty), mask=om)
        gl.store(dk_b + te * SC + sc, adk_p.to(dk_out_ptr.dtype.element_ty), mask=om)
        if T_SHIFT == 2:
            gl.store(dq_b + (T - 1) * SC + sc, adq_c.to(dq_out_ptr.dtype.element_ty), mask=m3)
            gl.store(dk_b + (T - 1) * SC + sc, adk_c.to(dk_out_ptr.dtype.element_ty), mask=m3)

        C64 = gl.full((), C, gl.int64)
        row = pid_b * n_s16 + pid_s
        gl.store(dinw_part_ptr + row * C64 + c1, gl.sum(ainw, axis=0), mask=cm1)
        base = row * (6 * C64)
        gl.store(dwt_part_ptr + base + 0 * C64 + c1, gl.sum(aq0, axis=0), mask=cm1)
        gl.store(dwt_part_ptr + base + 1 * C64 + c1, gl.sum(aq1, axis=0), mask=cm1)
        gl.store(dwt_part_ptr + base + 2 * C64 + c1, gl.sum(aq2, axis=0), mask=cm1)
        gl.store(dwt_part_ptr + base + 3 * C64 + c1, gl.sum(ak0, axis=0), mask=cm1)
        gl.store(dwt_part_ptr + base + 4 * C64 + c1, gl.sum(ak1, axis=0), mask=cm1)
        gl.store(dwt_part_ptr + base + 5 * C64 + c1, gl.sum(ak2, axis=0), mask=cm1)


# =============================================================================
# 2. Launch shims (exact upstream launch contracts; anything else -> the original kernel)
# =============================================================================

_DW1D_BWD_CFG = dict(RS=2, WS=8, WC=2)  # 16 S x 128 C per CTA, 16 warps: 126 regs, 0/0/0 B (-O3 & RA2)


def _dw1d_qk_bwd_adapter(grid: Any, args: tuple[Any, ...], kw: dict[str, Any]) -> Any | None:
    """Upstream contract (G1 `_impl_pre_fft_btchw_saved_bwd` / `_q3_pre_fft_btchw_bwd_impl`): 17 positional args,
    BLOCK_S == 16 (partials: one row per 16-wide S block), grid[2] == B; contiguous BF16/FP16 activations;
    T * S * C < 2^31 (int32 per-batch offsets); C % 16 == 0 (audited spill-free set: with both S % 16 != 0 and
    C % 16 != 0 the 16-warp CTA's 128-register cap spills 12-16 B -> those shapes keep the upstream kernel)."""
    if len(args) != 17 or kw.get("BLOCK_S") != 16 or not set(kw) <= {"T_SHIFT", "BLOCK_S", "BLOCK_C", "num_warps"}:
        return None
    ts = int(kw.get("T_SHIFT", 0))
    if ts not in (1, 2) or not (isinstance(grid, tuple) and len(grid) == 3):
        return None
    (qs, ks, wt, inw, dz, iq, rs, cr, dq, dqs, dks, dwt, dinw, T, S, C, n_s) = args
    T, S, C, n_s = int(T), int(S), int(C), int(n_s)
    tens = (qs, ks, wt, inw, dz, iq, rs, cr, dq, dqs, dks, dwt, dinw)
    if not (all(isinstance(t, torch.Tensor) and t.is_cuda and t.is_contiguous() for t in tens)
            and qs.dtype in (torch.bfloat16, torch.float16) and ks.dtype == dz.dtype == qs.dtype
            and dqs.dtype == dks.dtype and qs.dim() == 4 and tuple(qs.shape[1:]) == (T, S, C)
            and int(grid[2]) == int(qs.shape[0]) and n_s == triton.cdiv(S, 16) and T >= 1 and C % 16 == 0
            and T * S * C < 2 ** 31 and all(t.dtype == torch.float32 for t in (iq, rs, cr, dq, dwt, dinw))):
        return None
    c = _DW1D_BWD_CFG
    g2 = (n_s, triton.cdiv(C, 64 * c["WC"]), int(qs.shape[0]))
    k = _g12h_dw1d_qk_bwd_kernel[g2](*args, T_SHIFT=ts, RS=c["RS"], WS=c["WS"], WC=c["WC"],
                                     num_warps=c["WS"] * c["WC"])
    _record(("dw1d_qk_bwd", ts, qs.dtype, dqs.dtype, T == 1, S % 16 == 0, C % 16 == 0, n_s == 1, n_s % 16 == 0), k)
    return k


class _G12HShim:
    """Stands in for an upstream `@triton.jit` kernel object (`kernel[grid](*args, **kw)`): launches matching the
    audited contract go to the Gluon kernel, everything else to the original kernel (also when inactive)."""

    def __init__(self, name: str, orig: Any, adapter: Any):
        self.name = name
        self.orig = orig
        self.adapter = adapter
        self.active = True

    def __getattr__(self, attr: str) -> Any:  # introspection passthrough (fn, signature, ...)
        return getattr(self.__dict__["orig"], attr)

    def __getitem__(self, grid: Any):
        def launch(*args: Any, **kw: Any) -> Any:
            if self.active and _HAS_GLUON:
                k = self.adapter(grid, args, kw)
                if k is not None:
                    _stat(self.name)
                    return k
            _stat(self.name + "_fallback")
            return self.orig[grid](*args, **kw)

        return launch


# =============================================================================
# 3. Reversible, refcounted, buried-safe process-wide patcher
# =============================================================================

def _targets() -> dict[str, list[tuple[Any, str]]]:
    """name -> [(namespace, key)]: module attributes (looked up at launch time by every caller) and the cached
    `_get_q3_shared()` dict entries."""
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as so

    return {"dw1d_qk_bwd": [(so, "_nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel")]}


_ADAPTERS = {"dw1d_qk_bwd": _dw1d_qk_bwd_adapter}
_LOCK = threading.Lock()
_STATE: dict[str, Any] = {"refs": 0, "kernels": (), "shims": {}}


def _get(ns: Any, key: str) -> Any:
    return ns[key] if isinstance(ns, dict) else getattr(ns, key)


def _set(ns: Any, key: str, val: Any) -> None:
    if isinstance(ns, dict):
        ns[key] = val
    else:
        setattr(ns, key, val)


def patch_walnut_h4k4_g12_hyena_prefft(model: Any = None, kernels: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Install the Gluon shims (default: every kernel in `_ADAPTERS`). Refcounted. Buried-safe: if a previous unpatch
    left our (inactive) shim inside a later wrapper's chain, re-patch re-activates it in place instead of wrapping
    the foreign wrapper again (which would recurse); if that wrapper was removed meanwhile, the shim is re-installed."""
    with _LOCK:
        names = tuple(_ADAPTERS) if kernels is None else tuple(kernels)
        if _STATE["refs"] == 0:
            for name in names:
                shim = _STATE["shims"].get(name)
                for ns, key in _targets()[name]:
                    cur = _get(ns, key)
                    if shim is None:
                        shim = cur if isinstance(cur, _G12HShim) else _G12HShim(name, cur, _ADAPTERS[name])
                        _set(ns, key, shim)
                    elif cur is shim.orig:  # the burying wrapper is gone: install the shim again
                        _set(ns, key, shim)
                    # else: buried (foreign wrapper still on top, delegating to our shim) -> re-activate in place
                shim.active = True
                _STATE["shims"][name] = shim
            _STATE["kernels"] = names
        _STATE["refs"] += 1
        return {"refs": _STATE["refs"], "kernels": list(_STATE["kernels"]),
                "dw1d_qk_bwd_cfg": dict(_DW1D_BWD_CFG)}


def unpatch_walnut_h4k4_g12_hyena_prefft(model: Any = None) -> dict[str, Any]:
    with _LOCK:
        if _STATE["refs"] == 0:
            return {"refs": 0, "restored": 0, "buried": 0}
        _STATE["refs"] -= 1
        restored = buried = 0
        if _STATE["refs"] == 0:
            for name in _STATE["kernels"]:
                shim = _STATE["shims"].get(name)
                if shim is None:
                    continue
                shim.active = False
                still = False
                for ns, key in _targets()[name]:
                    if _get(ns, key) is shim:
                        _set(ns, key, shim.orig)
                        restored += 1
                    else:  # buried under a later wrapper: keep the (inactive, pass-through) shim in its chain
                        still = True
                        buried += 1
                if not still:
                    _STATE["shims"].pop(name, None)
            _STATE["kernels"] = ()
        return {"refs": _STATE["refs"], "restored": restored, "buried": buried}


__all__ = [
    "G12H_STATS",
    "get_g12h_compiled_kernels",
    "patch_walnut_h4k4_g12_hyena_prefft",
    "unpatch_walnut_h4k4_g12_hyena_prefft",
]
