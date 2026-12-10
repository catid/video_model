#!/usr/bin/env python3
"""Tests + GB300 gates for Task G26-B (1024^2 Hyena pre-FFT fwd/bwd seam on sm_103a, cleanroom Triton).

CPU (pytest -p no:cacheprovider <this file>): float64 emulations of the exact rolling-kernel loops (fused 3x3 dw2d
dgrad+wgrad, dw1d_t qk fwd / qk gate bwd / v bwd for T_SHIFT 1 and 2) vs direct formulas and torch autograd;
eligibility; refcounted / buried-safe / epoch-token patcher; handle copy semantics.
GPU modes (run under `flock -E 98 -w 3600 /tmp/gb300_gpu1.lock` + safe_run_guarded.sh):
  parity   op-level fwd outputs + all 6 bwd grads, G26 vs upstream (G12 on = production) and vs pure upstream, over
           shapes / causal / dtypes / magnitudes (incl. zero dz/dv), + FP32 torch reference; fallbacks for ineligible
  micro    per-kernel and op-level ms on the real 1024^2 shape [2, 16, 64, 64, 2048]
  mixer    real 400M H4-K4 Hyena mixers at 1024:16 (captured inputs, full_g25 stack): fwd/bwd ms + y/dx/dW
  ab       interleaved in-process A/B on the full_g25 stack (G23-B + G24-A1/G25-A + G24-A2 + G25-B1 + G25-B2):
           A0 = full_g25, A1 = + G26-B (process-wide handle toggled per arm)
  gate     regional compile + DDP(static_graph=True) with G26-B: graph breaks, steady-state recompiles (+ positive
           control), finite losses, G26 call counts, fullgraph compile of the custom op with the G26 body
  spills   ptxas 0/0/0 B (-O3 and -O3 -lineinfo --regAllocOptLevel=2), divergent barriers, atomics, SMEM for EVERY
           compiled `_g26_` specialisation (eligible shape/dtype/causal grid); PTX saved for offline re-audit
  traj     same-seed loss trajectory (--g26 0|1) on the full_g25 stack
  gradcos  same weights / batch: per-group parameter-gradient cosine G26 vs full_g25 (+ rerun floor)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_hyena_prefft_bwd_sm103 as M  # noqa: E402

RUNS = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs")
SCRATCH = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g26")


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": M.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": os.uname().nodename,
           "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def _rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    nb = b.norm()
    return {"rel_l2": float((a - b).norm() / nb.clamp_min(1e-300)), "cos": float(torch.dot(a, b) / (a.norm() * nb).clamp_min(1e-300)),
            "max_abs": float((a - b).abs().max()) if a.numel() else 0.0}


# =============================================================================
# float64 emulators of the exact kernel loops
# =============================================================================

def emulate_dw2d_bwd(x: torch.Tensor, dy: torch.Tensor, w9: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`_g26_dw2d_bwd_fused_kernel` for one plane: x, dy [H, W, C], w9 [9, C] (kh*3+kw) -> (dx [H, W, C], dw [9, C]).
    Same rolling structure: rows rr = -1..H loaded once (zero outside), dY at W shifts -1/0/+1 (zero padded), X centre."""
    H, W, C = x.shape
    z = torch.zeros(W, C, dtype=x.dtype)

    def row(t: torch.Tensor, r: int) -> torch.Tensor:
        return t[r] if 0 <= r < H else z

    def sh(t: torch.Tensor, d: int) -> torch.Tensor:          # out[w] = t[w + d] (zero outside)
        o = torch.zeros_like(t)
        if d < 0:
            o[-d:] = t[:W + d]
        elif d > 0:
            o[:W - d] = t[d:]
        else:
            o = t.clone()
        return o

    f = [w9[8 - i] for i in range(9)]                        # flipped taps: f[kh*3+kw] = w[8 - (kh*3+kw)]
    dx = torch.zeros_like(x)
    acc_cur, acc_prev = z.clone(), z.clone()
    b = [z.clone(), z.clone(), z.clone()]
    x_prev = z.clone()
    d = [torch.zeros(C, dtype=x.dtype) for _ in range(9)]
    for i in range(H + 2):
        rr = i - 1
        g = [sh(row(dy, rr), -1), row(dy, rr).clone(), sh(row(dy, rr), 1)]
        y_prev = acc_prev + g[0] * f[6] + g[1] * f[7] + g[2] * f[8]
        nxt_prev = acc_cur + g[0] * f[3] + g[1] * f[4] + g[2] * f[5]
        nxt_cur = g[0] * f[0] + g[1] * f[1] + g[2] * f[2]
        if i >= 2:
            dx[rr - 1] = y_prev
        acc_prev, acc_cur = nxt_prev, nxt_cur
        # X-centred wgrad: X centre rows rr (x0) / rr-1 (x_prev) times dY rows rr (g) / rr-1 (b) at shifts +1/0/-1
        x0 = row(x, rr).clone()
        for kw in range(3):
            d[0 + kw] += (x_prev * g[2 - kw]).sum(0)
            d[3 + kw] += (x0 * g[2 - kw]).sum(0)
            d[6 + kw] += (x0 * b[2 - kw]).sum(0)
        b = g
        x_prev = x0
    return dx, torch.stack(d)


def _tap(x: torch.Tensor, t: int) -> torch.Tensor:
    return x[t] if 0 <= t < x.shape[0] else torch.zeros_like(x[0])


def ref_dw1d(x: torch.Tensor, w3: torch.Tensor, ts: int) -> torch.Tensor:
    """Direct 3-tap temporal depthwise conv: y[t] = sum_j x[t + j - ts] * w[j] (zero pad); x [T, S, C], w3 [3, C]."""
    return torch.stack([sum(_tap(x, t + j - ts) * w3[j] for j in range(3)) for t in range(x.shape[0])])


def emulate_qkv_fwd(q, k, v, wt, ts):
    """`_g26_dw1d_qkv_fwd_kernel` loop (one batch): -> (z [T, S, C] unnormalised, v_out, ql2 [T, S], u2 [T, S])."""
    T = q.shape[0]
    qa = torch.zeros_like(q[0]); ka = torch.zeros_like(q[0]); va = torch.zeros_like(q[0])
    qb, kb, vb = (_tap(q, 0), _tap(k, 0), _tap(v, 0)) if ts == 1 else (qa.clone(), ka.clone(), va.clone())
    zs, vs, ql2, u2 = [], [], [], []
    for t in range(T):
        tn = t + 2 - ts
        qn, kn, vn = _tap(q, tn), _tap(k, tn), _tap(v, tn)
        qv = qa * wt[0] + qb * wt[1] + qn * wt[2]
        kv = ka * wt[3] + kb * wt[4] + kn * wt[5]
        uv = qv * (kv * torch.sigmoid(kv))
        zs.append(uv); ql2.append((qv * qv).sum(-1)); u2.append((uv * uv).sum(-1))
        vs.append(va * wt[6] + vb * wt[7] + vn * wt[8])
        qa, qb, ka, kb, va, vb = qb, qn, kb, kn, vb, vn
    return torch.stack(zs), torch.stack(vs), torch.stack(ql2), torch.stack(u2)


def _qk_elem(q0, q1, q2, k0, k1, k2, wt, inw, dz, iq, rs, cr, dq_s):
    qv = q0 * wt[0] + q1 * wt[1] + q2 * wt[2]
    kv = k0 * wt[3] + k1 * wt[4] + k2 * wt[5]
    sig = torch.sigmoid(kv)
    sk = kv * sig
    qh = qv * iq
    uh = qh * sk * rs
    du = (dz * inw - uh * cr) * rs
    dq_t = (du * sk - qh * dq_s) * iq
    dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))
    return dq_t, dk_t, dz * uh


def emulate_qk_bwd(q, k, wt, inw, dz, iq, rs, cr, dq_s, ts):
    """`_g26_dw1d_qk_bwd_kernel` loop (one batch): q, k, dz [T, S, C] (dz already BTSC), stats [T, S, 1]."""
    T = q.shape[0]
    zero = torch.zeros_like(q[0])
    dqs, dks = torch.zeros_like(q), torch.zeros_like(k)
    aq = [zero.clone() for _ in range(3)]; ak = [zero.clone() for _ in range(3)]; ainw = zero.clone()
    adq_p, adq_c, adk_p, adk_c = zero.clone(), zero.clone(), zero.clone(), zero.clone()
    q0, k0 = zero.clone(), zero.clone()
    q1, k1 = (_tap(q, 0), _tap(k, 0)) if ts == 1 else (zero.clone(), zero.clone())
    for t in range(T):
        q2, k2 = _tap(q, t + 2 - ts), _tap(k, t + 2 - ts)
        dq_t, dk_t, dinw_t = _qk_elem(q0, q1, q2, k0, k1, k2, wt, inw, dz[t], iq[t], rs[t], cr[t], dq_s[t])
        ainw = ainw + dinw_t
        for j, (qq, kk) in enumerate(((q0, k0), (q1, k1), (q2, k2))):
            aq[j] = aq[j] + dq_t * qq
            ak[j] = ak[j] + dk_t * kk
        te = t - ts
        if te >= 0:
            dqs[te] = adq_p + dq_t * wt[0]
            dks[te] = adk_p + dk_t * wt[3]
        adq_p, adq_c = adq_c + dq_t * wt[1], dq_t * wt[2]
        adk_p, adk_c = adk_c + dk_t * wt[4], dk_t * wt[5]
        q0, q1, k0, k1 = q1, q2, k1, k2
    te = T - ts
    if te >= 0:
        dqs[te] = adq_p
        dks[te] = adk_p
    if ts == 2:
        dqs[T - 1] = adq_c
        dks[T - 1] = adk_c
    dwt = torch.stack([a.sum(0) for a in aq] + [a.sum(0) for a in ak])
    return dqs, dks, dwt, ainw.sum(0)


def ref_qk_bwd(q, k, wt, inw, dz, iq, rs, cr, dq_s, ts):
    """Direct (non-rolling) formulation: per-t elementwise gate bwd, then the transposed temporal conv + dw sums."""
    T = q.shape[0]
    dq_t, dk_t, dinw = [], [], 0.0
    for t in range(T):
        a, b_, c = _qk_elem(_tap(q, t - ts), _tap(q, t + 1 - ts), _tap(q, t + 2 - ts), _tap(k, t - ts), _tap(k, t + 1 - ts),
                            _tap(k, t + 2 - ts), wt, inw, dz[t], iq[t], rs[t], cr[t], dq_s[t])
        dq_t.append(a); dk_t.append(b_); dinw = dinw + c.sum(0)
    dq_t, dk_t = torch.stack(dq_t), torch.stack(dk_t)
    dqs = torch.stack([sum(_tap(dq_t, tau + ts - j) * wt[j] for j in range(3)) for tau in range(T)])
    dks = torch.stack([sum(_tap(dk_t, tau + ts - j) * wt[3 + j] for j in range(3)) for tau in range(T)])
    dwq = [sum((dq_t[t] * _tap(q, t + j - ts)).sum(0) for t in range(T)) for j in range(3)]
    dwk = [sum((dk_t[t] * _tap(k, t + j - ts)).sum(0) for t in range(T)) for j in range(3)]
    return dqs, dks, torch.stack(dwq + dwk), dinw


def emulate_v_bwd(vs, dv, w3, ts):
    """`_g26_dw1d_v_bwd_kernel` loop (one batch) -> (dvs, dw [3, C])."""
    T = vs.shape[0]
    zero = torch.zeros_like(vs[0])
    a = [zero.clone() for _ in range(3)]
    x_a = zero.clone()
    x_b = _tap(vs, 0) if ts == 1 else zero.clone()
    if ts == 1:
        g_m, g_c = zero.clone(), _tap(dv, 0)
    else:
        g_m, g_c = _tap(dv, 0), _tap(dv, 1)
    out = torch.zeros_like(vs)
    for t in range(T):
        g_n = _tap(dv, t + ts)
        x_n = _tap(vs, t + 2 - ts)
        if ts == 1:
            g_t, acc = g_c, g_c * w3[1] + g_n * w3[0] + g_m * w3[2]
        else:
            g_t, acc = g_m, g_m * w3[2] + g_c * w3[1] + g_n * w3[0]
        out[t] = acc
        a[0] = a[0] + x_a * g_t; a[1] = a[1] + x_b * g_t; a[2] = a[2] + x_n * g_t
        g_m, g_c, x_a, x_b = g_c, g_n, x_b, x_n
    return out, torch.stack([x.sum(0) for x in a])


# =============================================================================
# CPU tests
# =============================================================================

def test_dw2d_bwd_emulation_matches_autograd() -> None:
    g = torch.Generator().manual_seed(0)
    for H, W, C in ((5, 7, 3), (1, 1, 2), (4, 9, 1), (8, 8, 4)):
        x = torch.randn(H, W, C, generator=g, dtype=torch.float64)
        dy = torch.randn(H, W, C, generator=g, dtype=torch.float64)
        w = torch.randn(C, 1, 3, 3, generator=g, dtype=torch.float64)
        xr = x.permute(2, 0, 1)[None].clone().requires_grad_(True)
        wr = w.clone().requires_grad_(True)
        y = torch.nn.functional.conv2d(xr, wr, padding=1, groups=C)
        y.backward(dy.permute(2, 0, 1)[None])
        dx, dw = emulate_dw2d_bwd(x, dy, w.view(C, 9).t().contiguous())
        assert torch.allclose(dx, xr.grad[0].permute(1, 2, 0), atol=1e-12), (H, W, C)
        assert torch.allclose(dw, wr.grad.view(C, 9).t(), atol=1e-12), (H, W, C)


def test_dw1d_fwd_emulation_matches_direct() -> None:
    g = torch.Generator().manual_seed(1)
    for T, ts in ((5, 1), (5, 2), (1, 1), (1, 2), (2, 2), (3, 1)):
        q, k, v = (torch.randn(T, 4, 3, generator=g, dtype=torch.float64) for _ in range(3))
        wt = torch.randn(9, 3, generator=g, dtype=torch.float64)
        z, vo, ql2, u2 = emulate_qkv_fwd(q, k, v, wt, ts)
        qv, kv = ref_dw1d(q, wt[0:3], ts), ref_dw1d(k, wt[3:6], ts)
        zr = qv * kv * torch.sigmoid(kv)
        assert torch.allclose(z, zr, atol=1e-12) and torch.allclose(vo, ref_dw1d(v, wt[6:9], ts), atol=1e-12)
        assert torch.allclose(ql2, (qv * qv).sum(-1), atol=1e-12) and torch.allclose(u2, (zr * zr).sum(-1), atol=1e-12)


def test_dw1d_qk_bwd_emulation_matches_direct_and_autograd() -> None:
    g = torch.Generator().manual_seed(2)
    for T, ts in ((6, 1), (6, 2), (1, 1), (1, 2), (2, 1), (2, 2), (3, 2)):
        S, C = 4, 3
        q, k, dz = (torch.randn(T, S, C, generator=g, dtype=torch.float64) for _ in range(3))
        wt = torch.randn(6, C, generator=g, dtype=torch.float64)
        inw = torch.randn(C, generator=g, dtype=torch.float64)
        iq, rs = torch.rand(T, S, 1, generator=g, dtype=torch.float64) + 0.1, torch.rand(T, S, 1, generator=g, dtype=torch.float64) + 0.5
        cr, dq_s = torch.randn(T, S, 1, generator=g, dtype=torch.float64), torch.randn(T, S, 1, generator=g, dtype=torch.float64)
        e = emulate_qk_bwd(q, k, wt, inw, dz, iq, rs, cr, dq_s, ts)
        r = ref_qk_bwd(q, k, wt, inw, dz, iq, rs, cr, dq_s, ts)
        for a, b in zip(e, r):
            assert torch.allclose(a, b, atol=1e-11), (T, ts)
        # autograd: with the stats frozen, dq/dk of L = sum(dz * inw * rs * (qv*iq) * silu(kv)) - sum((qv*iq)*dotq-ish)
        # is exactly the kernel's linearisation when cr = dotq = 0  (the stat terms are the norm Jacobians' rank-1 parts)
        qr, kr, wr = q.clone().requires_grad_(True), k.clone().requires_grad_(True), wt.clone().requires_grad_(True)
        inr = inw.clone().requires_grad_(True)
        qv = torch.stack([sum(_tap(qr, t + j - ts) * wr[j] for j in range(3)) for t in range(T)])
        kv = torch.stack([sum(_tap(kr, t + j - ts) * wr[3 + j] for j in range(3)) for t in range(T)])
        y = (qv * iq) * (kv * torch.sigmoid(kv)) * rs * inr
        (y * dz).sum().backward()
        z0 = torch.zeros_like(cr)
        e0 = emulate_qk_bwd(q, k, wt, inw, dz, iq, rs, z0, z0, ts)
        assert torch.allclose(e0[0], qr.grad, atol=1e-11) and torch.allclose(e0[1], kr.grad, atol=1e-11)
        assert torch.allclose(e0[2], wr.grad, atol=1e-11) and torch.allclose(e0[3], inr.grad, atol=1e-11)


def test_dw1d_v_bwd_emulation_matches_autograd() -> None:
    g = torch.Generator().manual_seed(3)
    for T, ts in ((5, 1), (5, 2), (1, 1), (1, 2), (2, 1), (2, 2)):
        vs = torch.randn(T, 4, 3, generator=g, dtype=torch.float64).requires_grad_(True)
        w3 = torch.randn(3, 3, generator=g, dtype=torch.float64).requires_grad_(True)
        dv = torch.randn(T, 4, 3, generator=g, dtype=torch.float64)
        ref_dw1d(vs, w3, ts).backward(dv)
        dvs, dw = emulate_v_bwd(vs.detach(), dv, w3.detach(), ts)
        assert torch.allclose(dvs, vs.grad, atol=1e-12) and torch.allclose(dw, w3.grad, atol=1e-12), (T, ts)


def test_eligibility_rules() -> None:
    def elig(shape, dtype=torch.bfloat16, same=True, wn=None, wd=(torch.float32, torch.float32), cc=(10, 3),
             inw_shape="C", inw_dtype=torch.float32):
        C = shape[-1]
        return M.eligible_meta(shape, dtype, same, wn or (27 * C, 9 * C, C), wd, cc,
                               (C,) if inw_shape == "C" else inw_shape, inw_dtype)

    assert elig((2, 16, 64, 64, 2048))
    assert elig((1, 1, 8, 8, 64)) and elig((1, 3, 24, 24, 192)) and elig((2, 8, 40, 40, 128))
    assert elig((2, 16, 64, 64, 2048), dtype=torch.float16) and elig((1, 1, 8, 8, 64), wd=(torch.bfloat16,) * 2)
    assert elig((1, 1, 8, 8, 64), inw_dtype=torch.float16) and elig((1, 1, 8, 8, 8192))
    assert not elig((2, 16, 64, 64, 2048), dtype=torch.float32)        # FP32 activations: upstream
    assert not elig((2, 16, 64, 64, 2048), same=False)                  # q/k/v mismatch
    assert not elig((2, 16, 64, 64, 2016))                              # C % 64
    assert not elig((1, 1, 8, 8, 8256))                                 # C > 8192
    assert not elig((2, 16, 64, 12, 2048))                              # W % 8
    assert not elig((2, 16, 5, 8, 2048))                                # S % 32
    assert not elig((2, 16, 64, 64))                                    # rank
    assert not elig((2, 16, 64, 64, 2048), wn=(5, 9 * 2048, 2048))      # weight numels
    assert not elig((2, 16, 64, 64, 2048), wd=(torch.float32, torch.bfloat16))
    assert not elig((2, 16, 64, 64, 2048), wd=(torch.float64, torch.float64))
    assert not elig((1, 1, 8, 8, 64), inw_shape=(8, 8))                 # in_norm_w must be (C,)
    assert not elig((1, 1, 8, 8, 64), inw_dtype=torch.complex64)
    assert not elig((2, 16, 64, 64, 2048), cc=(10, 0)) and not elig((2, 16, 64, 64, 2048), cc=(12, 0))
    assert not elig((1, 1, 1024, 1024, 2048))                           # S * C >= 2^31
    assert not elig((0, 1, 8, 8, 64))
    assert not elig((1, 2, 1024, 1024, 64))                             # S // 16 = 65536 > grid.y max
    assert not elig((1, 21846, 1, 32, 64))                              # 3 * B * T > 65535
    assert elig((1, 21845, 1, 32, 64))
    assert not elig((1, 8193, 512, 512, 64))                            # B * T * S >= 2^31
    # CPU tensors are never eligible (metadata-only gate)
    x = torch.zeros(1, 1, 8, 8, 64, dtype=torch.bfloat16)
    assert not M.eligible(x, x, x, torch.zeros(27 * 64), torch.zeros(9 * 64), torch.zeros(64))


def test_launchers_reject_unaudited_operands() -> None:
    x = torch.zeros(1, 2, 32, 64, dtype=torch.bfloat16)
    for fn, args in ((M.dw1d_v_bwd, (x, x, torch.zeros(3, 64), 1)),
                     (M.dw1d_qkv_fwd, (x, x, x, torch.zeros(3, 3, 64), 1)),
                     (M.dw2d_bwd_fused, (x.view(1, 2, 4, 8, 64),) * 6 + (torch.zeros(3, 9, 64),))):
        try:
            fn(*args)
        except ValueError as e:
            assert "precondition" in str(e)
        else:
            raise AssertionError(f"{fn.__name__} accepted CPU operands")
    for bad in (lambda: M._require(False, "x"), lambda: M._check_grid(65536), lambda: M._check_grid(0)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("guard did not raise")


def test_aligned_rejects_lazy_and_unmaterialised_operands() -> None:
    x = torch.randn(4, 8)
    assert M._aligned(x) == (x.data_ptr() % 16 == 0)
    xa = torch.empty(64)                                                 # fresh allocations are >= 16 B aligned
    assert M._aligned(xa)
    assert not M._aligned(xa[1:])                                        # 4-byte offset view
    assert not M._aligned(xa.view(8, 8).t())                             # non-contiguous
    assert not M._aligned(torch._efficientzerotensor((4, 8)))            # data_ptr() == 0 ZeroTensor
    assert not M._aligned(torch._neg_view(xa))                           # lazy negation
    assert not M._aligned(torch.empty(0))                                # null storage
    z = torch.randn(8, dtype=torch.complex64)
    assert not M._aligned(z.conj())                                      # lazy conjugation
    assert not M._aligned(xa, torch._efficientzerotensor((4,)))          # any bad operand -> upstream body


def test_materialize_resolves_lazy_layouts_without_copying_good_operands() -> None:
    xa = torch.randn(64)
    assert M._materialize(xa) is xa                                     # production operands: no copy
    m = M._materialize(xa[1:33])                                         # contiguous but 4-byte offset
    assert m.data_ptr() % 16 == 0 and torch.equal(m, xa[1:33])
    t = xa.view(8, 8).t()
    assert M._aligned(M._materialize(t)) and torch.equal(M._materialize(t), t)
    zt = torch._efficientzerotensor((4, 8))
    mz = M._materialize(zt)
    assert not mz._is_zerotensor() and mz.data_ptr() != 0 and float(mz.abs().sum()) == 0.0
    nv = torch._neg_view(xa)
    mn = M._materialize(nv)
    assert not mn.is_neg() and torch.equal(mn, -xa)
    ex = torch.randn(1, 4).expand(3, 4)                                  # stride-0 grads (opcheck / autograd)
    me = M._materialize(ex)
    assert M._aligned(me) and torch.equal(me, ex)


class _FakeHaf:
    pass


def _with_fake_haf(fn):
    fake = _FakeHaf()
    fake._impl_pre_fft_btchw_saved_fwd = lambda *a: ("orig_fwd", a)
    fake._impl_pre_fft_btchw_saved_bwd = lambda *a: ("orig_bwd", a)
    saved = M._haf
    M._haf = lambda: fake
    try:
        fn(fake)
    finally:
        while M._STATE["refs"] > 0:
            M.unpatch_g26_hyena_prefft()
        M._STATE["shims"].clear()
        M._haf = saved


def test_patcher_refcount_buried_and_handles() -> None:
    def body(fake):
        of, ob = fake._impl_pre_fft_btchw_saved_fwd, fake._impl_pre_fft_btchw_saved_bwd
        r = M.patch_g26_hyena_prefft()
        assert r["refs"] == 1 and isinstance(fake._impl_pre_fft_btchw_saved_fwd, M._G26ImplShim)
        assert M.patch_g26_hyena_prefft()["refs"] == 2
        assert M.unpatch_g26_hyena_prefft()["refs"] == 1
        assert isinstance(fake._impl_pre_fft_btchw_saved_bwd, M._G26ImplShim)
        assert M.unpatch_g26_hyena_prefft() == {"refs": 0, "restored": 2, "buried": 0}
        assert fake._impl_pre_fft_btchw_saved_fwd is of and fake._impl_pre_fft_btchw_saved_bwd is ob
        assert M.unpatch_g26_hyena_prefft()["refs"] == 0                 # idempotent at 0
        # buried: a foreign wrapper installed on top of our shim
        M.patch_g26_hyena_prefft()
        ours = fake._impl_pre_fft_btchw_saved_bwd
        foreign = lambda *a: ("foreign", ours(*a))                          # noqa: E731
        fake._impl_pre_fft_btchw_saved_bwd = foreign
        rep = M.unpatch_g26_hyena_prefft()
        assert rep["buried"] == 1 and rep["restored"] == 1 and not ours.active
        assert fake._impl_pre_fft_btchw_saved_bwd(1)[1] == ("orig_bwd", (1,))    # inactive shim passes through
        M.patch_g26_hyena_prefft()                                          # re-activates in place, no re-wrap
        assert ours.active and fake._impl_pre_fft_btchw_saved_bwd is foreign and M._STATE["shims"]["bwd"] is ours
        assert isinstance(fake._impl_pre_fft_btchw_saved_fwd, M._G26ImplShim)
        M.unpatch_g26_hyena_prefft()
        fake._impl_pre_fft_btchw_saved_bwd = ours                           # foreign wrapper removed: ours (inactive)
        M.patch_g26_hyena_prefft()
        assert ours.active and fake._impl_pre_fft_btchw_saved_bwd is ours
        assert M.unpatch_g26_hyena_prefft()["restored"] == 2 and fake._impl_pre_fft_btchw_saved_bwd is ob
        # handles: single release, epoch-stamped, copies inert
        h1 = M.install_g26b()
        h2 = M.install_g26b()
        hc, hd = copy.copy(h1), copy.deepcopy(h2)
        assert hc.uninstall() == 2 and hd.uninstall() == 2
        assert h1.uninstall() == 1 and h1.uninstall() == 1
        with M.install_g26b() as h3:
            assert M._STATE["refs"] == 2
        assert h3.uninstall() == 1
        assert h2.uninstall() == 0
        h_old = M.install_g26b()
        M.unpatch_g26_hyena_prefft()                                        # force-release: epoch bump
        M.install_g26b()
        assert h_old.uninstall() == 1                                       # stale epoch -> inert
        M.unpatch_g26_hyena_prefft()
        # nested installs must agree on parts (no silent partial install)
        hf = M.install_g26b(parts=("fwd",))
        assert isinstance(fake._impl_pre_fft_btchw_saved_fwd, M._G26ImplShim) and fake._impl_pre_fft_btchw_saved_bwd is ob
        try:
            M.install_g26b(parts=("fwd", "bwd"))
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched nested parts accepted")
        assert M._STATE["refs"] == 1 and hf.uninstall() == 0 and fake._impl_pre_fft_btchw_saved_fwd is of
        for bad in (("xyz",), (), "bwdx"):
            try:
                M.patch_g26_hyena_prefft(parts=bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"bad parts {bad!r} accepted")
        assert M._STATE["refs"] == 0
        # buried shim whose foreign wrapper is replaced by an UNRELATED callable: re-patch wraps the new callable
        M.patch_g26_hyena_prefft()
        old = fake._impl_pre_fft_btchw_saved_bwd
        fake._impl_pre_fft_btchw_saved_bwd = lambda *a: ("foreign2", old(*a))
        assert M.unpatch_g26_hyena_prefft()["buried"] == 1 and not old.active
        unrelated = lambda *a: ("unrelated", a)                             # noqa: E731
        fake._impl_pre_fft_btchw_saved_bwd = unrelated
        M.patch_g26_hyena_prefft()
        cur = fake._impl_pre_fft_btchw_saved_bwd
        assert isinstance(cur, M._G26ImplShim) and cur is not old and cur.orig is unrelated and cur.active
        assert not old.active
        assert M.unpatch_g26_hyena_prefft()["restored"] == 2 and fake._impl_pre_fft_btchw_saved_bwd is unrelated
        fake._impl_pre_fft_btchw_saved_bwd = ob
        # atomic install: a failure while installing the 2nd part rolls the 1st back (refs stays 0)
        saved_new = M._IMPLS["bwd"]

        class Boom(Exception):
            pass

        class _Bad:
            def __call__(self, *a):
                return a

        orig_setattr = type(fake).__setattr__

        def failing_setattr(obj, name, val):
            if name == "_impl_pre_fft_btchw_saved_bwd" and isinstance(val, M._G26ImplShim):
                raise Boom()
            orig_setattr(obj, name, val)

        type(fake).__setattr__ = failing_setattr
        try:
            M.patch_g26_hyena_prefft()
        except Boom:
            pass
        else:
            raise AssertionError("expected failure")
        finally:
            type(fake).__setattr__ = orig_setattr
        assert M._STATE["refs"] == 0 and fake._impl_pre_fft_btchw_saved_fwd is of and fake._impl_pre_fft_btchw_saved_bwd is ob
        assert all(not sh.active for sh in M._STATE["shims"].values())
        assert M._IMPLS["bwd"] is saved_new
        # missing attribute -> preflight error, nothing changed
        del fake._impl_pre_fft_btchw_saved_bwd
        try:
            M.patch_g26_hyena_prefft()
        except AttributeError:
            pass
        else:
            raise AssertionError("expected AttributeError")
        assert M._STATE["refs"] == 0 and fake._impl_pre_fft_btchw_saved_fwd is of
        fake._impl_pre_fft_btchw_saved_bwd = ob

    _with_fake_haf(body)


def test_shim_dispatch_and_copy_identity() -> None:
    calls = []
    sh = M._G26ImplShim("bwd", lambda *a, **k: ("orig", a, k), lambda orig, *a: (calls.append(a), "new")[1])
    assert sh(1, 2) == "new" and calls == [(1, 2)]
    assert sh(1, x=2) == ("orig", (1,), {"x": 2})                    # kwargs are forwarded (to the original body)
    sh.active = False
    assert sh(3) == ("orig", (3,), {})
    assert copy.copy(sh) is sh and copy.deepcopy(sh) is sh


def test_no_forbidden_deps_or_paths() -> None:
    src = (_LAB / "g26_1024_hyena_prefft_bwd_sm103.py").read_text()
    for bad in ("subquadratic_ops_torch", "nvsubquadratic", "quack", "warp-lang", "import warp", "tvm_ffi", ".gemini", "sam2", "sam3"):
        assert bad not in src.lower(), bad
    assert "atomic_" not in src and "sys.path" not in src


# =============================================================================
# GPU modes
# =============================================================================

def _haf():
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as haf

    return haf


def _mk_op_inputs(B, T, H, W, C, dtype, seed, xs=1.0, gscale=1e-2, zero_grads=False, wdt=torch.float32, inwdt=torch.float32):
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(seed)
    q, k, v = ((torch.randn(B, T, H, W, C, device=dev, generator=g) * xs).to(dtype) for _ in range(3))
    w2 = (torch.randn(3 * C, 1, 3, 3, device=dev, generator=g) * 0.25).to(wdt)
    wt = (torch.randn(3 * C, 1, 3, device=dev, generator=g) * 0.5).to(wdt)
    inw = (1.0 + 0.1 * torch.randn(C, device=dev, generator=g)).to(inwdt)
    dz = (torch.randn(B, T, C, H, W, device=dev, generator=g) * gscale).to(dtype)
    dv = (torch.randn(B, T, H, W, C, device=dev, generator=g) * gscale).to(dtype)
    if zero_grads:
        dz.zero_()
        dv.zero_()
    return q, k, v, w2, wt, inw, dz, dv


def _run_op(inp, causal, eps=1e-6):
    haf = _haf()
    q, k, v, w2, wt, inw, dz, dv = inp
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, w2, wt, inw)]
    out = haf._g1_pre_fft_btchw_saved_fwd_op(*leaves, eps, causal, True)
    torch.autograd.backward([out[0], out[1]], [dz, dv])
    fwd = {"z": out[0].detach(), "v": out[1].detach(), "inv_ql2": out[2].detach(), "rstd": out[3].detach()}
    grads = {n: t.grad.detach() for n, t in zip(("dq", "dk", "dv", "dw2d", "dwt", "dinw"), leaves)}
    return fwd, grads


def _g12():
    from gb300_speedup_lab.walnut_h4k4_lab import g12_hyena_prefft_gluon_sm103 as G12

    return G12


PARITY_SHAPES = [
    (2, 16, 64, 64, 2048),      # production 1024:16
    (1, 4, 24, 24, 128),        # 384^2-like val grid, non-div16 H/W
    (1, 3, 40, 40, 192),        # 640^2-like grid, odd T, n_c = 3
    (1, 1, 8, 8, 64),           # T = 1, single W block, single C block
    (1, 2, 16, 8, 64),          # T = 2, non-square
    (2, 5, 8, 32, 256),         # wide W
]


def parity(a: Any) -> dict[str, Any]:
    """G26 vs production upstream (G12 qk bwd on) and pure upstream; accuracy criterion vs an FP32 run of the same
    upstream op on the same (16-bit-representable) inputs: rel_err(G26) <= 1.5 * rel_err(upstream) + 2e-6 for every
    fwd output and grad; v_blh and dv bitwise vs upstream (identical FMA chains); exact zeros for zero dz/dv."""
    res: dict[str, Any] = {"cases": []}
    G12 = _g12()
    worst = {"fwd_rel_vs_up": 0.0, "grad_rel_vs_up": 0.0, "max_err_ratio_vs_ref32": 0.0}
    for shp in PARITY_SHAPES:
        for causal in (False, True):
            for dtype in ((torch.bfloat16, torch.float16) if shp[-1] <= 256 else (torch.bfloat16,)):
                for mag, zero in (((1.0, 1e-2), False), ((30.0, 1e-5), False), ((1.0, 1e-2), True)):
                    if shp[0] == 2 and shp[1] == 16 and (mag[0] != 1.0 or zero):
                        continue                                   # production shape: nominal magnitudes only (time)
                    inp = _mk_op_inputs(*shp, dtype, seed=sum(shp) + int(causal), xs=mag[0], gscale=mag[1], zero_grads=zero)
                    G12.patch_walnut_h4k4_g12_hyena_prefft()
                    try:
                        f_up, g_up = _run_op(inp, causal)          # production upstream (G12 qk bwd on)
                    finally:
                        G12.unpatch_walnut_h4k4_g12_hyena_prefft()
                    f_pu, g_pu = _run_op(inp, causal)              # pure upstream (nvsubq triton qk bwd)
                    inp32 = tuple(t.float() for t in inp)
                    f_32, g_32 = _run_op(inp32, causal)            # FP32 reference (same upstream op, FP32 path)
                    M.reset_g26_stats()
                    with M.install_g26b():
                        f_26, g_26 = _run_op(inp, causal)
                    st = dict(M.G26_STATS)
                    c: dict[str, Any] = {"shape": shp, "causal": causal, "dtype": str(dtype), "xs": mag[0], "gscale": mag[1],
                                         "zero_grads": zero, "g26_stats": st}
                    c["v_bitwise_vs_up"] = bool(torch.equal(f_26["v"], f_up["v"]))
                    c["dv_bitwise_vs_up"] = bool(torch.equal(g_26["dv"], g_up["dv"]))
                    c["grad_bitwise_vs_up"] = {n: bool(torch.equal(g_26[n], g_up[n])) for n in g_up}
                    c["fwd_rel_vs_up"] = {n: _rel(f_26[n], f_up[n])["rel_l2"] for n in f_up}
                    c["grad_rel_vs_up"] = {n: _rel(g_26[n], g_up[n])["rel_l2"] for n in g_up}
                    c["grad_rel_up_vs_pure_upstream"] = {n: _rel(g_up[n], g_pu[n])["rel_l2"] for n in g_up}
                    allk = list(f_up) + list(g_up)
                    get = lambda d, n: d[0][n] if n in d[0] else d[1][n]          # noqa: E731
                    e26 = {n: _rel(get((f_26, g_26), n), get((f_32, g_32), n))["rel_l2"] for n in allk}
                    eup = {n: _rel(get((f_up, g_up), n), get((f_32, g_32), n))["rel_l2"] for n in allk}
                    c["err_vs_ref32"] = {"g26": e26, "upstream": eup}
                    c["no_worse_than_upstream"] = all(e26[n] <= 1.5 * eup[n] + 2e-6 for n in allk)
                    c["finite"] = all(bool(torch.isfinite(t).all()) for t in list(g_26.values()) + list(f_26.values()))
                    tsk = "2" if causal else "1"
                    c["g26_used"] = st.get("fwd_ts" + tsk, 0) == 1 and st.get("bwd_ts" + tsk, 0) == 1
                    if zero:
                        c["zero_grads_exact_zero"] = all(float(g_26[n].abs().max()) == 0.0 for n in g_26)
                    else:
                        worst["fwd_rel_vs_up"] = max(worst["fwd_rel_vs_up"], max(c["fwd_rel_vs_up"].values()))
                        worst["grad_rel_vs_up"] = max(worst["grad_rel_vs_up"], max(c["grad_rel_vs_up"].values()))
                        worst["max_err_ratio_vs_ref32"] = max(worst["max_err_ratio_vs_ref32"],
                                                              *((e26[n] - 2e-6) / max(eup[n], 1e-30) for n in allk))
                    c["pass"] = bool(c["finite"] and c["g26_used"] and c["no_worse_than_upstream"] and c["v_bitwise_vs_up"]
                                     and c["dv_bitwise_vs_up"] and c.get("zero_grads_exact_zero", True))
                    res["cases"].append(c)
                    print("[g26] parity", shp, causal, dtype, mag, zero, "pass", c["pass"],
                          json.dumps({"rel_vs_up": {n: float("%.2e" % v) for n, v in {**c["fwd_rel_vs_up"], **c["grad_rel_vs_up"]}.items()},
                                      "err32_g26": {n: float("%.2e" % v) for n, v in e26.items()},
                                      "err32_up": {n: float("%.2e" % v) for n, v in eup.items()}}), flush=True)
    # layout invariance: odd operand layouts (non-contiguous q/k/v views, stride-0 expanded dz, transposed dv) take the
    # G26 path (materialised inside the op body) and give results bitwise equal to the contiguous run
    lay = []
    for causal in (False, True):
        shp = (1, 3, 16, 16, 128)
        inp = _mk_op_inputs(*shp, torch.bfloat16, seed=11)
        q, k, v, w2, wt, inw, dz, dv = inp
        M.reset_g26_stats()
        with M.install_g26b():
            f_c, g_c = _run_op(inp, causal)
            st_c = dict(M.G26_STATS)
            M.reset_g26_stats()
            qn = q.transpose(2, 3).contiguous().transpose(2, 3)                        # non-contiguous view, same values
            dze = dz[:, :, :, :1, :1].expand_as(dz)                                     # stride-0 grad
            dvt = dv.transpose(1, 2).contiguous().transpose(1, 2)
            inp_c2 = (q, k, v, w2, wt, inw, dze.contiguous(), dvt.contiguous())
            f_r, g_r = _run_op(inp_c2, causal)                                          # contiguous reference
            M.reset_g26_stats()
            f_l, g_l = _run_op((qn, k, v, w2, wt, inw, dze, dvt), causal)
            st_l = dict(M.G26_STATS)
        lay.append({"causal": causal, "contig_stats": st_c, "layout_stats": st_l,
                    "bitwise_vs_contiguous": all(torch.equal(f_l[n], f_r[n]) for n in f_r) and all(torch.equal(g_l[n], g_r[n]) for n in g_r)})
    res["layout_invariance"] = lay
    # ineligible shapes fall back to the upstream body (bitwise-identical results)
    fb = []
    for shp in ((1, 2, 8, 12, 64), (1, 2, 8, 8, 96)):
        inp = _mk_op_inputs(*shp, torch.bfloat16, seed=5)
        f_pu, g_pu = _run_op(inp, False)
        M.reset_g26_stats()
        with M.install_g26b():
            f_26, g_26 = _run_op(inp, False)
        fb.append({"shape": shp, "stats": dict(M.G26_STATS), "bitwise": all(torch.equal(g_26[n], g_pu[n]) for n in g_pu)
                   and all(torch.equal(f_26[n], f_pu[n]) for n in f_pu)})
    res["fallbacks"] = fb
    res["worst"] = worst
    res["n_cases"] = len(res["cases"])
    res["pass"] = (all(c["pass"] for c in res["cases"])
                   and all(x["bitwise_vs_contiguous"] and x["layout_stats"].get("bwd_fallback", 0) == 0
                           and x["layout_stats"].get("fwd_fallback", 0) == 0 for x in lay)
                   and all(f["bitwise"] and f["stats"].get("fwd_fallback") == 1 and f["stats"].get("bwd_fallback") == 1 for f in fb))
    print("[g26] parity worst", json.dumps(worst), "layout", json.dumps(lay), "fallbacks", json.dumps(fb), "pass", res["pass"], flush=True)
    assert res["pass"], "parity failed"
    return res


def _bench(fn, n: int = 10, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def micro(a: Any) -> dict[str, Any]:
    haf = _haf()
    G12 = _g12()
    res: dict[str, Any] = {}
    for causal in (False, True):
        inp = _mk_op_inputs(2, 16, 64, 64, 2048, torch.bfloat16, seed=0)
        q, k, v, w2, wt, inw, dz, dv = inp
        ts = 2 if causal else 1

        def fwd():
            return haf._g1_pre_fft_btchw_saved_fwd_op(q, k, v, w2, wt, inw, 1e-6, causal, True)

        def bwd(saved):
            z, _vb, iq, rs, qs, ks, vs = saved
            return haf._g1_pre_fft_btchw_saved_bwd_op(q, k, v, w2, wt, inw, z, iq, rs, qs, ks, vs, True, dz, dv, 1e-6, causal)

        G12.patch_walnut_h4k4_g12_hyena_prefft()
        try:
            s_up = fwd()
            r = {"up_fwd": _bench(fwd), "up_bwd": _bench(lambda: bwd(s_up))}
        finally:
            G12.unpatch_walnut_h4k4_g12_hyena_prefft()
        with M.install_g26b():
            s_26 = fwd()
            r.update({"g26_fwd": _bench(fwd), "g26_bwd": _bench(lambda: bwd(s_26))})
        B, T, H, W, C = q.shape
        S = H * W
        qs, ks, vs = (t.view(B, T, S, C) for t in s_26[4:7])
        wt33 = M._wt_3_3_c(wt, C)
        iq, rs = s_26[2].view(B, T * S), s_26[3].view(B, T * S)
        r["k_qkv_fwd"] = _bench(lambda: M.dw1d_qkv_fwd(qs, ks, vs, wt33, ts))
        r["k_qk_bwd"] = _bench(lambda: M.dw1d_qk_bwd(qs, ks, wt33, inw, dz.view(B, T, C, S), iq, rs, iq, rs, ts))
        r["k_v_bwd"] = _bench(lambda: M.dw1d_v_bwd(vs, dv.view(B, T, S, C), wt33[2], ts))
        r["k_dw2d_bwd"] = _bench(lambda: M.dw2d_bwd_fused(q, k, v, *(t.view(B, T, H, W, C) for t in (qs, ks, vs)), M._w2d_3_9_c(w2, C)))
        r = {kk: round(vv, 4) for kk, vv in r.items()}
        r["saved_ms_per_call"] = round(r["up_fwd"] + r["up_bwd"] - r["g26_fwd"] - r["g26_bwd"], 4)
        res[f"ts{ts}"] = r
        print("[g26] micro", ts, json.dumps(r), flush=True)
    res["kernel_meta"] = {nm: {"n_regs": ck.n_regs, "n_spills": ck.n_spills, "shared": ck.metadata.shared}
                          for nm, ck in M.LAST_COMPILED.items()}
    res["cfg"] = {"DW2D": M.DW2D_CFG, "QKV_FWD": M.QKV_FWD_CFG, "QK_BWD": M.QK_BWD_CFG, "V_BWD": M.V_BWD_CFG}
    return res


def _build_stacked_trainer(a: Any, *, ga: int, ema: bool = True, compile_regions: bool = True):
    """Trainer23 on the full_g25 stack: G23-B + G24-A1 (G25-A v2) + G24-A2 + G25-B1 + G25-B2."""
    from gb300_speedup_lab.walnut_h4k4_lab import g23_1024_hotspot_fusions_sm103 as G23
    from gb300_speedup_lab.walnut_h4k4_lab import g24_1024_gmoe_decoder_opt_sm103 as G24A2
    from gb300_speedup_lab.walnut_h4k4_lab import g24_hyena64_tc_fft_sm103 as G24A1
    from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_anchorcv_mfbank_sm103 as G25B2
    from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as G25B1

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    G24A1.patch_g24_hyena64_tc_fft()
    handles: dict[str, Any] = {"g25b2": G25B2.install_g25b2()}

    def _pre_ddp(model: torch.nn.Module) -> dict[str, Any]:
        rep_23b = G23.install_g23b(model, img=a.img, T=a.T)
        handles["g24a2"] = G24A2.patch_gmoe_fused_sigmoid_router(model)
        handles["g25b1"] = G25B1.install_g25b1(model)
        return {"g23b": rep_23b, "g24a2": handles["g24a2"].report}

    def _cleanup() -> None:
        for kk in ("g25b1", "g24a2", "g25b2"):
            if kk in handles:
                handles.pop(kk).uninstall()
        G24A1.unpatch_g24_hyena64_tc_fft()

    try:
        cfg = G23.G23Cfg(img=a.img, T=a.T, mbs=a.mbs, ga=ga, precision=a.precision, compile_regions=compile_regions, ema=ema)
        tr = G23.Trainer23(cfg, dev, pre_ddp_hook=_pre_ddp)
    except BaseException:
        _cleanup()
        raise
    return tr, G23, _cleanup


def mixer(a: Any) -> dict[str, Any]:
    """Real Hyena mixers at 1024:16 (captured inputs, real weights, full_g25 stack): fwd/bwd ms + y/dx/dW."""
    tr, G23, cleanup = _build_stacked_trainer(a, ga=1, ema=False, compile_regions=False)
    sys.path.insert(0, str(_HERE))
    import test_g23_1024_hotspot_fusions_sm103 as T23  # noqa: E402

    res: dict[str, Any] = {}
    try:
        dev = tr.dev
        for li, blk in enumerate(tr.model.blocks):
            mix = blk.mixer
            if "Hyena" not in type(getattr(mix, "_orig_mod", mix)).__name__:
                continue
            args, kwargs = T23._capture_call(tr, mix, 50 + li)
            outs = {}
            G12 = _g12()
            for mode in ("full_g25", "g26", "pure_upstream_floor"):
                h = M.install_g26b() if mode == "g26" else None
                g12_shim = G12._STATE["shims"].get("dw1d_qk_bwd")
                g12_was = bool(g12_shim is not None and g12_shim.active)
                if mode == "pure_upstream_floor" and g12_shim is not None:
                    g12_shim.active = False                # floor: the other legit upstream qk-bwd implementation
                M.reset_g26_stats()
                try:
                    def run():
                        x = args[0].detach().clone().requires_grad_(True)
                        mix.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            y = mix(x, *args[1:], **kwargs)
                        return x, (y[0] if isinstance(y, tuple) else y)

                    x, y = run()
                    gw = torch.randn(y.shape, device=dev, dtype=torch.float32, generator=torch.Generator(device=dev).manual_seed(9))
                    (y.float() * gw).sum().backward()
                    outs[mode] = {"y": y.detach().float(), "dx": x.grad.detach().float(),
                                  "dW": {n: p.grad.detach().float().clone() for n, p in mix.named_parameters() if p.grad is not None},
                                  "stats": dict(M.G26_STATS)}
                    for _ in range(2):
                        x, y = run()
                        (y.float() * gw).sum().backward()
                    torch.cuda.synchronize()
                    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                    fw = bw = 0.0
                    for _ in range(5):
                        ev[0].record(); x, y = run(); ev[1].record(); (y.float() * gw).sum().backward(); ev[2].record()
                        torch.cuda.synchronize()
                        fw += ev[0].elapsed_time(ev[1]); bw += ev[1].elapsed_time(ev[2])
                    outs[mode]["ms"] = [round(fw / 5, 3), round(bw / 5, 3)]
                finally:
                    if h is not None:
                        h.uninstall()
                    if g12_shim is not None:
                        g12_shim.active = g12_was
                outs[mode]["g12_active_in_stack"] = g12_was
            a_, b_, f_ = outs["g26"], outs["full_g25"], outs["pure_upstream_floor"]
            dw = {n: _rel(a_["dW"][n], b_["dW"][n]) for n in b_["dW"] if n in a_["dW"]}
            r = {"full_g25_ms": b_["ms"], "g26_ms": a_["ms"], "g26_stats_first_call": a_["stats"], "base_stats": b_["stats"],
                 "y": _rel(a_["y"], b_["y"]), "dx": _rel(a_["dx"], b_["dx"]),
                 "dW_worst_rel_l2": max(v["rel_l2"] for v in dw.values()), "dW_min_cos": min(v["cos"] for v in dw.values()),
                 "dW_worst_name": max(dw, key=lambda n: dw[n]["rel_l2"]), "g12_active_in_stack": b_["g12_active_in_stack"]}
            dwf = {n: _rel(f_["dW"][n], b_["dW"][n]) for n in b_["dW"] if n in f_["dW"]}
            r["floor_pure_upstream_vs_full_g25"] = {"y": _rel(f_["y"], b_["y"]), "dx": _rel(f_["dx"], b_["dx"]),
                                                    "dW_worst_rel_l2": max(v["rel_l2"] for v in dwf.values()),
                                                    "dW_min_cos": min(v["cos"] for v in dwf.values())}
            res[f"blk{li}"] = r
            print("[g26] mixer", f"blk{li}", json.dumps(r), flush=True)
    finally:
        cleanup()
    return res


def ab(a: Any) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    tr, _G23, cleanup = _build_stacked_trainer(a, ga=a.ga)
    try:
        for i in range(int(a.warmup)):
            tr.step(100 + i)
        graphs_post_warmup = int(counters["stats"].get("unique_graphs", 0))
        times: dict[str, list[float]] = {"A0": [], "A1": []}
        parts: dict[str, list[dict[str, float]]] = {"A0": [], "A1": []}
        calls: dict[str, dict[str, int]] = {"A0": {}, "A1": {}}
        seed = 1000
        for r_idx in range(int(a.rounds)):
            for arm in ("A0", "A1"):
                h = M.install_g26b() if arm == "A1" else None
                try:
                    tr.step(seed)                       # transition step (Triton warm on round 0; 0 Dynamo recompiles)
                    seed += 1
                    M.reset_g26_stats()
                    for _ in range(int(a.steps)):
                        s = tr.step(seed)
                        seed += 1
                        times[arm].append(s["total_ms"])
                        parts[arm].append({k: s[k] for k in ("fwd_ms", "bwd_ms", "opt_ms")})
                    for kk, vv in M.G26_STATS.items():
                        calls[arm][kk] = calls[arm].get(kk, 0) + vv
                finally:
                    if h is not None:
                        h.uninstall()
                print("[g26] ab", r_idx, arm, [round(x, 2) for x in times[arm][-int(a.steps):]], flush=True)
        graphs_post_ab = int(counters["stats"].get("unique_graphs", 0))
    finally:
        cleanup()
    med = statistics.median
    out: dict[str, Any] = {
        "cfg": vars(a), "baseline_stack": "full_g25 = G23-B + G24-A1 (G25-A v2) + G24-A2 + G25-B1 + G25-B2",
        "median_total_ms": {k: round(med(v), 2) for k, v in times.items()},
        "median_parts_ms": {k: {p: round(med([x[p] for x in v]), 2) for p in ("fwd_ms", "bwd_ms", "opt_ms")} for k, v in parts.items()},
        "all_total_ms": {k: [round(x, 2) for x in v] for k, v in times.items()}, "g26_calls": calls,
        "recompiles_during_ab": graphs_post_ab - graphs_post_warmup,
        "ranges_overlap": max(min(times["A0"]), min(times["A1"])) <= min(max(times["A0"]), max(times["A1"])),
    }
    m0, m1 = out["median_total_ms"]["A0"], out["median_total_ms"]["A1"]
    out["saved_ms_per_step"] = round(m0 - m1, 2)
    out["speedup_vs_A0_pct"] = round(100.0 * (m0 - m1) / m0, 2)
    print("[g26] ab result", json.dumps({k: out[k] for k in ("median_total_ms", "saved_ms_per_step", "speedup_vs_A0_pct",
                                                            "recompiles_during_ab", "g26_calls", "ranges_overlap")}), flush=True)
    assert out["recompiles_during_ab"] == 0
    assert not calls["A0"], calls["A0"]
    assert calls["A1"].get("fwd_fallback", 0) == 0 and calls["A1"].get("bwd_fallback", 0) == 0
    assert sum(v for kk, v in calls["A1"].items() if kk.startswith("bwd_ts")) > 0
    return out


def gate(a: Any) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    M.reset_g26_stats()
    with M.install_g26b():
        tr, _G23, cleanup = _build_stacked_trainer(a, ga=1)
        try:
            losses, ms = [], []
            graphs_after_warmup = 0
            for i in range(max(int(a.steps), 4)):
                if i == 2:
                    graphs_after_warmup = int(counters["stats"].get("unique_graphs", 0))
                s = tr.step(2000 + i)
                losses.append(s["loss"])
                ms.append(round(s["total_ms"], 2))
            graphs_final = int(counters["stats"].get("unique_graphs", 0))
            r: dict[str, Any] = {"ddp_static_graph": bool(tr.static_graph), "graph_breaks": int(sum(counters["graph_break"].values())),
                                 "unique_graphs_after_warmup": graphs_after_warmup, "unique_graphs_final": graphs_final,
                                 "recompiles_steady_state": graphs_final - graphs_after_warmup, "losses": losses, "step_ms": ms,
                                 "losses_finite": all(all(math.isfinite(v) for v in l) for l in losses), "g26_stats": dict(M.G26_STATS)}
        finally:
            cleanup()
        # the custom op with the G26 body under fullgraph compile (fwd + autograd bwd), warm then steady (0 recompiles)
        haf = _haf()
        inp = _mk_op_inputs(1, 4, 16, 16, 128, torch.bfloat16, seed=3)
        q, k, v, w2, wt, inw, dz, dv = inp
        torch._dynamo.reset()
        counters.clear()

        def f(qq, kk, vv, ww2, wwt, iw):
            o = haf._g1_pre_fft_btchw_saved_fwd_op(qq, kk, vv, ww2, wwt, iw, 1e-6, False, True)
            return (o[0].float() * dz.float()).sum() + (o[1].float() * dv.float()).sum()

        fc = torch.compile(f, fullgraph=True)

        def leaves():
            return [t.detach().clone().requires_grad_(True) for t in (q, k, v, w2, wt, inw)]

        l1 = leaves(); fc(*l1).backward()
        fc(*leaves()).backward()
        g_warm = int(counters["stats"].get("unique_graphs", 0))
        fc(*leaves()).backward()
        fc(*leaves()).backward()
        g_final = int(counters["stats"].get("unique_graphs", 0))
        le = leaves(); f(*le).backward()
        r["op_fullgraph"] = {"graph_breaks": int(sum(counters["graph_break"].values())), "unique_graphs_warm": g_warm,
                             "unique_graphs_final": g_final, "recompiles_steady": g_final - g_warm,
                             "grad_vs_eager_rel_l2": max(_rel(x.grad, y.grad)["rel_l2"] for x, y in zip(l1, le))}
        r["opcheck"] = _opcheck_g26(haf, inp)
    # positive control: the unique_graphs counter does register a genuine recompile (new static shape)
    torch._dynamo.reset()
    counters.clear()
    pc = torch.compile(lambda x: (x * 2).sum(), dynamic=False)
    pc(torch.randn(8, device="cuda")); g0 = int(counters["stats"].get("unique_graphs", 0))
    pc(torch.randn(8, device="cuda")); g1 = int(counters["stats"].get("unique_graphs", 0))
    pc(torch.randn(9, device="cuda")); g2 = int(counters["stats"].get("unique_graphs", 0))
    r["positive_control"] = {"same_shape_delta": g1 - g0, "new_shape_delta": g2 - g1}
    torch._dynamo.reset()
    st = r["g26_stats"]
    r["pass"] = bool(r["ddp_static_graph"] and r["graph_breaks"] == 0 and r["recompiles_steady_state"] == 0 and r["losses_finite"]
                     and sum(v for kk, v in st.items() if kk.startswith("fwd_ts")) > 0
                     and sum(v for kk, v in st.items() if kk.startswith("bwd_ts")) > 0
                     and st.get("fwd_fallback", 0) == 0 and st.get("bwd_fallback", 0) == 0
                     and r["op_fullgraph"]["graph_breaks"] == 0 and r["op_fullgraph"]["recompiles_steady"] == 0
                     and r["op_fullgraph"]["grad_vs_eager_rel_l2"] < 1e-6 and r["opcheck"]["pass"]
                     and r["positive_control"]["same_shape_delta"] == 0 and r["positive_control"]["new_shape_delta"] >= 1)
    print("[g26] gate", json.dumps(r), flush=True)
    assert r["pass"], r
    return r


def _opcheck_g26(haf, inp) -> dict[str, Any]:
    """Custom-op contract with the G26 bodies active (eligible shape, both save_qkv_spatial modes): torch.library.opcheck
    (schema incl. output aliasing, fake-tensor, autograd registration, AOT dispatch) on the fwd op and the bwd op,
    plus explicit distinct-storage checks of the empty saved outputs."""
    from torch.library import opcheck

    q, k, v, w2, wt, inw, dz, dv = inp
    out: dict[str, Any] = {}
    utils = ("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic")
    for save in (True, False):
        M.reset_g26_stats()
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, w2, wt, inw)]
        try:
            res = opcheck(haf._g1_pre_fft_btchw_saved_fwd_op, (*leaves, 1e-6, False, save), test_utils=utils)
            out[f"fwd_save{int(save)}"] = {kk: str(vv) for kk, vv in res.items()}
        except Exception as e:                                           # noqa: BLE001
            out[f"fwd_save{int(save)}"] = {"error": repr(e)[:400]}
        o = haf._g1_pre_fft_btchw_saved_fwd_op(*(t.detach() for t in leaves), 1e-6, False, save)
        ptrs = [t.data_ptr() for t in o if t.numel() > 0]
        out[f"fwd_save{int(save)}_distinct_outputs"] = len({id(t) for t in o}) == len(o) and len(set(ptrs)) == len(ptrs)
        if save:
            z, _vb, iq, rs, qs, ks, vs = o
            bargs = (q, k, v, w2, wt, inw, z, iq, rs, qs, ks, vs, True, dz, dv, 1e-6, False)
            try:
                res = opcheck(haf._g1_pre_fft_btchw_saved_bwd_op, bargs, test_utils=("test_schema", "test_faketensor"))
                out["bwd"] = {kk: str(vv) for kk, vv in res.items()}
            except Exception as e:                                       # noqa: BLE001
                out["bwd"] = {"error": repr(e)[:400]}
        out[f"g26_stats_save{int(save)}"] = dict(M.G26_STATS)
    ok = lambda d: all(vv == "SUCCESS" for vv in d.values()) if "error" not in d else False   # noqa: E731
    s1, s0 = out["g26_stats_save1"], out["g26_stats_save0"]
    out["pass"] = bool(ok(out["fwd_save1"]) and ok(out["fwd_save0"]) and ok(out["bwd"]) and out["fwd_save0_distinct_outputs"]
                       and out["fwd_save1_distinct_outputs"] and s1.get("fwd_fallback", 0) == 0 and s1.get("bwd_fallback", 0) == 0
                       and s1.get("bwd_ts1", 0) > 0 and s0.get("fwd_fallback", 0) == 0)
    out["note"] = "save_qkv_spatial=False: bwd runs upstream's recompute path by contract (bwd_fallback expected)"
    return out


SPILL_SHAPES = [(2, 16, 64, 64, 2048), (1, 1, 8, 8, 64), (1, 3, 24, 24, 192), (2, 8, 40, 40, 128), (1, 16, 32, 16, 1024),
                (1, 2, 16, 8, 64), (2, 5, 8, 32, 256), (1, 17, 16, 16, 64)]


_WD = (torch.float32, torch.bfloat16, torch.float16)


def spills_inner() -> None:
    """Every eligible dtype signature (acts {bf16, fp16} x w_2d/w_t {fp32, bf16, fp16} x in_norm_w {fp32, bf16, fp16})
    on every SPILL_SHAPES int-arg divisibility class (1 / non-div16 / div16 for T, H, W, BT, S, C, n_w, n_c, n_sb)."""
    for shp in SPILL_SHAPES:
        for causal in (False, True):
            for dtype in (torch.bfloat16, torch.float16):
                for wdt in _WD:
                    for inwdt in _WD:
                        inp = _mk_op_inputs(*shp, dtype, seed=1, wdt=wdt, inwdt=inwdt)
                        with M.install_g26b():
                            _run_op(inp, causal)
    torch.cuda.synchronize()
    print("[g26] spills_inner stats", json.dumps(M.G26_STATS), flush=True)


def spills(a: Any) -> dict[str, Any]:
    import glob
    import re
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = SCRATCH / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "spills_inner"], env=env, check=True, timeout=3600,
                   stdin=subprocess.DEVNULL)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g26_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        atomics = len(re.findall(r"^\s*(?:@%p\d+\s+)?(?:atom|red)\.", txt, flags=re.M))
        return {"kernel": name, "ptx": str(Path(ptx).relative_to(tdir)), "regs": max(v[0] for v in st.values()),
                "worst_bytes": max(max(v[1:]) for v in st.values()), "stats": st, "barriers": len(scan(txt)), "atomics": atomics,
                "smem": meta.get("shared", 0), "constants": str(meta.get("constants", ""))[:300]}

    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    per_kernel: dict[str, int] = {}
    for r in rows:
        per_kernel[r["kernel"]] = per_kernel.get(r["kernel"], 0) + 1
    save = RUNS / "g26b_ptx"
    if save.exists():
        shutil.rmtree(save)
    save.mkdir(parents=True)
    for r in rows:
        src = tdir / r["ptx"]
        dst = save / (r["kernel"] + "__" + src.parent.name[:16] + ".ptx")
        shutil.copy2(src, dst)
        shutil.copy2(src.with_suffix(".json"), dst.with_suffix(".json"))
    expected = {"_g26_dw2d_bwd_fused_kernel", "_g26_dw1d_qkv_fwd_kernel", "_g26_dw1d_qk_bwd_kernel", "_g26_dw1d_v_bwd_kernel"}
    res = {"kernels": rows, "n_specialisations": len(rows), "per_kernel": per_kernel, "saved_ptx_dir": str(save),
           "spill_free": all(r["worst_bytes"] == 0 for r in rows), "barrier_free": all(r["barriers"] == 0 for r in rows),
           "atomic_free": all(r["atomics"] == 0 for r in rows), "max_smem": max(r["smem"] for r in rows),
           "max_regs": max(r["regs"] for r in rows), "all_kernels_covered": expected <= set(per_kernel)}
    res["smem_le_99KiB"] = res["max_smem"] <= 99 * 1024
    print("[g26] spills", json.dumps({k: v for k, v in res.items() if k != "kernels"}), flush=True)
    bad = [(r["kernel"], r["stats"], r["constants"]) for r in rows if r["worst_bytes"] != 0]
    assert not bad, f"spills: {bad}"
    assert res["barrier_free"] and res["atomic_free"] and res["smem_le_99KiB"] and res["all_kernels_covered"]
    shutil.rmtree(root, ignore_errors=True)
    return res


def traj(a: Any) -> dict[str, Any]:
    h = M.install_g26b() if a.g26 else None
    try:
        tr, _G23, cleanup = _build_stacked_trainer(a, ga=a.ga)
        try:
            out = [tr.step(3000 + i) for i in range(int(a.steps))]
        finally:
            cleanup()
    finally:
        if h is not None:
            h.uninstall()
    r = {"g26": int(a.g26), "loss": [s["loss"] for s in out], "total_ms": [round(s["total_ms"], 1) for s in out],
         "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "g26_stats": dict(M.G26_STATS)}
    print("[g26] traj", json.dumps(r), flush=True)
    return r


def gradcos(a: Any) -> dict[str, Any]:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    tr, G23, cleanup = _build_stacked_trainer(a, ga=1, ema=False)
    try:
        b = G23.make_batch(a.mbs, a.T, a.img, tr.dev, 4242)

        def grads() -> tuple[dict[str, torch.Tensor], float]:
            tr.model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                out = tr.model(b["frames"], b["prompt"], return_aux=True)
                lv, _ = tr.crit(out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                                valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                                corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                                unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25, return_metrics=False)
                loss = lv + aux_acc.value(device=tr.dev) / float(max(1, aux_acc.count))
            loss.backward()
            return {n: p.grad.detach().float().clone() for n, p in tr.model.named_parameters() if p.grad is not None}, float(loss.detach())

        tr.step(1)
        g0, l0 = grads()
        g0b, l0b = grads()
        M.reset_g26_stats()
        with M.install_g26b():
            g1, l1 = grads()
        st = dict(M.G26_STATS)
    finally:
        cleanup()

    def group(n: str) -> str:
        p = n.split(".")
        return ".".join(p[:3]) if p[0] == "blocks" else p[0]

    def compare(ga_: dict[str, torch.Tensor], gb_: dict[str, torch.Tensor]) -> dict[str, Any]:
        groups: dict[str, list[str]] = {}
        for n in gb_:
            groups.setdefault(group(n), []).append(n)
        per = {}
        for gname, names in sorted(groups.items()):
            a_ = torch.cat([ga_[n].flatten() for n in names]).double()
            b_ = torch.cat([gb_[n].flatten() for n in names]).double()
            per[gname] = {"cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm()).clamp_min(1e-300)),
                          "rel_l2": float((a_ - b_).norm() / b_.norm().clamp_min(1e-300))}
        a_ = torch.cat([ga_[n].flatten() for n in gb_]).double()
        b_ = torch.cat([gb_[n].flatten() for n in gb_]).double()
        return {"global_cos": float(torch.dot(a_, b_) / (a_.norm() * b_.norm())), "global_rel_l2": float((a_ - b_).norm() / b_.norm()),
                "min_group_cos": min(v["cos"] for v in per.values()), "min_group": min(per, key=lambda k: per[k]["cos"]), "groups": per}

    r = {"loss": {"full_g25": l0, "full_g25_rerun": l0b, "g26": l1}, "g26_stats": st,
         "g26_vs_full_g25": compare(g1, g0), "rerun_floor": compare(g0b, g0)}
    print("[g26] gradcos", json.dumps({k: (v if k in ("loss", "g26_stats") else {kk: vv for kk, vv in v.items() if kk != "groups"})
                                       for k, v in r.items()}), flush=True)
    return r


def cpu_pytest(a: Any) -> dict[str, Any]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", str(Path(__file__).resolve())],
                       env=env, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    print("[g26] pytest", p.returncode, tail, flush=True)
    assert p.returncode == 0, p.stdout + p.stderr
    return {"returncode": p.returncode, "tail": tail}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("parity", "micro", "mixer", "ab", "gate", "spills", "spills_inner", "traj", "gradcos", "cpu_pytest",
                                     "opcheck_smoke"))
    ap.add_argument("--g26", type=int, default=1)
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--precision", default="bf16_fp8sdpa")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        spills_inner()
        sys.exit(0)
    if a.mode == "opcheck_smoke":                                        # quick standalone run of the gate's opcheck part
        with M.install_g26b():
            print("[g26] opcheck_smoke", json.dumps(_opcheck_g26(_haf(), _mk_op_inputs(1, 4, 16, 16, 128, torch.bfloat16, seed=3))), flush=True)
        sys.exit(0)
    try:
        r = {"parity": parity, "micro": micro, "mixer": mixer, "ab": ab, "gate": gate, "spills": spills, "traj": traj,
             "gradcos": gradcos, "cpu_pytest": cpu_pytest}[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g26] {a.mode} done", flush=True)
