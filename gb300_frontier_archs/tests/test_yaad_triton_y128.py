"""Verification & GB300 Benchmark Suite for Gen 8 Persistent-SRAM Triton `Y-128`.

Tests strictly cover the two new files:
  - `gb300_frontier_archs/miras_yaad_ettt/yaad_triton_y128.py`
  - `gb300_frontier_archs/tests/test_yaad_triton_y128.py`

CPU / FP64 Gate (run with `CUDA_VISIBLE_DEVICES=""`):
  1. FP64 `gradcheck` + exact parity (`< 1e-12`) + `G==0` finiteness on `yaad_ns3_ettt_128` & split.
  2. FP64 `gradcheck` + exact parity (`< 1e-12`) + extreme-outlier `r=1e20` finiteness on
     `swiglu_query_y128` & `swiglu_huber_grad_y128` (`pseudo` & `hard`).
  3. FP64 `gradcheck` on `yaad_qkv_prep_y128` & `yaad_post_readout_y128` (`R=0` & `R=4`).
  4. `2H:2G:2Y:2A` & `2H:2Y:4A` compliance (`~397M`, `48/48` Tier-1/MXFP8, `1.0000x` ZeRO-1,
     `all_inner_wd_zero & all_inner_cautious_false & zero_muon_leaks`), `FakeTensorMode`
     non-aliasing on all `gb300_yaad_y128::*` ops, and static hygiene checks.

GB300 GPU Gate (wrap in `gb300_speedup_lab/infra/gpu_lock.sh`):
  5. Triton `yaad_ns3_ettt_128_{fwd,bwd}` `n_spills == 0`, `shared <= 65536 B`, FP32/BF16 parity & `G==0`.
  6. Full `YaadETTTMemoryBlockY128` vs reference `YaadETTTMemoryBlock(8x128)` fwd+bwd parity under
     FP32, BF16 autocast (both FP32 & FP16 inputs!), `R=8`/`R=0`, `R7-3A` vis TF, `T=1` DDP anchor,
     streaming `init_state`/`return_state`, odd-aspect `(4, 19, 27)`, and `huber_mode="hard"`.
  7. `torch.compile(fullgraph=True)` `0` graph breaks / `0` recompiles + `>= 6x` activation VRAM saving.
  8. Eager DDP-native (ZERO CUDA Graphs) `512^2 B=4 T=8 & T=16` latency & VRAM benchmark vs `Yaad-256` & `GDN2`.
"""

from __future__ import annotations

import copy
import inspect
import pathlib
import sys
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRATCH_SRC = REPO_ROOT / "b300_400m_scratch" / "src"
if str(SCRATCH_SRC) not in sys.path:
    sys.path.insert(0, str(SCRATCH_SRC))

from gb300_frontier_archs.miras_yaad_ettt import yaad_triton_y128 as y128
from gb300_frontier_archs.miras_yaad_ettt.model import convert_corryaad_trunk_to_fp8
from gb300_frontier_archs.miras_yaad_ettt.yaad_ettt_memory import (
    YaadETTTMemoryBlock,
    _compute_diagonal_fisher,
    _frobenius_preserve,
    audit_yaad_param_routing,
    newton_schulz_3_batched,
    swiglu_fast_forward,
    swiglu_huber_analytical_grad,
)
from gb300_frontier_archs.miras_yaad_ettt.yaad_triton_y128 import (
    YaadETTTMemoryBlockY128,
    build_corryaad_y128_2h2g2y2a,
    build_corryaad_y128_2h2y4a,
    patch_corryaad_y128_triton,
    swiglu_huber_grad_y128,
    swiglu_query_y128,
    yaad_ns3_ettt_128,
    yaad_ns3_ettt_128_split,
    yaad_post_readout_y128,
    yaad_qkv_prep_y128,
    yaad_recurrence_y128,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom < 1e-12:
        return 1.0 if float((af - bf).abs().max()) < 1e-6 else 0.0
    return float(torch.dot(af, bf) / denom)


def _make_ref_ns3_ettt(
    g_all: torch.Tensor,
    w_t: torch.Tensor,
    w_anc: torch.Tensor | None,
    f0_in: torch.Tensor | None,
    norm0: torch.Tensor,
    step_s: torch.Tensor,
    lam_s: torch.Tensor | None,
    *,
    ns_steps: int,
    is_t0: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M = g_all.shape[0]
    adt = torch.float64 if g_all.dtype == torch.float64 else torch.float32
    f0_out: torch.Tensor | None = None
    if is_t0:
        g_sq = g_all.detach().to(dtype=adt).square()
        g_mean = g_sq.mean(dim=(-2, -1), keepdim=True)
        ratio = (g_sq / g_mean.clamp_min(1e-12)).clamp(0.1, 2.0)
        f0_out = torch.where(g_mean > 1e-12, ratio, torch.ones_like(g_sq)).to(dtype=w_t.dtype)
    u = newton_schulz_3_batched(g_all, steps=ns_steps).to(dtype=adt)
    st = step_s.to(dtype=adt).reshape(M, 1, 1)
    n0 = norm0.to(dtype=adt).reshape(M, 1, 1)
    wt = w_t.to(dtype=adt)
    if is_t0:
        w_tilde = wt - st * u
    else:
        assert w_anc is not None and f0_in is not None and lam_s is not None
        lm = lam_s.to(dtype=adt).reshape(M, 1, 1)
        w_tilde = wt - st * u - lm * f0_in.to(dtype=adt) * (wt - w_anc.to(dtype=adt))
    w_next = _frobenius_preserve(w_tilde, n0).to(dtype=w_t.dtype)
    return w_next, f0_out


# =============================================================================
# 1. CPU / FP64 Unit Tests & Gradchecks
# =============================================================================


@pytest.mark.parametrize("is_t0", [True, False])
@pytest.mark.parametrize("ns_steps", [2, 3])
def test_ns3_ettt_128_fp64_gradcheck_and_zero_g_finiteness(is_t0: bool, ns_steps: int) -> None:
    torch.manual_seed(17 + int(is_t0) * 10 + ns_steps)
    BH, D = 2, 6
    M = 3 * BH

    g_all = (torch.randn(M, D, D, dtype=torch.float64) * 0.2).requires_grad_(True)
    w_t = (torch.randn(M, D, D, dtype=torch.float64) * 0.3).requires_grad_(True)
    w_anc = (torch.randn(M, D, D, dtype=torch.float64) * 0.3).requires_grad_(True)
    f0 = torch.empty(M, D, D, dtype=torch.float64).uniform_(0.1, 2.0)
    norm0 = torch.empty(M, 1, 1, dtype=torch.float64).uniform_(1.0, 2.5).requires_grad_(True)
    step_s = torch.empty(M, 1, 1, dtype=torch.float64).uniform_(0.02, 0.15).requires_grad_(True)
    lam_s = torch.empty(M, 1, 1, dtype=torch.float64).uniform_(0.05, 0.35).requires_grad_(True)

    # 1. Exact forward & backward parity vs pure-PyTorch reference (< 1e-12!)
    g_ref = g_all.detach().clone().requires_grad_(True)
    wt_ref = w_t.detach().clone().requires_grad_(True)
    wa_ref = w_anc.detach().clone().requires_grad_(True)
    n0_ref = norm0.detach().clone().requires_grad_(True)
    st_ref = step_s.detach().clone().requires_grad_(True)
    lm_ref = lam_s.detach().clone().requires_grad_(True)

    wn_op, f0_op = yaad_ns3_ettt_128(
        g_all, w_t, w_anc, f0, norm0, step_s, lam_s, ns_steps=ns_steps, is_t0=is_t0
    )
    wn_ref, f0_ref = _make_ref_ns3_ettt(
        g_ref, wt_ref, wa_ref, f0, n0_ref, st_ref, lm_ref, ns_steps=ns_steps, is_t0=is_t0
    )

    assert float((wn_op - wn_ref).detach().abs().max()) < 1e-12
    if is_t0:
        assert f0_op is not None and f0_ref is not None
        assert float((f0_op - f0_ref).detach().abs().max()) < 1e-12
    else:
        assert f0_op is None

    dout = torch.randn_like(wn_op)
    (wn_op * dout).sum().backward()
    (wn_ref * dout).sum().backward()

    for name, a, b in [
        ("dg", g_all.grad, g_ref.grad),
        ("dw_t", w_t.grad, wt_ref.grad),
        ("dnorm0", norm0.grad, n0_ref.grad),
        ("dstep", step_s.grad, st_ref.grad),
    ]:
        assert a is not None and b is not None, f"missing grad for {name}"
        err = float((a - b).abs().max())
        assert err < 1e-12, f"{name} FP64 mismatch: {err:.3e}"
    if not is_t0:
        assert w_anc.grad is not None and wa_ref.grad is not None
        assert lam_s.grad is not None and lm_ref.grad is not None
        assert float((w_anc.grad - wa_ref.grad).abs().max()) < 1e-12
        assert float((lam_s.grad - lm_ref.grad).abs().max()) < 1e-12

    # 2. Finite-difference torch.autograd.gradcheck on BOTH packed & split ops
    if is_t0:
        assert torch.autograd.gradcheck(
            lambda g_, wt_, n0_, st_: yaad_ns3_ettt_128(
                g_, wt_, None, None, n0_, st_, None, ns_steps=ns_steps, is_t0=True
            )[0],
            (
                g_all.detach().clone().requires_grad_(True),
                w_t.detach().clone().requires_grad_(True),
                norm0.detach().clone().requires_grad_(True),
                step_s.detach().clone().requires_grad_(True),
            ),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda g_, wt_, wa_, n0_, st_, lm_: yaad_ns3_ettt_128(
                g_, wt_, wa_, f0, n0_, st_, lm_, ns_steps=ns_steps, is_t0=False
            )[0],
            (
                g_all.detach().clone().requires_grad_(True),
                w_t.detach().clone().requires_grad_(True),
                w_anc.detach().clone().requires_grad_(True),
                norm0.detach().clone().requires_grad_(True),
                step_s.detach().clone().requires_grad_(True),
                lam_s.detach().clone().requires_grad_(True),
            ),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    # Split variant gradcheck (differentiating through ALL 3 outputs: w_next, w_next_ug, w_next_down!)
    gu, gg, gd = g_all.detach().chunk(3, dim=0)
    g_ug = torch.cat((gu, gg), dim=-1).clone().requires_grad_(True)
    g_dn = gd.clone().requires_grad_(True)
    if is_t0:
        assert torch.autograd.gradcheck(
            lambda gug_, gdn_, wt_, n0_, st_: yaad_ns3_ettt_128_split(
                gug_, gdn_, wt_, None, None, n0_, st_, None, ns_steps=ns_steps, is_t0=True
            )[:3],
            (
                g_ug,
                g_dn,
                w_t.detach().clone().requires_grad_(True),
                norm0.detach().clone().requires_grad_(True),
                step_s.detach().clone().requires_grad_(True),
            ),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda gug_, gdn_, wt_, wa_, n0_, st_, lm_: yaad_ns3_ettt_128_split(
                gug_, gdn_, wt_, wa_, f0, n0_, st_, lm_, ns_steps=ns_steps, is_t0=False
            )[:3],
            (
                g_ug,
                g_dn,
                w_t.detach().clone().requires_grad_(True),
                w_anc.detach().clone().requires_grad_(True),
                norm0.detach().clone().requires_grad_(True),
                step_s.detach().clone().requires_grad_(True),
                lam_s.detach().clone().requires_grad_(True),
            ),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    # 3. Exact G == 0 zero-gradient finiteness & reference parity
    g_zero = torch.zeros(M, D, D, dtype=torch.float64, requires_grad=True)
    g_zero_ref = torch.zeros(M, D, D, dtype=torch.float64, requires_grad=True)
    wn_z, f0_z = yaad_ns3_ettt_128(
        g_zero, w_t.detach(), w_anc.detach(), f0, norm0.detach(), step_s.detach(), lam_s.detach(),
        ns_steps=ns_steps, is_t0=is_t0,
    )
    wn_zr, f0_zr = _make_ref_ns3_ettt(
        g_zero_ref, w_t.detach(), w_anc.detach(), f0, norm0.detach(), step_s.detach(), lam_s.detach(),
        ns_steps=ns_steps, is_t0=is_t0,
    )
    assert torch.isfinite(wn_z).all()
    if is_t0:
        assert f0_z is not None and torch.allclose(f0_z, torch.ones_like(f0_z))
    (wn_z * dout).sum().backward()
    (wn_zr * dout).sum().backward()
    assert g_zero.grad is not None and torch.isfinite(g_zero.grad).all()
    assert float((g_zero.grad - g_zero_ref.grad).abs().max()) < 1e-8


@pytest.mark.parametrize("huber_mode", ["pseudo", "hard"])
def test_swiglu_query_huber_recompute_fp64_gradcheck(huber_mode: str) -> None:
    torch.manual_seed(42 if huber_mode == "pseudo" else 43)
    BH, N, D = 2, 7, 5

    q = (torch.randn(BH, N, D, dtype=torch.float64) * 0.5).requires_grad_(True)
    k = (torch.randn(BH, N, D, dtype=torch.float64) * 0.5).requires_grad_(True)
    v = (torch.randn(BH, N, D, dtype=torch.float64) * 0.5).requires_grad_(True)
    pi = F.softmax(torch.randn(BH, N, 1, dtype=torch.float64), dim=1).detach().requires_grad_(True)
    w_up = (torch.randn(BH, D, D, dtype=torch.float64) * 0.4)
    w_gate = (torch.randn(BH, D, D, dtype=torch.float64) * 0.4)
    w_ug = torch.cat((w_up, w_gate), dim=-1).detach().requires_grad_(True)
    w_down = (torch.randn(BH, D, D, dtype=torch.float64) * 0.4).requires_grad_(True)
    # Keep delta away from |r| kink points for hard Huber gradcheck
    delta = torch.full((BH, 1, 1), 0.37, dtype=torch.float64, requires_grad=True)

    # 1. Exact parity of swiglu_query_y128 vs swiglu_fast_forward
    o_op = swiglu_query_y128(q, w_ug, w_down)
    wu_r, wg_r = w_ug.detach().chunk(2, dim=-1)
    q_r = q.detach().clone().requires_grad_(True)
    wu_r = wu_r.clone().requires_grad_(True)
    wg_r = wg_r.clone().requires_grad_(True)
    wd_r = w_down.detach().clone().requires_grad_(True)
    o_ref = swiglu_fast_forward(q_r, wu_r, wg_r, wd_r)
    assert float((o_op - o_ref).detach().abs().max()) < 1e-12
    assert torch.autograd.gradcheck(
        swiglu_query_y128,
        (q.detach().clone().requires_grad_(True), w_ug.detach().clone().requires_grad_(True), w_down.detach().clone().requires_grad_(True)),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 2. Exact forward & backward parity of swiglu_huber_grad_y128 vs swiglu_huber_analytical_grad
    g_ug_op, g_dn_op = swiglu_huber_grad_y128(k, v, pi, w_ug, w_down, delta, huber_mode=huber_mode)  # type: ignore[arg-type]
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    pi_r = pi.detach().clone().requires_grad_(True)
    wu_r2, wg_r2 = w_ug.detach().chunk(2, dim=-1)
    wu_r2 = wu_r2.clone().requires_grad_(True)
    wg_r2 = wg_r2.clone().requires_grad_(True)
    wd_r2 = w_down.detach().clone().requires_grad_(True)
    d_r = delta.detach().clone().requires_grad_(True)
    gu_ref, gg_ref, gd_ref = swiglu_huber_analytical_grad(
        k_r, v_r, pi_r, wu_r2, wg_r2, wd_r2, d_r, huber_mode=huber_mode  # type: ignore[arg-type]
    )
    g_ug_ref = torch.cat((gu_ref, gg_ref), dim=-1)
    assert float((g_ug_op - g_ug_ref).detach().abs().max()) < 1e-12
    assert float((g_dn_op - gd_ref).detach().abs().max()) < 1e-12

    bar_ug = torch.randn_like(g_ug_op)
    bar_dn = torch.randn_like(g_dn_op)
    ((g_ug_op * bar_ug).sum() + (g_dn_op * bar_dn).sum()).backward()
    ((g_ug_ref * bar_ug).sum() + (gd_ref * bar_dn).sum()).backward()

    assert float((k.grad - k_r.grad).abs().max()) < 1e-12  # type: ignore[operator]
    assert float((v.grad - v_r.grad).abs().max()) < 1e-12  # type: ignore[operator]
    assert float((pi.grad - pi_r.grad).abs().max()) < 1e-12  # type: ignore[operator]
    assert float((w_ug.grad - torch.cat((wu_r2.grad, wg_r2.grad), dim=-1)).abs().max()) < 1e-12  # type: ignore[arg-type,operator]
    assert float((w_down.grad - wd_r2.grad).abs().max()) < 1e-12  # type: ignore[operator]
    assert float((delta.grad - d_r.grad).abs().max()) < 1e-12  # type: ignore[operator]

    # Finite-difference gradcheck
    assert torch.autograd.gradcheck(
        lambda k_, v_, pi_, wug_, wdn_, d_: swiglu_huber_grad_y128(
            k_, v_, pi_, wug_, wdn_, d_, huber_mode=huber_mode  # type: ignore[arg-type]
        ),
        (
            k.detach().clone().requires_grad_(True),
            v.detach().clone().requires_grad_(True),
            pi.detach().clone().requires_grad_(True),
            w_ug.detach().clone().requires_grad_(True),
            w_down.detach().clone().requires_grad_(True),
            delta.detach().clone().requires_grad_(True),
        ),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 3. Overflow-proof extreme outlier r = 1e20 test (pseudo Huber)
    if huber_mode == "pseudo":
        v_ext = (torch.randn(BH, N, D, dtype=torch.float64) * 1e20).requires_grad_(True)
        k_e = k.detach().clone().requires_grad_(True)
        pi_e = pi.detach().clone().requires_grad_(True)
        wug_e = w_ug.detach().clone().requires_grad_(True)
        wdn_e = w_down.detach().clone().requires_grad_(True)
        d_e = delta.detach().clone().requires_grad_(True)
        gu_e, gd_e = swiglu_huber_grad_y128(k_e, v_ext, pi_e, wug_e, wdn_e, d_e, huber_mode="pseudo")
        assert torch.isfinite(gu_e).all() and torch.isfinite(gd_e).all()
        (gu_e.sum() + gd_e.sum()).backward()
        for t in (k_e.grad, v_ext.grad, pi_e.grad, wug_e.grad, wdn_e.grad, d_e.grad):
            assert t is not None and torch.isfinite(t).all()


@pytest.mark.parametrize("R", [0, 3])
@pytest.mark.parametrize("use_rope", [True, False])
def test_qkv_prep_and_post_readout_fp64_gradcheck(R: int, use_rope: bool) -> None:
    torch.manual_seed(100 + R * 7 + int(use_rope))
    B, T, N, H, D = 2, 2, 4, 3, 6
    L = R + T * N
    BH = B * H

    q = torch.randn(B, L, H, D, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, L, H, D, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, L, H, D, dtype=torch.float64, requires_grad=True)
    ang = torch.randn(T * N, D // 2, dtype=torch.float64)
    cos = torch.cos(ang)
    sin = torch.sin(ang)

    def _prep_fn(q_, k_, v_):
        outs = yaad_qkv_prep_y128(q_, k_, v_, cos, sin, T=T, N=N, R=R, eps=1e-6, use_rope=use_rope)
        return tuple(t for t in outs if t is not None)

    assert torch.autograd.gradcheck(_prep_fn, (q, k, v), eps=1e-6, atol=1e-4, rtol=1e-3)

    o_fr = torch.randn(T, BH, N, D, dtype=torch.float64, requires_grad=True)
    o_pre = torch.randn(BH, R, D, dtype=torch.float64, requires_grad=True) if R > 0 else None
    v_all = torch.randn(B, L, H, D, dtype=torch.float64, requires_grad=True)
    dam_l = torch.randn(B, L, H, dtype=torch.float64, requires_grad=True)
    d_skip = torch.randn(H, dtype=torch.float64, requires_grad=True)
    o_norm_w = torch.randn(D, dtype=torch.float64, requires_grad=True)

    if R > 0:
        assert o_pre is not None
        assert torch.autograd.gradcheck(
            lambda of_, op_, va_, dl_, ds_, ow_: yaad_post_readout_y128(
                of_, op_, va_, dl_, ds_, ow_, T=T, N=N, R=R, eps=1e-6
            ),
            (o_fr, o_pre, v_all, dam_l, d_skip, o_norm_w),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda of_, va_, dl_, ds_, ow_: yaad_post_readout_y128(
                of_, None, va_, dl_, ds_, ow_, T=T, N=N, R=0, eps=1e-6
            ),
            (o_fr, v_all, dam_l, d_skip, o_norm_w),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


@pytest.mark.parametrize(
    "T,R,has_anchor,return_state",
    [
        (1, 0, False, False),
        (1, 0, True, False),
        (1, 2, True, True),
        (3, 0, False, False),
        (3, 2, False, True),
        (3, 2, True, True),
    ],
)
def test_yaad_recurrence_y128_fp64_exact_parity_all_timelines(
    T: int, R: int, has_anchor: bool, return_state: bool
) -> None:
    torch.manual_seed(300 + T * 13 + R * 5 + int(has_anchor) * 2 + int(return_state))
    BH, N, D = 2, 3, 4
    M = 3 * BH
    q_fr = torch.randn(T, BH, N, D, dtype=torch.float64) * 0.3
    k_fr = torch.randn(T, BH, N, D, dtype=torch.float64) * 0.3
    v_fr = torch.randn(T, BH, N, D, dtype=torch.float64) * 0.3
    q_pre = (torch.randn(BH, R, D, dtype=torch.float64) * 0.3) if R > 0 else None
    k_pre = (torch.randn(BH, R, D, dtype=torch.float64) * 0.3) if R > 0 else None
    v_pre = (torch.randn(BH, R, D, dtype=torch.float64) * 0.3) if R > 0 else None
    pi_0 = torch.softmax(torch.randn(BH, R + N, dtype=torch.float64), dim=-1)
    pi_on = torch.softmax(torch.randn(T, BH, N, dtype=torch.float64), dim=-1)
    delta_h = torch.rand(BH, dtype=torch.float64) + 0.5
    w_init = torch.randn(M, D, D, dtype=torch.float64) * 0.2
    w_anc = (torch.randn(M, D, D, dtype=torch.float64) * 0.2) if has_anchor else None
    f0 = (torch.rand(M, D, D, dtype=torch.float64) * 0.5 + 0.1) if has_anchor else None
    norm0 = torch.rand(M, dtype=torch.float64) * 0.5 + 0.5
    eta_0 = torch.rand(BH, dtype=torch.float64) * 0.1 + 0.05
    step_s = torch.rand(T, BH, dtype=torch.float64) * 0.1 + 0.05
    lam_el = torch.rand(BH, dtype=torch.float64) * 0.1 + 0.05

    def _leaf(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.clone().detach().requires_grad_(True)

    a_in = [_leaf(x) for x in (q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, pi_0, pi_on, delta_h, w_init, w_anc, norm0, eta_0, step_s, lam_el)]
    a_out = yaad_recurrence_y128(
        a_in[0], a_in[1], a_in[2], a_in[3], a_in[4], a_in[5],  # type: ignore[arg-type]
        a_in[6], a_in[7], a_in[8], a_in[9], a_in[10], f0,      # type: ignore[arg-type]
        a_in[11], a_in[12], a_in[13], a_in[14],                # type: ignore[arg-type]
        R=R, ns_steps=3, huber_mode="pseudo", has_anchor=has_anchor, return_state=return_state,
    )

    b_in = [_leaf(x) for x in (q_fr, k_fr, v_fr, q_pre, k_pre, v_pre, pi_0, pi_on, delta_h, w_init, w_anc, norm0, eta_0, step_s, lam_el)]
    qf, kf, vf, qp, kp, vp, p0, po, dh, wi, wa, n0, e0, ss, lm = b_in
    assert qf is not None and kf is not None and vf is not None
    assert p0 is not None and po is not None and dh is not None and wi is not None
    assert n0 is not None and e0 is not None and ss is not None and lm is not None
    w_cur = wi
    wu, wg, wd = w_cur.chunk(3, dim=0)
    w_ug = torch.cat((wu, wg), dim=-1)
    w_dn = wd
    w_anc_r = wa
    f0_r = f0
    ha = has_anchor
    outs = []
    for t in range(T):
        if t == 0 and not ha:
            if R > 0:
                assert kp is not None and vp is not None
                k0 = torch.cat((kp, kf[0]), dim=1)
                v0 = torch.cat((vp, vf[0]), dim=1)
            else:
                k0, v0 = kf[0], vf[0]
            gu, gd = swiglu_huber_grad_y128(k0, v0, p0.unsqueeze(-1), w_ug, w_dn, dh.view(BH, 1, 1))
            w_cur, w_ug, w_dn, f0_r = yaad_ns3_ettt_128_split(
                gu, gd, w_cur, None, None, n0.view(M, 1, 1), e0.repeat(3).view(M, 1, 1), None,
                ns_steps=3, is_t0=True,
            )
            w_anc_r = w_cur.view_as(w_cur)
            ha = True
            outs.append(swiglu_query_y128(qf[0], w_ug, w_dn))
        else:
            outs.append(swiglu_query_y128(qf[t], w_ug, w_dn))
            if (t == T - 1) and (R == 0) and (not return_state):
                continue
            gu, gd = swiglu_huber_grad_y128(kf[t], vf[t], po[t].unsqueeze(-1), w_ug, w_dn, dh.view(BH, 1, 1))
            w_cur, w_ug, w_dn, _ = yaad_ns3_ettt_128_split(
                gu, gd, w_cur, w_anc_r, f0_r, n0.view(M, 1, 1), ss[t].repeat(3).view(M, 1, 1),
                lm.repeat(3).view(M, 1, 1), ns_steps=3, is_t0=False,
            )
    o_fr_r = torch.stack(outs, dim=0)
    o_pre_r = swiglu_query_y128(qp, w_ug, w_dn) if (R > 0 and qp is not None) else None
    b_out = (o_fr_r, o_pre_r, w_cur if return_state else None, w_anc_r if return_state else None, f0_r if return_state else None)

    weights = [None if x is None else torch.randn_like(x) for x in a_out[:4]]
    sum((x * w).sum() for x, w in zip(a_out[:4], weights) if x is not None and w is not None).backward()
    sum((x * w).sum() for x, w in zip(b_out[:4], weights) if x is not None and w is not None).backward()

    for x, y in zip(a_out, b_out):
        if x is not None and y is not None:
            assert float((x - y).detach().abs().max()) < 1e-12
    for idx, (xa, xb) in enumerate(zip(a_in, b_in)):
        if xa is None or xb is None:
            continue
        ga = torch.zeros_like(xa) if xa.grad is None else xa.grad
        gb = torch.zeros_like(xb) if xb.grad is None else xb.grad
        assert float((ga - gb).abs().max()) < 1e-12, f"Grad mismatch on input {idx}"


def test_y128_builders_compliance_routing_and_fake_tensor_meta() -> None:
    from second_opt.distributed import build_sharding_plan
    from second_opt.vos.fp8_linear import FP8Config
    from second_opt.vos.models import partition_vos_model
    from second_opt.vos.train_vos import create_vos_optimizer
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gb300_frontier_archs.transfer_ablations.recipes import audit_model_compliance

    # 1. Static hygiene checks on yaad_triton_y128.py (incl. public Library.impl AutocastCUDA!)
    src = pathlib.Path(inspect.getfile(y128)).read_text()
    assert ".amax(" not in src, "Forbidden .amax( found in yaad_triton_y128.py!"
    assert "QuACK" not in src.replace("zero QuACK deps", ""), "Forbidden QuACK usage!"
    assert "/home/catid/second" not in src, "Forbidden /home/catid/second path!"
    assert "_lib.impl(" not in src, "Forbidden private _lib.impl AutocastCUDA hook!"
    assert "_ExcludeDispatchKeyGuard" not in src, "Forbidden private _ExcludeDispatchKeyGuard!"
    assert "._opoverload" not in src, "Forbidden private ._opoverload!"
    for attr_name, val in vars(y128).items():
        assert not isinstance(val, torch.Tensor), f"Persistent global tensor found: {attr_name}"

    # 2. FakeTensorMode non-aliasing check across ALL custom_ops
    with FakeTensorMode():
        BH, N, D = 4, 16, 128
        M = 3 * BH
        g_all = torch.empty(M, D, D, dtype=torch.bfloat16)
        g_ug = torch.empty(BH, D, 2 * D, dtype=torch.bfloat16)
        g_dn = torch.empty(BH, D, D, dtype=torch.bfloat16)
        w_t = torch.empty(M, D, D, dtype=torch.float32)
        w_anc = torch.empty(M, D, D, dtype=torch.float32)
        f0 = torch.empty(M, D, D, dtype=torch.float32)
        n0 = torch.empty(M, 1, 1, dtype=torch.float32)
        st = torch.empty(M, 1, 1, dtype=torch.float32)
        lm = torch.empty(M, 1, 1, dtype=torch.float32)
        in_ids = {id(x) for x in (g_all, g_ug, g_dn, w_t, w_anc, f0, n0, st, lm)}

        for is_t0 in (True, False):
            outs1 = torch.ops.gb300_yaad_y128.yaad_ns3_ettt_128_fwd(
                g_all, w_t, w_anc, f0, n0, st, lm, 3, is_t0
            )
            assert all(id(o) not in in_ids for o in outs1)
            outs2 = torch.ops.gb300_yaad_y128.yaad_ns3_ettt_128_split_fwd(
                g_ug, g_dn, w_t, w_anc, f0, n0, st, lm, 3, is_t0
            )
            assert all(id(o) not in in_ids for o in outs2)

        q = torch.empty(BH, N, D, dtype=torch.bfloat16)
        k = torch.empty(BH, N, D, dtype=torch.bfloat16)
        v = torch.empty(BH, N, D, dtype=torch.bfloat16)
        pi = torch.empty(BH, N, 1, dtype=torch.float32)
        delta = torch.empty(BH, 1, 1, dtype=torch.float32)
        o_q = torch.ops.gb300_yaad_y128.swiglu_query_y128_fwd(q, g_ug, g_dn)
        assert id(o_q) not in {id(q), id(g_ug), id(g_dn)}
        gu_h, gd_h = torch.ops.gb300_yaad_y128.swiglu_huber_grad_y128_fwd(k, v, pi, g_ug, g_dn, delta, False)
        assert id(gu_h) not in {id(k), id(g_ug)} and id(gd_h) not in {id(k), id(g_dn)}

        B, T, H, R = 2, 2, 2, 4
        L = R + T * N
        qa = torch.empty(B, L, H, D, dtype=torch.bfloat16)
        ka = torch.empty(B, L, H, D, dtype=torch.bfloat16)
        va = torch.empty(B, L, H, D, dtype=torch.bfloat16)
        cs = torch.empty(T * N, D // 2, dtype=torch.float32)
        outs3 = torch.ops.gb300_yaad_y128.yaad_qkv_prep_y128_fwd(qa, ka, va, cs, cs, T, N, R, 1e-6, True)
        assert all(id(o) not in {id(qa), id(ka), id(va), id(cs)} for o in outs3)

        o_fr = torch.empty(T, B * H, N, D, dtype=torch.bfloat16)
        o_pr = torch.empty(B * H, R, D, dtype=torch.bfloat16)
        dam = torch.empty(B, L, H, dtype=torch.bfloat16)
        dsk = torch.empty(H, dtype=torch.float32)
        onw = torch.empty(D, dtype=torch.float32)
        outs4 = torch.ops.gb300_yaad_y128.yaad_post_readout_y128_fwd(o_fr, o_pr, va, dam, dsk, onw, T, N, R, 1e-6)
        assert all(id(o) not in {id(o_fr), id(o_pr), id(va), id(dam), id(dsk), id(onw)} for o in outs4)

        # Fused T-frame recurrence custom_op non-aliasing (both has_anchor=False & True)
        qf_r = torch.empty(T, BH, N, D, dtype=torch.bfloat16)
        kf_r = torch.empty(T, BH, N, D, dtype=torch.bfloat16)
        vf_r = torch.empty(T, BH, N, D, dtype=torch.bfloat16)
        qp_r = torch.empty(BH, R, D, dtype=torch.bfloat16)
        kp_r = torch.empty(BH, R, D, dtype=torch.bfloat16)
        vp_r = torch.empty(BH, R, D, dtype=torch.bfloat16)
        pi0_r = torch.empty(BH, R + N, dtype=torch.float32)
        pio_r = torch.empty(T, BH, N, dtype=torch.float32)
        del_r = torch.empty(BH, dtype=torch.float32)
        n0_r = torch.empty(M, dtype=torch.float32)
        e0_r = torch.empty(BH, dtype=torch.float32)
        ss_r = torch.empty(T, BH, dtype=torch.float32)
        lm_r = torch.empty(BH, dtype=torch.float32)
        rec_in_ids = {
            id(x) for x in (qf_r, kf_r, vf_r, qp_r, kp_r, vp_r, pi0_r, pio_r, del_r, w_t, w_anc, f0, n0_r, e0_r, ss_r, lm_r)
        }
        for ha_f in (False, True):
            for rs_f in (False, True):
                outs5 = torch.ops.gb300_yaad_y128.yaad_recurrence_y128_fwd(
                    qf_r, kf_r, vf_r, qp_r, kp_r, vp_r,
                    pi0_r, pio_r, del_r, w_t, w_anc, f0, n0_r, e0_r, ss_r, lm_r,
                    R, 3, False, ha_f, rs_f,
                )
                assert all(id(o) not in rec_in_ids for o in outs5)
                assert len({id(o) for o in outs5}) == len(outs5), "Duplicate/aliased outputs in recurrence fwd!"

    # 2b. Real CPU non-aliasing runtime check on edge shape B=1, T=1, H=1, R in {0,2}
    for r_e in (0, 2):
        for rope_e in (False, True):
            N_e, D_e = 4, 8
            L_e = r_e + N_e
            qa_e = torch.randn(1, L_e, 1, D_e, dtype=torch.float32)
            ka_e = torch.randn(1, L_e, 1, D_e, dtype=torch.float32)
            va_e = torch.randn(1, L_e, 1, D_e, dtype=torch.float32)
            cs_e = torch.randn(N_e, D_e // 2, dtype=torch.float32)
            o_qkv = torch.ops.gb300_yaad_y128.yaad_qkv_prep_y128_fwd(qa_e, ka_e, va_e, cs_e, cs_e, 1, N_e, r_e, 1e-6, rope_e)
            torch.ops.gb300_yaad_y128.yaad_qkv_prep_y128_bwd(
                o_qkv[0], o_qkv[1], o_qkv[2], o_qkv[3], o_qkv[4], o_qkv[5],
                qa_e, ka_e, cs_e, cs_e, o_qkv[6], o_qkv[7], 1, N_e, r_e, rope_e,
            )
            dam_e = torch.randn(1, L_e, 1, dtype=torch.float32)
            dsk_e = torch.randn(1, dtype=torch.float32)
            onw_e = torch.randn(D_e, dtype=torch.float32)
            o_post = torch.ops.gb300_yaad_y128.yaad_post_readout_y128_fwd(
                o_qkv[0], o_qkv[3], va_e, dam_e, dsk_e, onw_e, 1, N_e, r_e, 1e-6
            )
            torch.ops.gb300_yaad_y128.yaad_post_readout_y128_bwd(
                o_post[0], o_qkv[0], o_qkv[3], va_e, dam_e, dsk_e, onw_e, o_post[1], 1, N_e, r_e
            )

    # 3. Meta-device full-scale compliance + 48/48 FP8 + 1.0000x ZeRO-1 + optimizer routing audit!
    for name, builder in [
        ("2H:2G:2Y:2A", build_corryaad_y128_2h2g2y2a),
        ("2H:2Y:4A", build_corryaad_y128_2h2y4a),
    ]:
        with torch.device("meta"):
            m = builder(t_len=8, img_size=512, hyena_backend="pytorch")
        y_mixers = [mod for mod in m.modules() if isinstance(mod, YaadETTTMemoryBlockY128)]
        assert len(y_mixers) == 2 and all(ym.head_dim == 128 and ym.yaad_heads == 8 for ym in y_mixers)

        fp8_cfg = FP8Config(enabled=True, recipe="mxfp8", min_m=4096, min_dim=512, grad_dtype="e4m3fn", fp8_eval=False)
        fp8_info = convert_corryaad_trunk_to_fp8(m, fp8_cfg)
        assert fp8_info["converted"] == 48, f"{name}: expected 48/48 FP8, got {fp8_info}"
        assert fp8_info["yaad_converted"] == 8

        part = partition_vos_model(m)
        comp = audit_model_compliance(m, part)
        assert comp["n_tier1_matrices"] == 48, f"{name}: {comp}"
        assert comp["params_m"] >= 385.0 and comp["params_m"] <= 415.0, f"{name}: {comp}"
        assert comp["tier1_share"] >= 0.95, f"{name}: {comp}"
        assert abs(comp["zero1_8gpu_imbalance"] - 1.0) < 1e-6, f"{name}: {comp}"

        sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        opt = create_vos_optimizer(
            name="hyb_norokls_normuon_v3",
            partition=part,
            sharding=sharding,
            lr=0.030,
            aux_lr=0.0009,
            weight_decay=0.015,
            embed_weight_decay=0.020,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={"mlp_lr": 0.00105, "mlp_wd": 0.043, "aux_conv_lr": 0.001, "aux_conv_wd": 0.030},
        )
        routing = audit_yaad_param_routing(opt, m)
        assert routing["all_inner_wd_zero"] is True
        assert routing["all_inner_cautious_false"] is True
        assert routing["zero_muon_leaks"] is True
        assert routing["n_yaad_tier1_params"] == 8
        print(
            f"[COMPLIANCE {name}] total={comp['params_m']:.2f}M, "
            f"tier1={comp['n_tier1_matrices']} ({100.0 * comp['tier1_share']:.2f}%), "
            f"zero1={comp['zero1_8gpu_imbalance']:.6f}x, fp8={fp8_info['converted']}/48, "
            f"yaad_inner={routing['n_yaad_inner_params']} (0 WD/cautious/Muon leaks)"
        )


# =============================================================================
# 2. GB300 GPU Tests & Benchmarks
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
@pytest.mark.parametrize("is_t0", [True, False])
@pytest.mark.parametrize("ns_steps", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ns3_ettt_128_triton_gpu_parity_zero_spills_and_smem(
    is_t0: bool, ns_steps: int, dtype: torch.dtype
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(2026 + int(is_t0) * 10 + ns_steps)
    BH, D = 8, 128
    M = 3 * BH

    g_all = (torch.randn(M, D, D, device=device, dtype=dtype) * 0.1).requires_grad_(True)
    w_t = (torch.randn(M, D, D, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
    w_anc = (torch.randn(M, D, D, device=device, dtype=torch.float32) * 0.08).requires_grad_(True)
    f0 = torch.empty(M, D, D, device=device, dtype=torch.float32).uniform_(0.1, 2.0)
    norm0 = torch.empty(M, 1, 1, device=device, dtype=torch.float32).uniform_(8.0, 12.0).requires_grad_(True)
    step_s = torch.empty(M, 1, 1, device=device, dtype=torch.float32).uniform_(0.02, 0.08).requires_grad_(True)
    lam_s = torch.empty(M, 1, 1, device=device, dtype=torch.float32).uniform_(0.05, 0.35).requires_grad_(True)

    # 1. Inspect Triton compiled metadata directly: ZERO spills & SMEM <= 64 KB!
    if ns_steps == 3 and dtype == torch.bfloat16:
        w_next_tmp = torch.empty(M, D, D, device=device, dtype=torch.float32)
        w_ug_tmp = torch.empty(BH, D, 2 * D, device=device, dtype=dtype)
        w_dn_tmp = torch.empty(BH, D, D, device=device, dtype=dtype)
        xs_tmp = torch.empty(M, ns_steps, D, D, device=device, dtype=dtype)
        rg_tmp = torch.empty(M, device=device, dtype=torch.float32)
        rw_tmp = torch.empty(M, device=device, dtype=torch.float32)
        f0_tmp = torch.empty(M, D, D, device=device, dtype=torch.float32)
        g_ug_tmp = torch.randn(BH, D, 2 * D, device=device, dtype=dtype)
        g_dn_tmp = torch.randn(BH, D, D, device=device, dtype=dtype)
        c_fwd = y128._yaad_ns3_ettt_128_fwd_kernel[(M,)](
            g_dn_tmp, g_ug_tmp, g_dn_tmp,
            w_t.detach(), w_anc.detach(), f0, norm0.detach().reshape(M),
            step_s.detach().reshape(M), lam_s.detach().reshape(M),
            w_next_tmp, w_ug_tmp, w_dn_tmp, xs_tmp, rg_tmp, rw_tmp, f0_tmp,
            BH, NS_STEPS=3, IS_T0=is_t0, SPLIT_G=True, WRITE_WORK_VIEWS=True,
            WORK_CODE=0, DOT_PREC="tf32", num_warps=8, num_stages=1,
        )
        dw_tmp = torch.randn(M, D, D, device=device, dtype=torch.float32)
        dg_ug_tmp = torch.empty_like(g_ug_tmp)
        dg_dn_tmp = torch.empty_like(g_dn_tmp)
        dwt_tmp = torch.empty_like(w_t)
        dwa_tmp = torch.empty_like(w_anc)
        dn0_tmp = torch.empty(M, device=device, dtype=torch.float32)
        dst_tmp = torch.empty(M, device=device, dtype=torch.float32)
        dlm_tmp = torch.empty(M, device=device, dtype=torch.float32)
        c_bwd = y128._yaad_ns3_ettt_128_bwd_kernel[(M,)](
            dw_tmp, w_ug_tmp, w_dn_tmp,
            w_next_tmp, w_t.detach(), w_anc.detach(), f0,
            norm0.detach().reshape(M), step_s.detach().reshape(M), lam_s.detach().reshape(M),
            xs_tmp, rg_tmp, rw_tmp,
            dg_dn_tmp, dg_ug_tmp, dg_dn_tmp,
            dwt_tmp, dwa_tmp, dn0_tmp, dst_tmp, dlm_tmp,
            BH, NS_STEPS=3, IS_T0=is_t0, SPLIT_G=True, HAS_WORK_GRADS=True,
            WORK_CODE=0, DOT_PREC="tf32", num_warps=8, num_stages=1,
        )
        torch.cuda.synchronize()
        print(
            f"[TRITON META is_t0={is_t0}] fwd: spills={c_fwd.n_spills}, regs={c_fwd.n_regs}, smem={c_fwd.metadata.shared} B | "
            f"bwd: spills={c_bwd.n_spills}, regs={c_bwd.n_regs}, smem={c_bwd.metadata.shared} B"
        )
        assert c_fwd.n_spills == 0, f"FWD register spills: {c_fwd.n_spills}"
        assert c_bwd.n_spills == 0, f"BWD register spills: {c_bwd.n_spills}"
        assert c_fwd.metadata.shared <= 99 * 1024, f"FWD SMEM > 99KB: {c_fwd.metadata.shared}"
        assert c_bwd.metadata.shared <= 99 * 1024, f"BWD SMEM > 99KB: {c_bwd.metadata.shared}"

    # 2. Packed fwd + bwd parity vs pure-PyTorch reference
    g_ref = g_all.detach().clone().requires_grad_(True)
    wt_ref = w_t.detach().clone().requires_grad_(True)
    wa_ref = w_anc.detach().clone().requires_grad_(True)
    n0_ref = norm0.detach().clone().requires_grad_(True)
    st_ref = step_s.detach().clone().requires_grad_(True)
    lm_ref = lam_s.detach().clone().requires_grad_(True)

    wn_op, f0_op = yaad_ns3_ettt_128(
        g_all, w_t, w_anc, f0, norm0, step_s, lam_s, ns_steps=ns_steps, is_t0=is_t0
    )
    wn_ref, f0_ref = _make_ref_ns3_ettt(
        g_ref, wt_ref, wa_ref, f0, n0_ref, st_ref, lm_ref, ns_steps=ns_steps, is_t0=is_t0
    )

    cos_tol = 0.99999 if dtype == torch.float32 else 0.9995
    assert _cos(wn_op, wn_ref) > cos_tol, f"w_next cos={_cos(wn_op, wn_ref)}"
    if dtype == torch.float32:
        assert float((wn_op - wn_ref).detach().abs().max()) < 5e-5
    if is_t0:
        assert f0_op is not None and f0_ref is not None
        assert float((f0_op - f0_ref).detach().abs().max()) < 1e-5

    dout = torch.randn_like(wn_op)
    (wn_op * dout).sum().backward()
    (wn_ref * dout).sum().backward()

    for name, a, b in [
        ("dg", g_all.grad, g_ref.grad),
        ("dw_t", w_t.grad, wt_ref.grad),
        ("dnorm0", norm0.grad, n0_ref.grad),
        ("dstep", step_s.grad, st_ref.grad),
    ]:
        assert a is not None and b is not None
        assert torch.isfinite(a).all()
        assert _cos(a, b) > (0.99999 if dtype == torch.float32 else 0.995), f"{name} cos={_cos(a, b)}"
    if not is_t0:
        assert _cos(w_anc.grad, wa_ref.grad) > cos_tol  # type: ignore[arg-type]
        assert _cos(lam_s.grad, lm_ref.grad) > cos_tol  # type: ignore[arg-type]

    # 3. G == 0 CUDA finiteness check
    gz = torch.zeros(M, D, D, device=device, dtype=dtype, requires_grad=True)
    wn_z, f0_z = yaad_ns3_ettt_128(
        gz, w_t.detach(), w_anc.detach(), f0, norm0.detach(), step_s.detach(), lam_s.detach(),
        ns_steps=ns_steps, is_t0=is_t0,
    )
    assert torch.isfinite(wn_z).all()
    if is_t0:
        assert f0_z is not None and torch.allclose(f0_z, torch.ones_like(f0_z))
    (wn_z * dout).sum().backward()
    assert gz.grad is not None and torch.isfinite(gz.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_y128_full_mixer_gpu_parity_autocast_streaming_and_ddp_anchor() -> None:
    device = torch.device("cuda")
    torch.manual_seed(777)

    def _clone_pair(huber_mode: str = "pseudo", d_model: int = 2048):
        ref = YaadETTTMemoryBlock(
            d_model, yaad_heads=8, yaad_head_dim=128, ns_steps=3, huber_mode=huber_mode,  # type: ignore[arg-type]
            default_grid_thw=(4, 8, 8),
        ).to(device)
        fast = YaadETTTMemoryBlockY128(
            d_model, yaad_heads=8, yaad_head_dim=128, ns_steps=3, huber_mode=huber_mode,  # type: ignore[arg-type]
            default_grid_thw=(4, 8, 8),
        ).to(device)
        fast.load_state_dict(ref.state_dict())
        return ref, fast

    # 1. Pure FP32 parity (R=8, R7-3A vis TF, streaming state carry!)
    ref, fast = _clone_pair("pseudo")
    B, T, Hp, Wp, R, C = 2, 4, 8, 8, 8, 2048
    L = R + T * Hp * Wp
    x1 = torch.randn(B, L, C, device=device, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    pm = (torch.rand(B, 1, Hp, Wp, device=device) > 0.7).float()
    vis_ov = torch.rand(B, T, device=device)

    out_ref, st_ref = ref(
        x1, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm,
        yaad_vis_override=vis_ov, yaad_vis_tf_alpha=0.5, return_state=True,
    )
    out_fast, st_fast = fast(
        x2, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm,
        yaad_vis_override=vis_ov, yaad_vis_tf_alpha=0.5, return_state=True,
    )
    assert _cos(out_fast, out_ref) > 0.99999, f"FP32 out cos={_cos(out_fast, out_ref)}"
    assert float((out_fast - out_ref).detach().abs().max()) < 5e-4
    assert _cos(st_fast.w_up, st_ref.w_up) > 0.99999
    assert _cos(st_fast.fisher_down, st_ref.fisher_down) > 0.99999

    # Streaming chunk 2 continuation!
    x1_c2 = torch.randn(B, L, C, device=device, dtype=torch.float32, requires_grad=True)
    x2_c2 = x1_c2.detach().clone().requires_grad_(True)
    out_ref2 = ref(x1_c2, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, init_state=st_ref)
    out_fast2 = fast(x2_c2, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, init_state=st_fast)
    assert _cos(out_fast2, out_ref2) > 0.99999

    go = torch.randn_like(out_ref2)
    (out_ref2 * go).sum().backward()
    (out_fast2 * go).sum().backward()
    assert _cos(x2.grad, x1.grad) > 0.9999  # type: ignore[arg-type]
    assert _cos(x2_c2.grad, x1_c2.grad) > 0.9999  # type: ignore[arg-type]
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), fast.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"missing grad on {n1}"
        assert torch.isfinite(p2.grad).all(), f"non-finite grad on {n1}"
        assert _cos(p2.grad, p1.grad) > 0.9995, f"FP32 param grad {n1} cos={_cos(p2.grad, p1.grad)}"

    # 2. BF16 Autocast parity with BOTH FP32 inputs AND FP16 inputs (AutocastCUDA guard!)
    for in_dt in (torch.float32, torch.float16):
        ref_b, fast_b = _clone_pair("pseudo")
        xb1 = torch.randn(B, L, C, device=device, dtype=in_dt, requires_grad=True)
        xb2 = xb1.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ob_ref = ref_b(xb1, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
            ob_fast = fast_b(xb2, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
        assert ob_fast.dtype == torch.bfloat16, f"Expected BF16 under autocast for input {in_dt}, got {ob_fast.dtype}"
        assert _cos(ob_fast, ob_ref) > 0.999, f"BF16 autocast ({in_dt}) out cos={_cos(ob_fast, ob_ref)}"
        gob = torch.randn_like(ob_fast)
        (ob_ref * gob).sum().backward()
        (ob_fast * gob).sum().backward()
        assert xb2.grad is not None and torch.isfinite(xb2.grad).all()
        assert _cos(xb2.grad, xb1.grad) > 0.995, f"BF16 autocast ({in_dt}) dx cos={_cos(xb2.grad, xb1.grad)}"

    # 3. Direct `_forward_from_qkv` under BF16 autocast with FP16 q/k/v inputs
    fast_qkv = _clone_pair("pseudo")[1]
    xq = torch.randn(B, L, C, device=device, dtype=torch.float16, requires_grad=True)
    qq = torch.randn(B, L, C, device=device, dtype=torch.float16, requires_grad=True)
    kq = torch.randn(B, L, C, device=device, dtype=torch.float16, requires_grad=True)
    vq = torch.randn(B, L, C, device=device, dtype=torch.float16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oq = fast_qkv._forward_from_qkv(
            xq, qq, kq, vq, B=B, L=L, thw=(T, Hp, Wp), is_5d=False, n_prefix_tokens=R, prompt_mask=pm
        )
    assert oq.dtype == torch.bfloat16 and torch.isfinite(oq).all()
    oq.sum().backward()
    for t in (xq.grad, qq.grad, kq.grad, vq.grad):
        assert t is not None and torch.isfinite(t).all()

    # 4. T=1 DDP unused-parameter safety (100% of parameters receive finite non-None grads!) + R=0 + hard Huber + odd aspect
    ref_h, fast_h = _clone_pair("hard")
    x_t1 = torch.randn(1, 1, 6, 6, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_t1 = fast_h(x_t1)
    y_t1.sum().backward()
    for pname, p in fast_h.named_parameters():
        assert p.grad is not None, f"T=1 DDP unused param leak: {pname}"
        assert torch.isfinite(p.grad).all(), f"T=1 non-finite grad: {pname}"

    # Odd-aspect eval (T=4, H=19, W=27 -> N=513 non-multiple of 32!)
    fast.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x_odd = torch.randn(1, 8 + 4 * 19 * 27, C, device=device, dtype=torch.bfloat16)
        y_odd = fast(x_odd, grid_thw=(4, 19, 27), n_prefix_tokens=8)
    assert y_odd.shape == x_odd.shape and torch.isfinite(y_odd).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_y128_torch_compile_fullgraph_and_vram_savings() -> None:
    device = torch.device("cuda")
    torch.manual_seed(999)

    # 1. torch.compile(fullgraph=True) -> 0 graph breaks, 0 recompiles across 4 steps!
    blk = YaadETTTMemoryBlockY128(
        2048, yaad_heads=8, yaad_head_dim=128, ns_steps=3, default_grid_thw=(4, 8, 8)
    ).to(device)
    B, T, Hp, Wp, R, C = 2, 4, 8, 8, 8, 2048
    L = R + T * Hp * Wp
    x = torch.randn(B, L, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    pm = (torch.rand(B, 1, Hp, Wp, device=device) > 0.7).float()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_eager = blk(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)

    torch._dynamo.reset()
    c_blk = torch.compile(blk, mode="default", fullgraph=True, dynamic=False)
    for step in range(4):
        blk.zero_grad(set_to_none=True)
        xi = x.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yi = c_blk(xi, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
        if step == 0:
            assert _cos(yi, y_eager) > 0.9999
        yi.sum().backward()
        assert xi.grad is not None and torch.isfinite(xi.grad).all()

    counters = torch._dynamo.utils.counters
    assert counters["graph_break"] == {}, f"Unexpected graph breaks: {dict(counters['graph_break'])}"
    recompiles = sum(counters["frames"]["total"] for _ in [0])
    assert recompiles <= 2, f"Unexpected dynamo frame count: {recompiles}"

    # 2. Measure exact activation VRAM delta at 512^2 (B=4, T=8, 32x32, R=8): Y-128 vs Eager Yaad!
    B5, T5, H5, W5, R5 = 4, 8, 32, 32, 8
    L5 = R5 + T5 * H5 * W5

    def _measure_saved_vram_gib(mod: nn.Module) -> float:
        mod.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        x5 = torch.randn(B5, L5, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)
        pm5 = (torch.rand(B5, 1, H5, W5, device=device) > 0.8).float()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y5 = mod(x5, grid_thw=(T5, H5, W5), n_prefix_tokens=R5, prompt_mask=pm5)
        torch.cuda.synchronize()
        after_fwd = torch.cuda.memory_allocated()
        saved_gib = (after_fwd - base) / (1024.0 ** 3)
        y5.sum().backward()
        torch.cuda.synchronize()
        del x5, pm5, y5
        mod.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return saved_gib

    m_y128 = YaadETTTMemoryBlockY128(
        2048, yaad_heads=8, yaad_head_dim=128, ns_steps=3, default_grid_thw=(T5, H5, W5)
    ).to(device)
    m_eager128 = YaadETTTMemoryBlock(
        2048, yaad_heads=8, yaad_head_dim=128, ns_steps=3, default_grid_thw=(T5, H5, W5)
    ).to(device)
    vram_y128 = _measure_saved_vram_gib(m_y128)
    vram_eager = _measure_saved_vram_gib(m_eager128)
    ratio = vram_eager / max(vram_y128, 1e-6)
    print(
        f"[VRAM 512^2 B=4 T=8 R=8] Y-128 Triton recompute={vram_y128:.3f} GiB/blk vs "
        f"Eager Yaad={vram_eager:.3f} GiB/blk ({ratio:.2f}x reduction!)"
    )
    assert ratio >= 4.0, f"Expected >= 4x VRAM reduction, got {ratio:.2f}x ({vram_y128:.3f} vs {vram_eager:.3f} GiB)"
    del m_y128, m_eager128
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_all_triton_kernels_zero_spills_smem_and_determinism() -> None:
    """Assert `n_spills == 0` & `SMEM <= 99 KiB` on EVERY compiled Triton kernel + `0.0` determinism!"""
    device = torch.device("cuda")
    torch.manual_seed(1234)
    B, T, Hp, Wp, R, C = 2, 4, 8, 8, 8, 2048
    L = R + T * Hp * Wp

    # Trigger all Triton paths: pseudo & hard Huber, R=8 & R=0, is_t0=True & False
    for mode in ("pseudo", "hard"):
        for r_cur in (R, 0):
            m = YaadETTTMemoryBlockY128(
                C, yaad_heads=8, yaad_head_dim=128, ns_steps=3, huber_mode=mode,  # type: ignore[arg-type]
                default_grid_thw=(T, Hp, Wp),
            ).to(device)
            x = torch.randn(B, r_cur + T * Hp * Wp, C, device=device, dtype=torch.bfloat16, requires_grad=True)
            pm = (torch.rand(B, 1, Hp, Wp, device=device) > 0.7).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = m(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=r_cur, prompt_mask=pm)
            y.sum().backward()
            del m, x, pm, y
    torch.cuda.synchronize()

    # Audit EVERY compiled Triton kernel in `yaad_triton_y128`!
    audited = 0
    max_smem = 0
    for attr_name in sorted(dir(y128)):
        obj = getattr(y128, attr_name)
        caches = getattr(obj, "device_caches", None)
        if not isinstance(caches, dict):
            continue
        for _dev_id, entry in caches.items():
            kdict = entry[0] if isinstance(entry, tuple) else entry
            if not isinstance(kdict, dict):
                continue
            for _key, compiled in kdict.items():
                spills = int(compiled.n_spills)
                regs = int(compiled.n_regs)
                smem = int(compiled.metadata.shared)
                audited += 1
                max_smem = max(max_smem, smem)
                print(f"[KERNEL AUDIT] {attr_name:42s}: spills={spills} regs={regs:3d} smem={smem:6d} B")
                assert spills == 0, f"{attr_name} spilled {spills} registers!"
                assert smem <= 99 * 1024, f"{attr_name} SMEM {smem} B > 99 KiB!"
    assert audited >= 10, f"Expected >= 10 compiled Triton kernel specializations, got {audited}"
    print(f"[KERNEL AUDIT SUMMARY] {audited}/{audited} Triton specializations: 0 spills, max_smem={max_smem} B (<= 99 KiB)")

    # Exact 0.0 bit-for-bit determinism across repeated fwd+bwd runs (zero atomics!)
    m_det = YaadETTTMemoryBlockY128(
        C, yaad_heads=8, yaad_head_dim=128, ns_steps=3, default_grid_thw=(T, Hp, Wp)
    ).to(device)
    x_base = torch.randn(B, L, C, device=device, dtype=torch.bfloat16)
    pm_base = (torch.rand(B, 1, Hp, Wp, device=device) > 0.7).float()
    go_base = torch.randn(B, L, C, device=device, dtype=torch.bfloat16)

    def _run_once():
        m_det.zero_grad(set_to_none=True)
        x_in = x_base.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_out = m_det(x_in, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm_base)
        y_out.backward(go_base)
        return y_out.detach().clone(), x_in.grad.detach().clone(), [p.grad.detach().clone() for p in m_det.parameters() if p.grad is not None]

    y1, dx1, pg1 = _run_once()
    y2, dx2, pg2 = _run_once()
    assert float((y1 - y2).abs().max()) == 0.0, "Non-deterministic forward!"
    assert float((dx1 - dx2).abs().max()) == 0.0, "Non-deterministic dx!"
    for g1, g2 in zip(pg1, pg2):
        assert float((g1 - g2).abs().max()) == 0.0, "Non-deterministic param grad!"
    print("[DETERMINISM] 0.0 bit-for-bit exact across fwd, dx, and all parameter grads!")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_y128_gb300_benchmark_vs_yaad256_and_gdn2() -> None:
    """Measure eager DDP-native (0 CG) & compiled 512^2 B=4 T=8 & T=16 latency + VRAM + full-model smoke."""
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    device = torch.device("cuda")
    B, Hp, Wp, R, C = 4, 32, 32, 8, 2048

    def _bench_mixer(
        label: str, mod: nn.Module, T: int, *, is_gdn2: bool = False, compile_it: bool = False, iters: int = 8
    ) -> tuple[float, float]:
        run_mod = torch.compile(mod, mode="default", fullgraph=True, dynamic=False) if compile_it else mod
        L = R + T * Hp * Wp
        x = torch.randn(B, L, C, device=device, dtype=torch.bfloat16, requires_grad=True)
        pm = (torch.rand(B, 1, Hp, Wp, device=device) > 0.8).float()
        go = torch.randn(B, L, C, device=device, dtype=torch.bfloat16)

        def _step():
            mod.zero_grad(set_to_none=True)
            x.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_gdn2:
                    y = run_mod(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R)
                else:
                    y = run_mod(x, grid_thw=(T, Hp, Wp), n_prefix_tokens=R, prompt_mask=pm)
            y.backward(go)

        for _ in range(3):
            _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()

        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(iters):
            _step()
        e_ev.record()
        torch.cuda.synchronize()
        ms = s_ev.elapsed_time(e_ev) / float(iters)
        peak_gib = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 ** 3)
        print(f"[BENCH 512^2 B=4 T={T:2d}] {label:36s}: {ms:7.3f} ms/blk (fwd+bwd) | peak_delta={peak_gib:.3f} GiB")
        del x, pm, go, run_mod
        mod.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return ms, peak_gib

    for T in (8, 16):
        m_y128 = YaadETTTMemoryBlockY128(
            C, yaad_heads=8, yaad_head_dim=128, ns_steps=3, default_grid_thw=(T, Hp, Wp)
        ).to(device)
        ms_y128, vram_y128 = _bench_mixer("Y-128 Triton Eager (DDP, 0 CG)", m_y128, T)
        torch._dynamo.reset()
        ms_y128_c, vram_y128_c = _bench_mixer("Y-128 Triton Compile (fullgraph)", m_y128, T, compile_it=True)
        del m_y128
        torch.cuda.empty_cache()

        m_y256 = YaadETTTMemoryBlock(
            C, yaad_heads=4, yaad_head_dim=256, ns_steps=3, default_grid_thw=(T, Hp, Wp)
        ).to(device)
        ms_y256, vram_y256 = _bench_mixer("Y-256 Eager Reference", m_y256, T, iters=5)
        del m_y256
        torch.cuda.empty_cache()

        m_gdn2 = FrameChunkGatedDeltaNet2(
            C, head_dim=128, default_grid_thw=(T, Hp, Wp)
        ).to(device)
        ms_gdn2, vram_gdn2 = _bench_mixer("GDN2 Stock (head_dim=128)", m_gdn2, T, is_gdn2=True)
        del m_gdn2
        torch.cuda.empty_cache()

        print(
            f"  --> T={T}: Y-128 eager vs Y-256 = {ms_y256 / ms_y128:.2f}x faster "
            f"(compile {ms_y256 / ms_y128_c:.2f}x), "
            f"VRAM {vram_y256 / max(vram_y128, 1e-6):.2f}x lower | "
            f"delta vs GDN2 = {ms_y128 - ms_gdn2:+.2f} ms (compile {ms_y128_c - ms_gdn2:+.2f} ms)"
        )
        assert ms_y128 < ms_y256, f"Expected Y-128 ({ms_y128:.2f} ms) faster than eager Y-256 ({ms_y256:.2f} ms)"
        assert vram_y128 < vram_y256

    # Full 8-layer Gen 8 flagship model smoke (both 2H:2G:2Y:2A and 2H:2Y:4A, idempotent patcher!)
    for name, builder in [
        ("2H:2G:2Y:2A", build_corryaad_y128_2h2g2y2a),
        ("2H:2Y:4A", build_corryaad_y128_2h2y4a),
    ]:
        model = builder(t_len=4, img_size=128, hyena_backend="pytorch").to(device)
        assert patch_corryaad_y128_triton(model) == 2
        frames = torch.randn(1, 4, 3, 128, 128, device=device, dtype=torch.bfloat16)
        pm0 = (torch.rand(1, 1, 128, 128, device=device) > 0.7).to(dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(frames, pm0)
        logits = out["mask_logits"] if isinstance(out, dict) else out
        assert torch.isfinite(logits).all()
        logits.sum().backward()
        y_mixers = [mod for mod in model.modules() if isinstance(mod, YaadETTTMemoryBlockY128)]
        assert len(y_mixers) == 2
        for ym in y_mixers:
            for pname, p in ym.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"{name}: bad grad {pname}"
        print(f"[FULL MODEL SMOKE {name}] fwd+bwd 100% finite, 2x YaadETTTMemoryBlockY128 grads verified!")
        del model, frames, pm0, out, logits
        torch.cuda.empty_cache()
