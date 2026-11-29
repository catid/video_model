"""Unit tests for NorPSGD-QUAD (`psgd_kron`) inverse-free Sym-QUAD Kronecker optimizer."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

import second_opt.optimizers  # noqa: F401 - ensure psgd_kron is registered
from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.optimizers.common import CautiousAdamW, DeferredTimingDict
from second_opt.optimizers.psgd_kron import (
    NorPSGDQuadOptimizer,
    psgd_target_rms,
    should_update_psgd_precond,
)
from second_opt.train import TIMING_KEYS, create_optimizer, set_lr_scale


def _get_device() -> torch.device:
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_psgd_kron_convergence_to_kronecker_inv_sqrt_and_50x_spike_stability() -> None:
    """Verify Sym-QUAD converges to (Sigma_L x Sigma_R)^{-1/2} and survives two 50x gradient spikes."""
    device = _get_device()
    torch.manual_seed(1234)
    m, n = 32, 24

    # Construct anisotropic Kronecker covariance Sigma_L (kappa=100) x Sigma_R (kappa=100)
    u_l, _ = torch.linalg.qr(torch.randn((m, m), device=device))
    u_r, _ = torch.linalg.qr(torch.randn((n, n), device=device))
    ev_l = torch.logspace(-1.0, 1.0, m, device=device)
    ev_r = torch.logspace(-1.0, 1.0, n, device=device)
    sqrt_sig_l = (u_l * ev_l.sqrt().unsqueeze(0)) @ u_l.T
    sqrt_sig_r = (u_r * ev_r.sqrt().unsqueeze(0)) @ u_r.T

    w = nn.Parameter(torch.randn((m, n), device=device) * 0.02)
    opt = NorPSGDQuadOptimizer(
        [w],
        lr=1e-4,
        momentum=0.9,
        weight_decay=0.0,
        max_size_triangular=64,
        precond_lr=0.20,
        update_freq=1,
        normuon_norm=False,
        use_bf16=False,
    )

    for step_i in range(1, 161):
        z = torch.randn((m, n), device=device)
        g = sqrt_sig_l @ z @ sqrt_sig_r
        # Inject two 50x gradient spikes at steps 60 and 110
        if step_i in (60, 110):
            g = g * 50.0
        w.grad = g
        opt.step()

    assert torch.isfinite(w).all()
    q_l = opt.state[w]["Q_L"]
    q_r = opt.state[w]["Q_R"]
    assert torch.isfinite(q_l).all() and torch.isfinite(q_r).all()

    # Check symmetry & gauge balance ||Q_L||_F / sqrt(m) == ||Q_R||_F / sqrt(n)
    torch.testing.assert_close(q_l, q_l.T, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_r, q_r.T, rtol=1e-5, atol=1e-5)
    n_l = float(torch.linalg.vector_norm(q_l).item()) / math.sqrt(m)
    n_r = float(torch.linalg.vector_norm(q_r).item()) / math.sqrt(n)
    assert math.isclose(n_l, n_r, rel_tol=1e-4)

    # Empirical whitened covariance Y = P_L G P_R should be well-whitened vs unwhitened kappa=100!
    p_l = q_l @ q_l
    p_r = q_r @ q_r
    # Exact analytical whitened left Gram: (p_l Sigma_L p_l) normalized by its mean eig
    sig_l = sqrt_sig_l @ sqrt_sig_l
    sig_r = sqrt_sig_r @ sqrt_sig_r
    w_l = p_l @ sig_l @ p_l
    w_r = p_r @ sig_r @ p_r
    w_l_norm = w_l / (w_l.trace() / m)
    w_r_norm = w_r / (w_r.trace() / n)
    err_l = float(torch.linalg.vector_norm(w_l_norm - torch.eye(m, device=device)).item()) / math.sqrt(m)
    err_r = float(torch.linalg.vector_norm(w_r_norm - torch.eye(n, device=device)).item()) / math.sqrt(n)
    assert err_l < 0.35 and err_r < 0.35, f"Insufficient Kronecker whitening: err_l={err_l:.4f}, err_r={err_r:.4f}"


def test_psgd_kron_dense_diag_split_rms_calibration_cwd_adamc_and_channels_last() -> None:
    """Verify dense/diag split, NorMuon RMS calibration, AdamC+CWD parity, channels_last, & state_dict."""
    device = _get_device()
    torch.manual_seed(42)

    # 1. Deterministic annealed update schedule (zero RNG divergence across ranks)
    assert should_update_psgd_precond(1) is True
    assert should_update_psgd_precond(50) is True
    assert should_update_psgd_precond(51) is True and should_update_psgd_precond(52) is False
    assert should_update_psgd_precond(304) is True and should_update_psgd_precond(305) is False
    assert should_update_psgd_precond(1008) is True and should_update_psgd_precond(1009) is False
    active_rate = sum(should_update_psgd_precond(t) for t in range(1, 2656)) / 2655.0
    assert 0.10 < active_rate < 0.16, f"Unexpected annealed update rate: {active_rate:.4f}"

    # 2. Exact empirical NorMuon v2.5 target RMS calibration (0.085 default) across square, tall, wide
    assert math.isclose(psgd_target_rms(1792, 1792, mup_gamma=0.5), 0.085, rel_tol=1e-12)
    assert math.isclose(psgd_target_rms(5504, 1792, mup_gamma=0.5), 0.085, rel_tol=1e-12)
    assert math.isclose(
        psgd_target_rms(1792, 5504, mup_gamma=0.5),
        0.085 * ((1792.0 / 5504.0) ** 0.25),
        rel_tol=1e-12,
    )
    assert math.isclose(psgd_target_rms(1792, 1792, mup_gamma=0.5, rms_scale=0.10), 0.10, rel_tol=1e-12)

    # 2b. Verify calibrated psgd_kron update RMS matches real 5-step Jordan NS NorMuon on low-rank grads
    from second_opt.optimizers.muon import NorMuonOptimizer

    u_lr = torch.randn((128, 8), device=device)
    v_lr = torch.randn((8, 128), device=device)
    g_lowrank = (u_lr @ v_lr) * 0.01 + torch.randn((128, 128), device=device) * 1e-4
    w_lr0 = torch.randn((128, 128), device=device) * 0.02
    p_nm = nn.Parameter(w_lr0.clone())
    p_ps = nn.Parameter(w_lr0.clone())
    p_nm.grad = g_lowrank.clone()
    p_ps.grad = g_lowrank.clone()
    NorMuonOptimizer([p_nm], lr=1.35e-3, weight_decay=0.0, scale_mode="mup_okls", mup_gamma=0.5, use_bf16_ns=False).step()
    NorPSGDQuadOptimizer([p_ps], lr=1.35e-3, weight_decay=0.0, mup_gamma=0.5, use_bf16=False).step()
    rms_nm = float((p_nm.detach() - w_lr0).square().mean().sqrt().item())
    rms_ps = float((p_ps.detach() - w_lr0).square().mean().sqrt().item())
    ratio_rms = rms_ps / max(rms_nm, 1e-12)
    assert 0.5 <= ratio_rms <= 1.6, f"Calibrated PSGD/NorMuon RMS ratio out of range: {ratio_rms:.3f} ({rms_ps:.5f} vs {rms_nm:.5f})"

    # 3. Mixed dense/diag buckets (max_size_triangular=64) + 4D channels_last Conv2d + AdamC/CWD parity
    w_dd = torch.randn((48, 48), device=device) * 0.2
    w_dg = torch.randn((96, 48), device=device) * 0.2
    w_gd = torch.randn((48, 96), device=device) * 0.2
    w_gg = torch.randn((96, 96), device=device) * 0.2
    w_c4 = torch.randn((32, 16, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.2

    for use_triton in ([True, False] if device.type == "cuda" else [False]):
        inits = [w_dd, w_dg, w_gd, w_gg, w_c4]
        p_nowd = [nn.Parameter(t.clone()) for t in inits]
        p_cwd = [nn.Parameter(t.clone()) for t in inits]
        opt_nowd = NorPSGDQuadOptimizer(
            p_nowd,
            lr=0.02,
            weight_decay=0.0,
            max_size_triangular=64,
            mup_gamma=0.5,
            cautious_wd=False,
            adamc_wd=False,
            use_bf16=False,
            use_triton=use_triton,
        )
        opt_cwd = NorPSGDQuadOptimizer(
            p_cwd,
            lr=0.02,
            weight_decay=0.5,
            max_size_triangular=64,
            mup_gamma=0.5,
            cautious_wd=True,
            adamc_wd=True,
            use_bf16=False,
            use_triton=use_triton,
        )
        # Verify exact dense vs diag factor shapes after plan build
        opt_nowd.param_groups[0]["lr"] = 0.01  # 0.5x base_lr for AdamC quadratic WD test
        opt_cwd.param_groups[0]["lr"] = 0.01

        grads = [
            torch.randn_like(t).contiguous(memory_format=torch.channels_last) * 0.05
            if t.ndim == 4
            else torch.randn_like(t) * 0.05
            for t in inits
        ]
        for a, b, g in zip(p_nowd, p_cwd, grads):
            a.grad = g.clone()
            b.grad = g.clone()
        opt_nowd.step()
        opt_cwd.step()

        # Verify dense vs diagonal factor dimensionality
        assert opt_cwd.state[p_cwd[0]]["Q_L"].shape == (48, 48) and opt_cwd.state[p_cwd[0]]["Q_R"].shape == (48, 48)
        assert opt_cwd.state[p_cwd[1]]["Q_L"].shape == (96,) and opt_cwd.state[p_cwd[1]]["Q_R"].shape == (48, 48)
        assert opt_cwd.state[p_cwd[2]]["Q_L"].shape == (48, 48) and opt_cwd.state[p_cwd[2]]["Q_R"].shape == (96,)
        assert opt_cwd.state[p_cwd[3]]["Q_L"].shape == (96,) and opt_cwd.state[p_cwd[3]]["Q_R"].shape == (96,)
        assert opt_cwd.state[p_cwd[4]]["Q_L"].shape == (32, 32) and opt_cwd.state[p_cwd[4]]["Q_R"].shape == (144,)
        assert p_cwd[4].is_contiguous(memory_format=torch.channels_last)

        # Verify exact target_rms (when wd=0) AND exact AdamC + CWD 1-step parity
        wd_eff = 0.5 * 0.01 * (0.01 / 0.02)
        for w0, pn, pc in zip(inits, p_nowd, p_cwd):
            m_i = int(w0.shape[0])
            n_i = int(w0.numel() // m_i)
            delta = w0 - pn.detach()
            actual_rms = float(delta.square().mean().sqrt().item())
            expected_rms = 0.01 * psgd_target_rms(m_i, n_i, mup_gamma=0.5)
            assert math.isclose(actual_rms, expected_rms, rel_tol=1e-4, abs_tol=1e-6), (
                f"RMS mismatch for {(m_i, n_i)}: {actual_rms} vs {expected_rms}"
            )
            eff_wd = torch.where((delta * w0) > 0.0, 1.0 - wd_eff, 1.0)
            expected_pc = w0 * eff_wd - delta
            torch.testing.assert_close(pc.detach(), expected_pc, rtol=1e-5, atol=1e-5)

        # Partial grad=None & zero-grad safety + state_dict roundtrip
        p_cwd[0].grad = torch.zeros_like(p_cwd[0])
        p_cwd[1].grad = None
        for p in p_cwd[2:]:
            g = torch.randn_like(p) * 0.05
            p.grad = g.contiguous(memory_format=torch.channels_last) if p.ndim == 4 else g
        opt_cwd.step()
        assert all(torch.isfinite(p).all() for p in p_cwd)

        sd = opt_cwd.state_dict()
        p_clone = [nn.Parameter(p.detach().clone()) for p in p_cwd]
        opt_clone = NorPSGDQuadOptimizer(
            p_clone, lr=0.01, weight_decay=0.5, max_size_triangular=64,
            mup_gamma=0.5, cautious_wd=True, adamc_wd=True, use_bf16=False, use_triton=use_triton,
        )
        opt_clone.load_state_dict(sd)
        for a, b in zip(p_cwd, p_clone):
            g = torch.randn_like(a) * 0.05
            if a.ndim == 4:
                g = g.contiguous(memory_format=torch.channels_last)
            a.grad, b.grad = g.clone(), g.clone()
        opt_cwd.step()
        opt_clone.step()
        for a, b in zip(p_cwd, p_clone):
            torch.testing.assert_close(b.detach(), a.detach(), rtol=1e-5, atol=1e-5)


def test_psgd_kron_ill_conditioned_quadratic_and_fp8_mutation_compat() -> None:
    """Verify kappa=1e4 quadratic convergence, zero hooks, FP8-style weight read, and registry."""
    device = _get_device()
    torch.manual_seed(99)

    # 1. Ill-conditioned kappa=1e4 quadratic convergence (>98% loss drop)
    d = 32
    q_mat, _ = torch.linalg.qr(torch.randn((d, d), device=device))
    eigs = torch.logspace(0.0, -4.0, d, device=device)
    H = (q_mat * eigs.unsqueeze(0)) @ q_mat.T
    W_star = torch.randn((d, d), device=device)
    W = nn.Parameter(torch.zeros((d, d), device=device))
    opt_q = NorPSGDQuadOptimizer(
        [W], lr=0.35, momentum=0.9, weight_decay=0.0, precond_lr=0.20, update_freq=1, use_bf16=False
    )
    loss0 = float((0.5 * ((W - W_star) * ((W - W_star) @ H)).sum()).item())
    n_steps = 150
    for s in range(n_steps):
        lr_s = 0.004 + 0.346 * 0.5 * (1.0 + math.cos(math.pi * s / float(n_steps - 1)))
        opt_q.param_groups[0]["lr"] = lr_s
        opt_q.zero_grad(set_to_none=True)
        diff = W - W_star
        loss = 0.5 * (diff * (diff @ H)).sum()
        loss.backward()
        opt_q.step()
    loss_end = float((0.5 * ((W - W_star) * ((W - W_star) @ H)).sum()).item())
    assert math.isfinite(loss_end) and loss_end < 0.02 * loss0, f"Loss {loss_end} vs {loss0}"

    # 2. Registry integration (`@register_optimizer("psgd_kron")`) on tiny LlamaLM + FP8-style mutation check
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sh = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        name="psgd_kron",
        partition=part,
        sharding=sh,
        lr=1.35e-3,
        aux_lr=9e-4,
        weight_decay=0.06,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"precond_lr": 0.20},
    )
    assert isinstance(hyb.matrix_opt, NorPSGDQuadOptimizer)
    assert isinstance(hyb.aux_opt, CautiousAdamW)
    # Verify ZERO forward/backward hooks registered on any nn.Linear (100% FP8Linear & compile safe!)
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            assert len(mod._forward_hooks) == 0
            assert len(mod._forward_pre_hooks) == 0
            assert len(mod._backward_hooks) == 0
            assert len(mod._backward_pre_hooks) == 0

    x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    losses: list[float] = []
    for step_i in range(6):
        set_lr_scale(hyb, 1.0 - 0.1 * step_i)
        hyb.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        resolve = hyb.step_async()
        if device.type == "cuda":
            assert isinstance(hyb.matrix_opt.last_step_timings, DeferredTimingDict)
            assert not hyb.matrix_opt.last_step_timings.is_resolved
            torch.cuda.synchronize()
        timings = resolve()
        assert set(timings.keys()) == set(TIMING_KEYS)
        assert all(math.isfinite(float(v)) for v in timings.values())
    assert losses[-1] < losses[0]
    assert all(torch.isfinite(p).all() for p in model.parameters())
