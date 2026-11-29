"""Unit tests, numerical invariant checks, and single-B300 benchmarks for OKLS optimizers.

Covers:
  1. Unbiasedness of KL-coupled Rademacher sketches Z_a Z_a^T, Z_b Z_b^T (Spec 8.2 Invariant #3).
  2. Accuracy of Scaled-CANS S^{-1/2} vs exact eigh (<2%) and It-Cancels pole approx (<1.5%).
  3. Exact Section 4.1 equation parity, AdamC quadratic LR decay scaling, and zero-grad safety.
  4. Ill-conditioned 32x32 quadratic convergence (kappa=1e4, 150 steps, Spec 8.2 Invariant #5).
  5. Single-B300 14-matrix (Llama-530M per-GPU shard) timing comparison:
     okls_eigh(T=1) vs okls_eigh(T=10) vs okls_cans(T=1) vs okls_fast(T=1).
  6. Registry integration with `second_opt.train.create_optimizer` on a `tiny` LlamaLM.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.optimizers.common import exact_eigh_power
from second_opt.optimizers.it_cancels import (
    apply_poles_left,
    batched_cholesky_inv_rankk_update_,
    batched_cholesky_inv_refresh,
    compute_rational_poles,
    estimate_max_eigenvalue,
)
from second_opt.optimizers.okls import (
    OKLS_DEFAULT_BETA1,
    OKLS_DEFAULT_BETA2,
    OKLS_DEFAULT_EPS,
    OKLS_DEFAULT_WD,
    OKLSOptimizer,
    compute_mup_shape_scale,
    compute_nesterov_variance_correction,
    init_okls_covariances,
    sample_kl_rademacher_sketches,
    scaled_cans_coupled_ns,
)
from second_opt.train import TIMING_KEYS, HybridOptimizer, create_optimizer, set_lr_scale


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _make_spd(
    shape_batch: tuple[int, ...],
    r: int,
    kappa: float,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build random SPD matrix(es) with exact log-spaced spectrum in [1/kappa, 1] and exact S^{-1/2}."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = 1
    for s in shape_batch:
        total *= s
    raw = torch.randn((total, r, r), generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(raw)
    eigs = torch.logspace(0.0, -math.log10(kappa), r, dtype=torch.float64)
    S = Q @ (eigs.unsqueeze(-1) * Q.mT)
    S = 0.5 * (S + S.mT)
    S_inv_sqrt = Q @ ((eigs**-0.5).unsqueeze(-1) * Q.mT)
    S_inv_sqrt = 0.5 * (S_inv_sqrt + S_inv_sqrt.mT)
    S = S.view(*shape_batch, r, r).to(device=device, dtype=dtype)
    S_inv_sqrt = S_inv_sqrt.view(*shape_batch, r, r).to(device=device, dtype=dtype)
    return S, S_inv_sqrt


# =============================================================================
# 1. Unbiasedness of KL-Coupled Rademacher Sketches (Spec 8.2 Invariant #3)
# =============================================================================


def test_kl_coupled_rademacher_sketches_unbiased() -> None:
    """Verify E[Z_a Z_a^T] and E[Z_b Z_b^T] match exact coupled covariances (<5% over 2000 draws)."""
    dev = _device()
    m, n = 24, 16
    q = 4
    k = 4
    n_draws = 2000

    S_a, _ = _make_spd((), m, kappa=100.0, device=dev, seed=11)
    S_b, _ = _make_spd((), n, kappa=100.0, device=dev, seed=17)

    gen_cpu = torch.Generator(device="cpu").manual_seed(23)
    G = torch.randn((m, n), generator=gen_cpu, dtype=torch.float32).to(dev)

    sigmas, weights, c0 = compute_rational_poles(0.5, 1e-4, 4.0, q=q, device=dev)
    s0_a = estimate_max_eigenvalue(S_a).clamp_min(1e-12)
    s0_b = estimate_max_eigenvalue(S_b).clamp_min(1e-12)
    P_a = batched_cholesky_inv_refresh((S_a / s0_a).unsqueeze(0), shifts=sigmas).squeeze(0)
    P_b = batched_cholesky_inv_refresh((S_b / s0_b).unsqueeze(0), shifts=sigmas).squeeze(0)
    eta_a = float(s0_a.rsqrt().item())
    eta_b = float(s0_b.rsqrt().item())

    # Exact pole operators S_a_hat^{-1/2}, S_b_hat^{-1/2}
    A_hat = apply_poles_left(P_a, weights, c0, torch.eye(m, device=dev), scale=eta_a)
    B_hat = apply_poles_left(P_b, weights, c0, torch.eye(n, device=dev), scale=eta_b)
    target_a_pole = (1.0 / n) * (G @ (B_hat @ B_hat) @ G.T)
    target_b_pole = (1.0 / m) * (G.T @ (A_hat @ A_hat) @ G)

    # Also compare against exact S^{-1} target
    S_b_inv = exact_eigh_power(S_b, -1.0, eps=0.0)
    S_a_inv = exact_eigh_power(S_a, -1.0, eps=0.0)
    target_a_exact = (1.0 / n) * (G @ S_b_inv @ G.T)
    target_b_exact = (1.0 / m) * (G.T @ S_a_inv @ G)

    # Batched 2000-draw Monte Carlo average
    draw_gen = torch.Generator(device=dev).manual_seed(12345)
    acc_a = torch.zeros((m, m), device=dev, dtype=torch.float64)
    acc_b = torch.zeros((n, n), device=dev, dtype=torch.float64)

    batch_chunk = 100
    G_rep = G.unsqueeze(0).expand(batch_chunk, m, n).contiguous()
    Pa_rep = P_a.unsqueeze(0).expand(batch_chunk, q, m, m).contiguous()
    Pb_rep = P_b.unsqueeze(0).expand(batch_chunk, q, n, n).contiguous()

    for _ in range(n_draws // batch_chunk):
        Z_a, Z_b = sample_kl_rademacher_sketches(
            G_rep,
            Pa_rep,
            Pb_rep,
            weights,
            c0,
            sketch_rank=k,
            eta_a=eta_a,
            eta_b=eta_b,
            generator=draw_gen,
        )
        acc_a += torch.bmm(Z_a, Z_a.mT).to(torch.float64).sum(dim=0)
        acc_b += torch.bmm(Z_b, Z_b.mT).to(torch.float64).sum(dim=0)

    mean_a = (acc_a / n_draws).float()
    mean_b = (acc_b / n_draws).float()

    err_a_pole = (mean_a - target_a_pole).norm() / target_a_pole.norm()
    err_b_pole = (mean_b - target_b_pole).norm() / target_b_pole.norm()
    err_a_exact = (mean_a - target_a_exact).norm() / target_a_exact.norm()
    err_b_exact = (mean_b - target_b_exact).norm() / target_b_exact.norm()

    assert err_a_pole.item() < 0.05, f"Z_a pole unbiasedness error too high: {err_a_pole.item():.4f}"
    assert err_b_pole.item() < 0.05, f"Z_b pole unbiasedness error too high: {err_b_pole.item():.4f}"
    assert err_a_exact.item() < 0.05, f"Z_a exact S^-1 error too high: {err_a_exact.item():.4f}"
    assert err_b_exact.item() < 0.05, f"Z_b exact S^-1 error too high: {err_b_exact.item():.4f}"


# =============================================================================
# 2. Accuracy of Scaled-CANS (<2%) and It-Cancels Rational Pole Approx (<1.5%)
# =============================================================================


@pytest.mark.parametrize("kappa", [10.0, 100.0, 1000.0, 1e4])
def test_scaled_cans_accuracy_vs_eigh(kappa: float) -> None:
    """Verify official 10-step Scaled-CANS matches exact eigh S^{-1/2} within <2%."""
    dev = _device()
    S, exact = _make_spd((4,), 128, kappa=kappa, device=dev, seed=42)
    approx = scaled_cans_coupled_ns(S)

    assert approx.shape == S.shape
    assert approx.dtype == S.dtype
    assert torch.isfinite(approx).all()

    sym_err = (approx - approx.mT).norm(dim=(-2, -1)) / approx.norm(dim=(-2, -1))
    assert sym_err.max().item() < 1e-6

    evals = torch.linalg.eigvalsh(approx)
    assert (evals > 0.0).all(), f"Scaled-CANS lost SPD at kappa={kappa}: min_eig={evals.min().item()}"

    rel_err = (approx - exact).norm(dim=(-2, -1)) / exact.norm(dim=(-2, -1))
    assert rel_err.max().item() < 0.02, (
        f"Scaled-CANS rel_err={rel_err.max().item():.4e} >= 2% at kappa={kappa}"
    )


def test_scaled_cans_cpu_and_2d_support() -> None:
    """Verify Scaled-CANS works identically on CPU and for unbatched 2D inputs."""
    S, exact = _make_spd((), 48, kappa=500.0, device=torch.device("cpu"), seed=7)
    approx = scaled_cans_coupled_ns(S)
    assert approx.shape == (48, 48)
    assert torch.isfinite(approx).all()
    rel_err = (approx - exact).norm() / exact.norm()
    assert rel_err.item() < 0.02


def test_it_cancels_pole_approximation_accuracy_over_25_step_ema() -> None:
    """Verify It-Cancels 4-pole S^{-1/2} matches exact eigh within <1.5% across 25 EMA steps."""
    dev = _device()
    B, r, q, k = 3, 96, 4, 4
    beta2 = OKLS_DEFAULT_BETA2

    # Build initial SPD covariances with kappa=1e3 (so S/s0 lies cleanly in [1e-4, 4.0] across 25 steps)
    S, _ = _make_spd((B,), r, kappa=1000.0, device=dev, seed=101)
    sigmas, weights, c0 = compute_rational_poles(0.5, 1e-4, 4.0, q=q, device=dev)
    assert (sigmas > 0).all() and (weights > 0).all() and c0 >= 0.0

    # Refresh at step 0 using exact max-eig anchor (or O(r^2) upper bound)
    s0 = estimate_max_eigenvalue(S).clamp_min(1e-12)
    P = batched_cholesky_inv_refresh(S / s0[:, None, None], shifts=sigmas)
    S_tracked = S.clone()

    eye_b = torch.eye(r, device=dev, dtype=torch.float32).unsqueeze(0).expand(B, r, r).contiguous()
    gen = torch.Generator(device=dev).manual_seed(314)

    for dt in range(1, 26):
        Z = torch.randn((B, r, k), device=dev, generator=gen) * (0.3 / math.sqrt(r))
        S_tracked = 0.5 * (
            beta2 * S_tracked + (1.0 - beta2) * torch.bmm(Z, Z.mT)
            + (beta2 * S_tracked + (1.0 - beta2) * torch.bmm(Z, Z.mT)).mT
        )
        gamma_dt = (1.0 - beta2) * (beta2 ** (-dt))
        Z_scaled = Z * torch.sqrt(gamma_dt / s0)[:, None, None]
        batched_cholesky_inv_rankk_update_(P, Z_scaled)

    eta = s0.rsqrt() * (beta2 ** (-0.5 * 25))
    approx = apply_poles_left(P, weights, c0, eye_b, scale=eta)
    exact = exact_eigh_power(S_tracked, -0.5, eps=0.0)

    sym_err = (approx - approx.mT).norm(dim=(-2, -1)) / approx.norm(dim=(-2, -1))
    assert sym_err.max().item() < 1e-5

    evals = torch.linalg.eigvalsh(approx)
    assert (evals > 0.0).all(), "Rational pole S^{-1/2} must be strictly SPD"

    rel_err = (approx - exact).norm(dim=(-2, -1)) / exact.norm(dim=(-2, -1))
    assert rel_err.max().item() < 0.015, (
        f"It-Cancels 25-step pole rel_err={rel_err.max().item():.4e} >= 1.5%"
    )

    # Guaranteed descent direction <G, S_a^{-1/2} G S_b^{-1/2}> > 0
    G = torch.randn((r, r), device=dev, generator=gen)
    Y = apply_poles_left(P[0], weights, c0, G, scale=float(eta[0].item()))
    U = apply_poles_left(P[1], weights, c0, Y.T, scale=float(eta[1].item())).T
    assert float((G * U).sum().item()) > 0.0


# =============================================================================
# 3. Exact Section 4.1 Equation Parity, AdamC Scaling & Zero-Grad Safety
# =============================================================================


def test_okls_exact_equations_and_adamc_decay_parity() -> None:
    """Verify OKLSOptimizer(decomp_mode='eigh', update_freq=1) matches Section 4.1 formulas."""
    dev = _device()
    m, n = 20, 14
    peak_lr = 0.08
    beta1 = OKLS_DEFAULT_BETA1
    beta2 = OKLS_DEFAULT_BETA2
    eps = OKLS_DEFAULT_EPS
    wd = OKLS_DEFAULT_WD

    gen = torch.Generator(device="cpu").manual_seed(99)
    W0 = torch.randn((m, n), generator=gen, dtype=torch.float32) * 0.1

    W_opt = nn.Parameter(W0.clone().to(dev))
    opt = OKLSOptimizer(
        [W_opt],
        lr=peak_lr,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=wd,
        decomp_mode="eigh",
        update_freq=1,
    )

    # Reference trajectory directly from Spec Section 4.1 Steps 1-5
    W_ref = W0.clone().to(dev)
    M_ref = torch.zeros_like(W_ref)
    S_a_ref: torch.Tensor | None = None
    S_b_ref: torch.Tensor | None = None
    P_a_ref: torch.Tensor | None = None
    P_b_ref: torch.Tensor | None = None
    c_mom = compute_nesterov_variance_correction(beta1)
    s_shape = compute_mup_shape_scale(m, n)

    lr_scales = [0.2, 0.5, 1.0, 0.9, 0.7, 0.5, 0.3, 0.1]
    for step_idx, sc in enumerate(lr_scales):
        cur_lr = peak_lr * sc
        opt.param_groups[0]["lr"] = cur_lr
        G = torch.randn((m, n), generator=gen, dtype=torch.float32).to(dev) * 0.25
        W_opt.grad = G.clone()
        timings = opt.step()

        assert set(timings.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
        assert opt.last_step_timings == timings
        assert all(v >= 0.0 and math.isfinite(v) for v in timings.values())

        # Reference step
        if step_idx == 0:
            S_a_ref, S_b_ref = init_okls_covariances(G, eps=eps)
            P_a_ref = exact_eigh_power(S_a_ref, -0.5, eps=eps)
            P_b_ref = exact_eigh_power(S_b_ref, -0.5, eps=eps)
        assert S_a_ref is not None and S_b_ref is not None
        assert P_a_ref is not None and P_b_ref is not None

        M_ref = beta1 * M_ref + (1.0 - beta1) * G
        N_ref = beta1 * M_ref + (1.0 - beta1) * G

        GPb = G @ P_b_ref
        PaG = P_a_ref @ G
        S_a_ref = beta2 * S_a_ref + ((1.0 - beta2) / n) * (GPb @ GPb.T)
        S_a_ref = 0.5 * (S_a_ref + S_a_ref.T) + eps * torch.eye(m, device=dev)
        S_b_ref = beta2 * S_b_ref + ((1.0 - beta2) / m) * (PaG.T @ PaG)
        S_b_ref = 0.5 * (S_b_ref + S_b_ref.T) + eps * torch.eye(n, device=dev)

        P_a_ref = exact_eigh_power(S_a_ref, -0.5, eps=eps)
        P_b_ref = exact_eigh_power(S_b_ref, -0.5, eps=eps)

        U_ref = P_a_ref @ N_ref @ P_b_ref
        wd_eff = wd * cur_lr * (cur_lr / peak_lr)
        W_ref = (1.0 - wd_eff) * W_ref - cur_lr * c_mom * s_shape * U_ref

    rel_diff = (W_opt.detach() - W_ref).norm() / W_ref.norm().clamp_min(1e-12)
    assert rel_diff.item() < 1e-5, f"Reference OKLS parity mismatch: rel_diff={rel_diff.item():.3e}"


@pytest.mark.parametrize("mode", ["eigh", "cans", "it_cancels"])
def test_okls_zero_gradient_step0_safety(mode: str) -> None:
    """Verify all three OKLS modes remain finite when step-0 gradient is identically zero."""
    dev = _device()
    W = nn.Parameter(torch.randn((16, 12), device=dev) * 0.1)
    opt = OKLSOptimizer([W], lr=0.05, decomp_mode=mode)

    W.grad = torch.zeros_like(W)
    opt.step()
    assert torch.isfinite(W).all()

    W.grad = torch.randn_like(W) * 0.2
    opt.step()
    assert torch.isfinite(W).all()


@pytest.mark.parametrize("mode", ["eigh", "cans", "it_cancels"])
def test_okls_bf16_params_and_partial_grads(mode: str) -> None:
    """Verify BF16 weights and partial None-grad buckets work cleanly across all modes."""
    dev = _device()
    w1 = nn.Parameter(torch.randn((16, 16), device=dev, dtype=torch.bfloat16) * 0.05)
    w2 = nn.Parameter(torch.randn((16, 16), device=dev, dtype=torch.bfloat16) * 0.05)
    opt = OKLSOptimizer([w1, w2], lr=0.05, decomp_mode=mode, update_freq=1, refresh_freq=3)

    # Step 0: both active
    w1.grad = torch.randn_like(w1) * 0.1
    w2.grad = torch.randn_like(w2) * 0.1
    opt.step()
    assert torch.isfinite(w1).all() and torch.isfinite(w2).all()

    # Step 1: only w1 has grad, w2.grad is None -> w2 must remain untouched
    w2_before = w2.detach().clone()
    w1_before = w1.detach().clone()
    w1.grad = torch.randn_like(w1) * 0.1
    w2.grad = None
    opt.step()
    assert torch.equal(w2.detach(), w2_before), f"{mode} modified a parameter with grad=None"
    assert not torch.equal(w1.detach(), w1_before), f"{mode} failed to update active BF16 param"
    assert torch.isfinite(w1).all()


def test_okls_fast_deterministic_sketch_seed() -> None:
    """Verify two okls_fast instances with identical sketch_seed stay bitwise identical."""
    dev = _device()
    torch.manual_seed(123)
    w0 = torch.randn((32, 24), device=dev) * 0.05
    grads = [torch.randn((32, 24), device=dev) * 0.1 for _ in range(6)]

    wa = nn.Parameter(w0.clone())
    wb = nn.Parameter(w0.clone())
    opt_a = OKLSOptimizer([wa], lr=0.05, decomp_mode="it_cancels", sketch_seed=2026)
    opt_b = OKLSOptimizer([wb], lr=0.05, decomp_mode="it_cancels", sketch_seed=2026)

    for g in grads:
        wa.grad = g.clone()
        wb.grad = g.clone()
        opt_a.step()
        opt_b.step()

    assert torch.equal(wa.detach(), wb.detach()), "Identical sketch_seed must stay bitwise equal"


# =============================================================================
# 4. Ill-Conditioned 32x32 Quadratic Convergence (Spec 8.2 Invariant #5)
# =============================================================================


def test_okls_ill_conditioned_32x32_quadratic_convergence() -> None:
    """All OKLS variants reduce kappa=1e4 32x32 quadratic loss by >99.9% and match within 1.5x."""
    dev = _device()
    r = 32
    steps = 150

    # H_L, H_R each have kappa = 100 -> Kronecker Hessian H_R (x) H_L has kappa = 1e4
    H_L, _ = _make_spd((), r, kappa=100.0, device=dev, seed=201)
    H_R, _ = _make_spd((), r, kappa=100.0, device=dev, seed=202)
    gen = torch.Generator(device="cpu").manual_seed(203)
    W_star = torch.randn((r, r), generator=gen, dtype=torch.float32).to(dev)
    W_init = torch.randn((r, r), generator=gen, dtype=torch.float32).to(dev)

    def quad_loss(W: torch.Tensor) -> torch.Tensor:
        D = W - W_star
        return 0.5 * (D * (H_L @ D @ H_R)).sum()

    init_loss = float(quad_loss(W_init).item())

    configs = {
        "okls_eigh_t1": dict(decomp_mode="eigh", update_freq=1),
        "okls_eigh_t10": dict(decomp_mode="eigh", update_freq=10),
        "okls_cans": dict(decomp_mode="cans", update_freq=1),
        "okls_fast": dict(decomp_mode="it_cancels", q_poles=4, sketch_rank=4, refresh_freq=25),
    }

    final_losses: dict[str, float] = {}
    base_lr = 0.45

    for name, cfg in configs.items():
        W = nn.Parameter(W_init.clone())
        opt = OKLSOptimizer(
            [W],
            lr=base_lr,
            beta1=0.9,
            beta2=0.95,
            eps=1e-9,
            weight_decay=0.0,
            sketch_seed=777,
            **cfg,
        )
        for step in range(steps):
            # Cosine LR decay from base_lr down to 0.02 * base_lr so scale-invariant OKLS settles smoothly
            progress = step / float(steps)
            scale = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = base_lr * scale
            opt.zero_grad(set_to_none=True)
            loss = quad_loss(W)
            assert torch.isfinite(loss), f"{name} produced non-finite loss at step {step}"
            loss.backward()
            opt.step()
            assert torch.isfinite(W).all(), f"{name} produced non-finite weights at step {step}"

        fin = float(quad_loss(W).item())
        final_losses[name] = fin
        reduction = 1.0 - fin / init_loss
        print(f"  [{name:14s}] init={init_loss:.4e} -> final={fin:.4e} (reduction={reduction*100:.4f}%)")
        assert reduction > 0.999, f"{name} reduced loss by only {reduction*100:.3f}% (<99.9%)"

    # All variants must match exact okls_eigh_t1 within 1.5x (or both achieve ultra-low < 1e-6 * init_loss)
    ref_loss = final_losses["okls_eigh_t1"]
    for name in ("okls_eigh_t10", "okls_cans", "okls_fast"):
        ratio = max(final_losses[name], 1e-12) / max(ref_loss, 1e-12)
        if final_losses[name] > 1e-6 * init_loss or ref_loss > 1e-6 * init_loss:
            assert ratio <= 1.5, (
                f"{name} final_loss={final_losses[name]:.4e} exceeds 1.5x of "
                f"okls_eigh_t1={ref_loss:.4e} (ratio={ratio:.2f}x)"
            )


# =============================================================================
# 5. Single-B300 14-Matrix Llama-530M Per-GPU Shard Timing Benchmark
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for B300 timing benchmark")
def test_b300_14_matrix_step_timing_comparison() -> None:
    """Compare single-B300 14-matrix step timings: eigh(T=1), eigh(T=10), cans(T=1), it_cancels(T=1)."""
    dev = torch.device("cuda")
    # Match production train.py TF32 configuration (it_cancels internally disables TF32 where required)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    try:
        # Exact 530M Llama 2-layer per-GPU shard: 22x1536 + 6x4096 factors
        shapes = [(1536, 1536)] * 8 + [(4096, 1536)] * 4 + [(1536, 4096)] * 2

        def bench_variant(
            label: str,
            *,
            decomp_mode: str,
            update_freq: int,
            warmup_steps: int,
            measure_steps: int,
        ) -> dict[str, float]:
            torch.manual_seed(0)
            params = [
                nn.Parameter(torch.randn(s, device=dev, dtype=torch.float32) * 0.02) for s in shapes
            ]
            opt = OKLSOptimizer(
                params,
                lr=0.06,
                decomp_mode=decomp_mode,
                update_freq=update_freq,
                q_poles=4,
                sketch_rank=4,
                refresh_freq=25,
            )
            # Pre-generate a small pool of synthetic gradients so timing excludes randn() overhead
            grad_pool = [
                [torch.randn(s, device=dev, dtype=torch.float32) * 0.05 for s in shapes]
                for _ in range(4)
            ]

            for s_idx in range(warmup_steps):
                grads = grad_pool[s_idx % len(grad_pool)]
                for p, g in zip(params, grads):
                    p.grad = g
                opt.step()

            stats_list: list[float] = []
            decomp_list: list[float] = []
            apply_list: list[float] = []

            for s_idx in range(measure_steps):
                grads = grad_pool[(warmup_steps + s_idx) % len(grad_pool)]
                for p, g in zip(params, grads):
                    p.grad = g
                t = opt.step()
                stats_list.append(t["stats_ms"])
                decomp_list.append(t["decomp_ms"])
                apply_list.append(t["apply_ms"])

            mean_stats = sum(stats_list) / len(stats_list)
            mean_decomp = sum(decomp_list) / len(decomp_list)
            mean_apply = sum(apply_list) / len(apply_list)
            mean_total = mean_stats + mean_decomp + mean_apply

            assert all(torch.isfinite(p).all() for p in params), f"{label} produced non-finite weights"
            return {
                "stats_ms": mean_stats,
                "decomp_ms": mean_decomp,
                "apply_ms": mean_apply,
                "total_ms": mean_total,
                "steady_decomp_ms": sorted(decomp_list)[len(decomp_list) // 2],
                "max_decomp_ms": max(decomp_list),
            }

        # Measure full periodic cycles:
        #   eigh T=1: 5 steps (every step is identical)
        #   eigh T=10: 20 steps (exact 2 full cycles of 10)
        #   cans T=1: 10 steps (every step is identical)
        #   it_cancels T=1: 25 steps (exact 1 full cycle: 24 steady-state Triton + 1 Cholesky refresh)
        r_eigh_t1 = bench_variant(
            "okls_eigh(T=1)", decomp_mode="eigh", update_freq=1, warmup_steps=2, measure_steps=5
        )
        r_eigh_t10 = bench_variant(
            "okls_eigh(T=10)", decomp_mode="eigh", update_freq=10, warmup_steps=11, measure_steps=20
        )
        r_cans = bench_variant(
            "okls_cans(T=1)", decomp_mode="cans", update_freq=1, warmup_steps=3, measure_steps=10
        )
        r_fast = bench_variant(
            "okls_fast(T=1)", decomp_mode="it_cancels", update_freq=1, warmup_steps=5, measure_steps=25
        )

        print(
            "\n=== Single-B300 14-Matrix OKLS Timing Comparison "
            "(8x1536^2 + 4x4096x1536 + 2x1536x4096, TF32=True) ==="
        )
        for name, res in [
            ("okls_eigh (T=1) ", r_eigh_t1),
            ("okls_eigh (T=10)", r_eigh_t10),
            ("okls_cans (T=1) ", r_cans),
            ("okls_fast (T=1) ", r_fast),
        ]:
            print(
                f"  {name}: total={res['total_ms']:7.2f} ms | "
                f"stats={res['stats_ms']:5.2f} ms | "
                f"decomp={res['decomp_ms']:6.2f} ms "
                f"(p50={res['steady_decomp_ms']:5.2f}, max={res['max_decomp_ms']:6.2f}) | "
                f"apply={res['apply_ms']:5.2f} ms"
            )
        print(
            f"  Speedups (it_cancels total):  "
            f"{r_eigh_t1['total_ms']/r_fast['total_ms']:.1f}x vs eigh(T=1), "
            f"{r_eigh_t10['total_ms']/r_fast['total_ms']:.1f}x vs eigh(T=10), "
            f"{r_cans['total_ms']/r_fast['total_ms']:.2f}x vs cans(T=1)"
        )
        print(
            f"  Speedups (it_cancels decomp): "
            f"{r_eigh_t1['decomp_ms']/r_fast['decomp_ms']:.1f}x vs eigh(T=1), "
            f"{r_eigh_t10['decomp_ms']/r_fast['decomp_ms']:.1f}x vs eigh(T=10), "
            f"{r_cans['decomp_ms']/r_fast['decomp_ms']:.2f}x vs cans(T=1)"
        )

        assert r_fast["decomp_ms"] < r_eigh_t1["decomp_ms"] / 20.0, (
            f"Expected >20x decomp speedup vs eigh(T=1), got "
            f"{r_eigh_t1['decomp_ms'] / r_fast['decomp_ms']:.1f}x"
        )
        assert r_fast["decomp_ms"] < r_cans["decomp_ms"], (
            f"Expected okls_fast decomp ({r_fast['decomp_ms']:.2f}ms) faster than "
            f"okls_cans ({r_cans['decomp_ms']:.2f}ms)"
        )
        assert r_fast["total_ms"] < r_eigh_t10["total_ms"], (
            f"Expected okls_fast ({r_fast['total_ms']:.2f}ms) faster than "
            f"okls_eigh T=10 ({r_eigh_t10['total_ms']:.2f}ms)"
        )
        assert r_fast["total_ms"] < r_cans["total_ms"], (
            f"Expected okls_fast ({r_fast['total_ms']:.2f}ms) faster than "
            f"okls_cans ({r_cans['total_ms']:.2f}ms)"
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


# =============================================================================
# 6. Registry Integration with `second_opt.train.create_optimizer` on Tiny LlamaLM
# =============================================================================


@pytest.mark.parametrize(
    "opt_name,expected_mode,extra_kwargs",
    [
        ("okls_eigh", "eigh", {"update_freq": 2}),
        ("okls_cans", "cans", {"update_freq": 1}),
        ("okls_fast", "it_cancels", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 4}),
    ],
)
def test_registry_integration_tiny_llama(
    opt_name: str,
    expected_mode: str,
    extra_kwargs: dict[str, int],
) -> None:
    """Verify registered OKLS variants integrate cleanly with train.create_optimizer on tiny LlamaLM."""
    dev = _device()
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    partition = partition_parameters(model)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)

    opt = create_optimizer(
        name=opt_name,
        partition=partition,
        sharding=sharding,
        lr=3e-2,
        aux_lr=1e-3,
        weight_decay=0.1,  # default AdamW CLI arg -> should resolve to OKLS_DEFAULT_WD (0.0303)
        embed_weight_decay=0.05,
        betas=(0.9, 0.95),  # default AdamW CLI arg -> should resolve to OKLS defaults
        eps=1e-8,  # default AdamW CLI arg -> should resolve to OKLS_DEFAULT_EPS (1e-9)
        shard_optimizer=False,
        kwargs=extra_kwargs,
    )

    assert isinstance(opt, HybridOptimizer)
    assert isinstance(opt.matrix_opt, OKLSOptimizer)
    assert opt.matrix_opt.decomp_mode == expected_mode
    mat_group = opt.matrix_opt.param_groups[0]
    assert math.isclose(mat_group["beta1"], OKLS_DEFAULT_BETA1)
    assert math.isclose(mat_group["beta2"], OKLS_DEFAULT_BETA2)
    assert math.isclose(mat_group["eps"], OKLS_DEFAULT_EPS)
    assert math.isclose(mat_group["weight_decay"], OKLS_DEFAULT_WD)
    assert math.isclose(mat_group["base_lr"], 3e-2)

    # Track initial embedding weight to confirm aux_opt actually steps!
    emb_before = model.tok_emb.weight.detach().clone()

    x = torch.randint(0, cfg.vocab_size, (4, 32), device=dev)
    y = torch.randint(0, cfg.vocab_size, (4, 32), device=dev)

    losses: list[float] = []
    for step_idx in range(6):
        set_lr_scale(opt, 1.0 - 0.1 * step_idx)
        assert math.isclose(mat_group["base_lr"], 3e-2)  # base_lr remains fixed for AdamC
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        assert isinstance(loss, torch.Tensor)
        losses.append(float(loss.item()))
        loss.backward()
        timings = opt.step()
        assert set(timings.keys()) == set(TIMING_KEYS)
        assert all(math.isfinite(v) and v >= 0.0 for v in timings.values())
        assert "aux_ms" not in opt.matrix_opt.last_step_timings

    assert losses[-1] < losses[0], f"{opt_name} failed to decrease loss on tiny Llama: {losses}"
    assert not torch.equal(model.tok_emb.weight.detach(), emb_before), (
        f"{opt_name} HybridOptimizer did not update auxiliary embeddings!"
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_okls_multigroup_base_lr_cudagraph_parity_and_regressions() -> None:
    """Verify multi-group base_lr preservation, per-slice degenerate guard, state_dict, and CG parity."""
    dev = _device()
    torch.manual_seed(42)

    # 1. Multi-group base_lr must NOT be clobbered by defaults (bug #48-4)
    w_a = nn.Parameter(torch.randn((16, 16), device=dev) * 0.05)
    w_b = nn.Parameter(torch.randn((16, 16), device=dev) * 0.05)
    opt_mg = OKLSOptimizer(
        [{"params": [w_a], "lr": 0.05}, {"params": [w_b], "lr": 0.20}],
        decomp_mode="it_cancels",
    )
    assert math.isclose(opt_mg.param_groups[0]["base_lr"], 0.05)
    assert math.isclose(opt_mg.param_groups[1]["base_lr"], 0.20)

    # 2. Per-slice degenerate anchor guard: 1 frozen param must NOT force infinite refresh
    p_act = nn.Parameter(torch.randn((16, 16), device=dev) * 0.05)
    p_frz = nn.Parameter(torch.randn((16, 16), device=dev) * 0.05)
    opt_deg = OKLSOptimizer(
        [p_act, p_frz], lr=0.05, decomp_mode="it_cancels", refresh_freq=25, sketch_seed=19
    )
    for _ in range(5):
        p_act.grad = torch.randn((16, 16), device=dev) * 0.1
        p_frz.grad = None
        opt_deg.step()
    plan = opt_deg._group_plans[0]
    assert plan.dim_buckets[0].dt == 5, f"Expected dt=5, got {plan.dim_buckets[0].dt}"
    # state_dict() must contain populated parameter state views
    sd = opt_deg.state_dict()
    assert len(sd["state"]) == 2

    # 3. CUDA Graph vs eager parity for BOTH okls_fast and okls_cans under cosine LR decay
    w0 = torch.randn((32, 24), device=dev) * 0.05
    grads = [torch.randn((32, 24), device=dev) * 0.1 for _ in range(6)]
    for mode in ("it_cancels", "cans"):
        outs = []
        for use_cg in (False, True):
            w = nn.Parameter(w0.clone())
            opt = OKLSOptimizer(
                [w],
                lr=0.06,
                decomp_mode=mode,
                refresh_freq=25,
                sketch_seed=2026,
                use_cudagraph=use_cg,
            )
            for s_i, g in enumerate(grads):
                opt.param_groups[0]["lr"] = 0.06 * (1.0 - 0.1 * s_i)
                w.grad = g.clone()
                opt.step()
            outs.append(w.detach().clone())
        torch.testing.assert_close(outs[1], outs[0], rtol=1e-5, atol=1e-6)


def test_okls_exact_cov_tracking_ortho_sketch_and_gqa_cudagraphs() -> None:
    """Verify exact_cov_tracking=True, sketch_mode='ortho', k=8/16, GQA shapes, and CUDA Graph parity."""
    from second_opt.optimizers.common import orthogonalize_sketch_columns_

    dev = _device()
    torch.manual_seed(77)

    # 1. Statistical unbiasedness of orthogonalized Rademacher sketches: E[Omega @ Omega^T] = I_d
    d_u, k_u, n_trials = 32, 8, 512
    bits = torch.randint(0, 2, (n_trials, d_u, k_u), device=dev, dtype=torch.int8)
    om = bits.float().mul_(2.0).sub_(1.0)
    orthogonalize_sketch_columns_(om, scale=math.sqrt(float(d_u) / float(k_u)))
    cov_est = torch.bmm(om, om.mT).mean(dim=0)
    eye_u = torch.eye(d_u, device=dev)
    assert float((cov_est - eye_u).abs().max().item()) < 0.15

    # 2. Exact covariance tracking accuracy (S_a, S_b match exact full-rank KL EMA!)
    w_ex = nn.Parameter(torch.randn((64, 96), device=dev) * 0.05)
    opt_ex = OKLSOptimizer(
        [w_ex],
        lr=0.05,
        beta2=0.95,
        eps=1e-4,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_bf16_apply=False,
        use_cudagraph=False,
    )
    w_ex.grad = torch.randn((64, 96), device=dev) * 0.1
    opt_ex.step()
    S_a_prev = opt_ex.state[w_ex]["S_a"].clone()
    S_b_prev = opt_ex.state[w_ex]["S_b"].clone()
    # Grab exact Q_a, Q_b used for step 1
    plan = opt_ex._group_plans[0]
    _, weights, c0 = opt_ex._get_poles(dev)
    mb = plan.matrix_buckets[0]
    eta_a = mb.left_bucket.s0_rsqrt[mb.left_slice] * (0.95 ** (-0.5 * mb.left_bucket.dt))
    eta_b = mb.right_bucket.s0_rsqrt[mb.right_slice] * (0.95 ** (-0.5 * mb.right_bucket.dt))
    from second_opt.optimizers.it_cancels import apply_poles_left, apply_poles_right

    g1 = torch.randn((64, 96), device=dev) * 0.1
    GPb = apply_poles_right(mb.right_bucket.P[mb.right_slice], weights, c0, g1.unsqueeze(0), scale=eta_b)[0]
    PaG = apply_poles_left(mb.left_bucket.P[mb.left_slice], weights, c0, g1.unsqueeze(0), scale=eta_a)[0]
    expected_Sa = 0.95 * S_a_prev + (0.05 / 96.0) * (GPb @ GPb.T)
    expected_Sa = 0.5 * (expected_Sa + expected_Sa.T) + 1e-4 * torch.eye(64, device=dev)
    expected_Sb = 0.95 * S_b_prev + (0.05 / 64.0) * (PaG.T @ PaG)
    expected_Sb = 0.5 * (expected_Sb + expected_Sb.T) + 1e-4 * torch.eye(96, device=dev)
    w_ex.grad = g1
    opt_ex.step()
    torch.testing.assert_close(opt_ex.state[w_ex]["S_a"], expected_Sa, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(opt_ex.state[w_ex]["S_b"], expected_Sb, rtol=1e-4, atol=1e-5)

    # 3. GQA & bottleneck rectangular shapes + CUDA Graph capture & replay parity for exS + ortho k=8
    gqa_shapes = [(64, 256), (128, 256), (256, 128), (192, 256), (256, 192)]
    w_inits = [torch.randn(s, device=dev) * 0.05 for s in gqa_shapes]
    grad_seq = [[torch.randn(s, device=dev) * 0.1 for s in gqa_shapes] for _ in range(6)]
    if dev.type == "cuda":
        outs_cg = []
        for use_cg in (False, True):
            ps = [nn.Parameter(w.clone()) for w in w_inits]
            opt = OKLSOptimizer(
                ps,
                lr=0.05,
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=25,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                sketch_seed=303,
                use_cudagraph=use_cg,
            )
            for s_i, gs in enumerate(grad_seq):
                opt.param_groups[0]["lr"] = 0.05 * (1.0 - 0.08 * s_i)
                for p, g in zip(ps, gs):
                    p.grad = g.clone()
                opt.step()
            outs_cg.append([p.detach().clone() for p in ps])
        for p_cg, p_eg in zip(outs_cg[1], outs_cg[0]):
            torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)

        # Also verify realistic d=4096 GQA shapes (1024, 4096) & (512, 4096) smoke + CUDA Graph replay!
        gqa_4096 = [
            nn.Parameter(torch.randn((512, 4096), device=dev) * 0.02),
            nn.Parameter(torch.randn((1024, 4096), device=dev) * 0.02),
        ]
        opt_4k = OKLSOptimizer(
            gqa_4096,
            lr=0.05,
            decomp_mode="it_cancels",
            q_poles=4,
            sketch_rank=8,
            refresh_freq=25,
            exact_cov_tracking=True,
            sketch_mode="ortho",
            use_cudagraph=True,
        )
        for _ in range(4):
            for p in gqa_4096:
                p.grad = torch.randn_like(p) * 0.01
            opt_4k.step()
        assert all(torch.isfinite(p).all() for p in gqa_4096)
        del gqa_4096, opt_4k
        torch.cuda.empty_cache()

    # 4. Registry kwarg forwarding & validation
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "okls_fast",
        part,
        sharding,
        lr=0.05,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"exact_cov_tracking": True, "sketch_mode": "ortho", "sketch_rank": 8},
    )
    assert isinstance(hyb.matrix_opt, OKLSOptimizer)
    assert hyb.matrix_opt.exact_cov_tracking is True
    assert hyb.matrix_opt.sketch_mode == "ortho"
    assert hyb.matrix_opt.sketch_rank == 8
    with pytest.raises(ValueError, match="sketch_mode"):
        OKLSOptimizer([nn.Parameter(torch.randn((8, 8), device=dev))], sketch_mode="invalid")


def test_okls_y_reuse_multistream_refresh_cautious_and_conv2d() -> None:
    """Verify OKLS Y-reuse, multi-stream refresh across 4 dim buckets, cautious mode, aliases, and 4D Conv2d."""
    dev = _device()
    torch.manual_seed(2026)

    # 1. Multi-bucket refresh + Y_bf16 sketch reuse + CUDA Graph parity across 4 distinct dims (64, 96, 128, 192)
    shapes = [(64, 96), (96, 64), (128, 192), (192, 128), (128, 128)]
    w_inits = [torch.randn(s, device=dev) * 0.05 for s in shapes]
    grad_seq = [[torch.randn(s, device=dev) * 0.1 for s in shapes] for _ in range(8)]

    if dev.type == "cuda":
        for cautious in (False, True):
            outs = []
            for use_cg in (False, True):
                ps = [nn.Parameter(w.clone()) for w in w_inits]
                opt = OKLSOptimizer(
                    ps,
                    lr=0.04,
                    decomp_mode="it_cancels",
                    q_poles=4,
                    sketch_rank=8,
                    refresh_freq=3,  # triggers multiple multi-stream refreshes during 8 steps!
                    exact_cov_tracking=True,
                    sketch_mode="ortho",
                    cautious=cautious,
                    use_bf16_apply=True,
                    sketch_seed=777,
                    use_cudagraph=use_cg,
                )
                for s_i, gs in enumerate(grad_seq):
                    opt.param_groups[0]["lr"] = 0.04 * (1.0 - 0.06 * s_i)
                    for p, g in zip(ps, gs):
                        p.grad = g.clone()
                    opt.step()
                outs.append([p.detach().clone() for p in ps])
            for p_cg, p_eg in zip(outs[1], outs[0]):
                torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
                assert torch.isfinite(p_cg).all()

    # 2. Cautious Triton vs exact PyTorch reference on OKLS (1-step exact check)
    w_c0 = torch.randn((48, 64), device=dev) * 0.05
    g_c0 = torch.randn((48, 64), device=dev) * 0.1
    p_plain = nn.Parameter(w_c0.clone())
    p_caut = nn.Parameter(w_c0.clone())
    opt_plain = OKLSOptimizer(
        [p_plain], lr=0.05, weight_decay=0.0, decomp_mode="eigh", cautious=False, use_bf16_apply=False
    )
    opt_caut = OKLSOptimizer(
        [p_caut], lr=0.05, weight_decay=0.0, decomp_mode="eigh", cautious=True, use_bf16_apply=False
    )
    p_plain.grad = g_c0.clone()
    p_caut.grad = g_c0.clone()
    opt_plain.step()
    opt_caut.step()
    # Since wd=0, delta_plain = -(lr * c_mom * s_shape) * U; cautious zeros coords where (U * g <= 0)
    delta_plain = w_c0 - p_plain.detach()  # proportional to +U
    mask_ref = (delta_plain * g_c0) > 0
    scale_ref = 1.0 / mask_ref.float().mean().clamp_min(1e-3)
    expected_caut = w_c0 - delta_plain * mask_ref.float() * scale_ref
    torch.testing.assert_close(p_caut.detach(), expected_caut, rtol=1e-5, atol=1e-6)

    # 3. 4D Conv2d weight support alongside 2D Linear weights in both it_cancels and cans modes
    for mode in ("it_cancels", "cans"):
        p_lin = nn.Parameter(torch.randn((32, 48), device=dev) * 0.05)
        p_conv = nn.Parameter(torch.randn((32, 16, 3, 3), device=dev) * 0.05)
        opt_4d = OKLSOptimizer(
            [p_lin, p_conv],
            lr=0.02,
            decomp_mode=mode,
            q_poles=4,
            sketch_rank=4,
            refresh_freq=5,
            cautious=True,
            use_cudagraph=False,
        )
        c0 = p_conv.detach().clone()
        for _ in range(4):
            p_lin.grad = torch.randn_like(p_lin) * 0.05
            p_conv.grad = torch.randn_like(p_conv) * 0.05
            opt_4d.step()
        assert not torch.equal(p_conv.detach(), c0)
        assert torch.isfinite(p_lin).all() and torch.isfinite(p_conv).all()

    # 4. Registry kwarg aliases (q_ref, k, q, cautious)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "okls_fast",
        part,
        sharding,
        lr=0.03,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"q_ref": 50, "k": 8, "q": 4, "cautious": True},
    )
    assert hyb.matrix_opt.refresh_freq == 50
    assert hyb.matrix_opt.sketch_rank == 8
    assert hyb.matrix_opt.q_poles == 4
    assert hyb.matrix_opt.cautious is True
    assert hyb.matrix_opt.normuon_norm is False


def test_nor_okls_frobenius_invariance_cudagraph_and_registry() -> None:
    """Verify NorOKLS Frobenius-preserving per-neuron RMS norm, CUDA Graph parity, convergence, & registry."""
    from second_opt.optimizers.okls import _apply_normuon_rms_inplace_

    dev = _device()
    torch.manual_seed(2027)

    # 1. Exact Frobenius-norm invariance on both row_wise=True and row_wise=False + partial active_mask
    for row_wise in (True, False):
        U = torch.randn((3, 32, 48), device=dev, dtype=torch.float32)
        # Skew neuron norms strongly so normalization actively rescales every neuron
        if row_wise:
            U = U * torch.linspace(0.05, 10.0, 32, device=dev).view(1, 32, 1)
        else:
            U = U * torch.linspace(0.05, 10.0, 48, device=dev).view(1, 1, 48)
        orig_norms = torch.linalg.vector_norm(U, dim=(1, 2))
        v_len = 32 if row_wise else 48
        nor_v = torch.zeros((3, v_len), device=dev)
        nor_v_cur = torch.empty((3, v_len), device=dev)
        nor_scale = torch.ones((3, v_len), device=dev)
        inv_bc2 = torch.tensor(1.0 / (1.0 - 0.95), device=dev)
        _apply_normuon_rms_inplace_(
            U, nor_v, nor_v_cur, nor_scale, inv_bc2, beta2=0.95, eps=1e-10, row_wise=row_wise
        )
        new_norms = torch.linalg.vector_norm(U, dim=(1, 2))
        torch.testing.assert_close(new_norms, orig_norms, rtol=1e-5, atol=1e-5)
        # Step 1 (v_hat == v_cur): every neuron along normalized axis must have equal RMS!
        red_dim = 2 if row_wise else 1
        neuron_rms = U.square().mean(dim=red_dim).sqrt()
        rel_spread = (neuron_rms.max(dim=-1).values - neuron_rms.min(dim=-1).values) / neuron_rms.mean(dim=-1)
        assert float(rel_spread.max().item()) < 1e-4

        # Partial active_mask leaves inactive slot untouched
        v_snap = nor_v[1].clone()
        u_snap = U[1].clone()
        steps_list = [1, 1, 1]
        _apply_normuon_rms_inplace_(
            U,
            nor_v,
            nor_v_cur,
            nor_scale,
            1.0 / (1.0 - 0.95**2),
            beta2=0.95,
            eps=1e-10,
            row_wise=row_wise,
            active_mask=[True, False, True],
            nor_steps=steps_list,
        )
        torch.testing.assert_close(nor_v[1], v_snap)
        torch.testing.assert_close(U[1], u_snap)
        assert steps_list == [2, 1, 2]

    # 2. CUDA Graph vs Eager parity across multi-refresh + cautious + BF16 params
    if dev.type == "cuda":
        shapes = [(64, 64), (128, 64), (64, 128)]
        w_inits = [torch.randn(sh, device=dev) * 0.05 for sh in shapes]
        grad_seq = [[torch.randn(sh, device=dev) * 0.1 for sh in shapes] for _ in range(9)]
        for cautious in (False, True):
            outs = []
            for use_cg in (False, True):
                ps = [nn.Parameter(w.clone()) for w in w_inits]
                opt = OKLSOptimizer(
                    ps,
                    lr=0.04,
                    decomp_mode="it_cancels",
                    q_poles=4,
                    sketch_rank=8,
                    refresh_freq=3,
                    exact_cov_tracking=True,
                    sketch_mode="ortho",
                    cautious=cautious,
                    normuon_norm=True,
                    use_bf16_apply=True,
                    sketch_seed=321,
                    use_cudagraph=use_cg,
                )
                for s_i, gs in enumerate(grad_seq):
                    opt.param_groups[0]["lr"] = 0.04 * (1.0 - 0.05 * s_i)
                    for p, g in zip(ps, gs):
                        p.grad = g.clone()
                    opt.step()
                outs.append([p.detach().clone() for p in ps])
            for p_cg, p_eg in zip(outs[1], outs[0]):
                torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
                assert torch.isfinite(p_cg).all()

    # 3. Ill-conditioned quadratic convergence (>95% loss drop) for NorOKLS
    A_q, _ = _make_spd((), 32, kappa=1e4, device=dev, seed=55)
    B_q, _ = _make_spd((), 32, kappa=1e4, device=dev, seed=56)
    W_star = torch.randn((32, 32), device=dev)
    W = nn.Parameter(torch.zeros((32, 32), device=dev))
    opt_q = OKLSOptimizer(
        [W],
        lr=0.08,
        weight_decay=0.0,
        decomp_mode="it_cancels",
        q_poles=6,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        normuon_norm=True,
        use_cudagraph=False,
    )
    loss0 = float((0.5 * ((W - W_star) * (A_q @ (W - W_star) @ B_q)).sum()).item())
    for _ in range(150):
        diff = W - W_star
        W.grad = A_q @ diff @ B_q
        opt_q.step()
    loss_end = float((0.5 * ((W - W_star) * (A_q @ (W - W_star) @ B_q)).sum()).item())
    assert math.isfinite(loss_end) and loss_end < 0.05 * loss0

    # 4. Registry integration for nor_okls
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "nor_okls",
        part,
        sharding,
        lr=0.035,
        aux_lr=6e-4,
        weight_decay=0.0303,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert hyb.matrix_opt.normuon_norm is True
    assert hyb.matrix_opt.exact_cov_tracking is True
    assert hyb.matrix_opt.sketch_mode == "ortho"
    assert hyb.matrix_opt.q_poles == 6
    assert hyb.matrix_opt.sketch_rank == 8
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device=dev)
    for _ in range(3):
        hyb.zero_grad(set_to_none=True)
        logits = model(ids)
        torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)
        ).backward()
        hyb.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_okls_max_precond_dim_blocking_and_cautious_wd() -> None:
    """Verify max_precond_dim block-diagonal preconditioning (w1/w2/2D), CUDA Graph parity, & CWD."""
    from second_opt.optimizers.okls import _compute_block_split

    dev = _device()
    torch.manual_seed(404)

    # 1. Exact block split arithmetic on real VOS / LLM widths
    assert _compute_block_split(1792, 1792) == (1, 1792)
    assert _compute_block_split(5504, 1792) == (4, 1376)
    assert _compute_block_split(5248, 1792) == (4, 1312)
    assert _compute_block_split(5120, 1792) == (4, 1280)
    assert _compute_block_split(4096, 1792) == (4, 1024)
    assert _compute_block_split(4096, 2048) == (2, 2048)

    # 2. Exact 1-step CWD (u * p > 0) reference parity in eigh mode (Triton vs PyTorch reference)
    w0 = torch.randn((48, 64), device=dev) * 0.5
    g0 = torch.randn((48, 64), device=dev) * 0.1
    p_nowd = nn.Parameter(w0.clone())
    p_cwd = nn.Parameter(w0.clone())
    opt_nowd = OKLSOptimizer(
        [p_nowd], lr=0.05, weight_decay=0.0, decomp_mode="eigh", use_bf16_apply=False
    )
    opt_cwd = OKLSOptimizer(
        [p_cwd],
        lr=0.05,
        weight_decay=0.4,
        decomp_mode="eigh",
        cautious_wd=True,
        use_bf16_apply=False,
    )
    p_nowd.grad = g0.clone()
    p_cwd.grad = g0.clone()
    opt_nowd.step()
    opt_cwd.step()
    # With wd=0, delta = w0 - p_nowd = +step_scale * U (same sign as U!)
    delta = w0 - p_nowd.detach()
    wd_eff = 0.4 * 0.05 * 1.0  # lr == peak_lr
    eff_decay = torch.where((delta * w0) > 0.0, 1.0 - wd_eff, 1.0)
    expected_cwd = w0 * eff_decay - delta
    torch.testing.assert_close(p_cwd.detach(), expected_cwd, rtol=1e-5, atol=1e-5)

    # 3. Row-blocked w1 (128x32), col-blocked w2 (32x128), 2D-blocked (128x128), & unblocked (32x32)
    shapes = [(32, 32), (128, 32), (32, 128), (128, 128)]
    w_inits = [torch.randn(sh, device=dev) * 0.05 for sh in shapes]
    grad_seq = [[torch.randn(sh, device=dev) * 0.1 for sh in shapes] for _ in range(8)]
    if dev.type == "cuda":
        outs = []
        for use_cg in (False, True):
            ps = [nn.Parameter(w.clone()) for w in w_inits]
            opt = OKLSOptimizer(
                ps,
                lr=0.035,
                weight_decay=0.0303,
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=3,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                max_precond_dim=64,
                normuon_norm=True,
                cautious=True,
                cautious_wd=True,
                use_bf16_apply=True,
                sketch_seed=111,
                use_cudagraph=use_cg,
            )
            for s_i, gs in enumerate(grad_seq):
                opt.param_groups[0]["lr"] = 0.035 * (1.0 - 0.05 * s_i)
                for p, g in zip(ps, gs):
                    p.grad = g.clone()
                opt.step()
            # Verify every DimBucket stays <= max_precond_dim and s_shape uses full (m_orig, n_orig)
            plan = opt._group_plans[0]
            assert all(db.dim <= 64 for db in plan.dim_buckets)
            for mb in plan.matrix_buckets:
                assert math.isclose(mb.s_shape, compute_mup_shape_scale(mb.m_orig, mb.n_orig), rel_tol=1e-9)
            outs.append([p.detach().clone() for p in ps])
        for p_cg, p_eg in zip(outs[1], outs[0]):
            torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
            assert torch.isfinite(p_cg).all()

    # 4. Partial grad=None safety on blocked buckets
    ps_part = [nn.Parameter(torch.randn((128, 32), device=dev) * 0.05) for _ in range(2)]
    opt_part = OKLSOptimizer(
        ps_part,
        lr=0.02,
        decomp_mode="it_cancels",
        max_precond_dim=64,
        normuon_norm=True,
        cautious_wd=True,
        use_cudagraph=False,
    )
    snap1 = ps_part[1].detach().clone()
    ps_part[0].grad = torch.randn_like(ps_part[0]) * 0.1
    ps_part[1].grad = None
    opt_part.step()
    torch.testing.assert_close(ps_part[1].detach(), snap1)
    assert torch.isfinite(ps_part[0]).all()
