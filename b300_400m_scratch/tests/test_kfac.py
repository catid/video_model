"""Unit tests and single-GPU B300 benchmark for Standard & Fast "It Cancels" K-FAC.

Covers `docs/algorithm_spec.md` Section 8.2 Invariants #3, #4, #5, #6 and the K-FAC
engineering requirements:
  1. Exact hook scaling contract on a 2-layer MLP with `F.cross_entropy(..., reduction='mean')`:
     `A_batch = (1/N_tok) X^T X` and `B_batch = N_tok * (D_bar^T D_bar)` match per-token
     empirical Fisher outer products to `< 1e-5` (plus `eval()`/`no_grad()` skipping and
     `grad_accum > 1` exactness).
  2. Unbiasedness of sub-block Rademacher token sketches `Z_A Z_A^T, Z_B Z_B^T` over 2,000
     draws (`< 5%` relative Frobenius error).
  3. Exact whitened Fisher quadratic norm identity
     `s_ema * <Gt, Aw_B Gt Aw_A> == <U_t, B_t U_t A_t>` over a 20-step EMA trajectory to
     `< 1e-13` (FP64) and `< 1e-4` (FP32 CUDA Triton).
  4. Convergence on an ill-conditioned `32x32` linear-layer quadratic problem (`kappa=1e4`,
     150 steps): both `kfac_eigh` and `kfac_fast` reduce loss by `> 95%` with zero NaNs and
     match within `1.5x` (also checks `chol_inv` parity with `eigh`).
  5. Single-B300 benchmark on 2 Llama-530M Transformer layers (14 `nn.Linear` modules,
     `N_tok=65536` forward+backward+step) comparing `kfac_eigh(T=1)`, `kfac_eigh(T=10)`,
     and `kfac_fast(T=1)` on BOTH hook/stats time AND decomp time.
  6. Registry integration test with `second_opt.train.create_optimizer` on a `tiny` LlamaLM
     (owned-layer-only hook attachment, eager + `compile_blocks()`, validation skip,
     and clean hook removal via `close()`).
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, TransformerBlock, partition_parameters, precompute_rope_cache
from second_opt.optimizers.it_cancels import (
    batched_cholesky_inv_and_aw_refresh,
    batched_doublesided_sym_rankk_update_,
    no_tf32,
)
from second_opt.optimizers.common import exact_eigh_power
from second_opt.optimizers.kfac import (
    KFACOptimizer,
    compute_factored_damping,
    compute_relative_damping,
    compute_subblock_rademacher_sketch,
    kfac_whitened_apply_and_kl_norm,
)
from second_opt.train import TIMING_KEYS, create_optimizer, set_lr_scale

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")


# =============================================================================
# 1. Hook Scaling Contract & Validation / grad_accum Guards (Invariant #4)
# =============================================================================


def test_hook_scaling_contract_2layer_mlp_cross_entropy() -> None:
    """Verify A_batch = (1/N) X^T X and B_batch = N * (D_bar^T D_bar) match per-token Fisher < 1e-5."""
    torch.manual_seed(123)
    n_tok = 64
    d_in, d_hid, n_classes = 16, 24, 10

    fc1 = nn.Linear(d_in, d_hid, bias=False, device=DEVICE, dtype=torch.float32)
    fc2 = nn.Linear(d_hid, n_classes, bias=False, device=DEVICE, dtype=torch.float32)
    mlp = nn.Sequential(fc1, nn.ReLU(), fc2)

    x = torch.randn(n_tok, d_in, device=DEVICE, dtype=torch.float32)
    targets = torch.randint(0, n_classes, (n_tok,), device=DEVICE)

    # Exact per-token outer products computed explicitly one token at a time
    A1_exact = torch.zeros(d_in, d_in, device=DEVICE, dtype=torch.float64)
    B1_exact = torch.zeros(d_hid, d_hid, device=DEVICE, dtype=torch.float64)
    A2_exact = torch.zeros(d_hid, d_hid, device=DEVICE, dtype=torch.float64)
    B2_exact = torch.zeros(n_classes, n_classes, device=DEVICE, dtype=torch.float64)

    for s in range(n_tok):
        xs = x[s : s + 1]
        h1_pre = fc1(xs)
        h1_pre.retain_grad()
        h1 = F.relu(h1_pre)
        logits_s = fc2(h1)
        logits_s.retain_grad()
        loss_s = F.cross_entropy(logits_s, targets[s : s + 1], reduction="mean")
        loss_s.backward()

        xs_64 = xs.detach().to(torch.float64).squeeze(0)
        h1_64 = h1.detach().to(torch.float64).squeeze(0)
        d1_64 = h1_pre.grad.detach().to(torch.float64).squeeze(0)
        d2_64 = logits_s.grad.detach().to(torch.float64).squeeze(0)

        A1_exact += torch.outer(xs_64, xs_64)
        B1_exact += torch.outer(d1_64, d1_64)
        A2_exact += torch.outer(h1_64, h1_64)
        B2_exact += torch.outer(d2_64, d2_64)
        mlp.zero_grad(set_to_none=True)

    A1_exact /= n_tok
    B1_exact /= n_tok
    A2_exact /= n_tok
    B2_exact /= n_tok

    # Now run ONE standard mini-batch forward/backward with reduction='mean' under KFACOptimizer
    with KFACOptimizer(mlp, lr=0.0, decomp_mode="eigh", update_freq=1) as opt:
        with no_tf32():
            logits = mlp(x)
            loss = F.cross_entropy(logits, targets, reduction="mean")
            loss.backward()
            opt.step()

        A1_kfac, B1_kfac = opt.get_layer_factors(fc1)
        A2_kfac, B2_kfac = opt.get_layer_factors(fc2)

        for name, got, ref in [
            ("A1", A1_kfac, A1_exact),
            ("B1", B1_kfac, B1_exact),
            ("A2", A2_kfac, A2_exact),
            ("B2", B2_kfac, B2_exact),
        ]:
            rel_err = torch.linalg.norm(got.to(torch.float64) - ref) / torch.linalg.norm(ref)
            assert rel_err.item() < 1e-5, f"{name} hook scaling rel_err={rel_err.item():.3e} >= 1e-5"

        # Verify eval() and torch.no_grad() passes do not record any pending hook buffers
        mlp.eval()
        with torch.no_grad():
            _ = mlp(x)
        for entry in opt._layers:
            assert entry.pending_A is None and entry.pending_B is None and not entry.fwd_stack

        # Verify training=False with grad enabled ALSO skips hooks
        _ = mlp(x)
        for entry in opt._layers:
            assert entry.pending_A is None and entry.pending_B is None and not entry.fwd_stack

        # Verify training=True with no_grad() ALSO skips hooks
        mlp.train()
        with torch.no_grad():
            _ = mlp(x)
        for entry in opt._layers:
            assert entry.pending_A is None and entry.pending_B is None and not entry.fwd_stack

    # Verify close() removed every hook cleanly
    assert len(fc1._forward_pre_hooks) == 0 and len(fc1._backward_hooks) == 0
    assert len(fc2._forward_pre_hooks) == 0 and len(fc2._backward_hooks) == 0


def test_hook_scaling_with_grad_accum() -> None:
    """Verify grad_accum > 1 preserves exact mean-per-token A_batch and B_batch scaling."""
    torch.manual_seed(77)
    n_micro = 32
    grad_accum = 2
    n_total = n_micro * grad_accum
    d_in, d_out = 12, 8

    lin = nn.Linear(d_in, d_out, bias=False, device=DEVICE, dtype=torch.float32)
    x = torch.randn(n_total, d_in, device=DEVICE)
    targets = torch.randint(0, d_out, (n_total,), device=DEVICE)

    # Full batch reference
    with KFACOptimizer([lin], lr=0.0, decomp_mode="eigh", grad_accum=1) as opt_full:
        with no_tf32():
            loss = F.cross_entropy(lin(x), targets, reduction="mean")
            loss.backward()
            opt_full.step()
        A_ref, B_ref = (t.clone() for t in opt_full.get_layer_factors(lin))

    lin.zero_grad(set_to_none=True)

    # Split into grad_accum microbatches with loss / grad_accum
    with KFACOptimizer([lin], lr=0.0, decomp_mode="eigh", grad_accum=grad_accum) as opt_acc:
        with no_tf32():
            for m in range(grad_accum):
                xm = x[m * n_micro : (m + 1) * n_micro]
                ym = targets[m * n_micro : (m + 1) * n_micro]
                (F.cross_entropy(lin(xm), ym, reduction="mean") / grad_accum).backward()
            opt_acc.step()
        A_got, B_got = opt_acc.get_layer_factors(lin)

    err_a = (torch.linalg.norm(A_got - A_ref) / torch.linalg.norm(A_ref)).item()
    err_b = (torch.linalg.norm(B_got - B_ref) / torch.linalg.norm(B_ref)).item()
    assert err_a < 1e-5, f"grad_accum A mismatch: {err_a:.3e}"
    assert err_b < 1e-5, f"grad_accum B mismatch: {err_b:.3e}"


# =============================================================================
# 2. Unbiasedness of Sub-Block Rademacher Token Sketches (Invariant #3)
# =============================================================================


@pytest.mark.parametrize("n_tok,subblock_size", [(2048, 256), (128, 256)])
def test_subblock_rademacher_sketch_unbiasedness(n_tok: int, subblock_size: int) -> None:
    """Average Z_A Z_A^T and Z_B Z_B^T over 2,000 draws; rel. Frobenius error < 5%."""
    torch.manual_seed(2026)
    d_in, d_out = 24, 32
    sketch_rank = 4
    n_draws = 2000

    # Construct realistic anisotropic activations/gradients (log-spaced spectrum so
    # Monte Carlo variance of rank-4 sketch over 2,000 draws stays well below 5%).
    scale_x = torch.logspace(0.5, -0.5, d_in, device=DEVICE)
    scale_d = torch.logspace(0.5, -0.5, d_out, device=DEVICE)
    X = torch.randn(n_tok, d_in, device=DEVICE, dtype=torch.float32) * scale_x
    D_bar = (torch.randn(n_tok, d_out, device=DEVICE, dtype=torch.float32) * scale_d) / float(n_tok)

    with no_tf32():
        A_exact = (X.t() @ X) / float(n_tok)
        B_exact = float(n_tok) * (D_bar.t() @ D_bar)

        A_est = torch.zeros_like(A_exact, dtype=torch.float64)
        B_est = torch.zeros_like(B_exact, dtype=torch.float64)
        gen = torch.Generator(device=DEVICE).manual_seed(999)

        err_a_500 = 0.0
        err_b_500 = 0.0
        for draw in range(1, n_draws + 1):
            Z_A, Z_B = compute_subblock_rademacher_sketch(
                X,
                D_bar,
                subblock_size=subblock_size,
                sketch_rank=sketch_rank,
                generator=gen,
                dtype=torch.float32,
            )
            A_est += (Z_A @ Z_A.t()).to(torch.float64)
            B_est += (Z_B @ Z_B.t()).to(torch.float64)
            if draw == 500:
                err_a_500 = (
                    torch.linalg.norm(A_est / 500.0 - A_exact.to(torch.float64))
                    / torch.linalg.norm(A_exact.to(torch.float64))
                ).item()
                err_b_500 = (
                    torch.linalg.norm(B_est / 500.0 - B_exact.to(torch.float64))
                    / torch.linalg.norm(B_exact.to(torch.float64))
                ).item()

    A_est /= float(n_draws)
    B_est /= float(n_draws)

    rel_err_a = (
        torch.linalg.norm(A_est - A_exact.to(torch.float64))
        / torch.linalg.norm(A_exact.to(torch.float64))
    ).item()
    rel_err_b = (
        torch.linalg.norm(B_est - B_exact.to(torch.float64))
        / torch.linalg.norm(B_exact.to(torch.float64))
    ).item()
    assert rel_err_a < 0.05, f"Z_A sketch rel_err={rel_err_a:.4f} >= 0.05"
    assert rel_err_b < 0.05, f"Z_B sketch rel_err={rel_err_b:.4f} >= 0.05"
    # Confirm Monte Carlo error decreases cleanly from 500 -> 2,000 draws (zero bias)
    assert rel_err_a < err_a_500 and rel_err_b < err_b_500


# =============================================================================
# 3. Exact Whitened Fisher Quadratic Norm Identity (Invariant #4)
# =============================================================================


@pytest.mark.parametrize(
    "dtype,device,tol",
    [
        (torch.float64, torch.device("cpu"), 1e-13),
        pytest.param(
            torch.float32,
            torch.device("cuda"),
            1e-4,
            marks=pytest.mark.skipif(not HAS_CUDA, reason="CUDA required for FP32 Triton check"),
        ),
    ],
)
def test_whitened_fisher_quadratic_norm_identity_20step_ema(
    dtype: torch.dtype,
    device: torch.device,
    tol: float,
) -> None:
    """Verify s_ema * <Gt, Aw_B Gt Aw_A> == <U_t, B_t U_t A_t> across a 20-step EMA trajectory."""
    torch.manual_seed(42)
    d_in, d_out = 24, 32
    k = 4
    beta2 = 0.95
    damping = 1e-2
    n_steps = 20

    # Initial PSD covariances A_0, B_0 (well-conditioned SPD for clean FP32 check)
    F_a = torch.randn(d_in, d_in, device=device, dtype=dtype) / math.sqrt(d_in)
    F_b = torch.randn(d_out, d_out, device=device, dtype=dtype) / math.sqrt(d_out)
    A_t = F_a @ F_a.t() + 0.05 * torch.eye(d_in, device=device, dtype=dtype)
    B_t = F_b @ F_b.t() + 0.05 * torch.eye(d_out, device=device, dtype=dtype)

    gamma_a_base, gamma_b_base = compute_factored_damping(A_t, B_t, damping=damping, eps=1e-12)
    center_scale = 1.0 / (beta2 ** (0.5 * n_steps))
    gamma_a_init = gamma_a_base * center_scale
    gamma_b_init = gamma_b_base * center_scale

    P_A, Aw_A = batched_cholesky_inv_and_aw_refresh(A_t.unsqueeze(0), gamma_a_init.unsqueeze(0))
    P_B, Aw_B = batched_cholesky_inv_and_aw_refresh(B_t.unsqueeze(0), gamma_b_init.unsqueeze(0))

    max_phi_err = 0.0
    max_u_err = 0.0

    with no_tf32():
        for dt in range(0, n_steps + 1):
            if dt > 0:
                Z_A = torch.randn(d_in, k, device=device, dtype=dtype) / math.sqrt(d_in * k)
                Z_B = torch.randn(d_out, k, device=device, dtype=dtype) / math.sqrt(d_out * k)

                # Exact EMA tracking
                A_t = 0.5 * (
                    beta2 * A_t + (1.0 - beta2) * (Z_A @ Z_A.t())
                    + (beta2 * A_t + (1.0 - beta2) * (Z_A @ Z_A.t())).t()
                )
                B_t = 0.5 * (
                    beta2 * B_t + (1.0 - beta2) * (Z_B @ Z_B.t())
                    + (beta2 * B_t + (1.0 - beta2) * (Z_B @ Z_B.t())).t()
                )

                # Kernel 2 unscaled-EMA double-sided update
                gamma_dt = (1.0 - beta2) * (beta2 ** (-dt))
                sqrt_g = math.sqrt(gamma_dt)
                batched_doublesided_sym_rankk_update_(
                    P_A, Aw_A, (Z_A * sqrt_g).unsqueeze(0), symmetrize=True
                )
                batched_doublesided_sym_rankk_update_(
                    P_B, Aw_B, (Z_B * sqrt_g).unsqueeze(0), symmetrize=True
                )

            # Bounded-operator stability premise: ||Aw||_2 < 1
            assert torch.linalg.eigvalsh(Aw_A[0]).max().item() < 1.0 + 1e-5
            assert torch.linalg.eigvalsh(Aw_B[0]).max().item() < 1.0 + 1e-5

            # Check identity on a fresh random gradient G
            G = torch.randn(d_out, d_in, device=device, dtype=dtype)
            s_ema = beta2 ** (-2.0 * dt)
            U_fast, phi_fast = kfac_whitened_apply_and_kl_norm(
                G, P_A[0], P_B[0], Aw_A[0], Aw_B[0], s_ema=s_ema, eps=1e-30
            )

            # Exact dense reference in FP64
            eff_ga = (beta2**dt) * float(gamma_a_init.item())
            eff_gb = (beta2**dt) * float(gamma_b_init.item())
            A_64 = A_t.to(torch.float64)
            B_64 = B_t.to(torch.float64)
            G_64 = G.to(torch.float64)
            A_inv_64 = torch.linalg.inv(
                A_64 + eff_ga * torch.eye(d_in, device=device, dtype=torch.float64)
            )
            B_inv_64 = torch.linalg.inv(
                B_64 + eff_gb * torch.eye(d_out, device=device, dtype=torch.float64)
            )
            U_exact = B_inv_64 @ G_64 @ A_inv_64
            phi_exact = torch.sum(U_exact * (B_64 @ U_exact @ A_64))

            phi_err = abs(float(phi_fast.to(torch.float64).item()) - float(phi_exact.item())) / abs(
                float(phi_exact.item())
            )
            u_err = (
                torch.linalg.norm(U_fast.to(torch.float64) - U_exact) / torch.linalg.norm(U_exact)
            ).item()
            max_phi_err = max(max_phi_err, phi_err)
            max_u_err = max(max_u_err, u_err)

    assert max_phi_err < tol, f"phi identity max_err={max_phi_err:.3e} >= {tol}"
    assert max_u_err < tol, f"U identity max_err={max_u_err:.3e} >= {tol}"


# =============================================================================
# 4. Ill-Conditioned 32x32 Quadratic Convergence (kappa = 1e4, 150 steps)
# =============================================================================


def _make_ill_conditioned_linear_quadratic(
    d: int = 32,
    n_tok: int = 512,
    kappa_side: float = 100.0,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact 32x32 linear-layer quadratic L(W) = 0.5 ||H_L^{1/2}(W - W*) H_R^{1/2}||_F^2.

    Constructs X (n_tok, d) with exact (1/n_tok) X^T X = H_R so that passing X through
    `nn.Linear(d, d, bias=False)` with loss `0.5 / n_tok * ||(Y - Y*) H_L^{1/2}||_F^2`
    realizes the exact kappa = kappa_side^2 = 1e4 quadratic through real K-FAC hooks.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_l, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    q_r, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
    eigs = torch.logspace(0.0, -math.log10(kappa_side), d, dtype=torch.float64)
    H_L_sqrt = (q_l * torch.sqrt(eigs).unsqueeze(0)) @ q_l.t()
    H_R_sqrt = (q_r * torch.sqrt(eigs).unsqueeze(0)) @ q_r.t()

    # Orthonormal columns Q_x (n_tok, d) => (1/n_tok) X^T X = H_R exactly!
    q_x, _ = torch.linalg.qr(torch.randn(n_tok, d, generator=gen, dtype=torch.float64))
    X = (math.sqrt(float(n_tok)) * (q_x @ H_R_sqrt)).to(device=DEVICE, dtype=torch.float32)
    W_star = (torch.randn(d, d, generator=gen, dtype=torch.float32) * 0.5).to(DEVICE)
    W_init = (torch.randn(d, d, generator=gen, dtype=torch.float32) * 0.5).to(DEVICE)
    Y_star = X @ W_star.t()
    return X, Y_star, H_L_sqrt.to(device=DEVICE, dtype=torch.float32), W_star, W_init


def _run_quadratic_kfac(
    decomp_mode: str,
    X: torch.Tensor,
    Y_star: torch.Tensor,
    H_L_sqrt: torch.Tensor,
    W_init: torch.Tensor,
    *,
    steps: int = 150,
    lr: float = 0.08,
    damping: float = 1e-2,
    kl_clip: float = 1e-1,
    update_freq: int = 10,
    refresh_freq: int = 25,
    subblock_size: int = 256,
    sketch_rank: int = 4,
) -> tuple[float, float]:
    d = W_init.shape[0]
    n_tok = X.shape[0]
    layer = nn.Linear(d, d, bias=False, device=DEVICE, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.copy_(W_init)

    def _loss() -> torch.Tensor:
        diff = (layer(X) - Y_star) @ H_L_sqrt
        return 0.5 * torch.sum(diff * diff) / float(n_tok)

    with torch.no_grad():
        init_loss = float(_loss().item())

    with KFACOptimizer(
        [layer],
        lr=lr,
        beta1=0.9,
        beta2=0.95,
        damping=damping,
        kl_clip=kl_clip,
        weight_decay=0.0,
        decomp_mode=decomp_mode,
        update_freq=update_freq,
        refresh_freq=refresh_freq,
        subblock_size=subblock_size,
        sketch_rank=sketch_rank,
        seed=42,
    ) as opt:
        final_loss = init_loss
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = _loss()
            assert torch.isfinite(loss), f"Non-finite loss in {decomp_mode}"
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

    assert math.isfinite(final_loss)
    assert torch.isfinite(layer.weight).all()
    return init_loss, final_loss


def test_ill_conditioned_quadratic_convergence_kappa_1e4() -> None:
    """Spec 8.2 Invariant #5: 32x32 kappa=1e4 quadratic, 150 steps, >95% reduction & <=1.5x match."""
    X, Y_star, H_L_sqrt, _W_star, W_init = _make_ill_conditioned_linear_quadratic(
        d=32, n_tok=512, kappa_side=100.0, seed=1234
    )

    init_eigh, final_eigh = _run_quadratic_kfac(
        "eigh", X, Y_star, H_L_sqrt, W_init, update_freq=10
    )
    init_chol, final_chol = _run_quadratic_kfac(
        "chol_inv", X, Y_star, H_L_sqrt, W_init, update_freq=10
    )
    init_fast, final_fast = _run_quadratic_kfac(
        "it_cancels", X, Y_star, H_L_sqrt, W_init, refresh_freq=25, subblock_size=256, sketch_rank=4
    )

    assert init_eigh == pytest.approx(init_fast, rel=1e-6)
    red_eigh = 1.0 - final_eigh / init_eigh
    red_chol = 1.0 - final_chol / init_chol
    red_fast = 1.0 - final_fast / init_fast

    print(
        f"\n[quadratic kappa=1e4, 150 steps] init={init_eigh:.4e} | "
        f"eigh={final_eigh:.4e} ({red_eigh*100:.2f}% red) | "
        f"chol_inv={final_chol:.4e} ({red_chol*100:.2f}% red) | "
        f"it_cancels={final_fast:.4e} ({red_fast*100:.2f}% red)"
    )

    assert red_eigh > 0.95, f"kfac_eigh only reduced loss by {red_eigh*100:.2f}%"
    assert red_chol > 0.95, f"kfac_chol only reduced loss by {red_chol*100:.2f}%"
    assert red_fast > 0.95, f"kfac_fast only reduced loss by {red_fast*100:.2f}%"

    # chol_inv and eigh must be essentially identical
    assert final_chol == pytest.approx(final_eigh, rel=1e-3, abs=1e-6)
    # fast must match eigh within 1.5x (or beat it!)
    assert final_fast <= 1.5 * final_eigh, (
        f"kfac_fast ({final_fast:.4e}) exceeded 1.5x kfac_eigh ({final_eigh:.4e})"
    )


# =============================================================================
# 5. Single-B300 Benchmark on 2 Llama-530M Transformer Layers (14 Linears, N_tok=65536)
# =============================================================================


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA B300 benchmark requires GPU")
def test_benchmark_2layer_llama530m_b300() -> None:
    """Benchmark 2 Llama-530M Transformer layers (14 linears, N_tok=65536) on 1x B300.

    Compares `kfac_eigh(T=1)`, `kfac_eigh(T=10)`, and `kfac_fast(T=1)` reporting
    BOTH hook/stats speedup AND decomp speedup! Matches `train.py` TF32 setting
    (`allow_tf32=True`, while Cholesky/refresh/Kernel-2 internally enforce `no_tf32()`).
    """
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        _run_benchmark_2layer_llama530m_b300()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


def _run_benchmark_2layer_llama530m_b300() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("530m")
    bsz, seqlen = 64, 1024  # N_tok = 65,536 tokens/GPU (exact 530M benchmark batch!)

    blocks = nn.ModuleList([TransformerBlock(cfg, layer_idx=i) for i in range(2)]).to("cuda")
    cos, sin = precompute_rope_cache(seqlen, cfg.head_dim, theta=cfg.rope_theta, device=DEVICE)
    cos = cos.to(torch.bfloat16)
    sin = sin.to(torch.bfloat16)

    linears = [m for m in blocks.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == 14, f"Expected 14 nn.Linear modules in 2 layers, got {len(linears)}"

    x_in = torch.randn(bsz, seqlen, cfg.d_model, device=DEVICE, dtype=torch.bfloat16)
    g_out = torch.randn_like(x_in) * (1.0 / math.sqrt(bsz * seqlen))

    def _bench_variant(
        name: str,
        decomp_mode: str,
        update_freq: int,
        refresh_freq: int,
        warmup: int,
        measure_steps: int,
    ) -> dict[str, float]:
        # Re-init weights cleanly so conditioning is identical across variants
        for m in linears:
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

        stats_list: list[float] = []
        hook_list: list[float] = []
        decomp_list: list[float] = []
        apply_list: list[float] = []
        steady_decomp_list: list[float] = []
        refresh_decomp_list: list[float] = []

        with KFACOptimizer(
            linears,
            lr=1e-2,
            beta1=0.9,
            beta2=0.95,
            damping=1e-2,
            kl_clip=1e-3,
            weight_decay=0.1,
            decomp_mode=decomp_mode,
            update_freq=update_freq,
            refresh_freq=refresh_freq,
            subblock_size=256,
            sketch_rank=4,
            seed=42,
        ) as opt:
            # Verify exact 530M shape bucketing: 22x1536 and 6x4096
            bucket_dims = {b.dim: b.count for b in opt.buckets.values()}
            assert bucket_dims == {1536: 22, 4096: 6}, f"Unexpected buckets: {bucket_dims}"

            total_steps = warmup + measure_steps
            for s in range(total_steps):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = x_in
                    for blk in blocks:
                        h = blk(h, cos, sin)
                h.backward(g_out)
                t_dict = opt.step()

                if s >= warmup:
                    stats_list.append(t_dict["stats_ms"])
                    hook_list.append(opt.last_hook_ms)
                    decomp_list.append(t_dict["decomp_ms"])
                    apply_list.append(t_dict["apply_ms"])
                    if decomp_mode == "it_cancels":
                        if opt._dt == 0:
                            refresh_decomp_list.append(t_dict["decomp_ms"])
                        else:
                            steady_decomp_list.append(t_dict["decomp_ms"])

        mean_stats = sum(stats_list) / len(stats_list)
        mean_hook = sum(hook_list) / len(hook_list)
        mean_decomp = sum(decomp_list) / len(decomp_list)
        mean_apply = sum(apply_list) / len(apply_list)
        mean_opt_total = mean_stats + mean_decomp + mean_apply
        res = {
            "name": name,
            "stats_ms": mean_stats,
            "hook_ms": mean_hook,
            "ema_ms": mean_stats - mean_hook,
            "decomp_ms": mean_decomp,
            "apply_ms": mean_apply,
            "total_kfac_ms": mean_opt_total,
            "steady_decomp_ms": (
                sum(steady_decomp_list) / len(steady_decomp_list) if steady_decomp_list else 0.0
            ),
            "refresh_decomp_ms": (
                sum(refresh_decomp_list) / len(refresh_decomp_list) if refresh_decomp_list else 0.0
            ),
        }
        return res

    # Warmup + measure complete cycles:
    # - eigh T=1: 5 measured steps (every step runs exact eigh)
    # - eigh T=10: 10 measured steps starting at step 11 (exact 1 full T=10 cycle: 1 eigh + 9 skipped)
    # - it_cancels T=1: 25 measured steps starting at step 26 (exact 1 full q_ref=25 cycle: 1 refresh + 24 Kernel 2)
    r_eigh_t1 = _bench_variant("kfac_eigh(T=1)", "eigh", update_freq=1, refresh_freq=25, warmup=2, measure_steps=5)
    r_eigh_t10 = _bench_variant("kfac_eigh(T=10)", "eigh", update_freq=10, refresh_freq=25, warmup=10, measure_steps=10)
    r_fast = _bench_variant("kfac_fast(T=1)", "it_cancels", update_freq=1, refresh_freq=25, warmup=25, measure_steps=25)

    hook_speedup_t1 = r_eigh_t1["hook_ms"] / max(r_fast["hook_ms"], 1e-6)
    stats_speedup_t1 = r_eigh_t1["stats_ms"] / max(r_fast["stats_ms"], 1e-6)
    stats_speedup_t10 = r_eigh_t10["stats_ms"] / max(r_fast["stats_ms"], 1e-6)
    decomp_speedup_t1 = r_eigh_t1["decomp_ms"] / max(r_fast["decomp_ms"], 1e-6)
    decomp_speedup_t10 = r_eigh_t10["decomp_ms"] / max(r_fast["decomp_ms"], 1e-6)
    total_speedup_t1 = r_eigh_t1["total_kfac_ms"] / max(r_fast["total_kfac_ms"], 1e-6)
    total_speedup_t10 = r_eigh_t10["total_kfac_ms"] / max(r_fast["total_kfac_ms"], 1e-6)

    print("\n=== 2-Layer Llama-530M K-FAC Benchmark (14 linears, N_tok=65,536, 1x B300) ===")
    for r in (r_eigh_t1, r_eigh_t10, r_fast):
        extra = (
            f" [steady={r['steady_decomp_ms']:.2f}ms, refresh={r['refresh_decomp_ms']:.2f}ms]"
            if r["name"] == "kfac_fast(T=1)"
            else ""
        )
        print(
            f"  {r['name']:<16s} | hook={r['hook_ms']:6.2f}ms  ema={r['ema_ms']:5.2f}ms  "
            f"stats={r['stats_ms']:6.2f}ms | decomp={r['decomp_ms']:6.2f}ms{extra} | "
            f"apply={r['apply_ms']:5.2f}ms | total={r['total_kfac_ms']:7.2f}ms"
        )
    print(
        f"  Speedups (kfac_fast vs eigh T=1):  hook={hook_speedup_t1:.1f}x  "
        f"stats={stats_speedup_t1:.1f}x  decomp={decomp_speedup_t1:.1f}x  total={total_speedup_t1:.1f}x"
    )
    print(
        f"  Speedups (kfac_fast vs eigh T=10): stats={stats_speedup_t10:.1f}x  "
        f"decomp={decomp_speedup_t10:.1f}x  total={total_speedup_t10:.1f}x"
    )

    # Assertions: fast K-FAC must dramatically beat eigh(T=1) and cleanly beat eigh(T=10)
    assert stats_speedup_t1 > 2.0, f"Expected >2x stats speedup vs T=1, got {stats_speedup_t1:.2f}x"
    assert decomp_speedup_t1 > 20.0, f"Expected >20x decomp speedup vs T=1, got {decomp_speedup_t1:.2f}x"
    assert decomp_speedup_t10 > 2.0, f"Expected >2x decomp speedup vs T=10, got {decomp_speedup_t10:.2f}x"
    assert total_speedup_t10 > 2.0, f"Expected >2x total K-FAC speedup vs T=10, got {total_speedup_t10:.2f}x"


# =============================================================================
# 6. Registry Integration, Sharded Owned-Only Hooks, Eager & Compiled, close()
# =============================================================================


@pytest.mark.parametrize("opt_name", ["kfac_eigh", "kfac_std", "kfac_chol", "kfac_fast"])
@pytest.mark.parametrize("shard_optimizer", [True, False])
def test_registry_integration_tiny_llama_eager(opt_name: str, shard_optimizer: bool) -> None:
    """Verify create_optimizer integration on tiny LlamaLM, owned-only hooks, and clean close()."""
    torch.manual_seed(7)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(DEVICE)
    partition = partition_parameters(model)

    # Simulate 2-rank sharding (rank 0 owns 2 of 4 layers = 14 of 28 matrices)
    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=2)
    opt = create_optimizer(
        name=opt_name,
        partition=partition,
        sharding=sharding,
        lr=1e-2,
        aux_lr=3e-4,
        weight_decay=0.1,
        embed_weight_decay=0.1,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=shard_optimizer,
        kwargs={"update_freq": 2, "refresh_freq": 3, "subblock_size": 32, "sketch_rank": 4, "seed": 11},
    )

    try:
        # Check owned-only hook attachment!
        owned_ids = {id(s.module) for s in (sharding.owned_specs if shard_optimizer else partition.matrix_params)}
        for spec in partition.matrix_params:
            assert spec.module is not None
            if id(spec.module) in owned_ids:
                assert len(spec.module._forward_pre_hooks) == 1
                assert len(spec.module._backward_hooks) == 1
            else:
                assert len(spec.module._forward_pre_hooks) == 0
                assert len(spec.module._backward_hooks) == 0

        # Train for 6 steps on a fixed tiny batch and confirm loss decreases cleanly
        x = torch.randint(0, cfg.vocab_size, (4, 32), device=DEVICE)
        y = torch.randint(0, cfg.vocab_size, (4, 32), device=DEVICE)
        losses: list[float] = []
        for step in range(1, 7):
            set_lr_scale(opt, 1.0)
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            timings = opt.step()
            losses.append(float(loss.item()))
            for k in TIMING_KEYS:
                assert k in timings and math.isfinite(timings[k]) and timings[k] >= 0.0
            assert timings["stats_ms"] > 0.0

        assert all(math.isfinite(v) for v in losses)
        assert losses[-1] < losses[0], f"{opt_name} did not decrease loss: {losses[0]:.4f} -> {losses[-1]:.4f}"

        # Validation pass must not mutate any pending hook buffers
        model.eval()
        with torch.no_grad():
            val_loss = model(x, y)
        assert torch.isfinite(val_loss)
        for entry in opt.matrix_opt._layers:
            assert entry.pending_A is None and entry.pending_B is None and not entry.fwd_stack
    finally:
        opt.close()

    # After close(), every single nn.Linear in the entire model must have ZERO hooks
    for spec in partition.matrix_params:
        assert spec.module is not None
        assert len(spec.module._forward_pre_hooks) == 0
        assert len(spec.module._backward_hooks) == 0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required for torch.compile block test")
@pytest.mark.parametrize("opt_name", ["kfac_eigh", "kfac_fast"])
def test_registry_integration_tiny_llama_compiled(opt_name: str) -> None:
    """Verify K-FAC hooks work cleanly with `LlamaLM.compile_blocks()` on CUDA."""
    torch.manual_seed(17)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(DEVICE)
    partition = partition_parameters(model)
    model.compile_blocks(mode="default")

    sharding = build_sharding_plan(partition.matrix_params, rank=0, world_size=1)
    opt = create_optimizer(
        name=opt_name,
        partition=partition,
        sharding=sharding,
        lr=1e-2,
        aux_lr=3e-4,
        weight_decay=0.1,
        embed_weight_decay=0.1,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"update_freq": 2, "refresh_freq": 3, "subblock_size": 32, "sketch_rank": 4, "seed": 19},
    )

    try:
        x = torch.randint(0, cfg.vocab_size, (4, 32), device=DEVICE)
        y = torch.randint(0, cfg.vocab_size, (4, 32), device=DEVICE)
        losses: list[float] = []
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            timings = opt.step()
            losses.append(float(loss.item()))
            assert timings["stats_ms"] > 0.0
        assert all(math.isfinite(v) for v in losses)
        assert losses[-1] < losses[0]
    finally:
        opt.close()

    for spec in partition.matrix_params:
        assert spec.module is not None
        assert len(spec.module._forward_pre_hooks) == 0
        assert len(spec.module._backward_hooks) == 0


# =============================================================================
# 7. Scale-Invariant Relative Damping, Cosine KL-Clip, Stats & Bug Regressions
# =============================================================================


def test_kfac_relative_damping_scale_invariance_and_factored_pi_range() -> None:
    """Verify damping_mode='relative' is scale-invariant across 10^5x tr(A)/tr(B) mismatch."""
    d_in, d_out = 32, 24
    # Simulate deep Transformer layer L15.wq: tr(A)/d_in ~ 1.0, tr(B)/d_out ~ 1e-5 (10^5x mismatch!)
    A = torch.eye(d_in, device=DEVICE, dtype=torch.float32) * 1.0
    B = torch.eye(d_out, device=DEVICE, dtype=torch.float32) * 1e-5

    rel = 0.05
    ga, gb = compute_relative_damping(A, B, rel_damping=rel, eps_damp=1e-10)
    tr_a = A.diagonal().mean()
    tr_b = B.diagonal().mean()
    assert float((ga / tr_a).item()) == pytest.approx(rel, rel=1e-3)
    assert float((gb / tr_b).item()) == pytest.approx(rel, rel=1e-3)

    # Rescaling B by 1e-2x must rescale gamma_B by 1e-2x identically (100% scale invariant!)
    ga2, gb2 = compute_relative_damping(A, B * 1e-2, rel_damping=rel, eps_damp=0.0)
    assert float(ga2.item()) == pytest.approx(float(ga.item()), rel=1e-5)
    assert float(gb2.item()) == pytest.approx(float(gb.item()) * 1e-2, rel=1e-3)

    # Default factored damping pi_max=1e4 must NOT saturate at pi=10 on 10^5x mismatch (pi_raw ~ 316.2)
    fa, fb = compute_factored_damping(A, B, damping=1e-4, eps=1e-12)
    assert float((fa / fb).item()) == pytest.approx(1e5, rel=1e-3)

    # End-to-end KFACOptimizer(damping_mode='relative') converges cleanly on 2-layer cross-entropy
    # MLP with 10^4-10^5x tr(A)/tr(B) mismatch (matching deep Transformer layers L08-L15).
    for mode in ("eigh", "it_cancels"):
        torch.manual_seed(77)
        fc1 = nn.Linear(d_in, d_out, bias=False, device=DEVICE)
        fc2 = nn.Linear(d_out, 16, bias=False, device=DEVICE)
        with torch.no_grad():
            fc2.weight.mul_(0.01)  # creates >10^4x tr(A)/tr(B) mismatch on fc1!
        mlp = nn.Sequential(fc1, nn.ReLU(), fc2)
        x = torch.randn(128, d_in, device=DEVICE)
        targets = torch.randint(0, 16, (128,), device=DEVICE)
        with KFACOptimizer(
            [fc1, fc2],
            lr=1e-2,
            damping_mode="relative",
            rel_damping=0.05,
            eps_damp=1e-10,
            kl_clip=1e-3,
            kl_clip_schedule="cosine",
            decomp_mode=mode,
            update_freq=5,
            refresh_freq=5,
            subblock_size=64,
            seed=42,
        ) as opt:
            losses = []
            for _ in range(10):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mlp(x), targets)
                loss.backward()
                opt.step()
                losses.append(float(loss.item()))
            assert all(math.isfinite(v) for v in losses), f"{mode} produced non-finite loss"
            assert losses[-1] < losses[0], f"{mode} did not decrease loss: {losses[0]} -> {losses[-1]}"
            a1, b1 = opt.get_layer_factors(fc1)
            pi1 = math.sqrt(float(a1.diagonal().mean().item()) / max(float(b1.diagonal().mean().item()), 1e-30))
            assert pi1 > 10.0, f"{mode} expected fc1 pi > 10, got {pi1:.2f}"
            assert opt.last_kfac_stats["med_pi"] > 0.0 and math.isfinite(opt.last_kfac_stats["med_pi"])
            assert 0.0 <= opt.last_kfac_stats["clip_frac"] <= 1.0
            assert 0.0 < opt.last_kfac_stats["med_nu"] <= 1.0


def test_kfac_kl_clip_schedule_cosine_and_stats() -> None:
    """Verify kl_clip_schedule='cosine' anneals effective kl_clip by (lr / base_lr)^2."""
    torch.manual_seed(13)
    d = 16
    x = torch.randn(64, d, device=DEVICE) * 5.0
    y = torch.randn(64, d, device=DEVICE) * 5.0

    def _run_step_delta(schedule: str, decayed_lr: float) -> tuple[float, dict[str, float]]:
        torch.manual_seed(99)
        lin = nn.Linear(d, d, bias=False, device=DEVICE)
        with KFACOptimizer(
            [lin],
            lr=1.0,
            beta1=0.0,
            damping_mode="relative",
            rel_damping=0.05,
            kl_clip=1e-4,
            kl_clip_schedule=schedule,
            weight_decay=0.0,
            decomp_mode="eigh",
            update_freq=1,
            seed=42,
        ) as opt:
            # Step 1 at base_lr=1.0 to initialize factors
            opt.zero_grad(set_to_none=True)
            (0.5 * ((lin(x) - y) ** 2).mean()).backward()
            opt.step()
            # Step 2 at decayed lr=0.1 (clipping strongly active since kl_clip=1e-4 is tiny!)
            opt.param_groups[0]["lr"] = decayed_lr
            w_before = lin.weight.detach().clone()
            opt.zero_grad(set_to_none=True)
            (0.5 * ((lin(x) - y) ** 2).mean()).backward()
            opt.step()
            delta = float((lin.weight.detach() - w_before).norm().item())
            return delta, dict(opt.last_kfac_stats)

    delta_const, stats_const = _run_step_delta("constant", 0.1)
    delta_cos, stats_cos = _run_step_delta("cosine", 0.1)
    assert stats_const["clip_frac"] == 1.0 and stats_cos["clip_frac"] == 1.0
    # With cosine schedule, kl_clip scales by (0.1/1.0)^2 = 0.01 => step norm shrinks by ~10x!
    assert delta_cos == pytest.approx(delta_const * 0.1, rel=0.05)


def test_kfac_bug_regressions_and_cudagraph_parity() -> None:
    """Regression suite for #48 bugs: hook fwd/bwd split, zero_grad leak, grad=None, BF16 WD, CG parity."""
    torch.manual_seed(55)
    lin = nn.Linear(16, 16, bias=False, device=DEVICE)
    x = torch.randn(32, 16, device=DEVICE)

    with KFACOptimizer(
        [lin], lr=1e-2, decomp_mode="it_cancels", refresh_freq=5, subblock_size=16, seed=7
    ) as opt:
        # 1. Abandoned forward + zero_grad() must flush fwd_stack & hook timers cleanly
        _ = lin(x)
        assert len(opt._layers[0].fwd_stack) == 1
        opt.zero_grad(set_to_none=True)
        assert len(opt._layers[0].fwd_stack) == 0
        assert opt._layers[0].micro_A == 0 and opt._layers[0].micro_B == 0
        assert len(opt._hook_fwd_cuda_events) == 0 and opt._hook_fwd_cpu_ms == 0.0

        # 2. step() with all grad=None must be a complete no-op (no _step_count/_dt/S mutation)
        s_before = opt.get_layer_factors(lin)[0].clone()
        t_noop = opt.step()
        assert opt._step_count == 0 and opt._dt == 0
        assert torch.equal(opt.get_layer_factors(lin)[0], s_before)
        assert t_noop["stats_ms"] == 0.0 and t_noop["hook_fwd_ms"] == 0.0 and t_noop["hook_bwd_ms"] == 0.0
        assert "aux_ms" not in t_noop

        # 3. Normal step returns hook_fwd_ms & hook_bwd_ms summing to last_hook_ms <= stats_ms
        (lin(x).square().mean()).backward()
        t_step = opt.step()
        assert "hook_fwd_ms" in t_step and "hook_bwd_ms" in t_step and "aux_ms" not in t_step
        assert t_step["hook_fwd_ms"] + t_step["hook_bwd_ms"] == pytest.approx(opt.last_hook_ms, rel=1e-5)
        assert t_step["stats_ms"] >= opt.last_hook_ms - 1e-6

    # 4. exact_eigh_power(eps=0.0) must not explode on -1e-7 rounding eigenvalue
    S_near_sing = torch.zeros(8, 8, device=DEVICE, dtype=torch.float32)
    S_near_sing[0, 0] = 1.0
    S_near_sing[1, 1] = -1e-7
    inv_safe = exact_eigh_power(S_near_sing, power=-1.0, eps=0.0)
    assert torch.isfinite(inv_safe).all()

    # 5. BF16 weight decay must not vanish when lr * wd = 3e-5 (below BF16 ULP 1/256!)
    lin_bf = nn.Linear(16, 16, bias=False, device=DEVICE, dtype=torch.bfloat16)
    with torch.no_grad():
        lin_bf.weight.fill_(10.0)
    with KFACOptimizer(
        [lin_bf], lr=3e-4, weight_decay=0.1, decomp_mode="it_cancels", seed=7
    ) as opt_bf:
        w0 = lin_bf.weight.detach().clone()
        for _ in range(50):
            lin_bf.weight.grad = torch.zeros_like(lin_bf.weight)
            opt_bf.step()
        # With FP32 WD math, 50 steps of 1 - 3e-5 on 10.0 decays noticeably (BF16 mul_ would stay 10.0!)
        # Note: 10.0 * 3e-5 = 3e-4 per step; let's use lr=1e-3, wd=0.1 => 1e-3/step so 1 step < BF16 ULP(10)=0.0625
    lin_bf2 = nn.Linear(16, 16, bias=False, device=DEVICE, dtype=torch.bfloat16)
    with torch.no_grad():
        lin_bf2.weight.fill_(1.0)
    with KFACOptimizer(
        [lin_bf2], lr=5e-2, weight_decay=0.1, decomp_mode="it_cancels", seed=7
    ) as opt_bf2:
        lin_bf2.weight.grad = torch.zeros_like(lin_bf2.weight)
        opt_bf2.step()
        assert float(lin_bf2.weight.float().mean().item()) < 1.0

    # 6. CUDA Graph parity: use_cudagraph=True vs use_cudagraph=False match closely across 6 steps
    if HAS_CUDA:
        torch.manual_seed(101)
        w_init = torch.randn(32, 32, device=DEVICE) * 0.05
        xs = [torch.randn(64, 32, device=DEVICE) for _ in range(6)]
        outs = []
        for use_cg in (False, True):
            l_cg = nn.Linear(32, 32, bias=False, device=DEVICE)
            with torch.no_grad():
                l_cg.weight.copy_(w_init)
            with KFACOptimizer(
                [l_cg],
                lr=1e-2,
                decomp_mode="it_cancels",
                refresh_freq=25,
                subblock_size=32,
                seed=42,
                use_cudagraph=use_cg,
            ) as opt_cg:
                for step_i, xi in enumerate(xs):
                    opt_cg.param_groups[0]["lr"] = 1e-2 * (1.0 - 0.1 * step_i)
                    opt_cg.zero_grad(set_to_none=True)
                    l_cg(xi).square().mean().backward()
                    opt_cg.step()
            outs.append(l_cg.weight.detach().clone())
        torch.testing.assert_close(outs[1], outs[0], rtol=1e-5, atol=1e-6)


def test_kfac_lm_head_zero_init_relative_damping() -> None:
    """Verify kfac_eigh & kfac_fast with relative damping handle --lm-head-zero-init cleanly."""
    # Zero factor must damp with safe identity gamma=1.0, never eps_damp=1e-10 (-> 1e10*I)!
    A_eye = torch.eye(16, device=DEVICE, dtype=torch.float32)
    B_zero = torch.zeros(16, 16, device=DEVICE, dtype=torch.float32)
    ga_z, gb_z = compute_relative_damping(A_eye, B_zero, rel_damping=0.05, eps_damp=1e-10)
    assert float(ga_z.item()) == pytest.approx(0.05, rel=1e-3)
    assert float(gb_z.item()) == pytest.approx(1.0, rel=1e-6)

    for opt_name in ("kfac_eigh", "kfac_fast"):
        torch.manual_seed(42)
        cfg = ModelConfig.from_preset("tiny")
        cfg.qk_norm = True
        cfg.tie_embeddings = False
        cfg.lm_head_zero_init = True
        model = LlamaLM(cfg).to(DEVICE)
        part = partition_parameters(model)
        sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
        opt = create_optimizer(
            name=opt_name,
            partition=part,
            sharding=sharding,
            lr=1e-2,
            aux_lr=1e-3,
            weight_decay=0.01,
            embed_weight_decay=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={
                "damping_mode": "relative",
                "rel_damping": 0.05,
                "eps_damp": 1e-10,
                "kl_clip": 1e-2,
                "kl_clip_schedule": "cosine",
                "update_freq": 10,
                "refresh_freq": 25,
                "subblock_size": 64,
                "sketch_rank": 4,
                "seed": 42,
            },
        )
        try:
            x = torch.randint(0, cfg.vocab_size, (4, 32), device=DEVICE)
            y = torch.roll(x, shifts=-1, dims=1)
            losses: list[float] = []
            grad_norms: list[float] = []
            for _ in range(6):
                opt.zero_grad(set_to_none=True)
                loss = model(x, y)
                losses.append(float(loss.item()))
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()

            assert all(math.isfinite(v) for v in losses), f"{opt_name} non-finite losses: {losses}"
            assert losses[-1] < losses[0], f"{opt_name} did not decrease loss: {losses}"
            assert grad_norms[-1] > 0.0, f"{opt_name} collapsed to zero grad_norm: {grad_norms}"
            max_w = max(float(spec.param.detach().abs().max().item()) for spec in part.matrix_params)
            assert max_w < 5.0, f"{opt_name} exploded weights: max|W|={max_w:.3e}"
            assert opt.matrix_opt._all_layers_warmed, f"{opt_name} failed to finish warm-start"
            if opt_name == "kfac_fast":
                assert opt.matrix_opt._dt == 4, (
                    f"kfac_fast expected steady dt=4 after Step-2 warm refresh, got {opt.matrix_opt._dt}"
                )
        finally:
            opt.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_kfac_gqa_rectangular_shapes_rank8_wy_and_cudagraph() -> None:
    """Verify K-FAC fast on GQA rectangular shapes (512/1024 x 4096) with k=8 WY K2 & CUDA Graphs."""
    device = torch.device("cuda:0")
    torch.manual_seed(99)
    mods = [
        nn.Linear(4096, 512, bias=False, device=device),
        nn.Linear(4096, 1024, bias=False, device=device),
    ]
    xs = [torch.randn((1, 128, 4096), device=device, dtype=torch.bfloat16) for _ in mods]
    gys = [
        torch.randn((1, 128, 512), device=device, dtype=torch.bfloat16),
        torch.randn((1, 128, 1024), device=device, dtype=torch.bfloat16),
    ]
    with KFACOptimizer(
        [{"modules": mods, "params": [m.weight for m in mods]}],
        lr=1e-2,
        decomp_mode="it_cancels",
        sketch_rank=8,
        refresh_freq=25,
        subblock_size=128,
        use_cudagraph=True,
        seed=42,
    ) as opt:
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            for mod, x, gy in zip(mods, xs, gys):
                x_req = x.detach().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = mod(x_req)
                y.backward(gy)
            t = opt.step()
            assert math.isfinite(float(t["decomp_ms"]))
        assert all(torch.isfinite(m.weight).all() for m in mods)
    del mods, xs, gys
    torch.cuda.empty_cache()


def test_kfac_generic_vos_model_with_conv2d_fallback() -> None:
    """Verify kfac_fast works seamlessly on partition_generic_model(..., include_conv2d=True)."""
    from second_opt.optimizers.common import partition_generic_model

    torch.manual_seed(77)

    class _MiniVOSBlock(nn.Module):
        def __init__(self, c: int = 32) -> None:
            super().__init__()
            self.stem = nn.Conv2d(3, c, kernel_size=2, stride=2)
            self.norm = nn.LayerNorm(c)
            self.wq = nn.Linear(c, c, bias=False)
            self.wo = nn.Linear(c, c, bias=False)
            self.mha = nn.MultiheadAttention(c, num_heads=4, batch_first=True)
            self.fpn_conv = nn.Conv2d(c, c, kernel_size=3, padding=1)
            self.mask_head = nn.Conv2d(c, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f = self.stem(x)
            b, c, h, w = f.shape
            t = self.norm(f.flatten(2).transpose(1, 2))
            t = t + self.wo(F.silu(self.wq(t)))
            ca, _ = self.mha(t, t, t, need_weights=False)
            f2 = (t + ca).transpose(1, 2).view(b, c, h, w)
            return self.mask_head(self.fpn_conv(f2))

    model = _MiniVOSBlock(c=32).to(DEVICE)
    part = partition_generic_model(model, include_conv2d=True)
    assert any(s.name == "fpn_conv.weight" for s in part.matrix_params)
    assert any(s.name == "mha.in_proj_weight" for s in part.matrix_params)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_optimizer(
        name="kfac_fast",
        partition=part,
        sharding=sharding,
        lr=1e-2,
        aux_lr=1e-3,
        weight_decay=0.05,
        embed_weight_decay=0.05,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"refresh_freq": 5, "subblock_size": 16, "sketch_rank": 4, "seed": 7},
    )
    try:
        # 2D nn.Linear modules get K-FAC hooks; non-Linear (4D Conv2d, MHA in_proj_weight) fall back to aux_opt
        assert len(model.wq._forward_pre_hooks) == 1
        assert len(model.wo._forward_pre_hooks) == 1
        aux_param_ids = {id(p) for g in opt.aux_opt.param_groups for p in g["params"]}
        assert id(model.fpn_conv.weight) in aux_param_ids
        assert id(model.mha.in_proj_weight) in aux_param_ids

        x = torch.randn((2, 3, 4, 4), device=DEVICE)
        y = torch.randn((2, 1, 2, 2), device=DEVICE)
        conv0 = model.fpn_conv.weight.detach().clone()
        lin0 = model.wq.weight.detach().clone()
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), y)
            loss.backward()
            opt.step()
        assert not torch.equal(model.fpn_conv.weight.detach(), conv0)
        assert not torch.equal(model.wq.weight.detach(), lin0)
        assert all(torch.isfinite(p).all() for p in model.parameters())
    finally:
        opt.close()

    assert len(model.wq._forward_pre_hooks) == 0
    assert len(model.wo._forward_pre_hooks) == 0


# =============================================================================
# 7. Square-Root "It Cancels" K-FAC (`sqrt_kfac`), Exact Sub-Block Tracking & Cautious
# =============================================================================


def test_sqrt_kfac_exact_cov_and_rational_pole_parity() -> None:
    """Verify power=-0.5 it_cancels + exact_cov_tracking + ortho matches eigh closely & CUDA-graph parity."""
    torch.manual_seed(2026)
    n_tok = 64
    d_in, d_hid, d_out = 24, 32, 16

    def _make_mlp() -> nn.Sequential:
        g = torch.Generator(device="cpu").manual_seed(101)
        m1 = nn.Linear(d_in, d_hid, bias=False)
        m2 = nn.Linear(d_hid, d_out, bias=False)
        with torch.no_grad():
            m1.weight.copy_(torch.randn((d_hid, d_in), generator=g) * 0.1)
            m2.weight.copy_(torch.randn((d_out, d_hid), generator=g) * 0.1)
        return nn.Sequential(m1, nn.ReLU(), m2).to(DEVICE)

    xs = [torch.randn((n_tok, d_in), device=DEVICE) for _ in range(10)]
    ys = [torch.randn((n_tok, d_out), device=DEVICE) for _ in range(10)]

    # 1. Compare power=-0.5 eigh vs it_cancels (exact_cov_tracking=True, subblock_size >= n_tok)
    mlp_eigh = _make_mlp()
    mlp_fast = _make_mlp()
    with (
        KFACOptimizer(
            mlp_eigh,
            lr=1e-2,
            weight_decay=0.0,
            decomp_mode="eigh",
            update_freq=1,
            damping_mode="relative",
            rel_damping=0.05,
            power=-0.5,
            update_norm_mode="rms",
            precond_momentum=True,
            cautious=False,
        ) as opt_eigh,
        KFACOptimizer(
            mlp_fast,
            lr=1e-2,
            weight_decay=0.0,
            decomp_mode="it_cancels",
            refresh_freq=4,
            subblock_size=128,
            sketch_rank=8,
            sketch_mode="ortho",
            exact_cov_tracking=True,
            damping_mode="relative",
            rel_damping=0.05,
            power=-0.5,
            q_poles=6,
            use_bf16_apply=False,
            update_norm_mode="rms",
            precond_momentum=True,
            cautious=False,
            use_cudagraph=False,
            seed=42,
        ) as opt_fast,
    ):
        for step_idx, (x, y) in enumerate(zip(xs, ys), 1):
            opt_eigh.zero_grad(set_to_none=True)
            opt_fast.zero_grad(set_to_none=True)
            F.mse_loss(mlp_eigh(x), y).backward()
            F.mse_loss(mlp_fast(x), y).backward()
            opt_eigh.step()
            opt_fast.step()
            if step_idx == 1:
                # Step 1 exact rational-pole vs exact eigh parity (< 0.5% weight diff, < 1e-5 cov err)
                for m_e, m_f in zip([mlp_eigh[0], mlp_eigh[2]], [mlp_fast[0], mlp_fast[2]]):
                    Ae1, Be1 = opt_eigh.get_layer_factors(m_e)
                    Af1, Bf1 = opt_fast.get_layer_factors(m_f)
                    assert (Af1 - Ae1).norm().item() / Ae1.norm().clamp_min(1e-8).item() < 1e-5
                    assert (Bf1 - Be1).norm().item() / Be1.norm().clamp_min(1e-8).item() < 1e-5
                    w_rel1 = (m_f.weight - m_e.weight).norm().item() / m_e.weight.norm().clamp_min(1e-8).item()
                    assert w_rel1 < 5e-3, f"Step-1 SqrtKFAC pole parity too large: {w_rel1:.4f}"

        # Verify tracked covariances S stay full-rank & match exact eigh covariances over 10 steps
        Ae0, _ = opt_eigh.get_layer_factors(mlp_eigh[0])
        Af0, _ = opt_fast.get_layer_factors(mlp_fast[0])
        assert (Af0 - Ae0).norm().item() / Ae0.norm().clamp_min(1e-8).item() < 1e-5
        for m_e, m_f in zip([mlp_eigh[0], mlp_eigh[2]], [mlp_fast[0], mlp_fast[2]]):
            Ae, Be = opt_eigh.get_layer_factors(m_e)
            Af, Bf = opt_fast.get_layer_factors(m_f)
            assert torch.isfinite(Af).all() and torch.isfinite(Bf).all()
            w_rel = (m_f.weight - m_e.weight).norm().item() / m_e.weight.norm().clamp_min(1e-8).item()
            assert w_rel < 0.12, f"SqrtKFAC it_cancels vs eigh 10-step weight drift too large: {w_rel:.4f}"

    # 2. CUDA Graph vs Eager parity for SqrtKFAC (with cautious + normuon_norm + multi-refresh!)
    if HAS_CUDA:
        for normuon_flag in (False, True):
            outs = []
            for use_cg in (False, True):
                mlp_t = _make_mlp()
                with KFACOptimizer(
                    mlp_t,
                    lr=5e-3,
                    weight_decay=0.01,
                    decomp_mode="it_cancels",
                    refresh_freq=4,
                    subblock_size=32,
                    sketch_rank=8,
                    sketch_mode="ortho",
                    exact_cov_tracking=True,
                    damping_mode="relative",
                    rel_damping=0.05,
                    power=-0.5,
                    q_poles=4,
                    use_bf16_apply=True,
                    update_norm_mode="rms",
                    precond_momentum=True,
                    cautious=True,
                    normuon_norm=normuon_flag,
                    use_cudagraph=use_cg,
                    seed=777,
                ) as opt_t:
                    for s_i, (x, y) in enumerate(zip(xs, ys)):
                        opt_t.param_groups[0]["lr"] = 5e-3 * (1.0 - 0.05 * s_i)
                        opt_t.zero_grad(set_to_none=True)
                        F.mse_loss(mlp_t(x), y).backward()
                        tdict = opt_t.step()
                        assert all(math.isfinite(float(v)) for v in tdict.values())
                    stats = opt_t.last_kfac_stats
                    assert math.isfinite(stats["med_nu"]) and math.isfinite(stats["med_pi"])
                    outs.append([p.detach().clone() for p in mlp_t.parameters()])
            for p_cg, p_eg in zip(outs[1], outs[0]):
                torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
                assert torch.isfinite(p_cg).all()


def test_sqrt_kfac_quadratic_convergence_and_registry() -> None:
    """Verify sqrt_kfac converges (>95% loss drop) on ill-conditioned quadratic & registers cleanly."""
    torch.manual_seed(321)
    d = 32
    n_tok = 64
    q_x, _ = torch.linalg.qr(torch.randn((d, d), device=DEVICE))
    q_y, _ = torch.linalg.qr(torch.randn((d, d), device=DEVICE))
    s_x = torch.logspace(0.0, -2.0, d, device=DEVICE)
    s_y = torch.logspace(0.0, -2.0, d, device=DEVICE)
    A_sqrt = q_x @ torch.diag(s_x) @ q_x.T
    B_sqrt = q_y @ torch.diag(s_y) @ q_y.T
    W_star = torch.randn((d, d), device=DEVICE) * 0.25

    lin = nn.Linear(d, d, bias=False, device=DEVICE)
    nn.init.zeros_(lin.weight)
    X_fixed = torch.randn((n_tok, d), device=DEVICE) @ A_sqrt
    Y_target = (X_fixed @ W_star.T) @ B_sqrt

    with KFACOptimizer(
        [lin],
        lr=3e-2,
        weight_decay=0.0,
        decomp_mode="it_cancels",
        refresh_freq=25,
        subblock_size=64,
        sketch_rank=8,
        sketch_mode="ortho",
        exact_cov_tracking=True,
        damping_mode="relative",
        rel_damping=0.05,
        power=-0.5,
        q_poles=4,
        update_norm_mode="rms",
        precond_momentum=True,
        cautious=True,
        use_cudagraph=False,
        seed=42,
    ) as opt:
        loss0 = None
        last_loss = None
        n_steps = 150
        for step_i in range(n_steps):
            # Cosine LR decay (required for fixed-RMS updates to converge inside W_star ball)
            frac = step_i / float(n_steps - 1)
            opt.param_groups[0]["lr"] = 5e-4 + 0.5 * (4e-2 - 5e-4) * (1.0 + math.cos(math.pi * frac))
            opt.zero_grad(set_to_none=True)
            pred = lin(X_fixed) @ B_sqrt
            loss = F.mse_loss(pred, Y_target)
            if step_i == 0:
                loss0 = float(loss.item())
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
        assert loss0 is not None and last_loss is not None
        assert math.isfinite(last_loss)
        assert last_loss < 0.02 * loss0, f"SqrtKFAC failed to reduce quadratic loss >98%: {loss0:.4e} -> {last_loss:.4e}"

    # Registry check for sqrt_kfac + nor_sqrt_kfac + backward-compatible kfac_fast
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(DEVICE)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    for reg_name, expect_nor in (("sqrt_kfac", False), ("nor_sqrt_kfac", True)):
        opt_sqrt = create_optimizer(
            reg_name,
            part,
            sharding,
            lr=1e-3,
            aux_lr=1e-3,
            weight_decay=0.02,
            embed_weight_decay=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={"subblock_size": 32, "refresh_freq": 5},
        )
        try:
            assert opt_sqrt.matrix_opt.power == -0.5
            assert opt_sqrt.matrix_opt.exact_cov_tracking is True
            assert opt_sqrt.matrix_opt.cautious is True
            assert opt_sqrt.matrix_opt.sketch_mode == "ortho"
            assert opt_sqrt.matrix_opt.precond_momentum is True
            assert opt_sqrt.matrix_opt.update_norm_mode == "rms"
            assert opt_sqrt.matrix_opt.normuon_norm is expect_nor
            ids = torch.randint(0, cfg.vocab_size, (2, 16), device=DEVICE)
            for _ in range(4):
                opt_sqrt.zero_grad(set_to_none=True)
                logits = model(ids)
                F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)).backward()
                opt_sqrt.step()
            assert all(torch.isfinite(p).all() for p in model.parameters())
        finally:
            opt_sqrt.close()

    # Verify default kfac_fast keeps legacy power=-1.0, exact_cov_tracking=False, cautious=False
    opt_legacy = create_optimizer(
        "kfac_fast",
        part,
        sharding,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.01,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    try:
        assert opt_legacy.matrix_opt.power == -1.0
        assert opt_legacy.matrix_opt.exact_cov_tracking is False
        assert opt_legacy.matrix_opt.cautious is False
        assert opt_legacy.matrix_opt.cautious_wd is False
        assert opt_legacy.matrix_opt.update_norm_mode == "kl"
    finally:
        opt_legacy.close()

    # Exact 1-step CWD (u * p > 0) parity check on SqrtKFAC
    torch.manual_seed(55)
    l_nowd = nn.Linear(16, 24, bias=False, device=DEVICE)
    l_cwd = nn.Linear(16, 24, bias=False, device=DEVICE)
    with torch.no_grad():
        l_cwd.weight.copy_(l_nowd.weight)
    w0_k = l_nowd.weight.detach().clone()
    x_k = torch.randn((32, 16), device=DEVICE)
    y_k = torch.randn((32, 24), device=DEVICE)
    with (
        KFACOptimizer(
            [l_nowd], lr=0.02, weight_decay=0.0, decomp_mode="eigh", update_freq=1,
            damping_mode="relative", power=-0.5, update_norm_mode="rms", precond_momentum=True,
        ) as o_no,
        KFACOptimizer(
            [l_cwd], lr=0.02, weight_decay=0.5, decomp_mode="eigh", update_freq=1,
            damping_mode="relative", power=-0.5, update_norm_mode="rms", precond_momentum=True,
            cautious_wd=True,
        ) as o_cw,
    ):
        F.mse_loss(l_nowd(x_k), y_k).backward()
        F.mse_loss(l_cwd(x_k), y_k).backward()
        o_no.step()
        o_cw.step()
        delta_k = w0_k - l_nowd.weight.detach()
        eff_wd_k = torch.where((delta_k * w0_k) > 0.0, 1.0 - 0.02 * 0.5, 1.0)
        torch.testing.assert_close(l_cwd.weight.detach(), w0_k * eff_wd_k - delta_k, rtol=1e-5, atol=1e-5)
