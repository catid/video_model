"""Comprehensive unit tests and B300 kernel microbenchmarks for `it_cancels` & `common`."""

from __future__ import annotations

import math

import pytest
import torch

from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.optimizers.common import (
    StepTimingRecorder,
    build_hybrid_matrix_optimizer,
    exact_eigh_power,
    select_owned_specs,
)
from second_opt.optimizers.it_cancels import (
    apply_poles_left,
    apply_poles_right,
    apply_poles_twosided,
    batched_cholesky_inv_and_aw_refresh,
    batched_cholesky_inv_rank1_update_,
    batched_cholesky_inv_rankk_update_,
    batched_cholesky_inv_refresh,
    batched_doublesided_sym_rank1_update_,
    batched_doublesided_sym_rankk_update_,
    clear_workspace_cache,
    compute_rational_poles,
    estimate_max_eigenvalue,
    materialize_poles,
    no_tf32,
    ref_doublesided_sym_rank1_update,
    ref_pinv_rank1_update,
)


def _make_well_conditioned_spd(
    batch: int,
    r: int,
    *,
    kappa: float = 100.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> torch.Tensor:
    dev = torch.device(device)
    if r == 1:
        return torch.ones((batch, 1, 1), dtype=dtype, device=dev).contiguous()
    if dev.type == "cuda" and r >= 512:
        # Fast GPU batched QR (seconds -> milliseconds for r=4096)
        g = torch.Generator(device=dev).manual_seed(seed)
        eigs = torch.logspace(math.log10(1.0 / kappa), 0.0, r, dtype=torch.float64, device=dev)
        q, _ = torch.linalg.qr(torch.randn((batch, r, r), generator=g, dtype=torch.float64, device=dev))
        S = torch.bmm(q * eigs.view(1, 1, r), q.mT)
        S = 0.5 * (S + S.mT)
        return S.to(dtype=dtype).contiguous()
    g = torch.Generator(device="cpu").manual_seed(seed)
    mats = []
    eigs = torch.logspace(math.log10(1.0 / kappa), 0.0, r, dtype=torch.float64)
    for _ in range(batch):
        q, _ = torch.linalg.qr(torch.randn((r, r), generator=g, dtype=torch.float64))
        mats.append((q * eigs.unsqueeze(0)) @ q.T)
    S = torch.stack(mats, dim=0)
    S = 0.5 * (S + S.mT)
    return S.to(device=dev, dtype=dtype).contiguous()


def _exact_fp64_state(G: torch.Tensor, M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    G64 = G.to(torch.float64)
    M64 = M.to(torch.float64)
    L = torch.linalg.cholesky(0.5 * (G64 + G64.mT))
    r = G64.shape[-1]
    eye = torch.eye(r, device=G64.device, dtype=torch.float64).expand_as(L)
    P = torch.linalg.solve_triangular(L, eye, upper=False).tril_()
    Aw = torch.bmm(torch.bmm(P, M64), P.mT)
    Aw = 0.5 * (Aw + Aw.mT)
    return P, Aw


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.to(torch.float64)
    e = expected.to(torch.float64)
    return float((a - e).norm() / e.norm().clamp_min(1e-30))


# =============================================================================
# Invariant #1: Core "It Cancels" Algebraic Exactness (FP64 & CUDA FP32)
# =============================================================================


@pytest.mark.parametrize("r", [1, 33, 64, 129, 512])
@pytest.mark.parametrize("batch", [1, 4])
def test_it_cancels_fp64_exact_single_and_multistep_ema(r: int, batch: int) -> None:
    """Spec 8.2 Invariant #1 (FP64): single-step & 25-step unscaled EMA rel err < 1e-12."""
    G0 = _make_well_conditioned_spd(batch, r, kappa=50.0, dtype=torch.float64, seed=10 + r + batch)
    M0 = G0 - (0.5 / 50.0) * torch.eye(r, dtype=torch.float64).unsqueeze(0)
    P_exact0, Aw_exact0 = _exact_fp64_state(G0, M0)

    P1 = P_exact0.clone()
    P2 = P_exact0.clone()
    Aw2 = Aw_exact0.clone()

    gen = torch.Generator().manual_seed(100 + r)
    beta2 = 0.95
    G = G0.clone()
    M = M0.clone()

    for step in range(1, 26):
        z = torch.randn((batch, r), generator=gen, dtype=torch.float64) * (0.2 / math.sqrt(r))
        gamma = (1.0 - beta2) * (beta2 ** (-step))
        z_scaled = math.sqrt(gamma) * z

        G = beta2 * G + (1.0 - beta2) * torch.einsum("bi,bj->bij", z, z)
        M = beta2 * M + (1.0 - beta2) * torch.einsum("bi,bj->bij", z, z)

        P1 = ref_pinv_rank1_update(P1, z_scaled)
        P2, Aw2 = ref_doublesided_sym_rank1_update(P2, Aw2, z_scaled)

        # Check exact unscaled-EMA relation at step 1 and step 25
        if step in (1, 25):
            G_tilde = (beta2 ** (-step)) * G + (G0 - G0)  # beta2^{-step} * G_step
            # Remember: G_tilde_0 = G0, so G_tilde = G0 + sum (1-b2) b2^{-tau} z z^T = b2^{-step} G
            M_tilde = (beta2 ** (-step)) * M
            P_ref, Aw_ref = _exact_fp64_state(G_tilde, M_tilde)
            assert _rel_err(P1, P_ref) < 1e-12
            assert _rel_err(P2, P_ref) < 1e-12
            assert _rel_err(Aw2, Aw_ref) < 1e-12
            # Upper triangle bitwise zero
            if r > 1:
                upper_mask = torch.triu(torch.ones(r, r, dtype=torch.bool), diagonal=1)
                assert torch.all(P1[:, upper_mask] == 0.0)
                assert torch.all(P2[:, upper_mask] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("r", [1, 33, 64, 129, 512, 1536])
@pytest.mark.parametrize("batch", [1, 4, 24])
def test_it_cancels_cuda_triton_single_step_accuracy(r: int, batch: int) -> None:
    """Spec 8.2 Invariant #1 (CUDA FP32 Triton): single-step rel err < 2e-6, bitwise 0 upper tri."""
    device = torch.device("cuda")
    if r == 1536 and batch == 24:
        # Keep test fast while still exercising large batch*r^2 int64 indexing
        pass
    G64 = _make_well_conditioned_spd(batch, r, kappa=50.0, dtype=torch.float64, device=device, seed=42 + r + batch)
    M64 = G64 - 0.01 * torch.eye(r, dtype=torch.float64, device=device).unsqueeze(0)
    P0_64, Aw0_64 = _exact_fp64_state(G64, M64)

    gen = torch.Generator(device="cpu").manual_seed(777 + r + batch)
    z64 = (torch.randn((batch, r), generator=gen, dtype=torch.float64) * (0.3 / math.sqrt(r))).to(device)
    Gp64 = G64 + torch.einsum("bi,bj->bij", z64, z64)
    Mp64 = M64 + torch.einsum("bi,bj->bij", z64, z64)
    Pp_ref, Awp_ref = _exact_fp64_state(Gp64, Mp64)

    P1 = P0_64.float().tril_().contiguous()
    P2 = P0_64.float().tril_().contiguous()
    Aw2 = Aw0_64.float().contiguous()
    z32 = z64.float().contiguous()

    batched_cholesky_inv_rank1_update_(P1, z32)
    batched_doublesided_sym_rank1_update_(P2, Aw2, z32)

    assert _rel_err(P1, Pp_ref) < 2e-6
    assert _rel_err(P2, Pp_ref) < 2e-6
    assert _rel_err(Aw2, Awp_ref) < 2e-6

    if r > 1:
        upper_mask = torch.triu(torch.ones(r, r, dtype=torch.bool, device=device), diagonal=1)
        assert torch.all(P1[:, upper_mask] == 0.0)
        assert torch.all(P2[:, upper_mask] == 0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_it_cancels_cuda_triton_25step_and_zero_guard() -> None:
    """Spec 8.2 Invariant #1: 25-step FP32 drift < 5e-5, rank-k pole broadcast, and z=0 exact identity."""
    device = torch.device("cuda")
    r, batch = 129, 4
    G64 = _make_well_conditioned_spd(batch, r, kappa=100.0, dtype=torch.float64, device=device, seed=123)
    M64 = G64 - 0.005 * torch.eye(r, dtype=torch.float64, device=device).unsqueeze(0)
    P0_64, Aw0_64 = _exact_fp64_state(G64, M64)

    # Zero-vector identity guard (bitwise equal)
    P_zero = P0_64.float().tril_().contiguous()
    Aw_zero = Aw0_64.float().contiguous()
    P_orig = P_zero.clone()
    Aw_orig = Aw_zero.clone()
    z_zero = torch.zeros((batch, r), dtype=torch.float32, device=device)
    batched_cholesky_inv_rank1_update_(P_zero, z_zero)
    assert torch.equal(P_zero, P_orig)
    batched_doublesided_sym_rank1_update_(P_zero, Aw_zero, z_zero)
    assert torch.equal(P_zero, P_orig)
    assert torch.equal(Aw_zero, Aw_orig)

    # 25-step rank-2 unscaled EMA trajectory
    P1 = P0_64.float().tril_().contiguous()
    P2 = P0_64.float().tril_().contiguous()
    Aw2 = Aw0_64.float().contiguous()
    G_acc = G64.clone()
    M_acc = M64.clone()
    gen = torch.Generator(device="cpu").manual_seed(999)
    beta2 = 0.95

    for step in range(1, 26):
        Z64 = (torch.randn((batch, r, 2), generator=gen, dtype=torch.float64) * (0.2 / math.sqrt(r))).to(device)
        gamma = (1.0 - beta2) * (beta2 ** (-step))
        Z_sc64 = math.sqrt(gamma) * Z64
        G_acc = G_acc + torch.bmm(Z_sc64, Z_sc64.mT)
        M_acc = M_acc + torch.bmm(Z_sc64, Z_sc64.mT)
        batched_cholesky_inv_rankk_update_(P1, Z_sc64.float())
        batched_doublesided_sym_rankk_update_(P2, Aw2, Z_sc64.float(), symmetrize=True)

    P_ref, Aw_ref = _exact_fp64_state(G_acc, M_acc)
    assert _rel_err(P1, P_ref) < 5e-5
    assert _rel_err(P2, P_ref) < 5e-5
    assert _rel_err(Aw2, Aw_ref) < 5e-5

    # Test 4D pole-broadcasted rank-k update (M, q, r, r) with Z (M, r, k)
    M_cnt, q = 3, 4
    S_m = _make_well_conditioned_spd(M_cnt, r, kappa=50.0, dtype=torch.float32, device=device, seed=55)
    shifts = torch.tensor([1e-3, 1e-2, 1e-1, 1.0], dtype=torch.float32, device=device)
    P_4d = batched_cholesky_inv_refresh(S_m, shifts=shifts)
    assert P_4d.shape == (M_cnt, q, r, r)
    Z_m = (torch.randn((M_cnt, r, 4), generator=gen, dtype=torch.float32) * 0.1).to(device)
    batched_cholesky_inv_rankk_update_(P_4d, Z_m)

    # Compare against exact fresh refresh after adding Z_m Z_m^T
    S_m_updated = S_m + torch.bmm(Z_m, Z_m.mT)
    P_4d_ref = batched_cholesky_inv_refresh(S_m_updated, shifts=shifts)
    assert _rel_err(P_4d, P_4d_ref) < 5e-6


def test_refresh_jitter_escalation_and_no_tf32() -> None:
    """Verify refresh handles rank-deficient / near-singular matrices cleanly and no_tf32 restores."""
    r = 32
    # Rank-deficient PSD matrix (zero eigenvalues)
    A = torch.randn(2, r, 4, dtype=torch.float32)
    S_sing = torch.bmm(A, A.mT)
    P = batched_cholesky_inv_refresh(S_sing, jitter=1e-5)
    assert P.shape == (2, r, r)
    assert torch.isfinite(P).all()
    assert torch.all(torch.triu(P, diagonal=1) == 0.0)

    # Test Aw refresh matches exact
    S_pd = _make_well_conditioned_spd(2, r, kappa=20.0, dtype=torch.float64, seed=7)
    damp = torch.tensor([0.1, 0.25], dtype=torch.float64)
    P_aw, Aw = batched_cholesky_inv_and_aw_refresh(S_pd, damp)
    G_pd = S_pd + torch.diag_embed(damp.unsqueeze(-1).expand(2, r))
    P_ex, Aw_ex = _exact_fp64_state(G_pd, S_pd)
    assert _rel_err(P_aw, P_ex) < 1e-13
    assert _rel_err(Aw, Aw_ex) < 1e-13

    if torch.cuda.is_available():
        prev_m = torch.backends.cuda.matmul.allow_tf32
        prev_c = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with no_tf32():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


# =============================================================================
# Invariant #2: Zolotarev–Lawson Rational Poles, SPD & Guaranteed Descent
# =============================================================================


@pytest.mark.parametrize("alpha", [0.5, 0.25])
@pytest.mark.parametrize("q,max_tol", [(4, 0.012), (6, 0.0015)])
def test_rational_poles_accuracy_and_positivity(alpha: float, q: int, max_tol: float) -> None:
    """Spec 8.2 Invariant #2: strictly positive poles/weights and <1.2% (q=4) / <0.15% (q=6) error."""
    sigmas, weights, c0 = compute_rational_poles(alpha, lmin=1e-4, lmax=4.0, q=q)
    assert sigmas.shape == (q,) and weights.shape == (q,)
    assert sigmas.dtype == torch.float32 and weights.dtype == torch.float32
    assert bool((sigmas > 0).all())
    assert bool((weights > 0).all())
    assert c0 >= 0.0

    xs = torch.logspace(-4.0, math.log10(4.0), 4000, dtype=torch.float64)
    exact = xs.pow(-alpha)
    approx = float(c0) + torch.sum(
        weights.double().unsqueeze(1) / (xs.unsqueeze(0) + sigmas.double().unsqueeze(1)), dim=0
    )
    rel_err = float(((approx - exact).abs() / exact).max())
    assert rel_err < max_tol, f"alpha={alpha}, q={q}: rel_err={rel_err:.4e} >= {max_tol}"


@pytest.mark.parametrize("alpha", [0.5, 0.25])
@pytest.mark.parametrize("q,mat_tol", [(4, 0.015), (6, 0.006)])
def test_rational_25step_ema_spd_and_descent(alpha: float, q: int, mat_tol: float) -> None:
    """Spec 8.2 Invariant #2: 25-step EMA trajectory at kappa=1e4 matches exact eigh, SPD & descent."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = 64
    beta2 = 0.95
    sigmas, weights, c0 = compute_rational_poles(alpha, lmin=1e-4, lmax=4.0, q=q, device=device)

    S = _make_well_conditioned_spd(1, r, kappa=1e4, dtype=torch.float32, device=device, seed=19)
    P_poles = batched_cholesky_inv_refresh(S, shifts=sigmas)  # (1, q, r, r)
    gen = torch.Generator(device="cpu").manual_seed(321)

    for step in range(1, 26):
        Z = (torch.randn((1, r, 2), generator=gen, dtype=torch.float32) * 0.05).to(device)
        S = beta2 * S + (1.0 - beta2) * torch.bmm(Z, Z.mT)
        S = 0.5 * (S + S.mT)
        gamma = (1.0 - beta2) * (beta2 ** (-step))
        batched_cholesky_inv_rankk_update_(P_poles, math.sqrt(gamma) * Z)

    scale = beta2 ** (-alpha * 25)
    eye = torch.eye(r, device=device, dtype=torch.float32)
    M_left = apply_poles_left(P_poles[0], weights, c0, eye, scale=scale)
    M_right = apply_poles_right(P_poles[0], weights, c0, eye, scale=scale)
    assert _rel_err(M_left, M_right) < 1e-5

    # Symmetry & strictly SPD check
    sym_err = float((M_left - M_left.T).norm() / M_left.norm())
    assert sym_err < 1e-6
    min_eig = float(torch.linalg.eigvalsh(0.5 * (M_left + M_left.T)).min())
    assert min_eig > 0.0

    # Accuracy vs exact eigh
    evals, evecs = torch.linalg.eigh(S[0].double())
    M_exact = (evecs * evals.pow(-alpha).unsqueeze(0)) @ evecs.T
    assert _rel_err(M_left, M_exact) < mat_tol

    # Guaranteed descent direction <G, S_a^{-alpha} G S_b^{-alpha}> > 0 (batched + unbatched)
    G = torch.randn((r, r), generator=gen, dtype=torch.float32).to(device)
    Y = apply_poles_left(P_poles[0], weights, c0, G, scale=scale)
    U = apply_poles_right(P_poles[0], weights, c0, Y, scale=scale)
    assert float((G * U).sum()) > 0.0

    # Verify batched apply matches unbatched apply
    Y_b = apply_poles_left(P_poles, weights, c0, G.unsqueeze(0), scale=torch.tensor([scale], device=device))
    U_b = apply_poles_right(P_poles, weights, c0, Y_b, scale=torch.tensor([scale], device=device))
    assert _rel_err(U_b[0], U) < 1e-6

    if device.type == "cuda":
        Y_bf = apply_poles_left(P_poles, weights, c0, G.unsqueeze(0), scale=scale, use_bf16_bmm=True)
        U_bf = apply_poles_right(P_poles, weights, c0, Y_bf, scale=scale, use_bf16_bmm=True)
        assert float((G * U_bf[0]).sum()) > 0.0
        assert _rel_err(U_bf[0], U) < 2e-2


def test_estimate_max_eigenvalue_strict_upper_bound() -> None:
    """Verify O(r^2) spectral bound strictly upper-bounds exact lambda_max across scales."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        for r in (1, 16, 128):
            for scale in (1e-8, 1.0, 1e8):
                S = _make_well_conditioned_spd(3, r, kappa=1e3, dtype=torch.float32, device=dev, seed=r) * scale
                bound = estimate_max_eigenvalue(S)
                exact_max = torch.linalg.eigvalsh(S.double()).max(dim=-1).values
                assert bound.shape == (3,)
                assert torch.isfinite(bound).all()
                assert torch.all(bound.double() >= exact_max * (1.0 - 1e-5))
                assert torch.all(bound.double() <= exact_max * math.sqrt(r) * 1.1)


def test_bug_hunter_46_overflow_and_noncontiguous_guards() -> None:
    """Regression tests for @bug-hunter #46 (P0 ones overflow, P1 z=1e10 vz overflow, P2 4D slice)."""
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        # P0: constant/rank-1 SPD matrices & extreme scales [1e-30, 1e30] & zero matrix
        sizes = (64, 1536) if dev.type == "cuda" else (64,)
        for r in sizes:
            ones = torch.ones((2, r, r), dtype=torch.float32, device=dev)
            b = estimate_max_eigenvalue(ones)
            assert torch.isfinite(b).all(), f"Non-finite bound on ones({r}) on {dev}"
            assert torch.allclose(b, torch.full((2,), float(r), device=dev), rtol=1e-4)

        for sc in (1e-30, 1.0, 1e30):
            ones_sc = torch.ones((2, 64, 64), dtype=torch.float32, device=dev) * sc
            b_sc = estimate_max_eigenvalue(ones_sc)
            assert torch.isfinite(b_sc).all()
            assert torch.all(b_sc >= 64.0 * sc * (1.0 - 1e-4))

        zeros_b = estimate_max_eigenvalue(torch.zeros((2, 64, 64), dtype=torch.float32, device=dev))
        assert torch.isfinite(zeros_b).all() and torch.all(zeros_b == 0.0)

        # P1: large z=1e10 in Kernel 2 must NOT overflow a*b in vz = u * rsqrt(a) * rsqrt(b)
        r_h = 16
        P_h = torch.eye(r_h, dtype=torch.float32, device=dev).unsqueeze(0).contiguous()
        Aw_h = torch.eye(r_h, dtype=torch.float32, device=dev).unsqueeze(0).contiguous()
        z_h = torch.full((1, r_h), 1e10, dtype=torch.float32, device=dev)
        P_ref, Aw_ref = ref_doublesided_sym_rank1_update(P_h, Aw_h, z_h)
        assert torch.isfinite(P_ref).all() and torch.isfinite(Aw_ref).all()
        assert float(Aw_ref[0, 0, 0]) > 0.99

        batched_doublesided_sym_rank1_update_(P_h, Aw_h, z_h)
        assert torch.isfinite(P_h).all() and torch.isfinite(Aw_h).all()
        assert float(Aw_h[0, 0, 0]) > 0.99

        P_hk = torch.eye(r_h, dtype=torch.float32, device=dev).unsqueeze(0).contiguous()
        Aw_hk = torch.eye(r_h, dtype=torch.float32, device=dev).unsqueeze(0).contiguous()
        Z_hk = torch.full((1, r_h, 2), 1e10, dtype=torch.float32, device=dev)
        batched_doublesided_sym_rankk_update_(P_hk, Aw_hk, Z_hk, symmetrize=True)
        assert torch.isfinite(P_hk).all() and torch.isfinite(Aw_hk).all()

        # P2: non-contiguous 4D slice P[:, :2] in batched_cholesky_inv_rankk_update_
        S_nc = _make_well_conditioned_spd(3, 32, kappa=20.0, dtype=torch.float32, device=dev, seed=8)
        shifts = torch.tensor([1e-3, 1e-2, 1e-1, 1.0], dtype=torch.float32, device=dev)
        P_4d = batched_cholesky_inv_refresh(S_nc, shifts=shifts)
        Z_nc = torch.randn((3, 32, 2), dtype=torch.float32, device=dev) * 0.1
        P_slice = P_4d[:, :2]
        assert not P_slice.is_contiguous()
        P_contig_ref = P_slice.contiguous().clone()
        batched_cholesky_inv_rankk_update_(P_slice, Z_nc)
        batched_cholesky_inv_rankk_update_(P_contig_ref, Z_nc)
        assert torch.allclose(P_slice, P_contig_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_materialize_poles_twosided_and_out_bf16_shadow() -> None:
    """Verify out_bf16 shadow, materialize_poles, apply_poles_twosided, thin & wide BF16/FP32 paths."""
    device = torch.device("cuda")
    clear_workspace_cache()

    M, q, m, n = 3, 4, 160, 128
    sigmas, weights, c0 = compute_rational_poles(0.25, q=q, device=device)
    S_L = _make_well_conditioned_spd(M, m, kappa=100.0, dtype=torch.float32, device=device, seed=31)
    S_R = _make_well_conditioned_spd(M, n, kappa=100.0, dtype=torch.float32, device=device, seed=32)

    P_L_bf = torch.empty((M, q, m, m), dtype=torch.bfloat16, device=device)
    P_R_bf = torch.empty((M, q, n, n), dtype=torch.bfloat16, device=device)
    P_L = batched_cholesky_inv_refresh(S_L, shifts=sigmas, out_bf16=P_L_bf)
    P_R = batched_cholesky_inv_refresh(S_R, shifts=sigmas, out_bf16=P_R_bf)
    assert torch.equal(P_L_bf, P_L.to(torch.bfloat16))
    assert torch.equal(P_R_bf, P_R.to(torch.bfloat16))

    Z_L = torch.randn((M, m, 4), dtype=torch.float32, device=device) * 0.05
    Z_R = torch.randn((M, n, 4), dtype=torch.float32, device=device) * 0.05
    batched_cholesky_inv_rankk_update_(P_L, Z_L, out_bf16=P_L_bf)
    batched_cholesky_inv_rankk_update_(P_R, Z_R, out_bf16=P_R_bf)
    assert torch.equal(P_L_bf, P_L.to(torch.bfloat16))
    assert torch.equal(P_R_bf, P_R.to(torch.bfloat16))

    # Wide matrix apply: exact FP32 vs BF16 auto (no P_bf16, fresh cache!) vs BF16 shadow vs twosided
    X = torch.randn((M, m, n), dtype=torch.float32, device=device)
    sc_l = torch.tensor([0.9, 1.1, 1.3], device=device)
    sc_r = torch.tensor([1.2, 0.8, 1.0], device=device)
    with no_tf32():
        U_exact = apply_poles_right(P_R, weights, c0, apply_poles_left(P_L, weights, c0, X, scale=sc_l), scale=sc_r)

    U_bf_auto = apply_poles_right(
        P_R, weights, c0, apply_poles_left(P_L, weights, c0, X, scale=sc_l, use_bf16_bmm=True),
        scale=sc_r, use_bf16_bmm=True,
    )
    U_bf_shadow = apply_poles_twosided(
        P_L, P_R, weights, c0, X,
        scale_left=sc_l, scale_right=sc_r, use_bf16_bmm=True,
        P_left_bf16=P_L_bf, P_right_bf16=P_R_bf,
    )
    assert torch.isfinite(U_bf_auto).all() and torch.isfinite(U_bf_shadow).all()
    assert _rel_err(U_bf_auto, U_exact) < 1e-2
    assert _rel_err(U_bf_shadow, U_exact) < 1e-2

    # Materialize Q directly and verify exact symmetry + agreement
    Q_L = materialize_poles(P_L, weights, c0, scale=sc_l, use_bf16_bmm=True, P_bf16=P_L_bf, out_dtype=torch.float32)
    Q_R = materialize_poles(P_R, weights, c0, scale=sc_r, use_bf16_bmm=True, P_bf16=P_R_bf, out_dtype=torch.float32)
    assert torch.equal(Q_L, Q_L.mT) and torch.equal(Q_R, Q_R.mT)
    U_matq = torch.bmm(torch.bmm(Q_L, X), Q_R)
    assert _rel_err(U_matq, U_exact) < 1e-2

    # Thin sketch apply (n = 4 << m/4, OKLS pattern)
    omega = torch.randn((M, m, 4), dtype=torch.float32, device=device)
    with no_tf32():
        V_exact = apply_poles_left(P_L, weights, c0, omega, scale=sc_l)
    V_bf = apply_poles_left(P_L, weights, c0, omega, scale=sc_l, use_bf16_bmm=True, P_bf16=P_L_bf)
    assert torch.isfinite(V_bf).all()
    assert _rel_err(V_bf, V_exact) < 1e-2

    # Also test uninitialized torch.empty out_bf16 (ensures diagonal upper triangle is zeroed cleanly)
    P_dirty_bf = torch.full((M, q, m, m), float("nan"), dtype=torch.bfloat16, device=device)
    batched_cholesky_inv_rankk_update_(P_L.clone(), Z_L, out_bf16=P_dirty_bf)
    Q_from_dirty = materialize_poles(P_L, weights, c0, use_bf16_bmm=True, P_bf16=P_dirty_bf)
    assert torch.isfinite(Q_from_dirty).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_capture_and_replay_steady_state() -> None:
    """Verify steady-state K1, K2, apply_poles, and estimate_max_eigenvalue are 100% CUDA-graph safe."""
    device = torch.device("cuda")
    M, q, r = 4, 4, 192
    sigmas, weights, c0 = compute_rational_poles(0.25, q=q, device=device)
    S = _make_well_conditioned_spd(M, r, kappa=50.0, dtype=torch.float32, device=device, seed=71)
    P4_init = batched_cholesky_inv_refresh(S, shifts=sigmas)
    P4_bf_init = P4_init.to(torch.bfloat16)
    P2_init, Aw_init = batched_cholesky_inv_and_aw_refresh(S, torch.full((M,), 0.05, device=device))
    Z = torch.randn((M, r, 4), dtype=torch.float32, device=device) * 0.02
    X = torch.randn((M, r, r), dtype=torch.float32, device=device)

    # Eager reference
    P4_e, P4_bf_e = P4_init.clone(), P4_bf_init.clone()
    P2_e, Aw_e = P2_init.clone(), Aw_init.clone()
    batched_cholesky_inv_rankk_update_(P4_e, Z, out_bf16=P4_bf_e)
    batched_doublesided_sym_rankk_update_(P2_e, Aw_e, Z, symmetrize=True)
    U_e = apply_poles_twosided(
        P4_e, P4_e, weights, c0, X, use_bf16_bmm=True, P_left_bf16=P4_bf_e, P_right_bf16=P4_bf_e
    )
    eig_e = estimate_max_eigenvalue(S)

    # Warmup on side stream to populate Triton caches & static workspaces
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    P4_w, P4_bf_w = P4_init.clone(), P4_bf_init.clone()
    P2_w, Aw_w = P2_init.clone(), Aw_init.clone()
    with torch.cuda.stream(side):
        batched_cholesky_inv_rankk_update_(P4_w, Z, out_bf16=P4_bf_w)
        batched_doublesided_sym_rankk_update_(P2_w, Aw_w, Z, symmetrize=True)
        _ = apply_poles_twosided(
            P4_w, P4_w, weights, c0, X, use_bf16_bmm=True, P_left_bf16=P4_bf_w, P_right_bf16=P4_bf_w
        )
        _ = estimate_max_eigenvalue(S)
    torch.cuda.current_stream().wait_stream(side)

    # Capture steady-state step into a CUDA graph
    P4_c, P4_bf_c = P4_init.clone(), P4_bf_init.clone()
    P2_c, Aw_c = P2_init.clone(), Aw_init.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        batched_cholesky_inv_rankk_update_(P4_c, Z, out_bf16=P4_bf_c)
        batched_doublesided_sym_rankk_update_(P2_c, Aw_c, Z, symmetrize=True)
        U_c = apply_poles_twosided(
            P4_c, P4_c, weights, c0, X, use_bf16_bmm=True, P_left_bf16=P4_bf_c, P_right_bf16=P4_bf_c
        )
        eig_c = estimate_max_eigenvalue(S)

    # Reset inputs and replay graph
    P4_c.copy_(P4_init)
    P4_bf_c.copy_(P4_bf_init)
    P2_c.copy_(P2_init)
    Aw_c.copy_(Aw_init)
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(P4_c, P4_e)
    assert torch.equal(P4_bf_c, P4_bf_e)
    assert torch.equal(P2_c, P2_e)
    assert torch.equal(Aw_c, Aw_e)
    assert torch.equal(U_c, U_e)
    assert torch.equal(eig_c, eig_e)


# =============================================================================
# Shared Utilities (`common.py`) & Registry Integration Tests
# =============================================================================


def test_common_utilities_and_hybrid_contract() -> None:
    """Test StepTimingRecorder, exact_eigh_power, select_owned_specs, build_hybrid_matrix_optimizer."""
    # 1. exact_eigh_power
    S = _make_well_conditioned_spd(2, 32, kappa=100.0, dtype=torch.float64, seed=11)
    for power in (-0.25, -0.5, -1.0):
        P = exact_eigh_power(S, power=power, eps=1e-9)
        evals, evecs = torch.linalg.eigh(S + 1e-9 * torch.eye(32, dtype=torch.float64))
        expected = (evecs * evals.pow(power).unsqueeze(-2)) @ evecs.mT
        assert _rel_err(P, expected) < 1e-12

    # 2. StepTimingRecorder (CPU + CUDA, multiple intervals, no spurious aux_ms)
    rec = StepTimingRecorder(use_cuda=False)
    with rec.record("stats_ms"):
        _ = sum(range(1000))
    rec.start("decomp_ms")
    _ = sum(range(1000))
    rec.stop("decomp_ms")
    rec.add_ms("stats_ms", 1.25)
    out = rec.collect(keys=("stats_ms", "decomp_ms", "apply_ms"))
    assert set(out.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
    assert "aux_ms" not in out
    assert out["stats_ms"] >= 1.25 and out["decomp_ms"] >= 0.0 and out["apply_ms"] == 0.0

    # 3. select_owned_specs & build_hybrid_matrix_optimizer
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg)
    part = partition_parameters(model)
    plan = build_sharding_plan(part.matrix_params, rank=0, world_size=2)
    assert len(select_owned_specs(part, plan, shard_optimizer=True)) == len(part.matrix_params) // 2
    assert len(select_owned_specs(part, plan, shard_optimizer=False)) == len(part.matrix_params)

    # Custom matrix optimizer returning only matrix keys must NOT prevent aux AdamW from stepping
    owned = select_owned_specs(part, plan, shard_optimizer=False)
    inner_sgd = torch.optim.SGD([s.param for s in owned], lr=1e-2)

    class _MockTimedOpt:
        def __init__(self, opt: torch.optim.Optimizer) -> None:
            self.opt = opt
            self.param_groups = opt.param_groups

        def zero_grad(self, set_to_none: bool = True) -> None:
            self.opt.zero_grad(set_to_none=set_to_none)

        def step(self) -> dict[str, float]:
            self.opt.step()
            return {"stats_ms": 0.1, "decomp_ms": 0.2, "apply_ms": 0.3}

    hybrid = build_hybrid_matrix_optimizer(
        _MockTimedOpt(inner_sgd),
        part,
        plan,
        aux_lr=1e-2,
        embed_weight_decay=0.0,
        shard_optimizer=False,
    )
    emb_before = model.tok_emb.weight.detach().clone()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss = model(x, y)
    loss.backward()
    timings = hybrid.step()
    assert timings["stats_ms"] == pytest.approx(0.1)
    assert timings["decomp_ms"] == pytest.approx(0.2)
    assert timings["apply_ms"] == pytest.approx(0.3)
    # Auxiliary AdamW MUST have stepped and updated tok_emb!
    assert not torch.equal(model.tok_emb.weight.detach(), emb_before)


# =============================================================================
# Invariant #6: 1x B300 Isolated Kernel Speedup Benchmark (530M Llama Shapes)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_b300_kernel_speedup_530m_llama_buckets() -> None:
    """Spec 8.2 Invariant #6: benchmark batched Kernel 1 & Kernel 2 on 530M Llama shapes vs eigh & fresh."""
    device = torch.device("cuda")
    q = 4
    k = 4
    n_warmup = 3
    n_iters = 10

    def _bench(fn) -> float:
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)) / n_iters

    # 530M Llama sharded per-GPU factor buckets: 22 x 1536 and 6 x 4096
    results: dict[int, dict[str, float]] = {}
    for M, r in [(22, 1536), (6, 4096)]:
        S = _make_well_conditioned_spd(M, r, kappa=50.0, dtype=torch.float32, device=device, seed=r)
        shifts, _, _ = compute_rational_poles(0.5, q=q, device=device)
        P_poles = batched_cholesky_inv_refresh(S, shifts=shifts)  # (M, q, r, r)
        Z = (torch.randn((M, r, k), device=device, dtype=torch.float32) * (0.05 / math.sqrt(r))).contiguous()

        damping = torch.full((M,), 0.05, device=device, dtype=torch.float32)
        P_kfac, Aw_kfac = batched_cholesky_inv_and_aw_refresh(S, damping)

        # 1. Exact eigh baseline (single-pole S^{-1/2}, M matrices)
        t_eigh = _bench(lambda: exact_eigh_power(S, power=-0.5, eps=1e-6))

        # 2. Fresh Cholesky+solve_triangular refresh for all M*q poles
        t_fresh_k1 = _bench(lambda: batched_cholesky_inv_refresh(S, shifts=shifts))

        # 3. Kernel 1: batched_cholesky_inv_rankk_update_ (M, q=4, r, r) with rank k=4
        t_k1 = _bench(lambda: batched_cholesky_inv_rankk_update_(P_poles, Z))

        # 4. Fresh Cholesky+Aw refresh for K-FAC (M matrices)
        t_fresh_k2 = _bench(lambda: batched_cholesky_inv_and_aw_refresh(S, damping))

        # 5. Kernel 2: batched_doublesided_sym_rankk_update_ (M, r, r) with rank k=4
        t_k2 = _bench(lambda: batched_doublesided_sym_rankk_update_(P_kfac, Aw_kfac, Z, symmetrize=True))

        results[r] = {
            "M": M,
            "eigh_ms": t_eigh,
            "fresh_k1_ms": t_fresh_k1,
            "k1_ms": t_k1,
            "fresh_k2_ms": t_fresh_k2,
            "k2_ms": t_k2,
        }

    tot_eigh = results[1536]["eigh_ms"] + results[4096]["eigh_ms"]
    tot_k1 = results[1536]["k1_ms"] + results[4096]["k1_ms"]
    tot_fresh_k1 = results[1536]["fresh_k1_ms"] + results[4096]["fresh_k1_ms"]
    tot_k2 = results[1536]["k2_ms"] + results[4096]["k2_ms"]
    tot_fresh_k2 = results[1536]["fresh_k2_ms"] + results[4096]["fresh_k2_ms"]

    # Also benchmark apply_poles across all 14 Llama-530M sharded matrices & estimate_max_eigenvalue
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        _, w_sh, c0_sh = compute_rational_poles(0.25, q=q, device=device)
        P15_all = torch.randn((22, q, 1536, 1536), device=device, dtype=torch.float32).tril_().contiguous() * 0.01
        P40_all = torch.randn((6, q, 4096, 4096), device=device, dtype=torch.float32).tril_().contiguous() * 0.01
        P15_bf = P15_all.to(torch.bfloat16)
        P40_bf = P40_all.to(torch.bfloat16)
        X_sq = torch.randn((8, 1536, 1536), device=device, dtype=torch.float32)
        X_up = torch.randn((4, 4096, 1536), device=device, dtype=torch.float32)
        X_dn = torch.randn((2, 1536, 4096), device=device, dtype=torch.float32)

        def _apply_tf32():
            u0 = apply_poles_right(P15_all[8:16], w_sh, c0_sh, apply_poles_left(P15_all[:8], w_sh, c0_sh, X_sq))
            u1 = apply_poles_right(P15_all[16:20], w_sh, c0_sh, apply_poles_left(P40_all[:4], w_sh, c0_sh, X_up))
            u2 = apply_poles_right(P40_all[4:6], w_sh, c0_sh, apply_poles_left(P15_all[20:22], w_sh, c0_sh, X_dn))
            return u0, u1, u2

        def _apply_bf16_auto():
            u0 = apply_poles_twosided(P15_all[:8], P15_all[8:16], w_sh, c0_sh, X_sq, use_bf16_bmm=True)
            u1 = apply_poles_twosided(P40_all[:4], P15_all[16:20], w_sh, c0_sh, X_up, use_bf16_bmm=True)
            u2 = apply_poles_twosided(P15_all[20:22], P40_all[4:6], w_sh, c0_sh, X_dn, use_bf16_bmm=True)
            return u0, u1, u2

        def _apply_bf16_shadow():
            u0 = apply_poles_twosided(
                P15_all[:8], P15_all[8:16], w_sh, c0_sh, X_sq,
                use_bf16_bmm=True, P_left_bf16=P15_bf[:8], P_right_bf16=P15_bf[8:16],
            )
            u1 = apply_poles_twosided(
                P40_all[:4], P15_all[16:20], w_sh, c0_sh, X_up,
                use_bf16_bmm=True, P_left_bf16=P40_bf[:4], P_right_bf16=P15_bf[16:20],
            )
            u2 = apply_poles_twosided(
                P15_all[20:22], P40_all[4:6], w_sh, c0_sh, X_dn,
                use_bf16_bmm=True, P_left_bf16=P15_bf[20:22], P_right_bf16=P40_bf[4:6],
            )
            return u0, u1, u2

        def _apply_bucket_matq():
            Q15 = materialize_poles(
                P15_all, w_sh, c0_sh, use_bf16_bmm=True, P_bf16=P15_bf, out_dtype=torch.bfloat16, use_workspace=True
            )
            Q40 = materialize_poles(
                P40_all, w_sh, c0_sh, use_bf16_bmm=True, P_bf16=P40_bf, out_dtype=torch.bfloat16, use_workspace=True
            )
            u0 = torch.bmm(torch.bmm(Q15[:8], X_sq.to(torch.bfloat16)), Q15[8:16]).float()
            u1 = torch.bmm(torch.bmm(Q40[:4], X_up.to(torch.bfloat16)), Q15[16:20]).float()
            u2 = torch.bmm(torch.bmm(Q15[20:22], X_dn.to(torch.bfloat16)), Q40[4:6]).float()
            return u0, u1, u2

        u_ref = _apply_tf32()
        u_auto = _apply_bf16_auto()
        u_sh = _apply_bf16_shadow()
        for ua, us, ur in zip(u_auto, u_sh, u_ref):
            assert torch.isfinite(ua).all() and torch.isfinite(us).all()
            assert _rel_err(ua, ur) < 2e-2 and _rel_err(us, ur) < 2e-2

        t_app_tf32 = _bench(_apply_tf32)
        t_app_bf_auto = _bench(_apply_bf16_auto)
        t_app_bf_shadow = _bench(_apply_bf16_shadow)
        t_app_bucket = _bench(_apply_bucket_matq)

        S15_eig = _make_well_conditioned_spd(22, 1536, kappa=50.0, dtype=torch.float32, device=device, seed=91)
        S40_eig = _make_well_conditioned_spd(6, 4096, kappa=50.0, dtype=torch.float32, device=device, seed=92)
        t_eig = _bench(lambda: (estimate_max_eigenvalue(S15_eig), estimate_max_eigenvalue(S40_eig)))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    # End-to-end effective lower-tri HBM bandwidth of K1 (4 sweeps RW + col-0 gemv R)
    k1_bytes = (4 * (22 * 4 * 1536**2 + 6 * 4 * 4096**2) * 4) + (22 * 4 * 1536**2 + 6 * 4 * 4096**2) * 2
    k1_tb_s = k1_bytes / (tot_k1 * 1e-3) / 1e12

    print("\n=== 1x B300 530M-Llama Sharded Factor Bucket Microbenchmark (22x1536 + 6x4096, q=4, k=4) ===")
    for r in (1536, 4096):
        d = results[r]
        print(
            f"  r={r:4d} (M={d['M']:2d}): eigh={d['eigh_ms']:7.2f}ms | "
            f"K1(q=4,k=4)={d['k1_ms']:6.2f}ms (fresh_q4={d['fresh_k1_ms']:6.2f}ms, vs_eigh={d['eigh_ms']/d['k1_ms']:5.1f}x) | "
            f"K2(k=4)={d['k2_ms']:6.2f}ms (fresh_aw={d['fresh_k2_ms']:6.2f}ms, vs_eigh={d['eigh_ms']/d['k2_ms']:5.1f}x)"
        )
    print(
        f"  TOTAL/GPU  : eigh={tot_eigh:7.2f}ms | "
        f"K1={tot_k1:6.2f}ms (amort_qref25={tot_k1 + tot_fresh_k1/25.0:5.2f}ms, vs_eigh={tot_eigh/tot_k1:5.1f}x, {k1_tb_s:.2f} TB/s) | "
        f"K2={tot_k2:6.2f}ms (amort_qref25={tot_k2 + tot_fresh_k2/25.0:5.2f}ms, vs_eigh={tot_eigh/tot_k2:5.1f}x)"
    )
    print(
        f"  apply_poles (14 mats, q=4): TF32={t_app_tf32:.2f}ms | BF16_auto={t_app_bf_auto:.2f}ms | "
        f"BF16_shadow={t_app_bf_shadow:.2f}ms | bucket_matQ+bmm={t_app_bucket:.2f}ms | est_max_eig={t_eig:.2f}ms"
    )

    assert tot_eigh / tot_k1 > 20.0, f"Expected >20x speedup for K1 vs eigh, got {tot_eigh / tot_k1:.1f}x"
    assert tot_eigh / tot_k2 > 20.0, f"Expected >20x speedup for K2 vs eigh, got {tot_eigh / tot_k2:.1f}x"
    assert tot_k1 < tot_fresh_k1, f"Expected K1 ({tot_k1:.2f}ms) < fresh Cholesky ({tot_fresh_k1:.2f}ms)"
    assert tot_k2 < tot_fresh_k2, f"Expected K2 ({tot_k2:.2f}ms) < fresh Cholesky+Aw ({tot_fresh_k2:.2f}ms)"
    assert t_app_bucket < 2.5, f"Expected bucket apply_poles < 2.5ms on B300, got {t_app_bucket:.2f}ms"


# =============================================================================
# Large-Rank (r=4096/6144/8192) WY Multi-Column, int64 & Common Kernel Regressions
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wy_multicolumn_k1_k2_accuracy_overflow_and_large_ranks() -> None:
    """Verify Zero-Cumsum Semiseparable WY K1/K2 accuracy, overflow guard, and r=4096/6144/8192 int64 safety."""
    from second_opt.optimizers.common import (
        fused_bf16_syrk_ema_,
        fused_sym_rankk_ema_,
        orthogonalize_sketch_columns_,
    )

    device = torch.device("cuda")
    clear_workspace_cache()

    # 1. Exact parity against reference rank-1 loop across k in {4, 8, 12, 16, 20} (incl. multi-chunk k=20)
    M, q, r = 2, 4, 256
    sigmas, weights, c0 = compute_rational_poles(0.5, q=q, device=device)
    S = _make_well_conditioned_spd(M, r, kappa=100.0, dtype=torch.float32, device=device, seed=101)
    P0 = batched_cholesky_inv_refresh(S, shifts=sigmas)
    P2_0, Aw0 = batched_cholesky_inv_and_aw_refresh(S, torch.full((M,), 0.05, device=device))

    for k in (4, 8, 12, 16, 20):
        gen = torch.Generator(device=device).manual_seed(500 + k)
        Z = torch.randn((M, r, k), dtype=torch.float32, device=device, generator=gen) * (0.15 / math.sqrt(r))

        P_wy = P0.clone()
        P_wy_bf = torch.zeros_like(P0, dtype=torch.bfloat16)
        batched_cholesky_inv_rankk_update_(P_wy, Z, out_bf16=P_wy_bf)

        P_ref = P0.clone()
        with no_tf32():
            P_ref_flat = P_ref.view(M * q, r, r)
            for col in range(k):
                z_exp = Z[:, None, :, col].expand(M, q, r).reshape(M * q, r)
                P_ref_flat.copy_(ref_pinv_rank1_update(P_ref_flat, z_exp))
        assert _rel_err(P_wy, P_ref) < 5e-6, f"K1 WY mismatch at k={k}: {_rel_err(P_wy, P_ref):.3e}"
        assert torch.equal(P_wy_bf, P_wy.to(torch.bfloat16))
        # Strict upper triangle bitwise zero
        assert torch.all(P_wy.triu(1) == 0.0)

        # Kernel 2 WY parity (k >= 6 uses WY, k=4 uses peeled cumsum)
        P2_wy, Aw_wy = P2_0.clone(), Aw0.clone()
        batched_doublesided_sym_rankk_update_(P2_wy, Aw_wy, Z, symmetrize=True)
        P2_ref, Aw_ref = P2_0.clone(), Aw0.clone()
        with no_tf32():
            for col in range(k):
                P2_ref, Aw_ref = ref_doublesided_sym_rank1_update(P2_ref, Aw_ref, Z[:, :, col])
            Aw_ref = 0.5 * (Aw_ref + Aw_ref.mT)
        assert _rel_err(P2_wy, P2_ref) < 5e-6, f"K2 WY P mismatch at k={k}"
        assert _rel_err(Aw_wy, Aw_ref) < 5e-6, f"K2 WY Aw mismatch at k={k}"
        assert torch.equal(Aw_wy, Aw_wy.mT)

    # 2. Extreme overflow stress (z = 1e10 & 1e15 across 32 deterministic seeds) stays finite & bounded
    # True whitened operator satisfies 0 <= Aw <= I (|Aw_ij| <= 1.0) and P stays strictly bounded.
    for scale_big in (1e10, 1e15):
        for s_big in range(32):
            gen_big = torch.Generator(device=device).manual_seed(9000 + s_big)
            Z_big = torch.randn((M, r, 8), dtype=torch.float32, device=device, generator=gen_big) * scale_big
            P_big = P0.clone()
            P_big_bf = torch.zeros_like(P0, dtype=torch.bfloat16)
            batched_cholesky_inv_rankk_update_(P_big, Z_big, out_bf16=P_big_bf)
            assert torch.isfinite(P_big).all() and torch.isfinite(P_big_bf).all()
            assert float(P_big.abs().max().item()) <= float(P0.abs().max().item()) * 1.05
            P2_big, Aw_big = P2_0.clone(), Aw0.clone()
            batched_doublesided_sym_rankk_update_(P2_big, Aw_big, Z_big, symmetrize=True)
            assert torch.isfinite(P2_big).all() and torch.isfinite(Aw_big).all()
            assert float(P2_big.abs().max().item()) <= float(P2_0.abs().max().item()) * 1.05
            assert float(Aw_big.abs().max().item()) <= 1.05, (
                f"Aw_big exceeded contraction bound at scale={scale_big:.0e}, seed={s_big}: "
                f"{float(Aw_big.abs().max().item()):.3e}"
            )

    # 3. materialize_poles(..., out=...) exact match for both r < 32 fallback and r >= 32 Triton path
    for r_m in (16, 192):
        S_m = _make_well_conditioned_spd(2, r_m, kappa=50.0, dtype=torch.float32, device=device, seed=r_m)
        P_m = batched_cholesky_inv_refresh(S_m, shifts=sigmas)
        P_m_bf = P_m.to(torch.bfloat16)
        Q_alloc = materialize_poles(P_m, weights, c0, use_bf16_bmm=True, P_bf16=P_m_bf, out_dtype=torch.bfloat16)
        Q_out = torch.full_like(Q_alloc, float("nan"))
        ret = materialize_poles(P_m, weights, c0, use_bf16_bmm=True, P_bf16=P_m_bf, out_dtype=torch.bfloat16, out=Q_out)
        assert ret is Q_out
        assert torch.equal(Q_out, Q_alloc)

    # 4. fused_sym_rankk_ema_, fused_bf16_syrk_ema_, and orthogonalize_sketch_columns_ accuracy
    S_e = _make_well_conditioned_spd(2, 256, kappa=50.0, dtype=torch.float32, device=device, seed=77)
    for k in (4, 8, 12, 16):
        Z_e = torch.randn((2, 256, k), dtype=torch.float32, device=device) * 0.1
        S_tr = S_e.clone()
        fused_sym_rankk_ema_(S_tr, Z_e, beta=0.95, alpha=0.05, diag_add=1e-4)
        with no_tf32():
            S_ref = 0.95 * S_e + 0.05 * torch.bmm(Z_e, Z_e.mT)
            S_ref.diagonal(dim1=-2, dim2=-1).add_(1e-4)
        assert _rel_err(S_tr, S_ref) < 1e-6

    A_bf = torch.randn((2, 256, 384), dtype=torch.bfloat16, device=device) * 0.1
    alpha_v = torch.tensor([0.04, 0.07], device=device, dtype=torch.float32)
    for trans in (False, True):
        r_dim = 384 if trans else 256
        S_s0 = _make_well_conditioned_spd(2, r_dim, kappa=20.0, dtype=torch.float32, device=device, seed=88 + int(trans))
        S_s1 = S_s0.clone()
        fused_bf16_syrk_ema_(S_s1, A_bf, beta=0.95, alpha_vec=alpha_v, diag_add=1e-4, transpose_a=trans)
        A_f = A_bf.float()
        dS = torch.bmm(A_f.mT, A_f) if trans else torch.bmm(A_f, A_f.mT)
        S_sref = 0.95 * S_s0 + alpha_v[:, None, None] * dS
        S_sref = 0.5 * (S_sref + S_sref.mT)
        S_sref.diagonal(dim1=-2, dim2=-1).add_(1e-4)
        assert torch.equal(S_s1, S_s1.mT)
        assert _rel_err(S_s1, S_sref) < 2e-4

    # Orthogonalized sketch columns: exact Q^T Q = scale^2 * I_k + unbiased E[Q Q^T] = I_d
    X_o = torch.randn((4, 128, 8), dtype=torch.float32, device=device)
    scale_o = math.sqrt(128.0 / 8.0)
    Q_o = orthogonalize_sketch_columns_(X_o.clone(), scale=scale_o)
    gram_o = torch.bmm(Q_o.mT, Q_o) / (scale_o**2)
    eye8 = torch.eye(8, device=device).unsqueeze(0).expand(4, -1, -1)
    assert _rel_err(gram_o, eye8) < 1e-4

    # 5. Large-rank d=4096 / 6144 / 8192 int64 indexing & finiteness verification (WY K1, K2, Schur, rankk EMA)
    for r_lg in (4096, 6144, 8192):
        clear_workspace_cache()
        M_lg = 1
        A_lg = torch.randn((M_lg, r_lg, 64), device=device, dtype=torch.float32) * (1.0 / math.sqrt(64.0))
        S_lg = torch.bmm(A_lg, A_lg.mT) + 0.25 * torch.eye(r_lg, device=device, dtype=torch.float32).unsqueeze(0)
        Z_lg = torch.randn((M_lg, r_lg, 8), device=device, dtype=torch.float32) * (0.02 / math.sqrt(r_lg))
        # Verify fused_sym_rankk_ema_ at r=8192 has zero gridDim.y > 65535 errors
        fused_sym_rankk_ema_(S_lg, Z_lg, beta=0.95, alpha=0.05, diag_add=1e-4)
        P_lg = batched_cholesky_inv_refresh(S_lg, shifts=sigmas[:2])
        P_lg_bf = torch.zeros_like(P_lg, dtype=torch.bfloat16)
        batched_cholesky_inv_rankk_update_(P_lg, Z_lg, out_bf16=P_lg_bf)
        assert torch.isfinite(P_lg).all() and torch.isfinite(P_lg_bf).all()
        assert torch.all(P_lg.triu(1) == 0.0)
        P2_lg, Aw_lg = batched_cholesky_inv_and_aw_refresh(S_lg, torch.full((M_lg,), 0.05, device=device))
        batched_doublesided_sym_rankk_update_(P2_lg, Aw_lg, Z_lg, symmetrize=True)
        assert torch.isfinite(P2_lg).all() and torch.isfinite(Aw_lg).all()
        del A_lg, S_lg, Z_lg, P_lg, P_lg_bf, P2_lg, Aw_lg
        clear_workspace_cache()
        torch.cuda.empty_cache()


def test_b300_fused_ortho_philox_cautious_and_out_refresh() -> None:
    """Verify fill_ortho_rademacher_philox_, fused_cautious_mask_scale_, and out/already_sym refresh."""
    from second_opt.optimizers.common import (
        fill_ortho_rademacher_philox_,
        fused_cautious_mask_scale_,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clear_workspace_cache()

    # 1. fill_ortho_rademacher_philox_: exact orthonormality, out_bf16 parity, determinism & unbiasedness
    seed_t1 = torch.tensor([2026], device=device, dtype=torch.int64)
    seed_t2 = torch.tensor([2027], device=device, dtype=torch.int64)
    for k in (4, 8, 12, 16):
        B, r = 6, 128
        scale = math.sqrt(float(r) / float(k))
        Q1 = torch.empty((B, r, k), device=device, dtype=torch.float32)
        Q1_bf = torch.empty((B, r, k), device=device, dtype=torch.bfloat16)
        fill_ortho_rademacher_philox_(Q1, seed_t1, scale, seed_offset=17, out_bf16=Q1_bf)
        assert torch.isfinite(Q1).all() and torch.isfinite(Q1_bf).all()
        assert torch.equal(Q1_bf, Q1.to(torch.bfloat16))
        gram = torch.bmm(Q1.mT, Q1) / (scale**2)
        eye_k = torch.eye(k, device=device).unsqueeze(0).expand(B, -1, -1)
        assert _rel_err(gram, eye_k) < 1e-4, f"Ortho gram err at k={k}: {_rel_err(gram, eye_k):.3e}"

        # Determinism on CUDA Triton Philox: identical seed & offset => bit-identical output; different offset => distinct
        if device.type == "cuda":
            Q2 = torch.empty_like(Q1)
            fill_ortho_rademacher_philox_(Q2, seed_t1, scale, seed_offset=17)
            assert torch.equal(Q1, Q2)
            Q3 = torch.empty_like(Q1)
            fill_ortho_rademacher_philox_(Q3, seed_t2, scale, seed_offset=18)
            assert not torch.equal(Q1, Q3)

    # Unbiasedness: E[Q Q^T] = I_d
    d_u, k_u, n_trials = 32, 8, 512
    Q_u = torch.empty((n_trials, d_u, k_u), device=device, dtype=torch.float32)
    fill_ortho_rademacher_philox_(
        Q_u, torch.tensor([99], device=device, dtype=torch.int64), math.sqrt(d_u / k_u), seed_offset=0
    )
    cov_est = torch.bmm(Q_u, Q_u.mT).mean(dim=0)
    assert float((cov_est - torch.eye(d_u, device=device)).abs().max().item()) < 0.15

    # 2. fused_cautious_mask_scale_ exact parity (normal + all-negative clamp edge case)
    gen = torch.Generator(device=device).manual_seed(77)
    u = torch.randn((4, 64, 96), device=device, dtype=torch.float32, generator=gen)
    g = torch.randn((4, 64, 96), device=device, dtype=torch.float32, generator=gen)
    ref_scale = 1.0 / ((u * g) > 0).float().mean(dim=(1, 2)).clamp_min(1e-3)
    partial_buf = torch.empty((4, 16), device=device, dtype=torch.float32)
    out_scale = torch.empty((4,), device=device, dtype=torch.float32)
    fused_cautious_mask_scale_(u, g, partial_buf, out_scale, min_frac=1e-3)
    torch.testing.assert_close(out_scale, ref_scale, rtol=1e-5, atol=1e-6)

    # All-negative case: fraction is 0 -> clamped to min_frac => scale == 1.0 / min_frac
    u_neg = torch.ones((2, 16, 16), device=device, dtype=torch.float32)
    g_neg = -torch.ones((2, 16, 16), device=device, dtype=torch.float32)
    out_neg = torch.empty((2,), device=device, dtype=torch.float32)
    fused_cautious_mask_scale_(
        u_neg, g_neg, torch.empty((2, 4), device=device, dtype=torch.float32), out_neg, min_frac=1e-3
    )
    torch.testing.assert_close(out_neg, torch.full((2,), 1000.0, device=device), rtol=1e-5, atol=1e-5)

    # 3. batched_cholesky_inv_refresh with out=..., already_sym=True, and tf32x3 Schur at r=1024
    sigmas, _, _ = compute_rational_poles(0.5, q=4, device=device)
    for r_test in (256, 1024):
        if r_test == 1024 and device.type != "cuda":
            continue
        S = _make_well_conditioned_spd(2, r_test, kappa=1e4, dtype=torch.float32, device=device, seed=r_test)
        P_out = torch.full((2, 4, r_test, r_test), float("nan"), device=device, dtype=torch.float32)
        P_bf = torch.full((2, 4, r_test, r_test), float("nan"), device=device, dtype=torch.bfloat16)
        ret = batched_cholesky_inv_refresh(
            S, shifts=sigmas, out=P_out, out_bf16=P_bf, already_sym=True
        )
        assert ret is P_out
        assert torch.isfinite(P_out).all() and torch.isfinite(P_bf).all()
        assert torch.all(P_out.triu(1) == 0.0)
        assert torch.equal(P_bf, P_out.to(torch.bfloat16))
        # Check residual ||P (S + sigma*I) P^T - I||_F / sqrt(r)
        A0 = S[0] + float(sigmas[0].item()) * torch.eye(r_test, device=device, dtype=torch.float32)
        P0 = P_out[0, 0]
        res = (P0 @ A0 @ P0.T - torch.eye(r_test, device=device)).norm().item() / math.sqrt(r_test)
        assert res < 5e-4, f"Refresh residual too large at r={r_test}: {res:.3e}"


def test_partition_generic_model_vos_hyena_sharding_and_all_optimizers() -> None:
    """Verify partition_generic_model on synthetic Vision/VOS+HyenaND+FA model across 8 ranks & 7 optimizers."""
    import torch.nn as nn

    from second_opt.optimizers.common import build_aux_param_groups, partition_generic_model
    from second_opt.train import create_optimizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)

    class _DummySirenGen(nn.Module):
        def __init__(self, c: int = 64, hk: int = 32) -> None:
            super().__init__()
            self.pos_linear = nn.Linear(3, hk, bias=True)
            self.pos_linear.weight._no_weight_decay = True
            self.pos_linear.bias._no_weight_decay = True
            lr_s = 1.0 / (2.0 * math.pi * 32.0)
            self.pos_linear.weight._lr_scale = lr_s
            self.pos_linear.bias._lr_scale = lr_s
            self.omega_0_scale = nn.Parameter(torch.ones(hk))
            self.omega_0_scale._no_weight_decay = True
            self.hidden_linears = nn.ModuleList([nn.Linear(hk, hk, bias=True)])
            self.hidden_linears[0].weight._no_weight_decay = True
            self.hidden_linears[0].bias._no_weight_decay = True
            self.out_linear = nn.Linear(hk, c, bias=True)
            self.film_mlp = nn.Sequential(
                nn.Linear(c, 32, bias=True),
                nn.GELU(),
                nn.Linear(32, 64, bias=True),
            )
            self.film_mlp[0].weight._weight_decay = 5e-3
            self.film_mlp[2].weight._weight_decay = 5e-3

        def forward(self, cond: torch.Tensor) -> torch.Tensor:
            g = torch.linspace(-1.0, 1.0, 3, device=cond.device).view(1, 3)
            h = torch.sin(self.pos_linear(g) * self.omega_0_scale)
            h = torch.sin(self.hidden_linears[0](h))
            f = self.film_mlp(cond)
            return self.out_linear(h) + f[:, : self.out_linear.out_features].mean(dim=0, keepdim=True) * 0.01

    class _HybridBlock(nn.Module):
        def __init__(self, c: int = 64, is_hyena: bool = True) -> None:
            super().__init__()
            self.is_hyena = is_hyena
            self.norm1 = nn.LayerNorm(c)
            self.norm2 = nn.LayerNorm(c)
            self.wq = nn.Linear(c, c, bias=False)
            self.wk = nn.Linear(c, c, bias=False)
            self.wv = nn.Linear(c, c, bias=False)
            self.wo = nn.Linear(c, c, bias=False)
            self.w1 = nn.Linear(c, 2 * c, bias=False)
            self.w3 = nn.Linear(c, 2 * c, bias=False)
            self.w2 = nn.Linear(2 * c, c, bias=False)
            if is_hyena:
                self.short_conv = nn.Conv3d(3 * c, 3 * c, 3, padding=1, groups=3 * c, bias=False)
                self.short_conv.weight._no_weight_decay = True
                self.shortcut = nn.Parameter(torch.ones(c) * 0.1)
                self.shortcut._no_weight_decay = True
                self.in_norm_w = nn.Parameter(torch.ones(c))
                self.kernel_gen = _DummySirenGen(c=c, hk=32)
                self.std_param = nn.Parameter(torch.ones(3, c))
                self.std_param._no_weight_decay = True
            else:
                self.q_norm = nn.LayerNorm(c)
                self.k_norm = nn.LayerNorm(c)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm1(x)
            q, k, v = self.wq(h), self.wk(h), self.wv(h)
            if self.is_hyena:
                # Minimal differentiable path touching all HyenaND params
                b, n, c = q.shape
                qkv = torch.cat([q, k, v], dim=-1).transpose(1, 2).view(b, 3 * c, 1, 2, 2)
                qkv = self.short_conv(qkv).view(b, 3 * c, n).transpose(1, 2)
                q, k, v = qkv.chunk(3, dim=-1)
                kf = self.kernel_gen(h.mean(dim=1)) * self.std_param.mean(dim=0)
                mix = (q * torch.nn.functional.silu(k) * self.in_norm_w + self.shortcut * v) * (1.0 + 0.01 * kf)
                x = x + self.wo(mix)
            else:
                q = self.q_norm(q)
                k = self.k_norm(k)
                attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)
                x = x + self.wo(attn @ v)
            h2 = self.norm2(x)
            return x + self.w2(torch.nn.functional.silu(self.w1(h2)) * self.w3(h2))

    class _SyntheticVOSModel(nn.Module):
        def __init__(self, c: int = 64) -> None:
            super().__init__()
            self.patch_stem = nn.Conv2d(3, c, kernel_size=2, stride=2, bias=True)
            self.prompt_stem = nn.Conv2d(1, c, kernel_size=2, stride=2, bias=True)
            self.stem_gn = nn.GroupNorm(8, c)
            self.obj_emb = nn.Embedding(8, c)
            self.pos_embed = nn.Parameter(torch.randn(1, 4, c) * 0.02)
            self.blocks = nn.ModuleList([_HybridBlock(c=c, is_hyena=(i % 2 == 0)) for i in range(8)])
            self.cross_attn = nn.MultiheadAttention(c, num_heads=4, batch_first=True)
            self.fpn_conv = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=True)
            self.fpn_bn = nn.BatchNorm2d(c)
            self.fpn_dwconv = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c, bias=False)
            self.temporal_conv1d = nn.Conv1d(c, c, kernel_size=3, padding=1, bias=False)
            self.mask_head = nn.Conv2d(c, 1, kernel_size=1, bias=True)

        def forward(self, img: torch.Tensor, prompt: torch.Tensor, obj_id: torch.Tensor) -> torch.Tensor:
            feat = self.stem_gn(self.patch_stem(img) + self.prompt_stem(prompt))
            b, c, h, w = feat.shape
            tok = feat.flatten(2).transpose(1, 2) + self.pos_embed + self.obj_emb(obj_id).unsqueeze(1)
            for blk in self.blocks:
                tok = blk(tok)
            ca, _ = self.cross_attn(tok, tok, tok, need_weights=False)
            tok = tok + ca
            t1d = self.temporal_conv1d(tok.transpose(1, 2))
            f2d = t1d.view(b, c, h, w)
            f2d = self.fpn_bn(self.fpn_conv(f2d)) + self.fpn_dwconv(f2d)
            return self.mask_head(f2d)

    model = _SyntheticVOSModel(c=64).to(device)

    # 1. Partition with include_conv2d=False and include_conv2d=True (and via DDP-like wrapper)
    class _DDPShim(nn.Module):
        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.module = m

    for inc_conv in (False, True):
        part = partition_generic_model(_DDPShim(model), include_conv2d=inc_conv)
        mat_names = {s.name for s in part.matrix_params}
        emb_names = {n for n, _ in part.embedding_params}
        norm_names = {n for n, _ in part.norm_params}

        # Exact disjoint union covering 100% of parameters
        all_p_ids = {id(p) for p in model.parameters()}
        part_ids = (
            [id(s.param) for s in part.matrix_params]
            + [id(p) for _, p in part.embedding_params]
            + [id(p) for _, p in part.norm_params]
        )
        assert len(part_ids) == len(set(part_ids)) == len(all_p_ids)
        assert set(part_ids) == all_p_ids

        # All 8x7=56 trunk linear matrices + cross_attn must be in matrix_params
        for li in range(8):
            for role in ("wq", "wk", "wv", "wo", "w1", "w3", "w2"):
                assert f"blocks.{li}.{role}.weight" in mat_names
        assert "cross_attn.in_proj_weight" in mat_names
        assert "cross_attn.out_proj.weight" in mat_names

        # HyenaND internals, stems, heads, embeddings, norms, depthwise, Conv1d MUST NOT enter matrix_params
        for forbidden in (
            "patch_stem.weight",
            "prompt_stem.weight",
            "mask_head.weight",
            "obj_emb.weight",
            "pos_embed",
            "fpn_dwconv.weight",
            "temporal_conv1d.weight",
            "blocks.0.short_conv.weight",
            "blocks.0.shortcut",
            "blocks.0.std_param",
            "blocks.0.kernel_gen.pos_linear.weight",
            "blocks.0.kernel_gen.hidden_linears.0.weight",
            "blocks.0.kernel_gen.out_linear.weight",
            "blocks.0.kernel_gen.film_mlp.0.weight",
            "blocks.0.kernel_gen.film_mlp.2.weight",
        ):
            assert forbidden not in mat_names, f"{forbidden} must NOT be in matrix_params!"

        # Check include_conv2d routing for fpn_conv.weight
        if inc_conv:
            assert "fpn_conv.weight" in mat_names
        else:
            assert "fpn_conv.weight" in emb_names

        # Check aux_param_groups honors HyenaND _lr_scale and _weight_decay tags!
        aux_groups = build_aux_param_groups(part, lr=1e-3, embed_weight_decay=0.05)
        lrs = {round(g["lr"], 10) for g in aux_groups}
        wds = {round(g["weight_decay"], 10) for g in aux_groups}
        assert round(1e-3 / (2.0 * math.pi * 32.0), 10) in lrs
        assert 0.005 in wds and 0.0 in wds and 0.05 in wds

        # 2. Verify 8-GPU build_sharding_plan across ALL 8 ranks
        all_owned: list[int] = []
        for r in range(8):
            sp = build_sharding_plan(part.matrix_params, rank=r, world_size=8)
            assert len(sp.owned_specs) > 0
            all_owned.extend(id(s.param) for s in sp.owned_specs)
        assert len(all_owned) == len(set(all_owned)) == len(part.matrix_params)

    # 3. End-to-end stepping with ALL 7 registered optimizers on both include_conv2d=False and True!
    img = torch.randn((2, 3, 4, 4), device=device)
    prompt = torch.randn((2, 1, 4, 4), device=device)
    obj_id = torch.randint(0, 8, (2,), device=device)
    target = torch.randn((2, 1, 2, 2), device=device)

    opt_specs = [
        ("adamw", {}),
        ("muon", {"ns_steps": 5}),
        ("normuon", {"ns_steps": 5, "cautious": True}),
        ("okls_fast", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 5, "exact_cov_tracking": True, "sketch_mode": "ortho"}),
        ("okls_cans", {"update_freq": 1}),
        ("shampoo_fast", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 5, "exact_cov_tracking": True, "sketch_mode": "ortho"}),
        ("kfac_fast", {"refresh_freq": 5, "subblock_size": 16, "sketch_rank": 4}),
    ]
    for inc_conv in (False, True):
        for opt_name, extra in opt_specs:
            m_run = _SyntheticVOSModel(c=64).to(device)
            part = partition_generic_model(m_run, include_conv2d=inc_conv)
            sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
            opt = create_optimizer(
                name=opt_name,
                partition=part,
                sharding=sharding,
                lr=1e-3,
                aux_lr=1e-3,
                weight_decay=0.05,
                embed_weight_decay=0.05,
                betas=(0.9, 0.95),
                eps=1e-8,
                shard_optimizer=False,
                kwargs=extra,
            )
            try:
                w0 = m_run.blocks[0].wq.weight.detach().clone()
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    out = m_run(img, prompt, obj_id)
                    loss = torch.nn.functional.mse_loss(out, target)
                    loss.backward()
                    opt.step()
                assert not torch.equal(m_run.blocks[0].wq.weight.detach(), w0), f"{opt_name} did not update!"
                assert all(torch.isfinite(p).all() for p in m_run.parameters()), f"{opt_name} non-finite!"
            finally:
                opt.close()
