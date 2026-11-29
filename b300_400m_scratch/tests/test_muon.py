"""Unit tests and single-GPU 530M-shape benchmark for B300-optimized Muon optimizer."""

from __future__ import annotations

import math

import pytest
import torch

from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.optimizers.it_cancels import no_tf32
from second_opt.optimizers.muon import (
    JORDAN_NS_COEFFICIENTS,
    POLAR_EXPRESS_COEFFICIENTS,
    MuonOptimizer,
    muon_scale_factor,
    newton_schulz_orthogonalize,
    resolve_ns_coefficients,
)
from second_opt.train import TIMING_KEYS, create_optimizer, lr_multiplier, set_lr_scale


def _get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _naive_reference_muon_step(
    params: list[torch.nn.Parameter],
    bufs: list[torch.Tensor],
    *,
    lr: float,
    momentum: float = 0.95,
    nesterov: bool = True,
    weight_decay: float = 0.1,
    ns_steps: int = 5,
    ns_mode: str = "jordan",
    eps: float = 1e-7,
    scale_mode: str = "moonlight",
    use_bf16: bool = True,
) -> None:
    """Naive per-matrix reference implementation of canonical Muon (Jordan / Moonlight)."""
    step_coeffs, sf = resolve_ns_coefficients(ns_mode, ns_steps, None)
    for p, buf in zip(params, bufs):
        if p.grad is None:
            continue
        g = p.grad.detach().to(torch.float32)
        buf.mul_(momentum).add_(g)
        u = g.add(buf, alpha=momentum) if nesterov else buf.clone()

        m, n = p.shape
        transposed = m > n
        x_f = u.T if transposed else u
        x_f = x_f / (torch.linalg.vector_norm(x_f) * sf + eps)

        run_bf16 = use_bf16 and p.is_cuda
        work_dtype = torch.bfloat16 if run_bf16 else torch.float32
        x = x_f.to(work_dtype).contiguous()
        if work_dtype == torch.float32 and p.is_cuda:
            with no_tf32():
                for a, b, c in step_coeffs:
                    A = x @ x.T
                    B = torch.addmm(A, A, A, beta=b, alpha=c)
                    x = torch.addmm(x, B, x, beta=a, alpha=1.0)
        else:
            for a, b, c in step_coeffs:
                A = x @ x.T
                B = torch.addmm(A, A, A, beta=b, alpha=c)
                x = torch.addmm(x, B, x, beta=a, alpha=1.0)

        if transposed:
            x = x.T

        scale = muon_scale_factor(m, n, scale_mode)
        wd_factor = 1.0 - lr * weight_decay
        p_f = p.to(torch.float32)
        if weight_decay != 0.0:
            p_f.mul_(wd_factor)
        p_f.add_(x.to(torch.float32), alpha=-lr * scale)
        p.copy_(p_f)


# =============================================================================
# 1. 5-Step Quintic Newton-Schulz Orthogonalization Accuracy
# =============================================================================


@pytest.mark.parametrize("shape", [(128, 128), (256, 128), (128, 256), (1536, 1536), (4096, 1536), (1536, 4096)])
@pytest.mark.parametrize("ns_mode", ["jordan", "polar_express"])
def test_newton_schulz_orthogonalization_accuracy(shape: tuple[int, int], ns_mode: str) -> None:
    """Verify 5-step quintic NS produces tight semi-orthogonal matrices on square & Llama shapes."""
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(2026)
    m, n = shape
    r = min(m, n)

    G = torch.randn((m, n), device=device, dtype=torch.float32, generator=gen)
    U = newton_schulz_orthogonalize(G, ns_steps=5, ns_mode=ns_mode)
    assert U.shape == (m, n)
    assert torch.isfinite(U).all()

    U_f = U.to(torch.float32)
    # Gram matrix on the smaller dimension min(m, n) should approximate I_r
    gram = (U_f.T @ U_f) if m > n else (U_f @ U_f.T)
    eye = torch.eye(r, device=device, dtype=torch.float32)
    rel_orth_err = float((gram - eye).norm() / eye.norm())

    sv = torch.linalg.svdvals(U_f)
    sv_min = float(sv.min().item())
    sv_p05 = float(torch.quantile(sv, 0.05).item())
    sv_max = float(sv.max().item())
    sv_mean = float(sv.mean().item())

    if ns_mode == "jordan":
        # Jordan's slope-maximized quintic maps singular values into ~[0.5, 1.3] with mean ~0.85-1.0.
        # Note: square i.i.d. Gaussian matrices have a Marchenko-Pastur tail near 0 (sigma_min ~ n^(-3/2)
        # after Frobenius normalization), so we check p05 on square and strict sv_min on rectangular.
        assert sv_p05 > 0.50, f"Jordan NS sv_p05 too low on {shape}: {sv_p05:.4f}"
        if m != n:
            assert sv_min > 0.50, f"Jordan NS sv_min too low on {shape}: {sv_min:.4f}"
        assert sv_max < 1.30, f"Jordan NS sv_max too high on {shape}: {sv_max:.4f}"
        assert 0.75 < sv_mean < 1.15, f"Jordan NS sv_mean out of band on {shape}: {sv_mean:.4f}"
        assert rel_orth_err < 0.45, f"Jordan NS rel orth err {rel_orth_err:.4f} too large on {shape}"
    else:
        # Polar Express minimax quintic tightly clusters singular values in ~[0.82, 1.18]
        assert sv_p05 > 0.80, f"Polar Express NS sv_p05 too low on {shape}: {sv_p05:.4f}"
        if m != n:
            assert sv_min > 0.80, f"Polar Express NS sv_min too low on {shape}: {sv_min:.4f}"
        assert sv_max < 1.20, f"Polar Express NS sv_max too high on {shape}: {sv_max:.4f}"
        assert 0.94 < sv_mean < 1.06, f"Polar Express NS sv_mean out of band on {shape}: {sv_mean:.4f}"
        assert rel_orth_err < 0.25, f"Polar Express NS rel orth err {rel_orth_err:.4f} too large on {shape}"


@pytest.mark.parametrize("shape", [(128, 128), (256, 128), (128, 256)])
def test_newton_schulz_controlled_spectrum_all_svals(shape: tuple[int, int]) -> None:
    """On well-posed spectra (sigma_i / ||G||_F >= 1e-3), ALL singular values cluster tightly near 1."""
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(1024)
    m, n = shape
    r = min(m, n)

    A = torch.randn((m, n), device=device, dtype=torch.float32, generator=gen)
    Q_u, _ = torch.linalg.qr(A if m >= n else A.T)
    Q_v, _ = torch.linalg.qr(torch.randn((r, r), device=device, dtype=torch.float32, generator=gen))
    svals = torch.logspace(0.0, -1.5, r, device=device, dtype=torch.float32)
    G = (Q_u * svals.unsqueeze(0)) @ Q_v.T if m >= n else Q_v @ (svals.unsqueeze(1) * Q_u.T)

    U_j = newton_schulz_orthogonalize(G, ns_steps=5, ns_mode="jordan").float()
    U_pe = newton_schulz_orthogonalize(G, ns_steps=5, ns_mode="polar_express").float()

    sv_j = torch.linalg.svdvals(U_j)
    sv_pe = torch.linalg.svdvals(U_pe)
    eye = torch.eye(r, device=device, dtype=torch.float32)
    gram_j = (U_j.T @ U_j) if m > n else (U_j @ U_j.T)
    gram_pe = (U_pe.T @ U_pe) if m > n else (U_pe @ U_pe.T)
    err_j = float((gram_j - eye).norm() / eye.norm())
    err_pe = float((gram_pe - eye).norm() / eye.norm())

    assert float(sv_j.min()) > 0.55 and float(sv_j.max()) < 1.25
    assert float(sv_pe.min()) > 0.83 and float(sv_pe.max()) < 1.17
    assert err_pe < err_j, f"Polar Express ({err_pe:.4f}) should be tighter than Jordan ({err_j:.4f})"


def test_polar_express_rank1_bf16_stability() -> None:
    """Rank-1 matrix (sigma_max == ||G||_F) must remain strictly finite and near-unit in BF16."""
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(77)
    u = torch.randn((256, 1), device=device, generator=gen)
    v = torch.randn((1, 512), device=device, generator=gen)
    G = u @ v
    U = newton_schulz_orthogonalize(G, ns_steps=5, ns_mode="polar_express")
    assert torch.isfinite(U).all()
    sv0 = float(torch.linalg.svdvals(U.float())[0].item())
    assert 0.85 <= sv0 <= 1.15, f"Unexpected rank-1 Polar Express singular value: {sv0:.4f}"


# =============================================================================
# 2. Exact Parity: Shape-Bucketed Batched Muon vs Naive Per-Matrix Reference
# =============================================================================


@pytest.mark.parametrize("use_bf16_ns", [False, True])
@pytest.mark.parametrize("scale_mode", ["moonlight", "sqrt_ratio"])
@pytest.mark.parametrize("ns_mode", ["jordan", "polar_express"])
@pytest.mark.parametrize("nesterov", [True, False])
def test_batched_vs_naive_reference_parity(
    use_bf16_ns: bool,
    scale_mode: str,
    ns_mode: str,
    nesterov: bool,
) -> None:
    """Verify shape-bucketed batched Muon matches naive per-matrix Muon (<1e-3 BF16, <1e-6 FP32)."""
    device = _get_device()
    if use_bf16_ns and device.type != "cuda":
        pytest.skip("BF16 Tensor Core NS runs on CUDA (CPU always uses FP32)")

    gen = torch.Generator(device=device).manual_seed(314)
    # Mix square, tall, and wide matrices that merge into canonical buckets (64,64) and (64,192)
    shapes = [(64, 64), (64, 64), (192, 64), (192, 64), (64, 192), (96, 48), (48, 96)]
    init_weights = [torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 0.02 for s in shapes]

    params_batched = [torch.nn.Parameter(w.clone()) for w in init_weights]
    params_ref = [torch.nn.Parameter(w.clone()) for w in init_weights]
    ref_bufs = [torch.zeros_like(w) for w in init_weights]

    opt = MuonOptimizer(
        params_batched,
        lr=1e-2,
        momentum=0.95,
        nesterov=nesterov,
        weight_decay=0.1,
        ns_steps=5,
        ns_mode=ns_mode,
        eps=1e-7,
        scale_mode=scale_mode,
        use_bf16_ns=use_bf16_ns,
    )

    # Run 5 steps with changing LR (testing dynamic cosine schedule & multi-step momentum)
    lrs = [1e-2, 8e-3, 6e-3, 4e-3, 2e-3]
    for step_lr in lrs:
        opt.param_groups[0]["lr"] = step_lr
        grads = [torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 0.05 for s in shapes]
        for pb, pr, g in zip(params_batched, params_ref, grads):
            pb.grad = g.clone()
            pr.grad = g.clone()

        tdict = opt.step()
        assert set(tdict.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
        assert all(v >= 0.0 and math.isfinite(v) for v in tdict.values())

        _naive_reference_muon_step(
            params_ref,
            ref_bufs,
            lr=step_lr,
            momentum=0.95,
            nesterov=nesterov,
            weight_decay=0.1,
            ns_steps=5,
            ns_mode=ns_mode,
            eps=1e-7,
            scale_mode=scale_mode,
            use_bf16=use_bf16_ns,
        )

    # Verify canonical bucketing merged (192,64) + (64,192) -> (64,192, count=3), etc.
    plan = opt._group_plans[0]
    bucket_summary = sorted((b.r, b.c, b.count) for b in plan.canonical_buckets)
    assert bucket_summary == [(48, 96, 2), (64, 64, 2), (64, 192, 3)]

    tol = 1e-3 if use_bf16_ns else 1e-6
    for idx, (pb, pr, rb) in enumerate(zip(params_batched, params_ref, ref_bufs)):
        # Momentum buffers in FP32 must match to <1e-6 in all modes
        m_diff = float((opt.state[pb]["momentum_buffer"] - rb).abs().max().item())
        assert m_diff < 1e-6, f"Param {idx} momentum buffer diff {m_diff:.3e} >= 1e-6"

        p_abs_diff = float((pb.data - pr.data).abs().max().item())
        p_rel_diff = float((pb.data - pr.data).norm().item() / max(float(pr.data.norm().item()), 1e-12))
        assert p_abs_diff < tol and p_rel_diff < tol, (
            f"Param {idx} (shape={tuple(pb.shape)}, bf16={use_bf16_ns}, {ns_mode}, {scale_mode}): "
            f"abs_diff={p_abs_diff:.3e}, rel_diff={p_rel_diff:.3e} >= {tol}"
        )


def test_cpu_fp32_parity_and_triton_vs_fallback_parity() -> None:
    """Verify CPU FP32 fallback parity (<1e-6) and CUDA Triton vs PyTorch fallback parity."""
    # 1. CPU FP32 parity
    gen_cpu = torch.Generator(device="cpu").manual_seed(99)
    shapes = [(32, 32), (64, 32), (32, 64)]
    w0 = [torch.randn(s, generator=gen_cpu) * 0.02 for s in shapes]
    pb = [torch.nn.Parameter(w.clone()) for w in w0]
    pr = [torch.nn.Parameter(w.clone()) for w in w0]
    rb = [torch.zeros_like(w) for w in w0]

    opt_cpu = MuonOptimizer(pb, lr=5e-3, momentum=0.95, nesterov=True, weight_decay=0.1)
    for _ in range(3):
        grads = [torch.randn(s, generator=gen_cpu) * 0.05 for s in shapes]
        for a, b, g in zip(pb, pr, grads):
            a.grad = g.clone()
            b.grad = g.clone()
        opt_cpu.step()
        _naive_reference_muon_step(pr, rb, lr=5e-3, use_bf16=False)

    for a, b in zip(pb, pr):
        assert float((a.data - b.data).abs().max().item()) < 1e-6

    # 2. CUDA Triton vs PyTorch fallback parity (exact FP32 and BF16)
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gen_gpu = torch.Generator(device=device).manual_seed(123)
        w_gpu = [torch.randn(s, device=device, generator=gen_gpu) * 0.02 for s in shapes]
        p_tri = [torch.nn.Parameter(w.clone()) for w in w_gpu]
        p_fb = [torch.nn.Parameter(w.clone()) for w in w_gpu]
        opt_tri = MuonOptimizer(p_tri, lr=5e-3, use_triton=True, use_bf16_ns=True)
        opt_fb = MuonOptimizer(p_fb, lr=5e-3, use_triton=False, use_bf16_ns=True)
        for _ in range(4):
            grads = [torch.randn(s, device=device, generator=gen_gpu) * 0.05 for s in shapes]
            for a, b, g in zip(p_tri, p_fb, grads):
                a.grad = g.clone()
                b.grad = g.clone()
            opt_tri.step()
            opt_fb.step()
        for a, b in zip(p_tri, p_fb):
            assert float((a.data - b.data).abs().max().item()) < 1e-5


# =============================================================================
# 3. Edge Cases, BF16 Weight Decay, State Dict, & Input Validation
# =============================================================================


def test_muon_edge_cases_bf16_wd_and_state_dict() -> None:
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(55)
    shapes = [(1, 8), (8, 1), (17, 29), (29, 17), (16, 16), (16, 16)]
    params = [torch.nn.Parameter(torch.randn(s, device=device, generator=gen)) for s in shapes]
    opt = MuonOptimizer(params, lr=1e-3, weight_decay=0.1)

    # All grads None -> safe no-op
    t0 = opt.step()
    assert t0 == {"stats_ms": 0.0, "decomp_ms": 0.0, "apply_ms": 0.0}
    assert opt.last_step_timings == t0

    # All-zero gradients -> finite, zero NaNs
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    for p in params:
        assert torch.isfinite(p.data).all()

    # Normal steps + zero_grad(set_to_none=True) reallocating grad pointers
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        for p in params:
            p.grad = torch.randn(p.shape, device=device, generator=gen)
        opt.step()
        for p in params:
            assert torch.isfinite(p.data).all()

    # Partial grad=None: params[0] and its momentum buffer must remain strictly untouched
    p0_before = params[0].data.clone()
    m0_before = opt.state[params[0]]["momentum_buffer"].clone()
    params[0].grad = None
    for p in params[1:]:
        p.grad = torch.randn(p.shape, device=device, generator=gen)
    opt.step()
    assert torch.equal(params[0].data, p0_before)
    assert torch.equal(opt.state[params[0]]["momentum_buffer"], m0_before)

    # state_dict / load_state_dict round-trip parity
    sd = opt.state_dict()
    params_copy = [torch.nn.Parameter(p.data.clone()) for p in params]
    opt_copy = MuonOptimizer(params_copy, lr=1e-3, weight_decay=0.1)
    opt_copy.load_state_dict(sd)
    for _ in range(3):
        grads = [torch.randn(s, device=device, generator=gen) for s in shapes]
        for a, b, g in zip(params, params_copy, grads):
            a.grad = g.clone()
            b.grad = g.clone()
        opt.step()
        opt_copy.step()
    for a, b in zip(params, params_copy):
        assert torch.allclose(a.data, b.data, rtol=0.0, atol=1e-6)

    # BF16 parameter weight decay must NOT vanish (computed in FP32 before copy-back)
    p_bf16 = torch.nn.Parameter(torch.ones((16, 16), device=device, dtype=torch.bfloat16))
    opt_bf16 = MuonOptimizer([p_bf16], lr=5e-2, weight_decay=0.1)
    p_bf16.grad = torch.zeros((16, 16), device=device, dtype=torch.bfloat16)
    opt_bf16.step()
    assert float(p_bf16.data.float().mean().item()) < 0.998, "BF16 weight decay vanished!"

    # Validation errors
    with pytest.raises(ValueError, match="2D"):
        MuonOptimizer([torch.nn.Parameter(torch.ones(16, device=device))])
    with pytest.raises(ValueError, match="scale_mode"):
        MuonOptimizer([torch.nn.Parameter(torch.ones((4, 4), device=device))], scale_mode="bad")
    with pytest.raises(ValueError, match="ns_mode"):
        MuonOptimizer([torch.nn.Parameter(torch.ones((4, 4), device=device))], ns_mode="bad")
    with pytest.raises(ValueError, match="ns_steps"):
        MuonOptimizer([torch.nn.Parameter(torch.ones((4, 4), device=device))], ns_steps=0)
    with pytest.raises(ValueError, match="momentum"):
        MuonOptimizer([torch.nn.Parameter(torch.ones((4, 4), device=device))], momentum=1.0)


# =============================================================================
# 4. Ill-Conditioned 32x32 Quadratic Convergence (kappa=1e4, 150 steps, zero NaNs)
# =============================================================================


def _make_ill_conditioned_spd(dim: int, kappa: float, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((dim, dim), dtype=torch.float64, generator=g)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, math.log10(kappa), dim, dtype=torch.float64)
    H = (Q * eigs.unsqueeze(0)) @ Q.T
    H = 0.5 * (H + H.T)
    return H.to(device=device, dtype=torch.float32)


@pytest.mark.parametrize("ns_mode", ["jordan", "polar_express"])
def test_ill_conditioned_32x32_quadratic_convergence(ns_mode: str) -> None:
    """Verify Muon converges cleanly on a 32x32 quadratic with kappa=1e4 in 150 steps (zero NaNs)."""
    device = _get_device()
    H_L = _make_ill_conditioned_spd(32, kappa=100.0, device=device, seed=101)
    H_R = _make_ill_conditioned_spd(32, kappa=100.0, device=device, seed=202)
    g = torch.Generator(device="cpu").manual_seed(303)
    W_star = torch.randn((32, 32), dtype=torch.float32, generator=g).to(device)
    W_init = torch.randn((32, 32), dtype=torch.float32, generator=g).to(device)

    W = torch.nn.Parameter(W_init.clone())
    peak_lr = 0.50
    steps = 150
    opt = MuonOptimizer(
        [W],
        lr=peak_lr,
        momentum=0.95,
        nesterov=True,
        weight_decay=0.0,
        ns_steps=5,
        ns_mode=ns_mode,
        scale_mode="moonlight",
    )

    def _loss_fn(mat: torch.Tensor) -> torch.Tensor:
        diff = mat - W_star
        return 0.5 * torch.sum(diff * (H_L @ diff @ H_R))

    init_loss = float(_loss_fn(W).item())
    final_loss = init_loss
    for step_idx in range(steps):
        progress = step_idx / max(1, steps - 1)
        scale = 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = peak_lr * scale

        opt.zero_grad(set_to_none=True)
        loss = _loss_fn(W)
        val = float(loss.item())
        assert math.isfinite(val), f"Non-finite loss at step {step_idx} ({ns_mode})"
        loss.backward()
        opt.step()
        final_loss = float(_loss_fn(W).item())
        assert math.isfinite(final_loss), f"Non-finite loss after step {step_idx} ({ns_mode})"

    ratio = final_loss / init_loss
    print(
        f"\n[32x32 kappa=1e4 Quadratic, 150 steps, Muon ({ns_mode})] "
        f"{init_loss:.3e} -> {final_loss:.3e} (reduction {(1.0 - ratio) * 100:.4f}%)"
    )
    assert ratio < 1e-3, f"Muon ({ns_mode}) failed >99.9% loss reduction: ratio={ratio:.4e}"


# =============================================================================
# 5. Registry Integration Test (`create_optimizer("muon", ...)`) on `tiny` LlamaLM
# =============================================================================


@pytest.mark.parametrize(
    ("opt_kwargs", "expected_ns_mode", "expected_scale_mode"),
    [
        ({}, "jordan", "moonlight"),
        ({"scale_mode": "sqrt_ratio", "momentum": 0.92}, "jordan", "sqrt_ratio"),
        ({"ns_mode": "polar_express"}, "polar_express", "moonlight"),
        ({"use_polar_express": True, "ns_steps": 6}, "polar_express", "moonlight"),
    ],
)
def test_registry_integration_tiny_llama(
    opt_kwargs: dict[str, object],
    expected_ns_mode: str,
    expected_scale_mode: str,
) -> None:
    device = _get_device()
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)

    opt = create_optimizer(
        "muon",
        part,
        sharding,
        lr=3e-3,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

    assert isinstance(opt.matrix_opt, MuonOptimizer)
    assert opt.matrix_opt.ns_mode == expected_ns_mode
    assert opt.matrix_opt.scale_mode == expected_scale_mode
    if "momentum" not in opt_kwargs:
        # Must default to canonical Muon momentum 0.95 (NOT AdamW beta1=0.9!)
        assert opt.matrix_opt.momentum == pytest.approx(0.95)
    assert opt.aux_opt is not None
    # Aux AdamW must keep identical (0.9, 0.95), eps=1e-8
    assert opt.aux_opt.param_groups[0]["betas"] == (0.9, 0.95)
    assert opt.aux_opt.param_groups[0]["eps"] == pytest.approx(1e-8)

    # Verify LR scheduler scales both Muon and aux AdamW groups cleanly
    scale = lr_multiplier(step=2, total_steps=10, warmup_steps=5, min_lr_ratio=0.1)
    cur_lr = set_lr_scale(opt, scale)
    assert cur_lr == pytest.approx(3e-3 * scale)
    assert opt.aux_opt.param_groups[0]["lr"] == pytest.approx(1e-3 * scale)

    emb_before = model.tok_emb.weight.detach().clone()
    norm_before = model.blocks[0].norm1.weight.detach().clone()
    w0_before = part.matrix_params[0].param.detach().clone()

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    losses: list[float] = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        timings = opt.step()
        assert set(timings.keys()) == set(TIMING_KEYS)
        assert all(v >= 0.0 and math.isfinite(v) for v in timings.values())
        # Matrix optimizer must return ONLY stats/decomp/apply (never aux_ms!)
        assert set(opt.matrix_opt.last_step_timings.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}

    assert losses[-1] < losses[0], f"Tiny Llama loss did not decrease: {losses}"
    assert not torch.equal(model.tok_emb.weight.detach(), emb_before), "Aux AdamW did not update embeddings!"
    assert not torch.equal(model.blocks[0].norm1.weight.detach(), norm_before), "Aux AdamW did not update norms!"
    assert not torch.equal(part.matrix_params[0].param.detach(), w0_before), "Muon did not update 2D matrices!"

    # Verify ZeRO-1 sharded ownership selection (rank 0 of 2 owns half the matrices)
    sharding_2 = build_sharding_plan(part.matrix_params, rank=0, world_size=2)
    opt_sharded = create_optimizer(
        "muon",
        part,
        sharding_2,
        lr=3e-3,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs=opt_kwargs,
    )
    assert isinstance(opt_sharded.matrix_opt, MuonOptimizer)
    assert len(opt_sharded.matrix_opt.param_groups[0]["params"]) == len(sharding_2.owned_params)
    assert len(sharding_2.owned_params) == len(part.matrix_params) // 2


# =============================================================================
# 6. 1x B300 14-Matrix Llama-530M Timing Benchmark
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 530M GPU timing benchmark")
def test_muon_530m_14_matrix_gpu_benchmark() -> None:
    """Benchmark Muon on 1 GPU's ZeRO-1 slice of Llama-530M (14 matrices = 56.6M params)."""
    device = torch.device("cuda:0")
    shapes_14 = (
        [(1536, 1536)] * 8
        + [(4096, 1536)] * 4
        + [(1536, 4096)] * 2
    )
    gen = torch.Generator(device=device).manual_seed(42)

    grad_pool = [
        [torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 1e-2 for s in shapes_14]
        for _ in range(4)
    ]

    def _bench_muon(
        ns_mode: str,
        *,
        fixed_grad_ptrs: bool = False,
        warmup_steps: int = 10,
        measure_steps: int = 40,
    ) -> dict[str, float]:
        params = [
            torch.nn.Parameter(torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 0.02)
            for s in shapes_14
        ]
        opt = MuonOptimizer(
            params,
            lr=1e-3,
            momentum=0.95,
            nesterov=True,
            weight_decay=0.1,
            ns_steps=5,
            ns_mode=ns_mode,
            scale_mode="moonlight",
        )

        if fixed_grad_ptrs:
            for p, g in zip(params, grad_pool[0]):
                p.grad = g

        for step_idx in range(warmup_steps):
            if not fixed_grad_ptrs:
                grads = grad_pool[step_idx % len(grad_pool)]
                for p, g in zip(params, grads):
                    p.grad = g
            tdict = opt.step()
            assert set(tdict.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
            assert opt.last_step_timings == tdict

        # Verify canonical bucketing merged all 14 matrices into EXACTLY 2 buckets!
        plan = opt._group_plans[0]
        bucket_summary = sorted((b.r, b.c, b.count) for b in plan.canonical_buckets)
        assert bucket_summary == [(1536, 1536, 8), (1536, 4096, 6)], (
            f"Expected 2 canonical NS buckets [(1536,1536,8), (1536,4096,6)], got {bucket_summary}"
        )

        stats_list: list[float] = []
        decomp_list: list[float] = []
        apply_list: list[float] = []
        for step_idx in range(measure_steps):
            if not fixed_grad_ptrs:
                grads = grad_pool[(warmup_steps + step_idx) % len(grad_pool)]
                for p, g in zip(params, grads):
                    p.grad = g
            tdict = opt.step()
            stats_list.append(tdict["stats_ms"])
            decomp_list.append(tdict["decomp_ms"])
            apply_list.append(tdict["apply_ms"])

        mean_stats = sum(stats_list) / len(stats_list)
        mean_decomp = sum(decomp_list) / len(decomp_list)
        mean_apply = sum(apply_list) / len(apply_list)
        out = {
            "stats_ms": mean_stats,
            "decomp_ms": mean_decomp,
            "apply_ms": mean_apply,
            "total_ms": mean_stats + mean_decomp + mean_apply,
        }
        del opt, params
        torch.cuda.empty_cache()
        return out

    # Also benchmark naive per-matrix reference for direct speedup comparison
    def _bench_naive(warmup_steps: int = 5, measure_steps: int = 20) -> float:
        params = [
            torch.nn.Parameter(torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 0.02)
            for s in shapes_14
        ]
        bufs = [torch.zeros_like(p) for p in params]
        for step_idx in range(warmup_steps):
            for p, g in zip(params, grad_pool[step_idx % len(grad_pool)]):
                p.grad = g
            _naive_reference_muon_step(params, bufs, lr=1e-3, use_bf16=True)
        torch.cuda.synchronize()

        times: list[float] = []
        for step_idx in range(measure_steps):
            for p, g in zip(params, grad_pool[(warmup_steps + step_idx) % len(grad_pool)]):
                p.grad = g
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            _naive_reference_muon_step(params, bufs, lr=1e-3, use_bf16=True)
            ev1.record()
            torch.cuda.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        del params, bufs
        torch.cuda.empty_cache()
        return sum(times) / len(times)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        res_jordan = _bench_muon("jordan", fixed_grad_ptrs=False)
        res_jordan_ddp = _bench_muon("jordan", fixed_grad_ptrs=True)
        res_pe = _bench_muon("polar_express", fixed_grad_ptrs=True)
        naive_ms = _bench_naive()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    ns_flops = 5 * (
        3 * 2 * 8 * (1536**3)
        + 2 * 2 * 6 * 1536 * 1536 * 4096
        + 2 * 6 * (1536**3)
    )
    eff_tflops = (ns_flops / 1e12) / (res_jordan_ddp["decomp_ms"] / 1e3)
    speedup_vs_naive = naive_ms / res_jordan_ddp["total_ms"]

    print(
        f"\n[Single-GPU 14-Matrix Llama-530M Muon Benchmark ({torch.cuda.get_device_name(0)})]\n"
        f"  Buckets                     : 2 canonical BF16 NS calls: (8, 1536, 1536) + (6, 1536, 4096)\n"
        f"  Naive per-matrix Muon       : total={naive_ms:6.3f} ms\n"
        f"  Muon (Jordan, dynamic ptrs) : total={res_jordan['total_ms']:6.3f} ms "
        f"(stats={res_jordan['stats_ms']:.3f}, decomp={res_jordan['decomp_ms']:.3f}, "
        f"apply={res_jordan['apply_ms']:.3f})\n"
        f"  Muon (Jordan, DDP steady)   : total={res_jordan_ddp['total_ms']:6.3f} ms "
        f"(stats={res_jordan_ddp['stats_ms']:.3f}, decomp={res_jordan_ddp['decomp_ms']:.3f} "
        f"[{eff_tflops:.0f} TFLOP/s], apply={res_jordan_ddp['apply_ms']:.3f})\n"
        f"  Muon (Polar Express, DDP)   : total={res_pe['total_ms']:6.3f} ms "
        f"(stats={res_pe['stats_ms']:.3f}, decomp={res_pe['decomp_ms']:.3f}, "
        f"apply={res_pe['apply_ms']:.3f})\n"
        f"  Speedup vs naive            : {speedup_vs_naive:.2f}x"
    )

    assert res_jordan_ddp["total_ms"] < naive_ms, (
        f"Batched Muon ({res_jordan_ddp['total_ms']:.3f} ms) should beat naive ({naive_ms:.3f} ms)"
    )
    assert res_jordan_ddp["total_ms"] < 6.0, (
        f"Unexpectedly slow 14-matrix Muon step: {res_jordan_ddp['total_ms']:.3f} ms"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_muon_d4096_gqa_shapes_lazy_timings_and_polar_express() -> None:
    """Verify Muon on d=4096 GQA/bottleneck shapes, Jordan & Polar Express, and lazy DeferredTimingDict."""
    from second_opt.optimizers.common import DeferredTimingDict

    device = torch.device("cuda:0")
    gqa_shapes = [
        (512, 4096),
        (512, 4096),
        (1024, 4096),
        (2048, 4096),
        (4096, 2048),
        (2816, 4096),
        (4096, 2816),
    ]
    for ns_mode in ("jordan", "polar_express"):
        params = [torch.nn.Parameter(torch.randn(s, device=device) * 0.02) for s in gqa_shapes]
        opt = MuonOptimizer(params, lr=0.02, ns_mode=ns_mode, ns_steps=5, profile_timings=True)
        for p in params:
            p.grad = torch.randn_like(p) * 0.01
        t = opt.step()
        assert isinstance(t, DeferredTimingDict)
        assert not t.is_resolved, "Muon step() must use lazy timing resolution (zero mid-step CUDA sync)"
        tot = t["stats_ms"] + t["decomp_ms"] + t["apply_ms"]
        assert t.is_resolved and tot > 0.0 and math.isfinite(tot)
        assert all(torch.isfinite(p).all() for p in params)

        # Verify profile_timings=False returns exact zeros with no CUDA events
        opt_nt = MuonOptimizer(params, lr=0.02, ns_mode=ns_mode, profile_timings=False)
        for p in params:
            p.grad = torch.randn_like(p) * 0.01
        t_nt = opt_nt.step()
        assert t_nt == {"stats_ms": 0.0, "decomp_ms": 0.0, "apply_ms": 0.0}
        del opt, opt_nt, params
        torch.cuda.empty_cache()


@torch.no_grad()
def _naive_reference_normuon_step(
    params: list[torch.nn.Parameter],
    bufs: list[torch.Tensor],
    v_bufs: list[torch.Tensor],
    steps: list[int],
    *,
    lr: float,
    momentum: float = 0.95,
    beta2: float = 0.95,
    normuon_eps: float = 1e-10,
    normuon_axis: str = "long",
    cautious: bool = False,
    cautious_min_ratio: float = 1e-3,
    nesterov: bool = True,
    weight_decay: float = 0.1,
    ns_steps: int = 5,
    ns_mode: str = "jordan",
    eps: float = 1e-7,
    scale_mode: str = "moonlight",
    use_bf16: bool = True,
) -> None:
    """Exact naive reference for NorMuon (Li et al. 2025) + optional Cautious masking."""
    step_coeffs, sf = resolve_ns_coefficients(ns_mode, ns_steps, None)
    for idx, (p, buf, v_buf) in enumerate(zip(params, bufs, v_bufs)):
        if p.grad is None:
            continue
        p_2d = p.data.view(p.shape[0], -1)
        g = p.grad.detach().view(p.shape[0], -1).to(torch.float32)
        buf.mul_(momentum).add_(g)
        u = g.add(buf, alpha=momentum) if nesterov else buf.clone()

        m, n = p_2d.shape
        transposed = m > n
        x_f = u.T if transposed else u
        x_f = x_f / (torch.linalg.vector_norm(x_f) * sf + eps)

        run_bf16 = use_bf16 and p.is_cuda
        work_dtype = torch.bfloat16 if run_bf16 else torch.float32
        x = x_f.to(work_dtype).contiguous()
        ctx = no_tf32() if (work_dtype == torch.float32 and p.is_cuda) else torch.no_grad()
        with ctx:
            for a, b, c in step_coeffs:
                A = x @ x.T
                B = torch.addmm(A, A, A, beta=b, alpha=c)
                x = torch.addmm(x, B, x, beta=a, alpha=1.0)
        o = (x.T if transposed else x).to(torch.float32)

        # NorMuon per-neuron EMA RMS normalization with exact Frobenius norm preservation
        steps[idx] += 1
        row_wise = True if normuon_axis == "row" else (m >= n)
        red_dim = 1 if row_wise else 0
        v_mean = o.square().mean(dim=red_dim)
        v_buf.lerp_(v_mean, 1.0 - beta2)
        v_hat = v_buf / (1.0 - (beta2 ** steps[idx]))
        inv_rms = v_hat.clamp_min(normuon_eps).rsqrt()
        o_scaled = o * (inv_rms.unsqueeze(1) if row_wise else inv_rms.unsqueeze(0))
        norm_before = torch.linalg.vector_norm(o)
        norm_after = torch.linalg.vector_norm(o_scaled)
        o_norm = o_scaled * (norm_before / norm_after.clamp_min(normuon_eps))

        if cautious:
            mask = (o_norm * g) > 0
            ratio = mask.float().mean().clamp_min(cautious_min_ratio)
            o_norm = o_norm * mask.float() / ratio

        scale = muon_scale_factor(m, n, scale_mode)
        if weight_decay != 0.0:
            p_2d.copy_((p_2d.float() * (1.0 - lr * weight_decay) - (lr * scale) * o_norm).to(p.dtype))
        else:
            p_2d.copy_((p_2d.float() - (lr * scale) * o_norm).to(p.dtype))


def test_normuon_parity_norm_preservation_cautious_conv2d_and_registry() -> None:
    """Verify NorMuon exact parity, Frobenius norm preservation, cautious mode, 4D Conv2d, state_dict, and registry."""
    from second_opt.optimizers.muon import NorMuonOptimizer

    device = _get_device()
    shapes = [(64, 64), (96, 48), (48, 96), (32, 16, 3, 3)]

    # 1. Exact parity vs naive reference across normuon_axis, cautious, BF16/FP32, Triton/fallback, & partial grad=None
    for axis in ("long", "row"):
        for cautious in (False, True):
            for use_bf16 in (False, True):
                if use_bf16 and device.type != "cuda":
                    continue
                for use_triton in (True, False):
                    if use_triton and device.type != "cuda":
                        continue
                    torch.manual_seed(42)
                    inits = [torch.randn(s, device=device, dtype=torch.float32) * 0.05 for s in shapes]
                    p_opt = [torch.nn.Parameter(t.clone()) for t in inits]
                    p_ref = [torch.nn.Parameter(t.clone()) for t in inits]
                    m_ref = [torch.zeros((t.shape[0], t.numel() // t.shape[0]), device=device) for t in inits]
                    v_ref = [
                        torch.zeros(
                            (t.shape[0] if (axis == "row" or t.shape[0] >= t.numel() // t.shape[0]) else t.numel() // t.shape[0]),
                            device=device,
                        )
                        for t in inits
                    ]
                    s_ref = [0 for _ in inits]

                    opt = NorMuonOptimizer(
                        p_opt,
                        lr=0.03,
                        momentum=0.95,
                        beta2=0.95,
                        weight_decay=0.05,
                        normuon_axis=axis,
                        cautious=cautious,
                        use_bf16_ns=use_bf16,
                        use_triton=use_triton,
                    )
                    for step_i in range(5):
                        for idx, (po, pr) in enumerate(zip(p_opt, p_ref)):
                            if step_i == 2 and idx == 1:
                                po.grad = None
                                pr.grad = None
                            else:
                                g = torch.randn_like(po) * 0.05
                                po.grad = g.clone()
                                pr.grad = g.clone()
                        opt.step()
                        _naive_reference_normuon_step(
                            p_ref,
                            m_ref,
                            v_ref,
                            s_ref,
                            lr=0.03,
                            weight_decay=0.05,
                            normuon_axis=axis,
                            cautious=cautious,
                            use_bf16=use_bf16,
                        )

                    for po, pr in zip(p_opt, p_ref):
                        if not use_bf16:
                            torch.testing.assert_close(po.detach(), pr.detach(), rtol=2e-5, atol=2e-5)
                        else:
                            # BF16 cuBLAS bmm vs mm rounding (especially with discrete cautious sign flips)
                            rel = float((po.detach() - pr.detach()).norm() / pr.detach().norm().clamp_min(1e-12))
                            abs_m = float((po.detach() - pr.detach()).abs().max())
                            lim = 3e-2 if cautious else 5e-3
                            assert rel < lim and abs_m < lim, (
                                f"BF16 NorMuon mismatch (axis={axis}, cautious={cautious}, tri={use_triton}): "
                                f"rel={rel:.4e}, abs={abs_m:.4e}"
                            )

    # 2. Exact Frobenius norm preservation: ||Delta_NorMuon||_F == ||Delta_Muon||_F when wd=0, step=1
    torch.manual_seed(7)
    w0 = torch.randn((80, 48), device=device, dtype=torch.float32) * 0.05
    g0 = torch.randn((80, 48), device=device, dtype=torch.float32) * 0.1
    pm = torch.nn.Parameter(w0.clone())
    pn = torch.nn.Parameter(w0.clone())
    pm.grad = g0.clone()
    pn.grad = g0.clone()
    MuonOptimizer([pm], lr=0.05, weight_decay=0.0, use_bf16_ns=False).step()
    NorMuonOptimizer([pn], lr=0.05, weight_decay=0.0, use_bf16_ns=False).step()
    dm = (pm.detach() - w0).norm().item()
    dn = (pn.detach() - w0).norm().item()
    assert math.isclose(dn, dm, rel_tol=1e-4, abs_tol=1e-5), f"Norm not preserved: {dn} vs {dm}"

    # 3. state_dict() / load_state_dict() round-trip preserves second_momentum_buffer & step
    torch.manual_seed(11)
    ps1 = [torch.nn.Parameter(torch.randn(s, device=device) * 0.05) for s in [(48, 32), (32, 48)]]
    opt1 = NorMuonOptimizer(ps1, lr=0.02, weight_decay=0.05, use_bf16_ns=False)
    for _ in range(3):
        for p in ps1:
            p.grad = torch.randn_like(p) * 0.1
        opt1.step()
    sd = opt1.state_dict()
    assert len(sd["state"]) == 2
    for st in sd["state"].values():
        assert "momentum_buffer" in st and "second_momentum_buffer" in st and st["step"] == 3

    ps2 = [torch.nn.Parameter(p.detach().clone()) for p in ps1]
    opt2 = NorMuonOptimizer(ps2, lr=0.02, weight_decay=0.05, use_bf16_ns=False)
    opt2.load_state_dict(sd)
    gs_next = [torch.randn_like(p) * 0.1 for p in ps1]
    for p1, p2, g in zip(ps1, ps2, gs_next):
        p1.grad = g.clone()
        p2.grad = g.clone()
    opt1.step()
    opt2.step()
    for p1, p2 in zip(ps1, ps2):
        torch.testing.assert_close(p2.detach(), p1.detach(), rtol=1e-5, atol=1e-6)

    # 4. Ill-conditioned kappa=1e4 quadratic convergence
    torch.manual_seed(99)
    d_q = 32
    q_mat, _ = torch.linalg.qr(torch.randn((d_q, d_q), device=device))
    eigs = torch.logspace(0.0, -4.0, d_q, device=device)
    H = (q_mat * eigs.unsqueeze(0)) @ q_mat.T
    W_star = torch.randn((d_q, d_q), device=device)
    W_nm = torch.nn.Parameter(torch.zeros((d_q, d_q), device=device))
    opt_q = NorMuonOptimizer([W_nm], lr=0.08, weight_decay=0.0, use_bf16_ns=False)
    loss0 = float((0.5 * ((W_nm - W_star) @ H @ (W_nm - W_star).T).trace()).item())
    for _ in range(150):
        opt_q.zero_grad(set_to_none=True)
        diff = W_nm - W_star
        loss = 0.5 * (diff * (diff @ H)).sum()
        loss.backward()
        opt_q.step()
    loss_end = float((0.5 * ((W_nm - W_star) * ((W_nm - W_star) @ H)).sum()).item())
    assert math.isfinite(loss_end) and loss_end < 0.05 * loss0

    # 5. Registry integration @register_optimizer("normuon") on tiny LlamaLM
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        name="normuon",
        partition=part,
        sharding=sharding,
        lr=0.02,
        aux_lr=1e-3,
        weight_decay=0.05,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"beta2": 0.95, "cautious": True},
    )
    assert isinstance(hyb.matrix_opt, MuonOptimizer)
    assert hyb.matrix_opt.normuon is True and hyb.matrix_opt.cautious is True
    emb0 = model.tok_emb.weight.detach().clone()
    x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    losses = []
    for step_i in range(6):
        set_lr_scale(hyb, 1.0 - 0.1 * step_i)
        hyb.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        timings = hyb.step()
        assert set(timings.keys()) == set(TIMING_KEYS)
    assert losses[-1] < losses[0]
    assert not torch.equal(model.tok_emb.weight.detach(), emb0)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_normuon_v2_cwd_adamc_mup_okls_and_hyb_opt() -> None:
    """Verify NorMuon v2 (mup_okls, AdamC WD, CWD), normuon_v2 registry, & hyb_norokls_normuon."""
    from second_opt.optimizers import CompositeMatrixOptimizer
    from second_opt.optimizers.muon import NorMuonOptimizer

    device = _get_device()
    torch.manual_seed(1337)

    # 1. Exact mup_okls aspect-ratio scaling: w1 & square match Moonlight, w2 damped by sqrt(m/n)^gamma
    s_sq_ml = muon_scale_factor(1792, 1792, "moonlight")
    s_sq_mup = muon_scale_factor(1792, 1792, "mup_okls", mup_gamma=1.0)
    assert math.isclose(s_sq_mup, s_sq_ml, rel_tol=1e-12)
    s_w1_ml = muon_scale_factor(5504, 1792, "moonlight")
    s_w1_mup = muon_scale_factor(5504, 1792, "mup_okls", mup_gamma=1.0)
    assert math.isclose(s_w1_mup, s_w1_ml, rel_tol=1e-12)
    s_w2_ml = muon_scale_factor(1792, 5504, "moonlight")
    s_w2_mup = muon_scale_factor(1792, 5504, "mup_okls", mup_gamma=1.0)
    assert math.isclose(s_w2_mup / s_w2_ml, math.sqrt(1792.0 / 5504.0), rel_tol=1e-12)

    # 2. Exact CWD + AdamC 1-step parity (both Triton and PyTorch fallback, wide & tall shapes)
    for sh in ((64, 64), (96, 48), (48, 96)):
        w0 = torch.randn(sh, device=device) * 0.5
        g0 = torch.randn(sh, device=device) * 0.1
        for use_triton in ([True, False] if device.type == "cuda" else [False]):
            p_nowd = torch.nn.Parameter(w0.clone())
            p_v2 = torch.nn.Parameter(w0.clone())
            opt_nowd = NorMuonOptimizer(
                [p_nowd], lr=0.02, weight_decay=0.0, scale_mode="mup_okls", use_bf16_ns=False, use_triton=use_triton
            )
            opt_v2 = NorMuonOptimizer(
                [p_v2],
                lr=0.02,
                weight_decay=0.5,
                scale_mode="mup_okls",
                cautious_wd=True,
                adamc_wd=True,
                use_bf16_ns=False,
                use_triton=use_triton,
            )
            # Simulate decayed LR = 0.5 * base_lr so AdamC scales wd by 0.5x!
            opt_nowd.param_groups[0]["lr"] = 0.01
            opt_v2.param_groups[0]["lr"] = 0.01
            p_nowd.grad = g0.clone()
            p_v2.grad = g0.clone()
            opt_nowd.step()
            opt_v2.step()
            delta = w0 - p_nowd.detach()
            wd_eff = 0.5 * 0.01 * (0.01 / 0.02)
            eff_wd = torch.where((delta * w0) > 0.0, 1.0 - wd_eff, 1.0)
            expected = w0 * eff_wd - delta
            torch.testing.assert_close(p_v2.detach(), expected, rtol=1e-5, atol=1e-5)

    # 3. Registry checks: normuon_v2 + hyb_norokls_normuon on tiny LlamaLM
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb_v2 = create_optimizer(
        name="normuon_v2",
        partition=part,
        sharding=sharding,
        lr=1.2e-3,
        aux_lr=9e-4,
        weight_decay=0.20,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert hyb_v2.matrix_opt.normuon is True
    assert hyb_v2.matrix_opt.cautious_wd is True
    assert hyb_v2.matrix_opt.adamc_wd is True
    assert hyb_v2.matrix_opt.scale_mode == "mup_okls"

    # 4. HybOpt (hyb_norokls_normuon): Attn/QKV -> NorOKLS, MLP w1/w2/w3 -> NorMuon-muP-CWD
    hyb_mix = create_optimizer(
        name="hyb_norokls_normuon",
        partition=part,
        sharding=sharding,
        lr=3.5e-2,
        aux_lr=6e-4,
        weight_decay=0.0303,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"mlp_wd": 0.20},
    )
    assert isinstance(hyb_mix.matrix_opt, CompositeMatrixOptimizer)
    assert hyb_mix.matrix_opt.attn_opt is not None and hyb_mix.matrix_opt.mlp_opt is not None
    assert hyb_mix.matrix_opt.attn_opt.normuon_norm is True
    assert hyb_mix.matrix_opt.attn_opt.cautious_wd is True
    assert hyb_mix.matrix_opt.mlp_opt.scale_mode == "mup_okls"
    assert hyb_mix.matrix_opt.mlp_opt.adamc_wd is True
    assert hyb_mix.matrix_opt.mlp_opt.cautious_wd is True
    # Verify set_lr_scale scales BOTH NorOKLS and NorMuon groups cleanly
    set_lr_scale(hyb_mix, 0.5)
    assert math.isclose(hyb_mix.matrix_opt.attn_opt.param_groups[0]["lr"], 0.5 * 3.5e-2, rel_tol=1e-9)
    assert math.isclose(
        hyb_mix.matrix_opt.mlp_opt.param_groups[0]["lr"],
        0.5 * hyb_mix.matrix_opt.mlp_opt.param_groups[0]["base_lr"],
        rel_tol=1e-9,
    )
    x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    for _ in range(4):
        hyb_mix.zero_grad(set_to_none=True)
        model(x, y).backward()
        resolve = hyb_mix.step_async()
        t = resolve()
        assert set(t.keys()) == set(TIMING_KEYS)
        assert all(math.isfinite(float(v)) for v in t.values())
    sd = hyb_mix.matrix_opt.state_dict()
    hyb_mix.matrix_opt.load_state_dict(sd)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_gen4_channels_last_4d_5d_conv_param_as_2d_and_muon_parity() -> None:
    """Verify zero-copy channels_last 4D/5D param_as_2d and exact NorMuon parity (Triton + fallback)."""
    from second_opt.optimizers.common import is_flat_contiguous, param_as_2d, same_flat_layout
    from second_opt.optimizers.muon import NorMuonOptimizer

    device = _get_device()
    torch.manual_seed(2026)

    # 1. Zero-copy data_ptr parity for 4D channels_last & 5D channels_last_3d
    w4_nchw = torch.randn((32, 16, 3, 3), device=device, dtype=torch.float32)
    w4_nhwc = w4_nchw.clone().contiguous(memory_format=torch.channels_last)
    assert w4_nhwc.is_contiguous(memory_format=torch.channels_last) and not w4_nhwc.is_contiguous()
    assert is_flat_contiguous(w4_nchw) and is_flat_contiguous(w4_nhwc)
    assert not same_flat_layout(w4_nhwc, w4_nchw)
    assert same_flat_layout(w4_nhwc, w4_nhwc.clone())

    v4_nhwc = param_as_2d(w4_nhwc)
    assert v4_nhwc.shape == (32, 16 * 3 * 3)
    assert v4_nhwc.is_contiguous()
    assert v4_nhwc.data_ptr() == w4_nhwc.data_ptr(), "channels_last 4D param_as_2d must be zero-copy!"

    # Ref alignment: NCHW grad aligned to NHWC param matches NHWC grad identically
    g4_nchw = torch.randn_like(w4_nchw)
    g4_nhwc = g4_nchw.clone().contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(param_as_2d(g4_nchw, ref=w4_nhwc), param_as_2d(g4_nhwc))
    torch.testing.assert_close(param_as_2d(g4_nhwc, ref=w4_nchw), param_as_2d(g4_nchw))

    # 5D channels_last_3d zero-copy check
    w5_ncdhw = torch.randn((16, 8, 3, 3, 3), device=device, dtype=torch.float32)
    w5_ndhwc = w5_ncdhw.clone().contiguous(memory_format=torch.channels_last_3d)
    assert w5_ndhwc.is_contiguous(memory_format=torch.channels_last_3d) and not w5_ndhwc.is_contiguous()
    v5_ndhwc = param_as_2d(w5_ndhwc)
    assert v5_ndhwc.shape == (16, 8 * 27) and v5_ndhwc.is_contiguous()
    assert v5_ndhwc.data_ptr() == w5_ndhwc.data_ptr()

    # 2. Exact NorMuon mathematical parity (polar factor O(G Pi) == O(G) Pi is column-perm invariant!)
    # Test BOTH matched NHWC/NHWC (Triton path on CUDA) AND mismatched NHWC param / NCHW grad (fallback)
    for use_triton in ([True, False] if device.type == "cuda" else [False]):
        for grad_is_nhwc in (True, False):
            for cautious in (False, True):
                p_ref = torch.nn.Parameter(w4_nchw.clone())
                p_cl = torch.nn.Parameter(w4_nhwc.clone())
                opt_ref = NorMuonOptimizer(
                    [p_ref],
                    lr=0.02,
                    weight_decay=0.06,
                    scale_mode="mup_okls",
                    mup_gamma=0.5,
                    cautious=cautious,
                    cautious_wd=True,
                    adamc_wd=True,
                    ns_mode="quintic",  # also verifies "quintic" alias == "jordan"
                    use_bf16_ns=False,
                    use_triton=use_triton,
                )
                opt_cl = NorMuonOptimizer(
                    [p_cl],
                    lr=0.02,
                    weight_decay=0.06,
                    scale_mode="mup_okls",
                    mup_gamma=0.5,
                    cautious=cautious,
                    cautious_wd=True,
                    adamc_wd=True,
                    ns_mode="jordan",
                    use_bf16_ns=False,
                    use_triton=use_triton,
                )
                for step_i in range(3):
                    g_step = torch.randn_like(w4_nchw) * 0.05
                    p_ref.grad = g_step.clone()
                    p_cl.grad = (
                        g_step.clone().contiguous(memory_format=torch.channels_last)
                        if grad_is_nhwc
                        else g_step.clone()
                    )
                    opt_ref.step()
                    opt_cl.step()

                assert p_cl.is_contiguous(memory_format=torch.channels_last), (
                    "channels_last memory format must be preserved after step()"
                )
                torch.testing.assert_close(
                    p_cl.detach().contiguous(),
                    p_ref.detach(),
                    rtol=2e-4,
                    atol=2e-4,
                )

    # 3. 5D Conv3d channels_last_3d step parity vs contiguous NCDHW
    p5_ref = torch.nn.Parameter(w5_ncdhw.clone())
    p5_cl = torch.nn.Parameter(w5_ndhwc.clone())
    o5_ref = NorMuonOptimizer([p5_ref], lr=0.01, weight_decay=0.05, cautious_wd=True, use_bf16_ns=False)
    o5_cl = NorMuonOptimizer([p5_cl], lr=0.01, weight_decay=0.05, cautious_wd=True, use_bf16_ns=False)
    g5 = torch.randn_like(w5_ncdhw) * 0.05
    p5_ref.grad = g5.clone()
    p5_cl.grad = g5.clone().contiguous(memory_format=torch.channels_last_3d)
    o5_ref.step()
    o5_cl.step()
    assert p5_cl.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(p5_cl.detach().contiguous(), p5_ref.detach(), rtol=2e-4, atol=2e-4)


def test_gen4_cautious_adamw_aux_conv_normuon_and_normuon_v25_hyb_v2() -> None:
    """Verify C-AdamW+CWD, aux_conv_normuon routing/exclusions, normuon_v25, and hyb_norokls_normuon_v2."""
    from second_opt.model import MatrixParamSpec, ParameterPartition
    from second_opt.optimizers import CompositeMatrixOptimizer, _is_normuon_matrix_spec
    from second_opt.optimizers.common import CautiousAdamW, _CompositeAuxOptimizer, _is_aux_conv_normuon_eligible
    from second_opt.optimizers.muon import NorMuonOptimizer

    device = _get_device()
    torch.manual_seed(77)

    # 1. CautiousAdamW exact parity (Triton vs PyTorch fallback vs manual equations) + caut_cap=2.5 spike guard
    p2d_init = torch.randn((48, 32), device=device, dtype=torch.float32) * 0.3
    p4d_init = torch.randn((32, 16, 3, 3), device=device, dtype=torch.float32).contiguous(
        memory_format=torch.channels_last
    ) * 0.3
    p1d_init = torch.randn((48,), device=device, dtype=torch.float32) * 0.3

    for use_triton in ([True, False] if device.type == "cuda" else [False]):
        p2 = torch.nn.Parameter(p2d_init.clone())
        p4 = torch.nn.Parameter(p4d_init.clone())
        p1 = torch.nn.Parameter(p1d_init.clone())
        opt = CautiousAdamW(
            [p2, p4, p1],
            lr=1e-2,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.1,
            cautious=True,
            cautious_wd=True,
            caut_cap=2.5,
            use_triton=use_triton,
        )
        # Step 1: regular grad; Step 2: opposite-sign spike where almost all coords flip sign -> tests caut_cap=2.5!
        m_ref = [torch.zeros_like(t) for t in (p2d_init, p4d_init, p1d_init)]
        v_ref = [torch.zeros_like(t) for t in (p2d_init, p4d_init, p1d_init)]
        w_ref = [p2d_init.clone(), p4d_init.clone(), p1d_init.clone()]
        for step_i in range(1, 4):
            if step_i == 2:
                # Nearly inverted grad so aligned fraction phi_bar << 1/2.5 -> caut_cap=2.5 MUST clamp scale!
                g2 = -m_ref[0] * 0.05
                g2[0, 0] = m_ref[0][0, 0] * 10.0  # tiny positive fraction
                g4 = -m_ref[1].clone() * 0.05
                g4[0, 0, 0, 0] = m_ref[1][0, 0, 0, 0] * 10.0
                g4 = g4.contiguous(memory_format=torch.channels_last)
                g1 = -m_ref[2] * 0.5
            else:
                g2 = torch.randn_like(p2) * 0.1
                g4 = torch.randn_like(p4).contiguous(memory_format=torch.channels_last) * 0.1
                g1 = torch.randn_like(p1) * 0.1
            p2.grad, p4.grad, p1.grad = g2.clone(), g4.clone(), g1.clone()
            opt.step()

            inv_bc1 = 1.0 / (1.0 - (0.9**step_i))
            inv_bc2 = 1.0 / (1.0 - (0.95**step_i))
            for idx, g_cur in enumerate((g2, g4, g1)):
                m_ref[idx].mul_(0.9).add_(g_cur, alpha=0.1)
                v_ref[idx].mul_(0.95).addcmul_(g_cur, g_cur, value=0.05)
                u = (m_ref[idx] * inv_bc1) / ((v_ref[idx] * inv_bc2).sqrt() + 1e-8)
                if w_ref[idx].ndim >= 2:
                    mask = (u * g_cur) > 0.0
                    phi = mask.float().mean().clamp_min(1e-3)
                    sc = phi.reciprocal().clamp_max(2.5)
                    u_tilde = torch.where(mask, u * sc, torch.zeros_like(u))
                    eff_wd = torch.where((u_tilde * w_ref[idx]) > 0.0, 1.0 - 1e-2 * 0.1, 1.0)
                    w_ref[idx] = w_ref[idx] * eff_wd - 1e-2 * u_tilde
                else:
                    w_ref[idx] = w_ref[idx] * (1.0 - 1e-2 * 0.1) - 1e-2 * u

        torch.testing.assert_close(p2.detach(), w_ref[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p4.detach(), w_ref[1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p1.detach(), w_ref[2], rtol=1e-5, atol=1e-5)
        assert p4.is_contiguous(memory_format=torch.channels_last)

        # state_dict roundtrip
        sd = opt.state_dict()
        p2_b = torch.nn.Parameter(p2.detach().clone())
        p4_b = torch.nn.Parameter(p4.detach().clone())
        p1_b = torch.nn.Parameter(p1.detach().clone())
        opt_b = CautiousAdamW(
            [p2_b, p4_b, p1_b], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1,
            cautious=True, cautious_wd=True, caut_cap=2.5, use_triton=use_triton,
        )
        opt_b.load_state_dict(sd)
        for a, b in ((p2, p2_b), (p4, p4_b), (p1, p1_b)):
            g = torch.randn_like(a) * 0.05
            if a.ndim == 4:
                g = g.contiguous(memory_format=torch.channels_last)
            a.grad, b.grad = g.clone(), g.clone()
        opt.step()
        opt_b.step()
        torch.testing.assert_close(p2_b.detach(), p2.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p4_b.detach(), p4.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(p1_b.detach(), p1.detach(), rtol=1e-5, atol=1e-5)

    # 2. aux_conv_normuon strict inclusion & exclusion contract (including channels_last 4D convs!)
    mat_w = torch.nn.Parameter(torch.randn((64, 64), device=device) * 0.02)
    # Eligible aux tensors (should be promoted when aux_conv_normuon=True)
    p_stem2 = torch.nn.Parameter(torch.randn((128, 64, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.02)
    p_tap = torch.nn.Parameter(torch.randn((64, 128), device=device) * 0.02)
    p_fuse = torch.nn.Parameter(torch.randn((64, 64, 3, 3), device=device).contiguous(memory_format=torch.channels_last) * 0.02)
    p_dmerge = torch.nn.Parameter(torch.randn((128, 64, 2, 2), device=device).contiguous(memory_format=torch.channels_last) * 0.02)
    p_corr = torch.nn.Parameter(torch.randn((64, 128), device=device) * 0.02)
    # Strictly excluded aux tensors (MUST NEVER be orthogonalized!)
    p_rgb = torch.nn.Parameter(torch.randn((64, 3, 3, 3), device=device) * 0.02)
    p_patch = torch.nn.Parameter(torch.randn((64, 16, 4, 4), device=device) * 0.02)
    p_siren_pos = torch.nn.Parameter(torch.randn((64, 3), device=device) * 0.02)
    p_siren_pos._lr_scale = 0.05  # type: ignore[attr-defined]
    p_siren_out = torch.nn.Parameter(torch.randn((64, 64), device=device) * 0.02)
    p_mask_head = torch.nn.Parameter(torch.randn((64, 64, 3, 3), device=device) * 0.02)
    p_aux_head = torch.nn.Parameter(torch.randn((64, 64, 1, 1), device=device) * 0.02)
    p_occ_head = torch.nn.Parameter(torch.randn((64, 64), device=device) * 0.02)
    p_convex = torch.nn.Parameter(torch.randn((64, 64, 1, 1), device=device) * 0.02)
    p_dw = torch.nn.Parameter(torch.randn((64, 1, 3, 3), device=device) * 0.02)
    p_c1d = torch.nn.Parameter(torch.randn((64, 64, 3), device=device) * 0.02)
    p_norm = torch.nn.Parameter(torch.ones((64,), device=device))

    emb_pairs = [
        ("stem.conv2.weight", p_stem2),
        ("decoder.tap_projs.0.weight", p_tap),
        ("decoder.fuse_conv.weight", p_fuse),
        ("delta_merge.weight", p_dmerge),
        ("corr_mlp.0.weight", p_corr),
        ("stem.conv1.weight", p_rgb),
        ("patch_embed.rgb_proj.weight", p_patch),
        ("blocks.0.mixer.kernel_gen.out_linear.weight", p_siren_out),
        ("mask_head.0.weight", p_mask_head),
        ("aux_heads.0.weight", p_aux_head),
        ("occ_head.fc.weight", p_occ_head),
        ("convex_up.weight_net.weight", p_convex),
        ("blocks.0.dwconv.weight", p_dw),
        ("blocks.0.short_conv.weight", p_c1d),
    ]
    for pname, param in emb_pairs[:5]:
        assert _is_aux_conv_normuon_eligible(pname, param), f"Expected eligible: {pname}"
    for pname, param in emb_pairs[5:]:
        assert not _is_aux_conv_normuon_eligible(pname, param), f"Expected excluded: {pname}"

    synth_part = ParameterPartition(
        matrix_params=[MatrixParamSpec(name="blocks.0.mixer.wq.weight", param=mat_w, layer_idx=0, role="wq")],
        embedding_params=emb_pairs,
        norm_params=[
            ("blocks.0.mixer.kernel_gen.pos_linear.weight", p_siren_pos),
            ("blocks.0.norm1.weight", p_norm),
        ],
    )
    sh = build_sharding_plan(synth_part.matrix_params, rank=0, world_size=1)
    hyb_v25 = create_optimizer(
        name="normuon_v25",
        partition=synth_part,
        sharding=sh,
        lr=1.35e-3,
        aux_lr=9e-4,
        weight_decay=0.06,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"conv_normuon": True, "ns_mode": "polar_express"},
    )
    assert isinstance(hyb_v25.matrix_opt, NorMuonOptimizer)
    assert math.isclose(hyb_v25.matrix_opt.mup_gamma, 0.5)
    assert hyb_v25.matrix_opt.adamc_wd is True and hyb_v25.matrix_opt.cautious_wd is True
    assert hyb_v25.matrix_opt.ns_mode == "polar_express"
    assert isinstance(hyb_v25.aux_opt, _CompositeAuxOptimizer)
    aux_adam, aux_conv = hyb_v25.aux_opt.sub_optimizers
    assert isinstance(aux_adam, CautiousAdamW)
    assert isinstance(aux_conv, NorMuonOptimizer)
    promoted_ids = {id(p) for g in aux_conv.param_groups for p in g["params"]}
    assert promoted_ids == {id(p_stem2), id(p_tap), id(p_fuse), id(p_dmerge), id(p_corr)}
    # Check 100% parameter coverage across matrix_opt + aux_opt with zero duplicates
    all_opt_ids = [id(p) for g in hyb_v25.param_groups for p in g["params"]]
    expected_all_ids = {id(mat_w), id(p_siren_pos), id(p_norm)} | {id(p) for _, p in emb_pairs}
    assert len(all_opt_ids) == len(set(all_opt_ids)) and set(all_opt_ids) == expected_all_ids
    # Step with channels_last grads + set_lr_scale
    set_lr_scale(hyb_v25, 0.5)
    for g in hyb_v25.param_groups:
        assert math.isclose(g["lr"], 0.5 * g["base_lr"], rel_tol=1e-9)
    for p in [mat_w, p_siren_pos, p_norm] + [p for _, p in emb_pairs]:
        grad = torch.randn_like(p) * 0.05
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            grad = grad.contiguous(memory_format=torch.channels_last)
        p.grad = grad
    t_v25 = hyb_v25.step()
    assert set(t_v25.keys()) == set(TIMING_KEYS)
    assert p_stem2.is_contiguous(memory_format=torch.channels_last)
    assert all(torch.isfinite(p).all() for p in [mat_w, p_siren_pos, p_norm] + [p for _, p in emb_pairs])

    # 3. HybOpt v2 (`hyb_norokls_normuon_v2`) defaults + Gen 4 family routing (Hymba / DualScale / Corr4D / DeltaGrid v2)
    gen4_specs = [
        # HymbaVOS-Parallel: mixer projections -> NorOKLS, MLP -> NorMuon
        MatrixParamSpec("blocks.0.hyena.h_q.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02), 0, "h_q"),
        MatrixParamSpec("blocks.0.attn.a_q.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02), 0, "a_q"),
        MatrixParamSpec("blocks.0.wo.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02), 0, "wo"),
        MatrixParamSpec("blocks.0.mlp.w1.weight", torch.nn.Parameter(torch.randn(128, 64, device=device) * 0.02), 0, "w1"),
        MatrixParamSpec("blocks.0.mlp.w2.weight", torch.nn.Parameter(torch.randn(64, 128, device=device) * 0.02), 0, "w2"),
        # DualScale / DeltaGrid v2: hi/lo mixers -> NorOKLS, bridges.{w_bu, w_td} -> NorMuon!
        MatrixParamSpec("hi_blocks.0.mixer.wq.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02), 1, "wq"),
        MatrixParamSpec("lo_blocks.0.mixer.wo.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02), 1, "wo"),
        MatrixParamSpec("bridges.0.w_bu.weight", torch.nn.Parameter(torch.randn(128, 64, device=device) * 0.02), 1, "w_bu"),
        MatrixParamSpec("bridges.0.w_td.weight", torch.nn.Parameter(torch.randn(64, 128, device=device) * 0.02), 1, "w_td"),
    ]
    expected_normuon_names = {
        "blocks.0.mlp.w1.weight",
        "blocks.0.mlp.w2.weight",
        "bridges.0.w_bu.weight",
        "bridges.0.w_td.weight",
    }
    for sp in gen4_specs:
        assert _is_normuon_matrix_spec(sp) == (sp.name in expected_normuon_names), sp.name

    gen4_part = ParameterPartition(
        matrix_params=gen4_specs,
        embedding_params=[("decoder.tap_projs.0.weight", torch.nn.Parameter(torch.randn(64, 64, device=device) * 0.02))],
        norm_params=[("norm_f.weight", torch.nn.Parameter(torch.ones(64, device=device)))],
    )
    sh_g4 = build_sharding_plan(gen4_part.matrix_params, rank=0, world_size=1)
    hyb_v2 = create_optimizer(
        name="hyb_norokls_normuon_v2",
        partition=gen4_part,
        sharding=sh_g4,
        lr=0.028,
        aux_lr=9e-4,
        weight_decay=0.1,  # CLI default -> auto-maps to WSD-calibrated 0.020!
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert isinstance(hyb_v2.matrix_opt, CompositeMatrixOptimizer)
    assert isinstance(hyb_v2.aux_opt, CautiousAdamW)
    assert hyb_v2.matrix_opt.attn_opt is not None and hyb_v2.matrix_opt.mlp_opt is not None
    assert hyb_v2.matrix_opt.attn_opt.q_poles == 4
    assert math.isclose(hyb_v2.matrix_opt.attn_opt.param_groups[0]["weight_decay"], 0.020, rel_tol=1e-9)
    assert math.isclose(hyb_v2.matrix_opt.mlp_opt.param_groups[0]["lr"], 1.35e-3, rel_tol=1e-6)
    assert math.isclose(hyb_v2.matrix_opt.mlp_opt.param_groups[0]["weight_decay"], 0.06, rel_tol=1e-9)
    assert math.isclose(hyb_v2.matrix_opt.mlp_opt.mup_gamma, 0.5, rel_tol=1e-9)
    assert len(hyb_v2.matrix_opt.attn_opt.param_groups[0]["params"]) == 5
    assert len(hyb_v2.matrix_opt.mlp_opt.param_groups[0]["params"]) == 4

    for sp in gen4_specs:
        sp.param.grad = torch.randn_like(sp.param) * 0.05
    for _, p in gen4_part.embedding_params + gen4_part.norm_params:
        p.grad = torch.randn_like(p) * 0.05
    t_h2 = hyb_v2.step()
    assert set(t_h2.keys()) == set(TIMING_KEYS)
    assert all(torch.isfinite(sp.param).all() for sp in gen4_specs)

    # 3b. HybOpt v2 with aux_conv_normuon=True + mlp_ns_mode="polar_express" (Gen 4C readiness)
    gen4_conv_part = ParameterPartition(
        matrix_params=gen4_specs,
        embedding_params=[
            ("decoder.fuse_conv.weight", torch.nn.Parameter(torch.randn(64, 64, 3, 3, device=device).contiguous(memory_format=torch.channels_last) * 0.02)),
            ("decoder.tap_projs.0.weight", torch.nn.Parameter(torch.randn(64, 128, device=device) * 0.02)),
            ("mask_head.0.weight", torch.nn.Parameter(torch.randn(64, 64, 3, 3, device=device) * 0.02)),
        ],
        norm_params=[("norm_f.weight", torch.nn.Parameter(torch.ones(64, device=device)))],
    )
    hyb_v2_pe = create_optimizer(
        name="hyb_norokls_normuon_v2",
        partition=gen4_conv_part,
        sharding=sh_g4,
        lr=0.028,
        aux_lr=9e-4,
        weight_decay=0.020,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"aux_conv_normuon": True, "mlp_ns_mode": "polar_express"},
    )
    assert isinstance(hyb_v2_pe.matrix_opt, CompositeMatrixOptimizer)
    assert hyb_v2_pe.matrix_opt.mlp_opt is not None
    assert hyb_v2_pe.matrix_opt.mlp_opt.ns_mode == "polar_express"
    assert isinstance(hyb_v2_pe.aux_opt, _CompositeAuxOptimizer)
    h_aux_adam, h_aux_conv = hyb_v2_pe.aux_opt.sub_optimizers
    assert isinstance(h_aux_adam, CautiousAdamW)
    assert isinstance(h_aux_conv, NorMuonOptimizer) and h_aux_conv.ns_mode == "polar_express"
    assert {id(p) for g in h_aux_conv.param_groups for p in g["params"]} == {
        id(gen4_conv_part.embedding_params[0][1]),
        id(gen4_conv_part.embedding_params[1][1]),
    }
    for sp in gen4_specs:
        sp.param.grad = torch.randn_like(sp.param) * 0.05
    for _, p in gen4_conv_part.embedding_params + gen4_conv_part.norm_params:
        g = torch.randn_like(p) * 0.05
        if p.ndim == 4 and p.is_contiguous(memory_format=torch.channels_last):
            g = g.contiguous(memory_format=torch.channels_last)
        p.grad = g
    t_h2_pe = hyb_v2_pe.step()
    assert set(t_h2_pe.keys()) == set(TIMING_KEYS)
    assert gen4_conv_part.embedding_params[0][1].is_contiguous(memory_format=torch.channels_last)
    assert all(torch.isfinite(p).all() for _, p in gen4_conv_part.embedding_params)

    # 4. Verify backward compatibility of normuon_v2 & hyb_norokls_normuon defaults
    hyb_v1 = create_optimizer(
        name="hyb_norokls_normuon",
        partition=gen4_part,
        sharding=sh_g4,
        lr=3.5e-2,
        aux_lr=6e-4,
        weight_decay=0.1,
        embed_weight_decay=0.02,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert isinstance(hyb_v1.aux_opt, torch.optim.AdamW)
    assert hyb_v1.matrix_opt.attn_opt.q_poles == 6
    assert math.isclose(hyb_v1.matrix_opt.mlp_opt.param_groups[0]["weight_decay"], 0.20)
    assert math.isclose(hyb_v1.matrix_opt.mlp_opt.mup_gamma, 1.0)
