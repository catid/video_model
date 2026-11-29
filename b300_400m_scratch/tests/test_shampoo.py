"""Unit tests and single-GPU 530M-shape benchmark for Standard and Fast "It Cancels" Shampoo."""

from __future__ import annotations

import math

import pytest
import torch

from second_opt.distributed import build_sharding_plan
from second_opt.model import LlamaLM, ModelConfig, partition_parameters
from second_opt.optimizers.common import DeferredTimingDict, exact_eigh_power
from second_opt.optimizers.it_cancels import apply_poles_left, apply_poles_right
from second_opt.optimizers.shampoo import ShampooOptimizer, sample_rademacher_sketch
from second_opt.train import TIMING_KEYS, create_optimizer, lr_multiplier, set_lr_scale


def _get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. Unbiasedness of Rank-k Rademacher Gradient Sketches (Spec 8.2 Invariant #3)
# =============================================================================


def test_rademacher_sketch_unbiasedness() -> None:
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(2026)

    # 2D rectangular gradient (48 x 32) with realistic decaying singular-value spectrum
    m, n, k, n_draws = 48, 32, 4, 2000
    u_raw = torch.randn((m, n), device=device, dtype=torch.float32, generator=gen)
    v_raw = torch.randn((n, n), device=device, dtype=torch.float32, generator=gen)
    q_u, _ = torch.linalg.qr(u_raw)
    q_v, _ = torch.linalg.qr(v_raw)
    svals = torch.logspace(0.0, -1.0, n, device=device, dtype=torch.float32)
    G = (q_u * svals.unsqueeze(0)) @ q_v.T
    exact_L = G @ G.T
    exact_R = G.T @ G

    est_L = torch.zeros_like(exact_L)
    est_R = torch.zeros_like(exact_R)
    rel_err_L_500 = 0.0
    for draw_idx in range(1, n_draws + 1):
        z_l, z_r = sample_rademacher_sketch(G, sketch_rank=k, generator=gen)
        assert z_l.shape == (m, k) and z_r.shape == (n, k)
        est_L.addmm_(z_l, z_l.T)
        est_R.addmm_(z_r, z_r.T)
        if draw_idx == 500:
            rel_err_L_500 = float(((est_L / 500.0) - exact_L).norm() / exact_L.norm())
    est_L.div_(n_draws)
    est_R.div_(n_draws)

    rel_err_L = float((est_L - exact_L).norm() / exact_L.norm())
    rel_err_R = float((est_R - exact_R).norm() / exact_R.norm())
    assert rel_err_L < 0.05, f"Left Rademacher sketch rel error {rel_err_L:.4f} >= 5%"
    assert rel_err_R < 0.05, f"Right Rademacher sketch rel error {rel_err_R:.4f} >= 5%"
    assert rel_err_L < rel_err_L_500, "Sketch error should decrease with more draws (O(1/sqrt(N*k)))"

    # Batched 3D isotropic Gaussian gradient (4 x 16 x 12)
    G_b = torch.randn((4, 16, 12), device=device, dtype=torch.float32, generator=gen)
    exact_Lb = torch.bmm(G_b, G_b.mT)
    exact_Rb = torch.bmm(G_b.mT, G_b)
    est_Lb = torch.zeros_like(exact_Lb)
    est_Rb = torch.zeros_like(exact_Rb)
    for _ in range(n_draws):
        z_lb, z_rb = sample_rademacher_sketch(G_b, sketch_rank=k, generator=gen)
        assert z_lb.shape == (4, 16, k) and z_rb.shape == (4, 12, k)
        est_Lb.baddbmm_(z_lb, z_lb.mT)
        est_Rb.baddbmm_(z_rb, z_rb.mT)
    est_Lb.div_(n_draws)
    est_Rb.div_(n_draws)

    rel_err_Lb = float((est_Lb - exact_Lb).norm() / exact_Lb.norm())
    rel_err_Rb = float((est_Rb - exact_Rb).norm() / exact_Rb.norm())
    assert rel_err_Lb < 0.05, f"Batched left sketch rel error {rel_err_Lb:.4f} >= 5%"
    assert rel_err_Rb < 0.05, f"Batched right sketch rel error {rel_err_Rb:.4f} >= 5%"


# =============================================================================
# 2. Step-1 Exact Warm Start, Upper-Triangle Zero Invariant, SPD Descent & Seed
# =============================================================================


@pytest.mark.parametrize("q_poles", [4, 6])
@pytest.mark.parametrize("alpha", [0.25, 0.5])
def test_shampoo_warmstart_invariants_and_spd_descent(q_poles: int, alpha: float) -> None:
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(7)
    W_eigh = torch.nn.Parameter(torch.randn((24, 16), device=device, generator=gen))
    W_fast = torch.nn.Parameter(W_eigh.detach().clone())

    opt_eigh = ShampooOptimizer(
        [W_eigh], lr=1e-3, alpha=alpha, decomp_mode="eigh", update_freq=1, weight_decay=0.0
    )
    opt_fast = ShampooOptimizer(
        [W_fast],
        lr=1e-3,
        alpha=alpha,
        decomp_mode="it_cancels",
        q_poles=q_poles,
        sketch_rank=4,
        refresh_freq=25,
        weight_decay=0.0,
        seed=99,
    )

    # Step 1: exact warm start L_1 = G_1 G_1^T, R_1 = G_1^T G_1
    G1 = torch.randn((24, 16), device=device, generator=gen)
    W_eigh.grad = G1.clone()
    W_fast.grad = G1.clone()
    t_eigh = opt_eigh.step()
    t_fast = opt_fast.step()

    for tdict in (t_eigh, t_fast):
        assert set(tdict.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
        assert all(v >= 0.0 and math.isfinite(v) for v in tdict.values())

    torch.testing.assert_close(opt_eigh.state[W_eigh]["L"], G1 @ G1.T, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_eigh.state[W_eigh]["R"], G1.T @ G1, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_fast.state[W_fast]["L"], G1 @ G1.T, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(opt_fast.state[W_fast]["R"], G1.T @ G1, rtol=1e-5, atol=1e-5)

    # Run through a full 25-step cycle + refresh at step 26
    for step_idx in range(2, 28):
        G = torch.randn((24, 16), device=device, generator=gen)
        W_fast.grad = G
        opt_fast.step()

        P_L = opt_fast.state[W_fast]["P_L"]  # (q, 24, 24)
        P_R = opt_fast.state[W_fast]["P_R"]  # (q, 16, 16)
        assert torch.isfinite(P_L).all() and torch.isfinite(P_R).all()
        # Strict bitwise zero upper triangle
        assert torch.all(torch.triu(P_L, diagonal=1) == 0.0), f"Upper tri nonzero at step {step_idx}"
        assert torch.all(torch.triu(P_R, diagonal=1) == 0.0), f"Upper tri nonzero at step {step_idx}"

    # Verify reconstructed rational operator is SPD, gives descent direction, and matches exact eigh
    plan = opt_fast._group_plans[0]
    mb = plan.matrix_buckets[0]
    _, weights, c0 = opt_fast._get_poles(alpha, device)
    beta2 = 0.95
    eta_l = float(mb.left_bucket.s0[0].item()) ** (-alpha) * (beta2 ** (-alpha * mb.left_bucket.dt))
    eta_r = float(mb.right_bucket.s0[0].item()) ** (-alpha) * (beta2 ** (-alpha * mb.right_bucket.dt))

    probe = torch.randn((24, 16), device=device, generator=gen)
    y = apply_poles_left(opt_fast.state[W_fast]["P_L"], weights, c0, probe, scale=eta_l)
    u = apply_poles_right(opt_fast.state[W_fast]["P_R"], weights, c0, y, scale=eta_r)
    assert float((probe * u).sum().item()) > 0.0, "Preconditioned direction must be a descent direction"

    # Compare materialized rational operator against exact eigh on tracked L_t (shifted by lmin*s0)
    eye_l = torch.eye(24, device=device, dtype=torch.float32)
    rat_L = apply_poles_left(opt_fast.state[W_fast]["P_L"], weights, c0, eye_l, scale=eta_l)
    L_t = opt_fast.state[W_fast]["L"]
    eff_shift = (beta2 ** mb.left_bucket.dt) * float(mb.left_bucket.s0[0].item()) * opt_fast.lmin
    exact_L_pow = exact_eigh_power(L_t, -alpha, eps=eff_shift)
    rel_err = float((rat_L - exact_L_pow).norm() / exact_L_pow.norm())
    tol = 0.025 if q_poles == 4 else 0.005
    assert rel_err < tol, f"Rational L^(-{alpha}) (q={q_poles}) rel err {rel_err:.4f} >= {tol}"


def test_shampoo_deterministic_seed_reproducibility() -> None:
    """Identical seeds produce bit-identical trajectories (critical for replicated DDP)."""
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(123)
    w0 = [
        torch.randn((32, 32), device=device, generator=gen),
        torch.randn((48, 32), device=device, generator=gen),
    ]
    p1 = [torch.nn.Parameter(t.clone()) for t in w0]
    p2 = [torch.nn.Parameter(t.clone()) for t in w0]

    opt1 = ShampooOptimizer(p1, lr=1e-2, decomp_mode="it_cancels", refresh_freq=10, seed=777)
    opt2 = ShampooOptimizer(p2, lr=1e-2, decomp_mode="it_cancels", refresh_freq=10, seed=777)

    for _ in range(25):
        grads = [torch.randn(t.shape, device=device, generator=gen) for t in w0]
        for a, b, g in zip(p1, p2, grads):
            a.grad = g.clone()
            b.grad = g.clone()
        opt1.step()
        opt2.step()

    for a, b in zip(p1, p2):
        assert torch.equal(a.data, b.data), "Seeded shampoo_fast runs must be bit-identical"


def test_shampoo_arbitrary_shapes_and_edge_cases() -> None:
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(55)
    shapes = [(1, 8), (8, 1), (17, 29), (29, 17), (16, 16), (16, 16)]
    params = [torch.nn.Parameter(torch.randn(s, device=device, generator=gen)) for s in shapes]
    opt = ShampooOptimizer(params, lr=1e-3, decomp_mode="it_cancels", refresh_freq=10, seed=11)

    # Step with all grads None -> safe no-op
    t0 = opt.step()
    assert t0 == {"stats_ms": 0.0, "decomp_ms": 0.0, "apply_ms": 0.0}

    # Step 1 with all-zero gradients -> tests degenerate anchor guard & zero-vector safety
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    for p in params:
        assert torch.isfinite(p.data).all()

    # Steps 2..15 with normal gradients (triggers degenerate anchor recovery on step 2)
    for _ in range(14):
        for p in params:
            p.grad = torch.randn(p.shape, device=device, generator=gen)
        opt.step()
        for p in params:
            assert torch.isfinite(p.data).all()

    # Partial grad=None step: param[0] has no grad and must remain untouched
    p0_before = params[0].data.clone()
    params[0].grad = None
    for p in params[1:]:
        p.grad = torch.randn(p.shape, device=device, generator=gen)
    opt.step()
    assert torch.equal(params[0].data, p0_before)
    for p in params:
        assert torch.isfinite(p.data).all()

    # Validation errors on non-2D params or invalid mode
    with pytest.raises(ValueError, match="2D"):
        ShampooOptimizer([torch.nn.Parameter(torch.ones(16, device=device))])
    with pytest.raises(ValueError, match="decomp_mode"):
        ShampooOptimizer([torch.nn.Parameter(torch.ones((4, 4), device=device))], decomp_mode="svd")
    with pytest.raises(ValueError, match="update_freq=1"):
        ShampooOptimizer(
            [torch.nn.Parameter(torch.ones((4, 4), device=device))],
            decomp_mode="it_cancels",
            update_freq=5,
        )


# =============================================================================
# 3. Ill-Conditioned 32x32 Quadratic Convergence (Spec 8.2 Invariant #5)
# =============================================================================


def _make_ill_conditioned_spd(dim: int, kappa: float, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((dim, dim), dtype=torch.float64, generator=g)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, math.log10(kappa), dim, dtype=torch.float64)
    H = (Q * eigs.unsqueeze(0)) @ Q.T
    H = 0.5 * (H + H.T)
    return H.to(device=device, dtype=torch.float32)


def _run_quadratic_experiment(
    H_L: torch.Tensor,
    H_R: torch.Tensor,
    W_star: torch.Tensor,
    W_init: torch.Tensor,
    *,
    decomp_mode: str,
    update_freq: int,
    steps: int = 150,
    peak_lr: float = 0.35,
) -> tuple[float, float]:
    W = torch.nn.Parameter(W_init.clone())
    opt = ShampooOptimizer(
        [W],
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1e-6,
        eps_graft=1e-8,
        weight_decay=0.0,
        alpha=0.25,
        decomp_mode=decomp_mode,
        update_freq=update_freq,
        refresh_freq=25,
        q_poles=4,
        sketch_rank=4,
        seed=42,
    )

    def _loss_fn(mat: torch.Tensor) -> torch.Tensor:
        diff = mat - W_star
        return 0.5 * torch.sum(diff * (H_L @ diff @ H_R))

    init_loss = float(_loss_fn(W).item())
    final_loss = init_loss
    for step_idx in range(steps):
        # Smooth cosine decay to 0.005 * peak_lr so Adam grafting settles cleanly to W_star
        progress = step_idx / max(1, steps - 1)
        scale = 0.005 + 0.995 * 0.5 * (1.0 + math.cos(math.pi * progress))
        opt.param_groups[0]["lr"] = peak_lr * scale

        opt.zero_grad(set_to_none=True)
        loss = _loss_fn(W)
        val = float(loss.item())
        assert math.isfinite(val), f"Non-finite loss at step {step_idx} ({decomp_mode})"
        loss.backward()
        opt.step()
        final_loss = float(_loss_fn(W).item())
        assert math.isfinite(final_loss), f"Non-finite loss after step {step_idx} ({decomp_mode})"

    return init_loss, final_loss


def test_ill_conditioned_32x32_quadratic_convergence() -> None:
    """Spec 8.2 Invariant #5: 32x32 quadratic, kappa(H_L)=kappa(H_R)=1e2 => kappa=1e4, 150 steps."""
    device = _get_device()
    H_L = _make_ill_conditioned_spd(32, kappa=100.0, device=device, seed=101)
    H_R = _make_ill_conditioned_spd(32, kappa=100.0, device=device, seed=202)
    g = torch.Generator(device="cpu").manual_seed(303)
    W_star = torch.randn((32, 32), dtype=torch.float32, generator=g).to(device)
    W_init = torch.randn((32, 32), dtype=torch.float32, generator=g).to(device)

    init_e1, final_e1 = _run_quadratic_experiment(
        H_L, H_R, W_star, W_init, decomp_mode="eigh", update_freq=1, steps=150
    )
    init_e10, final_e10 = _run_quadratic_experiment(
        H_L, H_R, W_star, W_init, decomp_mode="eigh", update_freq=10, steps=150
    )
    init_fast, final_fast = _run_quadratic_experiment(
        H_L, H_R, W_star, W_init, decomp_mode="it_cancels", update_freq=1, steps=150
    )

    assert init_e1 == pytest.approx(init_fast)
    ratio_e1 = final_e1 / init_e1
    ratio_e10 = final_e10 / init_e10
    ratio_fast = final_fast / init_fast

    print(
        f"\n[32x32 kappa=1e4 Quadratic, 150 steps]\n"
        f"  shampoo_eigh (T=1) : {init_e1:.3e} -> {final_e1:.3e} (reduction {(1-ratio_e1)*100:.4f}%)\n"
        f"  shampoo_eigh (T=10): {init_e10:.3e} -> {final_e10:.3e} (reduction {(1-ratio_e10)*100:.4f}%)\n"
        f"  shampoo_fast (T=1) : {init_fast:.3e} -> {final_fast:.3e} (reduction {(1-ratio_fast)*100:.4f}%)"
    )

    assert ratio_e1 < 1e-3, f"shampoo_eigh(T=1) failed >99.9% reduction: ratio={ratio_e1:.4e}"
    assert ratio_e10 < 1e-3, f"shampoo_eigh(T=10) failed >99.9% reduction: ratio={ratio_e10:.4e}"
    assert ratio_fast < 1e-3, f"shampoo_fast(T=1) failed >99.9% reduction: ratio={ratio_fast:.4e}"

    # Fast variant must match exact baseline within 1.5x (or beat it!)
    assert final_fast <= 1.5 * final_e1, (
        f"shampoo_fast final loss {final_fast:.4e} exceeded 1.5x shampoo_eigh(T=1) {final_e1:.4e}"
    )
    assert final_e1 <= 1.5 * final_fast or final_fast < 1e-5 * init_fast


# =============================================================================
# 4. Registry Integration Test with `second_opt.train.create_optimizer`
# =============================================================================


@pytest.mark.parametrize(
    ("opt_name", "opt_kwargs", "expected_mode", "expected_uf"),
    [
        ("shampoo_eigh", {}, "eigh", 10),
        ("shampoo_eigh", {"update_freq": 1}, "eigh", 1),
        ("shampoo_fast", {}, "it_cancels", 1),
        ("shampoo_fast", {"q_poles": 6, "refresh_freq": 10, "sketch_rank": 2}, "it_cancels", 1),
    ],
)
def test_registry_integration_tiny_llama(
    opt_name: str,
    opt_kwargs: dict[str, object],
    expected_mode: str,
    expected_uf: int,
) -> None:
    device = _get_device()
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)

    opt = create_optimizer(
        opt_name,
        part,
        sharding,
        lr=1e-3,
        aux_lr=5e-4,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs=opt_kwargs,
    )

    assert isinstance(opt.matrix_opt, ShampooOptimizer)
    assert opt.matrix_opt.decomp_mode == expected_mode
    assert opt.matrix_opt.update_freq == expected_uf

    # Verify LR scheduler scales both matrix and aux groups
    scale = lr_multiplier(step=2, total_steps=10, warmup_steps=5, min_lr_ratio=0.1)
    cur_lr = set_lr_scale(opt, scale)
    assert cur_lr == pytest.approx(1e-3 * scale)
    assert opt.aux_opt is not None
    assert opt.aux_opt.param_groups[0]["lr"] == pytest.approx(5e-4 * scale)

    emb_before = model.tok_emb.weight.detach().clone()
    w0_before = part.matrix_params[0].param.detach().clone()

    x = torch.randint(0, cfg.vocab_size, (2, 32), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 32), device=device)

    losses = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        timings = opt.step()
        assert set(timings.keys()) == set(TIMING_KEYS)
        assert all(v >= 0.0 and math.isfinite(v) for v in timings.values())
        assert set(opt.matrix_opt.last_step_timings.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}

    # Confirm loss decreases and both 2D matrix params AND aux params (embeddings) actually updated!
    assert losses[-1] < losses[0], f"Tiny Llama loss did not decrease: {losses}"
    assert not torch.equal(model.tok_emb.weight.detach(), emb_before), "Aux AdamW did not step!"
    assert not torch.equal(part.matrix_params[0].param.detach(), w0_before), "Shampoo did not step!"

    # Also verify ZeRO-1 sharded ownership selection (rank 0 of 2 owns half the matrices)
    sharding_2 = build_sharding_plan(part.matrix_params, rank=0, world_size=2)
    opt_sharded = create_optimizer(
        opt_name,
        part,
        sharding_2,
        lr=1e-3,
        aux_lr=5e-4,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=True,
        kwargs=opt_kwargs,
    )
    assert isinstance(opt_sharded.matrix_opt, ShampooOptimizer)
    assert len(opt_sharded.matrix_opt.param_groups[0]["params"]) == len(sharding_2.owned_params)
    assert len(sharding_2.owned_params) == len(part.matrix_params) // 2


# =============================================================================
# 5. Single-GPU 14-Matrix Llama-530M Step Timing Benchmark
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for 530M GPU timing benchmark")
def test_shampoo_530m_14_matrix_gpu_benchmark() -> None:
    """Compare shampoo_eigh(T=1) vs shampoo_eigh(T=10) vs shampoo_fast(T=1) on 14 530M matrices."""
    device = torch.device("cuda:0")
    shapes_14 = (
        [(1536, 1536)] * 8
        + [(4096, 1536)] * 4
        + [(1536, 4096)] * 2
    )
    gen = torch.Generator(device=device).manual_seed(42)

    # Pre-generate realistic FP32 gradients (reused across variants for fair comparison)
    grad_pool = [
        [torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 1e-2 for s in shapes_14]
        for _ in range(4)
    ]

    def _bench_variant(
        *,
        decomp_mode: str,
        update_freq: int,
        warmup_steps: int,
        measure_steps: int,
        refresh_freq: int = 25,
    ) -> dict[str, float]:
        params = [
            torch.nn.Parameter(torch.randn(s, device=device, dtype=torch.float32, generator=gen) * 0.02)
            for s in shapes_14
        ]
        opt = ShampooOptimizer(
            params,
            lr=3e-4,
            betas=(0.9, 0.95),
            eps=1e-6,
            weight_decay=0.1,
            alpha=0.25,
            decomp_mode=decomp_mode,
            update_freq=update_freq,
            refresh_freq=refresh_freq,
            q_poles=4,
            sketch_rank=4,
            seed=42,
        )

        # Verify shape bucketing produces exactly 2 factor buckets (22x1536 and 6x4096)
        for step_idx in range(warmup_steps):
            grads = grad_pool[step_idx % len(grad_pool)]
            for p, g in zip(params, grads):
                p.grad = g
            tdict = opt.step()
            assert set(tdict.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
            assert all(v >= 0.0 for v in tdict.values())
            assert opt.last_step_timings == tdict

        plan = opt._group_plans[0]
        dim_summary = sorted((db.dim, db.count) for db in plan.dim_buckets)
        assert dim_summary == [(1536, 22), (4096, 6)], f"Unexpected dim buckets: {dim_summary}"

        stats_list: list[float] = []
        decomp_list: list[float] = []
        apply_list: list[float] = []
        for step_idx in range(measure_steps):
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
        mean_total = mean_stats + mean_decomp + mean_apply

        out = {
            "stats_ms": mean_stats,
            "decomp_ms": mean_decomp,
            "apply_ms": mean_apply,
            "total_ms": mean_total,
            "max_decomp_ms": max(decomp_list),
            "min_decomp_ms": min(decomp_list),
        }
        del opt, params
        torch.cuda.empty_cache()
        return out

    # Match train.py runtime environment (TF32 enabled globally; Cholesky/eigh disable TF32 internally).
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        # Warmup aligns cleanly to full refresh/update periods for exact amortized measurements:
        # - eigh(T=1): 2 warmup + 5 measured steps (every step runs eigh)
        # - eigh(T=10): 10 warmup + 20 measured steps (2 full 10-step cycles -> exactly 2 eigh calls)
        # - it_cancels(q_ref=25): 25 warmup + 50 measured steps (2 full 25-step cycles -> 2 refreshes + 48 steady)
        res_e1 = _bench_variant(decomp_mode="eigh", update_freq=1, warmup_steps=2, measure_steps=5)
        res_e10 = _bench_variant(decomp_mode="eigh", update_freq=10, warmup_steps=10, measure_steps=20)
        res_fast = _bench_variant(
            decomp_mode="it_cancels", update_freq=1, warmup_steps=25, measure_steps=50, refresh_freq=25
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    spd_total_vs_e1 = res_e1["total_ms"] / res_fast["total_ms"]
    spd_total_vs_e10 = res_e10["total_ms"] / res_fast["total_ms"]
    spd_decomp_vs_e1 = res_e1["decomp_ms"] / res_fast["decomp_ms"]
    spd_decomp_vs_e10 = res_e10["decomp_ms"] / res_fast["decomp_ms"]

    print(
        f"\n[Single-GPU 14-Matrix Llama-530M Shampoo Benchmark ({torch.cuda.get_device_name(0)})]\n"
        f"  shampoo_eigh (T=1)      : total={res_e1['total_ms']:7.2f} ms "
        f"(stats={res_e1['stats_ms']:5.2f}, decomp={res_e1['decomp_ms']:7.2f}, apply={res_e1['apply_ms']:5.2f})\n"
        f"  shampoo_eigh (T=10)     : total={res_e10['total_ms']:7.2f} ms "
        f"(stats={res_e10['stats_ms']:5.2f}, decomp={res_e10['decomp_ms']:7.2f}, apply={res_e10['apply_ms']:5.2f})\n"
        f"  shampoo_fast (T=1,q=4)  : total={res_fast['total_ms']:7.2f} ms "
        f"(stats={res_fast['stats_ms']:5.2f}, decomp={res_fast['decomp_ms']:7.2f} "
        f"[steady~{res_fast['min_decomp_ms']:.2f}, refresh~{res_fast['max_decomp_ms']:.2f}], "
        f"apply={res_fast['apply_ms']:5.2f})\n"
        f"  Speedup vs eigh(T=1)    : total={spd_total_vs_e1:6.1f}x, decomp={spd_decomp_vs_e1:6.1f}x\n"
        f"  Speedup vs eigh(T=10)   : total={spd_total_vs_e10:6.1f}x, decomp={spd_decomp_vs_e10:6.1f}x"
    )

    assert spd_total_vs_e1 > 20.0, f"Expected >20x total speedup vs eigh(T=1), got {spd_total_vs_e1:.2f}x"
    assert spd_decomp_vs_e1 > 40.0, f"Expected >40x decomp speedup vs eigh(T=1), got {spd_decomp_vs_e1:.2f}x"
    assert spd_total_vs_e10 > 2.5, f"Expected >2.5x total speedup vs eigh(T=10), got {spd_total_vs_e10:.2f}x"
    assert spd_decomp_vs_e10 > 5.0, f"Expected >5x decomp speedup vs eigh(T=10), got {spd_decomp_vs_e10:.2f}x"


def test_shampoo_cudagraph_parity_and_bug_regressions() -> None:
    """Verify CUDA-graph vs eager parity, per-slice degenerate guard, BF16 WD, and profile_timings=False."""
    device = _get_device()
    gen = torch.Generator(device=device).manual_seed(321)
    w_init = [torch.randn((32, 32), device=device, generator=gen) * 0.05 for _ in range(2)]
    grad_seq = [
        [torch.randn((32, 32), device=device, generator=gen) * 0.1 for _ in range(2)]
        for _ in range(8)
    ]

    # 1. CUDA-graph vs eager parity across dynamic cosine LR schedule
    final_weights = []
    for use_cg in (False, True):
        ps = [torch.nn.Parameter(t.clone()) for t in w_init]
        opt = ShampooOptimizer(
            ps, lr=1e-2, decomp_mode="it_cancels", refresh_freq=25, seed=77, use_cudagraph=use_cg
        )
        for s_i, gs in enumerate(grad_seq):
            opt.param_groups[0]["lr"] = 1e-2 * (1.0 - 0.08 * s_i)
            for p, g in zip(ps, gs):
                p.grad = g.clone()
            opt.step()
        final_weights.append([p.detach().clone() for p in ps])
    for a, b in zip(final_weights[0], final_weights[1]):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)

    # 2. Per-slice degenerate anchor guard: 1 permanently-grad=None param must NOT cause infinite refresh!
    p_active = torch.nn.Parameter(torch.randn((16, 16), device=device, generator=gen))
    p_frozen = torch.nn.Parameter(torch.randn((16, 16), device=device, generator=gen))
    opt_deg = ShampooOptimizer(
        [p_active, p_frozen], lr=1e-3, decomp_mode="it_cancels", refresh_freq=25, seed=11
    )
    for _ in range(5):
        p_active.grad = torch.randn((16, 16), device=device, generator=gen)
        p_frozen.grad = None
        opt_deg.step()
    plan = opt_deg._group_plans[0]
    assert plan.dim_buckets[0].dt == 4, (
        f"Expected dt=4 after 5 steps with 1 frozen param, got dt={plan.dim_buckets[0].dt}"
    )

    # 3. profile_timings=False returns zero dict cleanly
    p_nt = torch.nn.Parameter(torch.randn((16, 16), device=device, generator=gen))
    opt_nt = ShampooOptimizer(
        [p_nt], lr=1e-3, decomp_mode="it_cancels", profile_timings=False, seed=11
    )
    p_nt.grad = torch.randn((16, 16), device=device, generator=gen)
    t_nt = opt_nt.step()
    assert t_nt == {"stats_ms": 0.0, "decomp_ms": 0.0, "apply_ms": 0.0}

    # 4. Lazy DeferredTimingDict: zero CUDA sync during step() / key membership checks; resolves on value read
    if device.type == "cuda":
        p_lz = torch.nn.Parameter(torch.randn((64, 64), device=device, generator=gen))
        opt_lz = ShampooOptimizer(
            [p_lz], lr=1e-3, decomp_mode="it_cancels", profile_timings=True, seed=11
        )
        p_lz.grad = torch.randn((64, 64), device=device, generator=gen)
        t_lz = opt_lz.step()
        assert isinstance(t_lz, DeferredTimingDict)
        assert isinstance(t_lz, dict)
        assert "aux_ms" not in t_lz
        assert set(t_lz.keys()) == {"stats_ms", "decomp_ms", "apply_ms"}
        assert not t_lz.is_resolved, "Key checks must NOT trigger premature CUDA sync"
        total_ms = t_lz["stats_ms"] + t_lz["decomp_ms"] + t_lz["apply_ms"]
        assert t_lz.is_resolved and total_ms > 0.0 and math.isfinite(total_ms)


def test_shampoo_lm_head_zero_init_exits_degenerate_cleanly() -> None:
    """Verify shampoo_fast exits Step-1 degenerate state on Step 2 under --lm-head-zero-init."""
    device = _get_device()
    torch.manual_seed(42)
    cfg = ModelConfig.from_preset("tiny")
    cfg.qk_norm = True
    cfg.tie_embeddings = False
    cfg.lm_head_zero_init = True
    model = LlamaLM(cfg).to(device)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    opt = create_optimizer(
        "shampoo_fast",
        part,
        sharding,
        lr=1.5e-3,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"refresh_freq": 25, "seed": 42},
    )

    x = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
    y = torch.roll(x, shifts=-1, dims=1)
    losses: list[float] = []
    for step_i in range(1, 7):
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step_i == 2:
            # Must exit degenerate anchor immediately on Step 2 (first real gradients!)
            plan = opt.matrix_opt._group_plans[0]
            assert all(not db.has_degenerate_anchor for db in plan.dim_buckets)

    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0], f"shampoo_fast did not decrease loss: {losses}"
    plan = opt.matrix_opt._group_plans[0]
    assert all(db.dt == 4 for db in plan.dim_buckets), (
        f"Expected dt=4 across all dim buckets (zero repeated refreshes), got {[db.dt for db in plan.dim_buckets]}"
    )


def test_shampoo_exact_cov_tracking_ortho_sketch_and_gqa_cudagraphs() -> None:
    """Verify Shampoo exact_cov_tracking=True, sketch_mode='ortho', k=8, GQA shapes, and CUDA Graph parity."""
    dev = _get_device()
    torch.manual_seed(88)

    # 1. Exact covariance tracking accuracy: L_t, R_t match exact full-rank G G^T / G^T G EMA
    w = torch.nn.Parameter(torch.randn((64, 96), device=dev) * 0.05)
    opt = ShampooOptimizer(
        [w],
        lr=1e-2,
        betas=(0.9, 0.95),
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        refresh_freq=25,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        use_bf16_apply=False,
        use_cudagraph=False,
    )
    g0 = torch.randn((64, 96), device=dev) * 0.1
    w.grad = g0
    opt.step()
    L0 = opt.state[w]["L"].clone()
    R0 = opt.state[w]["R"].clone()
    g1 = torch.randn((64, 96), device=dev) * 0.1
    w.grad = g1
    opt.step()
    torch.testing.assert_close(
        opt.state[w]["L"], 0.95 * L0 + 0.05 * (g1 @ g1.T), rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(
        opt.state[w]["R"], 0.95 * R0 + 0.05 * (g1.T @ g1), rtol=1e-4, atol=1e-5
    )

    # 2. GQA rectangular shapes + CUDA Graph parity
    if dev.type == "cuda":
        gqa_shapes = [(64, 256), (128, 256), (192, 256), (256, 192)]
        w_inits = [torch.randn(s, device=dev) * 0.05 for s in gqa_shapes]
        grad_seq = [[torch.randn(s, device=dev) * 0.1 for s in gqa_shapes] for _ in range(6)]
        outs = []
        for use_cg in (False, True):
            ps = [torch.nn.Parameter(wi.clone()) for wi in w_inits]
            o = ShampooOptimizer(
                ps,
                lr=1e-2,
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=25,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                seed=123,
                use_cudagraph=use_cg,
            )
            for s_i, gs in enumerate(grad_seq):
                o.param_groups[0]["lr"] = 1e-2 * (1.0 - 0.08 * s_i)
                for p, g in zip(ps, gs):
                    p.grad = g.clone()
                o.step()
            outs.append([p.detach().clone() for p in ps])
        for p_cg, p_eg in zip(outs[1], outs[0]):
            torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)

        # d=4096 GQA (512, 4096) & (1024, 4096) smoke with CUDA Graphs
        gqa_4k = [
            torch.nn.Parameter(torch.randn((512, 4096), device=dev) * 0.02),
            torch.nn.Parameter(torch.randn((1024, 4096), device=dev) * 0.02),
        ]
        o_4k = ShampooOptimizer(
            gqa_4k,
            lr=1e-2,
            decomp_mode="it_cancels",
            q_poles=4,
            sketch_rank=8,
            refresh_freq=25,
            exact_cov_tracking=True,
            sketch_mode="ortho",
            use_cudagraph=True,
        )
        for _ in range(4):
            for p in gqa_4k:
                p.grad = torch.randn_like(p) * 0.01
            o_4k.step()
        assert all(torch.isfinite(p).all() for p in gqa_4k)
        del gqa_4k, o_4k
        torch.cuda.empty_cache()

    # 3. Registry kwarg forwarding & validation
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "shampoo_fast",
        part,
        sharding,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"exact_cov_tracking": True, "sketch_mode": "ortho", "sketch_rank": 8},
    )
    assert isinstance(hyb.matrix_opt, ShampooOptimizer)
    assert hyb.matrix_opt.exact_cov_tracking is True
    assert hyb.matrix_opt.sketch_mode == "ortho"
    assert hyb.matrix_opt.sketch_rank == 8
    with pytest.raises(ValueError, match="sketch_mode"):
        ShampooOptimizer([torch.nn.Parameter(torch.randn((8, 8), device=dev))], sketch_mode="bad")


def test_shampoo_multistream_refresh_cautious_and_conv2d() -> None:
    """Verify Shampoo multi-stream refresh across 4 dim buckets, cautious parity, registry, and 4D Conv2d."""
    dev = _get_device()
    torch.manual_seed(303)

    # 1. Multi-bucket refresh + cautious + CUDA Graph parity across 4 distinct dims (64, 96, 128, 192)
    shapes = [(64, 96), (96, 64), (128, 192), (192, 128)]
    w_inits = [torch.randn(s, device=dev) * 0.05 for s in shapes]
    grad_seq = [[torch.randn(s, device=dev) * 0.1 for s in shapes] for _ in range(8)]

    if dev.type == "cuda":
        for cautious in (False, True):
            outs = []
            for use_cg in (False, True):
                ps = [torch.nn.Parameter(w.clone()) for w in w_inits]
                opt = ShampooOptimizer(
                    ps,
                    lr=1e-2,
                    decomp_mode="it_cancels",
                    q_poles=4,
                    sketch_rank=8,
                    refresh_freq=3,
                    exact_cov_tracking=True,
                    sketch_mode="ortho",
                    cautious=cautious,
                    use_bf16_apply=True,
                    seed=99,
                    use_cudagraph=use_cg,
                )
                for s_i, gs in enumerate(grad_seq):
                    opt.param_groups[0]["lr"] = 1e-2 * (1.0 - 0.06 * s_i)
                    for p, g in zip(ps, gs):
                        p.grad = g.clone()
                    opt.step()
                outs.append([p.detach().clone() for p in ps])
            for p_cg, p_eg in zip(outs[1], outs[0]):
                torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
                assert torch.isfinite(p_cg).all()

    # 2. Cautious exact 1-step parity vs reference on Shampoo (eigh mode, wd=0)
    w0 = torch.randn((48, 64), device=dev) * 0.05
    g0 = torch.randn((48, 64), device=dev) * 0.1
    p_plain = torch.nn.Parameter(w0.clone())
    p_caut = torch.nn.Parameter(w0.clone())
    opt_plain = ShampooOptimizer(
        [p_plain], lr=1e-2, weight_decay=0.0, decomp_mode="eigh", cautious=False, use_bf16_apply=False
    )
    opt_caut = ShampooOptimizer(
        [p_caut], lr=1e-2, weight_decay=0.0, decomp_mode="eigh", cautious=True, use_bf16_apply=False
    )
    p_plain.grad = g0.clone()
    p_caut.grad = g0.clone()
    opt_plain.step()
    opt_caut.step()
    delta_plain = w0 - p_plain.detach()
    mask_ref = (delta_plain * g0) > 0
    scale_ref = 1.0 / mask_ref.float().mean().clamp_min(1e-3)
    expected_caut = w0 - delta_plain * mask_ref.float() * scale_ref
    torch.testing.assert_close(p_caut.detach(), expected_caut, rtol=1e-5, atol=1e-6)

    # 3. 4D Conv2d weight support alongside 2D Linear weights
    p_lin = torch.nn.Parameter(torch.randn((32, 48), device=dev) * 0.05)
    p_conv = torch.nn.Parameter(torch.randn((32, 16, 3, 3), device=dev) * 0.05)
    opt_4d = ShampooOptimizer(
        [p_lin, p_conv],
        lr=1e-2,
        decomp_mode="it_cancels",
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

    # 4. Registry forwarding for cautious=True
    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "shampoo_fast",
        part,
        sharding,
        lr=1e-3,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"cautious": True, "refresh_freq": 50},
    )
    assert hyb.matrix_opt.cautious is True
    assert hyb.matrix_opt.refresh_freq == 50
    assert hyb.matrix_opt.normuon_norm is False


def test_nor_shampoo_cudagraph_and_registry() -> None:
    """Verify NorShampoo (normuon_norm=True) CUDA Graph parity and @register_optimizer('nor_shampoo')."""
    dev = _get_device()
    torch.manual_seed(2028)

    if dev.type == "cuda":
        shapes = [(64, 64), (128, 64), (64, 128)]
        w_inits = [torch.randn(sh, device=dev) * 0.05 for sh in shapes]
        grad_seq = [[torch.randn(sh, device=dev) * 0.1 for sh in shapes] for _ in range(9)]
        outs = []
        for use_cg in (False, True):
            ps = [torch.nn.Parameter(w.clone()) for w in w_inits]
            opt = ShampooOptimizer(
                ps,
                lr=1e-2,
                decomp_mode="it_cancels",
                q_poles=4,
                sketch_rank=8,
                refresh_freq=3,
                exact_cov_tracking=True,
                sketch_mode="ortho",
                cautious=True,
                normuon_norm=True,
                use_bf16_apply=True,
                seed=77,
                use_cudagraph=use_cg,
            )
            for s_i, gs in enumerate(grad_seq):
                opt.param_groups[0]["lr"] = 1e-2 * (1.0 - 0.05 * s_i)
                for p, g in zip(ps, gs):
                    p.grad = g.clone()
                opt.step()
            outs.append([p.detach().clone() for p in ps])
        for p_cg, p_eg in zip(outs[1], outs[0]):
            torch.testing.assert_close(p_cg, p_eg, rtol=1e-4, atol=1e-5)
            assert torch.isfinite(p_cg).all()

    cfg = ModelConfig.from_preset("tiny")
    model = LlamaLM(cfg).to(dev)
    part = partition_parameters(model)
    sharding = build_sharding_plan(part.matrix_params, rank=0, world_size=1)
    hyb = create_optimizer(
        "nor_shampoo",
        part,
        sharding,
        lr=1.5e-4,
        aux_lr=9e-4,
        weight_decay=0.05,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert hyb.matrix_opt.normuon_norm is True
    assert hyb.matrix_opt.exact_cov_tracking is True
    assert hyb.matrix_opt.sketch_mode == "ortho"
    assert hyb.matrix_opt.cautious is True
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device=dev)
    for _ in range(3):
        hyb.zero_grad(set_to_none=True)
        logits = model(ids)
        torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)
        ).backward()
        hyb.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())
