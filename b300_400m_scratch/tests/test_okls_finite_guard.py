"""Self-healing OKLS refresh guard (#996): non-finite refreshed factors never reach persistent state."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn as nn

from second_opt.optimizers.okls import OKLSOptimizer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEV = torch.device("cuda")


def _plan(opt: OKLSOptimizer) -> Any:
    return next(iter(opt._group_plans.values()))


def _make_params(shapes: list[tuple[int, int]], seed: int) -> list[torch.Tensor]:
    g = torch.Generator(device=DEV).manual_seed(seed)
    return [torch.randn(s, device=DEV, generator=g) * 0.02 for s in shapes]


PATH_CFGS: dict[str, dict[str, Any]] = {
    # G9-S3c low-priority BG refresh + commit
    "bg_commit": dict(
        staggered_refresh=True, bg_staggered_refresh=True, use_cudagraph=True, split_pole_streams=True,
        max_refresh_streams=2, refresh_freq=8, stag_max_chunks=8,
    ),
    # Inline fork-join CUDA-graph slice refresh
    "inline_cg": dict(
        staggered_refresh=True, bg_staggered_refresh=False, use_cudagraph=True, split_pole_streams=True,
        max_refresh_streams=2, refresh_freq=8, stag_max_chunks=8,
    ),
    # Eager 2-stream split slice refresh
    "eager_split": dict(
        staggered_refresh=True, bg_staggered_refresh=False, use_cudagraph=False, split_pole_streams=True,
        max_refresh_streams=2, refresh_freq=8, stag_max_chunks=8,
    ),
    # Non-staggered full multi-bucket refresh (2 dim buckets -> concurrent refresh streams)
    "full_parallel": dict(staggered_refresh=False, use_cudagraph=True, refresh_freq=4),
}


def _build(params: list[nn.Parameter], cfg: dict[str, Any], decomp_mode: str = "it_cancels") -> OKLSOptimizer:
    kw: dict[str, Any] = dict(
        lr=1.5e-2, decomp_mode=decomp_mode, q_poles=4, sketch_rank=8, exact_cov_tracking=True,
        profile_timings=False, sketch_seed=99601,
    )
    kw.update(cfg)
    return OKLSOptimizer(params, **kw)


@pytest.mark.parametrize("path", list(PATH_CFGS.keys()))
def test_refresh_guard_rejects_nonfinite_and_self_heals(path: str) -> None:
    cfg = PATH_CFGS[path]
    shapes = [(256, 256), (256, 256), (512, 512), (512, 512)] if path == "full_parallel" else [(256, 256)] * 4
    inits = _make_params(shapes, seed=99602)
    p_ref = [nn.Parameter(t.clone()) for t in inits]
    p_bad = [nn.Parameter(t.clone()) for t in inits]
    opt_ref = _build(p_ref, cfg)
    opt_bad = _build(p_bad, cfg)
    use_bg = bool(cfg.get("bg_staggered_refresh", False))
    gen = torch.Generator(device=DEV).manual_seed(99603)
    poison_step = 13 if path == "full_parallel" else 12  # full refresh fires when cur_step = step - 1 = 12 (12 % 4 == 0)

    for step in range(1, 25):
        grads = [torch.randn(t.shape, device=DEV, generator=gen) * 0.05 for t in inits]
        for p, g in zip(p_ref, grads):
            p.grad = g.clone()
        for p, g in zip(p_bad, grads):
            p.grad = g.clone()
        if use_bg:
            opt_ref.launch_pending_bg_refresh()
            opt_bad.launch_pending_bg_refresh()
        opt_ref.step()

        saved_S: list[torch.Tensor] | None = None
        if step == poison_step:
            torch.cuda.synchronize(DEV)
            pl = _plan(opt_bad)
            if use_bg:
                # Simulate a failed (singular / NaN) background Cholesky right before its commit.
                pending = [db for db in pl.dim_buckets if db.stag_bg_pending is not None and db.stag_bg_pending.launched]
                assert pending, "expected a launched BG refresh to commit on the poison step"
                for db in pending:
                    db.stag_bg_P_buf.view(-1)[7] = float("nan")
            else:
                saved_S = [db.S.clone() for db in pl.dim_buckets]
                for db in pl.dim_buckets:
                    db.S.fill_(float("nan"))
            rej_before = opt_bad.refresh_reject_count()
            if cfg.get("use_cudagraph", False) and path != "full_parallel":
                torch.cuda.set_sync_debug_mode("error")
                try:
                    opt_bad.step()
                finally:
                    torch.cuda.set_sync_debug_mode(0)
            else:
                opt_bad.step()
            torch.cuda.synchronize(DEV)
            if saved_S is not None:
                # S is a running EMA: restore the pre-step covariance so later refreshes can heal.
                for db, s in zip(pl.dim_buckets, saved_S):
                    db.S.copy_(s)
            rej_after = opt_bad.refresh_reject_count()
            assert rej_after > rej_before, f"[{path}] non-finite refresh was not rejected"
            for db in pl.dim_buckets:
                assert torch.isfinite(db.P).all(), f"[{path}] NaN reached persistent P"
                assert torch.isfinite(db.s0).all() and (db.s0 > 0).all(), f"[{path}] bad s0 committed"
                if db.P_bf16 is not None:
                    assert torch.isfinite(db.P_bf16.float()).all()
                if db.Q_bf16 is not None:
                    assert torch.isfinite(db.Q_bf16.float()).all()
            assert all(torch.isfinite(p).all() for p in p_bad), f"[{path}] params non-finite after poison step"
            n_rej_poison = rej_after
        else:
            opt_bad.step()

    torch.cuda.synchronize(DEV)
    # Self-healing: no further rejections once inputs are finite again; state & params finite.
    assert opt_bad.refresh_reject_count() == n_rej_poison, f"[{path}] refreshes kept failing after recovery"
    pl_bad, pl_ref = _plan(opt_bad), _plan(opt_ref)
    assert pl_bad.steady_mono_capture_count == pl_ref.steady_mono_capture_count
    for db in pl_bad.dim_buckets:
        assert torch.isfinite(db.P).all() and torch.isfinite(db.s0).all()
    for a, b in zip(p_bad, p_ref):
        assert torch.isfinite(a).all()
        rel = float((a - b).norm() / b.norm())
        assert rel < 0.05, f"[{path}] guarded run drifted too far from the clean run: rel={rel:.3e}"
    assert opt_ref.refresh_reject_count() == 0
    opt_ref.close()
    opt_bad.close()


@pytest.mark.parametrize("decomp_mode", ["eigh", "cans"])
def test_refresh_guard_eigh_and_cans(decomp_mode: str) -> None:
    inits = _make_params([(256, 256)] * 2, seed=99611)
    params = [nn.Parameter(t.clone()) for t in inits]
    opt = _build(params, dict(staggered_refresh=False, use_cudagraph=False, refresh_freq=4), decomp_mode=decomp_mode)
    gen = torch.Generator(device=DEV).manual_seed(99612)
    for step in range(1, 13):
        for p in params:
            p.grad = torch.randn(p.shape, device=DEV, generator=gen) * 0.05
        pl = _plan(opt) if opt._group_plans else None
        saved = None
        if step == 9 and pl is not None:
            saved = [db.S.clone() for db in pl.dim_buckets]
            for db in pl.dim_buckets:
                db.S.fill_(float("inf"))
        opt.step()
        if saved is not None:
            for db, s in zip(pl.dim_buckets, saved):
                db.S.copy_(s)
    torch.cuda.synchronize(DEV)
    pl = _plan(opt)
    for db in pl.dim_buckets:
        assert torch.isfinite(db.P).all(), f"[{decomp_mode}] NaN/Inf reached persistent P"
    assert all(torch.isfinite(p).all() for p in params)


def test_guarded_commit_unit_exact_slice_selection_and_overhead() -> None:
    """Exact per-slice accept/reject semantics + P_bf16/Q_bf16 consistency + microbenchmark."""
    inits = _make_params([(256, 256)] * 2, seed=99621)
    params = [nn.Parameter(t.clone()) for t in inits]
    opt = _build(params, PATH_CFGS["inline_cg"])
    for p in params:
        p.grad = torch.randn_like(p) * 0.05
    opt.step()
    torch.cuda.synchronize(DEV)
    db = _plan(opt).dim_buckets[0]
    M = 4
    sl = slice(0, M)
    P_old = db.P[sl].clone()
    Pb_old = db.P_bf16[sl].clone()
    Q_old = db.Q_bf16[sl].clone()
    s0_old = db.s0[sl].clone()

    P_new = torch.randn_like(P_old)
    Pb_new = P_new.to(torch.bfloat16)
    Q_new = torch.randn_like(Q_old)
    s0_new = torch.rand(M, device=DEV) + 0.5
    P_new[1, 2, 3, 4] = float("nan")      # slice 1: NaN factor
    s0_new[2] = float("inf")              # slice 2: bad spectral anchor
    P_new[3, 0, 0, 0] = float("inf")       # slice 3: Inf factor
    torch.cuda.set_sync_debug_mode("error")
    try:
        n_rej = opt._guarded_refresh_commit_(
            db, sl, P_new, s0_new, s0_new.rsqrt(), P_bf16_new=Pb_new, Q_bf16_new=Q_new
        )
    finally:
        torch.cuda.set_sync_debug_mode(0)
    assert int(n_rej.item()) == 3
    assert torch.equal(db.P[0], P_new[0]) and torch.equal(db.P_bf16[0], Pb_new[0]) and torch.equal(db.Q_bf16[0], Q_new[0])
    assert float(db.s0[0]) == float(s0_new[0])
    for m in (1, 2, 3):
        assert torch.equal(db.P[m], P_old[m]), f"slice {m} P not retained"
        assert torch.equal(db.P_bf16[m], Pb_old[m]), f"slice {m} P_bf16 not retained"
        assert torch.equal(db.Q_bf16[m], Q_old[m]), f"slice {m} Q_bf16 not retained"
        assert float(db.s0[m]) == float(s0_old[m])

    # Overhead vs plain copies at production slice size (r=2048, q=4, M=1)
    r, q = 2048, 4
    big = _build(
        [nn.Parameter(torch.randn(r, r, device=DEV) * 0.01)],
        dict(staggered_refresh=False, use_cudagraph=False, refresh_freq=4),
    )
    big.param_groups[0]["params"][0].grad = torch.randn(r, r, device=DEV) * 0.01
    big.step()
    torch.cuda.synchronize(DEV)
    dbb = _plan(big).dim_buckets[0]
    sl1 = slice(0, 1)
    Pn = dbb.P[sl1].clone()
    Pbn = dbb.P_bf16[sl1].clone() if dbb.P_bf16 is not None else None
    Qn = dbb.Q_bf16[sl1].clone() if dbb.Q_bf16 is not None else None
    s0n = dbb.s0[sl1].clone()
    sr = s0n.rsqrt()

    def _plain() -> None:
        dbb.s0[sl1].copy_(s0n)
        dbb.s0_rsqrt[sl1].copy_(sr)
        dbb.P[sl1].copy_(Pn)
        if Pbn is not None:
            dbb.P_bf16[sl1].copy_(Pbn)
        if Qn is not None:
            dbb.Q_bf16[sl1].copy_(Qn)

    def _guard() -> None:
        big._guarded_refresh_commit_(dbb, sl1, Pn, s0n, sr, P_bf16_new=Pbn, Q_bf16_new=Qn)

    times = {}
    for name, fn in (("plain", _plain), ("guard", _guard)):
        for _ in range(5):
            fn()
        torch.cuda.synchronize(DEV)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(50):
            fn()
        e.record()
        torch.cuda.synchronize(DEV)
        times[name] = s.elapsed_time(e) / 50
        # GPU-timeline cost (launch overhead removed): CUDA-graph capture + replay, which also
        # proves the guard is capturable (zero host syncs inside).
        side = torch.cuda.Stream(device=DEV)
        side.wait_stream(torch.cuda.current_stream(DEV))
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream(DEV).wait_stream(side)
        torch.cuda.synchronize(DEV)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(10):
                fn()
        g.replay()
        torch.cuda.synchronize(DEV)
        s.record()
        for _ in range(10):
            g.replay()
        e.record()
        torch.cuda.synchronize(DEV)
        times[name + "_graph"] = s.elapsed_time(e) / 100
    print(f"\n[guard overhead r={r} q={q}] GPU (graph): plain={times['plain_graph']:.4f} ms "
          f"guard={times['guard_graph']:.4f} ms delta={times['guard_graph'] - times['plain_graph']:+.4f} ms | "
          f"host-loop: plain={times['plain']:.4f} guard={times['guard']:.4f} ms (per refreshed slice)")
    assert times["guard_graph"] - times["plain_graph"] < 0.10
    opt.close()
    big.close()
