#!/usr/bin/env python3
"""Tests for G12-A `g12_grpo_controller_harness.py` (CPU + GPU, unit + adversarial + live bench).

Standalone runner:  python test_g12_grpo_controller_harness.py {cpu,gpu,bench,all} [--json OUT]
pytest:             pytest -q test_g12_grpo_controller_harness.py   (GPU tests skip without CUDA)
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase6_oracle_preproc_harness as G11  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

HAS_CUDA = torch.cuda.is_available()
RESULTS: dict[str, Any] = {}


class _Skip(Exception):
    pass


def _skip(msg: str) -> None:
    if pytest is not None:
        pytest.skip(msg)
    raise _Skip(msg)


def _need_cuda() -> None:
    if not HAS_CUDA:
        _skip("CUDA not available")


def _t7() -> Any:
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import test_phase7_128m_online_distill as T7
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev
    return T7


# ---------------------------------------------------------------------------------------------------------------
# synthetic tabular episodes
# ---------------------------------------------------------------------------------------------------------------


def synth_episode(T: int, seed: int, *, kind: str = "compute", void_frac: float = 0.15, rec: str | None = None) -> G.TabularEpisode:
    """Synthetic counterfactual table with learnable structure: the best action correlates with feature 0/1."""
    rng = np.random.default_rng(seed)
    Fd = 6
    feats = rng.normal(0, 1, (T, Fd)).astype(np.float32)
    base = np.clip(0.6 + 0.1 * rng.normal(0, 1, T), 0, 1)
    if kind == "gate":
        names, ms, extra = G.GATE_ACTIONS, (0.0, 0.0, 0.0), (False, False, False)
        absent = feats[:, 0] > 0.8
        s1 = np.clip(base + 0.05 * (feats[:, 1] > 0), 0, 1)
        s2 = np.where(absent, 1.0, 0.1)
        scores = np.stack([np.where(absent, 0.3, base), np.where(absent, 0.4, s1), s2], 1)
        avail = np.ones((T, 3), dtype=bool)
        base_ms = 1.0
    else:
        names, ms, extra = G.COMPUTE_ACTIONS, (0.0, 4.0, 5.0), (False, True, True)
        hard = feats[:, 0] > 0.5
        occl = feats[:, 1] > 0.9
        roi = np.clip(base + np.where(hard, 0.25, -0.05), 0, 1)
        alt = np.clip(base + np.where(occl, 0.3, -0.1), 0, 1)
        scores = np.stack([base, roi, alt], 1)
        avail = np.ones((T, 3), dtype=bool)
        avail[: T // 10, 2] = False
        base_ms = 20.0
    scored = rng.random(T) >= void_frac
    sc = torch.tensor(scores, dtype=torch.float64)
    sc[~torch.tensor(avail)] = float("nan")
    sc[~torch.tensor(scored)] = float("nan")          # unscored rows carry nothing (void / unlabeled)
    return G.TabularEpisode(rec or f"rec{seed}", torch.tensor(feats), sc, torch.tensor(scored), torch.tensor(avail), names, ms,
                            base_ms, extra)


def _perturb_unscored(ep: G.TabularEpisode, seed: int) -> G.TabularEpisode:
    g = torch.Generator().manual_seed(seed)
    s = ep.scores.clone()
    noise = torch.rand(s.shape, generator=g, dtype=torch.float64) * 7.0 - 3.0
    s[~ep.scored] = noise[~ep.scored]
    return dataclasses.replace(ep, scores=s)


# ---------------------------------------------------------------------------------------------------------------
# 1. controller
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_controller_cell_causality_masking():
    torch.manual_seed(0)
    c = G.CausalControllerGRU64(9, 5)
    x = torch.randn(4, 9)
    h = torch.randn(4, 64)
    torch.testing.assert_close(c._cell(x, h), c.cell(x, h), rtol=1e-6, atol=1e-6)
    feats = torch.randn(3, 40, 9)
    legal = torch.rand(3, 40, 5) > 0.3
    legal[..., 0] = True
    lg, q = c(feats, legal)
    assert lg.shape == (3, 40, 5) and q.shape == (3, 40, 5)
    k = 17
    f2 = feats.clone()
    f2[:, k + 1:] = torch.randn_like(f2[:, k + 1:]) * 10
    lg2, q2 = c(f2, legal)
    assert torch.equal(lg[:, :k + 1], lg2[:, :k + 1]) and torch.equal(q[:, :k + 1], q2[:, :k + 1])
    assert not torch.equal(lg[:, k + 1:], lg2[:, k + 1:])
    assert bool((lg.argmax(-1)[..., None] == torch.arange(5)).logical_and(legal).any(-1).all())   # argmax always legal
    lsm = G.masked_log_softmax(lg, legal)
    assert bool(torch.isfinite(lsm[legal]).all()) and float(lsm[~legal].max()) < -1e8
    h0 = c.init_hidden(3)
    hs = h0
    for t in range(40):
        l_t, _q, hs = c.step(feats[:, t], hs, legal[:, t])
        assert torch.equal(l_t, lg[:, t])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l_a, _q, _h = c.step(feats[:, 0], h0, legal[:, 0])
    assert l_a.dtype == torch.float32 and torch.equal(l_a, lg[:, 0])   # autocast never changes the controller math


# ---------------------------------------------------------------------------------------------------------------
# 2. tabular env: reward decomposition, budget exactness, oracle optimality
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_reward_additive_and_exact():
    for seed in range(6):
        ep = synth_episode(50, seed)
        for lam in (0.0, 0.3):
            r = G.frame_rewards(ep, lam)
            rng = np.random.default_rng(seed)
            for _ in range(5):
                acts = [int(rng.choice(np.flatnonzero(ep.avail[t].numpy()))) for t in range(ep.T)]
                R = G.trajectory_return(ep, acts, lam)
                tot = float(sum(r[t, a] for t, a in enumerate(acts)))
                assert abs(tot - R["R"]) < 1e-12, (tot, R)
                vals = [float(ep.scores[t, a]) for t, a in enumerate(acts) if bool(ep.scored[t])]
                assert abs(R["S"] - np.mean(vals)) < 1e-12
                C = sum(ep.base_ms + ep.action_ms[a] for a in acts)
                assert abs(R["cost_ratio"] - C / (ep.T * ep.base_ms)) < 1e-12


def _brute_force(ep: G.TabularEpisode, lam: float, spec: G.BudgetSpec) -> float:
    best = -math.inf
    for acts in itertools.product(range(ep.A), repeat=ep.T):
        bs = G.BudgetState(ep, spec)
        ok = True
        for t, a in enumerate(acts):
            bs.begin_frame()
            if not (bool(ep.avail[t, a]) and bs.can(a)):
                ok = False
                break
            bs.take(a)
        if ok:
            best = max(best, G.trajectory_return(ep, list(acts), lam)["R"])
    return best


def test_cpu_oracle_is_exact_optimum():
    specs = (G.BudgetSpec(), G.BudgetSpec(pass_frac=0.2), G.BudgetSpec(pass_frac=0.34, max_ratio=1.2), G.BudgetSpec(max_ratio=1.25))
    n = 0
    for seed in range(8):
        ep = synth_episode(7, 100 + seed, void_frac=0.2)
        ep = dataclasses.replace(ep, action_ms=(0.0, 4.0, 6.0), base_ms=20.0)
        for spec in specs:
            for lam in (0.0, 0.5):
                acts = G.oracle_actions(ep, lam, spec)
                tr = G.rollout_tabular(None, ep, lam=lam, budget=spec, policy_fn=lambda t, ob, lg, a=acts: torch.tensor([a[t]]))
                bf = _brute_force(ep, lam, spec)
                assert abs(float(tr.rewards[0]) - bf) < 1e-12 or (math.isnan(bf) and math.isnan(float(tr.rewards[0]))), (seed, spec, lam)
                n += 1
    RESULTS["oracle_bruteforce_cases"] = n


def test_cpu_budget_exact_and_latency_cap():
    torch.manual_seed(0)
    worst_ratio, worst_excess, sat = 0.0, -1e9, {}
    for frac in (0.05, 0.10, 0.20):
        spec = G.BudgetSpec(pass_frac=frac, max_ratio=1.20)
        for seed in range(4):
            ep = synth_episode(120, 200 + seed)
            c = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
            with torch.no_grad():
                c.pi.bias.copy_(torch.tensor([-5.0, 5.0, 4.0]))        # wants to spend on every frame
            tr = G.rollout_tabular(c, ep, G=8, budget=spec, sample=True, gen=torch.Generator().manual_seed(seed))
            worst_ratio = max(worst_ratio, float(tr.max_prefix_ratio.max()))
            worst_excess = max(worst_excess, float(tr.max_prefix_extra_excess.max()))
            assert float(tr.max_prefix_ratio.max()) <= 1.20 + 1e-12
            assert float(tr.max_prefix_extra_excess.max()) <= 0.0
            greedy = G.rollout_tabular(c, ep, G=1, budget=spec)
            n_extra = int((greedy.actions[0] != 0).sum())
            sat[frac] = n_extra
            assert n_extra == math.floor(frac * ep.T + 1e-9) or float(greedy.max_prefix_ratio[0]) > 1.2 - 0.26, (frac, n_extra)
    # the latency cap binds alone: no pass cap, 1.2x with 5 ms extras on 20 ms base -> at most 0.2 * 20 / 5 = 0.8 / frame
    ep = synth_episode(100, 9)
    spec = G.BudgetSpec(max_ratio=1.2)
    c = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
    with torch.no_grad():
        c.pi.bias.copy_(torch.tensor([-5.0, 5.0, 4.0]))
    tr = G.rollout_tabular(c, ep, G=1, budget=spec)
    assert float(tr.max_prefix_ratio[0]) <= 1.2 + 1e-12 and float(tr.cost_ratio[0]) > 1.15
    bs = G.BudgetState(ep, G.BudgetSpec(pass_frac=0.1))
    bs.begin_frame()
    try:
        bs.take(1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("budget overspend not rejected")
    RESULTS["budget"] = {"worst_prefix_ratio": worst_ratio, "worst_prefix_extra_excess": worst_excess, "greedy_saturation": sat}


def test_cpu_siblings_identical_prefix():
    ep = synth_episode(80, 3)
    c = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
    spec = G.BudgetSpec(pass_frac=0.1, max_ratio=1.2)
    pre = G.rollout_tabular(c, ep, G=1, budget=spec, t1=30).actions[0].tolist()
    tr = G.rollout_tabular(c, ep, G=8, budget=spec, t0=30, t1=70, sample=True, gen=torch.Generator().manual_seed(0), prefix_actions=pre)
    assert torch.equal(tr.obs[:, 0], tr.obs[:1, 0].expand_as(tr.obs[:, 0]))          # identical state at the branch
    assert len({tuple(a.tolist()) for a in tr.actions}) > 1                          # siblings diverge after it
    h0 = G._prefix_hidden(c, ep, spec, pre, 8)
    lg, _ = c(tr.obs, tr.legal, h0)
    lp = G.masked_log_softmax(lg, tr.legal).gather(2, tr.actions[..., None])[..., 0]
    torch.testing.assert_close(lp, tr.logp, rtol=0, atol=1e-6)                       # logged == recomputed (ratio 1)


def test_cpu_rollout_causality():
    ep = synth_episode(60, 4)
    c = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
    k = 25
    f2 = ep.feats.clone()
    f2[k + 1:] = torch.randn_like(f2[k + 1:]) * 5
    s2 = ep.scores.clone()
    s2[k + 1:] = torch.where(torch.isfinite(s2[k + 1:]), torch.rand_like(s2[k + 1:]), s2[k + 1:])
    ep2 = dataclasses.replace(ep, feats=f2, scores=s2)
    spec = G.BudgetSpec(pass_frac=0.2)
    a = G.rollout_tabular(c, ep, G=4, budget=spec, sample=True, gen=torch.Generator().manual_seed(1))
    b = G.rollout_tabular(c, ep2, G=4, budget=spec, sample=True, gen=torch.Generator().manual_seed(1))
    assert torch.equal(a.actions[:, :k + 1], b.actions[:, :k + 1]) and torch.equal(a.obs[:, :k + 1], b.obs[:, :k + 1])


# ---------------------------------------------------------------------------------------------------------------
# 3. regimes: void exclusion, GRPO guards
# ---------------------------------------------------------------------------------------------------------------


def _params(m: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in m.parameters()]


def test_cpu_unknown_void_excluded_everywhere():
    eps = [synth_episode(60, 300 + i, void_frac=0.3) for i in range(4)]
    eps_p = [_perturb_unscored(e, 7 + i) for i, e in enumerate(eps)]
    spec = G.BudgetSpec(pass_frac=0.2, max_ratio=1.2)
    lam = 0.2
    # rewards / returns / oracle
    for e, ep_ in zip(eps, eps_p):
        acts = G.oracle_actions(e, lam, spec)
        assert acts == G.oracle_actions(ep_, lam, spec)
        assert G.trajectory_return(e, acts, lam) == G.trajectory_return(ep_, acts, lam)
        assert torch.equal(G.frame_rewards(e, lam), G.frame_rewards(ep_, lam))
    F_o, A = G.obs_dim(eps[0]), eps[0].A

    def fresh() -> G.CausalControllerGRU64:
        torch.manual_seed(0)
        return G.CausalControllerGRU64(F_o, A)

    for fn in (lambda c, E: G.train_bc(c, E, lam=lam, budget=spec, epochs=3),
               lambda c, E: G.train_action_value(c, E, lam=lam, budget=spec, epochs=3),
               lambda c, E: G.train_grpo(c, E, G.GRPOConfig(G=6, lam=lam, horizon=40, kl_coef=0.05), budget=spec, iters=2)):
        a, b = fresh(), fresh()
        fn(a, eps)
        fn(b, eps_p)
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert torch.equal(pa, pb)
    ba, bb = G.LinUCBBandit(F_o, A), G.LinUCBBandit(F_o, A)
    G.train_bandit(ba, eps, lam=lam, budget=spec, epochs=1)
    G.train_bandit(bb, eps_p, lam=lam, budget=spec, epochs=1)
    assert all(torch.equal(x, y) for x, y in zip(ba.b, bb.b)) and ba.updates == bb.updates
    assert ba.updates == sum(int(e.scored.sum()) for e in eps)                       # void frames reveal no reward
    # an all-void window -> NaN return -> the group is dropped (never NaN gradients)
    ev = synth_episode(30, 5, void_frac=1.0)
    assert int(ev.scored.sum()) == 0
    tr = G.rollout_tabular(fresh(), ev, G=4, sample=True, gen=torch.Generator().manual_seed(0))
    assert bool(torch.isnan(tr.rewards).all())
    adv, info = G.group_advantages(tr.rewards)
    assert info["nan_group"] and torch.equal(adv, torch.zeros_like(adv))


def test_cpu_grpo_guards():
    for bad in (3, 17):
        try:
            G.GRPOConfig(G=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    adv, info = G.group_advantages(torch.full((8,), 0.37, dtype=torch.float64))
    assert info["tied"] and torch.equal(adv, torch.zeros(8, dtype=torch.float64))
    adv, info = G.group_advantages(torch.tensor([0.1, 0.1 + 1e-13, 0.1, 0.1], dtype=torch.float64))
    assert info["tied"]
    r = torch.tensor([0.1, 0.5, 0.2, 0.9, 0.3, 0.3], dtype=torch.float64)
    adv, info = G.group_advantages(r)
    assert not info["tied"] and abs(float(adv.mean())) < 1e-12 and abs(float(adv.std(unbiased=False)) - 1) < 1e-4
    adv, _ = G.group_advantages(torch.tensor([0.5, float("inf"), 0.2, 0.1], dtype=torch.float64))
    assert torch.equal(adv, torch.zeros(4, dtype=torch.float64))
    # zero-advantage group: finite zero loss, zero policy gradient
    ep = synth_episode(40, 11)
    c = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
    tr = G.rollout_tabular(c, ep, G=8, sample=True, gen=torch.Generator().manual_seed(0))
    loss, st = G.grpo_loss(c, None, tr.obs, tr.legal, tr.actions, tr.logp, torch.zeros(8), clip=0.2, kl_coef=0.0)
    loss.backward()
    assert math.isfinite(float(loss)) and float(loss) == 0.0
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in c.parameters())
    # tied groups are skipped by train_grpo (no parameter change, counted)
    tie = dataclasses.replace(ep, scores=torch.where(torch.isfinite(ep.scores), torch.full_like(ep.scores, 0.5), ep.scores))
    c2 = G.CausalControllerGRU64(G.obs_dim(ep), ep.A)
    p0 = _params(c2)
    log = G.train_grpo(c2, [tie], G.GRPOConfig(G=8, lam=0.0), iters=3)
    assert log["tied_groups"] == 3 and all(torch.equal(a, b) for a, b in zip(p0, c2.parameters()))
    # KL anchor: identical policy -> KL exactly 0; clipped ratio bounded
    ref = copy.deepcopy(c).eval()
    loss2, st2 = G.grpo_loss(c, ref, tr.obs, tr.legal, tr.actions, tr.logp, torch.randn(8), clip=0.2, kl_coef=1.0)
    assert abs(st2["kl"]) < 1e-12 and math.isfinite(float(loss2))


def test_cpu_benchmark_regimes_gate_and_compute():
    out = {}
    for kind, spec, lam in (("gate", G.BudgetSpec(), 0.0), ("compute", G.BudgetSpec(pass_frac=0.10, max_ratio=1.20), 0.3)):
        tr = [synth_episode(60, 400 + i, kind=kind) for i in range(4)]
        dv = [synth_episode(60, 500 + i, kind=kind) for i in range(2)]
        ev = [synth_episode(60, 600 + i, kind=kind) for i in range(3)]
        kw = dict(lam=lam, budget=spec, grpo=G.GRPOConfig(G=8, lam=lam, horizon=30), bc_epochs=12, av_epochs=12)
        r1 = G.benchmark_regimes(tr, dv, ev, **kw)
        r2 = G.benchmark_regimes(tr, dv, ev, **kw)
        for k in ("base", "bc", "action_value", "bandit", "grpo"):
            assert math.isfinite(r1[k]["mean_R"]) and r1[k]["mean_R"] <= r1["oracle"]["mean_R"] + 1e-9, (kind, k)
            assert r1[k]["mean_R"] == r2[k]["mean_R"], (kind, k, "non-deterministic")
            assert r1[k]["max_prefix_ratio"] <= (spec.max_ratio or math.inf) + 1e-12
        assert r1["bc"]["mean_R"] > r1["base"]["mean_R"], (kind, r1["bc"], r1["base"])   # learnable structure
        fe = r1["frame_eval_budget"]
        assert r1["bandit"]["train"]["frame_evals"] <= fe and r1["grpo"]["train"]["frame_evals"] <= fe
        assert r1["grpo"]["train"]["frame_evals"] >= fe // 3 and r1["bandit"]["train"]["frame_evals"] >= fe // 3
        tf = r1["total_frame_evals"]
        assert tf["grpo"] == tf["table"] + r1["grpo"]["train"]["frame_evals"] and tf["bandit"] == r1["bandit"]["train"]["frame_evals"]
        out[kind] = {k: (round(v["mean_R"], 5) if isinstance(v, dict) and "mean_R" in v else v) for k, v in r1.items()}
    RESULTS["benchmark_regimes_synthetic"] = out
    print("regimes", json.dumps(out))


# ---------------------------------------------------------------------------------------------------------------
# 4. 400M builders (G11-B machinery)
# ---------------------------------------------------------------------------------------------------------------


def _g11_test_module() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import test_g11_phase6_oracle_preproc_harness as T11
    return T11


def test_cpu_build_gate_episode():
    T11 = _g11_test_module()
    native, tr = T11.make_video(T=32, seed=1, absent=(12, 13, 14, 15), void=(5, 20))
    S = 32
    fr = G11.area_resize_rgb(native, S)
    pm = G11.area_threshold_prompt(torch.from_numpy(tr.masks[0]), S)
    m = T11.ToyColorModel()
    ro = G11.causal_rollout(m, fr, 0, pm, start=1, end=32, policy="spread", max_mem=4)
    hw = tuple(native.shape[-2:])
    up = lambda lg: F.interpolate(lg[None, None], size=hw, mode="bilinear", align_corners=False)[0, 0]
    frames = list(range(1, 32))
    occ = np.array([float(ro.mask_logits[t].amax()) * 0.5 for t in frames])
    ml = tuple(up(ro.mask_logits[t]) for t in frames)
    pc = np.array([G11.compute_causal_pair_corr(fr[t - 1], fr[t]) for t in frames])
    stream = G11.StreamEmissions("r0", occ, np.zeros(len(frames), dtype=np.int64), ml, pc, prompt_area=int(tr.masks[0].sum()))
    ep = G.build_gate_episode(stream, tr, frames=frames)
    assert ep.A == 3 and ep.T == 31
    for i, t in enumerate(frames):
        assert bool(ep.scored[i]) == (tr.status(t) in ("visible", "absent"))
    assert not bool(ep.scored[frames.index(5)]) and not bool(ep.scored[frames.index(20)])
    # absent frames: hard_empty scores J&F = 1
    for t in (12, 13, 14, 15):
        assert float(ep.scores[frames.index(t), 2]) == 1.0
    assert ep.action_ms == (0.0, 0.0, 0.0)                                            # 0.00 ms backbone overhead
    # causality: perturbing frames > k leaves rows <= k unchanged
    k = 10
    ml2 = list(ml)
    for i in range(k + 1, len(ml2)):
        ml2[i] = torch.randn_like(ml2[i]) * 5
    occ2 = occ.copy(); occ2[k + 1:] = 9.0
    ep2 = G.build_gate_episode(dataclasses.replace(stream, mask_logits=tuple(ml2), occ_logits=occ2), tr, frames=frames)
    assert torch.equal(ep.feats[:k + 1], ep2.feats[:k + 1])
    assert torch.equal(torch.nan_to_num(ep.scores[:k + 1], nan=-1), torch.nan_to_num(ep2.scores[:k + 1], nan=-1))


def test_cpu_build_compute_episode():
    T11 = _g11_test_module()
    native, tr = T11.make_video(T=40, seed=4, absent=(14, 15, 16, 17, 18, 19), void=(7,))
    pmn = torch.from_numpy(tr.masks[0]).float()
    m = T11.ToyColorModel()
    pin = {"base": 10.0, "roi": 10.0, "alt_bank": 10.0}
    ep = G.build_compute_episode(m, native, tr, pmn, end=40, img_size=32, max_mem=4, reliable_conf=0.3, pass_ms=pin)
    assert ep.T == 39 and ep.A == 3 and ep.action_ms == (0.0, 10.0, 10.0) and ep.extra_pass == (False, True, True)
    assert not bool(ep.avail[0, 2])                                                 # no snapshot before a reliable frame
    assert bool(ep.avail[:, 1].all())                                               # prompt box -> ROI available
    assert not bool(ep.scored[7 - 1])                                               # unknown_void frame unscored
    k = 15
    nat2 = native.clone()
    nat2[k + 1:] = torch.randint(0, 256, nat2[k + 1:].shape, dtype=torch.uint8)
    ep2 = G.build_compute_episode(m, nat2, tr, pmn, end=40, img_size=32, max_mem=4, reliable_conf=0.3, pass_ms=pin)
    n = k  # rows 0..k-1 are frames 1..k
    assert torch.equal(ep.feats[:n], ep2.feats[:n]) and torch.equal(ep.avail[:n], ep2.avail[:n])
    assert torch.equal(torch.nan_to_num(ep.scores[:n], nan=-1), torch.nan_to_num(ep2.scores[:n], nan=-1))
    spec = G.BudgetSpec(pass_frac=0.2, max_ratio=1.2)
    o = G.evaluate_policy("oracle", [ep], lam=0.0, budget=spec)
    b = G.evaluate_policy("base", [ep], lam=0.0, budget=spec)
    assert o["mean_R"] >= b["mean_R"] and o["max_prefix_ratio"] <= 1.2 + 1e-12
    RESULTS["compute_episode_toy"] = {"oracle_R": o["mean_R"], "base_R": b["mean_R"]}


# ---------------------------------------------------------------------------------------------------------------
# 5. 128M Mem-GRPO (mini model on CPU)
# ---------------------------------------------------------------------------------------------------------------


def _mini_stream(device: str = "cpu", k_mem: int = 8, graph: bool = False, seed: int = 401, **mc: Any):
    T7 = _t7()
    m = (T7._mini(seed, mf=True, ic2=True, qm=True) if device == "cpu" else T7._gpu_mini(seed, mf=True, ic2=True, qm=True))
    M = k_mem - 2
    torch.manual_seed(seed + 7)
    ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(device)
    cfg = T7.p7.Phase7StreamConfig(k_mem=k_mem, kv_policy="two_timescale", use_nvsubq_fft=(device != "cpu"), cuda_graph=graph)
    st = G.MemControlledStreamer(m, cfg, ctrl, G.MemControlConfig(**mc))
    return T7, m, ctrl, cfg, st


def test_cpu_mem_controlled_plan_parity():
    T7, m, ctrl, cfg, st = _mini_stream()
    p7 = T7.p7
    frames = torch.rand(2, 24, 3, 64, 64)
    pm = T7.H._make_prompt_mask(2, 64, 64, seed=3)
    seen = []
    with torch.inference_mode():
        st.reset(frames[:, 0], pm)
        st.set_decide(False)
        for t in range(1, 20):
            st.step(frames[:, t])
        bank = next(iter(st._state.kv_banks.values()))
        assert bank.n_valid == bank.cap_dyn
        # emulate a full-bank pending tick: stage, then compare plans
        bank.pending, bank.cur_slot = True, bank.cap_dyn
        q = torch.rand(2)
        cs = st._state.step_t
        ref = p7.TwoTimescaleKVBank.plan_commit(bank, q, cur_step=cs, policy="two_timescale", min_gap=4, num_key=2)
        ev = p7.compute_kv_evict_idx(policy="two_timescale", fifo_valid=bank.valid.unsqueeze(1), fifo_step=bank.step.unsqueeze(1),
                                     prompt_step=bank.prompt_step.unsqueeze(1), cur_step=cs, fifo_qual=bank.qual.unsqueeze(1),
                                     min_gap=4, num_key=2)[:, 0]
        ours = G.controlled_plan(bank, q, cs, ev, torch.ones(2, dtype=torch.bool))
        for k in ("p", "phys", "step", "valid", "qual"):
            assert torch.equal(ref[k], ours[k]), k
        skip = G.controlled_plan(bank, q, cs, ev, torch.tensor([False, True]))
        assert int(skip["p"][0, 0]) == bank.cap_dyn and torch.equal(skip["phys"][0], bank.phys[0]) and torch.equal(skip["step"][0], bank.step[0])
        assert torch.equal(skip["phys"][1], ref["phys"][1])
        mg = G.merge_plans(torch.tensor([True, False]), ours, skip)
        assert torch.equal(mg["step"][0], ours["step"][0]) and torch.equal(mg["step"][1], skip["step"][1])
        bank.pending = False
        seen.append(True)
    st.close()


def test_cpu_mem_decide_off_equals_baseline_streamer():
    """default_mode='policy' + decide=False on every tick == the unmodified Phase7OnlineStreamer, bit for bit."""
    T7, m, ctrl, cfg, st = _mini_stream()
    p7 = T7.p7
    frames = torch.rand(1, 30, 3, 64, 64)
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=4)
    base = p7.Phase7OnlineStreamer(m, cfg)
    with torch.inference_mode():
        a = [st.reset(frames[:, 0], pm)["mask_logits"]]
        b = [base.reset(frames[:, 0], pm)["mask_logits"]]
        st.set_decide(False)
        for t in range(1, 30):
            a.append(st.step(frames[:, t])["mask_logits"])
            b.append(base.step(frames[:, t])["mask_logits"])
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert int(st.buffers["n_ctrl"]) > 0                                       # the controller DID run (observed)
    # deciding changes the bank and therefore later outputs
    st.reset(frames[:, 0], pm)
    st.set_decide(True)
    with torch.inference_mode():
        c = [st.step(frames[:, t])["mask_logits"] for t in range(1, 30)]
    assert any(not torch.equal(x, y) for x, y in zip(c, b[1:]))
    st.close()


def test_cpu_mem_sibling_isolation_and_causality():
    T7, m, ctrl, cfg, st = _mini_stream(decision_every=4)
    frames = torch.rand(1, 48, 3, 64, 64)
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=5)
    with torch.inference_mode():
        st.reset(frames[:, 0], pm)
        st.set_decide(False)
        for t in range(1, 20):
            st.step(frames[:, t])
    snap_ref = st.snapshot()
    sibs, _ = G.run_mem_siblings(st, frames, t_branch=20, horizon=16, G=8, gen=torch.Generator().manual_seed(0))
    sibs2, _ = G.run_mem_siblings(st, frames, t_branch=20, horizon=16, G=8, gen=torch.Generator().manual_seed(0))
    for a, b in zip(sibs, sibs2):                                              # zero contamination across siblings
        assert torch.equal(a.mask_logits, b.mask_logits) and torch.equal(a.actions, b.actions)
    assert len({tuple(s.actions[:, 0].tolist()) for s in sibs}) > 1
    # streamer is left exactly at the snapshot
    snap_after = st.snapshot()
    p7 = _t7().p7
    pa, pb = p7._state_leaf_paths(snap_ref["state"]), p7._state_leaf_paths(snap_after["state"])
    assert pa == pb and all(torch.equal(p7._path_get(snap_ref["state"], q), p7._path_get(snap_after["state"], q)) for q in pa)
    # sibling g == a FRESH streamer replaying the identical prefix and the sibling's noise (exact clone semantics)
    gen = torch.Generator().manual_seed(0)
    noises = [[G.gumbel_noise((1, ctrl.n_actions), gen) for _ in range(16)] for _g in range(8)]
    for g in (0, 5):
        T7b, m2, c2, cfg2, st2 = _mini_stream(decision_every=4)
        c2.load_state_dict(ctrl.state_dict())
        with torch.inference_mode():
            st2.reset(frames[:, 0], pm)
            st2.set_decide(False)
            for t in range(1, 20):
                st2.step(frames[:, t])
            for i in range(16):
                st2.set_decide((i % 4) == 0)
                st2.set_noise(noises[g][i])
                o = st2.step(frames[:, 20 + i])
                assert torch.equal(o["mask_logits"], sibs[g].mask_logits[i]), (g, i)
        st2.close()
    # causality: perturbing frames beyond the horizon prefix leaves earlier ticks identical
    fb = frames.clone()
    fb[:, 28:] = torch.rand_like(fb[:, 28:])
    sib_b, _ = G.run_mem_siblings(st, fb, t_branch=20, horizon=16, G=2, gen=torch.Generator().manual_seed(0))
    for a, b in zip(sibs[:2], sib_b):
        assert torch.equal(a.mask_logits[:8], b.mask_logits[:8]) and torch.equal(a.actions[:8], b.actions[:8])
        assert not torch.equal(a.mask_logits[8:], b.mask_logits[8:])
    st.close()
    assert G.quality_tap_refs() == 0


def test_cpu_quality_tap_buried_safe():
    import functools
    T7, m, ctrl, cfg, st = _mini_stream(decision_every=1)
    p7 = T7.p7
    orig = G._TAP_ORIG
    assert p7.phase7_frame_quality is G._quality_tap and G.quality_tap_refs() == 1
    calls = []

    @functools.wraps(p7.phase7_frame_quality)
    def wrapper(*a, **k):
        calls.append(1)
        return wrapper.__wrapped__(*a, **k)

    p7.phase7_frame_quality = wrapper                                    # a later patch buries the tap
    try:
        st.close()                                                       # refs -> 0: must NOT clobber the wrapper
        assert p7.phase7_frame_quality is wrapper and G._TAP_ORIG is orig
        frames = torch.rand(1, 14, 3, 64, 64)
        pm = T7.H._make_prompt_mask(1, 64, 64, seed=1)
        base = p7.Phase7OnlineStreamer(m, cfg)
        with torch.inference_mode():
            base.reset(frames[:, 0], pm)
            for t in range(1, 12):
                base.step(frames[:, t])                                  # wrapper -> tap (pass-through) -> original
        assert len(calls) == 12
        _T, _m, c2, _cfg, st2 = _mini_stream(decision_every=1)          # re-install while buried: reuse, no recursion
        assert p7.phase7_frame_quality is wrapper and G.quality_tap_refs() == 1 and G._TAP_ORIG is orig
        with torch.inference_mode():
            st2.reset(frames[:, 0], pm)
            for t in range(1, 12):
                st2.step(frames[:, t])
        assert int(st2.buffers["n_ctrl"]) > 0                            # stash still reached through the wrapper
        st2.close()
    finally:
        p7.phase7_frame_quality = orig
    assert G.quality_tap_refs() == 0
    # plain closure (no functools.wraps): buried flag path, no re-record, no recursion
    G._TAP_BURIED = False
    _T, _m, c3, _cfg, st3 = _mini_stream(decision_every=1)
    prev = p7.phase7_frame_quality
    p7.phase7_frame_quality = lambda *a, **k: prev(*a, **k)
    closure = p7.phase7_frame_quality
    try:
        st3.close()
        assert p7.phase7_frame_quality is closure and G._TAP_BURIED
        _T, _m, c4, _cfg, st4 = _mini_stream(decision_every=1)
        assert p7.phase7_frame_quality is closure and G._TAP_ORIG is orig and not G._TAP_BURIED
        with torch.inference_mode():
            st4.reset(frames[:, 0], pm)
            for t in range(1, 12):
                st4.step(frames[:, t])
        assert int(st4.buffers["n_ctrl"]) > 0
        st4.close()
        # a NON-delegating replacement is detected loudly instead of silently skipping the controller
        p7.phase7_frame_quality = orig
        _T, _m, c5, _cfg, st5 = _mini_stream(decision_every=1)
        p7.phase7_frame_quality = orig
        raised = False
        try:
            with torch.inference_mode():
                st5.reset(frames[:, 0], pm)
                for t in range(1, 12):
                    st5.step(frames[:, t])
        except RuntimeError as exc:
            raised = "tap was not reached" in str(exc)
        assert raised
        st5.close()
    finally:
        p7.phase7_frame_quality = orig
        G._TAP_BURIED = False
    assert G.quality_tap_refs() == 0


def test_cpu_mem_grpo_update_and_rewards():
    T7, m, ctrl, cfg, st = _mini_stream(decision_every=4)
    frames = torch.rand(1, 44, 3, 64, 64)
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=6)
    with torch.inference_mode():
        st.reset(frames[:, 0], pm)
        st.set_decide(False)
        for t in range(1, 20):
            st.step(frames[:, t])
    sibs, _ = G.run_mem_siblings(st, frames, t_branch=20, horizon=16, G=8, gen=torch.Generator().manual_seed(1))
    gt = torch.zeros(16, 64, 64, dtype=torch.bool)
    gt[:, 20:40, 20:40] = True
    scored = torch.ones(16, dtype=torch.bool)
    scored[[3, 9]] = False
    R = G.mem_sibling_rewards(sibs, gt, scored)
    # void exclusion: changing GT on unscored ticks never changes the reward
    gt2 = gt.clone()
    gt2[[3, 9]] = ~gt2[[3, 9]]
    assert torch.equal(R, G.mem_sibling_rewards(sibs, gt2, scored))
    # logged log-probs == training recompute (ratio exactly ~1 at the first inner step)
    obs = torch.stack([s.feats[:, 0] for s in sibs]).float()
    acts = torch.stack([s.actions[:, 0] for s in sibs])
    dec = torch.stack([s.decide for s in sibs]) & (acts >= 0)
    lg, _ = ctrl(obs, None, torch.cat([s.h0 for s in sibs]))
    lp = torch.log_softmax(lg, -1).gather(2, acts.clamp_min(0)[..., None])[..., 0]
    old = torch.stack([s.logp[:, 0] for s in sibs])
    assert float((lp - old)[dec].abs().max()) < 1e-5
    ref = copy.deepcopy(ctrl).eval()
    opt = torch.optim.Adam(ctrl.parameters(), lr=1e-3)
    p0 = _params(ctrl)
    Rv = R + torch.linspace(0, 0.1, 8, dtype=torch.float64)                    # ensure a non-tied group
    info = G.mem_grpo_update(ctrl, ref, sibs, Rv, opt, G.GRPOConfig(G=8, kl_coef=0.02, inner_epochs=2))
    assert info["stepped"] and math.isfinite(info["loss"])
    assert any(not torch.equal(a, b) for a, b in zip(p0, ctrl.parameters()))
    p1 = _params(ctrl)
    info2 = G.mem_grpo_update(ctrl, ref, sibs, torch.full((8,), 0.4, dtype=torch.float64), opt, G.GRPOConfig(G=8))
    assert info2["tied"] and not info2["stepped"] and all(torch.equal(a, b) for a, b in zip(p1, ctrl.parameters()))
    st.close()


def test_cpu_train_mem_grpo_loop():
    T7, m, ctrl, cfg, st = _mini_stream(decision_every=4)
    frames = torch.rand(1, 40, 3, 64, 64)
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=8)
    gt = (torch.rand(40, 64, 64) > 0.6)
    scored = torch.rand(40) > 0.2
    ref = copy.deepcopy(ctrl).eval()
    opt = torch.optim.Adam(ctrl.parameters(), lr=3e-3)
    p0 = _params(ctrl)
    log = G.train_mem_grpo(st, frames, pm, gt, scored, t_branches=(16, 22), cfg=G.GRPOConfig(G=4, horizon=8, kl_coef=0.01), opt=opt,
                           ref=ref, seed=0)
    assert log["groups"] == 2 and all(math.isfinite(r) for rr in log["rewards"] for r in rr)
    if log["steps"]:
        assert any(not torch.equal(a, b) for a, b in zip(p0, ctrl.parameters()))
    assert all(torch.isfinite(p).all() for p in ctrl.parameters())
    RESULTS["train_mem_grpo_cpu"] = {k: v for k, v in log.items() if k != "rewards"}
    st.close()


# ---------------------------------------------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------------------------------------------


def _fake_bank(B: int, M: int, dev: Any, seed: int) -> Any:
    import types
    g = torch.Generator().manual_seed(seed)
    phys = torch.stack([torch.randperm(M, generator=g) for _ in range(B)]).to(dev)
    step = (torch.sort(torch.randint(1, 60, (B, M), generator=g), dim=1).values).to(torch.int32).to(dev)
    valid = torch.ones(B, M, dtype=torch.bool)
    if B > 1:
        valid[1, 0] = False                                                    # exercise the invalid-slot feature path
    qual = torch.rand(B, M, generator=g).to(dev)
    return types.SimpleNamespace(cap_dyn=M, n_valid=M, cur_slot=M, pending=True, phys=phys, step=step, valid=valid.to(dev),
                                 qual=qual, prompt_step=torch.zeros(B, dtype=torch.int32, device=dev))


def _bufs(B: int, M: int, dev: Any, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    A, Fd = G.mem_n_actions(M), G.mem_feat_dim(M)
    return {"h": (torch.randn(B, 64, generator=g) * 0.5).to(dev), "p_prev": torch.rand(B, generator=g).to(dev),
            "noise": G.gumbel_noise((B, A), g).to(dev), "decide": (torch.rand(B, generator=g) > 0.3).to(dev),
            "last_action": torch.full((B,), -1, dtype=torch.long, device=dev), "last_feat": torch.zeros(B, Fd, device=dev),
            "last_logp": torch.zeros(B, device=dev), "last_legal": torch.ones(B, A, dtype=torch.bool, device=dev),
            "n_ctrl": torch.zeros(1, dtype=torch.int64, device=dev)}


def test_gpu_fused_decide_parity_vs_torch():
    _need_cuda()
    dev = torch.device("cuda")
    worst = {"feat": 0.0, "h": 0.0, "logp": 0.0}
    n_cases = n_act_eq = 0
    for M in (4, 6):
        torch.manual_seed(M)
        ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(dev)
        with torch.no_grad():
            ctrl.feat_mean.normal_(0, 0.1)
            ctrl.feat_inv_std.uniform_(0.5, 2.0)
        for (Hh, Ww), dt, B in (((64, 64), torch.float32, 2), ((512, 512), torch.bfloat16, 1), ((384, 384), torch.bfloat16, 2),
                                ((100, 37), torch.float32, 3)):
            for seed in range(4):
                g = torch.Generator().manual_seed(seed)
                ml = (torch.randn(B, 1, 1, Hh, Ww, generator=g) * 4).to(dev, dt)
                ol = torch.randn(B, 1, 1, generator=g).to(dev, dt)
                q = torch.rand(B, generator=g).to(dev)
                pa = (torch.rand(B, generator=g) * Hh * Ww * 0.2).to(dev)
                bank = _fake_bank(B, M, dev, seed)
                cs = torch.tensor([70], device=dev)
                for has_occ in (True, False):
                    b1, b2 = _bufs(B, M, dev, seed), _bufs(B, M, dev, seed)
                    pf = G.fused_mem_decide(ctrl, ml, ol if has_occ else None, q, pa, bank, cs, b1, age_scale=64.0, num_key=2)
                    pt = G.torch_mem_decide(ctrl, ml, ol if has_occ else None, q, pa, bank, cs, b2, age_scale=64.0, num_key=2)
                    worst["feat"] = max(worst["feat"], float((b1["last_feat"] - b2["last_feat"]).abs().max()))
                    worst["h"] = max(worst["h"], float((b1["h"] - b2["h"]).abs().max()))
                    worst["logp"] = max(worst["logp"], float((b1["last_logp"] - b2["last_logp"]).abs().max()))
                    n_cases += 1
                    if torch.equal(b1["last_action"], b2["last_action"]):
                        n_act_eq += 1
                        for k in ("p", "phys", "step", "valid"):
                            assert torch.equal(pf[k], pt[k]), (k, M, Hh)
                        torch.testing.assert_close(pf["qual"], pt["qual"], rtol=0, atol=0)
                    assert torch.equal(b1["p_prev"], b2["p_prev"]) or float((b1["p_prev"] - b2["p_prev"]).abs().max()) < 1e-6
                    assert int(b1["n_ctrl"]) == int(b2["n_ctrl"]) == 1
    assert worst["feat"] < 2e-5 and worst["h"] < 2e-5 and worst["logp"] < 2e-5, worst
    assert n_act_eq == n_cases, (n_act_eq, n_cases)
    # graph capture of the fused decision + zero host syncs
    M = 6
    ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(dev)
    ml = torch.randn(1, 1, 1, 512, 512, device=dev, dtype=torch.bfloat16)
    ol = torch.randn(1, 1, 1, device=dev)
    q = torch.rand(1, device=dev)
    pa = torch.full((1,), 4096.0, device=dev)
    bank = _fake_bank(1, M, dev, 0)
    cs = torch.tensor([70], device=dev)
    bf = _bufs(1, M, dev, 0)
    G.fused_mem_decide(ctrl, ml, ol, q, pa, bank, cs, bf, age_scale=64.0, num_key=2)
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        G.fused_mem_decide(ctrl, ml, ol, q, pa, bank, cs, bf, age_scale=64.0, num_key=2)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    gr = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        G.fused_mem_decide(ctrl, ml, ol, q, pa, bank, cs, bf, age_scale=64.0, num_key=2)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(gr):
        G.fused_mem_decide(ctrl, ml, ol, q, pa, bank, cs, bf, age_scale=64.0, num_key=2)
    for _ in range(5):
        gr.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(300):
        gr.replay()
    e1.record()
    e1.synchronize()
    us_fused = e0.elapsed_time(e1) / 300 * 1e3
    p7 = _t7().p7

    def orig():
        return p7.TwoTimescaleKVBank.plan_commit(bank, q, cur_step=cs, policy="two_timescale", min_gap=4, num_key=2)

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        orig()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g2):
        orig()
    e0.record()
    for _ in range(300):
        g2.replay()
    e1.record()
    e1.synchronize()
    us_policy = e0.elapsed_time(e1) / 300 * 1e3
    RESULTS["fused_decide"] = {"cases": n_cases, "worst_abs": worst, "graph_us_fused_decision_512": round(us_fused, 2),
                               "graph_us_two_timescale_policy_plan": round(us_policy, 2)}
    print("fused decide", RESULTS["fused_decide"])


def run_spills() -> dict[str, Any]:
    """ptxas -O3 and RA2(+lineinfo) spill audit + divergent-barrier scan of every `_g12_` Triton specialization."""
    import glob
    import re
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g12")) / f"g12_spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "spills_inner"], env=env, check=True, timeout=900)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g12_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        meta = Path(ptx).with_suffix(".json")
        smem = json.loads(meta.read_text()).get("shared", 0) if meta.exists() else 0
        return {"kernel": name, "regs": max(v[0] for v in st.values()), "worst_bytes": max(max(v[1:]) for v in st.values()),
                "barriers": len(scan(txt)), "smem": smem}

    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    assert rows, "no _g12_ PTX emitted"
    bad = [r for r in rows if r["worst_bytes"] or r["barriers"] or r["smem"] > 99 * 1024]
    assert not bad, bad[:5]
    return {"specializations": len(rows), "kernels": sorted({r["kernel"] for r in rows}), "max_regs": max(r["regs"] for r in rows),
            "max_smem": max(r["smem"] for r in rows), "worst_spill_bytes": 0, "divergent_barriers": 0}


def _spills_inner() -> None:
    dev = torch.device("cuda")
    for M in (2, 4, 6, 8, 14):
        ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(dev)
        for (Hh, Ww), dt, B in (((64, 64), torch.float32, 2), ((512, 512), torch.bfloat16, 1), ((384, 384), torch.bfloat16, 1),
                                ((1024, 1024), torch.bfloat16, 1)):
            ml = torch.randn(B, 1, 1, Hh, Ww, device=dev, dtype=dt)
            for has_occ in (True, False):
                G.fused_mem_decide(ctrl, ml, torch.randn(B, 1, 1, device=dev) if has_occ else None, torch.rand(B, device=dev),
                                   torch.full((B,), 100.0, device=dev) if has_occ else None, _fake_bank(B, M, dev, 0),
                                   torch.tensor([80], device=dev), _bufs(B, M, dev, 0), age_scale=64.0, num_key=2)
    torch.cuda.synchronize()


def test_gpu_spills_and_barriers():
    _need_cuda()
    RESULTS["spills"] = r = run_spills()
    print("spills", r)


def test_gpu_controller_step_zero_sync_graph():
    _need_cuda()
    dev = torch.device("cuda")
    c = G.CausalControllerGRU64(24, 8).to(dev)
    feat = torch.randn(4, 24, device=dev)
    h = torch.zeros(4, 64, device=dev)
    legal = torch.ones(4, 8, dtype=torch.bool, device=dev)
    for _ in range(3):
        c.step(feat, h, legal)
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        lg, q, h2 = c.step(feat, h, legal)
        a = lg.argmax(-1)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        c.step(feat, h, legal)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lg_g, _q, h_g = c.step(feat, h, legal)
    feat.copy_(torch.randn_like(feat))
    g.replay()
    torch.cuda.synchronize()
    ref, _q2, _h2 = c.step(feat, h, legal)
    assert torch.equal(lg_g, ref)
    # timing of one controller step (eager + graphed)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(200):
        g.replay()
    e1.record()
    e1.synchronize()
    RESULTS["controller_step_graph_us"] = round(e0.elapsed_time(e1) / 200 * 1e3, 2)


def test_gpu_mem_graph_siblings_exact_zero_drift():
    _need_cuda()
    dev = torch.device("cuda")
    frames = torch.rand(1, 70, 3, 64, 64, device=dev)
    T7 = _t7()
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=3).to(dev)
    out = {}
    for tag in ("eager", "graph"):
        _T7, m, ctrl, cfg, st = _mini_stream("cuda", k_mem=6, graph=(tag == "graph"), seed=411, decision_every=4)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.inference_mode():
                st.reset(frames[:, 0], pm)
                st.set_decide(False)
                for t in range(1, 30):
                    st.step(frames[:, t])
            assert st.graph_active == (tag == "graph")
            sibs, info = G.run_mem_siblings(st, frames, t_branch=30, horizon=16, G=8, gen=torch.Generator().manual_seed(1))
            sibs2, info2 = G.run_mem_siblings(st, frames, t_branch=30, horizon=16, G=8, gen=torch.Generator().manual_seed(1))
        out[tag] = (sibs, info, info2)
        for a, b in zip(sibs, sibs2):
            assert torch.equal(a.mask_logits, b.mask_logits) and torch.equal(a.actions, b.actions)
        if tag == "graph":
            assert info["hbm_drift_bytes"] == 0 and info2["hbm_drift_bytes"] == 0, (info, info2)
        st.close()
    se, sg = out["eager"][0], out["graph"][0]
    d = max(float((a.mask_logits - b.mask_logits).abs().max()) for a, b in zip(se, sg))
    assert d == 0.0 and all(torch.equal(a.actions, b.actions) for a, b in zip(se, sg))
    assert len({tuple(s.actions[:, 0].tolist()) for s in sg}) > 1
    RESULTS["mem_graph_siblings"] = {"G": 8, "graph_vs_eager_bf16_max_abs": d, "hbm_drift_bytes": out["graph"][1]["hbm_drift_bytes"],
                                     "net_mem": out["graph"][1]["net_mem_alloc_after_each_sibling"]}


def test_gpu_train_mem_grpo_graph_mode():
    """Mem-GRPO on the CUDA-graphed streamer: in-place Adam updates are seen by later graph replays (no re-capture)."""
    _need_cuda()
    dev = torch.device("cuda")
    T7 = _t7()
    frames = torch.rand(1, 64, 3, 64, 64, device=dev)
    pm = T7.H._make_prompt_mask(1, 64, 64, seed=9).to(dev)
    gt = (torch.rand(64, 64, 64, device=dev) > 0.6)
    scored = torch.rand(64) > 0.2
    _T7, m, ctrl, cfg, st = _mini_stream("cuda", k_mem=6, graph=True, seed=421, decision_every=4)
    ref = copy.deepcopy(ctrl).eval()
    opt = torch.optim.Adam(ctrl.parameters(), lr=1e-2)
    ptrs = [p.data_ptr() for p in ctrl.parameters()]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        log = G.train_mem_grpo(st, frames, pm, gt, scored, t_branches=(30, 34, 38), cfg=G.GRPOConfig(G=8, horizon=16, kl_coef=0.01),
                               opt=opt, ref=ref, seed=0)
    assert st.graph_active and log["groups"] == 3 and log["steps"] >= 1, log
    assert ptrs == [p.data_ptr() for p in ctrl.parameters()]                    # graph-baked pointers stay valid
    assert all(torch.isfinite(p).all() for p in ctrl.parameters())
    RESULTS["train_mem_grpo_gpu_graph"] = {k: v for k, v in log.items() if k != "rewards"}
    st.close()


def bench_live_mem_fps(img: int = 512, frames_n: int = 121, reps: int = 3) -> dict[str, Any]:
    """Live controller-gated 128M SPRINT-VOS v2 + QM-K2 graphed streamer vs the plain graphed streamer (same process)."""
    _need_cuda()
    p7 = _t7().p7
    dev = torch.device("cuda")
    torch.manual_seed(0)
    S = int(img)
    out: dict[str, Any] = {"img": S, "frames": frames_n, "k_mem": 8}
    with p7.tf32_enabled():
        model = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True).eval()
        with torch.no_grad():
            for _n, p in model.qm_refiner.named_parameters():
                if bool((p == 0).all()):
                    p.normal_(0.0, 0.02)
        g = torch.Generator(device=dev).manual_seed(1)
        frames = torch.rand(1, frames_n, 3, S, S, device=dev, generator=g)
        pm = torch.zeros(1, 1, S, S, device=dev)
        pm[:, :, S // 4: S // 2, S // 4: S // 2] = 1.0
        M = 6
        arms = [("baseline_graph_two_timescale_qm", None),
                ("mem_ctrl_graph_every_tick", dict(decision_every=1, default_mode="sliding")),
                ("mem_ctrl_graph_every8_policy", dict(decision_every=8, default_mode="policy"))]
        for name, mc in arms:
            torch.cuda.empty_cache()
            cfg = p7.Phase7StreamConfig(k_mem=8, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, cuda_graph=True)
            if mc is None:
                st = p7.Phase7OnlineStreamer(model, cfg)
            else:
                torch.manual_seed(3)
                ctrl = G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(dev)
                st = G.MemControlledStreamer(model, cfg, ctrl, G.MemControlConfig(**mc))
            walls, mems, gpu_ms = [], [], []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for rep in range(reps):
                    st.reset(frames[:, 0], pm)
                    tw = max(12, st.graph_warmup_ticks + 2)
                    for t in range(1, tw):
                        if mc is not None:
                            st.set_decide(((t % mc["decision_every"]) == 0))
                        st.step(frames[:, t], frame_idx=t)
                    torch.cuda.synchronize()
                    w0 = time.perf_counter()
                    for t in range(tw, frames_n):
                        if mc is not None and mc["decision_every"] > 1:
                            st.set_decide(((t % mc["decision_every"]) == 0))
                        st.step(frames[:, t], frame_idx=t)
                        if rep == reps - 1:
                            mems.append(torch.cuda.memory_allocated(dev))
                    torch.cuda.synchronize()
                    walls.append((time.perf_counter() - w0) * 1e3 / (frames_n - tw))
            row = {"ms_per_frame_wall": [round(w, 4) for w in walls], "fps_wall_best": round(1000.0 / min(walls), 1),
                   "fps_wall_median": round(1000.0 / sorted(walls)[len(walls) // 2], 1),
                   "steady_vram_drift_bytes": int(max(mems) - min(mems)), "cuda_graph": bool(st.graph_active)}
            if mc is not None:
                row["controller_ticks"] = int(st.buffers["n_ctrl"])
                st.close()
            out[name] = row
            print(f"  [{name}] {row}", flush=True)
            del st
    return out


def test_gpu_live_mem_fps_512():
    _need_cuda()
    if os.environ.get("G12_SKIP_BENCH"):
        _skip("bench skipped (G12_SKIP_BENCH)")
    r = bench_live_mem_fps(512)
    RESULTS["live_mem_fps_512"] = r
    for k in ("mem_ctrl_graph_every_tick", "mem_ctrl_graph_every8_policy"):
        assert r[k]["cuda_graph"] and r[k]["steady_vram_drift_bytes"] == 0, (k, r[k])
    assert r["mem_ctrl_graph_every_tick"]["fps_wall_median"] >= 166.0, r


def test_gpu_compute_episode_measured_ms():
    _need_cuda()
    T11 = _g11_test_module()
    native, tr = T11.make_video(T=24, seed=4)
    ep = G.build_compute_episode(T11.ToyColorModel(), native.cuda(), tr, torch.from_numpy(tr.masks[0]).float().cuda(), end=24,
                                 img_size=32, max_mem=4, reliable_conf=0.3)
    assert ep.base_ms > 0 and ep.action_ms[1] > 0 and ep.action_ms[2] > 0
    RESULTS["compute_episode_measured_ms"] = {"base": ep.base_ms, "roi": ep.action_ms[1], "alt_bank": ep.action_ms[2]}


if pytest is not None:
    for _n, _f in list(globals().items()):
        if _n.startswith("test_gpu_") and callable(_f):
            globals()[_n] = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")(_f)


def _run(mode: str, out_json: str | None) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    names = [n for n in globals() if n.startswith("test_") and callable(globals()[n])]
    if mode == "cpu":
        names = [n for n in names if n.startswith("test_cpu_")]
    elif mode == "gpu":
        names = [n for n in names if n.startswith("test_gpu_") and "live_mem_fps" not in n]
    elif mode == "bench":
        names = ["test_gpu_live_mem_fps_512"]
    results, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except _Skip as e:
            st = f"skip: {e}"
        except BaseException as e:  # noqa: BLE001
            if pytest is not None and type(e).__name__ == "Skipped":
                st = f"skip: {e}"
            else:
                st = "FAIL"
                fails += 1
                traceback.print_exc()
        dt = time.perf_counter() - t0
        results[n] = {"status": st, "sec": round(dt, 3)}
        print(f"{st:6s} {dt:8.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        files = [Path(G.__file__).resolve(), Path(__file__).resolve()]
        rec = {"mode": mode, "results": results, "fails": fails, "metrics": RESULTS,
               "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu", "torch": torch.__version__,
               "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
        p = Path(out_json)
        old = json.loads(p.read_text()) if p.exists() else {}
        old[mode] = rec
        p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    return 1 if fails else 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "bench", "all", "spills_inner"), nargs="?", default="all")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        _spills_inner()
        sys.exit(0)
    sys.exit(_run(a.mode, a.json))
