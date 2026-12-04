#!/usr/bin/env python3
"""Task G12-A: Phase 8.3 / Phase 9 `Gate-GRPO` / `Compute-GRPO` / `Mem-GRPO` + supervised / bandit benchmark harness.

Built on the G11-B harness (`g11_phase6_oracle_preproc_harness`: Walnut-exact HMM / memory / metrics, `unknown_void`
exclusion, exact prefix `ComputeBudget`) and the G6/G10 128M streamer (`phase7_128m_online_distill.Phase7OnlineStreamer`).
No edits to either; the 128M memory controller hooks the streamer per tick (instance-level, buried-safe).

Layout
  1. `CausalControllerGRU64`      64-unit strictly causal GRU (manual GRU cell == `nn.GRUCell` math), masked policy head
                                  + action-value head, `step()` is pure tensor ops (0 host syncs, CUDA-graph capturable).
  2. Tabular frozen-backbone envs  `TabularEpisode` (per-frame per-action protocol J&F, `scored` mask = unknown_void /
                                  unlabeled / prompt frames excluded, per-action measured ms), `BudgetSpec` (G11-B exact
                                  prefix pass cap AND `<= max_ratio` latency cap at every prefix), batched causal
                                  `rollout_tabular`, additive reward `R = S - lam * (C / C_base - 1)`.
  3. Three matched regimes         (1) imitation warm-start (BC on the exact DP counterfactual oracle),
                                  (2) supervised action-value regression (tuned) + LinUCB contextual bandit,
                                  (3) clipped GRPO (G in [4, 16], group-normalised advantages, zero-variance / NaN group
                                  guard, clipped ratio, optional k3 KL anchor to the frozen imitation policy).
                                  `benchmark_regimes` runs them at matched frame-evaluation cost.
  4. 400M Phase 8.3 builders       `build_gate_episode` (a: presence / knee / hard-empty gating; 0.00 ms backbone overhead)
                                  `build_compute_episode` (b: native-HD ROI zoom / pre-occlusion alternate bank).
  5. 128M Phase 9 Mem-GRPO         `MemControlledStreamer`: per-tick write controller on the live two-timescale KV bank
                                  ({skip_write, sliding_only, replace_slot_j}), exact state snapshot / restore (eager AND
                                  CUDA-graph static buffers), `run_mem_siblings` (G sibling rollouts from one identical
                                  prefix), `mem_grpo_update`.

Reward contract: `S` is the mean per-frame J&F over SCORED frames only (unknown_void / unlabeled / <= prompt excluded);
the scored set is action independent, so `R` decomposes additively per frame (used by the DP oracle and the value
targets). Causality contract: the controller output at t depends only on observations <= t (tested).
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase6_oracle_preproc_harness as G11

NEG_INF = -1.0e9

# =============================================================================
# 1. Causal controller
# =============================================================================


class CausalControllerGRU64(nn.Module):
    """Strictly causal 64-unit GRU controller with a masked policy head and an action-value head.

    The cell is written out (`r, z, n` gates, `nn.GRUCell` semantics) so that `step` is a handful of fused-friendly
    tensor ops: no host syncs, static shapes, CUDA-graph capturable. Inputs are standardised by fixed buffers
    (`fit_normalizer`)."""

    def __init__(self, n_feat: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_feat, self.n_actions, self.hidden = int(n_feat), int(n_actions), int(hidden)
        self.cell = nn.GRUCell(self.n_feat, self.hidden)
        self.pi = nn.Linear(self.hidden, self.n_actions)
        self.q = nn.Linear(self.hidden, self.n_actions)
        self.register_buffer("feat_mean", torch.zeros(self.n_feat))
        self.register_buffer("feat_inv_std", torch.ones(self.n_feat))

    @torch.no_grad()
    def fit_normalizer(self, feats: torch.Tensor) -> None:
        x = feats.reshape(-1, self.n_feat).double()
        self.feat_mean.copy_(x.mean(0).float())
        self.feat_inv_std.copy_((1.0 / x.std(0, unbiased=False).clamp_min(1e-3)).float())

    def _cell(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        c = self.cell
        gi = F.linear(x, c.weight_ih, c.bias_ih)
        gh = F.linear(h, c.weight_hh, c.bias_hh)
        i_r, i_z, i_n = gi.chunk(3, dim=-1)
        h_r, h_z, h_n = gh.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h

    def step(self, feat: torch.Tensor, h: torch.Tensor, legal: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One causal step: `(feat [B, F], h [B, H], legal [B, A]) -> (masked logits [B, A], q [B, A], h' [B, H])`.
        Always FP32 (autocast disabled locally) so in-rollout log-probs equal the training recompute exactly."""
        with torch.autocast(device_type=feat.device.type, enabled=False):
            x = (feat.float() - self.feat_mean) * self.feat_inv_std
            h2 = self._cell(x, h.float())
            logits = self.pi(h2)
            if legal is not None:
                logits = torch.where(legal, logits, torch.full_like(logits, NEG_INF))
            return logits, self.q(h2), h2

    def forward(self, feats: torch.Tensor, legal: torch.Tensor | None = None, h0: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence form `(feats [B, T, F], legal [B, T, A]) -> (logits [B, T, A], q [B, T, A])` (causal loop)."""
        B, T, _ = feats.shape
        h = feats.new_zeros(B, self.hidden, dtype=torch.float32) if h0 is None else h0.float()
        lg, qs = [], []
        for t in range(T):
            l_t, q_t, h = self.step(feats[:, t], h, None if legal is None else legal[:, t])
            lg.append(l_t)
            qs.append(q_t)
        if T == 0:
            z = feats.new_zeros(B, 0, self.n_actions)
            return z, z
        return torch.stack(lg, 1), torch.stack(qs, 1)

    def init_hidden(self, B: int, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.zeros(B, self.hidden, device=device if device is not None else self.feat_mean.device)


def masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    lg = torch.where(legal, logits, torch.full_like(logits, NEG_INF))
    return torch.log_softmax(lg, dim=-1)


def gumbel_noise(shape: Sequence[int], gen: torch.Generator) -> torch.Tensor:
    u = torch.rand(tuple(shape), generator=gen, dtype=torch.float64).clamp_(1e-12, 1.0 - 1e-12)
    return (-torch.log(-torch.log(u))).float()


# =============================================================================
# 2. Tabular frozen-backbone environments (Gate / Compute)
# =============================================================================


@dataclass
class TabularEpisode:
    """Counterfactual table of one frozen-backbone stream. Row t = frame t of the evaluated window.

    `scores[t, a]` is the per-frame protocol J&F in [0, 1] of the output action a would emit (only read where
    `scored[t]` and `avail[t, a]`); `scored` is False for unknown_void / unlabeled / <= prompt frames (action
    independent). `action_ms[a]` is the measured EXTRA inference time of action a (0 for the base emit), `base_ms` the
    base pass time; `extra_pass[a]` marks actions that consume one extra backbone pass (G11-B `ComputeBudget`)."""

    recording_id: str
    feats: torch.Tensor                 # [T, F] float32 causal, action-independent features
    scores: torch.Tensor                # [T, A] float64
    scored: torch.Tensor                # [T] bool
    avail: torch.Tensor                 # [T, A] bool (static availability, e.g. ROI needs a reliable box)
    action_names: tuple[str, ...]
    action_ms: tuple[float, ...]
    base_ms: float
    extra_pass: tuple[bool, ...]

    def __post_init__(self) -> None:
        T, A = self.scores.shape
        if self.feats.shape[0] != T or self.scored.shape != (T,) or self.avail.shape != (T, A):
            raise ValueError("TabularEpisode shape mismatch")
        if len(self.action_names) != A or len(self.action_ms) != A or len(self.extra_pass) != A:
            raise ValueError("per-action metadata length != A")
        if not bool(self.avail[:, 0].all()):
            raise ValueError("action 0 (base emit) must always be available")
        if self.extra_pass[0] or self.action_ms[0] != 0.0:
            raise ValueError("action 0 must be the free base emit")
        sa = self.scores[self.scored][self.avail[self.scored]]
        if sa.numel() and not bool(torch.isfinite(sa).all()):
            raise ValueError("non-finite score on a scored, available (frame, action)")
        if not (self.base_ms > 0.0):
            raise ValueError("base_ms must be > 0")

    @property
    def T(self) -> int:
        return int(self.scores.shape[0])

    @property
    def A(self) -> int:
        return int(self.scores.shape[1])


@dataclass(frozen=True)
class BudgetSpec:
    """Exact per-prefix limits: extra passes <= floor(pass_frac * n_base) (G11-B rule) AND
    total_ms <= max_ratio * n_base * base_ms, both after every frame. `None` disables a limit."""

    pass_frac: float | None = None
    max_ratio: float | None = None


class BudgetState:
    """Causal budget tracker for one trajectory (prefix-exact, never exceeded)."""

    def __init__(self, ep: TabularEpisode, spec: BudgetSpec) -> None:
        self.ep, self.spec = ep, spec
        self.cb = G11.ComputeBudget(spec.pass_frac) if spec.pass_frac is not None else None
        self.n_base = 0
        self.total_ms = 0.0
        self.extra = 0

    def begin_frame(self) -> None:
        self.n_base += 1
        self.total_ms += self.ep.base_ms
        if self.cb is not None:
            self.cb.on_base_pass()

    def can(self, a: int) -> bool:
        if a == 0:
            return True
        if self.ep.extra_pass[a] and self.cb is not None and not self.cb.can_spend():
            return False
        if self.spec.max_ratio is not None:
            lim = self.spec.max_ratio * self.n_base * self.ep.base_ms
            if self.total_ms + self.ep.action_ms[a] > lim + 1e-9:
                return False
        return True

    def take(self, a: int) -> None:
        if not self.can(a):
            raise RuntimeError(f"budget violation: action {a} at frame {self.n_base - 1}")
        if a != 0:
            if self.ep.extra_pass[a]:
                self.extra += 1
                if self.cb is not None:
                    self.cb.spend()
            self.total_ms += self.ep.action_ms[a]

    def ratio(self) -> float:
        return self.total_ms / max(1e-12, self.n_base * self.ep.base_ms)

    def dyn_feats(self) -> list[float]:
        """Causal budget features at the current frame (after its base pass): extra passes still spendable now
        (normalised by the window cap rate) and latency headroom in base-pass units."""
        if self.cb is not None:
            pas = (math.floor(self.cb.frac * self.n_base + 1e-9) - self.extra) / max(1.0, self.cb.frac * 100.0)
        else:
            pas = 1.0
        if self.spec.max_ratio is not None:
            lat = (self.spec.max_ratio * self.n_base * self.ep.base_ms - self.total_ms) / self.ep.base_ms
        else:
            lat = 1.0
        return [float(pas), float(lat)]


N_DYN = 2


def obs_dim(ep_or_feat: TabularEpisode | int, n_actions: int | None = None) -> int:
    if isinstance(ep_or_feat, TabularEpisode):
        return int(ep_or_feat.feats.shape[1]) + ep_or_feat.A + N_DYN
    return int(ep_or_feat) + int(n_actions) + N_DYN


def frame_rewards(ep: TabularEpisode, lam: float, t0: int = 0, t1: int | None = None) -> torch.Tensor:
    """Additive per-frame reward table `r[t, a]` (float64, illegal entries = 0) with sum_t r[t, a_t] == R exactly:
    `r = scored * scores / n_scored - lam * action_ms / (n * base_ms)`."""
    t1 = ep.T if t1 is None else t1
    sl = slice(t0, t1)
    n = t1 - t0
    sc = ep.scored[sl]
    n_s = int(sc.sum())
    sco = torch.where(sc[:, None] & ep.avail[sl], ep.scores[sl], torch.zeros_like(ep.scores[sl]))
    r = sco / max(1, n_s) if n_s else torch.zeros_like(sco)
    ms = torch.tensor(ep.action_ms, dtype=torch.float64)
    r = r - lam * ms[None, :] / (n * ep.base_ms)
    return r


def trajectory_return(ep: TabularEpisode, actions: Sequence[int], lam: float, t0: int = 0) -> dict[str, float]:
    """Exact `R = S - lam * (C / C_base - 1)` over frames [t0, t0 + len(actions)); S over scored frames only."""
    t1 = t0 + len(actions)
    sc = ep.scored[t0:t1]
    n_s = int(sc.sum())
    s_vals = [float(ep.scores[t0 + i, a]) for i, a in enumerate(actions) if bool(sc[i])]
    S = float(np.mean(s_vals)) if n_s else float("nan")
    C = sum(ep.base_ms + ep.action_ms[a] for a in actions)
    ratio = C / (len(actions) * ep.base_ms) if actions else 1.0
    return {"R": S - lam * (ratio - 1.0), "S": S, "cost_ratio": ratio, "n_scored": n_s}


@dataclass
class Trajectories:
    """G batched trajectories over one window: obs [G, T, F_o], legal [G, T, A], actions [G, T], logp [G, T]."""

    obs: torch.Tensor
    legal: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    rewards: torch.Tensor           # [G] float64 (NaN when the window has no scored frame)
    S: torch.Tensor
    cost_ratio: torch.Tensor
    max_prefix_ratio: torch.Tensor  # [G] max over prefixes of total_ms / (n_base * base_ms)
    max_prefix_extra_excess: torch.Tensor  # [G] max(extra - floor(frac * n_base)) (<= 0 when exact)
    t0: int


@torch.no_grad()
def rollout_tabular(ctrl: CausalControllerGRU64 | None, ep: TabularEpisode, *, G: int = 1, lam: float = 0.0,
                    budget: BudgetSpec = BudgetSpec(), t0: int = 0, t1: int | None = None, sample: bool = False,
                    gen: torch.Generator | None = None, prefix_actions: Sequence[int] | None = None,
                    policy_fn: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None) -> Trajectories:
    """Batched causal rollout of G siblings over window [t0, t1) from an identical warmed prefix.

    The prefix [0, t0) is replayed with `prefix_actions` (default: base emit) so the GRU state and the budget
    state are identical across siblings at t0 (exact branching). Actions come from `ctrl` (greedy, or sampled
    with Gumbel-max noise from `gen`) or from `policy_fn(t, obs [G, F_o], legal [G, A]) -> [G]`."""
    t1 = ep.T if t1 is None else int(t1)
    A = ep.A
    Fo = obs_dim(ep)
    pre = list(prefix_actions) if prefix_actions is not None else [0] * t0
    if len(pre) != t0:
        raise ValueError("prefix_actions must cover [0, t0)")
    states = [BudgetState(ep, budget) for _ in range(G)]
    prev = torch.zeros(G, A)
    h = ctrl.init_hidden(G, "cpu") if ctrl is not None else None
    dev = ctrl.feat_mean.device if ctrl is not None else torch.device("cpu")
    if h is not None:
        h = h.to(dev)
    obs_l, leg_l, act_l, lp_l = [], [], [], []
    ratios = torch.zeros(G, dtype=torch.float64)
    excess = torch.full((G,), -1e9, dtype=torch.float64)
    for t in range(t1):
        for s in states:
            s.begin_frame()
        legal = torch.tensor([[bool(ep.avail[t, a]) and s.can(a) for a in range(A)] for s in states])
        dyn = torch.tensor([s.dyn_feats() for s in states], dtype=torch.float32)
        ob = torch.cat([ep.feats[t].float().expand(G, -1), prev, dyn], dim=1)
        if t < t0:
            a_t = torch.full((G,), int(pre[t]), dtype=torch.long)
            if ctrl is not None:
                _l, _q, h = ctrl.step(ob.to(dev), h, legal.to(dev))
            lp_t = torch.zeros(G)
        else:
            if policy_fn is not None:
                a_t = policy_fn(t, ob, legal).long().cpu()
                lp_t = torch.zeros(G)
                if ctrl is not None:
                    _l, _q, h = ctrl.step(ob.to(dev), h, legal.to(dev))
            else:
                assert ctrl is not None
                logits, _q, h = ctrl.step(ob.to(dev), h, legal.to(dev))
                logits = logits.cpu()
                lsm = masked_log_softmax(logits, legal)
                if sample:
                    assert gen is not None
                    z = torch.where(legal, logits + gumbel_noise((G, A), gen), torch.full_like(logits, NEG_INF))
                    a_t = z.argmax(-1)
                else:
                    a_t = logits.argmax(-1)
                lp_t = lsm.gather(1, a_t[:, None])[:, 0]
            obs_l.append(ob)
            leg_l.append(legal)
            act_l.append(a_t)
            lp_l.append(lp_t)
        for g, s in enumerate(states):
            a = int(a_t[g])
            if not bool(legal[g, a]):
                raise RuntimeError(f"illegal action {a} chosen at t={t}")
            s.take(a)
            if t >= t0:
                ratios[g] = max(float(ratios[g]), s.ratio())
                if s.cb is not None:
                    excess[g] = max(float(excess[g]), s.extra - math.floor(s.cb.frac * s.n_base + 1e-9))
        prev = F.one_hot(a_t, A).float()
    acts = torch.stack(act_l, 1) if act_l else torch.zeros(G, 0, dtype=torch.long)
    rets = [trajectory_return(ep, acts[g].tolist(), lam, t0) for g in range(G)]
    W = t1 - t0
    return Trajectories(
        obs=torch.stack(obs_l, 1) if obs_l else torch.zeros(G, 0, Fo),
        legal=torch.stack(leg_l, 1) if leg_l else torch.zeros(G, 0, A, dtype=torch.bool),
        actions=acts, logp=torch.stack(lp_l, 1) if lp_l else torch.zeros(G, 0),
        rewards=torch.tensor([r["R"] for r in rets], dtype=torch.float64),
        S=torch.tensor([r["S"] for r in rets], dtype=torch.float64),
        cost_ratio=torch.tensor([r["cost_ratio"] for r in rets], dtype=torch.float64),
        max_prefix_ratio=ratios, max_prefix_extra_excess=excess if W else torch.zeros(G, dtype=torch.float64), t0=t0,
    )


def oracle_actions(ep: TabularEpisode, lam: float, budget: BudgetSpec = BudgetSpec()) -> list[int]:
    """Exact counterfactual oracle over the whole episode: maximises the additive return under the per-prefix budget
    (DP over the per-extra-action usage counts; prefix legality identical to `BudgetState`)."""
    t0, t1 = 0, ep.T
    r = frame_rewards(ep, lam, t0, t1)
    A = ep.A
    extras = [a for a in range(1, A)]
    # state: tuple(counts per extra action) -> (value, back-pointer list index)
    frontier: dict[tuple[int, ...], float] = {tuple(0 for _ in extras): 0.0}
    back: list[dict[tuple[int, ...], tuple[tuple[int, ...], int]]] = []
    for i, t in enumerate(range(t0, t1)):
        n_base = t + 1                                   # base passes so far, including frame t
        nxt: dict[tuple[int, ...], float] = {}
        bp: dict[tuple[int, ...], tuple[tuple[int, ...], int]] = {}
        for st, v in sorted(frontier.items()):
            for a in range(A):
                if not bool(ep.avail[t, a]):
                    continue
                ns = list(st)
                if a != 0:
                    ns[extras.index(a)] += 1
                ns_t = tuple(ns)
                if not _budget_ok(ep, budget, ns_t, extras, n_base):
                    continue
                val = v + float(r[i, a])
                if ns_t not in nxt or val > nxt[ns_t] + 1e-15:
                    nxt[ns_t] = val
                    bp[ns_t] = (st, a)
        frontier = nxt
        back.append(bp)
    if not frontier:
        return []
    best = max(sorted(frontier), key=lambda k: (frontier[k], -sum(k)))
    acts: list[int] = []
    cur = best
    for bp in reversed(back):
        prev_st, a = bp[cur]
        acts.append(a)
        cur = prev_st
    return acts[::-1]


def _budget_ok(ep: TabularEpisode, spec: BudgetSpec, counts: tuple[int, ...], extras: list[int], n_base: int) -> bool:
    n_pass = sum(c for c, a in zip(counts, extras) if ep.extra_pass[a])
    if spec.pass_frac is not None and n_pass > math.floor(spec.pass_frac * n_base + 1e-9):
        return False
    if spec.max_ratio is not None:
        ms = n_base * ep.base_ms + sum(c * ep.action_ms[a] for c, a in zip(counts, extras))
        if ms > spec.max_ratio * n_base * ep.base_ms + 1e-9:
            return False
    return True


# =============================================================================
# 3. Training regimes
# =============================================================================


def _teacher_forced(ep: TabularEpisode, actions: Sequence[int], budget: BudgetSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """(obs [T, F_o], legal [T, A]) along a fixed action sequence (same causal construction as `rollout_tabular`)."""
    tr = rollout_tabular(None, ep, G=1, budget=budget, policy_fn=lambda t, ob, lg: torch.tensor([actions[t]]))
    return tr.obs[0], tr.legal[0]


def train_bc(ctrl: CausalControllerGRU64, episodes: Sequence[TabularEpisode], *, lam: float, budget: BudgetSpec = BudgetSpec(),
             epochs: int = 30, lr: float = 3e-3, seed: int = 0) -> dict[str, Any]:
    """Regime 1: imitation warm-start on the exact DP oracle (teacher forced). CE only on scored frames with > 1
    legal action (unknown_void / unlabeled frames carry no target)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    data = []
    for ep in episodes:
        acts = oracle_actions(ep, lam, budget)
        ob, lg = _teacher_forced(ep, acts, budget)
        w = ep.scored & (lg.sum(-1) > 1)
        data.append((ob, lg, torch.tensor(acts, dtype=torch.long), w))
    opt = torch.optim.Adam(ctrl.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        for i in torch.randperm(len(data), generator=g).tolist():
            ob, lg, a, w = data[i]
            if not bool(w.any()):
                continue
            logits, _q = ctrl(ob[None], lg[None])
            lsm = masked_log_softmax(logits[0], lg)
            nll = -lsm.gather(1, a[:, None])[:, 0]
            loss = torch.where(w, nll, torch.zeros_like(nll)).sum() / w.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    return {"frame_evals": sum(ep.T * ep.A for ep in episodes), "final_loss": losses[-1] if losses else float("nan")}


def train_action_value(ctrl: CausalControllerGRU64, episodes: Sequence[TabularEpisode], *, lam: float,
                       budget: BudgetSpec = BudgetSpec(), epochs: int = 30, lr: float = 3e-3, weight_decay: float = 0.0,
                       seed: int = 0) -> dict[str, Any]:
    """Regime 2a: supervised action-value regression of the q-head on the counterfactual per-frame reward
    `scores[t, a] - lam * ms[a] / base_ms` (all available actions observed; scored frames only)."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    data = []
    for ep in episodes:
        acts = oracle_actions(ep, lam, budget)
        ob, lg = _teacher_forced(ep, acts, budget)
        ms = torch.tensor(ep.action_ms, dtype=torch.float64)
        w = ep.scored[:, None] & ep.avail
        raw = ep.scores - lam * ms[None] / ep.base_ms
        tgt = torch.where(w, raw, torch.zeros_like(raw)).float()     # unscored / unavailable never enter (no NaN grads)
        data.append((ob, lg, tgt, w))
    opt = torch.optim.Adam(ctrl.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        for i in torch.randperm(len(data), generator=g).tolist():
            ob, lg, tgt, w = data[i]
            if not bool(w.any()):
                continue
            _l, q = ctrl(ob[None], lg[None])
            err = torch.where(w, (q[0] - tgt) ** 2, torch.zeros_like(tgt))
            loss = err.sum() / w.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {"frame_evals": sum(ep.T * ep.A for ep in episodes)}


def tune_action_value(make_ctrl: Callable[[], CausalControllerGRU64], train_eps: Sequence[TabularEpisode],
                      dev_eps: Sequence[TabularEpisode], *, lam: float, budget: BudgetSpec = BudgetSpec(),
                      grid: Sequence[dict[str, float]] = ({"lr": 3e-3, "weight_decay": 0.0}, {"lr": 1e-2, "weight_decay": 0.0},
                                                          {"lr": 3e-3, "weight_decay": 1e-4}),
                      epochs: int = 30, seed: int = 0) -> tuple[CausalControllerGRU64, dict[str, Any]]:
    """'Tuned' regression: deterministic grid over optimiser settings, selected on dev return (greedy q policy)."""
    best: tuple[float, Any, dict[str, float]] = (-math.inf, None, {})
    for hp in grid:
        c = make_ctrl()
        train_action_value(c, train_eps, lam=lam, budget=budget, epochs=epochs, seed=seed, **hp)
        r = evaluate_policy(c, dev_eps, lam=lam, budget=budget, use_q=True)["mean_R"]
        if r > best[0] + 1e-12:
            best = (r, c, dict(hp))
    return best[1], {"dev_R": best[0], "hp": best[2], "frame_evals": len(grid) * sum(ep.T * ep.A for ep in train_eps)}


class LinUCBBandit:
    """Regime 2b: disjoint LinUCB contextual bandit on the causal observation (partial feedback: only the chosen
    action's per-frame reward is revealed)."""

    def __init__(self, n_feat: int, n_actions: int, alpha: float = 0.5, ridge: float = 1.0) -> None:
        self.A_inv = [torch.eye(n_feat + 1, dtype=torch.float64) / ridge for _ in range(n_actions)]
        self.b = [torch.zeros(n_feat + 1, dtype=torch.float64) for _ in range(n_actions)]
        self.alpha = float(alpha)
        self.n_actions = n_actions
        self.updates = 0

    @staticmethod
    def _x(ob: torch.Tensor) -> torch.Tensor:
        return torch.cat([ob.double(), torch.ones(1, dtype=torch.float64)])

    def scores(self, ob: torch.Tensor, explore: bool) -> torch.Tensor:
        x = self._x(ob)
        out = torch.empty(self.n_actions, dtype=torch.float64)
        for a in range(self.n_actions):
            th = self.A_inv[a] @ self.b[a]
            out[a] = th @ x + (self.alpha * torch.sqrt(x @ self.A_inv[a] @ x) if explore else 0.0)
        return out

    def act(self, ob: torch.Tensor, legal: torch.Tensor, explore: bool) -> int:
        s = torch.where(legal, self.scores(ob, explore), torch.full((self.n_actions,), -math.inf, dtype=torch.float64))
        return int(s.argmax())

    def update(self, ob: torch.Tensor, a: int, r: float) -> None:
        x = self._x(ob)
        Ai = self.A_inv[a]
        Ax = Ai @ x
        self.A_inv[a] = Ai - torch.outer(Ax, Ax) / (1.0 + x @ Ax)          # Sherman-Morrison
        self.b[a] = self.b[a] + r * x
        self.updates += 1


def train_bandit(bandit: LinUCBBandit, episodes: Sequence[TabularEpisode], *, lam: float, budget: BudgetSpec = BudgetSpec(),
                 epochs: int = 3, seed: int = 0) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    evals = 0
    for _ in range(epochs):
        for i in torch.randperm(len(episodes), generator=g).tolist():
            ep = episodes[i]
            ms = ep.action_ms

            def pol(t: int, ob: torch.Tensor, legal: torch.Tensor, ep=ep, ms=ms) -> torch.Tensor:
                a = bandit.act(ob[0], legal[0], explore=True)
                if bool(ep.scored[t]):                      # unknown_void / unlabeled frames reveal no reward
                    bandit.update(ob[0], a, float(ep.scores[t, a]) - lam * ms[a] / ep.base_ms)
                return torch.tensor([a])

            rollout_tabular(None, ep, G=1, lam=lam, budget=budget, policy_fn=pol)
            evals += ep.T
    return {"frame_evals": evals, "updates": bandit.updates}


def bandit_policy_fn(bandit: LinUCBBandit) -> Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]:
    return lambda t, ob, lg: torch.tensor([bandit.act(ob[i], lg[i], explore=False) for i in range(ob.shape[0])])


# ---- GRPO -----------------------------------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    G: int = 8
    clip: float = 0.2
    kl_coef: float = 0.0
    lr: float = 1e-3
    inner_epochs: int = 2
    lam: float = 0.0
    horizon: int = 60
    std_eps: float = 1e-6
    min_group_std: float = 1e-9
    """Groups whose reward std is below this are TIED: advantages set to exactly 0 (logged, never amplified)."""

    def __post_init__(self) -> None:
        if not (4 <= int(self.G) <= 16):
            raise ValueError(f"GRPO group size G must be in [4, 16], got {self.G}")


def group_advantages(rewards: torch.Tensor, *, std_eps: float = 1e-6, min_group_std: float = 1e-9) -> tuple[torch.Tensor, dict[str, Any]]:
    """Group-normalised advantages `(R - mean) / (std + eps)` with degenerate-group guards: NaN rewards (no scored
    frame) or a zero-variance (tied) group -> all-zero advantages. Never returns NaN / Inf."""
    r = rewards.double()
    info = {"tied": False, "nan_group": False}
    if not bool(torch.isfinite(r).all()):
        info["nan_group"] = True
        return torch.zeros_like(r), info
    std = r.std(unbiased=False)
    if float(std) < min_group_std:
        info["tied"] = True
        return torch.zeros_like(r), info
    return (r - r.mean()) / (std + std_eps), info


def grpo_loss(ctrl: CausalControllerGRU64, ref: CausalControllerGRU64 | None, obs: torch.Tensor, legal: torch.Tensor,
              actions: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, *, clip: float, kl_coef: float,
              h0: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped surrogate over decision steps with > 1 legal action; k3 KL to the frozen reference."""
    dev = ctrl.feat_mean.device
    obs, legal, actions, old_logp, adv = obs.to(dev), legal.to(dev), actions.to(dev), old_logp.to(dev), adv.to(dev)
    logits, _q = ctrl(obs, legal, h0)
    lsm = masked_log_softmax(logits, legal)
    lp = lsm.gather(2, actions[..., None])[..., 0]
    dec = legal.sum(-1) > 1
    ratio = torch.exp(torch.where(dec, lp - old_logp, torch.zeros_like(lp)))
    A = adv.float()[:, None].expand_as(lp)
    surr = torch.minimum(ratio * A, ratio.clamp(1.0 - clip, 1.0 + clip) * A)
    n = dec.sum().clamp_min(1)
    loss = -torch.where(dec, surr, torch.zeros_like(surr)).sum() / n
    kl = torch.zeros((), device=dev)
    if ref is not None and kl_coef > 0.0:
        with torch.no_grad():
            rl, _ = ref(obs, legal, h0)
            rlp = masked_log_softmax(rl, legal).gather(2, actions[..., None])[..., 0]
        d = torch.where(dec, rlp - lp, torch.zeros_like(lp))
        kl = (torch.exp(d) - d - 1.0)
        kl = torch.where(dec, kl, torch.zeros_like(kl)).sum() / n
        loss = loss + kl_coef * kl
    return loss, {"kl": float(kl.detach()), "clip_frac": float(((ratio - 1.0).abs() > clip).float().mean().detach())}


def train_grpo(ctrl: CausalControllerGRU64, episodes: Sequence[TabularEpisode], cfg: GRPOConfig, *,
               budget: BudgetSpec = BudgetSpec(), iters: int = 20, seed: int = 0,
               ref: CausalControllerGRU64 | None = None) -> dict[str, Any]:
    """Regime 3: clipped GRPO. Each iteration samples one group of G continuations per episode from an identical
    prefix (warmed by the current greedy policy up to a seeded branch point), group-normalises the window returns
    and takes `inner_epochs` clipped steps on the logged trajectories."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(ctrl.parameters(), lr=cfg.lr)
    log = {"groups": 0, "tied_groups": 0, "nan_groups": 0, "frame_evals": 0, "loss": []}
    if ref is None:
        ref = copy.deepcopy(ctrl).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    for _ in range(iters):
        for i in torch.randperm(len(episodes), generator=gen).tolist():
            ep = episodes[i]
            H = min(cfg.horizon, ep.T)
            t0 = int(torch.randint(0, ep.T - H + 1, (1,), generator=gen))
            prefix = rollout_tabular(ctrl, ep, G=1, lam=cfg.lam, budget=budget, t1=t0).actions[0].tolist() if t0 else []
            tr = rollout_tabular(ctrl, ep, G=cfg.G, lam=cfg.lam, budget=budget, t0=t0, t1=t0 + H, sample=True, gen=gen,
                                 prefix_actions=prefix)
            h0 = _prefix_hidden(ctrl, ep, budget, prefix, cfg.G)
            adv, info = group_advantages(tr.rewards, std_eps=cfg.std_eps, min_group_std=cfg.min_group_std)
            log["groups"] += 1
            log["tied_groups"] += int(info["tied"])
            log["nan_groups"] += int(info["nan_group"])
            log["frame_evals"] += cfg.G * H + t0                      # siblings + the shared greedy prefix
            if info["tied"] or info["nan_group"]:
                continue
            for _e in range(cfg.inner_epochs):
                loss, _st = grpo_loss(ctrl, ref, tr.obs, tr.legal, tr.actions, tr.logp, adv, clip=cfg.clip,
                                      kl_coef=cfg.kl_coef, h0=h0)
                opt.zero_grad()
                loss.backward()
                opt.step()
                log["loss"].append(float(loss.detach()))
    return log


@torch.no_grad()
def _prefix_hidden(ctrl: CausalControllerGRU64, ep: TabularEpisode, budget: BudgetSpec, prefix: Sequence[int], G: int) -> torch.Tensor:
    dev = ctrl.feat_mean.device
    if not prefix:
        return ctrl.init_hidden(G, dev)
    ob, lg = _teacher_forced_prefix(ep, prefix, budget)
    h = ctrl.init_hidden(1, dev)
    for t in range(ob.shape[0]):
        _l, _q, h = ctrl.step(ob[t:t + 1].to(dev), h, lg[t:t + 1].to(dev))
    return h.expand(G, -1).contiguous()


def _teacher_forced_prefix(ep: TabularEpisode, prefix: Sequence[int], budget: BudgetSpec) -> tuple[torch.Tensor, torch.Tensor]:
    tr = rollout_tabular(None, ep, G=1, budget=budget, t1=len(prefix), policy_fn=lambda t, ob, lg: torch.tensor([prefix[t]]))
    return tr.obs[0], tr.legal[0]


# ---- evaluation + matched benchmark ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_policy(policy: CausalControllerGRU64 | LinUCBBandit | str, episodes: Sequence[TabularEpisode], *, lam: float,
                    budget: BudgetSpec = BudgetSpec(), use_q: bool = False) -> dict[str, Any]:
    """Greedy held-out return. `policy` may be a controller (policy head, or q-head with `use_q`), a bandit, or one
    of 'base' / 'oracle'."""
    Rs, Ss, Cs, ratios = [], [], [], []
    for ep in episodes:
        if isinstance(policy, str):
            acts = [0] * ep.T if policy == "base" else oracle_actions(ep, lam, budget)
            tr = rollout_tabular(None, ep, G=1, lam=lam, budget=budget, policy_fn=lambda t, ob, lg, a=acts: torch.tensor([a[t]]))
        elif isinstance(policy, LinUCBBandit):
            tr = rollout_tabular(None, ep, G=1, lam=lam, budget=budget, policy_fn=bandit_policy_fn(policy))
        elif use_q:
            c = policy
            state = {"h": c.init_hidden(1)}

            def qpol(t: int, ob: torch.Tensor, lg: torch.Tensor, c=c, state=state) -> torch.Tensor:
                _l, q, state["h"] = c.step(ob.to(c.feat_mean.device), state["h"], lg.to(c.feat_mean.device))
                return torch.where(lg.to(q.device), q, torch.full_like(q, -math.inf)).argmax(-1).cpu()

            tr = rollout_tabular(None, ep, G=1, lam=lam, budget=budget, policy_fn=qpol)
        else:
            tr = rollout_tabular(policy, ep, G=1, lam=lam, budget=budget)
        if math.isfinite(float(tr.rewards[0])):
            Rs.append(float(tr.rewards[0]))
            Ss.append(float(tr.S[0]))
        Cs.append(float(tr.cost_ratio[0]))
        ratios.append(float(tr.max_prefix_ratio[0]))
    return {"mean_R": float(np.mean(Rs)) if Rs else float("nan"), "mean_S": float(np.mean(Ss)) if Ss else float("nan"),
            "mean_cost_ratio": float(np.mean(Cs)) if Cs else float("nan"), "max_prefix_ratio": max(ratios) if ratios else 0.0,
            "n": len(Rs)}


def benchmark_regimes(train_eps: Sequence[TabularEpisode], dev_eps: Sequence[TabularEpisode], eval_eps: Sequence[TabularEpisode],
                      *, lam: float, budget: BudgetSpec = BudgetSpec(), grpo: GRPOConfig | None = None, seed: int = 0,
                      bc_epochs: int = 30, av_epochs: int = 30, frame_eval_budget: int | None = None) -> dict[str, Any]:
    """Run the three matched regimes on identical data. Rollout cost is accounted in frame-evaluations (one frame
    under one action). The supervised arms read the counterfactual table (sum T * A frame-evaluations, built once);
    the bandit and GRPO are each given at most `frame_eval_budget` frame-evaluations (default 4x the table)."""
    F_o = obs_dim(train_eps[0])
    A = train_eps[0].A

    def make() -> CausalControllerGRU64:
        torch.manual_seed(seed)
        c = CausalControllerGRU64(F_o, A)
        c.fit_normalizer(torch.cat([_teacher_forced(ep, [0] * ep.T, budget)[0] for ep in train_eps]))
        return c

    budget_fe = frame_eval_budget if frame_eval_budget is not None else 4 * sum(ep.T * ep.A for ep in train_eps)
    out: dict[str, Any] = {"lam": lam, "budget": dataclasses.asdict(budget), "frame_eval_budget": budget_fe}
    out["base"] = evaluate_policy("base", eval_eps, lam=lam, budget=budget)
    out["oracle"] = evaluate_policy("oracle", eval_eps, lam=lam, budget=budget)
    bc = make()
    info_bc = train_bc(bc, train_eps, lam=lam, budget=budget, epochs=bc_epochs, seed=seed)
    out["bc"] = {**evaluate_policy(bc, eval_eps, lam=lam, budget=budget), "train": info_bc}
    av, info_av = tune_action_value(make, train_eps, dev_eps, lam=lam, budget=budget, epochs=av_epochs, seed=seed)
    out["action_value"] = {**evaluate_policy(av, eval_eps, lam=lam, budget=budget, use_q=True), "train": info_av}
    bandit = LinUCBBandit(F_o, A)
    ep_T = sum(ep.T for ep in train_eps)
    info_bd = train_bandit(bandit, train_eps, lam=lam, budget=budget, epochs=max(1, budget_fe // max(1, ep_T)), seed=seed)
    if info_bd["frame_evals"] > budget_fe:
        raise ValueError("frame_eval_budget smaller than one bandit pass")
    out["bandit"] = {**evaluate_policy(bandit, eval_eps, lam=lam, budget=budget), "train": info_bd}
    gcfg = grpo if grpo is not None else GRPOConfig(lam=lam)
    gr = copy.deepcopy(bc)
    ref = copy.deepcopy(bc).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    per_iter = sum(gcfg.G * min(gcfg.horizon, ep.T) + (ep.T - min(gcfg.horizon, ep.T)) for ep in train_eps)  # upper bound
    iters = budget_fe // max(1, per_iter)
    if iters < 1:
        raise ValueError(f"frame_eval_budget {budget_fe} < one GRPO iteration ({per_iter}); raise it or shrink G / horizon")
    info_gr = train_grpo(gr, train_eps, gcfg, budget=budget, iters=iters, seed=seed, ref=ref)
    out["grpo"] = {**evaluate_policy(gr, eval_eps, lam=lam, budget=budget),
                   "train": {k: v for k, v in info_gr.items() if k != "loss"}}
    # honest per-arm accounting: the counterfactual table (every frame under every action, built once) is consumed by
    # BC, AV and the GRPO warm start; the bandit and GRPO additionally spend online frame-evaluations
    table = sum(ep.T * ep.A for ep in train_eps)
    out["total_frame_evals"] = {"table": table, "bc": table, "action_value": table, "bandit": info_bd["frame_evals"],
                                "grpo": table + info_gr["frame_evals"]}
    return out


# =============================================================================
# 4. 400M Phase 8.3 episode builders (on top of G11-B)
# =============================================================================

GATE_ACTIONS = ("emit_raw", "emit_knee", "hard_empty")


def _jf_or_nan(pred: torch.Tensor, track: G11.TrackAnnotation, t: int, hw: tuple[int, int]) -> float:
    st = track.status(t)
    if st not in ("visible", "absent") or t <= track.prompt_frame:
        return float("nan")
    gt = torch.from_numpy(track.masks[t]) if st == "visible" else torch.zeros(hw, dtype=torch.bool)
    j, f = G11.frame_jf(pred.bool().cpu(), gt)
    return 0.5 * (j + f)


def build_gate_episode(stream: G11.StreamEmissions, track: G11.TrackAnnotation, *, frames: Sequence[int],
                       hmm_params: Mapping[str, float] | None = None) -> TabularEpisode:
    """Phase 8.3(a) Gate env. `stream.mask_logits[i]` are the frozen backbone's logits for frame `frames[i]` at the
    annotation resolution. Actions only change today's output: raw (logit > 0), HMM-v3b knee-scaled probability
    (p * knee >= 0.5) or hard empty. Backbone overhead is exactly 0.00 ms (no extra passes, all action costs 0); the
    controller step itself is identical across actions (measured separately), so it never biases the advantage."""
    T = len(frames)
    hw = tuple(stream.mask_logits[0].shape[-2:])
    ps, knees, _e = G11.run_hmm_stream(stream, hmm_params)
    feats = G11.stream_presence_features(stream, ps)
    scores = torch.full((T, 3), float("nan"), dtype=torch.float64)
    scored = torch.zeros(T, dtype=torch.bool)
    for i, t in enumerate(frames):
        lg = stream.mask_logits[i].float()
        p = torch.sigmoid(lg)
        cands = (lg > 0, (p * knees[i]) >= 0.5, torch.zeros(hw, dtype=torch.bool))
        vals = [_jf_or_nan(c, track, t, hw) for c in cands]
        if all(math.isfinite(v) for v in vals):
            scores[i] = torch.tensor(vals, dtype=torch.float64)
            scored[i] = True
    feats = torch.cat([feats, torch.tensor(knees, dtype=torch.float32)[:, None]], dim=1)
    return TabularEpisode(stream.recording_id, feats, scores, scored, torch.ones(T, 3, dtype=torch.bool), GATE_ACTIONS,
                          (0.0, 0.0, 0.0), 1.0, (False, False, False))


COMPUTE_ACTIONS = ("emit", "roi", "alt_bank")


def _time_call(fn: Callable[[], Any], device: torch.device) -> tuple[Any, float]:
    if device.type == "cuda":
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        e1.synchronize()
        return out, float(e0.elapsed_time(e1))
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1e3


def build_compute_episode(model: G11.StreamingModel, native: torch.Tensor, track: G11.TrackAnnotation,
                          prompt_mask_native: torch.Tensor, *, end: int, img_size: int = 64, max_mem: int = 6,
                          policy: str = "spread", reliable_conf: float = 0.80, pass_ms: Mapping[str, float] | None = None,
                          recording_id: str = "") -> TabularEpisode:
    """Phase 8.3(b) Compute env on the G11-B P2 machinery. One causal base rollout (memory = base passes); for every
    frame the ROI zoom (native-RGB crop around the last reliable BASE box, prompt cropped around its own box) and
    the alternate bank (memory selected at the last reliable base frame = pre-occlusion snapshot) candidates are
    evaluated, so each action only changes today's output and the table is exact. Availability is causal (box /
    snapshot exist). Per-pass ms are measured (CUDA events / perf_counter) unless `pass_ms` pins them."""
    S = int(img_size)
    T, _c, H, W = native.shape
    dev = native.device
    frames = G11.area_resize_rgb(native, S)
    prompt_small = (F.interpolate(prompt_mask_native.float()[None, None], size=(S, S), mode="area")[0] >= 0.5).float()
    prompt_area = int(prompt_small.sum())
    prompt_box = G11.mask_box(prompt_mask_native > 0.5)
    last_box = prompt_box
    snapshot: list[int] | None = None
    hist: list[G11.PastFrameRecord] = []
    rows_f, rows_s, rows_a = [], [], []
    scored = []
    t_ms = {"base": [], "roi": [], "alt_bank": []}
    p_prev = 1.0
    hmm = G11.OnlineHMMv3bState()
    prev_frame = frames[track.prompt_frame]
    up = lambda lg: F.interpolate(lg.float()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    for t in range(track.prompt_frame + 1, end):
        sel = G11.select_memory_indices(hist, max_mem=max_mem, policy=policy)
        (logit, occ), ms_b = _time_call(lambda: model.predict(frames[t], [hist[i].frame_u8 for i in sel],
                                                              frames[track.prompt_frame], prompt_small), dev)
        t_ms["base"].append(ms_b)
        conf = G11._confidence(logit, occ)
        cands = {"emit": up(logit) > 0}
        avail = [True, last_box is not None, snapshot is not None]
        if last_box is not None:
            box = last_box
            pbox = prompt_box if prompt_box is not None else box

            def roi_pass(box=box, pbox=pbox, sel=sel):
                crop = G11.crop_resize(native[t], box, S)
                mem_c = [G11.crop_resize(native[hist[i].frame_idx], box, S) for i in sel]
                pm_c = G11.crop_resize(prompt_mask_native[None], pbox, S, is_mask=True)
                return model.predict(crop, mem_c, G11.crop_resize(native[track.prompt_frame], pbox, S), pm_c)

            (lg_c, _oc), ms_r = _time_call(roi_pass, dev)
            t_ms["roi"].append(ms_r)
            cands["roi"] = G11.paste_back(lg_c, box, up(logit)) > 0
        if snapshot is not None:
            snap = snapshot
            (lg_a, _oa), ms_a = _time_call(lambda: model.predict(frames[t], [hist[i].frame_u8 for i in snap],
                                                                 frames[track.prompt_frame], prompt_small), dev)
            t_ms["alt_bank"].append(ms_a)
            cands["alt_bank"] = up(lg_a) > 0
        vals = [_jf_or_nan(cands[k], track, t, (H, W)) if k in cands else float("nan") for k in COMPUTE_ACTIONS]
        is_scored = math.isfinite(vals[0])
        pc = G11.compute_causal_pair_corr(prev_frame, frames[t])
        p_hmm, knee, _emp = hmm.step(float(occ), logit, pc)
        f = G11.presence_features(float(occ), logit, prompt_area, pc, p_prev).tolist()
        f += [conf, float(avail[1]), float(avail[2]),
              (0.0 if last_box is None else (last_box[2] - last_box[0]) / max(H, W))]
        p_prev = p_hmm
        rows_f.append(f)
        rows_s.append(vals)
        rows_a.append(avail)
        scored.append(is_scored)
        q, occ_p, area = G11.compute_frame_quality(logit, occ, prompt_area)
        hist.append(G11.PastFrameRecord(t, len(hist) + 1, frames[t], q, occ_p, area))
        if conf >= reliable_conf:
            b = G11.mask_box(up(logit) > 0)
            if b is not None:
                last_box = b
            snapshot = G11.select_memory_indices(hist, max_mem=max_mem, policy=policy)
        prev_frame = frames[t]
    if pass_ms is None:
        med = lambda xs, d: float(np.median(xs)) if xs else d
        base_ms = med(t_ms["base"], 1.0)
        pass_ms = {"base": base_ms, "roi": med(t_ms["roi"], base_ms), "alt_bank": med(t_ms["alt_bank"], base_ms)}
    scores = torch.tensor(rows_s, dtype=torch.float64)
    sc = torch.tensor(scored, dtype=torch.bool)
    av = torch.tensor(rows_a, dtype=torch.bool)
    # an available candidate on a scored frame always has a finite score; mark unscored rows' scores irrelevant
    return TabularEpisode(recording_id, torch.tensor(rows_f, dtype=torch.float32), scores, sc, av, COMPUTE_ACTIONS,
                          (0.0, float(pass_ms["roi"]), float(pass_ms["alt_bank"])), float(pass_ms["base"]),
                          (False, True, True))


# =============================================================================
# 5. 128M Phase 9 Mem-GRPO: live controller on the Phase-7 two-timescale KV bank
# =============================================================================


def _p7() -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

    return p7


MEM_BASE_FEATS = ("q_t", "occ_prob", "peak16", "area_rel", "entropy", "p_prev")


def mem_n_actions(cap_dyn: int) -> int:
    return 2 + int(cap_dyn)


def mem_feat_dim(cap_dyn: int) -> int:
    return len(MEM_BASE_FEATS) + 3 * int(cap_dyn)


def mem_action_names(cap_dyn: int) -> tuple[str, ...]:
    return ("skip_write", "sliding_only") + tuple(f"replace_slot_{j}" for j in range(cap_dyn))


@dataclass
class MemControlConfig:
    decision_every: int = 8
    """Controller decisions on ticks with (step - first_full_step) % decision_every == 0 (host flag, per tick)."""
    default_mode: str = "policy"
    """Non-decision ticks: 'policy' = the streamer's own kv_policy (exact baseline), 'sliding' = sliding_only."""
    age_scale: float = 64.0
    use_triton: bool | None = None
    """Fused Triton decision (2 launches / tick). None = auto (CUDA tensors with an fp32 controller)."""
    compile_controller: bool = False
    """Torch reference path only: `torch.compile(fullgraph=True)` the controller step."""

    def __post_init__(self) -> None:
        if self.default_mode not in ("policy", "sliding"):
            raise ValueError(self.default_mode)
        if int(self.decision_every) < 1:
            raise ValueError("decision_every must be >= 1")


# -- buried-safe refcounted tap on `phase7_frame_quality` (stashes the tick's mask / occ logits for the features)
_TAP_LOCK = threading.Lock()
_TAP_REFS = 0
_TAP_ORIG: Any = None
_TAP_BURIED = False
_TAP_ACTIVE = threading.local()


def _quality_tap(mask_logits: torch.Tensor, occ_logits: torch.Tensor | None, *, mode: str = "fg_conf",
                 prompt_area: torch.Tensor | None = None) -> torch.Tensor:
    # `_TAP_ORIG` is never cleared once recorded, so a buried tap (a later wrapper still delegating here after our
    # uninstall) stays a pure pass-through instead of calling None.
    q = _TAP_ORIG(mask_logits, occ_logits, mode=mode, prompt_area=prompt_area)
    s = getattr(_TAP_ACTIVE, "streamer", None)
    if s is not None and _TAP_REFS > 0:
        s._stash = (mask_logits, occ_logits)
    return q


def install_quality_tap() -> None:
    """Refcounted, buried-safe install of the stash tap on `phase7_frame_quality`."""
    global _TAP_REFS, _TAP_ORIG, _TAP_BURIED
    p7 = _p7()
    with _TAP_LOCK:
        if _TAP_REFS == 0:
            cur = p7.phase7_frame_quality
            if _TAP_BURIED:
                _TAP_BURIED = False                          # still reached through the later wrapper: re-activate
            elif not _wraps_chain_contains(cur, _quality_tap):
                _TAP_ORIG = cur                              # never record the tap (or a wrapper of it) as the original
                p7.phase7_frame_quality = _quality_tap
            # else: the tap is still reached (installed, or buried under a `functools.wraps` wrapper): reuse it
        _TAP_REFS += 1


def _wraps_chain_contains(fn: Any, target: Any) -> bool:
    seen = 0
    while fn is not None and seen < 64:
        if fn is target:
            return True
        fn = getattr(fn, "__wrapped__", None)
        seen += 1
    return False


def uninstall_quality_tap() -> None:
    """Refcounted uninstall. Restores the original only if the tap is still the installed function; if a later
    wrapper buried it, the tap stays a pass-through to the kept original (no None-call, no recursion)."""
    global _TAP_REFS, _TAP_BURIED
    p7 = _p7()
    with _TAP_LOCK:
        if _TAP_REFS == 0:
            return
        _TAP_REFS -= 1
        if _TAP_REFS == 0:
            if p7.phase7_frame_quality is _quality_tap and _TAP_ORIG is not None:
                p7.phase7_frame_quality = _TAP_ORIG
            else:
                _TAP_BURIED = True                           # a later patch wraps us: stay a pass-through


def quality_tap_refs() -> int:
    return _TAP_REFS


def controlled_plan(bank: Any, q_new: torch.Tensor, cur_step: Any, evict: torch.Tensor, write: torch.Tensor) -> dict[str, Any]:
    """Commit plan for a FULL bank with an explicit per-sample logical evict index and write flag (branchless).

    write=True: identical push semantics to `TwoTimescaleKVBank.plan_commit` (keep-gather, new frame appended,
    staged K/V scattered into the freed physical slot). write=False (skip_write): metadata unchanged and the scatter
    targets the scratch slot M (a no-op for attention), so the staged frame is dropped."""
    M = int(bank.cap_dyn)
    B = int(bank.phys.shape[0])
    dev = bank.phys.device
    ev = evict.to(device=dev, dtype=torch.long).view(B, 1).clamp(0, M - 1)
    w = write.to(device=dev, dtype=torch.bool).view(B, 1)
    p_ev = bank.phys.gather(1, ev)
    r = torch.arange(M - 1, device=dev, dtype=torch.long).view(1, M - 1)
    keep = r + (r >= ev).to(dtype=torch.long)
    if isinstance(cur_step, torch.Tensor):
        cur_col = cur_step.reshape(1, 1).to(dtype=torch.int32).expand(B, 1)
    else:
        cur_col = torch.full((B, 1), int(cur_step), device=dev, dtype=torch.int32)
    phys_n = torch.cat([bank.phys.gather(1, keep), p_ev], dim=1)
    step_n = torch.cat([bank.step.gather(1, keep), cur_col], dim=1)
    valid_n = torch.cat([bank.valid.gather(1, keep), torch.ones((B, 1), device=dev, dtype=torch.bool)], dim=1)
    qual_n = torch.cat([bank.qual.gather(1, keep), q_new.detach().float().view(B, 1).clamp(0.0, 1.0)], dim=1)
    return {
        "M": M, "n_valid": bank.n_valid, "cur_slot": bank.cur_slot,
        "p": torch.where(w, p_ev, torch.full_like(p_ev, M)),
        "phys": torch.where(w, phys_n, bank.phys), "step": torch.where(w, step_n, bank.step),
        "valid": torch.where(w, valid_n, bank.valid), "qual": torch.where(w, qual_n, bank.qual),
    }


def merge_plans(use_a: torch.Tensor, a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per-sample select between two full-bank plans (same host-side slot state)."""
    if (a["M"], a["n_valid"], a["cur_slot"]) != (b["M"], b["n_valid"], b["cur_slot"]):
        raise RuntimeError("cannot merge plans with different host-side slot state")
    out = dict(a)
    u = use_a.view(-1, 1)
    for k in ("p", "phys", "step", "valid", "qual"):
        out[k] = torch.where(u, a[k], b[k])
    return out


MEM_CHUNK = 1024


def mem_features(mask_logits: torch.Tensor, occ_logits: torch.Tensor | None, q_t: torch.Tensor, prompt_area: torch.Tensor | None,
                 step: torch.Tensor, valid: torch.Tensor, qual: torch.Tensor, cur_step: Any, p_prev: torch.Tensor, *,
                 age_scale: float, chunk: int = MEM_CHUNK) -> torch.Tensor:
    """Zero-sync [B, F] causal features of the CURRENT tick (frame t) + resident-slot age / quality / validity.

    Torch reference of the fused Triton path (`_g12_mem_feat_partials` + `_g12_mem_decide`), identical definitions:
    p = 1 / (1 + exp(-x)); area = #(x >= 0) / prompt_area (<= 8); entropy = mean binary entropy (p clamped 1e-6);
    peak16 = mean of the 16 largest per-chunk max probabilities (contiguous `chunk`-pixel chunks: top-16 peaks from
    distinct regions); occ = sigmoid(occ logit); p_prev = previous decision tick's occ."""
    B = int(mask_logits.shape[0])
    x = mask_logits.detach().float().reshape(B, -1)
    N = int(x.shape[1])
    nC = (N + chunk - 1) // chunk
    p = 1.0 / (1.0 + torch.exp(-x))
    pc = p.clamp(1e-6, 1.0 - 1e-6)
    ent = (-(pc * torch.log(pc) + (1.0 - pc) * torch.log(1.0 - pc))).sum(1) / float(N)
    area = (x >= 0.0).float().sum(1)
    pm = F.pad(p, (0, nC * chunk - N), value=-1.0).view(B, nC, chunk).amax(-1)
    peak = pm.topk(min(16, nC), dim=1).values.mean(1)
    pa = prompt_area.float().clamp_min(1.0) if prompt_area is not None else torch.ones_like(area)
    occ = torch.sigmoid(occ_logits.detach().float().reshape(B, -1)[:, 0].clamp(-40, 40)) if occ_logits is not None else torch.ones_like(peak)
    if isinstance(cur_step, torch.Tensor):
        cs = cur_step.reshape(1, 1).float()
    else:
        cs = torch.full((1, 1), float(cur_step), device=step.device)
    age = torch.where(valid, (cs - step.float()) / float(age_scale), torch.zeros_like(qual))
    base = torch.stack([q_t.float(), occ, peak, (area / pa).clamp(max=8.0), ent, p_prev.float()], dim=1)
    return torch.cat([base, age, torch.where(valid, qual, torch.zeros_like(qual)), valid.float()], dim=1)


# -- fused Triton decision path (2 launches per tick: chunk partials + one CTA / sample decision) -----------------
_TRITON_KERNELS: Any = None


def _mem_triton_kernels() -> Any:
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def _g12_mem_feat_partials(x_ptr, cnt_ptr, ent_ptr, mx_ptr, N, NC, CH: tl.constexpr):
        pid = tl.program_id(0)
        b = pid // NC
        c = pid - b * NC
        offs = c * CH + tl.arange(0, CH)
        m = offs < N
        x = tl.load(x_ptr + b.to(tl.int64) * N + offs, mask=m, other=0.0).to(tl.float32)
        p = 1.0 / (1.0 + tl.exp(-x))
        pc = tl.minimum(tl.maximum(p, 1e-6), 1.0 - 1e-6)
        e = -(pc * tl.log(pc) + (1.0 - pc) * tl.log(1.0 - pc))
        tl.store(cnt_ptr + pid, tl.sum(tl.where(m & (x >= 0.0), 1.0, 0.0), axis=0))
        tl.store(ent_ptr + pid, tl.sum(tl.where(m, e, 0.0), axis=0))
        tl.store(mx_ptr + pid, tl.max(tl.where(m, p, -1.0), axis=0))

    @triton.jit
    def _g12_mem_decide(cnt_ptr, ent_ptr, mx_ptr, NC, inv_n, q_ptr, occ_ptr, occ_stride, pa_ptr, pprev_ptr,
                        step_ptr, valid_ptr, qual_ptr, phys_ptr, cs_ptr,
                        h_ptr, wih_ptr, bih_ptr, whh_ptr, bhh_ptr, wpi_ptr, bpi_ptr, mean_ptr, istd_ptr,
                        noise_ptr, decide_ptr,
                        feat_ptr, act_ptr, logp_ptr, p_ptr, phys_o, step_o, valid_o, qual_o, nctrl_ptr,
                        inv_age, k_sl,
                        HAS_OCC: tl.constexpr, HAS_PA: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
                        FD: tl.constexpr, FP: tl.constexpr, HID: tl.constexpr, A: tl.constexpr, AP: tl.constexpr,
                        NCP: tl.constexpr):
        b = tl.program_id(0)
        # ---- tick features
        ci = tl.arange(0, NCP)
        cm = ci < NC
        cnt = tl.sum(tl.load(cnt_ptr + b * NC + ci, mask=cm, other=0.0), axis=0)
        ent = tl.sum(tl.load(ent_ptr + b * NC + ci, mask=cm, other=0.0), axis=0) * inv_n
        mx = tl.load(mx_ptr + b * NC + ci, mask=cm, other=-2.0)
        kk = tl.minimum(NC, 16)
        acc = 0.0
        for i in tl.static_range(16):
            mval = tl.max(mx, axis=0)
            midx = tl.argmax(mx, axis=0)
            acc += tl.where(i < kk, mval, 0.0)
            mx = tl.where(ci == midx, -3.0, mx)
        peak = acc / kk.to(tl.float32)
        q = tl.load(q_ptr + b).to(tl.float32)
        if HAS_OCC:
            ol = tl.load(occ_ptr + b * occ_stride).to(tl.float32)
            ol = tl.minimum(tl.maximum(ol, -40.0), 40.0)
            occ = 1.0 / (1.0 + tl.exp(-ol))
        else:
            occ = q * 0.0 + 1.0
        if HAS_PA:
            pa = tl.maximum(tl.load(pa_ptr + b).to(tl.float32), 1.0)
        else:
            pa = q * 0.0 + 1.0
        area_rel = tl.minimum(cnt / pa, 8.0)
        pp = tl.load(pprev_ptr + b)
        cs_i = tl.load(cs_ptr).to(tl.int32)
        cs_f = cs_i.to(tl.float32)
        fi = tl.arange(0, FP)
        ins = (fi >= 6) & (fi < 6 + 3 * M)
        j = tl.where(ins, fi - 6, 0)
        part = j // M
        r = j - part * M
        st_r = tl.load(step_ptr + b * M + r, mask=ins, other=0).to(tl.float32)
        va_r = tl.load(valid_ptr + b * M + r, mask=ins, other=0) != 0
        qu_r = tl.load(qual_ptr + b * M + r, mask=ins, other=0.0)
        age_r = tl.where(va_r, (cs_f - st_r) * inv_age, 0.0)
        slotv = tl.where(part == 0, age_r, tl.where(part == 1, tl.where(va_r, qu_r, 0.0), tl.where(va_r, 1.0, 0.0)))
        feat = tl.where(fi == 0, q, tl.where(fi == 1, occ, tl.where(fi == 2, peak, tl.where(fi == 3, area_rel,
               tl.where(fi == 4, ent, tl.where(fi == 5, pp, tl.where(ins, slotv, 0.0)))))))
        fm = fi < FD
        tl.store(feat_ptr + b * FD + fi, feat, mask=fm)
        x = (feat - tl.load(mean_ptr + fi, mask=fm, other=0.0)) * tl.load(istd_ptr + fi, mask=fm, other=0.0)
        x = tl.where(fm, x, 0.0)
        # ---- GRU cell (nn.GRUCell gate order r, z, n)
        hi = tl.arange(0, HID)
        hprev = tl.load(h_ptr + b * HID + hi)
        w_r = tl.load(wih_ptr + hi[:, None] * FD + fi[None, :], mask=fm[None, :], other=0.0)
        w_z = tl.load(wih_ptr + (HID + hi)[:, None] * FD + fi[None, :], mask=fm[None, :], other=0.0)
        w_n = tl.load(wih_ptr + (2 * HID + hi)[:, None] * FD + fi[None, :], mask=fm[None, :], other=0.0)
        gi_r = tl.sum(w_r * x[None, :], axis=1) + tl.load(bih_ptr + hi)
        gi_z = tl.sum(w_z * x[None, :], axis=1) + tl.load(bih_ptr + HID + hi)
        gi_n = tl.sum(w_n * x[None, :], axis=1) + tl.load(bih_ptr + 2 * HID + hi)
        u_r = tl.load(whh_ptr + hi[:, None] * HID + hi[None, :])
        gh_r = tl.sum(u_r * hprev[None, :], axis=1) + tl.load(bhh_ptr + hi)
        u_z = tl.load(whh_ptr + (HID + hi)[:, None] * HID + hi[None, :])
        gh_z = tl.sum(u_z * hprev[None, :], axis=1) + tl.load(bhh_ptr + HID + hi)
        u_n = tl.load(whh_ptr + (2 * HID + hi)[:, None] * HID + hi[None, :])
        gh_n = tl.sum(u_n * hprev[None, :], axis=1) + tl.load(bhh_ptr + 2 * HID + hi)
        rg = 1.0 / (1.0 + tl.exp(-(gi_r + gh_r)))
        zg = 1.0 / (1.0 + tl.exp(-(gi_z + gh_z)))
        ng = 2.0 / (1.0 + tl.exp(-2.0 * (gi_n + rg * gh_n))) - 1.0
        h2 = (1.0 - zg) * ng + zg * hprev
        tl.store(h_ptr + b * HID + hi, h2)
        # ---- policy head, Gumbel-max sample (noise == 0 -> greedy), log-prob
        ai = tl.arange(0, AP)
        am = ai < A
        wp = tl.load(wpi_ptr + ai[:, None] * HID + hi[None, :], mask=am[:, None], other=0.0)
        logits = tl.sum(wp * h2[None, :], axis=1) + tl.load(bpi_ptr + ai, mask=am, other=0.0)
        logits = tl.where(am, logits, -1.0e30)
        nz = tl.load(noise_ptr + b * A + ai, mask=am, other=0.0)
        a_c = tl.argmax(tl.where(am, logits + nz, -1.0e30), axis=0)
        mxl = tl.max(logits, axis=0)
        lse = mxl + tl.log(tl.sum(tl.where(am, tl.exp(logits - mxl), 0.0), axis=0))
        lp = tl.sum(tl.where(ai == a_c, logits, 0.0), axis=0) - lse
        dec = tl.load(decide_ptr + b) != 0
        a_eff = tl.where(dec, a_c, 1)
        tl.store(act_ptr + b, a_eff.to(tl.int64))
        tl.store(logp_ptr + b, lp)
        # ---- full-bank commit plan (== `controlled_plan`)
        wr = a_eff != 0
        ev = tl.where(a_eff >= 2, a_eff - 2, k_sl)
        mi = tl.arange(0, MP)
        mm = mi < M
        last = mi == (M - 1)
        src = mi + (mi >= ev).to(tl.int32)
        ms = mm & (~last)
        ph_e = tl.load(phys_ptr + b * M + ev)
        ph_n = tl.where(last, ph_e, tl.load(phys_ptr + b * M + src, mask=ms, other=0))
        st_n = tl.where(last, cs_i, tl.load(step_ptr + b * M + src, mask=ms, other=0))
        va_n = tl.where(last, 1, (tl.load(valid_ptr + b * M + src, mask=ms, other=0) != 0).to(tl.int32))
        qn = tl.minimum(tl.maximum(q, 0.0), 1.0)
        qu_n = tl.where(last, qn, tl.load(qual_ptr + b * M + src, mask=ms, other=0.0))
        ph_c = tl.load(phys_ptr + b * M + mi, mask=mm, other=0)
        st_c = tl.load(step_ptr + b * M + mi, mask=mm, other=0)
        va_c = (tl.load(valid_ptr + b * M + mi, mask=mm, other=0) != 0).to(tl.int32)
        qu_c = tl.load(qual_ptr + b * M + mi, mask=mm, other=0.0)
        tl.store(phys_o + b * M + mi, tl.where(wr, ph_n, ph_c), mask=mm)
        tl.store(step_o + b * M + mi, tl.where(wr, st_n, st_c), mask=mm)
        tl.store(valid_o + b * M + mi, tl.where(wr, va_n, va_c) != 0, mask=mm)
        tl.store(qual_o + b * M + mi, tl.where(wr, qu_n, qu_c), mask=mm)
        tl.store(p_ptr + b, tl.where(wr, ph_e, M).to(tl.int64))
        tl.store(pprev_ptr + b, occ)
        o2 = tl.arange(0, 2)                                         # CTA 0 only: no atomics, no divergent branch
        m2 = (o2 < 1) & (b == 0)
        tl.store(nctrl_ptr + o2, tl.load(nctrl_ptr + o2, mask=m2, other=0) + 1, mask=m2)

    _TRITON_KERNELS = (_g12_mem_feat_partials, _g12_mem_decide, triton)
    return _TRITON_KERNELS


def fused_mem_decide(ctrl: CausalControllerGRU64, mask_logits: torch.Tensor, occ_logits: torch.Tensor | None, q_t: torch.Tensor,
                     prompt_area: torch.Tensor | None, bank: Any, cur_step: torch.Tensor, buf: Mapping[str, torch.Tensor], *,
                     age_scale: float, num_key: int, chunk: int = MEM_CHUNK) -> dict[str, Any]:
    """Fused Triton decision for one full-bank tick (2 launches, 0 host syncs, CUDA-graph capturable). Writes the
    controller state / logs into `buf` and returns the commit plan (`controlled_plan` layout)."""
    k_part, k_dec, triton = _mem_triton_kernels()
    B = int(mask_logits.shape[0])
    x = mask_logits.detach().reshape(B, -1)
    if not x.is_contiguous():
        x = x.contiguous()
    N = int(x.shape[1])
    NC = (N + chunk - 1) // chunk
    dev = x.device
    part = torch.empty(3, B * NC, device=dev, dtype=torch.float32)
    k_part[(B * NC,)](x, part[0], part[1], part[2], N, NC, CH=chunk, num_warps=4)
    M = int(bank.cap_dyn)
    A = mem_n_actions(M)
    Fd = mem_feat_dim(M)
    c = ctrl.cell
    occ = occ_logits.detach().reshape(B, -1) if occ_logits is not None else q_t
    pa = prompt_area if prompt_area is not None else q_t
    p_o = torch.empty(B, 1, device=dev, dtype=torch.long)
    for t_ in (bank.phys, bank.step, bank.valid, bank.qual):
        if not t_.is_contiguous() or t_.shape != (B, int(bank.cap_dyn)):
            raise ValueError("bank metadata must be contiguous [B, M]")
    for k_ in ("h", "p_prev", "noise", "decide", "last_feat", "last_action", "last_logp"):
        if not buf[k_].is_contiguous():
            raise ValueError(f"controller buffer {k_} must be contiguous")
    phys_o = torch.empty_like(bank.phys)
    step_o = torch.empty_like(bank.step)
    valid_o = torch.empty_like(bank.valid)
    qual_o = torch.empty_like(bank.qual)
    cs = cur_step.reshape(-1) if isinstance(cur_step, torch.Tensor) else torch.full((1,), int(cur_step), device=dev, dtype=torch.long)
    k_dec[(B,)](
        part[0], part[1], part[2], NC, 1.0 / float(N), q_t.float().contiguous(), occ, int(occ.stride(0)) if occ.dim() > 1 else 1,
        pa.float().contiguous(), buf["p_prev"], bank.step, bank.valid, bank.qual, bank.phys, cs,
        buf["h"], c.weight_ih, c.bias_ih, c.weight_hh, c.bias_hh, ctrl.pi.weight, ctrl.pi.bias, ctrl.feat_mean, ctrl.feat_inv_std,
        buf["noise"], buf["decide"], buf["last_feat"], buf["last_action"], buf["last_logp"], p_o, phys_o, step_o, valid_o, qual_o,
        buf["n_ctrl"], 1.0 / float(age_scale), min(max(int(num_key), 0), M - 1),
        HAS_OCC=occ_logits is not None, HAS_PA=prompt_area is not None, M=M, MP=triton.next_power_of_2(M), FD=Fd,
        FP=triton.next_power_of_2(Fd), HID=ctrl.hidden, A=A, AP=triton.next_power_of_2(A), NCP=triton.next_power_of_2(NC),
        num_warps=4,
    )
    return {"M": M, "n_valid": bank.n_valid, "cur_slot": bank.cur_slot, "p": p_o, "phys": phys_o, "step": step_o,
            "valid": valid_o, "qual": qual_o}


def torch_mem_decide(ctrl: CausalControllerGRU64, mask_logits: torch.Tensor, occ_logits: torch.Tensor | None, q_t: torch.Tensor,
                     prompt_area: torch.Tensor | None, bank: Any, cur_step: torch.Tensor, buf: Mapping[str, torch.Tensor], *,
                     age_scale: float, num_key: int, step_fn: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Torch reference of `fused_mem_decide` (same features, GRU, Gumbel-max action, log-prob, plan, buffer writes).
    Non-decision ticks (`buf['decide']` False) take `sliding_only`."""
    M = int(bank.cap_dyn)
    b = buf
    feats = mem_features(mask_logits, occ_logits, q_t, prompt_area, bank.step, bank.valid, bank.qual, cur_step, b["p_prev"],
                         age_scale=age_scale)
    legal = torch.ones_like(b["last_legal"])
    logits, _q, h2 = (step_fn or ctrl.step)(feats, b["h"], legal)
    b["h"].copy_(h2)
    lsm = torch.log_softmax(logits, dim=-1)
    a_c = (logits + b["noise"]).argmax(-1)
    dec = b["decide"]
    a_eff = torch.where(dec, a_c, torch.full_like(a_c, 1))
    k_sl = min(max(int(num_key), 0), M - 1)
    evict = torch.where(a_eff >= 2, a_eff - 2, torch.full_like(a_eff, k_sl))
    plan = controlled_plan(bank, q_t, cur_step, evict, a_eff != 0)
    b["last_action"].copy_(a_eff)
    b["last_feat"].copy_(feats)
    b["last_logp"].copy_(lsm.gather(1, a_c[:, None])[:, 0])
    b["last_legal"].copy_(legal)
    b["p_prev"].copy_(feats[:, 1])
    b["n_ctrl"].add_(1)
    return plan


def _make_streamer_class() -> Any:
    p7 = _p7()

    class MemControlledStreamer(p7.Phase7OnlineStreamer):
        """`Phase7OnlineStreamer` whose full-bank KV commits are chosen by a `CausalControllerGRU64`.

        Actions (after processing frame t, applied to the bank seen by later queries): 0 skip_write, 1 sliding_only
        (evict logical slot `num_key`: the oldest non-key slot, keys + pinned t=0 anchor retained), 2 + j replace
        logical slot j. The controller runs inside the tick (so it is captured by the per-tick CUDA graph) and only
        on full-bank ticks; fill-phase commits are the streamer's own. Controller inputs / outputs live in static
        device buffers: `noise` (Gumbel, 0 = greedy), `decide` (decision tick flag), `h` (GRU state, in-place),
        `last_action` / `last_feat` / `last_logp` / `last_legal` (logs)."""

        def __init__(self, model: nn.Module, cfg: Any, controller: CausalControllerGRU64, mem_cfg: MemControlConfig | None = None) -> None:
            super().__init__(model, cfg)
            M = self.cap_dyn
            if M < 2:
                raise ValueError("Mem-GRPO needs k_mem >= 4 (>= 2 dynamic slots)")
            if controller.n_actions != mem_n_actions(M) or controller.n_feat != mem_feat_dim(M):
                raise ValueError(f"controller must have n_feat={mem_feat_dim(M)}, n_actions={mem_n_actions(M)}")
            self.ctrl = controller
            self.mem_cfg = mem_cfg if mem_cfg is not None else MemControlConfig()
            self._step_fn: Any = controller.step
            if self.mem_cfg.compile_controller:
                self._step_fn = torch.compile(controller.step, fullgraph=True, dynamic=False)
            self._stash: Any = None
            self._buf: dict[str, torch.Tensor] = {}
            self._closed = False
            install_quality_tap()

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                uninstall_quality_tap()

        def __del__(self) -> None:  # pragma: no cover - best effort
            try:
                self.close()
            except Exception:
                pass

        # ---- buffers -------------------------------------------------------------------------------------
        def _alloc_buffers(self, B: int, device: torch.device) -> None:
            M = self.cap_dyn
            A, Fd, Hh = mem_n_actions(M), mem_feat_dim(M), self.ctrl.hidden
            self._buf = {
                "h": torch.zeros(B, Hh, device=device),
                "p_prev": torch.ones(B, device=device),
                "noise": torch.zeros(B, A, device=device),
                "decide": torch.ones(B, dtype=torch.bool, device=device),
                "last_action": torch.full((B,), -1, dtype=torch.long, device=device),
                "last_feat": torch.zeros(B, Fd, device=device),
                "last_logp": torch.zeros(B, device=device),
                "last_legal": torch.ones(B, A, dtype=torch.bool, device=device),
                "n_ctrl": torch.zeros(1, dtype=torch.int64, device=device),
            }

        @property
        def buffers(self) -> dict[str, torch.Tensor]:
            return self._buf

        def set_noise(self, noise: torch.Tensor | None) -> None:
            if noise is None:
                self._buf["noise"].zero_()
            else:
                self._buf["noise"].copy_(noise)

        def set_decide(self, decide: bool | torch.Tensor) -> None:
            if isinstance(decide, torch.Tensor):
                self._buf["decide"].copy_(decide)
            else:
                self._buf["decide"].fill_(bool(decide))

        # ---- tick hooks ----------------------------------------------------------------------------------
        def reset(self, prompt_frame: torch.Tensor, prompt_mask: torch.Tensor, *, prompt_frame_idx: int = 0) -> dict[str, Any]:
            frame_5d = self._normalize_frame_shape(prompt_frame)
            self._alloc_buffers(int(frame_5d.shape[0]), frame_5d.device)
            with self._tick():
                return super().reset(prompt_frame, prompt_mask, prompt_frame_idx=prompt_frame_idx)

        def step(self, frame_t: torch.Tensor, *, frame_idx: int | None = None) -> dict[str, Any]:
            with self._tick():
                return super().step(frame_t, frame_idx=frame_idx)

        @contextlib.contextmanager
        def _tick(self) -> Any:
            prev = getattr(_TAP_ACTIVE, "streamer", None)
            _TAP_ACTIVE.streamer = self
            bank0 = None
            st = self._state
            if st is not None and getattr(st, "kv_banks", None):
                bank0 = next(iter(st.kv_banks.values()))
            installed = False
            if bank0 is not None:
                bank0.plan_commit = self._controlled_plan_commit_for(bank0)   # instance attr: this tick only
                installed = True
            try:
                yield
            finally:
                if installed:
                    bank0.__dict__.pop("plan_commit", None)
                self._stash = None
                _TAP_ACTIVE.streamer = prev

        def _controlled_plan_commit_for(self, bank: Any) -> Callable[..., Any]:
            p7 = _p7()
            orig = p7.TwoTimescaleKVBank.plan_commit

            def plan_commit(q_new: torch.Tensor, *, cur_step: Any, policy: str, min_gap: int, num_key: int) -> Any:
                full = bool(bank.pending and bank.cur_slot == bank.cap_dyn and bank.n_valid == bank.cap_dyn and bank.cap_dyn > 1)
                if not full:
                    return orig(bank, q_new, cur_step=cur_step, policy=policy, min_gap=min_gap, num_key=num_key)
                if self._stash is None:
                    raise RuntimeError("Mem controller: the phase7_frame_quality tap was not reached this tick "
                                       "(replaced by a non-delegating patch?)")
                return self._decide_plan(bank, q_new, cur_step, policy, min_gap, num_key, orig)

            return plan_commit

        def _decide_plan(self, bank: Any, q_new: torch.Tensor, cur_step: Any, policy: str, min_gap: int, num_key: int,
                         orig: Callable[..., Any]) -> dict[str, Any]:
            b = self._buf
            M = int(bank.cap_dyn)
            ml, ol = self._stash
            st = self._state
            use_tr = self.mem_cfg.use_triton
            if use_tr is None:
                use_tr = ml.is_cuda
            cs_t = cur_step if isinstance(cur_step, torch.Tensor) else torch.full((1,), int(cur_step), device=ml.device, dtype=torch.long)
            pa = getattr(st, "prompt_area_t", None)
            if use_tr:
                plan = fused_mem_decide(self.ctrl, ml, ol, q_new, pa, bank, cs_t, b, age_scale=self.mem_cfg.age_scale, num_key=num_key)
            else:
                plan = torch_mem_decide(self.ctrl, ml, ol, q_new, pa, bank, cs_t, b, age_scale=self.mem_cfg.age_scale,
                                        num_key=num_key, step_fn=self._step_fn)
            if self.mem_cfg.default_mode == "policy":
                dec = b["decide"]
                plan_p = orig(bank, q_new, cur_step=cur_step, policy=policy, min_gap=min_gap, num_key=num_key)
                plan = merge_plans(dec, plan, plan_p)
                b["last_action"].copy_(torch.where(dec, b["last_action"], torch.full_like(b["last_action"], -1)))
            return plan

        # ---- exact state snapshot / restore ----------------------------------------------------------------
        @torch.inference_mode()
        def snapshot(self) -> dict[str, Any]:
            """Deep snapshot of the full streamer state (KV banks, Hyena / GDN2 / MF / decoder / QM state, tick counter)
            + controller buffers. Branch only at steady state (all banks full) so host-side slot mirrors are constant."""
            st = self._state
            if st is None:
                raise RuntimeError("snapshot() before reset()")
            self._assert_steady_state_for_capture(st)
            p7 = _p7()
            snap: dict[str, Any] = {"step_idx": int(st.step_idx), "graph": self.graph_active,
                                    "buf": {k: v.clone() for k, v in self._buf.items()}}
            if self.graph_active:
                paths = p7._state_leaf_paths(st)
                snap["paths"] = paths
                snap["tensors"] = [p7._path_get(st, pth).clone() for pth in paths]
            else:
                snap["state"] = copy.deepcopy(st)
            return snap

        @torch.inference_mode()
        def restore(self, snap: Mapping[str, Any]) -> None:
            """Restore a snapshot in place. Graph mode: `copy_` into the captured static buffers (0 allocations);
            eager: a fresh deep copy (the snapshot itself is never aliased)."""
            p7 = _p7()
            if bool(snap["graph"]) != self.graph_active:
                raise RuntimeError("snapshot / streamer graph-mode mismatch")
            st = self._state
            if self.graph_active:
                paths = p7._state_leaf_paths(st)
                if paths != snap["paths"]:
                    raise RuntimeError("state structure changed since the snapshot")
                for pth, t in zip(paths, snap["tensors"]):
                    p7._path_get(st, pth).copy_(t)
                st.step_idx = int(snap["step_idx"])
            else:
                self._state = copy.deepcopy(snap["state"])
            for k, v in snap["buf"].items():
                self._buf[k].copy_(v)

    return MemControlledStreamer


_MEM_CLS: Any = None


def MemControlledStreamer(model: nn.Module, cfg: Any, controller: CausalControllerGRU64, mem_cfg: MemControlConfig | None = None) -> Any:
    """Factory for the (lazily defined) `Phase7OnlineStreamer` subclass."""
    global _MEM_CLS
    if _MEM_CLS is None:
        _MEM_CLS = _make_streamer_class()
    return _MEM_CLS(model, cfg, controller, mem_cfg)


def mem_streamer_class() -> Any:
    global _MEM_CLS
    if _MEM_CLS is None:
        _MEM_CLS = _make_streamer_class()
    return _MEM_CLS


@dataclass
class SiblingResult:
    mask_logits: torch.Tensor          # [H, B, 1, h, w] (cloned per tick)
    actions: torch.Tensor              # [H, B] (-1 on non-decision ticks in 'policy' default mode)
    feats: torch.Tensor                # [H, B, F]
    logp: torch.Tensor                 # [H, B]
    decide: torch.Tensor               # [H] bool
    h0: torch.Tensor                   # [B, Hh] controller state at the branch point


@torch.inference_mode()
def run_mem_siblings(streamer: Any, frames: torch.Tensor, *, t_branch: int, horizon: int, G: int, gen: torch.Generator | None,
                     decision_every: int | None = None, greedy_first: bool = False) -> tuple[list[SiblingResult], dict[str, Any]]:
    """Exact state-clone branching: snapshot the warmed streamer at `t_branch` and run G sibling continuations of
    `horizon` ticks (frames [t_branch, t_branch + horizon)), each from `restore(snapshot)`. Siblings differ only in
    their Gumbel noise (sibling 0 greedy when `greedy_first`). The streamer is left restored to the snapshot."""
    snap = streamer.snapshot()
    de = int(decision_every if decision_every is not None else streamer.mem_cfg.decision_every)
    B = int(frames.shape[0])
    A = streamer.ctrl.n_actions
    out: list[SiblingResult] = []
    dev = frames.device
    mem0 = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
    mems: list[int] = []
    retained = 0
    for g in range(G):
        streamer.restore(snap)
        h0 = streamer.buffers["h"].clone()
        ml, ac, fe, lp, dc = [], [], [], [], []
        for i in range(horizon):
            t = t_branch + i
            d = (i % de) == 0
            streamer.set_decide(d)
            if gen is None or (greedy_first and g == 0):
                streamer.set_noise(None)
            else:
                streamer.set_noise(gumbel_noise((B, A), gen).to(dev))
            o = streamer.step(frames[:, t], frame_idx=t)
            b = streamer.buffers
            ml.append(o["mask_logits"])
            ac.append(b["last_action"].clone())
            fe.append(b["last_feat"].clone())
            lp.append(b["last_logp"].clone())
            dc.append(d)
            del o
        res = SiblingResult(torch.stack(ml), torch.stack(ac), torch.stack(fe), torch.stack(lp), torch.tensor(dc), h0)
        del ml, ac, fe, lp
        if dev.type == "cuda":
            # caching-allocator block sizes (rounded up to 512 B) of the returned per-sibling logs
            retained += sum(-(-int(x.untyped_storage().nbytes()) // 512) * 512
                            for x in (res.mask_logits, res.actions, res.feats, res.logp, res.h0))
            mems.append(torch.cuda.memory_allocated(dev) - retained)    # net of the returned per-sibling logs
        out.append(res)
    streamer.restore(snap)
    info = {"net_mem_alloc_after_each_sibling": mems, "mem_alloc_before": mem0,
            "hbm_drift_bytes": (max(mems) - min(mems)) if mems else 0}
    return out, info


def mem_sibling_rewards(sibs: Sequence[SiblingResult], gt: torch.Tensor, scored: torch.Tensor, *, lam: float = 0.0,
                        time_ratio: Sequence[float] | None = None) -> torch.Tensor:
    """Per-sibling `R = mean J&F over scored ticks - lam * (time_ratio - 1)` (B = 1). `gt` [H, h, w] bool, `scored`
    [H] bool (False on unknown_void / unlabeled ticks: excluded)."""
    Rs = []
    for g, s in enumerate(sibs):
        vals = []
        for i in range(s.mask_logits.shape[0]):
            if bool(scored[i]):
                j, f = G11.frame_jf((s.mask_logits[i, 0].reshape(gt.shape[-2:]) > 0).cpu(), gt[i].cpu())
                vals.append(0.5 * (j + f))
        S = float(np.mean(vals)) if vals else float("nan")
        tr = 1.0 if time_ratio is None else float(time_ratio[g])
        Rs.append(S - lam * (tr - 1.0))
    return torch.tensor(Rs, dtype=torch.float64)


def mem_grpo_update(ctrl: CausalControllerGRU64, ref: CausalControllerGRU64 | None, sibs: Sequence[SiblingResult],
                    rewards: torch.Tensor, opt: torch.optim.Optimizer, cfg: GRPOConfig) -> dict[str, Any]:
    """Clipped GRPO step on logged sibling rollouts (B = 1). Every tick feeds the GRU (logged features), the policy
    loss uses decision ticks only; old log-probs are the logged in-rollout values."""
    adv, info = group_advantages(rewards, std_eps=cfg.std_eps, min_group_std=cfg.min_group_std)
    if info["tied"] or info["nan_group"]:
        return {**info, "loss": 0.0, "stepped": False}
    obs = torch.stack([s.feats[:, 0] for s in sibs])                  # [G, H, F]
    acts = torch.stack([s.actions[:, 0] for s in sibs])               # [G, H]
    old = torch.stack([s.logp[:, 0] for s in sibs])
    dec = torch.stack([s.decide for s in sibs]).to(obs.device) & (acts >= 0)
    A = ctrl.n_actions
    legal = dec[..., None].expand(-1, -1, A).clone()
    legal[..., 0] |= ~dec                                              # non-decision ticks: single legal -> excluded
    acts_c = torch.where(dec, acts, torch.zeros_like(acts))
    h0 = torch.cat([s.h0 for s in sibs], 0)
    stats = {}
    for _ in range(cfg.inner_epochs):
        loss, stats = grpo_loss(ctrl, ref, obs.float(), legal, acts_c, old.float(), adv, clip=cfg.clip, kl_coef=cfg.kl_coef, h0=h0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {**info, **stats, "loss": float(loss.detach()), "stepped": True}


def train_mem_grpo(streamer: Any, frames: torch.Tensor, prompt_mask: torch.Tensor, gt: torch.Tensor, scored: torch.Tensor,
                   *, t_branches: Sequence[int], cfg: GRPOConfig, opt: torch.optim.Optimizer, ref: CausalControllerGRU64 | None = None,
                   seed: int = 0, decision_every: int | None = None) -> dict[str, Any]:
    """Phase-9 Mem-GRPO loop on one clip (B = 1): for every branch point, warm the streamer causally with the
    streamer's own policy (decide=False), sample `cfg.G` sibling continuations of `cfg.horizon` ticks from the exact
    state clone, score them against `gt` [T, h, w] on `scored` [T] ticks only and take a clipped GRPO step. The
    controller weights are read in place by the (possibly graphed) streamer, so updates apply to the next rollout."""
    gen = torch.Generator().manual_seed(seed)
    log: dict[str, Any] = {"groups": 0, "tied": 0, "nan": 0, "rewards": [], "steps": 0}
    for tb in t_branches:
        with torch.inference_mode():
            streamer.reset(frames[:, 0], prompt_mask)
            streamer.set_decide(False)
            streamer.set_noise(None)
            for t in range(1, tb):
                streamer.step(frames[:, t], frame_idx=t)
        sibs, _info = run_mem_siblings(streamer, frames, t_branch=tb, horizon=cfg.horizon, G=cfg.G, gen=gen,
                                       decision_every=decision_every)
        R = mem_sibling_rewards(sibs, gt[tb:tb + cfg.horizon], scored[tb:tb + cfg.horizon], lam=cfg.lam)
        res = mem_grpo_update(streamer.ctrl, ref, sibs, R, opt, cfg)
        log["groups"] += 1
        log["tied"] += int(res["tied"])
        log["nan"] += int(res["nan_group"])
        log["steps"] += int(res["stepped"])
        log["rewards"].append([round(float(r), 6) for r in R])
    return log


__all__ = [
    "CausalControllerGRU64", "masked_log_softmax", "gumbel_noise", "TabularEpisode", "BudgetSpec", "BudgetState", "obs_dim",
    "frame_rewards", "trajectory_return", "Trajectories", "rollout_tabular", "oracle_actions", "train_bc",
    "train_action_value", "tune_action_value", "LinUCBBandit", "train_bandit", "GRPOConfig", "group_advantages", "grpo_loss",
    "train_grpo", "evaluate_policy", "benchmark_regimes", "GATE_ACTIONS", "build_gate_episode", "COMPUTE_ACTIONS",
    "build_compute_episode", "MEM_BASE_FEATS", "mem_n_actions", "mem_feat_dim", "mem_action_names", "MemControlConfig",
    "install_quality_tap", "uninstall_quality_tap", "quality_tap_refs", "controlled_plan", "merge_plans", "mem_features",
    "MEM_CHUNK", "fused_mem_decide", "torch_mem_decide",
    "MemControlledStreamer", "mem_streamer_class", "SiblingResult", "run_mem_siblings", "mem_sibling_rewards", "mem_grpo_update",
    "train_mem_grpo",
]
