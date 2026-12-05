#!/usr/bin/env python3
"""Task G20-B2: cleanroom bounded Mem-GRPO controller prototype, directly consumable by G19-A.

`MemGRPOController` is a strictly causal O(1)-state policy (GRUCell, 32 units) over G19-A's causal per-frame features
(`g19_counterfactual_oracle_probe.GRU_FEATS`, optionally + a G20-A `pre_occ_logit`) with three factorized Bernoulli
heads:  P0 empty-frame gate | P1 bounded memory write (W = 16: pinned prompt + bank <= 14 + current; eviction =
Walnut `select_memory_indices(policy="spread")`) | P2 native-HD 512^2 ROI zoom trigger (charged `roi_cost`).

Mem-GRPO trainer (offline over G19-A episode trajectories):
  * tables per episode from G19-A's per-episode NPZ (rollout A) + GT: exact per-frame Walnut J&F of the base mask,
    of the empty mask and of the cached ROI mask (where G19-A ran a ROI pass); `annotated` = scored & non-void.
  * per-frame reward  r_t = JF(executed P0/P2 output) - roi_cost * zoom + w_mem * write * (+1 if GT visible else -1)
    (P0 / P2 counterfactuals are exact because they are prediction-only; P1 changes future memory, which an offline
    table cannot replay -> memory-hygiene shaping, documented), episode reward R = masked mean over annotated frames;
    void / unannotated frames contribute exactly 0.0 (removed with `torch.where`, never `x * 0`).
  * G >= 4 trajectories per episode, sampled with counter-based generators seeded by (seed, episode, step, rank, g)
    (frame t uses row t only -> sampling is causal); group-relative advantage (R - mean) / (std + eps) with an exact
    zero-variance tie guard (A = 0.0 when std < eps); clipped surrogate + analytic Bernoulli KL to a frozen supervised
    reference policy `pi_ref`; token denominators made DDP-global (one detached all_reduce, floor BEFORE / world size).
Online executor `run_controller_episode` drives the real 400M H4-K4 (G19-A `H4K4WindowModel`) with the controller.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "b300_400m_scratch" / "results_vos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g19_counterfactual_oracle_probe as G19  # noqa: E402  (read-only)

EVS = G19.EVS
TOUCHED = ("g20_mem_grpo_controller.py", "test_g20_mem_grpo_controller.py")
N_ACT = 3                                              # (P0 empty, P1 write, P2 zoom)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


# =============================================================================
# 1. Policy
# =============================================================================


class MemGRPOController(nn.Module):
    """Strictly causal O(1)-state policy: h_t = GRUCell(x_t, h_{t-1}); logits_t = W h_t (3 Bernoulli heads)."""

    def __init__(self, n_in: int = len(G19.GRU_FEATS), hidden: int = 32, use_pre_occ: bool = False) -> None:
        super().__init__()
        self.use_pre_occ = bool(use_pre_occ)
        self.n_in = int(n_in) + int(self.use_pre_occ)
        self.hidden = int(hidden)
        self.cell = nn.GRUCell(self.n_in, self.hidden)
        self.head = nn.Linear(self.hidden, N_ACT)

    def init_state(self, B: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(B, self.hidden, device=device, dtype=dtype)

    def step(self, x_t: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.cell(x_t, h)
        return self.head(h), h

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """[B, T, F] -> (logits [B, T, 3], hidden [B, T, H]) by the SAME per-step recurrence as the online executor."""
        h = self.init_state(x.shape[0], x.device, x.dtype)
        lg, hs = [], []
        for t in range(x.shape[1]):
            l_t, h = self.step(x[:, t], h)
            lg.append(l_t)
            hs.append(h)
        return torch.stack(lg, 1), torch.stack(hs, 1)


def frame_features(occ: float, area: int, peak: float, fgconf: float, cadj: float, p_hmm: float, q: float,
                   orig_hw: tuple[int, int], pre_occ: float | None = None) -> torch.Tensor:
    """Single-frame version of `G19.gru_features` (identical formulas / order; G19 normalises log1p(area) by the
    packed native mask bit count = ceil(H*W / 8) * 8)."""
    S2 = float(((int(orig_hw[0]) * int(orig_hw[1]) + 7) // 8) * 8)
    f = [max(-20.0, min(20.0, occ)) / 10.0, 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, occ)))),
         math.log1p(area) / math.log(S2), peak, fgconf, cadj, p_hmm, q]
    if pre_occ is not None:
        f.append(max(-20.0, min(20.0, float(pre_occ))) / 10.0)
    return torch.tensor(f, dtype=torch.float32)


def _uniforms(seed: int, key: str, step: int, rank: int, g: int, T: int, device: torch.device | str) -> torch.Tensor:
    """Counter-based [T, 3] uniforms: frame t uses row t only (causal); identical on every rank / rerun."""
    h = int(hashlib.sha256(f"{seed}|{key}|{step}|{rank}|{g}".encode()).hexdigest()[:15], 16)
    gen = torch.Generator().manual_seed(h)
    return torch.rand(T, N_ACT, generator=gen, dtype=torch.float64).to(device)


def _frame_uniform(seed: int, key: str, t: int) -> torch.Tensor:
    h = int(hashlib.sha256(f"online|{seed}|{key}|{t}".encode()).hexdigest()[:15], 16)
    return torch.rand(N_ACT, generator=torch.Generator().manual_seed(h), dtype=torch.float64)


# =============================================================================
# 2. Offline Mem-GRPO tables from G19-A trajectories
# =============================================================================


@dataclasses.dataclass
class EpisodeTable:
    key: str
    recording_id: str
    feats: torch.Tensor          # [T1, F] float
    annotated: torch.Tensor      # [T1] bool  (scored & non-void)
    gt_vis: torch.Tensor         # [T1] float {0,1} (garbage allowed where not annotated)
    jf_base: torch.Tensor        # [T1]
    jf_empty: torch.Tensor       # [T1]
    jf_zoom: torch.Tensor        # [T1] (== jf_base where no cached ROI pass)
    zoom_avail: torch.Tensor     # [T1] bool

    def to(self, device: torch.device | str, dtype: torch.dtype = torch.float32) -> "EpisodeTable":
        return EpisodeTable(self.key, self.recording_id, self.feats.to(device, dtype), self.annotated.to(device),
                            self.gt_vis.to(device, dtype), self.jf_base.to(device, dtype), self.jf_empty.to(device, dtype),
                            self.jf_zoom.to(device, dtype), self.zoom_avail.to(device))


def _frame_jf(packed: np.ndarray, gte: Any, hw: tuple[int, int], bound_pix: int) -> float:
    j, f, _ = EVS._score_one_frame_exact(EVS.unpack_bool_mask(packed, hw), gte, bound_pix)
    return 0.5 * (j + f)


def build_table(ep: G19.Episode, z: dict[str, np.ndarray], zoom_source: str = "causal") -> EpisodeTable:
    """Exact per-frame Walnut J&F (bound_th 0.008) of base / empty / cached-ROI outputs for frames 1..T-1.

    `zoom_source="causal"` (default, neon #2731): only G19-A's causally-triggered ROI passes (`A_mask_zc`) count as
    zoom counterfactuals (unbiased w.r.t. the causal trigger; elsewhere a zoom action has no cached result -> reward =
    base J&F minus `roi_cost`).  `"causal+oracle"` also admits the GT-triggered passes (`A_mask_zo`)."""
    T1 = ep.T - 1
    hw = ep.orig_hw
    bound_pix = max(1, int(math.ceil(0.008 * math.hypot(*hw))))
    sc = set(ep.scored_frames())
    frames = list(range(1, ep.T))
    gt = {t: (ep._gt(t) if t in sc else np.zeros(hw, dtype=bool)) for t in frames}
    cache = EVS._build_fast_gt_cache(frames, gt, bound_pix, max_workers=8)
    zoom = {}
    for zk in (("A_mask_zc",) if zoom_source == "causal" else ("A_mask_zc", "A_mask_zo")):
        for j, i in enumerate(z[f"{zk}_idx"].tolist()):
            zoom.setdefault(i, z[zk][j])                 # causal ROI result preferred when both exist
    jb, je, jz, av, vis = [], [], [], [], []
    for i, t in enumerate(frames):
        g = cache[i]
        jb.append(_frame_jf(z["A_mask"][i], g, hw, bound_pix))
        je.append(1.0 if g.gt_sum == 0 else 0.0)
        jz.append(_frame_jf(zoom[i], g, hw, bound_pix) if i in zoom else jb[-1])
        av.append(i in zoom)
        vis.append(1.0 if g.gt_sum > 0 else 0.0)
    ann = torch.tensor([t in sc for t in frames])
    return EpisodeTable(ep.key, ep.recording_id, torch.from_numpy(G19.gru_features(z, "A")), ann, torch.tensor(vis),
                        torch.tensor(jb), torch.tensor(je), torch.tensor(jz), torch.tensor(av))


def build_tables(npz_dirs: Sequence[Path], episodes: Sequence[G19.Episode], zoom_source: str = "causal") -> list[EpisodeTable]:
    by_key = {e.key: e for e in episodes}
    out = []
    for d in npz_dirs:
        for f in sorted(Path(d).glob("*.npz")):
            z = dict(np.load(f, allow_pickle=False))
            k = str(z["key"])
            if k in by_key:
                out.append(build_table(by_key[k], z, zoom_source))
    return sorted(out, key=lambda t: t.key)


def save_tables(path: Path, tables: Sequence[EpisodeTable]) -> None:
    torch.save([dataclasses.asdict(t) for t in tables], path)


def load_tables(path: Path) -> list[EpisodeTable]:
    return [EpisodeTable(**d) for d in torch.load(path, weights_only=False)]


# =============================================================================
# 3. Reward / advantage / GRPO loss
# =============================================================================


@dataclasses.dataclass
class GRPOCfg:
    G: int = 8
    clip_eps: float = 0.2
    kl_beta: float = 0.05
    roi_cost: float = 0.02
    w_mem: float = 0.05
    adv_eps: float = 1e-6
    lr: float = 3e-3
    seed: int = 0
    epochs: int = 1          # K inner updates per sampled group; K = 1 => ratio == 1 (REINFORCE with group-normalised
                             # advantages); K > 1 re-uses the sampled actions / old log-probs so the PPO clip binds


def frame_rewards(tab: EpisodeTable, a: torch.Tensor, cfg: GRPOCfg) -> torch.Tensor:
    """a [G, T1, 3] {0,1} -> per-frame rewards [G, T1]; non-annotated frames are exactly 0.0 (`where`)."""
    empty, write, zoom = a[..., 0] > 0.5, a[..., 1] > 0.5, a[..., 2] > 0.5
    use_zoom = zoom & tab.zoom_avail
    jf = torch.where(empty, tab.jf_empty, torch.where(use_zoom, tab.jf_zoom, tab.jf_base))
    hyg = torch.where(write, 2.0 * tab.gt_vis - 1.0, torch.zeros_like(jf))
    r = jf - cfg.roi_cost * zoom.to(jf.dtype) + cfg.w_mem * hyg
    return torch.where(tab.annotated, r, torch.zeros_like(r))


def episode_rewards(tab: EpisodeTable, a: torch.Tensor, cfg: GRPOCfg) -> torch.Tensor:
    r = frame_rewards(tab, a, cfg)
    n = tab.annotated.to(r.dtype).sum()
    return r.sum(-1) / n.clamp_min(1.0)                # all-void episode -> exactly 0 for every g


def group_advantage(R: torch.Tensor, eps: float) -> torch.Tensor:
    """(R - mean) / (std + eps); exact 0.0 when std < eps (ties / all-void), never NaN."""
    mu = R.mean()
    sd = R.std(unbiased=False)
    tie = sd < eps
    return torch.where(tie, torch.zeros_like(R), (R - mu) / (sd + eps))


def bern_logp(logits: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    return -F.binary_cross_entropy_with_logits(logits, a, reduction="none")


def bern_kl(lp: torch.Tensor, lq: torch.Tensor) -> torch.Tensor:
    """Analytic KL(Bern(sigmoid(lp)) || Bern(sigmoid(lq))) per element (stable log-sigmoid form)."""
    p = torch.sigmoid(lp)
    return p * (F.logsigmoid(lp) - F.logsigmoid(lq)) + (1.0 - p) * (F.logsigmoid(-lp) - F.logsigmoid(-lq))


def sample_actions(logits: torch.Tensor, tab: EpisodeTable, cfg: GRPOCfg, step: int, rank: int) -> torch.Tensor:
    p = torch.sigmoid(logits.detach()).to(torch.float64)                      # [T1, 3]
    us = torch.stack([_uniforms(cfg.seed, tab.key, step, rank, g, p.shape[0], p.device) for g in range(cfg.G)])
    return (us < p.unsqueeze(0)).to(logits.dtype)                            # [G, T1, 3]


def grpo_terms(pi: nn.Module, pi_ref: nn.Module, tab: EpisodeTable, cfg: GRPOCfg, step: int, rank: int,
               a: torch.Tensor | None = None, logp_old: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Numerator pieces for one episode: surrogate sum, KL sum, token count (local), plus R / A for logging."""
    lg, _ = pi(tab.feats.unsqueeze(0))
    lg = lg[0]                                                              # [T1, 3]
    with torch.no_grad():
        lr_, _ = pi_ref(tab.feats.unsqueeze(0))
        lr_ = lr_[0]
    if a is None:
        a = sample_actions(lg, tab, cfg, step, rank)
    R = episode_rewards(tab, a, cfg)                                        # [G]
    A = group_advantage(R, cfg.adv_eps).detach()
    logp = bern_logp(lg.unsqueeze(0).expand_as(a), a)                       # [G, T1, 3]
    old = logp.detach() if logp_old is None else logp_old
    ratio = torch.exp(logp - old)
    surr = torch.minimum(ratio * A.view(-1, 1, 1), ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * A.view(-1, 1, 1))
    m = tab.annotated.view(1, -1, 1).expand_as(surr)
    zero = torch.zeros_like(surr)
    surr_sum = torch.where(m, surr, zero).sum()
    kl = bern_kl(lg, lr_).unsqueeze(0).expand_as(surr)
    kl_sum = torch.where(m, kl, zero).sum()
    n_tok = m.to(lg.dtype).sum().detach()
    clipped = ((ratio.detach() - 1.0).abs() > cfg.clip_eps) & m
    return {"surr_sum": surr_sum, "kl_sum": kl_sum, "n_tok": n_tok, "R": R.detach(), "A": A, "a": a,
            "logp": logp.detach(), "n_clipped": clipped.to(lg.dtype).sum().detach()}


def global_den(n_tok_local: torch.Tensor, ws: int, group: Any = None) -> torch.Tensor:
    """max(N_global, 1) / ws (floor BEFORE the division; one detached all_reduce under DDP)."""
    d = n_tok_local.detach().clone()
    if ws > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(d, op=torch.distributed.ReduceOp.SUM, group=group)
    return d.clamp_min(1.0) / float(ws)


def grpo_loss(pi: nn.Module, pi_ref: nn.Module, tabs: Sequence[EpisodeTable], cfg: GRPOCfg, step: int, rank: int,
              ws: int = 1, acts: Sequence[torch.Tensor] | None = None,
              olds: Sequence[torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    terms = [grpo_terms(pi, pi_ref, t, cfg, step, rank, a=None if acts is None else acts[i],
                        logp_old=None if olds is None else olds[i]) for i, t in enumerate(tabs)]
    surr = torch.stack([x["surr_sum"] for x in terms]).sum()
    kl = torch.stack([x["kl_sum"] for x in terms]).sum()
    n = torch.stack([x["n_tok"] for x in terms]).sum()
    den = global_den(n, ws)
    loss = (-surr + cfg.kl_beta * kl) / den
    return loss, {"R": torch.cat([x["R"] for x in terms]), "A": torch.cat([x["A"] for x in terms]), "n_tok": n,
                  "kl_mean": (kl / den).detach(), "den": den, "acts": [x["a"] for x in terms],
                  "logps": [x["logp"] for x in terms],
                  "clip_frac": (torch.stack([x["n_clipped"] for x in terms]).sum() / n.clamp_min(1.0)).detach()}


# =============================================================================
# 4. Supervised reference policy + training / evaluation
# =============================================================================


def supervised_targets(tab: EpisodeTable, cfg: GRPOCfg) -> torch.Tensor:
    gain = (tab.jf_zoom - tab.jf_base) > cfg.roi_cost
    return torch.stack([1.0 - tab.gt_vis, tab.gt_vis, (gain & tab.zoom_avail).to(tab.gt_vis.dtype)], -1)


def pretrain_reference(tabs: Sequence[EpisodeTable], cfg: GRPOCfg, *, epochs: int = 15, use_pre_occ: bool = False,
                       device: torch.device | str = "cpu") -> MemGRPOController:
    """Supervised (calibration-fold) init: P0 <- GT absence, P1 <- GT visibility, P2 <- profitable cached ROI."""
    torch.manual_seed(cfg.seed)
    m = MemGRPOController(use_pre_occ=use_pre_occ).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    # class-balanced per-head BCE (pos_weight = n_neg / n_pos over the calibration targets): the rare absent /
    # profitable-zoom frames are not drowned by an "always present / never zoom" prior
    pos = torch.zeros(N_ACT, dtype=torch.float64)
    neg = torch.zeros(N_ACT, dtype=torch.float64)
    for t in tabs:
        y = supervised_targets(t, cfg).double()[t.annotated.cpu() if t.annotated.device.type == "cpu" else t.annotated]
        pos += y.sum(0).cpu()
        neg += (1.0 - y).sum(0).cpu()
    pw = torch.where((pos > 0) & (neg > 0), neg / pos.clamp_min(1.0), torch.ones_like(pos)).float().to(device)
    m.pos_weight = pw.tolist()  # type: ignore[attr-defined]
    order = list(range(len(tabs)))
    for e in range(epochs):
        np.random.Generator(np.random.PCG64(cfg.seed * 7 + e)).shuffle(order)
        for i in order:
            t = tabs[i]
            lg, _ = m(t.feats.unsqueeze(0))
            y = supervised_targets(t, cfg)
            w = t.annotated.to(lg.dtype).view(-1, 1).expand_as(y)
            if float(w.sum()) == 0:
                continue
            ce = F.binary_cross_entropy_with_logits(lg[0], torch.where(w > 0, y, torch.zeros_like(y)), reduction="none",
                                                    pos_weight=pw.to(lg.dtype))
            loss = torch.where(w > 0, ce, torch.zeros_like(ce)).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def evaluate_greedy(pi: nn.Module, tabs: Sequence[EpisodeTable], cfg: GRPOCfg) -> dict[str, float]:
    """Deterministic greedy policy (p >= 0.5) on held-out episodes: mean episode reward and executed J&F."""
    Rs, jfs, zr, er, wr = [], [], [], [], []
    for t in tabs:
        lg, _ = pi(t.feats.unsqueeze(0))
        a = (torch.sigmoid(lg[0]) >= 0.5).to(lg.dtype).unsqueeze(0)
        Rs.append(float(episode_rewards(t, a, cfg)[0]))
        c0 = GRPOCfg(**{**dataclasses.asdict(cfg), "roi_cost": 0.0, "w_mem": 0.0})
        jfs.append(float(episode_rewards(t, a, c0)[0]))
        m = t.annotated.float()
        n = max(1.0, float(m.sum()))
        zr.append(float((a[0, :, 2] * m).sum()) / n)
        er.append(float((a[0, :, 0] * m).sum()) / n)
        wr.append(float((a[0, :, 1] * m).sum()) / n)
    return {"mean_reward": float(np.mean(Rs)), "mean_exec_JF": float(np.mean(jfs)), "zoom_rate": float(np.mean(zr)),
            "empty_rate": float(np.mean(er)), "write_rate": float(np.mean(wr)), "n": len(tabs),
            "per_episode_reward": {t.key: r for t, r in zip(tabs, Rs)}, "per_episode_exec_JF": {t.key: j for t, j in zip(tabs, jfs)}}


def delta_bootstrap(before: dict[str, Any], after: dict[str, Any], tabs: Sequence[EpisodeTable], *, B: int = 2000,
                    seed: int = 0) -> dict[str, Any]:
    """Held-out recording-cluster paired bootstrap (G19-A `cluster_bootstrap`) of the greedy reward / J&F change."""
    keys = sorted(t.key for t in tabs)
    rec_of = {t.key: t.recording_id for t in tabs}
    out = {}
    for name in ("per_episode_reward", "per_episode_exec_JF"):
        per = {k: {"before": float(before[name][k]), "after": float(after[name][k])} for k in keys}
        bs = G19.cluster_bootstrap(per, keys, rec_of, B=B, seed=seed, base="before")
        out[name.replace("per_episode_", "")] = {"delta": bs["after"]["delta_vs_base"], "delta_ci95": bs["after"]["delta_ci95"],
                                                  "recordings": len(set(rec_of.values()))}
    return out


def train_grpo(pi: nn.Module, pi_ref: nn.Module, tabs: Sequence[EpisodeTable], cfg: GRPOCfg, steps: int, *,
               rank: int = 0, ws: int = 1, log: list | None = None) -> torch.optim.Optimizer:
    """Mem-GRPO: per step ONE sampled group per episode, then `cfg.epochs` updates on it (old log-probs frozen at
    sampling).  Under DDP every parameter gradient (zero-filled if None, so the collectives can never desync) is
    all-reduced (sum) and divided by world size."""
    if not tabs:
        raise ValueError("train_grpo needs >= 1 episode table on every rank")
    opt = torch.optim.Adam(pi.parameters(), lr=cfg.lr)
    for s in range(steps):
        acts = olds = None
        for k in range(max(1, int(cfg.epochs))):
            loss, info = grpo_loss(pi, pi_ref, tabs, cfg, s, rank, ws, acts=acts, olds=olds)
            if k == 0:
                acts, olds = info["acts"], info["logps"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for p in pi.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            if ws > 1:
                for p in pi.parameters():
                    torch.distributed.all_reduce(p.grad)
                    p.grad.div_(ws)
            opt.step()
            if log is not None:
                log.append({"step": s, "epoch": k, "loss": loss.detach(), "R_mean": info["R"].mean().detach(),
                            "A": info["A"].detach(), "kl": info["kl_mean"], "den": info["den"], "clip_frac": info["clip_frac"]})
    return opt


# =============================================================================
# 5. Online executor on the real model (causal leak / VRAM gates)
# =============================================================================


def run_controller_episode(model: Any, ep: G19.Episode, ctrl: MemGRPOController, *, W: int = 16, seed: int = 0,
                           on_frame: Any = None, pre_occ_fn: Any = None) -> dict[str, Any]:
    """Strictly causal streaming rollout executed by the controller: features of frame t (from frames <= t) ->
    h_t, logits_t -> sampled a_t (counter-based per-frame uniforms) -> P2 ROI pass (if zoom & a confident box exists),
    P0 empty gate, P1 write of frame t into the bounded bank (<= W - 2, spread eviction, prompt pinned)."""
    S, cap = ep.S, W - 2
    prompt_u8 = ep.frame(0, (0.0, 0.0, 1.0, 1.0))
    pm = ep.prompt_mask
    prompt_area = int(pm.sum())
    bank: list[G19.MemSlot] = []
    hmm = EVS.OnlineHMMv3bState()
    prev_u8 = prompt_u8
    last_box = G19._bbox(pm)
    h = ctrl.init_state(1, "cpu")
    rec: dict[str, Any] = {k: [] for k in ("t", "h", "logits", "a", "bank", "out", "zoomed", "occ")}
    for t in range(1, ep.T):
        cur = ep.frame(t, (0.0, 0.0, 1.0, 1.0))
        logit, occ = model(G19._window(prompt_u8, bank, cur, W), pm)
        logit_c = logit.detach().float().cpu()
        fg = logit_c >= 0.0
        q, occ_p, area = EVS.compute_frame_quality(logit_c, occ, prompt_area)
        c_adj = EVS.compute_causal_pair_corr(prev_u8, cur)
        p_hmm, _k, _e = hmm.step(occ, logit_c, c_adj)
        p_in = torch.sigmoid(logit_c)
        peak = float(p_in.reshape(-1).topk(min(16, p_in.numel())).values.mean())
        fgconf = float(p_in[fg].mean()) if bool(fg.any()) else 0.0
        pre = float(pre_occ_fn(t)) if (pre_occ_fn is not None and ctrl.use_pre_occ) else None
        x = frame_features(occ, area, peak, fgconf, c_adj, p_hmm, q, ep.orig_hw, pre).unsqueeze(0)
        with torch.no_grad():
            lg, h = ctrl.step(x, h)
        a = (_frame_uniform(seed, ep.key, t) < torch.sigmoid(lg[0]).double()).tolist()
        out_logit = logit_c
        zoomed = False
        if a[2] and last_box is not None:
            out_logit = G19._roi_pass(model, ep, bank, t, G19._roi_around(last_box), pm, W)
            zoomed = True
        out = G19._pack_native(torch.full_like(out_logit, -20.0) if a[0] else out_logit, ep.orig_hw)
        if a[1]:
            bank = G19._bank_select(bank + [G19.MemSlot(t, cur, q, occ_p, area)], cap)
        if occ_p >= 0.5 and area > 0:
            last_box = G19._bbox(fg) or last_box
        prev_u8 = cur
        for k, v in (("t", t), ("h", h.clone()), ("logits", lg.clone()), ("a", tuple(bool(x) for x in a)),
                     ("bank", [s.t for s in bank]), ("out", out), ("zoomed", zoomed), ("occ", occ)):
            rec[k].append(v)
        if on_frame is not None:
            on_frame(t)
    return rec


def controller_leak_check(model: Any, ep: G19.Episode, ctrl: MemGRPOController, t: int, *, W: int = 16, seed: int = 0) -> dict[str, Any]:
    pert = G19.PerturbedEpisode(ep, t).as_episode()
    a = run_controller_episode(model, ep, ctrl, W=W, seed=seed)
    b = run_controller_episode(model, pert, ctrl, W=W, seed=seed)
    n = t
    same = {"h": all(torch.equal(x, y) for x, y in zip(a["h"][:n], b["h"][:n])),
            "logits": all(torch.equal(x, y) for x, y in zip(a["logits"][:n], b["logits"][:n])),
            "actions": a["a"][:n] == b["a"][:n], "bank": a["bank"][:n] == b["bank"][:n],
            "outputs": all(np.array_equal(x, y) for x, y in zip(a["out"][:n], b["out"][:n])),
            "zoomed": a["zoomed"][:n] == b["zoomed"][:n], "occ": a["occ"][:n] == b["occ"][:n]}
    differs = any(not np.array_equal(x, y) for x, y in zip(a["out"][n:], b["out"][n:])) or \
        any(not torch.equal(x, y) for x, y in zip(a["h"][n:], b["h"][n:]))
    acts = np.array(a["a"][:n], dtype=float)
    return {"t": t, "T": ep.T, "fields": same, "bit_identical_upto_t": all(same.values()), "differs_after_t": differs,
            "action_rates_upto_t": acts.mean(0).round(3).tolist() if len(acts) else None,
            "max_bank": max(len(b_) for b_ in a["bank"]), "pass": bool(all(same.values()) and differs)}


def controller_vram_check(model: Any, ep: G19.Episode, ctrl: MemGRPOController, dev: torch.device, *, W: int = 16,
                          warm: int = 24, seed: int = 0) -> dict[str, Any]:
    mem: list[tuple[int, int, int]] = []
    run_controller_episode(model, ep, ctrl, W=W, seed=seed)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    rec = run_controller_episode(model, ep, ctrl, W=W, seed=seed,
                                 on_frame=lambda t: mem.append((t, torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev))))
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    st = [m for m in mem if m[0] >= warm]
    al, rs = [m[1] for m in st], [m[2] for m in st]
    acts = np.array(rec["a"], dtype=float)
    return {"frames": ep.T, "alloc_drift_bytes": max(al) - min(al), "reserved_drift_bytes": max(rs) - min(rs),
            "ms_per_frame": round(wall * 1e3 / (ep.T - 1), 2), "max_bank": max(len(b) for b in rec["bank"]),
            "action_rates": acts.mean(0).round(3).tolist(), "zoom_passes": int(sum(rec["zoomed"])),
            "pass": bool(max(al) - min(al) == 0 and max(rs) - min(rs) == 0 and max(len(b) for b in rec["bank"]) <= W - 2)}


def active_controller(seed: int = 0, use_pre_occ: bool = False) -> MemGRPOController:
    """Controller with biases set so every head fires on a fraction of frames (gates exercise all 3 action paths)."""
    torch.manual_seed(seed)
    c = MemGRPOController(use_pre_occ=use_pre_occ)
    with torch.no_grad():
        c.head.bias.copy_(torch.tensor([-1.0, 0.0, -1.5]))
    return c


__all__ = ["delta_bootstrap", "EpisodeTable", "GRPOCfg", "MemGRPOController", "active_controller", "bern_kl", "build_table", "build_tables",
           "controller_leak_check", "controller_vram_check", "episode_rewards", "evaluate_greedy", "frame_features",
           "frame_rewards", "global_den", "grpo_loss", "grpo_terms", "group_advantage", "load_tables",
           "pretrain_reference", "run_controller_episode", "save_tables", "train_grpo"]
