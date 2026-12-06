#!/usr/bin/env python3
"""Task G22-A: zero-train Split-Bank (`K_vis + K_occ`) memory + strictly post-fusion `P0_gru32_cal` / `jgeom` + Bayes-J&F.

All of it is inference-only (no training): drop-in policies for the G19-A strictly causal streaming engine on the Walnut
400M H4-K4 (`walnut_fast_stack_v1`), scored / evicted with Walnut's own `eval_vos_streaming` code.

1. Split-Bank memory (`SplitBankCfg`, `SplitBank`, `run_split_bank_episode`)
   W-frame window = pinned GT prompt `t = 0` + `K_vis` visible-anchor slots + `K_occ` recent / occluder-context slots +
   the current frame (`W >= 3`, `k_vis + k_occ <= W - 2`; `k_vis = 0` -> pure recent FIFO, `k_occ = 0` -> exactly the
   G19-A `gated` bank).  After the forward of frame t, frame t is classified from frame-t outputs only (strictly causal:
   the window of frame t holds frames `<= t - 1` + t): visible (`sigmoid(occ) >= tau_occ` and `q_score >= tau_q`, or a
   caller-supplied causal `vis_fn`) frames enter the visible-anchor pool, which is evicted with Walnut's
   `select_memory_indices(policy="spread")` -- so clean pre-occlusion anchors survive arbitrarily long (50-150f)
   occlusions, because nothing is written to the pool while the object is hidden.  The `K_occ` most recent frames that
   are not visible anchors (any visibility; deduplicated against `K_vis` and `t = 0`) carry the occluder / scene
   context.  The bank is chronologically sorted, every slot is `0 < s < t`, `|bank| <= W - 2`.

2. `PostFusionP0BayesWrapper` (home_cluster seq=22/23 hard law: P0 gating strictly AFTER multi-view fusion)
   `stage in ("single_1x", "post_fusion")` only -- a pre-fusion stage (per-view / 1.25x crop gating) raises ValueError.
   Policies: `none` | `gru32_cal` (G21-A1 calibrated GRU presence + causal hysteresis, optionally extended with the G20-A
   `p_vis_pre` cue through a nested 2-D hysteresis) | `jgeom` (home_cluster certified `sqrt(p_occ * p_vp) < tau` ->
   empty, default `tau = 0.35`) | `gru32_cal_with_vp` (both must keep).  Kept frames use Walnut's tau=0.5, or (opt-in
   `bayes=True`, no J&F A/B yet: random-init weights) the bounded Bayes-J&F refinement: `bayes_jf_threshold` maximises
   expected `0.5 * (E[J] + E[F])` over nested top-k masks with `tau >= 0.25`, counting only pixels inside a dilated ROI
   of the tau=0.5 mask; emptiness stays P0's decision alone.  The pure function (also with the empty branch: frame
   presence `1 - p_present`, or `prod(1 - p)`) is verified against `bayes_jf_threshold_reference` (slow FP64, fsum).

3. TTA (`tta_forward`, `H4K4TTAWindowModel`): Walnut's `hflip_ms640` view set / order / logit averaging (bitwise vs
   `SlidingWindowStreamingAdapter._forward_windows_tta_batch`), fused BEFORE any P0 decision; `PreFusionGateReference`
   is the per-view any-veto counterfactual used by the adversarial OOD 1.25x-crop test.

No custom kernel: pure torch ops (sort / cumsum / interpolate) + the unmodified fast stack.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "b300_400m_scratch" / "results_vos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g19_counterfactual_oracle_probe as G19  # noqa: E402

EVS = G19.EVS
TOUCHED = ("g22_split_bank_post_fusion_p0.py", "tests/test_g22_split_bank_post_fusion_p0.py")
STAGES = ("single_1x", "post_fusion")
P0_POLICIES = ("none", "gru32_cal", "jgeom", "gru32_cal_with_vp")
TTA_MODES = ("none", "hflip", "ms640", "hflip_ms640")
JGEOM_TAU = 0.35


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


# =============================================================================
# 1. Split-Bank memory
# =============================================================================


@dataclasses.dataclass(frozen=True)
class SplitBankCfg:
    W: int = 16
    k_vis: int = 8
    k_occ: int = 6
    tau_occ: float = 0.5             # visible-anchor admission (same rule as G19-A `gated`)
    tau_q: float = 0.25

    def __post_init__(self) -> None:
        for n in ("W", "k_vis", "k_occ"):
            v = getattr(self, n)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise TypeError(f"SplitBankCfg.{n} must be an int, got {type(v).__name__}")
        if self.W < 3:
            raise ValueError(f"SplitBankCfg: W={self.W} < 3 (prompt + >= 1 memory slot + current frame)")
        if self.k_vis < 0 or self.k_occ < 0:
            raise ValueError(f"SplitBankCfg: k_vis={self.k_vis}, k_occ={self.k_occ} must be >= 0")
        if self.k_vis + self.k_occ > self.W - 2:
            raise ValueError(f"SplitBankCfg: k_vis + k_occ = {self.k_vis + self.k_occ} > W - 2 = {self.W - 2}")
        if self.k_vis + self.k_occ == 0:
            raise ValueError("SplitBankCfg: k_vis + k_occ must be >= 1")
        if not (math.isfinite(self.tau_occ) and math.isfinite(self.tau_q)):
            raise ValueError("SplitBankCfg: tau_occ / tau_q must be finite")


class SplitBank:
    """Bounded causal memory: `K_vis` visible anchors (Walnut `spread` eviction) + `K_occ` most-recent context frames."""

    def __init__(self, cfg: SplitBankCfg) -> None:
        self.cfg = cfg
        self.vis: list[G19.MemSlot] = []
        self.recent: list[G19.MemSlot] = []
        self.last_t = 0

    def write(self, slot: G19.MemSlot, visible: bool) -> None:
        """Commit frame `slot.t` (after its own forward). Frames must arrive strictly increasing, `t >= 1`."""
        t = int(slot.t)
        if t <= self.last_t:
            raise ValueError(f"SplitBank.write: t={t} must be > {self.last_t} (strictly increasing, t=0 is the prompt)")
        self.last_t = t
        if visible and self.cfg.k_vis > 0:
            self.vis = G19._bank_select(self.vis + [slot], self.cfg.k_vis)
        self.recent.append(slot)
        keep = self.cfg.k_occ + self.cfg.k_vis          # >= k_occ non-anchor frames always survive the dedup
        if len(self.recent) > keep:
            self.recent = self.recent[-keep:]

    def occ_context(self) -> list[G19.MemSlot]:
        vis_t = {s.t for s in self.vis}
        rec = [s for s in self.recent if s.t not in vis_t]
        return rec[-self.cfg.k_occ:] if self.cfg.k_occ > 0 else []

    def slots(self) -> list[G19.MemSlot]:
        return sorted(self.vis + self.occ_context(), key=lambda s: s.t)

    def window(self, prompt_u8: torch.Tensor, cur_u8: torch.Tensor) -> list[torch.Tensor]:
        return G19._window(prompt_u8, self.slots(), cur_u8, self.cfg.W)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(x)))))


def prompt_colour_cue(prompt_u8: torch.Tensor, prompt_mask: torch.Tensor, frame_u8: torch.Tensor,
                      thr: float = 0.01) -> float:
    """Causal model-free visibility cue (frame t + prompt only): matching-pixel count / prompt area, where a pixel
    matches when its chroma (RGB minus the pixel's channel mean, in [0, 1] units) is within `thr` (mean |d|) of the
    prompt object's mean chroma -- shading / texture invariant.  Used as `vis_fn` evidence where the random-init 400M
    weights carry no visibility information (no checkpoint on this host)."""
    pm = prompt_mask.float()
    x0 = prompt_u8.float() / 255.0
    c0 = x0 - x0.mean(0, keepdim=True)
    col = (c0 * pm).flatten(1).sum(1) / pm.sum().clamp_min(1.0)
    x = frame_u8.float() / 255.0
    d = ((x - x.mean(0, keepdim=True)) - col.view(3, 1, 1)).abs().mean(0)
    return float((d < thr).sum()) / max(1.0, float(pm.sum()))


def run_split_bank_episode(model: Any, ep: G19.Episode, cfg: SplitBankCfg, *, post: "PostFusionP0BayesWrapper | None" = None,
                           gt_access: G19.GTAccess | None = None, on_frame: Callable[[int], None] | None = None,
                           vis_fn: Callable[[dict[str, Any]], bool] | None = None,
                           pre_occ: Callable[[], float | None] | None = None) -> dict[str, Any]:
    """One strictly causal Split-Bank rollout (P2 off).  `model(window_u8, prompt) -> (logit [S,S], occ)` is any G19-A
    window model (single view, or `H4K4TTAWindowModel` / `TTAWindowModel`: views fused BEFORE this function sees them).
    `pre_occ()` returns the fused G20-A `pre_occ_logit` of the forward just run (or None).  `vis_fn(feats)` (causal:
    frame-t features + frame-t RGB under `feats["frame_u8"]`) overrides the visible-anchor rule.  `post` (reset here)
    is the post-fusion P0 + Bayes-J&F wrapper; its packed native output is `rec["out"]`.  `gt_access` is accepted only
    so callers can prove it is never read (`A(GTAccess) == A(None)`, 0 reads)."""
    del gt_access                                       # never read: every decision uses frames <= t only
    S, W = ep.S, cfg.W
    prompt_u8 = ep.frame(0, (0.0, 0.0, 1.0, 1.0))
    pm = ep.prompt_mask
    if pm.dim() == 3 and pm.shape[0] == 1:
        pm = pm.squeeze(0)
    prompt_area = int(pm.sum())
    bank = SplitBank(cfg)
    hmm = EVS.OnlineHMMv3bState()
    prev_u8 = prompt_u8
    keys = ("t", "occ", "area", "peak", "fgconf", "cadj", "p_hmm", "q", "p_vp", "visible", "bank", "bank_vis",
            "bank_occ", "mask")
    rec: dict[str, Any] = {k: [] for k in keys}
    if post is not None:
        post.reset()
        for k in ("p0_keep", "gru_p", "gru_h", "jgeom", "bayes_tau", "bayes_k", "out"):
            rec[k] = []
    for t in range(1, ep.T):
        cur = ep.frame(t, (0.0, 0.0, 1.0, 1.0))
        rec["bank"].append([s.t for s in bank.slots()])            # the memory frame t is predicted from
        rec["bank_vis"].append([s.t for s in bank.vis])
        rec["bank_occ"].append([s.t for s in bank.occ_context()])
        logit, occ = model(bank.window(prompt_u8, cur), pm)
        p_vp_logit = pre_occ() if pre_occ is not None else None
        logit_c = logit.detach().float().cpu()
        fg = logit_c >= 0.0
        q, occ_p, area = EVS.compute_frame_quality(logit_c, occ, prompt_area)
        c_adj = EVS.compute_causal_pair_corr(prev_u8, cur)
        p_hmm, _knee, _h_empty = hmm.step(occ, logit_c, c_adj)
        p_in = torch.sigmoid(logit_c)
        peak = float(p_in.reshape(-1).topk(min(16, p_in.numel())).values.mean())
        fgconf = float(p_in[fg].mean()) if bool(fg.any()) else 0.0
        feats = {"t": t, "occ": occ, "occ_p": occ_p, "q": q, "area": area, "peak": peak, "fgconf": fgconf, "cadj": c_adj,
                 "p_hmm": p_hmm, "p_vp": None if p_vp_logit is None else _sigmoid(p_vp_logit), "frame_u8": cur,
                 "prompt_u8": prompt_u8, "prompt_mask": pm}
        visible = bool(vis_fn(feats)) if vis_fn is not None else bool(occ_p >= cfg.tau_occ and q >= cfg.tau_q)
        bank.write(G19.MemSlot(t, cur, q, occ_p, area), visible)
        prev_u8 = cur
        for k, v in (("t", t), ("occ", occ), ("area", area), ("peak", peak), ("fgconf", fgconf), ("cadj", c_adj),
                     ("p_hmm", p_hmm), ("q", q), ("p_vp", feats["p_vp"]), ("visible", visible)):
            rec[k].append(v)
        rec["mask"].append(G19._pack_native(logit_c, ep.orig_hw))
        if post is not None:                            # on the model's device (GPU sort / scan for Bayes-J&F)
            d = post.step(feats, logit.detach().float(), ep.orig_hw)
            for k in ("p0_keep", "gru_p", "jgeom", "bayes_tau", "bayes_k"):
                rec[k].append(d[k])
            rec["gru_h"].append(d["gru_h"])
            rec["out"].append(d["out"])
        if on_frame is not None:
            on_frame(t)
    return rec


# =============================================================================
# 2. Bayes-J&F optimal thresholding
# =============================================================================


def _sanitize_prob(p: torch.Tensor) -> torch.Tensor:
    p = p.detach().to(torch.float64).reshape(-1)
    return torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)


def _check_p_present(p_present: float | None) -> float | None:
    if p_present is None:
        return None
    v = float(p_present)
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"p_present={p_present!r} must be a probability in [0, 1]")
    return v


def bayes_jf_threshold(prob: torch.Tensor, p_present: float | None = None, *, roi: torch.Tensor | None = None,
                       tau_min: float = 0.0, allow_empty: bool = True) -> dict[str, Any]:
    """Expected-J&F-optimal binarisation of per-pixel foreground probabilities `prob` (any shape).

    Pixel set: all pixels, or only those inside the bool mask `roi` (same shape; outside pixels are background and
    contribute neither candidates nor mass -- without a ROI the diffuse background mass `P` of a 262k-pixel frame
    dominates the objective and the decision floods / deletes the object).  Candidates are the nested masks
    `{p >= tau}` with `tau >= tau_min` (top-k by probability; only k at a strict value boundary, so ties are never
    split) plus, if `allow_empty`, the empty mask.  For k >= 1 (`A_k` = sum of the top-k p, `P` = sum of p over the
    pixel set, ratio-of-expectations approximation of Nowozin 2014 -- exact-E[J&F] regret <= 0.061 at n <= 8 pixels):
    `E[J] = A_k / (k + P - A_k)`, `E[F] = 2 A_k / (k + P)` (region F-measure / Dice proxy of Walnut's boundary F),
    `R_k = 0.5 * (E[J] + E[F])`.  Empty mask: J = F = 1 iff the GT is empty --
      * `p_present` given (calibrated FRAME-level presence): `E_empty = 1 - p_present`, `E_k = p_present * R_k`;
      * `p_present=None`: per-pixel independence, `E_empty = prod(1 - p)` (~0 on large maps: reference / tests only).
    First maximum wins (smallest k); ties between empty and k >= 1 go to empty.  FP64; NaN -> 0, +-inf -> 1 / 0.  No
    admissible candidate -> empty.  -> {"k", "tau" (keep p >= tau; +inf = empty), "objective", "empty", "n"}."""
    pp = _check_p_present(p_present)
    p = _sanitize_prob(prob)
    if roi is not None:
        r = roi.detach().reshape(-1).to(device=p.device, dtype=torch.bool)
        if r.numel() != p.numel():
            raise ValueError(f"roi has {r.numel()} elements, prob has {p.numel()}")
        p = p[r]
    n = int(p.numel())
    if pp is None:
        log_empty = torch.log1p(-p).sum() if n else torch.zeros((), dtype=torch.float64, device=p.device)
        obj_empty = float(torch.exp(log_empty))
    else:
        obj_empty = 1.0 - pp
    empty = {"k": 0, "tau": math.inf, "objective": obj_empty if allow_empty else -math.inf, "empty": True, "n": n}
    if n == 0:
        return empty
    ps, _ = torch.sort(p, descending=True)
    A = torch.cumsum(ps, 0)
    P = A[-1]
    k = torch.arange(1, n + 1, dtype=torch.float64, device=p.device)
    ej = A / (k + P - A)
    ef = 2.0 * A / (k + P)
    obj = 0.5 * (ej + ef)
    if pp is not None:
        obj = obj * pp
    ok = ps >= float(tau_min)
    if n > 1:
        ok[:-1] &= ps[:-1] > ps[1:]                      # k is admissible iff p_(k) > p_(k+1) and p_(k) >= tau_min
    if not bool(ok.any()):
        return empty
    obj = torch.where(ok, obj, torch.full_like(obj, -math.inf))
    best = int(torch.argmax(obj))                       # first max
    best_obj = float(obj[best])
    if allow_empty and obj_empty >= best_obj:
        return empty
    return {"k": best + 1, "tau": float(ps[best]), "objective": best_obj, "empty": False, "n": n}


def bayes_jf_threshold_reference(prob: Any, p_present: float | None = None, *, roi: Any = None, tau_min: float = 0.0,
                                 allow_empty: bool = True) -> dict[str, Any]:
    """Independent slow FP64 reference of `bayes_jf_threshold`: explicit loop over the distinct probability values
    (descending), exactly rounded sums (`math.fsum`), same pixel-set / objective / tie / empty-branch rules."""
    pp = _check_p_present(p_present)
    p = [float(v) for v in np.asarray(torch.as_tensor(prob).detach().cpu().double().reshape(-1).numpy())]
    if roi is not None:
        rm = np.asarray(torch.as_tensor(roi).detach().cpu().reshape(-1).numpy()).astype(bool)
        p = [v for v, keep in zip(p, rm) if keep]
    p = [0.0 if math.isnan(v) else (1.0 if v == math.inf else (0.0 if v == -math.inf else min(1.0, max(0.0, v)))) for v in p]
    if pp is None:
        obj_empty = math.exp(math.fsum(math.log1p(-v) if v < 1.0 else -math.inf for v in p)) if p else 1.0
    else:
        obj_empty = 1.0 - pp
    best = {"k": 0, "tau": math.inf, "objective": obj_empty if allow_empty else -math.inf, "empty": True, "n": len(p)}
    if not p:
        return best
    P = math.fsum(p)
    best_k_obj = -math.inf
    best_k: dict[str, Any] | None = None
    for thr in sorted(set(p), reverse=True):
        if thr < tau_min:
            break
        sel = [v for v in p if v >= thr]
        k = len(sel)
        A = math.fsum(sel)
        obj = 0.5 * (A / (k + P - A) + 2.0 * A / (k + P))
        if pp is not None:
            obj = obj * pp
        if obj > best_k_obj:
            best_k_obj, best_k = obj, {"k": k, "tau": thr, "objective": obj, "empty": False, "n": len(p)}
    if best_k is not None and (not allow_empty or best_k_obj > obj_empty):
        return best_k
    return best


def dilated_roi(mask_S: torch.Tensor, radius: int) -> torch.Tensor:
    """Square dilation (Chebyshev radius `radius` px) of a bool (S, S) mask -> bool (S, S)."""
    r = int(radius)
    if r <= 0:
        return mask_S.bool()
    return F.max_pool2d(mask_S.float()[None, None], kernel_size=2 * r + 1, stride=1, padding=r)[0, 0] > 0.5


# =============================================================================
# 3. Strictly post-fusion P0 wrapper
# =============================================================================


class Hysteresis2D:
    """Nested 2-D causal hysteresis over the GRU presence posterior `p_g` and the G20-A pre-memory visibility `p_v`.

    State starts PRESENT.  present -> absent iff `p_g < g_off` AND (`p_v` missing or `p_v < v_off`); absent -> present
    iff `p_g >= g_on` OR (`p_v` present and `p_v >= v_on`); `g_off <= g_on`, `v_off <= v_on`.  With the vp cue disabled
    (`v_off = v_on = None`) this is exactly G21-A1's `GRUPresenceGate` hysteresis (`(p >= off) if present else
    (p >= on)`); `v_off >= 1`, `v_on = +inf` is the same decision with the cue supplied."""

    def __init__(self, g_off: float, g_on: float, v_off: float | None = None, v_on: float | None = None) -> None:
        if not g_off <= g_on:
            raise ValueError("Hysteresis2D: g_off must be <= g_on")
        if (v_off is None) != (v_on is None):
            raise ValueError("Hysteresis2D: give both v_off and v_on, or neither")
        if v_off is not None and not v_off <= v_on:          # type: ignore[operator]
            raise ValueError("Hysteresis2D: v_off must be <= v_on")
        self.g_off, self.g_on = float(g_off), float(g_on)
        self.v_off = None if v_off is None else float(v_off)
        self.v_on = None if v_on is None else float(v_on)
        self.present = True

    def reset(self) -> None:
        self.present = True

    def step(self, p_g: float, p_v: float | None) -> bool:
        use_v = self.v_off is not None and p_v is not None
        if self.present:
            self.present = (p_g >= self.g_off) or (use_v and p_v >= self.v_off)       # type: ignore[operator]
        else:
            self.present = (p_g >= self.g_on) or (use_v and p_v >= self.v_on)         # type: ignore[operator]
        return bool(self.present)


class PostFusionP0BayesWrapper:
    """P0 presence gate + Bayes-J&F binarisation applied ONCE per frame on the FUSED outputs (single 1x view or after
    multi-view TTA fusion).  Pre-fusion use (per-view / 1.25x crop gating) is structurally rejected."""

    def __init__(self, policy: str = "gru32_cal", *, stage: str, gru: G19.GRUPresence | None = None,
                 tau_off: float = 0.5, tau_on: float = 0.5, vp_off: float | None = None, vp_on: float | None = None,
                 jgeom_tau: float = JGEOM_TAU, bayes: bool = False, bayes_tau_min: float = 0.25,
                 bayes_roi_radius: int = 16) -> None:
        if stage not in STAGES:
            raise ValueError(f"PostFusionP0BayesWrapper: stage={stage!r} rejected; P0 gating is strictly post-fusion "
                             f"(allowed {STAGES}); pre-fusion 1.25x crop / per-view gating is forbidden")
        if policy not in P0_POLICIES:
            raise ValueError(f"PostFusionP0BayesWrapper: policy={policy!r} not in {P0_POLICIES}")
        if policy in ("gru32_cal", "gru32_cal_with_vp") and gru is None:
            raise ValueError(f"policy {policy!r} needs the calibrated GRUPresence")
        if not (0.0 < float(jgeom_tau) < 1.0):
            raise ValueError("jgeom_tau must be in (0, 1)")
        if not (0.0 <= float(bayes_tau_min) <= 0.5):
            raise ValueError("bayes_tau_min must be in [0, 0.5] (the tau=0.5 mask must stay admissible)")
        if isinstance(bayes_roi_radius, bool) or int(bayes_roi_radius) != bayes_roi_radius or bayes_roi_radius < 0:
            raise ValueError("bayes_roi_radius must be an int >= 0")
        self.policy, self.stage, self.bayes = policy, stage, bool(bayes)
        self.bayes_tau_min, self.bayes_roi_radius = float(bayes_tau_min), int(bayes_roi_radius)
        self.gru = gru.eval() if gru is not None else None
        self.hyst = Hysteresis2D(tau_off, tau_on, vp_off, vp_on)
        self.jgeom_tau = float(jgeom_tau)
        self.h: torch.Tensor | None = None
        self.reset()

    def reset(self) -> None:
        self.hyst.reset()
        self.h = torch.zeros(1, 1, self.gru.gru.hidden_size) if self.gru is not None else None

    @torch.no_grad()
    def _gru_step(self, feats: dict[str, Any], orig_hw: tuple[int, int]) -> float:
        x = G19.gru_frame_features(feats["occ"], feats["area"], feats["peak"], feats["fgconf"], feats["cadj"],
                                   feats["p_hmm"], feats["q"], orig_hw)
        y, self.h = self.gru.gru(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(1, 1, -1), self.h)
        return float(torch.sigmoid(self.gru.head(y))[0, 0, 0].double())

    def decide(self, feats: dict[str, Any], orig_hw: tuple[int, int]) -> dict[str, Any]:
        """Presence decision for the fused frame-t features (frames <= t only)."""
        p_vp = feats.get("p_vp")
        gru_p = jg = None
        keep = True
        if self.policy in ("gru32_cal", "gru32_cal_with_vp"):
            gru_p = self._gru_step(feats, orig_hw)
            keep = self.hyst.step(gru_p, p_vp)
        if self.policy in ("jgeom", "gru32_cal_with_vp"):
            if p_vp is None:
                raise ValueError(f"policy {self.policy!r} needs the G20-A p_vis_pre cue (feats['p_vp'] is None)")
            jg = math.sqrt(float(feats["occ_p"]) * float(p_vp))
            keep = keep and not (jg < self.jgeom_tau)
        return {"p0_keep": bool(keep), "gru_p": gru_p, "jgeom": jg,
                "gru_h": None if self.h is None else self.h.detach().clone()}

    def step(self, feats: dict[str, Any], logit_S: torch.Tensor, orig_hw: tuple[int, int]) -> dict[str, Any]:
        """P0 decision; kept frames are binarised at Walnut's tau=0.5 (`bayes=False`, default) or with the bounded
        Bayes-J&F refinement: emptiness is decided by P0 ALONE (a frame Walnut's native-res tau=0.5 mask leaves empty
        stays empty, and a non-empty one is never emptied by Bayes: `allow_empty=False`); the threshold is chosen over
        `tau >= bayes_tau_min` on the NATIVE-resolution probabilities (the scored map), using only pixels inside the
        `bayes_roi_radius` dilation of the model-res tau=0.5 mask (upsampled, united with the native tau=0.5 mask), and
        the output is clipped to that ROI (the diffuse background mass can neither flood nor delete)."""
        d = self.decide(feats, orig_hw)
        if not d["p0_keep"]:
            d.update(bayes_tau=None, bayes_k=0, out=G19._empty_packed(orig_hw))
            return d
        lg = logit_S.detach().float()
        if not self.bayes:
            d.update(bayes_tau=0.5, bayes_k=-1, out=pack_native_thresholded(lg, orig_hw, 0.5))
            return d
        lg_nat = _logits_to_native(lg, orig_hw)
        pr_nat = torch.sigmoid(lg_nat)
        base_nat = pr_nat >= 0.5                                     # Walnut's scored tau=0.5 mask (native res)
        if not bool(base_nat.any()):
            d.update(bayes_tau=math.inf, bayes_k=0, out=G19._empty_packed(orig_hw))
            return d
        roi = dilated_roi(torch.sigmoid(lg) >= 0.5, self.bayes_roi_radius)
        roi_nat = roi if tuple(roi.shape) == tuple(orig_hw) else \
            F.interpolate(roi.float()[None, None], size=tuple(orig_hw), mode="nearest")[0, 0] > 0.5
        roi_nat = roi_nat | base_nat                                 # the scored tau=0.5 pixels are always candidates
        # threshold chosen on the NATIVE map that is scored: k >= 1 there is exact (tau=0.5 pixels are admissible)
        b = bayes_jf_threshold(pr_nat, roi=roi_nat, tau_min=self.bayes_tau_min, allow_empty=False)
        if b["empty"]:                                               # unreachable (base_nat in roi, tau_min <= 0.5)
            raise RuntimeError("bounded Bayes-J&F produced no admissible native threshold")
        out = EVS.pack_bool_masks_tensor(((pr_nat >= b["tau"]) & roi_nat)[None])[0]
        d.update(bayes_tau=b["tau"], bayes_k=b["k"], out=out)
        return d


def _logits_to_native(logit_S: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
    lg = logit_S.float()
    if tuple(lg.shape[-2:]) != tuple(orig_hw):
        lg = F.interpolate(lg[None, None], size=tuple(orig_hw), mode="bilinear", align_corners=False)[0, 0]
    return lg


def pack_native_thresholded(logit_S: torch.Tensor, orig_hw: tuple[int, int], tau: float) -> np.ndarray:
    """Walnut native packing (bilinear align_corners=False logits -> native) with `sigmoid >= tau` (tau=+inf: empty)."""
    if not math.isfinite(tau):
        return G19._empty_packed(orig_hw)
    lg = _logits_to_native(logit_S, orig_hw)            # no-op when already native
    return EVS.pack_bool_masks_tensor((torch.sigmoid(lg) >= tau)[None])[0]


# =============================================================================
# 4. TTA: Walnut view set, fused before P0
# =============================================================================

RunView = Callable[[torch.Tensor, torch.Tensor], "tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]"]


def tta_forward(run_view: RunView, frames: torch.Tensor, prompt: torch.Tensor, tta: str, *,
                view_hook: Callable[[str, tuple], tuple] | None = None, collect: list | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Walnut `SlidingWindowStreamingAdapter._forward_windows_tta_batch` view set, order and arithmetic (`(B, T', 3, H, W)`
    frames, `(B, 1, H, W)` prompt; `run_view` -> `(mask_logits (B,T',H,W), occ (B,T'), aux (B,T') | None)`), with
    the third output averaged like `pred_iou` (used for the G20-A `pre_occ_logits`).  `view_hook(name, outs)` may replace
    a view's outputs (adversarial tests); `collect` receives `(name, outs)` per view (in model-res frame coordinates)."""
    if tta not in TTA_MODES:
        raise ValueError(f"tta={tta!r} not in {TTA_MODES}")
    bsz, t_len, _c, h_in, _w = frames.shape

    def run(name: str, fr: torch.Tensor, pm: torch.Tensor, back: Callable[[torch.Tensor], torch.Tensor]) -> tuple:
        ml, ol, aux = run_view(fr, pm)
        outs = (back(ml), ol, aux)
        if view_hook is not None:
            outs = view_hook(name, outs)
        if collect is not None:
            collect.append((name, outs))
        return outs

    ml_acc, ol_acc, aux_acc = run("1x", frames, prompt, lambda m: m)
    n_views, n_aux = 1, 1 if aux_acc is not None else 0
    if tta in ("hflip", "hflip_ms640"):
        ml_f, ol_f, aux_f = run("hflip", frames.flip(-1), prompt.flip(-1), lambda m: m.flip(-1))
        ml_acc = ml_acc + ml_f
        ol_acc = ol_acc + ol_f
        n_views += 1
        if aux_f is not None:
            aux_acc = aux_f if aux_acc is None else (aux_acc + aux_f)
            n_aux += 1
    if tta in ("ms640", "hflip_ms640"):
        sz = 640
        fr640 = F.interpolate(frames.reshape(bsz * t_len, 3, h_in, h_in), size=(sz, sz), mode="bilinear",
                              align_corners=False).reshape(bsz, t_len, 3, sz, sz)
        pm640 = (F.interpolate(prompt, size=(sz, sz), mode="nearest") > 0.5).to(dtype=torch.float32)

        def back640(m: torch.Tensor, flip: bool = False) -> torch.Tensor:
            m = m.flip(-1) if flip else m
            return F.interpolate(m.reshape(bsz * t_len, 1, sz, sz), size=(h_in, h_in), mode="bilinear",
                                 align_corners=False).reshape(bsz, t_len, h_in, h_in)

        ml_6, ol_6, aux_6 = run("ms640", fr640, pm640, back640)
        ml_acc = ml_acc + ml_6
        ol_acc = ol_acc + ol_6
        n_views += 1
        if aux_6 is not None:
            aux_acc = aux_6 if aux_acc is None else (aux_acc + aux_6)
            n_aux += 1
        if tta == "hflip_ms640":
            ml_6f, ol_6f, aux_6f = run("ms640_hflip", fr640.flip(-1), pm640.flip(-1), lambda m: back640(m, True))
            ml_acc = ml_acc + ml_6f
            ol_acc = ol_acc + ol_6f
            n_views += 1
            if aux_6f is not None:
                aux_acc = aux_6f if aux_acc is None else (aux_acc + aux_6f)
                n_aux += 1
    ml_avg = ml_acc * (1.0 / float(n_views))
    ol_avg = ol_acc * (1.0 / float(n_views))
    aux_avg = (aux_acc * (1.0 / float(n_aux))) if (aux_acc is not None and n_aux > 0) else None
    return ml_avg, ol_avg, aux_avg


class TTAWindowModel:
    """G19-A window-model interface over a generic `run_view` (CPU tests / dummy): frames u8 [3,S,S] list -> fused
    `(logit [S,S], occ float)`; `last_pre_occ()` is the fused aux (pre_occ) of the last frame; `last_views` the views."""

    def __init__(self, run_view: RunView, S: int, tta: str = "none", *, norm: str = "minus1_1",
                 view_hook: Callable[[str, tuple], tuple] | None = None) -> None:
        self.run_view, self.S, self.tta, self.norm, self.view_hook = run_view, int(S), tta, norm, view_hook
        self._pre: float | None = None
        self.last_views: list = []

    def __call__(self, frames_u8: Sequence[torch.Tensor], prompt_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        x = torch.stack([f.float() for f in frames_u8])[None]
        x = x.div(127.5).sub(1.0) if self.norm == "minus1_1" else x.div(255.0)
        pm = prompt_mask.float()[None, None]
        self.last_views = []
        ml, ol, aux = tta_forward(self.run_view, x, pm, self.tta, view_hook=self.view_hook, collect=self.last_views)
        self._pre = None if aux is None else float(aux[0, -1])
        return ml[0, -1].float(), float(ol[0, -1])

    def last_pre_occ(self) -> float | None:
        return self._pre


class H4K4TTAWindowModel(TTAWindowModel):
    """Real 400M H4-K4 (`G19.H4K4WindowModel`: fast stack, eval, `inference_mode`, bf16 autocast, rgb minus1_1) with
    the Walnut TTA view set; the G20-A head (if installed on `base.model`) is fused like `pred_iou`."""

    def __init__(self, base: G19.H4K4WindowModel, tta: str = "none", *,
                 view_hook: Callable[[str, tuple], tuple] | None = None) -> None:
        self.base = base
        super().__init__(self._run_view, base.S, tta, view_hook=view_hook)

    @torch.inference_mode()
    def _run_view(self, x: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.base.model(x, pm)
        pre = out.get("pre_occ_logits")
        return (out["mask_logits"][:, :, 0].float(), out["occ_logits"][:, :, 0].float(),
                None if pre is None else pre[:, :, 0].float())

    @torch.inference_mode()
    def __call__(self, frames_u8: Sequence[torch.Tensor], prompt_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        b = self.base
        assert len(frames_u8) == b.W, (len(frames_u8), b.W)    # a short window would leave stale b.x slots
        for i, f in enumerate(frames_u8):                       # same staging as G19.H4K4WindowModel
            b.x[0, i].copy_(f.to(b.dev, non_blocking=True).float().div_(127.5).sub_(1.0))
        b.pm[0, 0].copy_(prompt_mask.to(b.dev).float())
        self.last_views = []
        ml, ol, aux = tta_forward(self.run_view, b.x, b.pm, self.tta, view_hook=self.view_hook, collect=self.last_views)
        self._pre = None if aux is None else float(aux[0, -1])
        return ml[0, -1].float(), float(ol[0, -1])


class PreFusionGateReference:
    """Counterfactual FORBIDDEN pre-fusion gate (adversarial test only): the P0 rule is applied to EVERY view separately
    and any view's veto empties the frame (the OOD 1.25x / ms640 crop veto that post-fusion gating removes)."""

    def __init__(self, rule: Callable[[float, float | None], bool]) -> None:
        self.rule = rule

    def keep(self, views: Sequence[tuple[str, tuple]]) -> tuple[bool, list[str]]:
        vetoes = []
        for name, (_ml, ol, aux) in views:
            occ_p = _sigmoid(float(ol[0, -1]))
            p_v = None if aux is None else _sigmoid(float(aux[0, -1]))
            if not self.rule(occ_p, p_v):
                vetoes.append(name)
        return not vetoes, vetoes


def jgeom_keep(occ_p: float, p_vp: float | None, tau: float = JGEOM_TAU) -> bool:
    if p_vp is None:
        raise ValueError("jgeom needs p_vp")
    return not (math.sqrt(float(occ_p) * float(p_vp)) < tau)


# =============================================================================
# 5. Gates: causal leak, long-occlusion anchor retention, VRAM drift, latency
# =============================================================================


def long_occlusion_episode(idx: int = 3, *, T: int = 200, gap: tuple[int, int] = (60, 140), S: int = 512,
                           n_rec: int = 24) -> G19.Episode:
    """G19-A analytic scene (`occlusion` regime, no distractor / exit) with ONE full occlusion `gap = [a, b)` (default
    80 frames): an occluder bar covers the whole object for every frame of the gap, nothing else occludes it."""
    rec = idx % n_rec
    sc = G19.make_scene(idx, rec, T, "occlusion")
    occ = np.zeros((T, 2))
    occ[:, 0] = 2.0
    w = 2.4 * max(sc.radius) + 0.04
    for t in range(gap[0], min(T, gap[1])):
        cx = sc.path[t, 1]
        occ[t] = [cx - w / 2, cx + w / 2]
    sc = dataclasses.replace(sc, occ=occ)
    _, pm = G19.render(sc, 0, S=S, with_rgb=False)
    cache: dict[int, torch.Tensor] = {}

    def frame(t: int, roi=(0.0, 0.0, 1.0, 1.0)) -> torch.Tensor:
        if roi == (0.0, 0.0, 1.0, 1.0):
            if t not in cache:
                if len(cache) > 260:
                    cache.clear()
                cache[t] = G19.render(sc, t, S=S)[0]
            return cache[t]
        return G19.render(sc, t, roi, S=S)[0]

    def gt(t: int) -> np.ndarray:
        return G19.render(sc, t, S=S, with_rgb=False)[1].numpy()

    key = f"longocc{idx:03d}_{gap[0]}_{gap[1]}"
    return G19.Episode(key, f"rec{rec:02d}", "synthetic", "long_occlusion", T, S, (S, S), 24.0, pm, frame, gt,
                       estimated_work=T, video_id=key)


_LEAK_KEYS = ("occ", "area", "peak", "fgconf", "cadj", "p_hmm", "q", "p_vp", "visible", "bank", "bank_vis", "bank_occ",
              "p0_keep", "gru_p", "jgeom", "bayes_tau", "bayes_k")


def _rec_equal(a: dict[str, Any], b: dict[str, Any], n: int | None = None) -> dict[str, bool]:
    sl = slice(0, n)
    same = {k: a[k][sl] == b[k][sl] for k in _LEAK_KEYS if k in a}
    same["mask"] = all(np.array_equal(x, y) for x, y in zip(a["mask"][sl], b["mask"][sl]))
    if "out" in a:
        same["out"] = all(np.array_equal(x, y) for x, y in zip(a["out"][sl], b["out"][sl]))
        same["gru_h"] = all((x is None and y is None) or (x is not None and y is not None and torch.equal(x, y))
                            for x, y in zip(a["gru_h"][sl], b["gru_h"][sl]))
    return same


def split_bank_leak_check(model: Any, ep: G19.Episode, t: int, cfg: SplitBankCfg, *,
                          make_post: Callable[[], PostFusionP0BayesWrapper | None] = lambda: None,
                          pre_occ: Callable[[], float | None] | None = None,
                          vis_fn: Callable[[dict[str, Any]], bool] | None = None) -> dict[str, Any]:
    """Records of frames 1..t (features, classification, Split-Bank state, P0 decision, GRU state, Bayes threshold, raw
    and post-fusion packed masks) are bit-identical when frames > t are wild noise; outputs differ after t; and the
    rollout with a live `GTAccess` equals the rollout without one (0 GT reads)."""
    a = run_split_bank_episode(model, ep, cfg, post=make_post(), pre_occ=pre_occ, vis_fn=vis_fn)
    b = run_split_bank_episode(model, G19.PerturbedEpisode(ep, t).as_episode(), cfg, post=make_post(), pre_occ=pre_occ,
                               vis_fn=vis_fn)
    n = t
    same = _rec_equal(a, b, n)
    after = {"mask": any(not np.array_equal(x, y) for x, y in zip(a["mask"][n:], b["mask"][n:])),
             "occ": a["occ"][n:] != b["occ"][n:]}
    if "out" in a:
        after["out"] = any(not np.array_equal(x, y) for x, y in zip(a["out"][n:], b["out"][n:]))
        after["gru_h"] = any(not (x is None and y is None) and (x is None or y is None or not torch.equal(x, y))
                             for x, y in zip(a["gru_h"][n:], b["gru_h"][n:]))
    differs = any(after.values())                       # the noise after t demonstrably reaches the model / gate
    ga = G19.GTAccess(ep)
    c = run_split_bank_episode(model, ep, cfg, post=make_post(), gt_access=ga, pre_occ=pre_occ, vis_fn=vis_fn)
    iso = _rec_equal(a, c)
    bad_bank = [i for i, bk in enumerate(a["bank"], start=1)
                if not (bk == sorted(set(bk)) and all(0 < s < i for s in bk) and len(bk) <= cfg.W - 2)]
    vis_rate = float(np.mean(a["visible"][:n])) if n else None
    return {"t": t, "T": ep.T, "fields": same, "bit_identical_upto_t": all(same.values()), "differs_after_t": differs,
            "differs_after_t_fields": after,
            "gtaccess_identical": all(iso.values()), "gt_reads": len(ga.reads), "bank_invariant_violations": len(bad_bank),
            "max_bank": max(len(x) for x in a["bank"]), "visible_rate_upto_t": vis_rate,
            "keep_rate_upto_t": float(np.mean(a["p0_keep"][:n])) if "p0_keep" in a and n else None,
            "pass": bool(all(same.values()) and differs and all(iso.values()) and len(ga.reads) == 0 and not bad_bank)}


def anchor_retention(ep: G19.Episode, banks: Sequence[Sequence[int]], gap: tuple[int, int], k_recent: int) -> dict[str, Any]:
    """Post-hoc bank audit (GT read here ONLY for scoring, never by a policy): per frame t (rec index t-1), slots that are
    clean GT-visible pre-occlusion anchors (`s < gap[0]`), in-gap (object hidden) slots, and the staleness
    `t - max(bank)` (recent occluder context present iff staleness <= k_recent)."""
    vis = {s: bool(np.count_nonzero(ep._gt(s))) for s in range(ep.T)}
    rows = []
    for t in range(1, ep.T):
        bk = banks[t - 1]
        rows.append({"t": t, "clean_pre": sum(1 for s in bk if s < gap[0] and vis[s]),
                     "in_gap": sum(1 for s in bk if gap[0] <= s < gap[1]),
                     "stale": (t - max(bk)) if bk else t})
    in_gap = [r for r in rows if gap[0] < r["t"] <= gap[1]]
    reapp = [r for r in rows if gap[1] <= r["t"] < gap[1] + 8]
    return {"min_clean_pre_during_gap": min(r["clean_pre"] for r in in_gap),
            "clean_pre_at_first_reappearance": reapp[0]["clean_pre"],
            "clean_pre_at_reappearance": [r["clean_pre"] for r in reapp],
            "max_in_gap_slots_at_reappearance": max(r["in_gap"] for r in reapp),
            "max_staleness_during_gap": max(r["stale"] for r in in_gap),
            "recent_context_all_gap_frames": all(r["stale"] <= k_recent for r in in_gap),
            "clean_pre_trace_every10": [r["clean_pre"] for r in rows[::10]]}


def vram_drift(model: Any, ep: G19.Episode, cfg: SplitBankCfg, dev: torch.device, *, post: Any = None,
               pre_occ: Any = None, vis_fn: Any = None, warm: int = 24) -> dict[str, Any]:
    mem: list[tuple[int, int, int]] = []
    run_split_bank_episode(model, ep, cfg, post=post, pre_occ=pre_occ, vis_fn=vis_fn)
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    rec = run_split_bank_episode(model, ep, cfg, post=post, pre_occ=pre_occ, vis_fn=vis_fn, on_frame=lambda t: mem.append(
        (t, torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev))))
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    st = [m for m in mem if m[0] >= warm]
    if not st:
        raise ValueError(f"vram_drift: episode of {ep.T} frames has no frame after warm={warm}")
    al, rs = [m[1] for m in st], [m[2] for m in st]
    mb = max(len(b) for b in rec["bank"])
    extra = {}
    if "out" in rec:                                    # Bayes never changes a kept frame's emptiness vs tau=0.5
        extra["out_nonempty_where_tau05_empty"] = int(sum(1 for m, o in zip(rec["mask"], rec["out"])
                                                          if not np.any(m) and np.any(o)))
        kept = [(m, o) for m, o, keep in zip(rec["mask"], rec["out"], rec["p0_keep"]) if keep]
        extra["kept_frames_emptied_vs_tau05"] = int(sum(1 for m, o in kept if np.any(m) and not np.any(o)))
        ratios = [int(np.unpackbits(o).sum()) / int(np.unpackbits(m).sum()) for m, o in kept if np.any(m)]
        extra["kept_out_area_over_tau05_area"] = {"median": float(np.median(ratios)) if ratios else None,
                                                  "min": float(min(ratios)) if ratios else None,
                                                  "max": float(max(ratios)) if ratios else None}
    return {"frames": ep.T, "alloc_drift_bytes": max(al) - min(al), "reserved_drift_bytes": max(rs) - min(rs),
            "alloc_bytes": al[-1], "reserved_bytes": rs[-1], "ms_per_frame": round(wall * 1e3 / (ep.T - 1), 2),
            "max_bank": mb, "visible_rate": float(np.mean(rec["visible"])),
            "keep_rate": float(np.mean(rec["p0_keep"])) if "p0_keep" in rec else None, **extra,
            "pass": bool(max(al) - min(al) == 0 and max(rs) - min(rs) == 0 and mb <= cfg.W - 2
                         and extra.get("out_nonempty_where_tau05_empty", 0) == 0
                         and extra.get("kept_frames_emptied_vs_tau05", 0) == 0)}


def load_p0cal_gru(path: str) -> tuple[G19.GRUPresence, dict[str, Any]]:
    """G21-A1 `--save-gru-dir` checkpoint -> (GRUPresence, {tau_off, tau_on, tau_1d, fold, sha256})."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = G19.GRUPresence()
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, {"tau_off": float(ck["tau_off"]), "tau_on": float(ck["tau_on"]), "tau_1d": float(ck["tau_1d"]),
               "fold": int(ck["fold"]), "gru_state_sha256": G19.gru_state_sha(m), "path": path}


__all__ = ["SplitBankCfg", "SplitBank", "run_split_bank_episode", "prompt_colour_cue", "bayes_jf_threshold",
           "bayes_jf_threshold_reference", "Hysteresis2D", "PostFusionP0BayesWrapper", "pack_native_thresholded",
           "tta_forward", "TTAWindowModel", "H4K4TTAWindowModel", "PreFusionGateReference", "jgeom_keep",
           "long_occlusion_episode", "split_bank_leak_check", "anchor_retention", "vram_drift", "load_p0cal_gru",
           "STAGES", "P0_POLICIES", "TTA_MODES", "JGEOM_TAU", "files_sha256"]
