#!/usr/bin/env python3
"""Task G19-A: Phase-6 counterfactual oracle action-menu probe + 96-episode recording-disjoint calibration harness.

Counterfactual headroom decomposition of the three Phase-6 action menus on 60-200 frame episodes, run strictly
causally on the Walnut 400M H4-K4 (`walnut_fast_stack_v1`, G18-C `inference_mode` cache guards) and scored with
Walnut's own `eval_vos_streaming` code (`_score_mask_track` / `_aggregate_track_group`: exact J, F, J&F, reapp_J,
reapp_J@5, absent_FP, flicker, flicker_gt; `select_memory_indices`, `OnlineHMMv3bState`, `compute_frame_quality`,
`compute_causal_pair_corr`, `partition_tasks_lpt`, `rgb_norm=minus1_1`):

  P0  presence / empty-frame gate (post-hoc on the base rollout, same predictions):
        fixed_occ_gate (sigmoid(occ) < occ_gate_thresh -> empty) | hmm_v3b (`OnlineHMMv3bState`) |
        gru32 (strictly causal 32-unit GRU presence head, O(1) state, cross-fitted on recording-disjoint folds) |
        oracle_presence (GT presence; `is_oracle=True`)
  P1  bounded causal memory write / eviction (bank of <= W-2 past frames + pinned prompt + current = W = 16):
        spread (every frame written, `select_memory_indices(policy="spread")` eviction) |
        gated (write only if sigmoid(occ) >= tau_occ AND q_score >= tau_q) |
        oracle_vis (write only GT-visible frames; `is_oracle=True`)
  P2  native-HD ROI zoom + alternate-bank backtrack (extra passes on triggered frames, prediction-only):
        one_pass | causal trigger (tiny predicted object, or re-appearance after a causal absence) -> ROI pass around
        the last confident box using the pre-absence (alternate) memory bank | oracle_trigger (GT tiny / GT re-appear;
        `is_oracle=True`)

Zero leak: every non-oracle decision at frame t reads frames <= t only; GT is reachable exclusively through a
`GTAccess` object that records every read (non-oracle policies never receive one; oracle policies trip the detector,
the negative control).  Episodes: a deterministic 96-episode multi-regime synthetic benchmark (occlusion,
exit/re-entry, tiny object, distractor, camera jump, mixed; 24 recordings x 4 episodes; analytic renderer so ROI zoom
re-renders the native-HD window) or the real Walnut eval sets (`--data-root/--datasets`, `discover_val_videos`).
Sharding: `partition_tasks_lpt`; `--merge-shards` merges per-episode NPZ outputs, cross-fits the GRU on
recording-disjoint folds, scores every policy and computes B=2000 paired recording-cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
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

import eval_vos_streaming as EVS  # noqa: E402  (Walnut eval code, read-only import)

TOUCHED = ("g19_counterfactual_oracle_probe.py", "test_g19_counterfactual_oracle_probe.py")
REGIMES = ("occlusion", "reappear", "tiny", "distractor", "camera_jump", "mixed")


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


# =============================================================================
# 1. Episodes: deterministic analytic synthetic scenes (+ real Walnut eval videos)
# =============================================================================


@dataclasses.dataclass
class SceneParams:
    regime: str
    T: int
    bg_freq: np.ndarray            # [6, 2]
    bg_phase: np.ndarray           # [6, 3]
    bg_amp: np.ndarray             # [6, 3]
    obj_col: np.ndarray            # [3]
    obj_tex_freq: np.ndarray       # [2]
    radius: tuple[float, float]
    path: np.ndarray               # [T, 2] object centre (frame coords, may leave [0, 1])
    dis_path: np.ndarray | None    # [T, 2] distractor centre
    dis_col: np.ndarray
    occ: np.ndarray                # [T, 2] occluder bar [x0, x1] (empty if x0 >= x1)
    cam: np.ndarray                # [T, 2] camera offset (world = frame + cam)


def make_scene(key: int, recording: int, T: int, regime: str) -> SceneParams:
    """Recording-level appearance (background / object colour / texture) + episode-level motion & events."""
    gr = np.random.Generator(np.random.PCG64(1_000_003 * (recording + 1)))
    ge = np.random.Generator(np.random.PCG64(7_000_001 * (key + 1) + 13))
    bg_freq = gr.uniform(1.0, 9.0, (6, 2))
    bg_phase = gr.uniform(0, 2 * np.pi, (6, 3))
    bg_amp = gr.uniform(0.05, 0.16, (6, 3))
    obj_col = gr.uniform(0.15, 0.95, 3)
    obj_tex = gr.uniform(10.0, 30.0, 2)
    tiny = regime in ("tiny", "mixed") and (regime == "tiny" or ge.random() < 0.5)
    r = (float(ge.uniform(0.018, 0.03)), float(ge.uniform(0.018, 0.03))) if tiny else \
        (float(ge.uniform(0.06, 0.12)), float(ge.uniform(0.06, 0.12)))
    p = ge.uniform(0.3, 0.7, 2)
    v = ge.uniform(-0.008, 0.008, 2)
    path = np.zeros((T, 2))
    for t in range(T):
        v = 0.97 * v + ge.normal(0, 0.0015, 2)
        p = p + v
        for d in range(2):
            lo, hi = r[d] + 0.02, 1.0 - r[d] - 0.02
            if regime != "reappear" and (p[d] < lo or p[d] > hi):
                v[d] = -v[d]
                p[d] = min(max(p[d], lo), hi)
        path[t] = p
    if regime in ("reappear", "mixed"):                 # exit the frame then come back
        t0 = int(ge.integers(T // 4, T // 2))
        dur = int(ge.integers(max(6, T // 10), max(8, T // 4)))
        for t in range(t0, min(T, t0 + dur)):
            path[t, 1] = 1.25                           # fully outside
    occ = np.zeros((T, 2))
    occ[:, 0] = 2.0                                      # empty bar by default
    if regime in ("occlusion", "mixed", "distractor"):
        t0 = int(ge.integers(T // 5, T // 2))
        dur = int(ge.integers(max(5, T // 12), max(8, T // 5)))
        w = 2.4 * max(r) + 0.04
        for t in range(t0, min(T, t0 + dur)):
            cx = path[t, 1]
            occ[t] = [cx - w / 2, cx + w / 2]
    dis_path = None
    if regime in ("distractor", "mixed"):
        dis_path = path + ge.uniform(-0.25, 0.25, 2)[None] + np.cumsum(ge.normal(0, 0.004, (T, 2)), 0)
    cam = np.zeros((T, 2))
    if regime in ("camera_jump", "mixed"):
        tj = int(ge.integers(T // 3, 2 * T // 3))
        jump = ge.uniform(-0.25, 0.25, 2)
        cam[tj:] += jump
        path[tj:] -= jump * 0.5                         # the object moves in frame coords too
    path[0] = np.clip(path[0], 0.25, 0.75)              # prompt frame shows the whole object
    occ[0] = [2.0, 0.0]
    dis_col = np.clip(obj_col + ge.uniform(-0.12, 0.12, 3), 0, 1)
    return SceneParams(regime, T, bg_freq, bg_phase, bg_amp, obj_col, obj_tex, r, path, dis_path, dis_col, occ, cam)


def render(sc: SceneParams, t: int, roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0), S: int = 512,
           with_rgb: bool = True) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Frame `t` rendered over the normalized window `roi=(y0, x0, y1, x1)` at `S x S` -> (uint8 [3,S,S], bool GT [S,S])."""
    y0, x0, y1, x1 = roi
    ys = torch.linspace(0, 1, S + 1, dtype=torch.float64)[:-1] + 0.5 / S
    yy = (y0 + (y1 - y0) * ys).view(S, 1).expand(S, S)
    xx = (x0 + (x1 - x0) * ys).view(1, S).expand(S, S)
    cy, cx = float(sc.path[t, 0]), float(sc.path[t, 1])
    ry, rx = sc.radius
    obj = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
    ox0, ox1 = float(sc.occ[t, 0]), float(sc.occ[t, 1])
    occluder = (xx >= ox0) & (xx < ox1)
    inframe = (yy >= 0) & (yy < 1) & (xx >= 0) & (xx < 1)
    gt = obj & ~occluder & inframe
    if not with_rgb:
        return None, gt
    wy, wx = yy + float(sc.cam[t, 0]), xx + float(sc.cam[t, 1])
    img = torch.full((3, S, S), 0.45, dtype=torch.float64)
    for k in range(sc.bg_freq.shape[0]):
        arg = 2 * math.pi * (float(sc.bg_freq[k, 0]) * wy + float(sc.bg_freq[k, 1]) * wx)
        for c in range(3):
            img[c] += float(sc.bg_amp[k, c]) * torch.sin(arg + float(sc.bg_phase[k, c]))
    tex = 0.5 + 0.5 * torch.sin(2 * math.pi * (float(sc.obj_tex_freq[0]) * (yy - cy) + float(sc.obj_tex_freq[1]) * (xx - cx)))
    if sc.dis_path is not None:
        dy, dx = float(sc.dis_path[t, 0]), float(sc.dis_path[t, 1])
        dis = ((yy - dy) / ry) ** 2 + ((xx - dx) / rx) ** 2 <= 1.0
        for c in range(3):
            img[c] = torch.where(dis, 0.6 * float(sc.dis_col[c]) + 0.4 * tex, img[c])
    for c in range(3):
        img[c] = torch.where(obj, 0.6 * float(sc.obj_col[c]) + 0.4 * tex, img[c])
        img[c] = torch.where(occluder, torch.full_like(img[c], 0.1), img[c])
        img[c] = torch.where(inframe, img[c], torch.zeros_like(img[c]))
    return (img.clamp(0, 1) * 255.0).round().to(torch.uint8), gt


@dataclasses.dataclass
class Episode:
    """One object track.  `frame(t, roi)` -> uint8 [3,S,S] model-res RGB (ROI re-rendered / cropped from native-HD);
    `gt_full(t)` is ONLY reachable through `GTAccess` (oracles) and the scorer."""
    key: str
    recording_id: str
    dataset: str
    regime: str
    T: int
    S: int
    orig_hw: tuple[int, int]
    fps: float
    prompt_mask: torch.Tensor                       # bool [S, S] (frame 0)
    frame: Callable[[int, tuple[float, float, float, float]], torch.Tensor]
    _gt: Callable[[int], np.ndarray]                # native-res bool GT (scorer / GTAccess only)
    estimated_work: int = 0
    video_id: str = ""
    scored: tuple[int, ...] | None = None           # relative annotated / scored frames (None: every frame 1..T-1)

    def scored_frames(self) -> list[int]:
        return list(self.scored) if self.scored is not None else list(range(1, self.T))

    def annotated(self, t: int) -> bool:
        return self.scored is None or int(t) in set(self.scored)


def synthetic_episode(idx: int, S: int = 512, n_rec: int = 24, t_min: int = 60, t_max: int = 200,
                      T_override: int | None = None) -> Episode:
    rec = idx % n_rec
    regime = REGIMES[(idx // n_rec + rec) % len(REGIMES)]
    g = np.random.Generator(np.random.PCG64(99_991 * (idx + 1)))
    T = int(T_override) if T_override is not None else int(g.integers(t_min, t_max + 1))
    sc = make_scene(idx, rec, T, regime)
    _, pm = render(sc, 0, S=S, with_rgb=False)
    cache: dict[int, torch.Tensor] = {}

    def frame(t: int, roi=(0.0, 0.0, 1.0, 1.0)) -> torch.Tensor:
        if roi == (0.0, 0.0, 1.0, 1.0):
            if t not in cache:
                if len(cache) > 260:
                    cache.clear()
                cache[t] = render(sc, t, S=S)[0]
            return cache[t]
        return render(sc, t, roi, S=S)[0]

    def gt(t: int) -> np.ndarray:
        return render(sc, t, S=S, with_rgb=False)[1].numpy()

    key = f"syn{idx:03d}"
    return Episode(key, f"rec{rec:02d}", "synthetic", regime, T, S, (S, S), 24.0, pm, frame, gt,
                   estimated_work=T, video_id=key)


def synthetic_benchmark(n: int = 96, **kw: Any) -> list[Episode]:
    return [synthetic_episode(i, **kw) for i in range(n)]


def real_episodes(data_root: str, datasets: Sequence[str], S: int = 512, max_frames: int = 200,
                  val_manifest: str = "", val_blocklist: str = "") -> list[Episode]:
    """Real Walnut eval tracks (one Episode per object), firewall-verified by `discover_val_videos` (SHA-256 checked
    `val_videos.json` / `val_blocklist.json`; defaults = Walnut's repo paths); frames <= `max_frames`."""
    kw: dict[str, Any] = {}
    if val_manifest:
        kw["val_manifest_path"] = Path(val_manifest)
    if val_blocklist:
        kw["val_blocklist_path"] = Path(val_blocklist)
    tasks, _fw = EVS.discover_val_videos(list(datasets), data_root=Path(data_root), **kw)
    eps: list[Episode] = []
    for task in tasks:
        inp, gtl = task.build_inputs()
        for obj in inp.objects:
            p = int(obj.prompt_frame_idx)
            fidx = [i for i in range(len(inp.frame_paths)) if i >= p][:max_frames]
            if len(fidx) < 2:
                continue
            H, W = inp.orig_hw
            paths = [inp.frame_paths[i] for i in fidx]
            native_cache: dict[int, np.ndarray] = {}

            def native(t: int, paths=paths, native_cache=native_cache) -> np.ndarray:
                if t not in native_cache:
                    if len(native_cache) > 32:
                        native_cache.clear()
                    native_cache[t] = EVS.load_rgb_image_u8(paths[t])
                return native_cache[t]

            def frame(t: int, roi=(0.0, 0.0, 1.0, 1.0), native=native, H=H, W=W) -> torch.Tensor:
                img = native(t)
                y0, x0, y1, x1 = roi
                a, b = max(0, int(round(y0 * H))), min(H, max(int(round(y1 * H)), int(round(y0 * H)) + 2))
                c, d = max(0, int(round(x0 * W))), min(W, max(int(round(x1 * W)), int(round(x0 * W)) + 2))
                return EVS.resize_rgb_u8_to_square(np.ascontiguousarray(img[a:b, c:d]), S)

            def gt(t: int, gtl=gtl, fidx=fidx, oid=int(obj.object_id)) -> np.ndarray:
                return gtl.load_frame_gt(fidx[t], oid)

            pm = EVS.resize_mask_bool_to_square(obj.prompt_mask, S)
            key = f"{task.dataset}/{task.video_id}/o{obj.object_id}"
            ev = set(int(i) for i in inp.eval_frame_indices)
            scored = tuple(t for t, i in enumerate(fidx) if t > 0 and i in ev)     # Walnut: i in eval set and i > p
            eps.append(Episode(key, task.recording_key, task.dataset, "real", len(fidx), S, (H, W), float(inp.fps),
                               pm.bool(), frame, gt, estimated_work=len(fidx), video_id=f"{task.video_id}/o{obj.object_id}",
                               scored=scored))
    return eps


class GTAccess:
    """The ONLY route to ground truth during inference (oracle policies).  Records every read `(policy, t)`."""

    def __init__(self, ep: Episode) -> None:
        self._ep = ep
        self.reads: list[tuple[str, int]] = []
        self._cache: dict[int, np.ndarray] = {}

    def gt(self, policy: str, t: int) -> np.ndarray | None:
        """GT mask of frame t, or None if t is not annotated (unknown -- oracles fall back to the causal decision)."""
        self.reads.append((policy, int(t)))
        if not self._ep.annotated(t):
            return None
        if t not in self._cache:
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[t] = self._ep._gt(t)
        return self._cache[t]


def recording_folds(episodes: Sequence[Episode], k: int = 2) -> dict[str, int]:
    """Recording-disjoint folds: every recording (all of its episodes) lands in exactly one fold (sha-ordered)."""
    recs = sorted({e.recording_id for e in episodes}, key=lambda r: hashlib.sha256(r.encode()).hexdigest())
    return {r: i % k for i, r in enumerate(recs)}


# =============================================================================
# 2. Window model: real 400M H4-K4 (or a deterministic CPU dummy for tests)
# =============================================================================


class H4K4WindowModel:
    """`walnut_fast_stack_v1` 400M H4-K4 with a fixed W-frame window, eval + `inference_mode`, rgb minus1_1."""

    def __init__(self, dev: torch.device, W: int = 16, S: int = 512, compile_: bool = False, checkpoint: str = "") -> None:
        from gb300_speedup_lab.walnut_h4k4_lab import g15_phase8_400m_e2e_verify as G15
        from gb300_speedup_lab.walnut_h4k4_lab.g18_inference_mode_cache_fixes import install_g18_inference_mode_cache_guards

        self.G15 = G15
        self.dev, self.W, self.S = dev, int(W), int(S)
        self._gm = G15.walnut_gmoe_semantics()
        self._gm.__enter__()
        cfg = G15.E2EConfig(img=S, native=S, B=1, T=W, window=W, fast_stack=True, compile=bool(compile_))
        built = G15.build_model(cfg, dev)
        if checkpoint:
            sd = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            sd = sd.get("ema_state_dict") or sd.get("model_state_dict") or sd.get("model") or sd
            missing, unexpected = built.model.load_state_dict(sd, strict=False)
            self.ckpt_report = {"missing": len(missing), "unexpected": len(unexpected)}
        else:
            self.ckpt_report = {"random_init_seed": 0}
        self.model, self.stack = built.model, built.stack
        self.model.eval()
        from gb300_speedup_lab.walnut_h4k4_lab import g11_phase8_causal_recovery_mfbank_carry as P8

        carry = P8.get_mfbank_mask_carry(self.model)
        if carry is not None:                                 # Phase-8 carry inactive (stock H4-K4 streaming)
            P8.unpatch_walnut_h4k4_mfbank_mask_carry(self.model)
        self.g18 = install_g18_inference_mode_cache_guards()
        self.x = torch.zeros(1, self.W, 3, S, S, device=dev)
        self.pm = torch.zeros(1, 1, S, S, device=dev)
        self.info = dict(built.info)

    @torch.inference_mode()
    def __call__(self, frames_u8: Sequence[torch.Tensor], prompt_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        assert len(frames_u8) == self.W
        for i, f in enumerate(frames_u8):
            self.x[0, i].copy_(f.to(self.dev, non_blocking=True).float().div_(127.5).sub_(1.0))
        self.pm[0, 0].copy_(prompt_mask.to(self.dev).float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(self.x, self.pm)
        return out["mask_logits"][0, -1, 0].float(), float(out["occ_logits"][0, -1, 0].float())

    def close(self) -> None:
        if self.stack is not None:
            self.stack.uninstall()
        self._gm.__exit__(None, None, None)


class DummyWindowModel:
    """Deterministic CPU stand-in with the same interface: colour-similarity to the prompt object, averaged over the
    window (bidirectional inside the window like the real trunk).  Used by the CPU tests only."""

    def __init__(self, W: int = 16, S: int = 64) -> None:
        self.W, self.S, self.dev = int(W), int(S), torch.device("cpu")

    def __call__(self, frames_u8: Sequence[torch.Tensor], prompt_mask: torch.Tensor) -> tuple[torch.Tensor, float]:
        x = torch.stack([f.float() / 255.0 for f in frames_u8])          # [W, 3, S, S]
        pm = prompt_mask.float()
        col = (x[0] * pm).flatten(1).sum(1) / pm.sum().clamp_min(1.0)    # prompt object colour
        d = (x - col.view(1, 3, 1, 1)).abs().mean(1)                     # [W, S, S]
        logit = 4.0 - 40.0 * (0.7 * d[-1] + 0.3 * d.mean(0))
        occ = float(logit.amax().clamp(-10, 10)) - 1.0
        return logit, occ


# =============================================================================
# 3. Strictly causal streaming engine (bounded memory bank + P2 ROI passes)
# =============================================================================


@dataclasses.dataclass
class MemSlot:
    t: int
    frame_u8: torch.Tensor
    q_score: float
    occ_prob: float
    pred_area: int


def _bank_select(bank: list[MemSlot], cap: int) -> list[MemSlot]:
    """Bounded eviction with Walnut's `select_memory_indices(policy="spread")` over the bank candidates."""
    if len(bank) <= cap:
        return bank
    hist = [EVS.PastFrameRecord(frame_idx=s.t, fed_pos=s.t, frame_u8=s.frame_u8, q_score=s.q_score,
                                occ_prob=s.occ_prob, pred_area_in=s.pred_area) for s in bank]
    keep = EVS.select_memory_indices(hist, max_mem=cap, policy="spread")
    return [bank[i] for i in keep]


def _window(prompt_u8: torch.Tensor, bank: Sequence[MemSlot], cur_u8: torch.Tensor, W: int) -> list[torch.Tensor]:
    seq = [prompt_u8] + [s.frame_u8 for s in bank] + [cur_u8]
    while len(seq) < W:                                 # fixed shape: pad by repeating the oldest entry
        seq.insert(1, seq[1] if len(seq) > 2 else prompt_u8)
    return seq[-W:] if len(seq) > W else seq


def _bbox(mask: torch.Tensor) -> tuple[float, float, float, float] | None:
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if ys.numel() == 0:
        return None
    S = mask.shape[-1]
    return (float(ys.min()) / S, float(xs.min()) / S, float(ys.max() + 1) / S, float(xs.max() + 1) / S)


def _roi_around(box: tuple[float, float, float, float], scale: float = 3.0, min_side: float = 0.25) -> tuple[float, float, float, float]:
    cy, cx = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    side = max(min_side, scale * max(box[2] - box[0], box[3] - box[1]))
    side = min(1.0, side)
    y0 = min(max(0.0, cy - side / 2), 1.0 - side)
    x0 = min(max(0.0, cx - side / 2), 1.0 - side)
    return (round(y0, 6), round(x0, 6), round(y0 + side, 6), round(x0 + side, 6))


@dataclasses.dataclass
class PolicyCfg:
    mem: str = "spread"              # spread | gated | oracle_vis
    W: int = 16
    tau_occ: float = 0.5             # P1 gated write thresholds (pre-registered, not tuned on eval data)
    tau_q: float = 0.25
    tiny_frac: float = 0.002         # P2: predicted area < tiny_frac * S^2 -> tiny trigger
    zoom: bool = True                # run the P2 causal + oracle ROI passes (base rollout only)
    occ_gate_thresh: float = 0.5     # P0 fixed gate


def run_episode(model: Any, ep: Episode, cfg: PolicyCfg, *, gt_access: GTAccess | None = None,
                on_frame: Callable[[int], None] | None = None) -> dict[str, Any]:
    """One strictly causal streaming rollout.  Returns per-frame records (packed masks + causal features).

    Memory bank (<= W-2 past frames) + pinned prompt frame + current frame = fixed W-frame window.  `gated` / `spread`
    decide writes from frame-t outputs only; `oracle_vis` reads GT through `gt_access` (oracle).  With `cfg.zoom`
    (base rollout) the P2 ROI passes run on causally-triggered frames (and, if `gt_access` is given, on oracle-triggered
    frames); ROI passes only replace that frame's prediction (memory stays RGB, unchanged)."""
    S, W, cap = ep.S, cfg.W, cfg.W - 2
    prompt_u8 = ep.frame(0, (0.0, 0.0, 1.0, 1.0))
    pm = ep.prompt_mask
    prompt_area = int(pm.sum())
    bank: list[MemSlot] = []
    alt_bank: list[MemSlot] = []                       # pre-absence bank snapshot (alternate-bank backtrack)
    hmm = EVS.OnlineHMMv3bState()
    prev_u8 = prompt_u8
    last_box = _bbox(pm)
    causal_absent = False
    gt_prev_vis = True
    rec: dict[str, Any] = {k: [] for k in ("t", "occ", "area", "peak", "fgconf", "cadj", "p_hmm", "hmm_empty", "q",
                                           "written", "bank", "zoom_c", "zoom_o", "mask", "mask_zc", "mask_zo")}
    for t in range(1, ep.T):
        cur = ep.frame(t, (0.0, 0.0, 1.0, 1.0))
        win = _window(prompt_u8, bank, cur, W)
        logit, occ = model(win, pm)
        logit_c = logit.detach().float().cpu()
        fg = logit_c >= 0.0
        q, occ_p, area = EVS.compute_frame_quality(logit_c, occ, prompt_area)
        c_adj = EVS.compute_causal_pair_corr(prev_u8, cur)
        p_hmm, _knee, h_empty = hmm.step(occ, logit_c, c_adj)
        p_in = torch.sigmoid(logit_c)
        peak = float(p_in.reshape(-1).topk(min(16, p_in.numel())).values.mean())
        fgconf = float(p_in[fg].mean()) if bool(fg.any()) else 0.0
        # ---- P2 triggers (causal: frame-t outputs + causal state; oracle: GT) ----
        zc = zo = None
        if cfg.zoom:
            tiny = 0 < area < cfg.tiny_frac * S * S
            reapp = causal_absent and occ_p >= 0.5
            if (tiny or reapp) and last_box is not None:
                roi = _roi_around(last_box)
                mem = alt_bank if (reapp and alt_bank) else bank    # re-appearance: pre-absence (alternate) bank
                zc = _roi_pass(model, ep, mem, t, roi, pm, W)
            if gt_access is not None:
                g = gt_access.gt("oracle_trigger", t)
                o_trig = False
                if g is not None:                       # unannotated frame: unknown -> no oracle trigger
                    g_area = int(np.count_nonzero(g))
                    o_trig = (0 < g_area < cfg.tiny_frac * g.size) or (g_area > 0 and not gt_prev_vis)
                    gt_prev_vis = g_area > 0
                if o_trig:
                    gbox = _bbox(torch.from_numpy(_to_model_res(g, S)))
                    if gbox is not None:
                        zo = _roi_pass(model, ep, bank, t, _roi_around(gbox), pm, W)
        # ---- P1 memory write / eviction ----
        if cfg.mem == "spread":
            write = True
        elif cfg.mem == "gated":
            write = occ_p >= cfg.tau_occ and q >= cfg.tau_q
        elif cfg.mem == "oracle_vis":
            if gt_access is None:
                raise RuntimeError("oracle_vis needs GTAccess (oracle policy)")
            g = gt_access.gt("oracle_vis", t)
            write = True if g is None else bool(np.count_nonzero(g) > 0)    # unknown -> write (as spread)
        else:
            raise ValueError(cfg.mem)
        if write:
            bank = _bank_select(bank + [MemSlot(t, cur, q, occ_p, area)], cap)
        # ---- causal state for P2 ----
        if occ_p >= 0.5 and area > 0:
            if causal_absent is False:
                alt_bank = list(bank)
            last_box = _bbox(fg) or last_box
            causal_absent = False
        elif occ_p < 0.5:
            causal_absent = True
        prev_u8 = cur
        for k, v in (("t", t), ("occ", occ), ("area", area), ("peak", peak), ("fgconf", fgconf), ("cadj", c_adj),
                     ("p_hmm", p_hmm), ("hmm_empty", bool(h_empty)), ("q", q), ("written", bool(write)),
                     ("bank", [s.t for s in bank]), ("zoom_c", zc is not None), ("zoom_o", zo is not None)):
            rec[k].append(v)
        rec["mask"].append(_pack_native(logit_c, ep.orig_hw))
        rec["mask_zc"].append(_pack_native(zc, ep.orig_hw) if zc is not None else None)
        rec["mask_zo"].append(_pack_native(zo, ep.orig_hw) if zo is not None else None)
        if on_frame is not None:
            on_frame(t)
    return rec


def _roi_pass(model: Any, ep: Episode, mem: Sequence[MemSlot], t: int, roi: tuple[float, float, float, float],
              pm: torch.Tensor, W: int) -> torch.Tensor:
    """Native-HD ROI pass: prompt + memory + current frame re-rendered / cropped over `roi` (frames <= t only)."""
    S = ep.S
    zmem = [MemSlot(m.t, ep.frame(m.t, roi), 0.0, 0.0, 0) for m in mem]
    zwin = _window(ep.frame(0, roi), zmem, ep.frame(t, roi), W)
    zpm = _crop_mask(pm, roi, S)
    zl, _zocc = model(zwin, zpm if bool(zpm.any()) else pm)
    return _paste(zl.detach().float().cpu(), roi, S)


def _pack(mask_bool: torch.Tensor) -> np.ndarray:
    return EVS.pack_bool_mask(mask_bool.numpy().astype(bool))


def _pack_native(logit_S: torch.Tensor, orig_hw: tuple[int, int]) -> np.ndarray:
    """Walnut `_upsample_and_pack_frame_objects`: bilinear (align_corners=False) logits -> native, sigmoid >= 0.5."""
    lg = logit_S.float()
    if tuple(lg.shape[-2:]) != tuple(orig_hw):
        lg = F.interpolate(lg[None, None], size=tuple(orig_hw), mode="bilinear", align_corners=False)[0, 0]
    return EVS.pack_bool_masks_tensor((torch.sigmoid(lg) >= 0.5)[None])[0]


def _to_model_res(g: np.ndarray, S: int) -> np.ndarray:
    if g.shape == (S, S):
        return g.astype(bool)
    return EVS.resize_mask_bool_to_square(g, S).numpy().astype(bool)


def _crop_mask(m: torch.Tensor, roi: tuple[float, float, float, float], S: int) -> torch.Tensor:
    y0, x0, y1, x1 = roi
    a, b, c, d = int(round(y0 * S)), max(int(round(y1 * S)), int(round(y0 * S)) + 1), int(round(x0 * S)), max(int(round(x1 * S)), int(round(x0 * S)) + 1)
    crop = m[a:b, c:d].float()[None, None]
    return F.interpolate(crop, size=(S, S), mode="nearest")[0, 0] > 0.5


def _paste(logit_roi: torch.Tensor, roi: tuple[float, float, float, float], S: int) -> torch.Tensor:
    """ROI logits -> full-frame logits (outside the ROI: -inf-ish background)."""
    y0, x0, y1, x1 = roi
    a, b = int(round(y0 * S)), max(int(round(y1 * S)), int(round(y0 * S)) + 1)
    c, d = int(round(x0 * S)), max(int(round(x1 * S)), int(round(x0 * S)) + 1)
    out = torch.full((S, S), -20.0)
    out[a:b, c:d] = F.interpolate(logit_roi[None, None], size=(b - a, d - c), mode="bilinear", align_corners=False)[0, 0]
    return out


# =============================================================================
# 4. Per-episode outputs (3 rollouts) -> NPZ, P0 post-hoc gates, GRU presence head
# =============================================================================


def run_all_policies(model: Any, ep: Episode, cfg: PolicyCfg) -> dict[str, Any]:
    """Rollout A (spread memory + P2 passes; P0 is post-hoc on it), B (gated writes), C (GT-visibility oracle writes)."""
    ga = GTAccess(ep)
    a = run_episode(model, ep, dataclasses.replace(cfg, mem="spread", zoom=True), gt_access=ga)
    b = run_episode(model, ep, dataclasses.replace(cfg, mem="gated", zoom=False))
    gc = GTAccess(ep)
    c = run_episode(model, ep, dataclasses.replace(cfg, mem="oracle_vis", zoom=False), gt_access=gc)
    return {"A": a, "B": b, "C": c, "gt_reads": {"A": len(ga.reads), "C": len(gc.reads)}}


def save_episode_npz(path: Path, ep: Episode, out: dict[str, Any]) -> None:
    arr: dict[str, Any] = {"key": np.array(ep.key), "recording_id": np.array(ep.recording_id),
                           "regime": np.array(ep.regime), "dataset": np.array(ep.dataset), "T": np.array(ep.T)}
    for r in ("A", "B", "C"):
        rec = out[r]
        for k in ("occ", "area", "peak", "fgconf", "cadj", "p_hmm", "q"):
            arr[f"{r}_{k}"] = np.asarray(rec[k], dtype=np.float64)
        for k in ("hmm_empty", "written", "zoom_c", "zoom_o"):
            arr[f"{r}_{k}"] = np.asarray(rec[k], dtype=bool)
        arr[f"{r}_mask"] = np.stack(rec["mask"])
        for zk in ("mask_zc", "mask_zo"):
            have = [i for i, m in enumerate(rec[zk]) if m is not None]
            arr[f"{r}_{zk}_idx"] = np.asarray(have, dtype=np.int64)
            arr[f"{r}_{zk}"] = np.stack([rec[zk][i] for i in have]) if have else np.zeros((0,) + arr[f"{r}_mask"].shape[1:], np.uint8)
    arr["gt_reads"] = np.asarray([out["gt_reads"]["A"], out["gt_reads"]["C"]], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, path)


GRU_FEATS = ("occ", "occp", "larea", "peak", "fgconf", "cadj", "p_hmm", "q")


def gru_features(z: Any, r: str = "A") -> np.ndarray:
    occ = z[f"{r}_occ"]
    S2 = float(z[f"{r}_mask"].shape[-1] * 8)              # packed bits per frame = S * S
    feats = np.stack([np.clip(occ, -20, 20) / 10.0, 1.0 / (1.0 + np.exp(-np.clip(occ, -40, 40))),
                      np.log1p(z[f"{r}_area"]) / math.log(S2), z[f"{r}_peak"], z[f"{r}_fgconf"], z[f"{r}_cadj"],
                      z[f"{r}_p_hmm"], z[f"{r}_q"]], axis=1)
    return feats.astype(np.float32)


class GRUPresence(nn.Module):
    """Strictly causal 32-unit GRU presence head (unidirectional, O(1) hidden state per stream)."""

    def __init__(self, n_in: int = len(GRU_FEATS), hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.head(h)[..., 0]


def train_gru(seqs: Sequence[np.ndarray], labels: Sequence[np.ndarray], *, seed: int = 0, epochs: int = 60,
              label_mask: Sequence[np.ndarray] | None = None) -> GRUPresence:
    """Deterministic CPU training (fixed seed / order) on calibration-fold sequences only.  Class-balanced BCE
    (`pos_weight = n_absent / n_present` over the calibration labels) so the rare absent frames are not drowned by an
    "always present" prior; frames without a GT annotation (`label_mask == False`) carry no loss."""
    torch.manual_seed(seed)
    m = GRUPresence()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    masks = list(label_mask) if label_mask is not None else [np.ones(len(y), dtype=bool) for y in labels]
    n_pos = float(sum(int(np.sum(y[mk])) for y, mk in zip(labels, masks)))
    n_neg = float(sum(int(np.sum(~y[mk].astype(bool))) for y, mk in zip(labels, masks)))
    pw = torch.tensor(n_neg / n_pos if n_pos > 0 and n_neg > 0 else 1.0, dtype=torch.float32)
    order = list(range(len(seqs)))
    for ep_i in range(epochs):
        rng = np.random.Generator(np.random.PCG64(seed * 1000 + ep_i))
        rng.shuffle(order)
        for i in order:
            x = torch.from_numpy(seqs[i])[None]
            y = torch.from_numpy(labels[i].astype(np.float32))[None]
            w = torch.from_numpy(masks[i].astype(np.float32))[None]
            if float(w.sum()) == 0.0:
                continue
            loss = (F.binary_cross_entropy_with_logits(m(x), y, pos_weight=pw, reduction="none") * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.pos_weight = float(pw)  # type: ignore[attr-defined]
    return m


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Rank-based AUROC (ties averaged); None if one class is missing."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sv = scores[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# =============================================================================
# 5. Merge: scoring (Walnut metrics), cross-fitting, headroom, B=2000 cluster bootstrap
# =============================================================================


POLICIES = {
    "P0": ("P0_none", "P0_fixed_occ_gate", "P0_hmm_v3b", "P0_gru32", "P0_oracle_presence"),
    "P1": ("P1_spread", "P1_gated", "P1_oracle_vis"),
    "P2": ("P2_one_pass", "P2_roi_causal", "P2_roi_oracle"),
}
ORACLES = {"P0_oracle_presence", "P1_oracle_vis", "P2_roi_oracle"}
EMPTY_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _empty_packed(hw: tuple[int, int]) -> np.ndarray:
    hw = (int(hw[0]), int(hw[1]))
    if hw not in EMPTY_CACHE:
        EMPTY_CACHE[hw] = EVS.pack_bool_mask(np.zeros(hw, dtype=bool))
    return EMPTY_CACHE[hw]


def policy_masks(z: Any, gt_vis: Sequence[bool | None], gru_p: np.ndarray | None, cfg: PolicyCfg,
                 orig_hw: tuple[int, int]) -> dict[str, list[np.ndarray]]:
    """Per-policy packed native-res masks for frames 1..T-1.  `gt_vis[i]` is None for unannotated frames: the
    presence oracle keeps the causal (base) prediction there (unknown, never "absent")."""
    T1 = int(z["A_mask"].shape[0])
    base = [z["A_mask"][i] for i in range(T1)]
    emp = _empty_packed(orig_hw)
    occp = 1.0 / (1.0 + np.exp(-np.clip(z["A_occ"], -40, 40)))
    out = {
        "P0_none": base,
        "P0_fixed_occ_gate": [emp if occp[i] < cfg.occ_gate_thresh else base[i] for i in range(T1)],
        "P0_hmm_v3b": [emp if bool(z["A_hmm_empty"][i]) else base[i] for i in range(T1)],
        "P0_oracle_presence": [emp if gt_vis[i] is False else base[i] for i in range(T1)],
        "P0_gru32": [emp if (gru_p is not None and gru_p[i] < 0.5) else base[i] for i in range(T1)],
        "P1_spread": base,
        "P1_gated": [z["B_mask"][i] for i in range(T1)],
        "P1_oracle_vis": [z["C_mask"][i] for i in range(T1)],
        "P2_one_pass": base,
    }
    for name, zk in (("P2_roi_causal", "A_mask_zc"), ("P2_roi_oracle", "A_mask_zo")):
        m = list(base)
        for j, i in enumerate(z[f"{zk}_idx"].tolist()):
            m[i] = z[zk][j]
        out[name] = m
    return out


TRACK_SUM_KEYS = ("n_scored", "J", "F", "J_and_F", "reapp_j_sum", "reapp_n", "reapp5_j_sum", "reapp5_n", "absent_fp_sum",
                  "absent_n", "flicker_sum", "flicker_gt_sum", "flicker_n")


def score_track(ep: Episode, masks: Sequence[np.ndarray], gt: dict[int, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Walnut `eval_vos_streaming` exact scorer on the episode's scored (annotated) frames > prompt frame 0; masks are
    already packed at native res with Walnut's bilinear-logit protocol.  -> (per-track metrics, raw track summary)."""
    idx = ep.scored_frames()
    pred = {t: masks[t - 1] for t in idx}
    summ, _rows, _ = EVS._score_mask_track(scored_frame_indices=idx, prompt_frame_idx=0, fps=ep.fps, orig_hw=ep.orig_hw,
                                           pred_packed=pred, gt_masks=gt, max_workers=8)
    agg = EVS._aggregate_track_group([summ])
    keep = ("J", "F", "J_and_F", "reapp_J", "reapp_J_at_5", "absent_FP", "flicker", "flicker_gt")
    res = {k: agg.get(k) for k in keep}
    res["J_and_F"] = float(summ["J_and_F"]) if "J_and_F" in summ else res.get("J_and_F")
    res["n_scored"] = int(summ["n_scored"])
    raw = {k: summ[k] for k in TRACK_SUM_KEYS if k in summ}
    for k in summ:                                    # every field `_aggregate_track_group` pools
        if k not in raw:
            raw[k] = summ[k]
    return res, raw


WALNUT_AGG_KEYS = ("J", "F", "J_and_F", "reapp_J", "reapp_J_at_5", "absent_FP", "flicker", "flicker_gt", "n_objects",
                   "n_scored_frames")


def cluster_bootstrap(per_ep: dict[str, dict[str, float]], keys: Sequence[str], rec_of: dict[str, str], *,
                      B: int = 2000, seed: int = 0, base: str | None = None) -> dict[str, Any]:
    """Paired recording-cluster bootstrap (deterministic): mean J&F per policy and (policy - base) with 95% CIs."""
    recs = sorted({rec_of[k] for k in keys})
    by_rec = {r: [k for k in sorted(keys) if rec_of[k] == r] for r in recs}
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, len(recs), size=(B, len(recs)))
    out = {}
    pols = sorted(next(iter(per_ep.values())).keys()) if per_ep else []
    for pol in pols:
        vals = {k: float(per_ep[k][pol]) for k in keys}
        dif = {k: float(per_ep[k][pol]) - float(per_ep[k][base]) for k in keys} if base else None
        rec_sum = np.array([sum(vals[k] for k in by_rec[r]) for r in recs])
        rec_n = np.array([len(by_rec[r]) for r in recs], dtype=np.float64)
        boot = rec_sum[draws].sum(1) / rec_n[draws].sum(1)
        row = {"mean": float(rec_sum.sum() / rec_n.sum()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}
        if dif is not None:
            dsum = np.array([sum(dif[k] for k in by_rec[r]) for r in recs])
            bd = dsum[draws].sum(1) / rec_n[draws].sum(1)
            row["delta_vs_base"] = float(dsum.sum() / rec_n.sum())
            row["delta_ci95"] = [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))]
        out[pol] = row
    return out


def merge_and_evaluate(npz_dir: Path, episodes: Sequence[Episode], cfg: PolicyCfg, *, B: int = 2000, seed: int = 0,
                       folds: int = 2) -> dict[str, Any]:
    """Load every per-episode NPZ, cross-fit the GRU on recording-disjoint folds, score all policies with Walnut's
    scorer, pool with Walnut's `_aggregate_track_group` (per dataset + macro over datasets), cluster-bootstrap J&F."""
    torch.set_num_threads(8)
    by_key = {e.key: e for e in episodes}
    data = {}
    for f in sorted(npz_dir.glob("*.npz")):
        z = dict(np.load(f, allow_pickle=False))
        data[str(z["key"])] = z
    keys = sorted(k for k in data if k in by_key)
    missing = sorted(set(by_key) - set(keys))
    fold_of_rec = recording_folds([by_key[k] for k in keys], folds)
    fold = {k: fold_of_rec[by_key[k].recording_id] for k in keys}
    gts: dict[str, dict[int, np.ndarray]] = {}
    gt_vis: dict[str, list[bool | None]] = {}
    for k in keys:
        ep = by_key[k]
        sc = set(ep.scored_frames())
        gts[k] = {t: ep._gt(t) for t in sorted(sc)}                     # GT read for scored / annotated frames only
        gt_vis[k] = [bool(np.count_nonzero(gts[k][t])) if t in sc else None for t in range(1, ep.T)]
    # recording-disjoint cross-fitting of the GRU presence head (calibration fold -> held-out fold)
    overlap, gru_p, gru_info = [], {}, []
    for f_out in range(folds):
        cal = [k for k in keys if fold[k] != f_out]
        ev = [k for k in keys if fold[k] == f_out]
        overlap.append(sorted({by_key[k].recording_id for k in cal} & {by_key[k].recording_id for k in ev}))
        if not cal or not ev:
            gru_info.append({"fold": f_out, "skipped": True})
            continue
        lab = [np.array([bool(v) for v in gt_vis[k]]) for k in cal]
        lmask = [np.array([v is not None for v in gt_vis[k]]) for k in cal]
        m = train_gru([gru_features(data[k]) for k in cal], lab, seed=seed + f_out, label_mask=lmask)
        sc_all, lb_all = [], []
        with torch.no_grad():
            for k in ev:
                gru_p[k] = torch.sigmoid(m(torch.from_numpy(gru_features(data[k]))[None]))[0].double().numpy()
                for i, v in enumerate(gt_vis[k]):
                    if v is not None:
                        sc_all.append(gru_p[k][i])
                        lb_all.append(v)
        gru_info.append({"fold": f_out, "n_cal": len(cal), "n_eval": len(ev), "pos_weight": m.pos_weight,
                         "heldout_auroc": auroc(np.asarray(sc_all), np.asarray(lb_all, dtype=bool)),
                         "heldout_frac_pred_present": float(np.mean(np.asarray(sc_all) >= 0.5)) if sc_all else None})
    per_ep_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    raw: dict[str, dict[str, dict[str, Any]]] = {}
    for k in keys:
        ep = by_key[k]
        masks = policy_masks(data[k], gt_vis[k], gru_p.get(k), cfg, ep.orig_hw)
        per_ep_metrics[k], raw[k] = {}, {}
        for pol, ms in sorted(masks.items()):
            per_ep_metrics[k][pol], raw[k][pol] = score_track(ep, ms, gts[k])
    jf = {k: {pol: per_ep_metrics[k][pol]["J_and_F"] for pol in per_ep_metrics[k]} for k in keys}
    rec_of = {k: by_key[k].recording_id for k in keys}
    datasets = sorted({by_key[k].dataset for k in keys})
    summary: dict[str, Any] = {}
    for fam, pols in POLICIES.items():
        sub = {k: {p: jf[k][p] for p in pols} for k in keys}
        boot = cluster_bootstrap(sub, keys, rec_of, B=B, seed=seed, base=pols[0])
        orc = [p for p in pols if p in ORACLES][0]
        causal = [p for p in pols if p not in ORACLES and p != pols[0]]
        hr = boot[orc]["mean"] - boot[pols[0]]["mean"]
        lo, hi = boot[orc]["delta_ci95"]
        hr_sig = not (lo <= 0.0 <= hi)                  # headroom distinguishable from 0 (its own delta CI)
        summary[fam] = {"bootstrap": boot, "baseline": pols[0], "oracle": orc, "headroom_JF": hr,
                        "headroom_ci95": [lo, hi], "headroom_significant": hr_sig,
                        "captured": {p: {"delta_JF": boot[p]["mean"] - boot[pols[0]]["mean"],
                                         "delta_ci95": boot[p]["delta_ci95"],
                                         "frac_of_headroom": ((boot[p]["mean"] - boot[pols[0]]["mean"]) / hr) if hr_sig else None}
                                     for p in causal}}
        # Walnut pooling (sum / n over objects) per dataset, then macro over datasets
        walnut: dict[str, Any] = {}
        for p in pols:
            per_ds = {ds: EVS._aggregate_track_group([raw[k][p] for k in keys if by_key[k].dataset == ds]) for ds in datasets}
            per_ds = {ds: {kk: v.get(kk) for kk in WALNUT_AGG_KEYS} for ds, v in per_ds.items()}
            macro = {kk: _nanmean([per_ds[ds].get(kk) for ds in datasets]) for kk in WALNUT_AGG_KEYS if kk not in ("n_objects", "n_scored_frames")}
            walnut[p] = {"per_dataset": per_ds, "macro": macro}
        summary[fam]["walnut_pooled"] = walnut
    gt_reads = {k: data[k]["gt_reads"].tolist() for k in keys}
    return {"n_episodes": len(keys), "missing": missing, "folds": folds, "fold_recording_overlap": overlap,
            "recordings": len(set(rec_of.values())), "datasets": datasets, "gru_cross_fit": gru_info,
            "per_episode": per_ep_metrics, "summary": summary,
            "regimes": {k: str(data[k]["regime"]) for k in keys}, "gt_reads_A_C": gt_reads,
            "zoom_counts": {k: [int(data[k]["A_zoom_c"].sum()), int(data[k]["A_zoom_o"].sum())] for k in keys}}


def _nanmean(xs: Sequence[Any]) -> float | None:
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None


# =============================================================================
# 6. Gates: causal leak, VRAM drift
# =============================================================================


class PerturbedEpisode:
    """Same episode, frames > t replaced by wild noise (GT untouched)."""

    def __init__(self, ep: Episode, t: int, seed: int = 77) -> None:
        self.ep, self.t, self.seed = ep, int(t), seed

    def as_episode(self) -> Episode:
        ep, t0 = self.ep, self.t

        def frame(t: int, roi=(0.0, 0.0, 1.0, 1.0)) -> torch.Tensor:
            if t <= t0:
                return ep.frame(t, roi)
            g = torch.Generator().manual_seed(self.seed * 100_003 + t)
            return torch.randint(0, 256, (3, ep.S, ep.S), generator=g, dtype=torch.uint8)

        return dataclasses.replace(ep, frame=frame)


_CMP_KEYS = ("occ", "area", "peak", "fgconf", "cadj", "p_hmm", "hmm_empty", "q", "written", "bank", "zoom_c")


def causal_leak_check(model: Any, ep: Episode, t: int, cfg: PolicyCfg) -> dict[str, Any]:
    """Every NON-oracle policy: records for frames 1..t are bit-identical when frames t+1..T-1 are wild noise."""
    pert = PerturbedEpisode(ep, t).as_episode()
    res: dict[str, Any] = {"t": t, "T": ep.T}
    for name, c in (("spread+P0+P2causal", dataclasses.replace(cfg, mem="spread", zoom=True)),
                    ("gated", dataclasses.replace(cfg, mem="gated", zoom=False))):
        a = run_episode(model, ep, c)
        b = run_episode(model, pert, c)
        n = t                                           # frames 1..t -> list positions 0..t-1
        same = {k: a[k][:n] == b[k][:n] for k in _CMP_KEYS}
        same["mask"] = all(np.array_equal(x, y) for x, y in zip(a["mask"][:n], b["mask"][:n]))
        same["mask_zc"] = all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
                              for x, y in zip(a["mask_zc"][:n], b["mask_zc"][:n]))
        after_differs = any(not np.array_equal(x, y) for x, y in zip(a["mask"][n:], b["mask"][n:]))
        res[name] = {"bit_identical_upto_t": all(same.values()), "fields": same, "differs_after_t": after_differs,
                     "zoom_passes_upto_t": int(sum(a["zoom_c"][:n]))}
    # negative control: oracle policies need GT -> the GT-access detector fires (and they get no GT -> refuse)
    ga = GTAccess(ep)
    run_episode(model, ep, dataclasses.replace(cfg, mem="oracle_vis", zoom=True), gt_access=ga)
    refused = False
    try:
        run_episode(model, ep, dataclasses.replace(cfg, mem="oracle_vis", zoom=False), gt_access=None)
    except RuntimeError:
        refused = True
    res["oracle_negative_control"] = {"gt_reads": len(ga.reads), "policies_reading_gt": sorted({p for p, _ in ga.reads}),
                                      "detector_fired": len(ga.reads) > 0, "refuses_without_gt": refused}
    # rollout A's causal records with a live GTAccess (oracle ROI passes interleaved) == without (stateless model)
    a_gt = run_episode(model, ep, dataclasses.replace(cfg, mem="spread", zoom=True), gt_access=GTAccess(ep))
    a_no = run_episode(model, ep, dataclasses.replace(cfg, mem="spread", zoom=True), gt_access=None)
    iso = {k: a_gt[k] == a_no[k] for k in _CMP_KEYS}
    iso["mask"] = all(np.array_equal(x, y) for x, y in zip(a_gt["mask"], a_no["mask"]))
    iso["mask_zc"] = all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
                         for x, y in zip(a_gt["mask_zc"], a_no["mask_zc"]))
    res["oracle_passes_do_not_perturb_causal_records"] = {"identical": all(iso.values()), "fields": iso,
                                                         "oracle_roi_passes": int(sum(a_gt["zoom_o"]))}
    res["pass"] = bool(all(res[n]["bit_identical_upto_t"] and res[n]["differs_after_t"] for n in ("spread+P0+P2causal", "gated"))
                       and res["oracle_negative_control"]["detector_fired"] and refused
                       and res["oracle_passes_do_not_perturb_causal_records"]["identical"])
    return res


def vram_drift_check(model: Any, ep: Episode, cfg: PolicyCfg, dev: torch.device, warm: int = 24) -> dict[str, Any]:
    out = {}
    for name, c, ga in (("P1_spread+P2", dataclasses.replace(cfg, mem="spread", zoom=True), GTAccess(ep)),
                        ("P1_gated", dataclasses.replace(cfg, mem="gated", zoom=False), None),
                        ("P1_oracle_vis", dataclasses.replace(cfg, mem="oracle_vis", zoom=False), GTAccess(ep))):
        mem: list[tuple[int, int, int]] = []
        run_episode(model, ep, c, gt_access=ga, on_frame=lambda t: None)          # warm (allocator + zoom shapes)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        rec = run_episode(model, ep, c, gt_access=ga,
                          on_frame=lambda t: mem.append((t, torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev))))
        torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t0
        st = [m for m in mem if m[0] >= warm]
        a_, r_ = [m[1] for m in st], [m[2] for m in st]
        out[name] = {"frames": ep.T, "alloc_drift_bytes": max(a_) - min(a_), "reserved_drift_bytes": max(r_) - min(r_),
                     "alloc_bytes": a_[-1], "reserved_bytes": r_[-1], "ms_per_frame": round(wall * 1e3 / (ep.T - 1), 2),
                     "zoom_passes": int(sum(rec["zoom_c"]) + sum(rec["zoom_o"])), "max_bank": max(len(b) for b in rec["bank"])}
    out["pass"] = all(v["alloc_drift_bytes"] == 0 and v["reserved_drift_bytes"] == 0 and v["max_bank"] <= cfg.W - 2
                      for v in out.values() if isinstance(v, dict))
    return out


# =============================================================================
# 7. CLI: shard runner / merge / gates
# =============================================================================


def parity_subset(eps: Sequence[Episode], n: int = 16, num_shards: int = 2) -> list[Episode]:
    """Deterministic stratified parity subset: n / num_shards episodes from EACH LPT shard assignment (so both nodes'
    outputs are covered), evenly spread over the key-sorted shard lists (regimes / lengths vary along the list)."""
    out: list[Episode] = []
    per = max(1, n // num_shards)
    for sh in range(num_shards):
        lst = sorted(EVS.partition_tasks_lpt(eps, sh, num_shards), key=lambda e: e.key)
        idx = sorted({int(round(i * (len(lst) - 1) / max(1, per - 1))) for i in range(per)})
        out += [lst[i] for i in idx]
    return sorted(out, key=lambda e: e.key)


def build_episodes(a: Any) -> list[Episode]:
    if a.data_root:
        eps = real_episodes(a.data_root, a.datasets.split(","), S=a.img, max_frames=a.max_frames,
                            val_manifest=getattr(a, "val_manifest", ""), val_blocklist=getattr(a, "val_blocklist", ""))
    else:
        eps = synthetic_benchmark(int(a.n_episodes), S=a.img, t_min=a.t_min, t_max=a.t_max)
    sub = getattr(a, "subset", "") or ""
    if sub.startswith("parity"):
        eps = parity_subset(eps, int(sub[len("parity"):] or 16))
    return eps


def shard_tasks(eps: Sequence[Episode], shard: tuple[int, int]) -> list[Episode]:
    return EVS.partition_tasks_lpt(eps, shard[0], shard[1])


def run_shard(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    eps = build_episodes(a)
    mine = shard_tasks(eps, EVS._parse_shard(a.shard))
    cfg = PolicyCfg(W=a.window, tau_occ=float(getattr(a, "tau_occ", 0.5)), tau_q=float(getattr(a, "tau_q", 0.25)))
    model = H4K4WindowModel(dev, W=a.window, S=a.img, compile_=bool(a.compile), checkpoint=a.checkpoint) if dev.type == "cuda" \
        else DummyWindowModel(W=a.window, S=a.img)
    out_dir = Path(a.out_dir)
    t0 = time.perf_counter()
    n_frames = 0
    try:
        for ep in mine:
            out = run_all_policies(model, ep, cfg)
            save_episode_npz(out_dir / f"{ep.key.replace('/', '__')}.npz", ep, out)
            n_frames += ep.T - 1
    finally:
        if hasattr(model, "close"):
            model.close()
    return {"shard": a.shard, "episodes": [e.key for e in mine], "frames": n_frames, "wall_s": round(time.perf_counter() - t0, 1),
            "host": os.uname().nodename}


__all__ = ["auroc", "parity_subset", "DummyWindowModel", "Episode", "GTAccess", "GRUPresence", "H4K4WindowModel", "POLICIES", "PolicyCfg",
           "causal_leak_check", "cluster_bootstrap", "merge_and_evaluate", "real_episodes", "recording_folds",
           "render", "run_all_policies", "run_episode", "run_shard", "save_episode_npz", "shard_tasks",
           "synthetic_benchmark", "synthetic_episode", "vram_drift_check"]
