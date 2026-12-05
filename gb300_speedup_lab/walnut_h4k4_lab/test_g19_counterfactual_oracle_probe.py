#!/usr/bin/env python3
"""Tests + acceptance gates for Task G19-A (counterfactual oracle action-menu probe + calibration harness).

Modes:
  cpu                         CPU tests (deterministic dummy window model; renderer, folds, causal leak + oracle
                              negative control, bounded bank, shard/merge parity, bootstrap determinism)
  shard  --shard i/n --out-dir D        run the 3 rollouts per episode of this LPT shard on the real 400M H4-K4
  merge  --merge-shards D1,D2,... --json OUT [--key K]   merge per-episode NPZ, cross-fit GRU, score, bootstrap
  gates  --json OUT           real 400M H4-K4: causal leak (t=30 on 60f, t=100 on 200f; all non-oracle P0/P1/P2 +
                              oracle negative control) and 200f VRAM drift (W=16, 512^2) for P0/P1/P2
  parity --json OUT           compare merge sections `merge_2shard` vs `merge_1of1` bitwise
  kernels                     confirm no custom Triton / CUDA kernel is introduced (pure torch + fast stack)
  frozen_parity --json OUT --new-keys K1,K2 --frozen-json G19A.json   G21-A1: streaming merge sections vs the frozen
                              G19-A v1 merge (v1 menu) + bit-identity across --merge-workers
  gates_p0cal --gru-ckpt F    G21-A1: online P0_gru32_cal causal leak 60f@30 / 200f@100 + 200f VRAM (real 400M)
  merge_ram                   G21-A1: native-1080p streaming-merge peak RSS (16 workers) vs legacy in-RAM merge
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g19_counterfactual_oracle_probe as G  # noqa: E402

RESULTS: dict[str, Any] = {}
TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g19"))


def test_cpu_renderer_deterministic_roi_consistent_regimes() -> None:
    a, b = G.synthetic_episode(7, S=128), G.synthetic_episode(7, S=128)
    assert torch.equal(a.frame(5), b.frame(5)) and np.array_equal(a._gt(5), b._gt(5))
    full = a.frame(9).float()
    roi = (0.25, 0.25, 0.75, 0.75)
    z = G.render(G.make_scene(7, 7 % 24, a.T, a.regime), 9, roi, S=128)[0].float()
    crop = torch.nn.functional.interpolate(full[None, :, 32:96, 32:96], size=(128, 128), mode="bilinear", align_corners=False)[0]
    assert float((z - crop).abs().mean()) < 12.0                      # ROI re-render == upsampled crop (+ detail)
    vis = {r: [] for r in G.REGIMES}
    for i in range(24):
        e = G.synthetic_episode(i, S=64)
        v = [bool(np.count_nonzero(e._gt(t))) for t in range(e.T)]
        vis[e.regime].append(sum(1 for t in range(1, e.T) if v[t] and not v[t - 1]))
        assert v[0], "prompt frame must show the object"
    assert sum(vis["occlusion"]) > 0 and sum(vis["reappear"]) > 0       # absent -> re-appear events exist
    RESULTS["regime_reappear_events"] = {k: sum(v) for k, v in vis.items()}


def test_cpu_recording_disjoint_folds() -> None:
    eps = G.synthetic_benchmark(96, S=32)
    assert len(eps) == 96 and len({e.recording_id for e in eps}) == 24
    assert all(60 <= e.T <= 200 for e in eps)
    folds = G.recording_folds(eps, 2)
    per = {f: {e.recording_id for e in eps if folds[e.recording_id] == f} for f in (0, 1)}
    assert not (per[0] & per[1]) and len(per[0]) == 12 and len(per[1]) == 12
    RESULTS["folds"] = {f: sorted(v) for f, v in per.items()}


def test_cpu_causal_leak_and_oracle_negative_control_dummy() -> None:
    m = G.DummyWindowModel(W=16, S=64)
    r = G.causal_leak_check(m, G.synthetic_episode(1, S=64, T_override=60), 30, G.PolicyCfg(W=16))
    RESULTS["cpu_causal_leak"] = {k: v for k, v in r.items() if k != "fields"}
    assert r["pass"], r
    assert all(r[n]["differs_after_t"] for n in ("spread+P0+P2causal", "gated")), r   # perturbation is not vacuous


def test_cpu_leak_detector_catches_a_leaky_window() -> None:
    """Negative control for the perturbation check itself: a window that peeks at a future frame must be caught."""
    m = G.DummyWindowModel(W=16, S=64)
    orig_window, orig_run = G._window, G.run_episode
    ep = G.synthetic_episode(2, S=64, T_override=40)
    cur: dict[str, Any] = {}

    def run_spy(model, e, cfg, **kw):
        cur["ep"] = e
        return orig_run(model, e, cfg, **kw)

    def leaky(prompt_u8, bank, cur_u8, W):
        seq = orig_window(prompt_u8, bank, cur_u8, W)
        seq[1] = cur["ep"].frame(cur["ep"].T - 1)       # reads the LAST (future) frame of the running episode
        return seq

    G._window, G.run_episode = leaky, run_spy
    try:
        r = G.causal_leak_check(m, ep, 20, G.PolicyCfg(W=16))
    finally:
        G._window, G.run_episode = orig_window, orig_run
    assert not r["spread+P0+P2causal"]["bit_identical_upto_t"] and not r["pass"]


def test_cpu_bank_bounded_and_policies_differ() -> None:
    m = G.DummyWindowModel(W=8, S=64)
    ep = G.synthetic_episode(0, S=64, T_override=80)
    out = G.run_all_policies(m, ep, G.PolicyCfg(W=8))
    for r in ("A", "B", "C"):
        assert max(len(b) for b in out[r]["bank"]) <= 6
        # bank recorded AFTER frame t's write; the window of frame t uses the bank recorded at t-1 (frames < t)
        assert all(all(s <= t for s in b) for t, b in zip(out[r]["t"], out[r]["bank"]))
    assert out["gt_reads"]["A"] > 0 and out["gt_reads"]["C"] > 0
    assert sum(out["B"]["written"]) <= sum(out["A"]["written"])


def _shard_run(eps, shard, d: Path, model) -> None:
    for ep in G.shard_tasks(eps, shard):
        G.save_episode_npz(d / f"{ep.key}.npz", ep, G.run_all_policies(model, ep, G.PolicyCfg(W=8)))


def test_cpu_shard_merge_parity_and_bootstrap_determinism() -> None:
    import shutil

    eps = [G.synthetic_episode(i, S=48, T_override=24 + 4 * (i % 3)) for i in range(8)]
    m = G.DummyWindowModel(W=8, S=48)
    root = TMP / f"g19_cpu_parity_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    try:
        _shard_run(eps, (0, 1), root / "one", m)
        _shard_run(eps, (0, 2), root / "two", m)
        _shard_run(eps, (1, 2), root / "two", m)
        cfg = G.PolicyCfg(W=8)
        r1 = G.merge_and_evaluate(root / "one", eps, cfg, B=200)
        r2 = G.merge_and_evaluate(root / "two", eps, cfg, B=200)
        assert json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)
        assert r1["n_episodes"] == 8 and not r1["missing"] and all(not o for o in r1["fold_recording_overlap"])
        for f in sorted((root / "one").glob("*.npz")):
            za, zb = np.load(f), np.load(root / "two" / f.name)
            assert all(np.array_equal(za[k], zb[k]) for k in za.files)
        RESULTS["cpu_parity_summary_P0"] = {k: v for k, v in r1["summary"]["P0"].items() if k != "bootstrap"}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cpu_sparse_annotation_scored_set_and_unknown_oracles() -> None:
    """bug-hunter #2708: unannotated frames are neither scored nor read as "absent" by any oracle."""
    import shutil

    base = G.synthetic_episode(4, S=48, T_override=30)
    scored = tuple(range(2, 30, 3))                      # sparse annotation (every 3rd frame)

    def gt_sparse(t, base=base):
        return base._gt(t) if t in scored or t == 0 else np.zeros((48, 48), dtype=bool)   # loader zeros elsewhere

    ep = dataclasses.replace(base, _gt=gt_sparse, scored=scored, dataset="fake_sparse")
    ga = G.GTAccess(ep)
    assert ga.gt("probe", 4) is None and ga.gt("probe", 5) is not None
    m = G.DummyWindowModel(W=8, S=48)
    out = G.run_all_policies(m, ep, G.PolicyCfg(W=8))
    root = TMP / f"g19_sparse_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    try:
        G.save_episode_npz(root / f"{ep.key}.npz", ep, out)
        r = G.merge_and_evaluate(root, [ep], G.PolicyCfg(W=8), B=50, folds=1)
        pe = r["per_episode"][ep.key]
        assert all(v["n_scored"] == len(scored) for v in pe.values()), {k: v["n_scored"] for k, v in pe.items()}
    finally:
        shutil.rmtree(root, ignore_errors=True)
    z = {"A_mask": np.stack(out["A"]["mask"]), "A_occ": np.asarray(out["A"]["occ"]), "A_hmm_empty": np.asarray(out["A"]["hmm_empty"]),
         "B_mask": np.stack(out["B"]["mask"]), "C_mask": np.stack(out["C"]["mask"]),
         "A_mask_zc_idx": np.zeros(0, np.int64), "A_mask_zc": np.zeros((0,) + out["A"]["mask"][0].shape, np.uint8),
         "A_mask_zo_idx": np.zeros(0, np.int64), "A_mask_zo": np.zeros((0,) + out["A"]["mask"][0].shape, np.uint8)}
    vis = [False if t in scored else None for t in range(1, ep.T)]          # "absent" only where annotated
    pm = G.policy_masks(z, vis, None, G.PolicyCfg(W=8), ep.orig_hw)
    for t in range(1, ep.T):
        same = np.array_equal(pm["P0_oracle_presence"][t - 1], z["A_mask"][t - 1])
        assert same == (t not in scored) or np.array_equal(z["A_mask"][t - 1], G._empty_packed(ep.orig_hw))


def test_cpu_native_packing_matches_walnut_protocol() -> None:
    """neon #2707: bilinear(align_corners=False) logits -> native, sigmoid >= 0.5 (Walnut), incl. non-square native."""
    g = torch.Generator().manual_seed(1)
    lg = torch.randn(64, 64, generator=g) * 3
    lg[0, :8] = torch.tensor([-1e-9, -3e-8, -6e-8, -1e-7, 1e-9, 0.0, -0.0, 2e-8])     # sigmoid rounding corner cases
    for hw in ((64, 64), (90, 160), (37, 51)):
        ours = G._pack_native(lg, hw)
        up = lg if hw == (64, 64) else torch.nn.functional.interpolate(lg[None, None], size=hw, mode="bilinear", align_corners=False)[0, 0]
        ref = G.EVS.pack_bool_masks_tensor((torch.sigmoid(up) >= 0.5)[None])[0]
        assert np.array_equal(ours, ref), hw
    assert G.auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75


def test_cpu_gru_is_causal() -> None:
    torch.manual_seed(0)
    g = G.GRUPresence()
    x = torch.randn(1, 30, len(G.GRU_FEATS))
    y = g(x)
    x2 = x.clone()
    x2[:, 15:] = torch.randn(1, 15, len(G.GRU_FEATS)) * 9
    assert torch.equal(y[:, :15], g(x2)[:, :15])


# ---------------------------------------------------------------------------------------------------------------
# G21-A1: real-data fixes, streaming merge, calibrated P0 GRU
# ---------------------------------------------------------------------------------------------------------------


def _ellipse(hw, cy, cx, ry, rx):
    yy, xx = np.ogrid[:hw[0], :hw[1]]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def fake_episode_npz(i: int, hw: tuple[int, int], T: int, d: Path | None, *, n_rec: int = 4, dataset: str = "fake",
                     scored: tuple[int, ...] | None = None, seed: int = 0) -> G.Episode:
    """Model-free native-res episode + G19-A-format NPZ (moving ellipse with absent spans; predictions = jittered GT
    with false positives on absent frames, B/C variants, sparse ROI results; causal features correlated with presence
    so the GRUs have signal).  GT is regenerated on demand (never resident)."""
    H, W = int(hw[0]), int(hw[1])
    g = np.random.Generator(np.random.PCG64(10_007 * (i + 1) + seed))
    cy0, cx0 = g.uniform(0.3, 0.7) * H, g.uniform(0.3, 0.7) * W
    vy, vx = g.uniform(-0.004, 0.004) * H, g.uniform(-0.004, 0.004) * W
    ry, rx = g.uniform(0.08, 0.2) * H, g.uniform(0.08, 0.2) * W
    absent = np.zeros(T, dtype=bool)
    for _ in range(int(g.integers(1, 3))):
        a = int(g.integers(3, max(4, T - 6)))
        absent[a:a + int(g.integers(2, 7))] = True
    absent[0] = False

    def centre(t):
        return cy0 + vy * t, cx0 + vx * t

    def gt(t: int, absent=absent) -> np.ndarray:
        if absent[t]:
            return np.zeros((H, W), dtype=bool)
        cy, cx = centre(t)
        return _ellipse((H, W), cy, cx, ry, rx)

    if d is not None:
        T1 = T - 1
        recs: dict[str, Any] = {}
        for r, jit in (("A", 0.03), ("B", 0.05), ("C", 0.02)):
            gr = np.random.Generator(np.random.PCG64(77 * (i + 1) + ord(r)))
            masks = []
            for t in range(1, T):
                cy, cx = centre(t)
                if absent[t] and gr.random() < 0.6:
                    m = _ellipse((H, W), cy + gr.normal(0, 3), cx + gr.normal(0, 3), ry * 0.5, rx * 0.5)   # false positive
                elif absent[t]:
                    m = np.zeros((H, W), dtype=bool)
                else:
                    m = _ellipse((H, W), cy + gr.normal(0, jit * H), cx + gr.normal(0, jit * W), ry * gr.uniform(0.85, 1.15), rx)
                masks.append(G.EVS.pack_bool_mask(m))
            pres = ~absent[1:]
            occ = np.where(pres, 1.5, -1.5) + gr.normal(0, 1.4, T1)
            area = np.array([float(np.count_nonzero(G.EVS.unpack_bool_mask(m, (H, W)))) for m in masks])
            recs[r] = {"occ": occ, "area": area, "peak": np.clip(0.5 + 0.2 * occ / 3 + gr.normal(0, 0.1, T1), 0, 1),
                       "fgconf": gr.uniform(0.4, 0.9, T1), "cadj": gr.uniform(0.5, 1.0, T1),
                       "p_hmm": np.clip(0.5 + 0.15 * occ + gr.normal(0, 0.2, T1), 0, 1), "q": gr.uniform(0, 1, T1),
                       "hmm_empty": occ < -1.0, "written": np.ones(T1, bool), "zoom_c": gr.random(T1) < 0.15,
                       "zoom_o": gr.random(T1) < 0.1, "mask": np.stack(masks)}
        arr: dict[str, Any] = {"key": np.array(f"fk{i:03d}"), "recording_id": np.array(f"frec{i % n_rec}"),
                               "regime": np.array("fake"), "dataset": np.array(dataset), "T": np.array(T)}
        for r, rec in recs.items():
            for k in ("occ", "area", "peak", "fgconf", "cadj", "p_hmm", "q"):
                arr[f"{r}_{k}"] = np.asarray(rec[k], dtype=np.float64)
            for k in ("hmm_empty", "written", "zoom_c", "zoom_o"):
                arr[f"{r}_{k}"] = np.asarray(rec[k], dtype=bool)
            arr[f"{r}_mask"] = rec["mask"]
            for zk, flag in (("mask_zc", "zoom_c"), ("mask_zo", "zoom_o")):
                have = np.flatnonzero(rec[flag]) if r == "A" else np.zeros(0, np.int64)
                arr[f"{r}_{zk}_idx"] = have.astype(np.int64)
                arr[f"{r}_{zk}"] = np.stack([recs["C"]["mask"][j] for j in have]) if len(have) else \
                    np.zeros((0,) + rec["mask"].shape[1:], np.uint8)
        arr["gt_reads"] = np.asarray([3, 4], dtype=np.int64)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"fk{i:03d}.npz", **arr)
    pm = G.square_mask_2d(gt(0), 64)
    return G.Episode(f"fk{i:03d}", f"frec{i % n_rec}", dataset, "fake", T, 64, (H, W), 24.0, pm,
                     lambda t, roi=(0.0, 0.0, 1.0, 1.0): torch.zeros(3, 64, 64, dtype=torch.uint8), gt,
                     estimated_work=T, video_id=f"fk{i:03d}", scored=scored)


def _strip_workers(r: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in r.items() if k != "merge_workers"}, sort_keys=True, default=str)


def test_cpu_prompt_mask_1SS_squeeze_real_loader() -> None:
    """Walnut's live run: `resize_mask_bool_to_square` returns [1, S, S]; the real-data path must yield (S, S)."""
    import shutil

    import cv2

    S, H, W = 64, 90, 160
    raw = G.EVS.resize_mask_bool_to_square(np.ones((H, W), dtype=bool), S)
    assert tuple(raw.shape) == (1, S, S)                    # the Walnut helper really is 3-D
    assert len(torch.nonzero(raw > 0.5, as_tuple=True)) == 3   # -> the old `ys, xs = nonzero(...)` unpack raised
    root = TMP / f"g21_real_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    base = fake_episode_npz(5, (H, W), 26, None)
    paths = []
    for t in range(26):
        img = np.zeros((H, W, 3), np.uint8)
        img[base._gt(t)] = (200, 60, 30)
        p = root / f"{t:05d}.png"
        root.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img[..., ::-1])
        paths.append(p)

    class FakeGTL:
        def load_frame_gt(self, fidx: int, oid: int) -> np.ndarray:
            return base._gt(int(fidx))

    class FakeObj:
        object_id, prompt_frame_idx, prompt_mask = 1, 0, base._gt(0)

    class FakeInp:
        frame_paths, orig_hw, objects, eval_frame_indices, fps = tuple(paths), (H, W), (FakeObj(),), tuple(range(26)), 24.0

    class FakeTask:
        dataset, video_id, recording_key = "fake_real", "vid0", "fake_real:vid0"

        def build_inputs(self):
            return FakeInp(), FakeGTL()

    orig = G.EVS.discover_val_videos
    G.EVS.discover_val_videos = lambda *a, **k: ([FakeTask()], None)
    try:
        eps = G.real_episodes(str(root), ["fake_real"], S=S, max_frames=200)
    finally:
        G.EVS.discover_val_videos = orig
    try:
        ep = eps[0]
        assert tuple(ep.prompt_mask.shape) == (S, S) and ep.prompt_mask.dtype == torch.bool and bool(ep.prompt_mask.any())
        assert G._bbox(ep.prompt_mask) is not None and G._bbox(ep.prompt_mask[None]) == G._bbox(ep.prompt_mask)
        assert G._to_model_res(ep._gt(3), S).shape == (S, S)
        for bad in (np.ones((2, 3, 4), dtype=bool),):
            try:
                G.square_mask_2d(bad, S)
                raise AssertionError("non-2-D mask must be rejected")
            except (ValueError, RuntimeError):
                pass
        out = G.run_all_policies(G.DummyWindowModel(W=8, S=S), ep, G.PolicyCfg(W=8))   # zoom + oracle bbox paths
        assert len(out["A"]["mask"]) == ep.T - 1 and out["gt_reads"]["A"] > 0
        G.save_episode_npz(root / "npz" / "ep.npz", ep, out)
        r = G.merge_and_evaluate(root / "npz", [ep], G.PolicyCfg(W=8), B=50, folds=1, merge_workers=2)
        assert r["n_episodes"] == 1 and r["per_episode"][ep.key]["P0_none"]["n_scored"] == 25
        RESULTS["real_loader_1SS"] = {"walnut_shape": list(raw.shape), "prompt_shape": list(ep.prompt_mask.shape),
                                      "orig_hw": [H, W], "zoom_passes": int(sum(out["A"]["zoom_c"]))}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cpu_compact_gate_scorer_bit_exact_vs_full_scorer() -> None:
    """`_gate_summary` (compact stats) == Walnut `_score_mask_track` on the materialised gated masks, field by field."""
    import shutil

    root = TMP / f"g21_gate_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    try:
        n_cmp, n_flick = 0, 0
        for i, (hw, T, sc) in enumerate((((60, 90), 40, None), ((90, 160), 33, tuple(range(2, 33, 2))), ((48, 48), 25, None))):
            ep = fake_episode_npz(i, hw, T, root, scored=sc)
            c = G._episode_compact(root / f"{ep.key}.npz", {ep.key: ep}, G.PolicyCfg())
            z = dict(np.load(root / f"{ep.key}.npz"))
            gt = {t: ep._gt(t) for t in ep.scored_frames()}
            emp = G._empty_packed(hw)
            n_flick += len(c["flick_pos"])
            for trial in range(12):
                g = np.random.Generator(np.random.PCG64(trial * 31 + i))
                keep = g.random(T - 1) < (0.15 + 0.07 * trial)
                if trial == 0:
                    keep[:] = True
                if trial == 1:
                    keep[:] = False
                full = G.score_track(ep, [z["A_mask"][j] if keep[j] else emp for j in range(T - 1)], gt)
                comp = G._track_result(G._gate_summary(ep, c, keep))
                assert json.dumps(full, sort_keys=True, default=str) == json.dumps(comp, sort_keys=True, default=str), (i, trial)
                n_cmp += 1
            # every fixed policy's streamed metrics == the full scorer on its masks
            masks = G.policy_masks(z, [bool(np.count_nonzero(gt[t])) if t in gt else None for t in range(1, T)], None,
                                   G.PolicyCfg(), hw)
            for p, ms in masks.items():
                if p in G.GRU_POLICIES:
                    continue
                assert json.dumps(G.score_track(ep, ms, gt), sort_keys=True, default=str) == \
                    json.dumps(c["metrics"][p], sort_keys=True, default=str), p
        assert n_flick > 0
        RESULTS["compact_gate_parity"] = {"gate_comparisons": n_cmp, "flicker_pairs": n_flick}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cpu_streaming_merge_bit_identical_workers_and_legacy() -> None:
    import shutil

    root = TMP / f"g21_merge_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    try:
        m = G.DummyWindowModel(W=8, S=48)
        eps = [G.synthetic_episode(i, S=48, T_override=24 + 4 * (i % 3)) for i in range(8)]
        for ep in eps:
            G.save_episode_npz(root / f"{ep.key}.npz", ep, G.run_all_policies(m, ep, G.PolicyCfg(W=8)))
        eps += [fake_episode_npz(i, (72, 128), 30, root, n_rec=3, scored=tuple(range(1, 30, 2)) if i == 1 else None)
                for i in range(4)]
        cfg = G.PolicyCfg(W=8)
        r1 = G.merge_and_evaluate(root, eps, cfg, B=200, merge_workers=1)
        r8 = G.merge_and_evaluate(root, eps, cfg, B=200, merge_workers=8)
        assert _strip_workers(r1) == _strip_workers(r8)
        leg = G._legacy_merge_and_evaluate(root, eps, cfg, B=200)
        for k in leg["per_episode"]:
            for p, v in leg["per_episode"][k].items():
                assert json.dumps(v, sort_keys=True) == json.dumps(r1["per_episode"][k][p], sort_keys=True), (k, p)
        for fam, pols in G.LEGACY_POLICIES.items():
            for p in pols:
                for part in ("bootstrap", "walnut_pooled"):
                    assert json.dumps(leg["summary"][fam][part][p], sort_keys=True) == \
                        json.dumps(r1["summary"][fam][part][p], sort_keys=True), (fam, part, p)
            for kk in ("headroom_JF", "headroom_ci95", "headroom_significant", "oracle", "baseline"):
                assert leg["summary"][fam][kk] == r1["summary"][fam][kk]
        for kk in ("gru_cross_fit", "fold_recording_overlap", "regimes", "gt_reads_A_C", "zoom_counts", "missing", "n_episodes"):
            assert json.dumps(leg[kk], sort_keys=True, default=str) == json.dumps(r1[kk], sort_keys=True, default=str), kk
        RESULTS["streaming_merge_parity"] = {"episodes": r1["n_episodes"], "workers": [1, 8], "legacy_identical": True,
                                             "P0_gru_heldout": r1["p0_gru_heldout"]}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _merge_peak(root: Path, eps, workers: int, legacy: bool) -> int:
    import gc
    import tracemalloc

    gc.collect()
    tracemalloc.start()
    try:
        if legacy:
            G._legacy_merge_and_evaluate(root, eps, G.PolicyCfg(), B=50)
        else:
            G.merge_and_evaluate(root, eps, G.PolicyCfg(), B=50, merge_workers=workers)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_cpu_streaming_merge_low_ram_bound() -> None:
    """Peak traced memory of the streaming merge stays ~flat when the number of episodes quadruples (only
    `merge_workers` episodes are ever resident), while the legacy in-RAM merge grows with the episode count."""
    import shutil

    root4, root16 = TMP / f"g21_ram4_{os.getpid()}", TMP / f"g21_ram16_{os.getpid()}"
    for r in (root4, root16):
        shutil.rmtree(r, ignore_errors=True)
    try:
        hw, T = (180, 320), 36
        eps16 = [fake_episode_npz(i, hw, T, root16, n_rec=8) for i in range(16)]
        eps4 = [fake_episode_npz(i, hw, T, root4, n_rec=8) for i in range(4)]
        s4, s16 = _merge_peak(root4, eps4, 2, False), _merge_peak(root16, eps16, 2, False)
        l4, l16 = _merge_peak(root4, eps4, 1, True), _merge_peak(root16, eps16, 1, True)
        RESULTS["low_ram_traced_peak_bytes"] = {"streaming_w2": {"4ep": s4, "16ep": s16}, "legacy": {"4ep": l4, "16ep": l16}}
        assert s16 < 1.5 * s4, (s4, s16)
        assert l16 > 2.5 * l4 and s16 < 0.5 * l16, (l4, l16, s16)
    finally:
        for r in (root4, root16):
            shutil.rmtree(r, ignore_errors=True)


def test_cpu_p0_gru32_cal_fold_disjoint_and_no_heldout_leak() -> None:
    """GRU weights AND (tau_off, tau_on) of fold f are a function of the calibration fold only: corrupting the GT of
    every held-out episode leaves them bitwise unchanged (while held-out scores move); folds / inner folds disjoint."""
    import shutil

    root = TMP / f"g21_cal_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    try:
        eps = [fake_episode_npz(i, (60, 96), 34, root, n_rec=8) for i in range(16)]
        cfg = G.PolicyCfg()
        r = G.merge_and_evaluate(root, eps, cfg, B=200, merge_workers=4)
        ci = r["gru_cal_cross_fit"]
        for f in ci:
            assert not (set(f["cal_recordings"]) & set(f["eval_recordings"]))
            assert f["inner_folds"] == 2 and not any(f["inner_recording_overlap"]) and not f["in_sample_threshold_fallback"]
            assert f["tau_off"] <= f["tau_on"] and 0 < f["tau_off"] < 1
            assert f["cal_macro_JF"] >= f["cal_macro_JF_tau0p5"] - 1e-12 and f["cal_macro_JF"] >= f["cal_macro_JF_1d"] - 1e-12
            assert f["heldout_auroc"] is not None and f["cal_oof_auroc"] is not None
        ev0 = set(ci[0]["eval_recordings"])
        bad = [dataclasses.replace(e, _gt=(lambda t, e=e: ~e._gt(t))) if e.recording_id in ev0 else e for e in eps]
        r2 = G.merge_and_evaluate(root, bad, cfg, B=200, merge_workers=4)
        c0, c0b = ci[0], r2["gru_cal_cross_fit"][0]
        for kk in ("gru_state_sha256", "tau_off", "tau_on", "tau_1d", "cal_macro_JF", "cal_macro_JF_1d"):
            assert c0[kk] == c0b[kk], kk
        ev0_keys = [e.key for e in eps if e.recording_id in ev0]
        assert any(r["per_episode"][k]["P0_gru32_cal"]["J_and_F"] != r2["per_episode"][k]["P0_gru32_cal"]["J_and_F"] for k in ev0_keys)
        RESULTS["p0_gru32_cal"] = {"folds": [{kk: f[kk] for kk in ("tau_off", "tau_on", "tau_1d", "cal_macro_JF", "cal_macro_JF_tau0p5",
                                                                   "cal_oof_auroc", "heldout_auroc", "heldout_gate_keep_rate")} for f in ci],
                                   "heldout": r["p0_gru_heldout"]}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _ref_hysteresis(p, off, on):
    st, out = True, []
    for v in p:
        st = (v >= off) if st else (v >= on)
        out.append(st)
    return np.asarray(out)


def test_cpu_hysteresis_threshold_search_and_online_gate_causal() -> None:
    g = np.random.Generator(np.random.PCG64(3))
    p = g.random(50)
    for off, on in ((0.3, 0.7), (0.5, 0.5), (0.1, 0.9), (0.0, 1.0)):
        assert np.array_equal(G.hysteresis_keep(p, off, on)[0], _ref_hysteresis(p, off, on))
    assert np.array_equal(G.hysteresis_keep(p, 0.4, 0.4)[0], p >= 0.4)
    # threshold search == brute force over the grid (independent scalar reference)
    comps, ds, probs = [], [], []
    for i in range(6):
        n = 20
        vis = g.random(n) > 0.3
        comps.append({"idx": list(range(1, n + 1)), "j_base": np.where(vis, g.uniform(0.4, 0.9, n), 0.0),
                      "f_base": np.where(vis, g.uniform(0.4, 0.9, n), 0.0), "j_emp": np.where(vis, 0.0, 1.0),
                      "f_emp": np.where(vis, 0.0, 1.0)})
        ds.append("a" if i < 3 else "b")
        probs.append(np.clip(np.where(vis, 0.7, 0.3) + g.normal(0, 0.2, n), 0, 1))
    grid = (0.2, 0.35, 0.5, 0.65, 0.8)
    th = G.calibrate_p0_thresholds(comps, ds, probs, grid)
    best, best_pair = -1.0, None
    for a in grid:
        for b in grid:
            if a > b:
                continue
            per = {}
            for c, d_, pr in zip(comps, ds, probs):
                k = _ref_hysteresis(pr, a, b)
                per.setdefault(d_, []).append((float(np.mean(np.where(k, c["j_base"], c["j_emp"]))),
                                               float(np.mean(np.where(k, c["f_base"], c["f_emp"])))))
            obj = float(np.mean([0.5 * (np.mean([x[0] for x in v]) + np.mean([x[1] for x in v])) for _d, v in sorted(per.items())]))
            if obj > best + 1e-12:
                best, best_pair = obj, (a, b)
    assert (th["tau_off"], th["tau_on"]) == best_pair and abs(th["cal_macro_JF"] - best) < 1e-12, (th, best_pair, best)
    # online gate: features == offline, p == offline GRU (fp32), causal on the dummy model + leaky negative control
    m = G.DummyWindowModel(W=16, S=64)
    ep = G.synthetic_episode(1, S=64, T_override=60)
    torch.manual_seed(0)
    gru = G.GRUPresence()
    rec = G.run_episode(m, ep, G.PolicyCfg(W=16, mem="spread", zoom=False), p0_gate=G.GRUPresenceGate(gru, 0.45, 0.55))
    on = np.stack([G.gru_frame_features(rec["occ"][i], rec["area"][i], rec["peak"][i], rec["fgconf"][i], rec["cadj"][i],
                                        rec["p_hmm"][i], rec["q"][i], ep.orig_hw) for i in range(ep.T - 1)])
    zfake = {f"A_{k}": np.asarray(rec[k], dtype=np.float64) for k in ("occ", "area", "peak", "fgconf", "cadj", "p_hmm", "q")}
    zfake["A_mask"] = np.stack(rec["mask"])
    off_feats = G.gru_features(zfake)
    assert np.array_equal(on, off_feats)
    p_off = G._gru_predict(gru, off_feats)
    assert float(np.abs(np.asarray(rec["gru_p"]) - p_off).max()) < 1e-6
    ps = np.asarray(rec["gru_p"])
    gate = G.GRUPresenceGate(gru, float(np.quantile(ps, 0.4)), float(np.quantile(ps, 0.6)))
    r = G.p0cal_leak_check(m, ep, 30, gate, G.PolicyCfg(W=16))
    assert r["pass"], {k: v for k, v in r.items()}
    orig_w, orig_run = G._window, G.run_episode
    cur: dict[str, Any] = {}

    def run_spy(model, e, cfg, **kw):
        cur["ep"] = e
        return orig_run(model, e, cfg, **kw)

    def leaky(prompt_u8, bank, cur_u8, W):
        seq = orig_w(prompt_u8, bank, cur_u8, W)
        seq[1] = cur["ep"].frame(cur["ep"].T - 1)
        return seq

    G._window, G.run_episode = leaky, run_spy
    try:
        r2 = G.p0cal_leak_check(m, ep, 30, gate, G.PolicyCfg(W=16))
    finally:
        G._window, G.run_episode = orig_w, orig_run
    assert not r2["bit_identical_upto_t"]
    RESULTS["p0cal_cpu_leak"] = {k: v for k, v in r.items() if k != "fields"}


# ---------------------------------------------------------------------------------------------------------------


def _run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_") and callable(globals()[n])]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS})
    return 1 if fails else 0


def _g21_files_sha256() -> dict[str, str]:
    import hashlib
    fs = ("g19_counterfactual_oracle_probe.py", "test_g19_counterfactual_oracle_probe.py", "g20_mem_grpo_controller.py",
          "test_g20_mem_grpo_controller.py")
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in fs if (_HERE / f).exists()}


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": G.files_sha256(), "g21a1_files_sha256": _g21_files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
           "host": os.uname().nodename, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    p.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))


def gates(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    model = G.H4K4WindowModel(dev, W=a.window, S=a.img, compile_=bool(a.compile))
    # active P1 admission thresholds for the gates (random-init weights predict ~80% foreground -> q == 0, and
    # sigmoid(occ) ~ 0.51): tau_occ = median sigmoid(occ) of the calibration shards, tau_q = 0 -> ~half the frames
    # are written, so the gated write + bounded-eviction path is exercised (coordinator #2703)
    cfg = G.PolicyCfg(W=a.window, tau_occ=float(a.gate_tau_occ), tau_q=float(a.gate_tau_q))
    res: dict[str, Any] = {"build": {k: v for k, v in model.info.items() if k != "ema_alias"}, "window": a.window, "img": a.img}
    try:
        ep60 = G.synthetic_episode(int(a.leak_ep60), S=a.img, T_override=60)
        ep200 = G.synthetic_episode(int(a.leak_ep200), S=a.img, T_override=200)
        res["causal_leak_60f_t30"] = G.causal_leak_check(model, ep60, 30, cfg)
        print("[g19] leak60", json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "fields"}) for k, v in res["causal_leak_60f_t30"].items()}), flush=True)
        res["causal_leak_200f_t100"] = G.causal_leak_check(model, ep200, 100, cfg)
        print("[g19] leak200 pass", res["causal_leak_200f_t100"]["pass"], flush=True)
        res["vram_200f"] = G.vram_drift_check(model, ep200, cfg, dev)
        print("[g19] vram", json.dumps(res["vram_200f"]), flush=True)
    finally:
        model.close()
    fails = [k for k in ("causal_leak_60f_t30", "causal_leak_200f_t100", "vram_200f") if not res[k]["pass"]]
    res["fails"] = fails
    return res


def merge(a: Any) -> dict[str, Any]:
    import shutil

    eps = G.build_episodes(a)
    dirs = [Path(d) for d in a.merge_shards.split(",") if d]
    union = Path(a.out_dir) / f"merged_{os.getpid()}"
    shutil.rmtree(union, ignore_errors=True)
    union.mkdir(parents=True)
    src: dict[str, str] = {}
    want = {f"{e.key.replace('/', '__')}.npz" for e in eps}
    for d in dirs:
        for f in sorted(d.glob("*.npz")):
            if f.name not in want:
                continue
            assert f.name not in src, f"episode {f.name} produced by two shards ({src[f.name]}, {d})"
            src[f.name] = str(d)
            os.symlink(f.resolve(), union / f.name)
    t0 = time.perf_counter()
    try:
        r = G.merge_and_evaluate(union, eps, G.PolicyCfg(W=a.window), B=int(a.bootstrap), merge_workers=int(a.merge_workers),
                                 save_gru_dir=Path(a.save_gru_dir) if a.save_gru_dir else None)
        r["subset"] = getattr(a, "subset", "")
        r["merge_wall_s"] = round(time.perf_counter() - t0, 2)
        r["peak_rss_bytes"] = _vm_hwm_bytes()
    finally:
        shutil.rmtree(union, ignore_errors=True)
    r["shard_dirs"] = [str(d) for d in dirs]
    r["npz_sha256"] = {n: __import__("hashlib").sha256(Path(s, n).read_bytes()).hexdigest() for n, s in sorted(src.items())}
    r["fails"] = (["missing episodes"] if r["missing"] else []) + (["fold overlap"] if any(r["fold_recording_overlap"]) else [])
    return r


def parity(a: Any) -> dict[str, Any]:
    d = json.loads(Path(a.json).read_text())
    x, y = d[a.key_a]["result"], d[a.key_b]["result"]
    def strip(r):
        return {k: v for k, v in r.items() if k not in ("shard_dirs", "npz_sha256")}
    same_npz_content = None
    res = {"per_episode_identical": json.dumps(x["per_episode"], sort_keys=True) == json.dumps(y["per_episode"], sort_keys=True),
           "summary_and_bootstrap_identical": json.dumps(x["summary"], sort_keys=True) == json.dumps(y["summary"], sort_keys=True),
           "everything_identical": json.dumps(strip(x), sort_keys=True, default=str) == json.dumps(strip(y), sort_keys=True, default=str),
           "n_episodes": [x["n_episodes"], y["n_episodes"]],
           "npz_bytes_identical_episodes": sum(int(x["npz_sha256"][k] == y["npz_sha256"].get(k)) for k in x["npz_sha256"]),
           "compared": [a.key_a, a.key_b], "subsets": [x.get("subset"), y.get("subset")]}
    del same_npz_content
    res["fails"] = [k for k in ("per_episode_identical", "summary_and_bootstrap_identical", "everything_identical") if not res[k]]
    return res


def _diff_paths(x: Any, y: Any, path: str = "", out: list | None = None, limit: int = 50) -> list:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                out.append(f"{path}/{k} (missing on one side)")
            else:
                _diff_paths(x[k], y[k], f"{path}/{k}", out, limit)
    elif json.dumps(x, sort_keys=True, default=str) != json.dumps(y, sort_keys=True, default=str):
        out.append(path)
    return out


def frozen_parity(a: Any) -> dict[str, Any]:
    """New streaming merge sections vs the FROZEN G19-A v1 merge (`a9bf2071` JSON) on the v1 menu: per-episode metrics,
    per-policy bootstrap rows, Walnut pooling, GRU cross-fit, headroom.  Only `frac_of_headroom` of a non-positive
    headroom may differ (the G19-A P3 fix: now None)."""
    frozen = json.loads(Path(a.frozen_json).read_text())[a.frozen_key]["result"]
    d = json.loads(Path(a.json).read_text())
    res: dict[str, Any] = {"frozen": f"{a.frozen_json}:{a.frozen_key}", "compared": []}
    fails = []
    for key in a.new_keys.split(","):
        new = d[key]["result"]
        diffs = []
        for k in frozen["per_episode"]:
            for p, v in frozen["per_episode"][k].items():
                diffs += _diff_paths(v, new["per_episode"][k][p], f"per_episode/{k}/{p}")
        for fam, pols in G.LEGACY_POLICIES.items():
            for p in pols:
                for part in ("bootstrap", "walnut_pooled"):
                    diffs += _diff_paths(frozen["summary"][fam][part][p], new["summary"][fam][part][p], f"summary/{fam}/{part}/{p}")
            for kk in ("headroom_JF", "headroom_ci95", "headroom_significant", "oracle", "baseline"):
                diffs += _diff_paths(frozen["summary"][fam][kk], new["summary"][fam][kk], f"summary/{fam}/{kk}")
            for p, v in frozen["summary"][fam]["captured"].items():
                diffs += _diff_paths(v, new["summary"][fam]["captured"][p], f"summary/{fam}/captured/{p}")
        for kk in ("gru_cross_fit", "fold_recording_overlap", "regimes", "gt_reads_A_C", "zoom_counts", "missing", "n_episodes", "recordings"):
            diffs += _diff_paths(frozen[kk], new[kk], kk)
        allowed = [x for x in diffs if x.endswith("/frac_of_headroom") and
                   not (frozen["summary"][x.split("/")[1]]["headroom_JF"] > 0 and frozen["summary"][x.split("/")[1]]["headroom_significant"])]
        bad = [x for x in diffs if x not in allowed]
        res["compared"].append({"key": key, "n_diffs": len(diffs), "allowed_frac_of_headroom_P3_fix": allowed, "unexpected": bad})
        if bad:
            fails.append(key)
    if len(a.new_keys.split(",")) > 1:
        ks = a.new_keys.split(",")
        strip = {k: {kk: v for kk, v in d[k]["result"].items() if kk not in ("merge_workers", "merge_wall_s", "peak_rss_bytes", "shard_dirs")}
                 for k in ks}
        res["workers_bit_identical"] = all(json.dumps(strip[k], sort_keys=True, default=str) == json.dumps(strip[ks[0]], sort_keys=True, default=str) for k in ks)
        if not res["workers_bit_identical"]:
            fails.append("workers differ")
    res["fails"] = fails
    return res


def gates_p0cal(a: Any) -> dict[str, Any]:
    """Real 400M H4-K4 (W=16): online `P0_gru32_cal` (GRU + calibrated thresholds saved by the merge, fold 0) causal
    leak 60f@30 / 200f@100 and 200f VRAM drift (P1 = spread, P2 = off)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    ck = torch.load(a.gru_ckpt, map_location="cpu", weights_only=False)
    gru = G.GRUPresence()
    gru.load_state_dict(ck["state_dict"])
    gate = G.GRUPresenceGate(gru, ck["tau_off"], ck["tau_on"])
    model = G.H4K4WindowModel(dev, W=a.window, S=a.img)
    cfg = G.PolicyCfg(W=a.window)
    res: dict[str, Any] = {"gru_ckpt": a.gru_ckpt, "gru_state_sha256": G.gru_state_sha(gru), "tau_off": ck["tau_off"],
                           "tau_on": ck["tau_on"], "fold": ck["fold"]}
    try:
        ep60 = G.synthetic_episode(int(a.leak_ep60), S=a.img, T_override=60)
        res["leak_60f_t30"] = G.p0cal_leak_check(model, ep60, 30, gate, cfg)
        print("[g21] p0cal leak60", json.dumps({k: v for k, v in res["leak_60f_t30"].items() if k != "fields"}), flush=True)
        # same weights, ACTIVE thresholds: 25% / 50% quantiles of p over frames 1..t of the clean 60f episode (constants
        # fixed before the check; frames <= t are identical in both runs) so the hysteresis switches state inside 1..t
        ps = np.asarray(G.run_episode(model, ep60, dataclasses.replace(cfg, mem="spread", zoom=False), p0_gate=gate)["gru_p"])[:30]
        act = G.GRUPresenceGate(gru, float(np.quantile(ps, 0.25)), float(np.quantile(ps, 0.5)))
        res["leak_60f_t30_active_taus"] = G.p0cal_leak_check(model, ep60, 30, act, cfg)
        print("[g21] p0cal leak60 active", json.dumps({k: v for k, v in res["leak_60f_t30_active_taus"].items() if k != "fields"}), flush=True)
        ep200 = G.synthetic_episode(int(a.leak_ep200), S=a.img, T_override=200)
        res["leak_200f_t100"] = G.p0cal_leak_check(model, ep200, 100, gate, cfg)
        print("[g21] p0cal leak200", json.dumps({k: v for k, v in res["leak_200f_t100"].items() if k != "fields"}), flush=True)
        res["vram_200f"] = G.p0cal_vram_check(model, ep200, gate, cfg, dev)
        print("[g21] p0cal vram", json.dumps(res["vram_200f"]), flush=True)
    finally:
        model.close()
    res["fails"] = [k for k in ("leak_60f_t30", "leak_60f_t30_active_taus", "leak_200f_t100", "vram_200f") if not res[k]["pass"]]
    if res["leak_60f_t30_active_taus"]["gate_transitions_upto_t"] == 0:
        res["fails"].append("active-tau gate never switched inside 1..t")
    return res


def _vm_hwm_bytes() -> int:
    """Peak RSS of THIS process image (`VmHWM`; unlike `ru_maxrss` it is not inherited across fork / exec)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return -1


def _ram_child(root: str, n: int, hw: tuple[int, int], T: int, workers: int, legacy: bool, q: Any) -> None:
    eps = [fake_episode_npz(i, hw, T, None, n_rec=12) for i in range(n)]
    t0 = time.perf_counter()
    base = _vm_hwm_bytes()
    if legacy:
        r = G._legacy_merge_and_evaluate(Path(root), eps, G.PolicyCfg(), B=200)
    else:
        r = G.merge_and_evaluate(Path(root), eps, G.PolicyCfg(), B=200, merge_workers=workers)
    q.put({"peak_rss_bytes": _vm_hwm_bytes(), "rss_before_merge_bytes": base,
           "wall_s": round(time.perf_counter() - t0, 1), "n_episodes": r["n_episodes"],
           "per_episode_sha": __import__("hashlib").sha256(json.dumps({k: {p: v for p, v in pe.items() if p in sum(G.LEGACY_POLICIES.values(), ())}
                                                                        for k, pe in r["per_episode"].items()}, sort_keys=True).encode()).hexdigest()})


def merge_ram(a: Any) -> dict[str, Any]:
    """Native-1080p RSS gate (CPU, model-free G19-A-format NPZs): streaming merge peak RSS with 16 workers vs the legacy
    in-RAM merge, each in a fresh `spawn` child (its own `VmHWM`); per-episode metrics must agree."""
    import multiprocessing as mp
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    hw, n, T = (1080, 1920), int(a.ram_episodes), int(a.ram_frames)
    root = Path(a.out_dir) / f"ram1080_{os.getpid()}"
    shutil.rmtree(root, ignore_errors=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i: fake_episode_npz(i, hw, T, root, n_rec=12), range(n)))
    gen_s = round(time.perf_counter() - t0, 1)
    ctx = mp.get_context("spawn")
    out: dict[str, Any] = {"orig_hw": list(hw), "episodes": n, "frames": T, "gen_s": gen_s,
                           "npz_bytes": int(sum(f.stat().st_size for f in root.glob("*.npz")))}
    try:
        for name, legacy, w in (("streaming_w16", False, 16), ("legacy_in_ram", True, 1)):
            if legacy and not a.ram_legacy:
                continue
            q = ctx.Queue()
            p = ctx.Process(target=_ram_child, args=(str(root), n, hw, T, w, legacy, q))
            p.start()
            out[name] = q.get()
            p.join()
            print("[g21] merge_ram", name, json.dumps(out[name]), flush=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    out["rss_bound_bytes"] = 4 * 1024 ** 3
    fails = [] if out["streaming_w16"]["peak_rss_bytes"] < out["rss_bound_bytes"] else ["streaming RSS >= 4 GiB"]
    if "legacy_in_ram" in out and out["legacy_in_ram"]["per_episode_sha"] != out["streaming_w16"]["per_episode_sha"]:
        fails.append("streaming != legacy per-episode metrics")
    out["fails"] = fails
    return out


def kernels(_a: Any) -> dict[str, Any]:
    import re

    src = (Path(G.__file__)).read_text()
    pats = (r"@triton\.jit", r"@gluon\.jit", r"\bload_inline\b", r"\bcpp_extension\b", r"(?<![A-Za-z_.])tl\.load\b",
            r"__global__", r"^\s*import triton", r"^\s*from triton")
    found = [p for p in pats if re.search(p, src, flags=re.M)]
    return {"custom_kernel_markers": found, "pure_torch": not found, "fails": ["custom kernel"] if found else []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "shard", "merge", "gates", "parity", "kernels", "frozen_parity", "gates_p0cal", "merge_ram"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out-dir", default=str(TMP / "g19_shards"))
    ap.add_argument("--merge-shards", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--data-root", default="")
    ap.add_argument("--datasets", default="davis2017")
    ap.add_argument("--val-manifest", default="", help="Walnut val_videos.json (SHA-256 firewall); default: Walnut repo path")
    ap.add_argument("--val-blocklist", default="")
    ap.add_argument("--n-episodes", type=int, default=96)
    ap.add_argument("--t-min", type=int, default=60)
    ap.add_argument("--t-max", type=int, default=200)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--key-a", default="merge_2shard_parity16")
    ap.add_argument("--key-b", default="merge_1of1_parity16")
    ap.add_argument("--subset", default="", help="parityN: deterministic stratified N-episode parity subset")
    ap.add_argument("--tau-occ", type=float, default=0.5)
    ap.add_argument("--tau-q", type=float, default=0.25)
    ap.add_argument("--gate-tau-occ", type=float, default=0.5086)
    ap.add_argument("--gate-tau-q", type=float, default=0.0)
    ap.add_argument("--leak-ep60", type=int, default=5)
    ap.add_argument("--leak-ep200", type=int, default=29)
    ap.add_argument("--merge-workers", type=int, default=16, help="streaming merge ThreadPoolExecutor workers")
    ap.add_argument("--save-gru-dir", default="", help="merge: save the P0_gru32_cal GRU + thresholds per fold")
    ap.add_argument("--gru-ckpt", default="", help="gates_p0cal: P0_gru32_cal checkpoint written by --save-gru-dir")
    ap.add_argument("--frozen-json", default="")
    ap.add_argument("--frozen-key", default="merge_2shard")
    ap.add_argument("--new-keys", default="")
    ap.add_argument("--ram-episodes", type=int, default=32)
    ap.add_argument("--ram-frames", type=int, default=200)
    ap.add_argument("--ram-legacy", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    if a.mode == "shard" and a.shard == "auto":          # 2-node launcher: RANK / WORLD_SIZE pick the shard
        a.shard = f"{int(os.environ.get('RANK', '0'))}/{int(os.environ.get('WORLD_SIZE', '1'))}"
    fn = {"shard": G.run_shard, "merge": merge, "gates": gates, "parity": parity, "kernels": kernels,
          "frozen_parity": frozen_parity, "gates_p0cal": gates_p0cal, "merge_ram": merge_ram}[a.mode]
    r = fn(a)
    if a.mode == "shard":
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / f"shard_{a.shard.replace('/', 'of')}.json").write_text(json.dumps({**r, "files_sha256": G.files_sha256()}, indent=1))
        a.json = a.json if int(os.environ.get("RANK", "0")) == 0 else None
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g19] {a.mode} done fails={r.get('fails') if isinstance(r, dict) else None}", flush=True)
    sys.exit(1 if isinstance(r, dict) and r.get("fails") else 0)
