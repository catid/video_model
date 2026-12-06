#!/usr/bin/env python3
"""Tests + acceptance gates for Task G22-A (Split-Bank memory + strictly post-fusion P0 / jgeom + Bayes-J&F).

Modes:
  cpu  [--json OUT]   CPU tests (deterministic G19-A dummy window model): config validation + edge cases, bank
                      invariants, exact parity of the k_occ=0 / always-visible corners with the G19-A `gated` / `spread`
                      banks, causal leak, 200f long-occlusion anchor retention, post-fusion stage guard, exact 1-D
                      reduction to G21-A1 `GRUPresenceGate`, nested 2-D hysteresis, jgeom, Bayes-J&F vs the slow FP64
                      reference (+ edge cases), TTA bitwise vs Walnut `_forward_windows_tta_batch`, adversarial OOD
                      1.25x-crop veto, hygiene
  gpu  --json OUT     real 400M H4-K4 (W=16, 512^2, G20-A head, G21-A1 P0_gru32_cal checkpoint): causal leak 60f@30 /
                      200f@100 (+ 4-view 60f@30), 200f / 80f-gap anchor retention vs spread / gated, 200f VRAM drift,
                      ms/frame + ms/100f overhead (1x and hflip_ms640 4-view), adversarial 4-view OOD crop veto
  kernels [--json OUT]  static scan: no custom Triton / CUDA / inline-extension kernel in the G22-A module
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
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src"), str(_REPO / "b300_400m_scratch" / "results_vos")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g19_counterfactual_oracle_probe as G19  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab import g22_split_bank_post_fusion_p0 as G  # noqa: E402

EVS = G.EVS
RESULTS: dict[str, Any] = {}
GRU_CKPT = "/home/catid/gb300_runs/alf_128m/cache/tmp_g21a1/final/gru_cal/p0_gru32_cal_fold0.pt"
CUE_THR = 0.5                                        # pre-registered: visible iff matching chroma >= 50% of the prompt area


def _cue_vis(f: dict[str, Any]) -> bool:
    return G.prompt_colour_cue(f["prompt_u8"], f["prompt_mask"], f["frame_u8"]) >= CUE_THR


def _always(_f: dict[str, Any]) -> bool:
    return True


def _small_gru(seed: int = 3) -> G19.GRUPresence:
    torch.manual_seed(seed)
    return G19.GRUPresence().eval()


# ----------------------------------------------------------------------------------------------------------- bank
def test_cpu_cfg_validation_and_edges() -> None:
    ok = [G.SplitBankCfg(W=3, k_vis=1, k_occ=0), G.SplitBankCfg(W=3, k_vis=0, k_occ=1), G.SplitBankCfg(W=16, k_vis=14, k_occ=0),
          G.SplitBankCfg(W=16, k_vis=0, k_occ=14), G.SplitBankCfg(W=16, k_vis=8, k_occ=6)]
    bad = [dict(W=2, k_vis=0, k_occ=0), dict(W=16, k_vis=9, k_occ=6), dict(W=16, k_vis=-1, k_occ=2), dict(W=16, k_vis=0, k_occ=0),
           dict(W=16, k_vis=2.0, k_occ=2), dict(W=16, k_vis=True, k_occ=2), dict(W=16, k_vis=2, k_occ=2, tau_occ=float("nan"))]
    for kw in bad:
        try:
            G.SplitBankCfg(**kw)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"accepted invalid cfg {kw}")
    b = G.SplitBank(G.SplitBankCfg(W=16, k_vis=4, k_occ=3))
    b.write(G19.MemSlot(1, torch.zeros(1), 0, 0, 0), True)
    for t in (1, 0, -3):
        try:
            b.write(G19.MemSlot(t, torch.zeros(1), 0, 0, 0), True)
        except ValueError:
            continue
        raise AssertionError(f"non-increasing t={t} accepted")
    RESULTS["cfg"] = {"valid": len(ok), "rejected": len(bad)}


def _ref_bank(flags: list[bool], k_vis: int, k_occ: int) -> list[list[int]]:
    """Independent re-implementation of the Split-Bank state (banks before each frame t = 1..T)."""
    vis: list[int] = []
    out: list[list[int]] = []
    hist: list[int] = []
    for t, f in enumerate(flags, start=1):
        occ_ctx = [s for s in hist if s not in vis][-k_occ:] if k_occ else []
        out.append(sorted(set(vis) | set(occ_ctx)))
        if f and k_vis:
            cand = vis + [t]
            if len(cand) > k_vis:
                recs = [EVS.PastFrameRecord(frame_idx=s, fed_pos=s, frame_u8=torch.zeros(1), q_score=0.0, occ_prob=0.0,
                                            pred_area_in=0) for s in cand]
                cand = [cand[i] for i in EVS.select_memory_indices(recs, max_mem=k_vis, policy="spread")]
            vis = cand
        hist.append(t)
    return out


def test_cpu_bank_invariants_vs_reference() -> None:
    rng = np.random.Generator(np.random.PCG64(5))
    n_cases = 0
    for W, kv, ko in ((16, 8, 6), (16, 14, 0), (16, 0, 14), (8, 3, 3), (3, 1, 0), (3, 0, 1), (5, 2, 1), (16, 1, 13)):
        cfg = G.SplitBankCfg(W=W, k_vis=kv, k_occ=ko)
        for p_vis in (0.0, 0.3, 0.8, 1.0):
            flags = [bool(x) for x in rng.random(220) < p_vis]
            b = G.SplitBank(cfg)
            got = []
            for t, f in enumerate(flags, start=1):
                bk = [s.t for s in b.slots()]
                got.append(bk)
                assert bk == sorted(set(bk)) and all(0 < s < t for s in bk) and len(bk) <= W - 2, (W, kv, ko, t, bk)
                occ = [s.t for s in b.occ_context()]
                assert not set(occ) & {s.t for s in b.vis} and len(occ) <= ko and len(b.vis) <= kv
                win = b.window(torch.full((1,), 0), torch.full((1,), t))
                assert len(win) == W
                b.write(G19.MemSlot(t, torch.full((1,), t), 0.0, 0.0, 0), f)
            assert got == _ref_bank(flags, kv, ko), (W, kv, ko, p_vis)
            n_cases += 1
    RESULTS["bank_reference_cases"] = n_cases


def test_cpu_corner_parity_with_g19_gated_and_spread() -> None:
    """k_occ = 0, k_vis = W-2 with the G19-A rule == G19-A `gated` bank; with every frame visible == `spread`."""
    m = G19.DummyWindowModel(W=16, S=64)
    ep = G19.synthetic_episode(2, S=64, T_override=60)
    for mem, vis_fn, tau_occ, tau_q in (("gated", None, 0.5, 0.25), ("gated", None, 0.62, 0.0), ("spread", _always, 0.5, 0.25)):
        g = G19.run_episode(m, ep, G19.PolicyCfg(W=16, mem=mem, zoom=False, tau_occ=tau_occ, tau_q=tau_q))
        s = G.run_split_bank_episode(m, ep, G.SplitBankCfg(W=16, k_vis=14, k_occ=0, tau_occ=tau_occ, tau_q=tau_q), vis_fn=vis_fn)
        assert s["bank"][1:] == g["bank"][:-1], mem                       # bank before t+1 == G19 bank after t
        assert all(np.array_equal(x, y) for x, y in zip(s["mask"], g["mask"])) and s["occ"] == g["occ"] and s["q"] == g["q"]
        if mem == "gated":
            assert s["visible"] == g["written"]
    RESULTS["g19_corner_parity"] = True


def test_cpu_causal_leak_split_bank_and_post() -> None:
    m = G19.DummyWindowModel(W=16, S=64)
    gru = _small_gru()
    cfg = G.SplitBankCfg(W=16, k_vis=8, k_occ=6, tau_occ=0.5, tau_q=0.3)
    out = {}
    for name, ep, t in (("60f@30", G19.synthetic_episode(5, S=64, T_override=60), 30),
                        ("200f@100", G19.synthetic_episode(29, S=64, T_override=200), 100)):
        mk = lambda: G.PostFusionP0BayesWrapper("gru32_cal", stage="single_1x", gru=gru, tau_off=0.45, tau_on=0.55, bayes=True)  # noqa: E731
        r = G.split_bank_leak_check(m, ep, t, cfg, make_post=mk)
        assert r["pass"], {k: v for k, v in r.items() if k != "fields"} | {"fields": r["fields"]}
        assert 0.0 < r["visible_rate_upto_t"] < 1.0, r["visible_rate_upto_t"]
        out[name] = {k: v for k, v in r.items() if k != "fields"}
    # TTA (4-view, dummy run_view) + jgeom + vp cue through the fused aux
    tm = G.TTAWindowModel(_dummy_run_view, S=64, tta="hflip_ms640")
    mk = lambda: G.PostFusionP0BayesWrapper("gru32_cal_with_vp", stage="post_fusion", gru=gru, tau_off=0.45, tau_on=0.55,  # noqa: E731
                                            vp_off=0.5, vp_on=0.6, bayes=True)
    r = G.split_bank_leak_check(tm, G19.synthetic_episode(5, S=64, T_override=40), 20, cfg, make_post=mk, pre_occ=tm.last_pre_occ)
    assert r["pass"], r
    out["tta_40f@20"] = {k: v for k, v in r.items() if k != "fields"}
    RESULTS["cpu_causal_leak"] = out


def test_cpu_long_occlusion_anchor_retention() -> None:
    S, gap = 64, (60, 140)
    ep = G.long_occlusion_episode(3, T=200, gap=gap, S=S)
    vis = [bool(np.count_nonzero(ep._gt(t))) for t in range(ep.T)]
    assert all(vis[:gap[0]]) and not any(vis[gap[0]:gap[1]]) and all(vis[gap[1]:]), "scene must be one clean 80f gap"
    m = G19.DummyWindowModel(W=16, S=S)
    res = {}
    arms = {"split_k8_6": (G.SplitBankCfg(W=16, k_vis=8, k_occ=6), _cue_vis),
            "spread": (G.SplitBankCfg(W=16, k_vis=14, k_occ=0), _always),
            "gated": (G.SplitBankCfg(W=16, k_vis=14, k_occ=0), _cue_vis)}
    for name, (cfg, vf) in arms.items():
        r = G.run_split_bank_episode(m, ep, cfg, vis_fn=vf)
        cue_acc = float(np.mean([bool(_cue_vis({"prompt_u8": ep.frame(0), "prompt_mask": ep.prompt_mask, "frame_u8": ep.frame(t)})) == vis[t]
                                 for t in range(1, ep.T)]))
        res[name] = {**G.anchor_retention(ep, r["bank"], gap, k_recent=6), "cue_vs_gt_accuracy": cue_acc}
    sp, ga, sb = res["spread"], res["gated"], res["split_k8_6"]
    assert sb["min_clean_pre_during_gap"] >= 8 and sb["recent_context_all_gap_frames"], sb
    assert sb["clean_pre_at_first_reappearance"] >= 8
    assert sp["min_clean_pre_during_gap"] < sb["min_clean_pre_during_gap"] and sp["max_in_gap_slots_at_reappearance"] > 6, sp
    assert not ga["recent_context_all_gap_frames"] and ga["max_staleness_during_gap"] >= 70, ga
    # 50f / 80f / 150f gaps: the split bank keeps >= k_vis clean anchors and <= k_occ hidden-object frames whatever the
    # gap length; incremental spread eviction keeps fewer clean anchors and fills ~half the bank with hidden frames
    sweep = {}
    for g0, g1, T in ((60, 110, 170), (60, 140, 200), (60, 210, 270)):
        e = G.long_occlusion_episode(3, T=T, gap=(g0, g1), S=S)
        row = {}
        for name, (cfg, vf) in (("split_k8_6", arms["split_k8_6"]), ("spread", arms["spread"])):
            rr = G.run_split_bank_episode(m, e, cfg, vis_fn=vf)
            ar = G.anchor_retention(e, rr["bank"], (g0, g1), k_recent=6)
            row[name] = {"min_clean_pre_during_gap": ar["min_clean_pre_during_gap"],
                         "max_in_gap_slots_reappearance_8f": ar["max_in_gap_slots_at_reappearance"]}
        sweep[f"gap{g1 - g0}"] = row
    for r in sweep.values():
        assert r["split_k8_6"]["min_clean_pre_during_gap"] >= 8 >= r["spread"]["min_clean_pre_during_gap"] + 1, sweep
        assert r["split_k8_6"]["max_in_gap_slots_reappearance_8f"] <= 6 < r["spread"]["max_in_gap_slots_reappearance_8f"], sweep
    res["gap_sweep"] = sweep
    RESULTS["cpu_long_occlusion"] = res


# ------------------------------------------------------------------------------------------------------ P0 wrapper
def test_cpu_stage_guard_and_policy_validation() -> None:
    gru = _small_gru()
    for st in ("pre_fusion", "pre_fusion_crop_1.25x", "per_view", "", None):
        try:
            G.PostFusionP0BayesWrapper("jgeom", stage=st)                 # type: ignore[arg-type]
        except ValueError as e:
            assert "post-fusion" in str(e) or "post_fusion" in str(e)
            continue
        raise AssertionError(f"stage {st!r} accepted")
    for kw in (dict(policy="gru32_cal"), dict(policy="bogus", gru=gru), dict(policy="jgeom", jgeom_tau=1.5)):
        try:
            G.PostFusionP0BayesWrapper(stage="post_fusion", **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    w = G.PostFusionP0BayesWrapper("jgeom", stage="post_fusion")
    try:
        w.decide({"occ_p": 0.9, "p_vp": None}, (8, 8))
    except ValueError:
        pass
    else:
        raise AssertionError("jgeom without p_vp accepted")
    for kw in (dict(g_off=0.6, g_on=0.5), dict(g_off=0.2, g_on=0.5, v_off=0.7, v_on=0.6), dict(g_off=0.2, g_on=0.5, v_off=0.3)):
        try:
            G.Hysteresis2D(**kw)
        except ValueError:
            continue
        raise AssertionError(kw)


def _feat_stream(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for t in range(n):
        occ = float(rng.normal(0.0, 3.0))
        out.append({"t": t + 1, "occ": occ, "occ_p": G._sigmoid(occ), "area": int(rng.integers(0, 4000)),
                    "peak": float(rng.random()), "fgconf": float(rng.random()), "cadj": float(rng.random()),
                    "p_hmm": float(rng.random()), "q": float(rng.random()), "p_vp": float(rng.random())})
    return out


def test_cpu_gru32_cal_exact_reduction_and_2d() -> None:
    """vp disabled (or v_off >= 1, v_on = inf) == G21-A1 `GRUPresenceGate` bit for bit (p_t, keep, hidden state)."""
    gru = _small_gru()
    hw = (48, 64)
    feats = _feat_stream(300, 11)
    probe = G19.GRUPresenceGate(gru, 0.0, 0.0)
    ps = [probe.step(G19.gru_frame_features(f["occ"], f["area"], f["peak"], f["fgconf"], f["cadj"], f["p_hmm"], f["q"], hw))[1]
          for f in feats]
    t_off, t_on = (float(v) for v in np.percentile(ps, [40, 60]))      # operating point inside the p distribution
    ref = G19.GRUPresenceGate(gru, t_off, t_on)
    ref_rows = []
    for f in feats:
        keep, p = ref.step(G19.gru_frame_features(f["occ"], f["area"], f["peak"], f["fgconf"], f["cadj"], f["p_hmm"], f["q"], hw))
        ref_rows.append((keep, p, ref.h.clone()))
    flips = sum(1 for a, b in zip(ref_rows, ref_rows[1:]) if a[0] != b[0])
    assert flips >= 4, flips
    for vp in ((None, None), (1.0, math.inf)):
        w = G.PostFusionP0BayesWrapper("gru32_cal", stage="single_1x", gru=gru, tau_off=t_off, tau_on=t_on, vp_off=vp[0], vp_on=vp[1])
        for f, (k, p, h) in zip(feats, ref_rows):
            d = w.decide(f, hw)
            assert d["p0_keep"] == k and d["gru_p"] == p and torch.equal(d["gru_h"], h)
    # nested 2-D: the vp cue can only DELAY a drop-out (needs both low) and only HASTEN a re-appearance (either high)
    h1, h2 = G.Hysteresis2D(t_off, t_on), G.Hysteresis2D(t_off, t_on, 0.3, 0.8)
    n_diff = 0
    for f, (k, p, _h) in zip(feats, ref_rows):
        a, b = h1.present, h2.present
        k1, k2 = h1.step(p, f["p_vp"]), h2.step(p, f["p_vp"])
        if a == b:
            assert k2 or not k1                                          # same state -> 2-D keeps whenever 1-D keeps
            if a and k1 != k2:
                assert f["p_vp"] >= 0.3 and p < t_off
            if not a and k1 != k2:
                assert f["p_vp"] >= 0.8 and p < t_on
        n_diff += int(k1 != k2)
    assert n_diff > 0
    # jgeom + combined
    w = G.PostFusionP0BayesWrapper("jgeom", stage="post_fusion")
    for f in feats[:100]:
        assert w.decide(f, hw)["p0_keep"] == (math.sqrt(f["occ_p"] * f["p_vp"]) >= 0.35)
    wc = G.PostFusionP0BayesWrapper("gru32_cal_with_vp", stage="post_fusion", gru=gru, tau_off=t_off, tau_on=t_on)
    wg = G.PostFusionP0BayesWrapper("gru32_cal", stage="post_fusion", gru=gru, tau_off=t_off, tau_on=t_on)
    for f in feats:
        dc, dg = wc.decide(f, hw), wg.decide(f, hw)
        assert dc["p0_keep"] == (dg["p0_keep"] and math.sqrt(f["occ_p"] * f["p_vp"]) >= 0.35)
    RESULTS["gru_reduction"] = {"frames": len(feats), "gate_flips": flips, "nested_2d_changed_decisions": n_diff}


# ------------------------------------------------------------------------------------------------------- Bayes-J&F
def test_cpu_bayes_jf_vs_slow_fp64_reference() -> None:
    rng = np.random.Generator(np.random.PCG64(21))
    cases: list[tuple[str, np.ndarray]] = []
    for i in range(60):
        n = int(rng.integers(1, 700))
        kind = i % 6
        if kind == 0:
            p = rng.random(n)
        elif kind == 1:
            p = rng.beta(0.3, 0.3, n)
        elif kind == 2:                                   # tiny target in a large empty-ish frame
            p = rng.random(n) * 0.02
            p[: max(1, n // 200)] = rng.uniform(0.6, 0.99, max(1, n // 200))
        elif kind == 3:                                   # quantised -> heavy ties
            p = np.round(rng.random(n) * 8) / 8
        elif kind == 4:                                   # absent-ish object
            p = rng.random(n) * 0.2
        else:
            p = 1.0 / (1.0 + np.exp(-rng.normal(0, 4, n)))
        cases.append((f"rand{i}", p))
    cases += [("all0", np.zeros(500)), ("all1", np.ones(500)), ("single1", np.array([1.0])), ("single0", np.array([0.0])),
              ("tiny1px", np.r_[np.zeros(4095), 0.97]), ("half", np.full(64, 0.5)), ("empty", np.zeros(0)),
              ("nan_inf", np.array([np.nan, np.inf, -np.inf, 0.9, 0.2, 1.7, -0.3]))]
    worst = 0.0
    n_empty = 0
    rgr = np.random.Generator(np.random.PCG64(77))
    n_variants = 0
    for name, p in cases:
        roi = torch.from_numpy(rgr.random(p.shape[0]) < 0.6)
        for pp, kw in ((None, {}), (0.03, {}), (0.5, {}), (0.97, {}), (0.5, {"tau_min": 0.25}),
                       (None, {"tau_min": 0.25, "allow_empty": False}), (0.9, {"roi": roi}),
                       (None, {"roi": roi, "tau_min": 0.25, "allow_empty": False})):
            a = G.bayes_jf_threshold(torch.from_numpy(p.astype(np.float64)), p_present=pp, **kw)
            b = G.bayes_jf_threshold_reference(p, p_present=pp, **kw)
            assert a["k"] == b["k"] and a["empty"] == b["empty"] and (a["tau"] == b["tau"]) and a["n"] == b["n"], (name, pp, kw, a, b)
            if math.isfinite(b["objective"]):
                worst = max(worst, abs(a["objective"] - b["objective"]))
            n_empty += int(a["empty"])
            n_variants += 1
            ps = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1)
            if "roi" in kw:
                ps = ps[kw["roi"].numpy()]
            if not a["empty"]:                             # mask = {p >= tau} has exactly k pixels (no split ties)
                assert int((ps >= a["tau"]).sum()) == a["k"] and a["tau"] >= kw.get("tau_min", 0.0), name
            elif kw.get("allow_empty") is False:
                assert not np.any(ps >= kw.get("tau_min", 0.0)), name   # empty only when nothing is admissible
    assert worst <= 1e-12, worst
    for bad in (-0.1, 1.5, float("nan")):
        try:
            G.bayes_jf_threshold(torch.rand(8), p_present=bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    # absent-object maps (neon-auditor G22-A P2): the per-pixel-independence empty branch prod(1-p) is ~0 on a large
    # frame, so it would paint false positives; the frame-presence branch keeps them empty at a low presence
    g = torch.Generator().manual_seed(8)
    absent = {"N(-10,1.5)": torch.randn(256, 256, generator=g) * 1.5 - 10.0, "N(-8,1.5)": torch.randn(256, 256, generator=g) * 1.5 - 8.0,
              "flat-5": torch.full((256, 256), -5.0)}
    absent_rows = {}
    for name, lg in absent.items():
        pr = torch.sigmoid(lg)
        legacy = G.bayes_jf_threshold(pr)
        r = {pp: G.bayes_jf_threshold(pr, p_present=pp) for pp in (0.05, 0.3, 0.5)}
        assert all(v["empty"] for v in r.values()), (name, {k: v["k"] for k, v in r.items()})
        absent_rows[name] = {"legacy_prod_k": legacy["k"], "presence_branch_k": {str(k): v["k"] for k, v in r.items()}}
    # wrapper (bounded Bayes, opt-in): emptiness is P0's alone; ROI + tau_min stop the background mass from flooding
    # or deleting (neon-auditor G22-A v2 P2 cases: 200-px object at p=0.9 on a 512^2 uniform background)
    assert G.PostFusionP0BayesWrapper("none", stage="single_1x").bayes is False                 # default: tau = 0.5
    w = G.PostFusionP0BayesWrapper("none", stage="single_1x", bayes=True)
    d = w.step({"occ_p": 0.99}, torch.full((32, 32), -3.0), (32, 32))
    assert d["bayes_k"] == 0 and not np.any(np.unpackbits(d["out"]))
    flood = {}
    for bg in (0.005, 0.02, 0.04, 0.2):
        pr = torch.full((512, 512), bg)
        pr[100:110, 200:220] = 0.9
        lgt = torch.log(pr) - torch.log1p(-pr)
        legacy = G.bayes_jf_threshold(pr, p_present=0.95)["k"]
        dd = w.step({"occ_p": 0.95}, lgt, (512, 512))
        n_out = int(np.unpackbits(dd["out"]).sum())
        assert dd["bayes_k"] == 200 and n_out == 200, (bg, dd["bayes_k"], n_out)
        flood[str(bg)] = {"unbounded_full_frame_k": legacy, "wrapper_k": dd["bayes_k"], "wrapper_out_px": n_out}
    lg = torch.full((32, 32), -6.0)
    lg[10:14, 10:14] = 4.0
    assert w.step({"occ_p": 0.9}, lg, (32, 32))["bayes_k"] == 16 and w.step({"occ_p": 0.01}, lg, (32, 32))["bayes_k"] == 16
    # native < S (e.g. 480p video at S=512): an isolated pixel >= 0.5 at model res averages below 0.5 at native res ->
    # Walnut's tau=0.5 frame is empty, so the guard (evaluated at native res) must keep the output empty
    lg = torch.full((32, 32), -5.0)
    lg[16, 16] = 0.2
    assert not np.any(np.unpackbits(G19._pack_native(lg, (20, 20)))) and bool((torch.sigmoid(lg) >= 0.5).any())
    dn = w.step({"occ_p": 0.99}, lg, (20, 20))
    assert dn["bayes_k"] == 0 and not np.any(np.unpackbits(dn["out"])), dn["bayes_k"]
    assert w.step({"occ_p": 0.99}, lg, (32, 32))["bayes_k"] > 0          # same map at native == S: baseline non-empty
    # native != S with isolated peaks (bug-hunter G22-A v3 P2): tau is chosen on the native map that is scored, so a
    # kept frame whose native tau=0.5 mask is non-empty is never emptied
    peaks = {}
    for name, (blk, val), hw in (("1px@0.9", (1, 0.9), (720, 1280)), ("2x2@0.97", (2, 0.97), (720, 1280)),
                                 ("2x2@0.97", (2, 0.97), (1080, 1920)), ("2x2@0.97", (2, 0.97), (480, 854))):
        pr = torch.full((512, 512), 0.001)
        pr[300:300 + blk, 200:200 + blk] = val
        lgt = torch.log(pr) - torch.log1p(-pr)
        base_px = int(np.unpackbits(G19._pack_native(lgt, hw)).sum())
        dd = w.step({"occ_p": 0.95}, lgt, hw)
        out_px = int(np.unpackbits(dd["out"]).sum())
        assert base_px > 0 and out_px > 0 and dd["bayes_k"] == out_px, (name, hw, base_px, out_px, dd["bayes_k"])
        peaks[f"{name}@{hw[0]}x{hw[1]}"] = {"tau05_px": base_px, "bayes_px": out_px, "tau": dd["bayes_tau"]}
    rg = torch.Generator().manual_seed(31)
    n_prop = 0
    for i in range(120):                                  # property: emptiness == native tau=0.5 emptiness
        S2 = 64
        lgt = torch.randn(S2, S2, generator=rg) * 2.0 - float(torch.rand(1, generator=rg) * 8.0)
        for _ in range(int(torch.randint(0, 4, (1,), generator=rg))):
            y, x = (int(v) for v in torch.randint(0, S2 - 3, (2,), generator=rg))
            lgt[y:y + int(torch.randint(1, 4, (1,), generator=rg)), x:x + 2] = float(torch.rand(1, generator=rg) * 6.0 - 1.0)
        hw = [(64, 64), (48, 80), (100, 37), (31, 31), (120, 213)][i % 5]
        base_px = int(np.unpackbits(G19._pack_native(lgt, hw)).sum())
        dd = w.step({"occ_p": 0.9}, lgt, hw)
        out_px = int(np.unpackbits(dd["out"]).sum())
        assert (base_px > 0) == (out_px > 0), (i, hw, base_px, out_px)
        n_prop += 1
    for kw in (dict(bayes_tau_min=0.6), dict(bayes_tau_min=-0.1), dict(bayes_roi_radius=-1), dict(bayes_roi_radius=2.5)):
        try:
            G.PostFusionP0BayesWrapper("none", stage="single_1x", **kw)
        except ValueError:
            continue
        raise AssertionError(kw)
    RESULTS["bayes_jf"] = {"cases": len(cases), "variants_vs_reference": n_variants, "empty_decisions": n_empty,
                           "max_abs_objective_diff_vs_ref": worst, "absent_maps": absent_rows, "background_flood_cases": flood,
                           "native_isolated_peaks": peaks, "native_emptiness_property_maps": n_prop}
    assert G.bayes_jf_threshold(torch.zeros(500))["empty"] and G.bayes_jf_threshold(torch.ones(500))["k"] == 500
    assert not G.bayes_jf_threshold(torch.tensor([0.0] * 4095 + [0.97]))["empty"]
    # GPU-shaped call (2-D, float32) == float64 1-D
    p2 = torch.rand(64, 64, generator=torch.Generator().manual_seed(4))
    assert G.bayes_jf_threshold(p2, 0.7) == G.bayes_jf_threshold(p2.double().reshape(-1), 0.7)


# ------------------------------------------------------------------------------------------------------------- TTA
class _EVSDummy(nn.Module):
    def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
        B, T, _c, H, W = frames.shape
        ramp = torch.linspace(-1.0, 2.0, W).view(1, 1, 1, W)
        ml = frames.mean(2) * 3.0 - 1.2 + 0.7 * prompt + ramp * frames[:, :, 0] + 0.05 * frames.mean(1, keepdim=True)[:, :, 1]
        occ = ml.flatten(2).amax(-1) - 0.3 * ml.flatten(2).mean(-1)
        piou = torch.tanh(frames[:, :, 2].flatten(2).mean(-1) * 2.0 + (prompt.flatten(1).mean(-1) * ramp.mean()).view(B, 1))
        return {"mask_logits": ml[:, :, None], "occ_logits": occ[:, :, None], "pred_iou": piou[:, :, None]}


_EVS_MOD = _EVSDummy()


def _dummy_run_view(x: torch.Tensor, pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = _EVS_MOD(x, pm)
    return out["mask_logits"][:, :, 0], out["occ_logits"][:, :, 0], out["pred_iou"][:, :, 0]


def test_cpu_tta_bitwise_vs_walnut_forward_windows() -> None:
    S, W = 32, 5
    g = torch.Generator().manual_seed(9)
    for tta in G.TTA_MODES:
        ad = EVS.SlidingWindowStreamingAdapter(_EVS_MOD, EVS.SlidingWindowConfig(window_size=W, img_size=S, tta=tta, dtype="float32"),
                                               device="cpu")
        wins = [[torch.randint(0, 256, (3, S, S), generator=g, dtype=torch.uint8) for _ in range(W)] for _ in range(2)]
        prompts = [(torch.rand(1, S, S, generator=g) > 0.7).float() for _ in range(2)]
        ml_r, ol_r, pi_r = ad._forward_windows_tta_batch(wins, prompts)
        frames = torch.stack([torch.stack(w, 0) for w in wins], 0).to(torch.float32).mul_(1.0 / 255.0)
        ml, ol, pi = G.tta_forward(_dummy_run_view, frames, torch.stack(prompts, 0), tta)
        assert torch.equal(ml, ml_r) and torch.equal(ol, ol_r) and torch.equal(pi, pi_r), tta
    RESULTS["tta_bitwise_vs_walnut"] = list(G.TTA_MODES)


def test_cpu_adversarial_ood_crop_veto() -> None:
    """Adversarial hflip_ms640: the ms640 (1.25x crop) view alone reports the object absent (OOD). The forbidden
    pre-fusion per-view gate vetoes those frames; the post-fusion wrapper keeps exactly the clean-run decisions."""
    ep = G19.synthetic_episode(1, S=32, T_override=30)
    cfg = G.SplitBankCfg(W=6, k_vis=2, k_occ=2, tau_occ=0.5, tau_q=0.0)

    def hook(name: str, outs: tuple) -> tuple:
        ml, ol, aux = outs
        return (ml, ol - 3.0, aux) if name == "ms640" else outs

    def run_view(x: torch.Tensor, pm: torch.Tensor) -> tuple:
        ml, ol, aux = _dummy_run_view(x, pm)
        return ml, ol * 0.0 + 1.2, aux * 0.0 + 0.4     # confident fused evidence: occ 1.2 (p 0.77), p_vp ~ 0.6

    clean = G.TTAWindowModel(run_view, S=32, tta="hflip_ms640")
    adv = G.TTAWindowModel(run_view, S=32, tta="hflip_ms640", view_hook=hook)
    mk = lambda: G.PostFusionP0BayesWrapper("jgeom", stage="post_fusion")   # noqa: E731
    rc = G.run_split_bank_episode(clean, ep, cfg, post=mk(), pre_occ=clean.last_pre_occ)
    pre_ref = G.PreFusionGateReference(lambda occ_p, p_v: G.jgeom_keep(occ_p, p_v))
    keep_adv: list = []
    ra = G.run_split_bank_episode(adv, ep, cfg, post=mk(), pre_occ=adv.last_pre_occ,
                                  on_frame=lambda t: keep_adv.append(pre_ref.keep(adv.last_views)))
    vetoed = sum(1 for k, _v in keep_adv if not k)
    regress = sum(1 for a, b in zip(rc["p0_keep"], ra["p0_keep"]) if a and not b)
    assert all(rc["p0_keep"]) and regress == 0 and vetoed == ep.T - 1, (regress, vetoed)
    assert all(v == ["ms640"] for k, v in keep_adv)
    RESULTS["adversarial_ood_crop"] = {"frames": ep.T - 1, "post_fusion_regressions": regress, "pre_fusion_vetoes": vetoed}


def test_cpu_hygiene() -> None:
    src = (_LAB / "g22_split_bank_post_fusion_p0.py").read_text() + Path(__file__).read_text()
    forbidden = ["." + "gemini", "WY" + "4", "ALF-" + "SLIM", "VE" + "DA", "sam" + "3", "Ego" + "4D", "EPIC-" + "KITCHENS"]
    hits = [f for f in forbidden if f in src]
    assert not hits, hits
    assert set(G.files_sha256()) == set(G.TOUCHED)


# ------------------------------------------------------------------------------------------------------------ runner
def _all_g22_files() -> dict[str, str]:
    fs = {**G.files_sha256()}
    for f in ("g19_counterfactual_oracle_probe.py", "g20_pre_mem_vis_head.py"):
        fs[f"(read-only) {f}"] = hashlib.sha256((_LAB / f).read_bytes()).hexdigest()
    return fs


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": _all_g22_files(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
           "host": os.uname().nodename, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")                  # atomic replace (no torn JSON)
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def run_cpu(out_json: str | None) -> int:
    names = [n for n in sorted(globals()) if n.startswith("test_cpu_")]
    order = {n: i for i, n in enumerate([
        "test_cpu_cfg_validation_and_edges", "test_cpu_bank_invariants_vs_reference", "test_cpu_corner_parity_with_g19_gated_and_spread",
        "test_cpu_causal_leak_split_bank_and_post", "test_cpu_long_occlusion_anchor_retention", "test_cpu_stage_guard_and_policy_validation",
        "test_cpu_gru32_cal_exact_reduction_and_2d", "test_cpu_bayes_jf_vs_slow_fp64_reference", "test_cpu_tta_bitwise_vs_walnut_forward_windows",
        "test_cpu_adversarial_ood_crop_veto", "test_cpu_hygiene"])}
    names.sort(key=lambda n: order.get(n, 99))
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


def run_kernels(out_json: str | None) -> int:
    src = (_LAB / "g22_split_bank_post_fusion_p0.py").read_text()
    pats = ["triton.jit", "@triton", "load_inline", "cpp_extension", "cuda.jit", "torch.compile", "gluon", "tl.", "cupy"]
    hits = [p for p in pats if p in src]
    res = {"custom_kernel_markers": hits, "pure_torch": not hits,
           "note": "no custom / compiled kernel -> the sm_103a ptxas spill gate is vacuous (0 kernels)"}
    print(json.dumps(res))
    if out_json:
        _write(out_json, "kernels", res)
    return 1 if hits else 0


def run_gpu(a: Any) -> int:
    from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as V

    dev = torch.device("cuda", torch.cuda.current_device())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    res: dict[str, Any] = {"window": 16, "img": a.img}
    base = G19.H4K4WindowModel(dev, W=16, S=a.img)
    fails: list[str] = []
    try:
        res["build"] = {k: v for k, v in base.info.items() if k != "ema_alias"}
        gru, gi = G.load_p0cal_gru(a.gru_ckpt)
        res["gru"] = gi
        cfg = G.SplitBankCfg(W=16, k_vis=a.k_vis, k_occ=a.k_occ, tau_occ=a.gate_tau_occ, tau_q=a.gate_tau_q)
        res["split_bank_cfg"] = dataclasses.asdict(cfg)
        ep60 = G19.synthetic_episode(5, S=a.img, T_override=60)
        ep200 = G19.synthetic_episode(29, S=a.img, T_override=200)
        # ---- window models (1x and Walnut hflip_ms640 4-view) + G19-A parity of the 1x path ----
        m1 = G.H4K4TTAWindowModel(base, "none")
        m4 = G.H4K4TTAWindowModel(base, "hflip_ms640")
        lat: dict[str, Any] = {}

        def timed(fn: Any, n_frames: int, warm: bool = True) -> float:
            """Median per-frame wall time (ms) of `fn(on_frame)` (frame-boundary timestamps; the rollouts sync every
            frame through the host copies). Robust to host jitter from other lanes; `n_frames` is checked."""
            if warm:
                fn(None)
            torch.cuda.synchronize(dev)
            ts: list[float] = []
            last = [time.perf_counter()]

            def cb(_t: int) -> None:
                torch.cuda.synchronize(dev)
                now = time.perf_counter()
                ts.append(now - last[0])
                last[0] = now
            fn(cb)
            assert len(ts) == n_frames, (len(ts), n_frames)
            return float(np.median(ts)) * 1e3

        spread_cfg = G.SplitBankCfg(W=16, k_vis=14, k_occ=0)
        g_sp = G19.run_episode(base, ep60, G19.PolicyCfg(W=16, mem="spread", zoom=False))
        s_sp = G.run_split_bank_episode(m1, ep60, spread_cfg, vis_fn=_always)
        res["tta_none_equals_g19_spread_bitwise"] = bool(all(np.array_equal(x, y) for x, y in zip(g_sp["mask"], s_sp["mask"]))
                                                         and g_sp["occ"] == s_sp["occ"] and s_sp["bank"][1:] == g_sp["bank"][:-1])
        # ---- G20-A head (pre-memory visibility cue) for jgeom / vp ----
        h20 = V.install_g20_pre_mem_vis_head(base.model)
        res["g20_head"] = h20.report
        try:
            def mk(stage: str = "single_1x") -> G.PostFusionP0BayesWrapper:
                return G.PostFusionP0BayesWrapper("gru32_cal_with_vp", stage=stage, gru=gru, tau_off=gi["tau_off"],
                                                  tau_on=gi["tau_on"], vp_off=a.vp_off, vp_on=a.vp_on, jgeom_tau=G.JGEOM_TAU,
                                                  bayes=True)
            res["leak_60f_t30"] = G.split_bank_leak_check(m1, ep60, 30, cfg, make_post=mk, pre_occ=m1.last_pre_occ)
            print("[g22] leak60", res["leak_60f_t30"]["pass"], flush=True)
            res["leak_200f_t100"] = G.split_bank_leak_check(m1, ep200, 100, cfg, make_post=mk, pre_occ=m1.last_pre_occ)
            print("[g22] leak200", res["leak_200f_t100"]["pass"], flush=True)
            res["leak_4view_60f_t30"] = G.split_bank_leak_check(m4, ep60, 30, cfg, make_post=lambda: mk("post_fusion"),
                                                                pre_occ=m4.last_pre_occ)
            print("[g22] leak4v", res["leak_4view_60f_t30"]["pass"], flush=True)
            # ---- 200f, 80f-gap long occlusion: anchor + occluder-context retention ----
            gap = (60, 140)
            epl = G.long_occlusion_episode(3, T=200, gap=gap, S=a.img)
            vis = [bool(np.count_nonzero(epl._gt(t))) for t in range(epl.T)]
            lo: dict[str, Any] = {"gap": list(gap), "scene_ok": bool(all(vis[:gap[0]]) and not any(vis[gap[0]:gap[1]]) and all(vis[gap[1]:]))}
            arms = {"split": (cfg, _cue_vis), "spread": (spread_cfg, _always), "gated": (spread_cfg, _cue_vis),
                    "split_model_occ_rule": (cfg, None)}
            for name, (c, vf) in arms.items():
                r = G.run_split_bank_episode(m1, epl, c, vis_fn=vf)
                lo[name] = G.anchor_retention(epl, r["bank"], gap, k_recent=a.k_occ)
                lo[name]["visible_rate"] = float(np.mean(r["visible"]))
            sb, sp, ga = lo["split"], lo["spread"], lo["gated"]
            lo["pass"] = bool(lo["scene_ok"] and sb["min_clean_pre_during_gap"] >= a.k_vis and sb["recent_context_all_gap_frames"]
                              and sb["clean_pre_at_first_reappearance"] >= a.k_vis
                              and sp["min_clean_pre_during_gap"] < sb["min_clean_pre_during_gap"]
                              and not ga["recent_context_all_gap_frames"])
            res["long_occlusion_200f_gap80"] = lo
            print("[g22] longocc", json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if "trace" not in kk}) for k, v in lo.items()}), flush=True)
            # ---- VRAM drift (200f) ----
            res["vram_200f"] = G.vram_drift(m1, ep200, cfg, dev, post=mk(), pre_occ=m1.last_pre_occ)
            print("[g22] vram", json.dumps(res["vram_200f"]), flush=True)
            # native != S (720p packing of the same model-res logits): Bayes emptiness invariants at the scored res
            ep720 = dataclasses.replace(ep60, orig_hw=(720, 1280))
            res["native720p_60f"] = G.vram_drift(m1, ep720, cfg, dev, post=mk(), pre_occ=m1.last_pre_occ)
            print("[g22] native720p", json.dumps(res["native720p_60f"]), flush=True)
            # ---- adversarial 4-view OOD 1.25x crop veto ----
            def hook(name: str, outs: tuple) -> tuple:
                ml, ol, aux = outs
                return (ml, ol - a.adv_bias, aux) if name == "ms640" else outs
            adv = G.H4K4TTAWindowModel(base, "hflip_ms640", view_hook=hook)
            jg = lambda: G.PostFusionP0BayesWrapper("jgeom", stage="post_fusion")   # noqa: E731
            rc = G.run_split_bank_episode(m4, ep60, cfg, post=jg(), pre_occ=m4.last_pre_occ)
            pre_ref = G.PreFusionGateReference(lambda occ_p, p_v: G.jgeom_keep(occ_p, p_v))
            pv: list = []
            ra = G.run_split_bank_episode(adv, ep60, cfg, post=jg(), pre_occ=adv.last_pre_occ,
                                          on_frame=lambda t: pv.append(pre_ref.keep(adv.last_views)))
            pre_clean: list = []
            G.run_split_bank_episode(m4, ep60, cfg, post=jg(), pre_occ=m4.last_pre_occ,
                                     on_frame=lambda t: pre_clean.append(pre_ref.keep(m4.last_views)))
            res["adversarial_4view_ood_crop"] = {
                "adv_bias_on_ms640_occ_logit": a.adv_bias, "frames": ep60.T - 1,
                "post_fusion_keep_clean": int(sum(rc["p0_keep"])), "post_fusion_keep_adv": int(sum(ra["p0_keep"])),
                "post_fusion_regressions": int(sum(1 for x, y in zip(rc["p0_keep"], ra["p0_keep"]) if x and not y)),
                "pre_fusion_keep_clean": int(sum(k for k, _ in pre_clean)), "pre_fusion_keep_adv": int(sum(k for k, _ in pv)),
                "pre_fusion_regressions": int(sum(1 for (x, _), (y, _v) in zip(pre_clean, pv) if x and not y)),
                "pre_fusion_veto_views": sorted({n for _k, v in pv for n in v})}
            ad = res["adversarial_4view_ood_crop"]
            ad["pass"] = bool(ad["post_fusion_regressions"] == 0 and ad["pre_fusion_regressions"] > 0)
            print("[g22] adversarial", json.dumps(ad), flush=True)
        finally:
            h20.uninstall()
        # ---- latency: stock spread rollout (no G20 head, no P0) vs the full G22-A stack, interleaved, median of reps ----
        reps: dict[str, list[float]] = {k: [] for k in ("baseline_1x", "g22_1x", "baseline_4view", "g22_4view")}
        lat["g19_run_episode_spread_1x_ms_per_frame"] = timed(
            lambda cb: G19.run_episode(base, ep200, G19.PolicyCfg(W=16, mem="spread", zoom=False), on_frame=cb), 199)
        for rep in range(int(a.lat_reps)):
            w = rep == 0
            reps["baseline_1x"].append(timed(lambda cb: G.run_split_bank_episode(m1, ep200, spread_cfg, vis_fn=_always, on_frame=cb), 199, w))
            reps["baseline_4view"].append(timed(lambda cb: G.run_split_bank_episode(m4, ep60, spread_cfg, vis_fn=_always, on_frame=cb), 59, w))
            h20 = V.install_g20_pre_mem_vis_head(base.model)
            try:
                reps["g22_1x"].append(timed(lambda cb: G.run_split_bank_episode(m1, ep200, cfg, post=mk(), pre_occ=m1.last_pre_occ, on_frame=cb), 199, w))
                reps["g22_4view"].append(timed(lambda cb: G.run_split_bank_episode(m4, ep60, cfg, post=mk("post_fusion"),
                                                                                 pre_occ=m4.last_pre_occ, on_frame=cb), 59, w))
            finally:
                h20.uninstall()
        lat["reps_ms_per_frame"] = {k: [round(x, 3) for x in v] for k, v in reps.items()}
        for v in ("1x", "4view"):
            b_, g_ = float(np.median(reps[f"baseline_{v}"])), float(np.median(reps[f"g22_{v}"]))
            lat[f"baseline_{v}_ms_per_frame"], lat[f"g22_{v}_ms_per_frame"] = round(b_, 3), round(g_, 3)
            lat[f"overhead_{v}_ms_per_frame"] = round(g_ - b_, 3)
            lat[f"overhead_{v}_ms_per_100f"] = round(100.0 * (g_ - b_), 1)
            lat[f"baseline_{v}_ms_per_100f"], lat[f"g22_{v}_ms_per_100f"] = round(100.0 * b_, 1), round(100.0 * g_, 1)
        res["latency"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in lat.items()}
        print("[g22] latency", json.dumps(res["latency"]), flush=True)
    finally:
        base.close()
    for k in ("leak_60f_t30", "leak_200f_t100", "leak_4view_60f_t30", "long_occlusion_200f_gap80", "vram_200f",
              "native720p_60f", "adversarial_4view_ood_crop"):
        if not res.get(k, {}).get("pass"):
            fails.append(k)
    if not res.get("tta_none_equals_g19_spread_bitwise"):
        fails.append("tta_none_equals_g19_spread_bitwise")
    res["fails"] = fails
    print("[g22] fails", fails, flush=True)
    if a.json:
        _write(a.json, "gpu", {"result": res, "args": vars(a), "gru_ckpt_sha256": hashlib.sha256(Path(a.gru_ckpt).read_bytes()).hexdigest()})
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "kernels"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--k-vis", type=int, default=8)
    ap.add_argument("--k-occ", type=int, default=6)
    ap.add_argument("--gate-tau-occ", type=float, default=0.5086, help="random-init: median sigmoid(occ) (G19-A gates)")
    ap.add_argument("--gate-tau-q", type=float, default=0.0)
    ap.add_argument("--vp-off", type=float, default=0.6)
    ap.add_argument("--vp-on", type=float, default=0.9)
    ap.add_argument("--adv-bias", type=float, default=3.0)
    ap.add_argument("--lat-reps", type=int, default=3)
    ap.add_argument("--gru-ckpt", default=GRU_CKPT)
    a = ap.parse_args()
    if a.mode == "cpu":
        return run_cpu(a.json)
    if a.mode == "kernels":
        return run_kernels(a.json)
    return run_gpu(a)


if __name__ == "__main__":
    sys.exit(main())
