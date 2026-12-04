#!/usr/bin/env python3
"""Tests for G11-B `g11_phase6_oracle_preproc_harness.py` (CPU + GPU, unit + adversarial).

Standalone runner:  python test_g11_phase6_oracle_preproc_harness.py {cpu,gpu,all} [--json OUT]
pytest:             pytest -q test_g11_phase6_oracle_preproc_harness.py   (GPU tests skip without CUDA)

Gates covered: Walnut parity (AST-extracted reference functions), causality (outputs for t <= k invariant to frames
> k), exact `unknown_void` exclusion (perturbing void values changes nothing), thin-prompt IoU lift, native-640 vs
upscaled-512, exact 5/10/20% prefix budgets, zero host syncs on the CUDA preprocessing hot path.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g11_phase6_oracle_preproc_harness as H  # noqa: E402

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

REF_DIR = Path(os.environ.get("G11_REF_DIR", "/home/catid/gb300_runs/alf_128m/cache/walnut_ref/g11"))
REF_EVAL = REF_DIR / "eval_vos_streaming.py"
REF_MANIFEST = REF_DIR / "calib_oracle_96ep_v120_noleak.json"
REF_EXCLUDE = REF_DIR / "calib_oracle_96ep_v120_exclude_ids.json"
SCRATCH = Path(os.environ.get("G11_SCRATCH", "/home/catid/gb300_runs/alf_128m/cache/tmp_g11"))
HAS_CUDA = torch.cuda.is_available()


def _skip(msg: str) -> None:
    if pytest is not None:
        pytest.skip(msg)
    raise _Skip(msg)


class _Skip(Exception):
    pass


def _need_cuda() -> None:
    if not HAS_CUDA:
        _skip("CUDA not available")


_SCRATCH_DIRS: list[str] = []


def _cleanup_scratch() -> None:
    import shutil

    for d in _SCRATCH_DIRS:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH_DIRS.clear()


import atexit  # noqa: E402

atexit.register(_cleanup_scratch)


def _scratch_dir() -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    d = tempfile.mkdtemp(prefix="g11b_", dir=str(SCRATCH))
    _SCRATCH_DIRS.append(d)
    return Path(d)


# ---------------------------------------------------------------------------------------------------------------
# Reference extraction (verbatim Walnut source, executed in an isolated namespace)
# ---------------------------------------------------------------------------------------------------------------

_REF_NAMES = ("PastFrameRecord", "_evenly_spread_indices", "_select_two_timescale_indices", "select_memory_indices",
              "compute_frame_quality", "compute_causal_pair_corr", "OnlineHMMv3bState", "resize_rgb_u8_to_square",
              "resize_mask_bool_to_square", "VideoTask")
_REF_CACHE: dict[str, Any] | None = None


def ref_ns() -> dict[str, Any]:
    global _REF_CACHE
    if _REF_CACHE is not None:
        return _REF_CACHE
    if not REF_EVAL.exists():
        _skip(f"reference {REF_EVAL} not present")
    import cv2
    from dataclasses import dataclass, field

    tree = ast.parse(REF_EVAL.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _REF_NAMES]
    missing = set(_REF_NAMES) - {n.name for n in nodes}
    assert not missing, f"reference is missing {missing}"
    mod = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes,
                     type_ignores=[])
    mod = ast.fix_missing_locations(mod)
    ns: dict[str, Any] = dict(math=math, np=np, torch=torch, nn=nn, F=F, cv2=cv2, dataclass=dataclass, field=field,
                              dataclasses=dataclasses, Any=Any, Callable=Callable, Literal=Literal, Mapping=Mapping,
                              Protocol=Protocol, Sequence=Sequence, __name__="walnut_ref_g11")
    sys.modules.setdefault("walnut_ref_g11", type(sys)("walnut_ref_g11"))
    exec(compile(mod, str(REF_EVAL), "exec"), ns)
    _REF_CACHE = ns
    return ns


# ---------------------------------------------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------------------------------------------


class ToyColorModel:
    """Deterministic StreamingModel: per-pixel colour distance to the prompt colour + a weak memory term."""

    def predict(self, frame_u8, memory, prompt_u8, prompt_mask):
        f = frame_u8.float()
        pm = prompt_mask.reshape(f.shape[-2:]) > 0.5
        p = prompt_u8.float()
        col = p[:, pm].mean(1) if bool(pm.any()) else p.mean((1, 2))
        d = (f - col[:, None, None]).abs().mean(0)
        logit = (30.0 - d) * 0.1
        if len(memory):
            mem = torch.stack([m.float() for m in memory]).mean(0)
            logit = logit + 0.02 * (20.0 - (f - mem).abs().mean(0))
        occ = float(logit.amax()) * 0.5
        return logit, occ


def make_video(T: int = 32, Hh: int = 96, Ww: int = 128, seed: int = 0, absent: Sequence[int] = (12, 13, 14, 15),
               void: Sequence[int] = (5, 20)) -> tuple[torch.Tensor, H.TrackAnnotation]:
    g = torch.Generator().manual_seed(seed)
    bg = (torch.rand(3, Hh, Ww, generator=g) * 60 + 40)
    frames = []
    masks: dict[int, np.ndarray] = {}
    for t in range(T):
        fr = bg + torch.randn(3, Hh, Ww, generator=g) * 4
        y0, x0 = 20 + (t % 7) * 3, 10 + t * 2
        m = torch.zeros(Hh, Ww, dtype=torch.bool)
        if t not in absent:
            m[y0:y0 + 22, x0:x0 + 26] = True
            fr[0][m], fr[1][m], fr[2][m] = 220.0, 40.0, 200.0
        frames.append(fr.round().clamp(0, 255).to(torch.uint8))
        if t not in absent:
            masks[t] = m.numpy()
    tr = H.TrackAnnotation(1, 0, {k: v for k, v in masks.items() if k not in void}, frozenset(absent) - frozenset(void),
                           frozenset(void))
    return torch.stack(frames), tr


def make_stream(T: int, seed: int, rec: str, void_frac: float = 0.15, S: int = 8) -> H.StreamEmissions:
    rng = np.random.default_rng(seed)
    vis = (np.cumsum(rng.random(T) < 0.15) % 2 == 0)
    occ = np.where(vis, rng.normal(1.5, 1.2, T), rng.normal(-1.5, 1.2, T)).astype(np.float64)
    labels = vis.astype(np.int64)
    labels[rng.random(T) < void_frac] = -1
    ml = tuple(torch.from_numpy(rng.normal(2.0 if v else -2.0, 2.0, (S, S)).astype(np.float32)) for v in vis)
    pc = np.clip(rng.normal(0.85, 0.1, T), -1, 1)
    return H.StreamEmissions(rec, occ, labels, ml, pc, prompt_area=20)


# ---------------------------------------------------------------------------------------------------------------
# 1. Manifest + IO
# ---------------------------------------------------------------------------------------------------------------


def _need_manifest() -> None:
    if not (REF_MANIFEST.exists() and REF_EXCLUDE.exists()):
        _skip("cached calib-oracle manifest not present")


def test_cpu_manifest_load_real():
    _need_manifest()
    m = H.load_oracle_manifest(REF_MANIFEST, REF_EXCLUDE)
    assert m.schema_version == H.MANIFEST_SCHEMA
    assert len(m.episodes) == 96
    cbd: dict[str, int] = {}
    for e in m.episodes:
        cbd[e.domain] = cbd.get(e.domain, 0) + 1
    assert cbd == {"sav_pillar_a": 24, "lvos_v2": 18, "mose_v1": 18, "bdd100k_mot": 18, "pillar_b_wave4": 18}
    assert len(m.exclude_recording_ids) == 96 and len(m.exclude_clip_ids) == 166
    assert m.sha256 == H.file_sha256(REF_MANIFEST)
    assert all(e.recording_id in m.exclude_recording_ids for e in m.episodes)
    assert sum(e.num_unknown_void_frames for e in m.episodes) > 0


def _write(d: Path, name: str, obj: Any) -> Path:
    p = d / name
    p.write_text(json.dumps(obj))
    return p


def test_cpu_manifest_adversarial():
    _need_manifest()
    d = _scratch_dir()
    man = json.loads(REF_MANIFEST.read_text())
    exc = json.loads(REF_EXCLUDE.read_text())
    exc_p = d / "exclude.json"
    exc_p.write_bytes(REF_EXCLUDE.read_bytes())

    def must_raise(mobj: Any, epath: Path, frag: str) -> None:
        mp = _write(d, "m.json", mobj)
        try:
            H.load_oracle_manifest(mp, epath)
        except (ValueError, KeyError) as e:
            assert frag in str(e), (frag, str(e))
            return
        raise AssertionError(f"expected failure containing {frag!r}")

    H.load_oracle_manifest(_write(d, "m.json", man), exc_p)  # pristine copy loads
    bad = copy.deepcopy(man); bad["schema_version"] = "v0"
    must_raise(bad, exc_p, "schema_version")
    bad = copy.deepcopy(man); bad["episodes"][1]["episode_id"] = bad["episodes"][0]["episode_id"]
    must_raise(bad, exc_p, "duplicate episode_id")
    bad = copy.deepcopy(man); bad["episodes"][3]["eval_frame_window"] = [0, bad["episodes"][3]["num_frames"] + 1]
    must_raise(bad, exc_p, "eval_frame_window")
    bad = copy.deepcopy(man); bad["num_episodes"] = 95
    must_raise(bad, exc_p, "num_episodes")
    bad = copy.deepcopy(man); bad["episodes"][2]["domain"] = "lvos_v2"
    must_raise(bad, exc_p, "counts_by_domain")
    bad = copy.deepcopy(man); bad["recording_disjoint_verified"] = False
    must_raise(bad, exc_p, "zero-leak")
    bad = copy.deepcopy(man); bad["episodes"][0]["effective_eval_frames"] = 1
    must_raise(bad, exc_p, "effective_eval_frames")
    # tampered exclude file -> sha mismatch
    ex2 = copy.deepcopy(exc); ex2["exclude_recording_ids"] = [x for x in ex2["exclude_recording_ids"] if x != man["episodes"][0]["recording_id"]]
    ep2 = _write(d, "exclude2.json", ex2)
    must_raise(man, ep2, "sha256 mismatch")
    # ... and re-pinned sha -> firewall membership failure
    bad = copy.deepcopy(man); bad["companion_exclude_ids_sha256"] = H.file_sha256(ep2)
    must_raise(bad, ep2, "missing from the exclude-ids")
    # wrong firewall snapshot
    ex3 = copy.deepcopy(exc); ex3["firewall_snapshot_sha256"] = "0" * 64
    ep3 = _write(d, "exclude3.json", ex3)
    bad = copy.deepcopy(man); bad["companion_exclude_ids_sha256"] = H.file_sha256(ep3)
    must_raise(bad, ep3, "firewall snapshot")


def test_cpu_split_dev_eval():
    _need_manifest()
    m = H.load_oracle_manifest(REF_MANIFEST, REF_EXCLUDE)
    dev, ev = H.split_dev_eval(m, 0.5, seed=0)
    dev2, ev2 = H.split_dev_eval(m, 0.5, seed=0)
    assert [e.episode_id for e in dev] == [e.episode_id for e in dev2] and [e.episode_id for e in ev] == [e.episode_id for e in ev2]
    assert len(dev) + len(ev) == 96 and {e.episode_id for e in dev}.isdisjoint({e.episode_id for e in ev})
    assert not ({e.recording_id for e in dev} | {e.parent_id for e in dev}) & ({e.recording_id for e in ev} | {e.parent_id for e in ev})
    for dom in {e.domain for e in m.episodes}:
        nd, ne = sum(e.domain == dom for e in dev), sum(e.domain == dom for e in ev)
        assert nd > 0 and ne > 0 and abs(nd - ne) <= 2, (dom, nd, ne)
    dev3, _ = H.split_dev_eval(m, 0.5, seed=1)
    assert [e.episode_id for e in dev3] != [e.episode_id for e in dev]
    try:
        H.assert_disjoint(dev[:3], dev[2:5])
    except ValueError:
        pass
    else:
        raise AssertionError("overlap not detected")


def test_cpu_read_jsonl_record():
    d = _scratch_dir()
    recs = [{"i": i, "pad": "x" * (17 * i + 3)} for i in range(5)]
    p = d / "a.jsonl"
    offs = []
    with open(p, "wb") as f:
        for r in recs:
            b = (json.dumps(r) + "\n").encode()
            offs.append((f.tell(), len(b)))
            f.write(b)
    for r, (o, n) in zip(recs, offs):
        assert H.read_jsonl_record(p, o, n) == r
    o, n = offs[-1]
    try:
        H.read_jsonl_record(p, o, n + 10)
    except ValueError as e:
        assert "short read" in str(e)
    else:
        raise AssertionError("short read not detected")


def test_cpu_rle_roundtrip():
    m = np.array([[0, 1], [1, 1]], dtype=bool)
    assert H.encode_rle(m)["counts"] == [1, 3]
    assert np.array_equal(H.decode_rle({"size": [2, 2], "counts": [1, 3]}, (2, 2)), m)
    rng = np.random.default_rng(0)
    for shape in ((1, 1), (5, 7), (37, 23), (64, 64)):
        for p in (0.0, 0.1, 0.5, 1.0):
            mk = rng.random(shape) < p
            assert np.array_equal(H.decode_rle(H.encode_rle(mk), shape), mk)
    try:
        H.decode_rle({"size": [2, 2], "counts": [1, 2]}, (2, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("bad RLE length not detected")


def test_cpu_parse_episode_record_void_wins():
    hw = (6, 5)
    mk = np.zeros(hw, dtype=bool); mk[1:3, 1:4] = True
    rle = H.encode_rle(mk)
    rec = {"height": 6, "width": 5, "num_frames": 8, "clip_id": "c0", "unknown_void_frames": [6],
           "tracks": [{"track_id": 3, "frames": [0, 1, 2, 3, 6], "masks": [rle, rle, None, rle, rle],
                       "verified_absent_frames": [2, 4, 7], "unknown_void_frames": [3, 4], "prompt_frame": 0}]}
    ann = H.parse_episode_record(rec)
    tr = ann.tracks[3]
    assert ann.hw == hw and ann.episode_id == "c0" and ann.num_frames == 8
    assert [tr.status(f) for f in range(8)] == ["visible", "visible", "absent", "void", "void", "unlabeled", "void", "absent"]
    assert 3 not in tr.masks and 6 not in tr.masks and np.array_equal(tr.masks[0], mk)


# ---------------------------------------------------------------------------------------------------------------
# 2. Walnut parity + snapshots
# ---------------------------------------------------------------------------------------------------------------


def _rand_history(n: int, seed: int, cls) -> list:
    rng = np.random.default_rng(seed)
    pos = np.cumsum(rng.integers(1, 4, n))
    return [cls(frame_idx=int(i * 2), fed_pos=int(pos[i]), frame_u8=torch.zeros(3, 2, 2, dtype=torch.uint8),
                q_score=float(rng.choice([0.0, rng.random()])), occ_prob=float(rng.random()), pred_area_in=int(rng.integers(0, 99)))
            for i in range(n)]


def test_cpu_walnut_parity_memory_selection():
    R = ref_ns()
    n_checked = 0
    for seed in range(30):
        for n in (0, 1, 3, 9, 17, 40):
            ours = _rand_history(n, seed, H.PastFrameRecord)
            theirs = _rand_history(n, seed, R["PastFrameRecord"])
            for policy in ("quality", "spread", "recent2", "spread_r1", "recent_fifo", "two_timescale"):
                for max_mem in (0, 1, 2, 6, 16):
                    for mk in (0, 6, 8):
                        for gap in (1, 4):
                            kw = dict(max_mem=max_mem, mem_min_gap=gap, policy=policy, mem_num_key=mk)
                            assert H.select_memory_indices(ours, **kw) == R["select_memory_indices"](theirs, **kw), (seed, n, kw)
                            n_checked += 1
            for name in ("spread", "recent2", "mk6", "mk8"):
                cfg = H.MEMORY_POLICIES[name]
                if cfg.get("mem_num_key", 0) < 16:
                    assert H.select_by_menu(ours, name, 16) == R["select_memory_indices"](theirs, max_mem=16, **cfg)
    try:
        H.select_by_menu(_rand_history(20, 0, H.PastFrameRecord), "mk8", 8)
    except ValueError:
        pass
    else:
        raise AssertionError("mk8 at W=8 must be illegal")
    assert n_checked > 10000


def test_cpu_walnut_parity_quality_hmm_corr():
    R = ref_ns()
    g = torch.Generator().manual_seed(0)
    for i in range(300):
        ml = torch.randn(8, 8, generator=g) * float(torch.rand((), generator=g) * 6)
        occ = float(torch.randn((), generator=g) * 4)
        pa = int(torch.randint(0, 80, (), generator=g))
        piou = None if i % 3 else float(torch.rand((), generator=g))
        for qs in ("fg_conf", "pred_iou"):
            assert H.compute_frame_quality(ml, occ, pa, pred_iou=piou, quality_source=qs) == \
                R["compute_frame_quality"](ml, occ, pa, pred_iou=piou, quality_source=qs)
    rng = np.random.default_rng(1)
    for trial in range(20):
        params = {} if trial == 0 else {k: float(v) for k, v in zip(
            ("reapp_occ_hi", "reapp_prior_floor", "peak_protect", "gamma"), rng.uniform([0.4, 0.3, 0.6, 0.2], [0.7, 0.7, 0.95, 0.6]))}
        a, b = H.OnlineHMMv3bState(**params), R["OnlineHMMv3bState"](**params)
        for t in range(120):
            ml = torch.from_numpy(rng.normal(rng.choice([-3.0, 0.0, 3.0]), 2.0, (8, 8)).astype(np.float32))
            occ = float(rng.normal(0, 3))
            c = float(rng.uniform(-0.2, 1.0))
            assert a.step(occ, ml, c) == b.step(occ, ml, c), (trial, t)
        assert dataclasses.asdict(a) == dataclasses.asdict(b)
    for _ in range(20):
        x = torch.randint(0, 256, (3, 9, 7), dtype=torch.uint8, generator=g)
        y = torch.randint(0, 256, (3, 9, 7), dtype=torch.uint8, generator=g)
        assert H.compute_causal_pair_corr(x, y) == R["compute_causal_pair_corr"](x, y)
    z = torch.full((3, 4, 4), 7, dtype=torch.uint8)
    assert H.compute_causal_pair_corr(z, z) == R["compute_causal_pair_corr"](z, z) == 1.0


def test_cpu_walnut_dataclass_compat():
    R = ref_ns()
    rec = H.PastFrameRecord(3, 2, torch.zeros(3, 2, 2, dtype=torch.uint8), 0.5, 0.7, 11)
    w = H.to_walnut(rec, R["PastFrameRecord"])
    assert type(w).__name__ == "PastFrameRecord" and w.fed_pos == 2 and w.pred_area_in == 11
    assert [f.name for f in dataclasses.fields(H.PastFrameRecord)] == [f.name for f in dataclasses.fields(R["PastFrameRecord"])]
    assert [f.name for f in dataclasses.fields(H.OnlineHMMv3bState)] == [f.name for f in dataclasses.fields(R["OnlineHMMv3bState"])]
    ep = H.OracleEpisode("e", "lvos_v2", "c", "r", "r", "s", 10, (0, 10), 6.0, 64, 48, 1, 0, raw={})
    tr = H.TrackAnnotation(1, 0, {}, frozenset(), frozenset())
    vt = H.make_video_task(ep, H.EpisodeAnnotations("e", (48, 64), 10, {1: tr}), lambda: None, R["VideoTask"])
    assert vt.recording_key == "r" and vt.n_eval_frames == 10 and vt.object_ids == (1,)


def test_cpu_snapshot_branch_identical():
    frames, tr = make_video(T=24)
    S = 32
    fr = H.area_resize_rgb(frames, S)
    pm = H.area_threshold_prompt(torch.from_numpy(tr.masks[0]), S)
    m = ToyColorModel()
    pre = H.causal_rollout(m, fr, 0, pm, start=1, end=10, policy="spread", max_mem=4)
    hmm = {1: H.OnlineHMMv3bState()}
    for t in range(1, 10):
        hmm[1].step(0.3 * t - 1, pre.mask_logits[t], 0.8)
    snap = H.snapshot_stream_state(hmm, pre.history, {"t": 10})
    json.dumps(snap["hmm"])
    h1, hist1, ex1 = H.restore_stream_state(snap)
    h2, hist2, _ = H.restore_stream_state(snap)
    assert ex1 == {"t": 10} and h1[1] == hmm[1]
    a = H.causal_rollout(m, fr, 0, pm, start=10, end=24, policy="spread", max_mem=4, history=hist1)
    b = H.causal_rollout(m, fr, 0, pm, start=10, end=24, policy="spread", max_mem=4, history=hist2)
    full = H.causal_rollout(m, fr, 0, pm, start=1, end=24, policy="spread", max_mem=4)
    for t in range(10, 24):
        assert torch.equal(a.mask_logits[t], b.mask_logits[t]) and torch.equal(a.mask_logits[t], full.mask_logits[t])
        assert a.memory_used[t] == full.memory_used[t]
        assert h1[1].step(0.1, a.mask_logits[t], 0.7) == h2[1].step(0.1, b.mask_logits[t], 0.7)
    # snapshot is deep: mutating the source history frames does not leak into restored state
    pre.history[0].frame_u8.fill_(0)
    _h3, hist3, _ = H.restore_stream_state(snap)
    assert torch.equal(hist3[0].frame_u8, hist1[0].frame_u8)


def test_cpu_checkpoint_loader():
    d = _scratch_dir()
    sd = {"w": torch.arange(6.0).reshape(2, 3)}
    p = d / "ck.pt"
    torch.save({"ema_state_dict": sd, "model_state_dict": {"w": torch.zeros(2, 3)}, "model_preset": "toy",
                "model_config": {"preset_name": "toy"}}, p)
    b = H.load_oracle_checkpoint(p, which="ema", expect_sha256=H.file_sha256(p))
    assert b.model_preset == "toy" and torch.equal(b.state_dict["w"], sd["w"])
    assert torch.equal(H.load_oracle_checkpoint(p, which="raw").state_dict["w"], torch.zeros(2, 3))
    for kw, exc in (({"expect_sha256": "0" * 64}, ValueError), ({"which": "bogus"}, ValueError)):
        try:
            H.load_oracle_checkpoint(p, **kw)
        except exc:
            pass
        else:
            raise AssertionError(kw)
    p2 = d / "ck2.pt"
    torch.save({"model_state_dict": sd}, p2)
    try:
        H.load_oracle_checkpoint(p2, which="ema")
    except KeyError:
        pass
    else:
        raise AssertionError("silent EMA fallback")


# ---------------------------------------------------------------------------------------------------------------
# 3. Stage-1 preprocessing + Platt
# ---------------------------------------------------------------------------------------------------------------


def _native_frames(n: int, h: int, w: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return [np.roll(base, i * 3, axis=1) for i in range(n)]


def test_cpu_preproc_toggles_off_equal_walnut():
    R = ref_ns()
    for (h, w) in ((360, 640), (720, 1280), (1080, 1920), (512, 512), (300, 200)):
        nat = _native_frames(3, h, w)
        pm = np.zeros((h, w), dtype=bool); pm[h // 4:h // 2, w // 3:w // 2] = True
        out = H.stage1_preprocess(H.PreprocConfig(), nat, pm)
        ref_rgb = torch.stack([R["resize_rgb_u8_to_square"](f, 512) for f in nat])
        assert torch.equal(out["rgb"], ref_rgb) and torch.equal(out["prompt"], R["resize_mask_bool_to_square"](pm, 512))
        assert set(out) == {"rgb", "prompt"}
        # each toggle is independent: the untouched outputs stay bit-identical to baseline
        o1 = H.stage1_preprocess(H.PreprocConfig(area_rgb=True), nat, pm)
        assert torch.equal(o1["prompt"], out["prompt"]) and o1["rgb"].shape == out["rgb"].shape
        o2 = H.stage1_preprocess(H.PreprocConfig(area_prompt=True), nat, pm)
        assert torch.equal(o2["rgb"], out["rgb"])
        o3 = H.stage1_preprocess(H.PreprocConfig(native_640=True), nat, pm, source_hw=(h, w))
        assert torch.equal(o3["rgb"], out["rgb"]) and torch.equal(o3["prompt"], out["prompt"])
        assert o3["rgb_native_view"].shape == (3, 3, 640, 640)
        try:
            H.stage1_preprocess(H.PreprocConfig(native_640=True), nat, pm)
        except ValueError as exc:
            assert "source_hw" in str(exc)
        else:
            raise AssertionError("native_640 without manifest source_hw accepted")
        if (h, w) != (512, 512):   # a 512^2 cache passed off as native is rejected
            cache = [np.ascontiguousarray(R["resize_rgb_u8_to_square"](f, 512).permute(1, 2, 0).numpy()) for f in nat]
            try:
                H.stage1_preprocess(H.PreprocConfig(native_640=True), cache, pm, source_hw=(h, w))
            except ValueError as exc:
                assert "refusing" in str(exc)
            else:
                raise AssertionError("512^2 cache accepted by stage1_preprocess(native_640)")


def test_cpu_area_rgb_exact():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (2, 3, 1024, 2048), dtype=torch.uint8, generator=g)
    y = H.area_resize_rgb(x, 512)
    # integer 2x / 4x factors: exact mean of the block, rounded half-to-even
    ref = x.double().reshape(2, 3, 512, 2, 512, 4).mean((3, 5))
    assert torch.equal(y, ref.round().to(torch.uint8))
    ref2 = F.interpolate(x.float(), size=(512, 512), mode="area").round().clamp(0, 255).to(torch.uint8)
    assert torch.equal(y, ref2)
    try:
        H.area_resize_rgb(x.float(), 512)
    except ValueError:
        pass
    else:
        raise AssertionError("non-uint8 accepted")


def _thin_shapes(seed: int, n: int, hw=(1024, 1024)) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    H_, W_ = hw
    yy, xx = np.mgrid[0:H_, 0:W_]
    for i in range(n):
        m = np.zeros(hw, dtype=bool)
        kind = i % 3
        if kind == 0:     # thin line, 1-3 px wide, random angle
            th = rng.uniform(0, np.pi)
            c = rng.uniform(200, 800, 2)
            dist = np.abs((yy - c[0]) * np.cos(th) - (xx - c[1]) * np.sin(th))
            along = np.abs((yy - c[0]) * np.sin(th) + (xx - c[1]) * np.cos(th))
            m = (dist < rng.uniform(0.5, 1.6)) & (along < rng.uniform(80, 300))
        elif kind == 1:   # small blob, radius 1-4 px
            c = rng.uniform(100, 900, 2)
            m = (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= rng.uniform(1.0, 4.0) ** 2
        else:             # thin ring
            c = rng.uniform(300, 700, 2)
            r = np.sqrt((yy - c[0]) ** 2 + (xx - c[1]) ** 2)
            m = np.abs(r - rng.uniform(30, 120)) < rng.uniform(0.6, 1.5)
        if m.any():
            out.append(m)
    return out


def test_cpu_thin_prompt_iou_lift():
    shapes = _thin_shapes(0, 30)
    S = 256  # 4x downsample
    iou_n, iou_a, vanish_n, vanish_a = [], [], 0, 0
    for m in shapes:
        near = H.baseline_resize_mask(m, S)
        area = H.area_threshold_prompt(torch.from_numpy(m), S)
        iou_n.append(H.mask_iou_at_native(m, near))
        iou_a.append(H.mask_iou_at_native(m, area))
        vanish_n += int(near.sum() == 0)
        vanish_a += int(area.sum() == 0)
    assert vanish_a == 0, "area-thresholded prompt must never vanish"
    assert vanish_n > 0, "test set must contain prompts nearest drops entirely"
    assert np.mean(iou_a) > np.mean(iou_n) + 0.05, (np.mean(iou_a), np.mean(iou_n))
    assert sum(a + 1e-9 >= n for a, n in zip(iou_a, iou_n)) >= int(0.8 * len(shapes))
    # thick prompts: (near-)standard 50 % coverage rule
    big = np.zeros((1024, 1024), dtype=bool); big[100:700, 200:900] = True
    assert H.mask_iou_at_native(big, H.area_threshold_prompt(torch.from_numpy(big), S)) == 1.0
    edge = np.zeros((1024, 1024), dtype=bool); edge[101:703, 202:905] = True
    a = H.area_threshold_prompt(torch.from_numpy(edge), S)
    cov = F.interpolate(torch.from_numpy(edge).float()[None, None], size=(S, S), mode="area")[0]
    r50 = (cov >= 0.5).float()
    assert torch.equal(a, r50)                            # regular objects: exactly the 50 % rule
    blk = np.zeros((64, 64), dtype=bool); blk[0:41, 0:64] = True     # bug-hunter #2301 repro: K=164, edge row cov 0.25
    ab = H.area_threshold_prompt(torch.from_numpy(blk), 16)
    assert int(ab.sum()) == 160
    assert H.area_threshold_prompt(torch.zeros(64, 64, dtype=torch.bool), 16).sum() == 0
    one = torch.zeros(64, 64, dtype=torch.bool); one[5, 9] = True
    assert H.area_threshold_prompt(one, 16).sum() == 1


def test_cpu_native_640_not_upscaled():
    nat = _native_frames(2, 720, 1280, seed=3)
    t = torch.stack([torch.from_numpy(f).permute(2, 0, 1) for f in nat])
    v = H.native_view(t, 640, source_hw=(720, 1280))
    up = F.interpolate(torch.stack([H.baseline_resize_rgb(f, 512) for f in nat]).float(), size=(640, 640), mode="bilinear",
                       align_corners=False).round().clamp(0, 255).to(torch.uint8)
    assert v.shape == up.shape and not torch.equal(v, up)
    assert (v.float() - up.float()).abs().mean() > 5.0
    assert torch.equal(v, F.interpolate(t.float(), size=(640, 640), mode="area").round().clamp(0, 255).to(torch.uint8))
    cache = torch.stack([H.baseline_resize_rgb(f, 512) for f in nat])
    try:
        H.native_view(cache, 640, source_hw=(720, 1280))
    except ValueError as e:
        assert "refusing" in str(e)
    else:
        raise AssertionError("512^2 cache accepted as a native source")
    small = torch.randint(0, 256, (1, 3, 480, 600), dtype=torch.uint8)
    assert H.native_view(small, 640, source_hw=(480, 600)).shape == (1, 3, 640, 640)   # true native < 640: bilinear up OK
    # mixed axes (one side < 640, the other > 640: SA-V 864x480, MOSE 472x960, 1024x461): antialiased on the shrinking axis
    for (hh, ww) in ((480, 864), (960, 472), (461, 1024)):
        yy, xx = torch.meshgrid(torch.arange(hh), torch.arange(ww), indexing="ij")
        nyq = ((((yy + xx) % 2) * 255).to(torch.uint8))[None, None].expand(1, 3, hh, ww).contiguous()
        v = H.native_view(nyq, 640, source_hw=(hh, ww))
        ref = F.interpolate(nyq.float(), size=(640, 640), mode="bilinear", align_corners=False, antialias=True)
        assert torch.equal(v, ref.round().clamp(0, 255).to(torch.uint8))
        naive = F.interpolate(nyq.float(), size=(640, 640), mode="bilinear", align_corners=False)
        assert float(v.float().std()) < float(naive.std()) - 2.0, (hh, ww)


def test_cpu_platt():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 200_000)
    a0, b0 = 1.7, -0.4
    y = (rng.random(x.size) < 1 / (1 + np.exp(-(a0 * x + b0)))).astype(np.int64)
    e = 1 / (1 + np.exp(-x))
    a, b = H.fit_platt(e, y)
    assert abs(a - a0) < 0.03 and abs(b - b0) < 0.03, (a, b)
    assert H.fit_platt(e, y) == (a, b)
    # stream fit: void frames excluded exactly
    streams = [H.StreamEmissions(f"rec{i}", x[i * 1000:(i + 1) * 1000].copy(), y[i * 1000:(i + 1) * 1000].copy()) for i in range(20)]
    for s in streams:
        s.labels[::7] = -1
    cal = H.fit_platt_on_streams(streams, ["evalA", "evalB"])
    pert = []
    for s in streams:
        o = s.occ_logits.copy()
        o[s.labels < 0] = rng.normal(0, 50, int((s.labels < 0).sum()))
        pert.append(dataclasses.replace(s, occ_logits=o))
    cal2 = H.fit_platt_on_streams(pert, ["evalA"])
    assert (cal.a, cal.b, cal.n_fit) == (cal2.a, cal2.b, cal2.n_fit)
    assert cal.n_fit == sum(int((s.labels >= 0).sum()) for s in streams)
    cal_rt = H.PlattCalibration.from_json(cal.to_json())
    assert cal_rt == cal and cal.to_json() == cal_rt.to_json()
    try:
        H.fit_platt_on_streams(streams, ["rec3"])
    except ValueError as exc:
        assert "leak" in str(exc)
    else:
        raise AssertionError("dev/eval leak not detected")
    xs = np.linspace(-10, 10, 41)
    np.testing.assert_allclose(1 / (1 + np.exp(-np.array([cal.calibrated_logit(v) for v in xs]))), cal.apply(1 / (1 + np.exp(-xs))),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cal.apply(torch.from_numpy(e[:100])).numpy(), cal.apply(e[:100]), rtol=1e-12)
    assert H.fit_platt(e[:10], np.ones(10)) == (1.0, 0.0)


# ---------------------------------------------------------------------------------------------------------------
# 4. Metrics: unknown_void exclusion
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_score_track_void_excluded():
    frames, tr = make_video(T=24)
    hw = tuple(frames.shape[-2:])
    g = torch.Generator().manual_seed(0)
    preds = {t: (torch.from_numpy(tr.masks[t]) if t in tr.masks else torch.zeros(hw, dtype=torch.bool)) for t in range(24)}
    preds[13] = torch.ones(hw, dtype=torch.bool)  # FP on an absent frame
    s0 = H.score_track(preds, tr, range(24), hw)
    p2 = dict(preds)
    for v in tr.unknown_void:
        p2[v] = torch.rand(hw, generator=g) > 0.5
    s1 = H.score_track(p2, tr, range(24), hw)
    assert s0 == s1
    assert s0["n_void_excluded"] == len(tr.unknown_void) and s0["absent_fp"] == 1
    assert s0["n_scored"] == 23 - len(tr.unknown_void)
    # void label perturbation: turning a void frame into a wrong 'visible' label changes the score (sanity)
    tr_bad = dataclasses.replace(tr, unknown_void=frozenset(), masks={**tr.masks, 5: ~tr.masks[4]})
    assert H.score_track(p2, tr_bad, range(24), hw)["JF"] != s0["JF"]
    # perfect predictions -> J = F = 1 on the scored frames when absent frames predicted empty
    preds[13] = torch.zeros(hw, dtype=torch.bool)
    s2 = H.score_track(preds, tr, range(24), hw)
    assert s2["J"] == 1.0 and s2["F"] == 1.0 and s2["absent_fp"] == 0


# ---------------------------------------------------------------------------------------------------------------
# 5. Causality + probes
# ---------------------------------------------------------------------------------------------------------------


def test_cpu_causality_streams():
    s = make_stream(80, 0, "r0")
    k = 37
    rng = np.random.default_rng(9)
    occ = s.occ_logits.copy(); occ[k + 1:] = rng.normal(0, 9, occ.size - k - 1)
    ml = list(s.mask_logits)
    for t in range(k + 1, len(ml)):
        ml[t] = torch.randn(8, 8) * 9
    pc = s.pair_corr.copy(); pc[k + 1:] = rng.uniform(-1, 1, pc.size - k - 1)
    s2 = dataclasses.replace(s, occ_logits=occ, mask_logits=tuple(ml), pair_corr=pc)
    a, b = H.run_hmm_stream(s), H.run_hmm_stream(s2)
    for x, y in zip(a, b):
        assert x[:k + 1] == y[:k + 1] and x != y
    cal = H.PlattCalibration(1.3, -0.2, 1, ("d",))
    assert H.run_hmm_stream(s, platt=cal)[0][:k + 1] == H.run_hmm_stream(s2, platt=cal)[0][:k + 1]
    fa, fb = H.stream_presence_features(s, a[0]), H.stream_presence_features(s2, b[0])
    assert torch.equal(fa[:k + 1], fb[:k + 1]) and not torch.equal(fa, fb)
    torch.manual_seed(0)
    gru = H.CausalPresenceGRU32().eval()
    with torch.no_grad():
        la, lb = gru(fa[None])[0], gru(fb[None])[0]
        assert torch.equal(la[:k + 1], lb[:k + 1])
        h = None
        steps = []
        for t in range(fa.shape[0]):
            y, h = gru.step(fa[t], h)
            steps.append(y)
        torch.testing.assert_close(torch.stack(steps), la, rtol=1e-5, atol=1e-6)


def test_cpu_causality_rollout_and_p2():
    native, tr = make_video(T=32, seed=1)
    S = 32
    fr = H.area_resize_rgb(native, S)
    pm = H.area_threshold_prompt(torch.from_numpy(tr.masks[0]), S)
    m = ToyColorModel()
    k = 17
    nat2 = native.clone()
    nat2[k + 1:] = torch.randint(0, 256, nat2[k + 1:].shape, dtype=torch.uint8)
    fr2 = H.area_resize_rgb(nat2, S)
    assert torch.equal(fr[:k + 1], fr2[:k + 1])
    for pol in ("spread", "recent2", "quality", "two_timescale"):
        a = H.causal_rollout(m, fr, 0, pm, start=1, end=32, policy=pol, max_mem=6)
        b = H.causal_rollout(m, fr2, 0, pm, start=1, end=32, policy=pol, max_mem=6)
        for t in range(1, k + 1):
            assert torch.equal(a.mask_logits[t], b.mask_logits[t]) and a.memory_used[t] == b.memory_used[t]
            assert all(a.history[i].frame_idx < t for i in a.memory_used[t])
        assert any(not torch.equal(a.mask_logits[t], b.mask_logits[t]) for t in range(k + 1, 32))
    tr_p2 = H.TrackAnnotation(tr.track_id, 0, tr.masks, tr.verified_absent, tr.unknown_void)
    pmn = torch.from_numpy(tr.masks[0]).float()
    for frac in (0.05, 0.10, 0.20):
        cfg = H.P2Config(budget=frac, conf_trigger=1.1, reliable_conf=0.3, img_size=S)
        ra = H.run_p2_probe(m, native, tr_p2, pmn, end=32, cfg=cfg, max_mem=4, return_preds=True)
        rb = H.run_p2_probe(m, nat2, tr_p2, pmn, end=32, cfg=cfg, max_mem=4, return_preds=True)
        assert ra["ledger"][:k] == rb["ledger"][:k] and ra["per_frame_action"][:k] == rb["per_frame_action"][:k]
        for t in range(1, k + 1):
            assert torch.equal(ra["causal_preds"][t], rb["causal_preds"][t]), (frac, t)


def test_cpu_p2_exact_budget():
    native, tr = make_video(T=64, seed=2, absent=(20, 21, 22, 40, 41))
    S = 32
    pmn = torch.from_numpy(tr.masks[0]).float()
    m = ToyColorModel()
    for frac in (0.05, 0.10, 0.20):
        for trig in (1.1, 0.7):   # 1.1 == always trigger (saturates the budget)
            r = H.run_p2_probe(m, native, tr, pmn, end=64, cfg=H.P2Config(budget=frac, conf_trigger=trig, reliable_conf=0.3, img_size=S),
                               max_mem=4)
            for (_t, base, extra) in r["ledger"]:
                assert extra <= math.floor(frac * base + 1e-9), (frac, base, extra)
            assert r["base_passes"] == 63 and r["extra_passes"] <= math.floor(frac * 63 + 1e-9)
            assert r["extra_passes"] == r["spent"]["roi"] + r["spent"]["alt_bank"]
            if trig > 1.0:
                assert r["extra_passes"] == math.floor(frac * 63 + 1e-9), (frac, r["extra_passes"])
                assert r["actions"]["base"] + r["actions"]["roi"] + r["actions"]["alt_bank"] == 63
            assert math.isfinite(r["causal"]["JF"]) and r["oracle"]["JF"] >= r["causal"]["JF"] - 1e-12
            assert r["causal"]["n_void_excluded"] == len([v for v in tr.unknown_void if v > 0])
    b = H.ComputeBudget(0.10)
    for _ in range(9):
        b.on_base_pass()
        assert not b.can_spend()
    b.on_base_pass()
    assert b.can_spend()
    b.spend()
    try:
        b.spend()
    except RuntimeError:
        pass
    else:
        raise AssertionError("budget overspend not detected")
    for bad in (-0.1, 1.5):
        try:
            H.ComputeBudget(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


def test_cpu_p2_alt_bank_path():
    native, tr = make_video(T=40, seed=4, absent=(14, 15, 16, 17, 18, 19), void=())
    pmn = torch.from_numpy(tr.masks[0]).float()
    m = ToyColorModel()
    # absent frames -> the toy model's occ logit goes negative (causal occlusion cue) -> alternate pre-occlusion bank
    r = H.run_p2_probe(m, native, tr, pmn, end=40, cfg=H.P2Config(budget=0.2, conf_trigger=1.1, reliable_conf=0.3, img_size=32),
                       max_mem=4)
    sp = r["per_frame_spent"]
    assert r["spent"]["alt_bank"] > 0 and r["spent"]["roi"] > 0, (r["spent"], sp)
    assert all(sp[t - 1] != "roi" for t in range(14, 20)), sp            # never zoom on an occluded frame
    assert all(sp[t - 1] != "alt_bank" for t in range(1, 14)), sp        # never alt-bank before an occlusion
    assert r["extra_passes"] == r["spent"]["roi"] + r["spent"]["alt_bank"]
    acts = r["per_frame_action"]
    assert all(a == "base" or a == s_ for a, s_ in zip(acts, sp))      # a chosen candidate was actually computed
    # empty prompt and no reliable frame -> neither box nor snapshot -> nothing spendable
    r2 = H.run_p2_probe(m, native, tr, torch.zeros_like(pmn), end=40,
                        cfg=H.P2Config(budget=0.2, conf_trigger=1.1, reliable_conf=2.0, img_size=32), max_mem=4)
    assert r2["extra_passes"] == 0 and r2["actions"]["base"] == 39


def test_cpu_p0_probe():
    dev = [make_stream(120, i, f"dev{i}") for i in range(8)]
    ev = [make_stream(120, 100 + i, f"ev{i}") for i in range(6)]
    params, acc = H.retune_hmm(dev)
    params2, acc2 = H.retune_hmm(dev)
    assert params == params2 and acc == acc2 and 0.0 <= acc <= 1.0 and set(params) == set(H.HMM_RETUNE_GRID)
    gru = H.train_presence_gru(dev, epochs=8, seed=0)
    gru2 = H.train_presence_gru(dev, epochs=8, seed=0)
    for p1, p2 in zip(gru.parameters(), gru2.parameters()):
        assert torch.equal(p1, p2)
    cal = H.fit_platt_on_streams(dev, [s.recording_id for s in ev])
    pparams, pacc = H.retune_hmm(dev, platt=cal)
    assert H.retune_hmm(dev, platt=cal) == (pparams, pacc) and 0.0 <= pacc <= 1.0
    res = H.run_p0_probe(ev, params, gru, platt=cal, platt_hmm_params=pparams)
    res_b = H.run_p0_probe(ev, params, gru, platt=cal)
    assert res_b["hmm_retuned"] == res["hmm_retuned"]
    assert set(res) == {"hmm_default", "hmm_retuned", "gru32", "hmm_retuned_platt"}
    n_lab = sum(int((s.labels >= 0).sum()) for s in ev)
    assert all(v["n"] == n_lab for v in res.values())
    # void invariance of retune / GRU training: perturb void-frame emissions and labels-free values
    rng = np.random.default_rng(5)
    dev_p = []
    for s in dev:
        o = s.occ_logits.copy()
        o[s.labels < 0] += rng.normal(0, 5, int((s.labels < 0).sum()))
        dev_p.append(dataclasses.replace(s, occ_logits=o))
    # retune: void frames still drive the causal HMM state, so only the *scoring* is void-free; check that
    # presence_accuracy itself ignores void decisions exactly
    dec = rng.random(50) < 0.5
    lab = rng.integers(-1, 2, 50)
    dec2 = dec.copy(); dec2[lab < 0] = ~dec2[lab < 0]
    assert H.presence_accuracy(dec, lab) == H.presence_accuracy(dec2, lab)
    # GRU loss ignores void-frame *labels*: flipping void-frame label sign (-1 -> other negative) is a no-op
    dev_l = [dataclasses.replace(s, labels=np.where(s.labels < 0, -7, s.labels)) for s in dev]
    g3 = H.train_presence_gru(dev_l, epochs=8, seed=0)
    for p1, p2 in zip(gru.parameters(), g3.parameters()):
        assert torch.equal(p1, p2)
    del dev_p


def test_cpu_p1_policies_and_swaps():
    native, tr = make_video(T=48, seed=6, absent=(30, 31, 32))
    S = 32
    fr = H.area_resize_rgb(native, S)
    pm = H.area_threshold_prompt(torch.from_numpy(tr.masks[0]), S)
    m = ToyColorModel()
    r16 = H.run_p1_policies(m, fr, tr, pm, end=48, max_mem=16)
    assert set(r16) == {"spread", "recent2", "mk6", "mk8"} and all(math.isfinite(v) for v in r16.values())
    r6 = H.run_p1_policies(m, fr, tr, pm, end=48, max_mem=6)
    assert set(r6) == {"spread", "recent2"}
    sw = H.single_slot_swap_probe(m, fr, tr, pm, t_branch=28, policy="spread", max_mem=6, horizon=16, n_swaps=5, seed=3)
    sw2 = H.single_slot_swap_probe(m, fr, tr, pm, t_branch=28, policy="spread", max_mem=6, horizon=16, n_swaps=5, seed=3)
    assert sw == sw2 and len(sw) == 5
    for rec in sw:
        assert rec["inserted_frame"] < 28 and rec["evicted_frame"] < 28 and rec["inserted_frame"] != rec["evicted_frame"]
        assert math.isfinite(rec["dJF"])
    sw_fifo = H.single_slot_swap_probe(m, fr, tr, pm, t_branch=28, policy="spread", max_mem=6, n_swaps=5, seed=3, continuation="fifo")
    assert [r_["slot"] for r_ in sw_fifo] == [r_["slot"] for r_ in sw] and len(sw_fifo) == 5
    sw_mk = H.single_slot_swap_probe(m, fr, tr, pm, t_branch=40, policy="mk6", max_mem=16, n_swaps=3, seed=0)
    assert len(sw_mk) == 3
    # the bank pool during the continuation only ever contains bank frames + post-branch frames (< t)
    pre = H.causal_rollout(m, fr, 0, pm, start=1, end=28, policy="spread", max_mem=6)
    bank = H.select_by_menu(pre.history, "spread", 6)
    cont = H.causal_rollout(m, fr, 0, pm, start=28, end=44, policy="recent_fifo", max_mem=6, history=pre.history, bank=bank)
    n0 = len(pre.history)
    for t, ids in cont.memory_used.items():
        assert all((i in bank) or (n0 <= i) for i in ids) and all(cont.history[i].frame_idx < t for i in ids)
    frz = H.causal_rollout(m, fr, 0, pm, start=28, end=44, policy="recent_fifo", max_mem=6, history=pre.history, bank=bank,
                           freeze_bank=True)
    assert all(ids == sorted(bank) for ids in frz.memory_used.values())   # frozen bank: every slot resident all horizon


# ---------------------------------------------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------------------------------------------


def test_gpu_area_rgb_matches_cpu():
    _need_cuda()
    g = torch.Generator().manual_seed(1)
    out = {}
    for (h, w) in ((1080, 1920), (720, 1280), (1024, 2048), (360, 640), (513, 777)):
        x = torch.randint(0, 256, (4, 3, h, w), dtype=torch.uint8, generator=g)
        c = H.area_resize_rgb(x, 512)
        gg = H.area_resize_rgb(x.cuda(), 512).cpu()
        diff = (c.int() - gg.int()).abs()
        out[f"{h}x{w}"] = {"max_abs": int(diff.max()), "n_diff": int((diff > 0).sum())}
        assert torch.equal(c, gg), out          # bit-exact area parity CPU vs CUDA
    print("area_rgb cpu-vs-gpu", out)


def test_gpu_no_host_sync_preproc():
    _need_cuda()
    dev = torch.device("cuda")
    x = torch.randint(0, 256, (8, 3, 1080, 1920), dtype=torch.uint8, device=dev)
    m = torch.zeros(1080, 1920, dtype=torch.bool, device=dev)
    m[500:502, 100:1500] = True
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        a = H.area_resize_rgb(x, 512)
        p = H.area_threshold_prompt(m, 512)
        v = H.native_view(x, 640, source_hw=(1080, 1920))
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    torch.cuda.synchronize()
    assert a.shape == (8, 3, 512, 512) and p.shape == (1, 512, 512) and v.shape == (8, 3, 640, 640)
    assert a.is_cuda and p.is_cuda and v.is_cuda
    assert torch.equal(p.cpu(), H.area_threshold_prompt(m.cpu(), 512))
    assert int(p.sum()) > 0


def test_gpu_preproc_cuda_graph_capturable():
    """Stronger no-sync proof than sync_debug_mode: any host sync / data-dependent shape aborts graph capture."""
    _need_cuda()
    x = torch.randint(0, 256, (4, 3, 720, 1280), dtype=torch.uint8, device="cuda")
    m = torch.zeros(720, 1280, dtype=torch.bool, device="cuda")
    m[300:301, 50:1200] = True
    fn = lambda: (H.area_resize_rgb(x, 512), H.area_threshold_prompt(m, 512), H.native_view(x, 640, source_hw=(720, 1280)))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = fn()
    x.copy_(torch.randint(0, 256, x.shape, dtype=torch.uint8, device="cuda"))
    m.zero_(); m[100:102, 10:600] = True
    g.replay()
    torch.cuda.synchronize()
    ref = fn()
    for a, b in zip(outs, ref):
        assert torch.equal(a, b)


def test_gpu_native_view_mixed_axes():
    _need_cuda()
    g = torch.Generator().manual_seed(3)
    res = {}
    for (hh, ww) in ((480, 864), (960, 472), (461, 1024), (720, 1280)):
        x = torch.randint(0, 256, (2, 3, hh, ww), dtype=torch.uint8, generator=g)
        c = H.native_view(x, 640, source_hw=(hh, ww))
        xg = x.cuda()
        torch.cuda.synchronize()
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            gg = H.native_view(xg, 640, source_hw=(hh, ww))
        finally:
            torch.cuda.set_sync_debug_mode(prev)
        d = (c.int() - gg.cpu().int()).abs()
        res[f"{hh}x{ww}"] = {"max_abs": int(d.max()), "n_diff": int((d > 0).sum())}
        assert int(d.max()) <= 1, res
    print("native_view cpu-vs-gpu", res)


def test_gpu_stage1_device_parity():
    _need_cuda()
    nat = _native_frames(3, 720, 1280, seed=7)
    pm = np.zeros((720, 1280), dtype=bool); pm[300:302, 100:900] = True
    for cfg in (H.PreprocConfig(), H.PreprocConfig(area_rgb=True, area_prompt=True, native_640=True)):
        c = H.stage1_preprocess(cfg, nat, pm, "cpu", source_hw=(720, 1280))
        g = H.stage1_preprocess(cfg, nat, pm, "cuda", source_hw=(720, 1280))
        assert set(c) == set(g)
        for k in c:
            assert g[k].is_cuda
            assert torch.equal(c[k], g[k].cpu()), k
        assert torch.equal(c["prompt"], g["prompt"].cpu())


def test_gpu_preproc_throughput():
    _need_cuda()
    x = torch.randint(0, 256, (16, 3, 1080, 1920), dtype=torch.uint8, device="cuda")
    m = torch.rand(1080, 1920, device="cuda") > 0.99
    res = {}
    for name, fn in (("area_rgb_512_x16_1080p", lambda: H.area_resize_rgb(x, 512)),
                     ("native_640_x16_1080p", lambda: H.native_view(x, 640, source_hw=(1080, 1920))),
                     ("area_prompt_512_1080p", lambda: H.area_threshold_prompt(m, 512))):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 20
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        res[name] = (time.perf_counter() - t0) / n * 1e3
    print("preproc ms", res)
    TIMINGS.update(res)


TIMINGS: dict[str, float] = {}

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
        names = [n for n in names if n.startswith("test_gpu_")]
    results = {}
    fails = 0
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
        print(f"{st:6s} {dt:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        files = [Path(H.__file__).resolve(), Path(__file__).resolve()]
        rec = {"mode": mode, "results": results, "fails": fails, "timings_ms": TIMINGS,
               "device": torch.cuda.get_device_name(0) if HAS_CUDA else "cpu", "torch": torch.__version__,
               "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
        p = Path(out_json)
        old = json.loads(p.read_text()) if p.exists() else {}
        old[mode] = rec
        p.write_text(json.dumps(old, indent=1, sort_keys=True))
    return 1 if fails else 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "all"), nargs="?", default="all")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.exit(_run(a.mode, a.json))
