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


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": G.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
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
    try:
        r = G.merge_and_evaluate(union, eps, G.PolicyCfg(W=a.window), B=int(a.bootstrap))
        r["subset"] = getattr(a, "subset", "")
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


def kernels(_a: Any) -> dict[str, Any]:
    import re

    src = (Path(G.__file__)).read_text()
    pats = (r"@triton\.jit", r"@gluon\.jit", r"\bload_inline\b", r"\bcpp_extension\b", r"(?<![A-Za-z_.])tl\.load\b",
            r"__global__", r"^\s*import triton", r"^\s*from triton")
    found = [p for p in pats if re.search(p, src, flags=re.M)]
    return {"custom_kernel_markers": found, "pure_torch": not found, "fails": ["custom kernel"] if found else []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "shard", "merge", "gates", "parity", "kernels"))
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
    a = ap.parse_args()
    if a.mode == "cpu":
        sys.exit(_run_cpu(a.json))
    if a.mode == "shard" and a.shard == "auto":          # 2-node launcher: RANK / WORLD_SIZE pick the shard
        a.shard = f"{int(os.environ.get('RANK', '0'))}/{int(os.environ.get('WORLD_SIZE', '1'))}"
    fn = {"shard": G.run_shard, "merge": merge, "gates": gates, "parity": parity, "kernels": kernels}[a.mode]
    r = fn(a)
    if a.mode == "shard":
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(a.out_dir) / f"shard_{a.shard.replace('/', 'of')}.json").write_text(json.dumps({**r, "files_sha256": G.files_sha256()}, indent=1))
        a.json = a.json if int(os.environ.get("RANK", "0")) == 0 else None
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g19] {a.mode} done fails={r.get('fails') if isinstance(r, dict) else None}", flush=True)
    sys.exit(1 if isinstance(r, dict) and r.get("fails") else 0)
