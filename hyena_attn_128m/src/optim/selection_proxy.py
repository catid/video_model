"""Wave-22 leak-free multi-dataset mid-run checkpoint selection proxy.

Motivation
----------
Up to Wave 21, periodic and final multi-EMA ``best.ckpt`` selection scored every EMA shadow on
``val_davis17.json``, which is the same 30-video set used for the final DAVIS-17 report. That has
two problems:

1. Selection bias: the reported DAVIS number is partly the result of picking the maximum over
   checkpoints and shadows on that same set.
2. Poor tracking of the 5-dataset mean. In R20 on ``foureyes``, the DAVIS-selected peak
   ``best.ckpt`` (``73.15%`` D) scored ``71.60%`` on 5-ds, ``0.42`` below the final checkpoint.

This module builds a small selection manifest that is disjoint from training and from all 5 final
evaluation manifests. It also combines per-manifest multi-EMA results into one selection score.

Proxy pool
----------
``val_autolabel_v2_full.json`` (1267 internal-val clips) minus every uid in the 5 eval manifests,
minus every ``(source_dataset, source_video)`` that appears in an eval manifest, minus every source
video in the train manifests. At most one clip is kept per source video. From the remaining clips
(1061 on the 2026-11-27 release) the builder draws a deterministic sample stratified by source:

* ``hard`` bucket: MOSE-like crowded / distractor / long-occlusion sources (``mosev2``,
  ``lvos_v2``, ``burst``, ``dancetrack``, ``personpath22``, ``bdd100k_mot``, ...).
* ``general`` bucket: all other sources (``sav``, ``vidor``, ``lvvis``, ``trackingnet``, ...).

The ``hard`` bucket is allocated uniformly across sources (water-filling round-robin), so
``bdd100k_mot`` cannot crowd out the scarcer MOSE-like ``mosev2`` / ``burst`` / ``lvos_v2``
clips. The ``general`` bucket is allocated proportionally to source pool size, which mirrors the
AL-v2 eval source mix.

Default-OFF integration: ``eval.select_metric: davis`` keeps the exact legacy selection behaviour.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

DEFAULT_PROXY_SEED = 20261130
DEFAULT_HARD_SOURCES: Tuple[str, ...] = (
    "mosev2",
    "lvos_v2",
    "burst",
    "dancetrack",
    "personpath22",
    "bdd100k_mot",
    "ua_detrac",
    "animaltrack",
)
DEFAULT_PROXY_DATASETS: Tuple[str, ...] = ("autolabel_v2",)
SELECT_METRICS: Tuple[str, ...] = ("davis", "proxy", "mix")
DEFAULT_MIX_WEIGHTS: Dict[str, float] = {"davis17": 0.25, "proxy": 0.75}

DEFAULT_FULL_MANIFEST = "/home/catid/distill_vos_env/data/manifests/val_autolabel_v2_full.json"
DEFAULT_EVAL_MANIFESTS: Tuple[str, ...] = (
    "/home/catid/edge_video_env/data/manifests/val_davis17.json",
    "/home/catid/edge_video_env/data/manifests/val_mose_dev.json",
    "/home/catid/edge_video_env/data/manifests/val_ytvos19_dev.json",
    "/home/catid/distill_vos_env/data/manifests/val_autolabel.json",
    "/home/catid/distill_vos_env/data/manifests/val_autolabel_v2.json",
)
DEFAULT_TRAIN_MANIFESTS: Tuple[str, ...] = (
    "/home/catid/distill_vos_env/data/manifests/train_distill_v2_clips.json",
    "/home/catid/distill_vos_env/data/manifests/train_distill_clips.json",
    "/home/catid/distill_vos_env/data/manifests/train_autolabel_v2.json",
    "/home/catid/distill_vos_env/data/manifests/train_autolabel.json",
)
DEFAULT_PROXY_OUT = "/home/catid/distill_vos_env/data/manifests/val_select_proxy.json"


# ----------------------------------------------------------------------------------------------
# Manifest helpers
# ----------------------------------------------------------------------------------------------
def _load_manifest(path_or_obj: str | Path | Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(path_or_obj, Mapping):
        return dict(path_or_obj)
    with open(path_or_obj, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, Mapping) or not isinstance(obj.get("videos"), list):
        raise ValueError(f"Manifest {path_or_obj} has no top-level 'videos' list")
    return dict(obj)


def _video_uid(v: Mapping[str, Any]) -> str:
    uid = v.get("uid")
    if uid:
        return str(uid)
    return f"{v.get('dataset', '')}/{v.get('video_id', '')}"


def _video_dataset_key(v: Mapping[str, Any]) -> Tuple[str, str]:
    return (str(v.get("dataset", "")), str(v.get("video_id", "")))


def _video_source_key(v: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    sd, sv = v.get("source_dataset"), v.get("source_video")
    if sd is None or sv is None or str(sv) == "":
        return None
    return (str(sd), str(sv))


def collect_identity_sets(
    manifests: Iterable[str | Path | Mapping[str, Any]],
) -> Dict[str, set]:
    """Return uid / (dataset, video_id) / (source_dataset, source_video) sets across manifests."""
    uids: set = set()
    ds_keys: set = set()
    src_keys: set = set()
    for m in manifests:
        man = _load_manifest(m)
        for v in man["videos"]:
            uids.add(_video_uid(v))
            ds_keys.add(_video_dataset_key(v))
            sk = _video_source_key(v)
            if sk is not None:
                src_keys.add(sk)
    return {"uids": uids, "dataset_keys": ds_keys, "source_keys": src_keys}


def _atomic_write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _allocate_proportional(
    sizes: Mapping[str, int],
    n: int,
    min_per_source: int = 1,
) -> Dict[str, int]:
    """Largest-remainder allocation of ``n`` draws proportional to pool sizes.

    Every non-empty source first receives ``min(min_per_source, size)`` (when ``n`` allows), the
    remainder is split proportionally to the *remaining* pool sizes, and per-source availability is
    never exceeded. Deterministic: ties break by source name.
    """
    keys = sorted(k for k, s in sizes.items() if int(s) > 0)
    alloc = {k: 0 for k in keys}
    if n <= 0 or not keys:
        return alloc
    total_avail = sum(int(sizes[k]) for k in keys)
    n = min(int(n), total_avail)
    if min_per_source > 0 and n >= len(keys):
        for k in keys:
            alloc[k] = min(int(min_per_source), int(sizes[k]))
    remaining = n - sum(alloc.values())
    while remaining > 0:
        cap = {k: int(sizes[k]) - alloc[k] for k in keys if int(sizes[k]) - alloc[k] > 0}
        if not cap:
            break
        cap_tot = float(sum(cap.values()))
        quotas = {k: remaining * cap[k] / cap_tot for k in cap}
        floors = {k: min(cap[k], int(math.floor(q))) for k, q in quotas.items()}
        given = sum(floors.values())
        for k, f in floors.items():
            alloc[k] += f
        left = remaining - given
        if left > 0:
            order = sorted(cap.keys(), key=lambda k: (-(quotas[k] - math.floor(quotas[k])), k))
            for k in order:
                if left <= 0:
                    break
                if alloc[k] < int(sizes[k]):
                    alloc[k] += 1
                    left -= 1
        new_remaining = n - sum(alloc.values())
        if new_remaining >= remaining:
            break
        remaining = new_remaining
    return alloc


def _allocate_uniform(sizes: Mapping[str, int], n: int) -> Dict[str, int]:
    """Water-filling equal allocation (round-robin by source name, capped by availability)."""
    keys = sorted(k for k, s in sizes.items() if int(s) > 0)
    alloc = {k: 0 for k in keys}
    left = min(int(n), sum(int(sizes[k]) for k in keys))
    while left > 0:
        progressed = False
        for k in keys:
            if left <= 0:
                break
            if alloc[k] < int(sizes[k]):
                alloc[k] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def _stratified_round_robin(
    candidates: Sequence[Mapping[str, Any]],
    n: int,
    rng: random.Random,
    min_per_source: int = 1,
    mode: str = "proportional",
) -> List[Mapping[str, Any]]:
    """Deterministic source-stratified draw: proportional to source pool size (min 1 per source).

    Proportional allocation keeps the proxy close to the internal-val source mix (and therefore to
    the AL-v2 eval distribution, which is itself proportional). The ``min_per_source`` floor keeps
    every source represented. Sources are sorted by name and shuffled internally with ``rng``.
    """
    if n <= 0 or not candidates:
        return []
    groups: "OrderedDict[str, List[Mapping[str, Any]]]" = OrderedDict()
    for v in sorted(candidates, key=_video_uid):
        groups.setdefault(str(v.get("source_dataset", "unknown")), []).append(v)
    for key in sorted(groups.keys()):
        rng.shuffle(groups[key])
    sizes = {k: len(g) for k, g in groups.items()}
    if str(mode) == "uniform":
        alloc = _allocate_uniform(sizes, n)
    elif str(mode) == "proportional":
        alloc = _allocate_proportional(sizes, n, min_per_source=min_per_source)
    else:
        raise ValueError(f"allocation mode must be 'uniform' or 'proportional', got {mode!r}")
    picked: List[Mapping[str, Any]] = []
    for key in sorted(groups.keys()):
        picked.extend(groups[key][: alloc.get(key, 0)])
    return picked


# ----------------------------------------------------------------------------------------------
# Builder & verifier
# ----------------------------------------------------------------------------------------------
def build_selection_proxy_manifest(
    full_manifest: str | Path | Mapping[str, Any] = DEFAULT_FULL_MANIFEST,
    eval_manifests: Sequence[str | Path | Mapping[str, Any]] = DEFAULT_EVAL_MANIFESTS,
    train_manifests: Sequence[str | Path | Mapping[str, Any]] = DEFAULT_TRAIN_MANIFESTS,
    *,
    n_hard: int = 32,
    n_general: int = 32,
    hard_sources: Sequence[str] = DEFAULT_HARD_SOURCES,
    datasets: Optional[Sequence[str]] = DEFAULT_PROXY_DATASETS,
    seed: int = DEFAULT_PROXY_SEED,
    min_frames: int = 8,
    min_per_source_general: int = 0,
) -> Dict[str, Any]:
    """Build a deterministic, train-free & eval-free stratified selection proxy manifest dict."""
    if n_hard < 0 or n_general < 0 or (n_hard + n_general) <= 0:
        raise ValueError(f"n_hard/n_general must be >= 0 with positive sum, got {n_hard}/{n_general}")
    full = _load_manifest(full_manifest)
    ev = collect_identity_sets(eval_manifests)
    tr = collect_identity_sets([m for m in train_manifests if isinstance(m, Mapping) or Path(m).is_file()])
    hard_set = {str(s) for s in hard_sources}
    ds_allow = None if datasets is None else {str(d) for d in datasets}

    pool: List[Mapping[str, Any]] = []
    seen_src: set = set()
    drop = defaultdict(int)
    for v in sorted(full["videos"], key=_video_uid):
        uid = _video_uid(v)
        dk = _video_dataset_key(v)
        sk = _video_source_key(v)
        if ds_allow is not None and str(v.get("dataset", "")) not in ds_allow:
            drop["dataset_filter"] += 1
            continue
        if uid in ev["uids"] or dk in ev["dataset_keys"]:
            drop["eval_uid"] += 1
            continue
        if sk is not None and sk in ev["source_keys"]:
            drop["eval_source_video"] += 1
            continue
        if uid in tr["uids"] or dk in tr["dataset_keys"] or (sk is not None and sk in tr["source_keys"]):
            drop["train_overlap"] += 1
            continue
        if int(v.get("num_frames", len(v.get("frames", []) or []))) < int(min_frames):
            drop["too_short"] += 1
            continue
        if sk is not None:
            if sk in seen_src:
                drop["dup_source_video"] += 1
                continue
            seen_src.add(sk)
        pool.append(v)

    hard_pool = [v for v in pool if str(v.get("source_dataset", "")) in hard_set]
    gen_pool = [v for v in pool if str(v.get("source_dataset", "")) not in hard_set]
    rng = random.Random(int(seed))
    hard_pick = _stratified_round_robin(hard_pool, int(n_hard), rng, mode="uniform")
    gen_pick = _stratified_round_robin(gen_pool, int(n_general), rng, min_per_source=int(min_per_source_general))
    if len(hard_pick) < int(n_hard) or len(gen_pick) < int(n_general):
        raise ValueError(
            f"Insufficient disjoint proxy pool: hard {len(hard_pick)}/{n_hard}, general {len(gen_pick)}/{n_general}"
        )

    videos: List[Dict[str, Any]] = []
    for bucket, picks in (("hard", hard_pick), ("general", gen_pick)):
        for v in picks:
            vv = dict(v)
            vv["select_proxy_bucket"] = bucket
            videos.append(vv)
    videos.sort(key=_video_uid)

    out: Dict[str, Any] = {k: v for k, v in full.items() if k != "videos"}
    out["subset"] = "select_proxy"
    out["split"] = "val"
    out["num_videos"] = len(videos)
    out["total_frames"] = int(sum(int(v.get("num_frames", len(v.get("frames", []) or []))) for v in videos))
    out["total_objects"] = int(sum(int(v.get("num_objects", len(v.get("object_ids", []) or []))) for v in videos))
    src_counts: Dict[str, int] = defaultdict(int)
    for v in videos:
        src_counts[f"{v['select_proxy_bucket']}:{v.get('source_dataset', 'unknown')}"] += 1
    out["select_proxy_build"] = {
        "seed": int(seed),
        "n_hard": int(n_hard),
        "n_general": int(n_general),
        "hard_sources": sorted(hard_set),
        "datasets": None if ds_allow is None else sorted(ds_allow),
        "min_frames": int(min_frames),
        "hard_allocation": "uniform",
        "general_allocation": "proportional",
        "min_per_source_general": int(min_per_source_general),
        "pool_size": len(pool),
        "pool_hard": len(hard_pool),
        "pool_general": len(gen_pool),
        "dropped": dict(sorted(drop.items())),
        "source_counts": dict(sorted(src_counts.items())),
    }
    out["videos"] = videos
    return out


def verify_selection_proxy_disjoint(
    proxy_manifest: str | Path | Mapping[str, Any],
    eval_manifests: Sequence[str | Path | Mapping[str, Any]] = DEFAULT_EVAL_MANIFESTS,
    train_manifests: Sequence[str | Path | Mapping[str, Any]] = DEFAULT_TRAIN_MANIFESTS,
) -> Dict[str, Any]:
    """Raise ``ValueError`` on any uid / (dataset, video_id) / source-video overlap with eval or train."""
    prox = _load_manifest(proxy_manifest)
    ev = collect_identity_sets(eval_manifests)
    tr = collect_identity_sets([m for m in train_manifests if isinstance(m, Mapping) or Path(m).is_file()])
    problems: List[str] = []
    uids = [_video_uid(v) for v in prox["videos"]]
    if len(set(uids)) != len(uids):
        problems.append("duplicate uids inside proxy")
    srcs = [_video_source_key(v) for v in prox["videos"] if _video_source_key(v) is not None]
    if len(set(srcs)) != len(srcs):
        problems.append("duplicate source videos inside proxy")
    counts = {"eval_uid": 0, "eval_source": 0, "train_uid": 0, "train_source": 0}
    for v in prox["videos"]:
        uid, dk, sk = _video_uid(v), _video_dataset_key(v), _video_source_key(v)
        if uid in ev["uids"] or dk in ev["dataset_keys"]:
            counts["eval_uid"] += 1
        if sk is not None and sk in ev["source_keys"]:
            counts["eval_source"] += 1
        if uid in tr["uids"] or dk in tr["dataset_keys"]:
            counts["train_uid"] += 1
        if sk is not None and sk in tr["source_keys"]:
            counts["train_source"] += 1
    for k, c in counts.items():
        if c:
            problems.append(f"{c} proxy clips overlap ({k})")
    if problems:
        raise ValueError("Selection proxy leakage: " + "; ".join(problems))
    return {"num_videos": len(uids), **counts, "ok": True}


# ----------------------------------------------------------------------------------------------
# Selection score combination
# ----------------------------------------------------------------------------------------------
def resolve_selection_weights(
    select_metric: str,
    mix_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Map ``davis|proxy|mix`` to normalized per-manifest weights (zero-weight entries dropped)."""
    metric = str(select_metric).lower()
    if metric not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}, got {select_metric!r}")
    if metric == "davis":
        raw = {"davis17": 1.0}
    elif metric == "proxy":
        raw = {"proxy": 1.0}
    else:
        raw = dict(mix_weights) if mix_weights else dict(DEFAULT_MIX_WEIGHTS)
    out: Dict[str, float] = {}
    for k, w in raw.items():
        wf = float(w)
        if not math.isfinite(wf) or wf < 0.0:
            raise ValueError(f"selection weight for {k!r} must be finite and >= 0, got {w}")
        if wf > 0.0:
            out[str(k)] = wf
    tot = sum(out.values())
    if tot <= 0.0:
        raise ValueError(f"selection weights must have positive sum, got {raw}")
    return {k: v / tot for k, v in out.items()}


def combine_selection_scores(
    per_manifest_variants: Mapping[str, Mapping[str, Mapping[str, Any]]],
    weights: Mapping[str, float],
    *,
    metric_key: str = "JF_mean",
    variant_order: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Combine ``{manifest_key: {variant: summary}}`` into a weighted per-variant selection score.

    Only variants scored on every positively-weighted manifest are eligible. Ties are broken by
    ``variant_order`` (default: insertion order of the first weighted manifest), so the result is
    deterministic and rank-identical across DDP ranks.
    """
    w_items = [(k, float(w)) for k, w in weights.items() if float(w) > 0.0]
    if not w_items:
        raise ValueError("combine_selection_scores requires >= 1 positive weight")
    tot = sum(w for _, w in w_items)
    for k, _ in w_items:
        if k not in per_manifest_variants:
            raise KeyError(f"selection manifest {k!r} missing from results {sorted(per_manifest_variants)}")
    first = per_manifest_variants[w_items[0][0]]
    order = list(variant_order) if variant_order is not None else list(first.keys())
    eligible = [v for v in order if all(v in per_manifest_variants[k] for k, _ in w_items)]
    if not eligible:
        raise ValueError("no variant was scored on every weighted selection manifest")
    scores: "OrderedDict[str, float]" = OrderedDict()
    for v in eligible:
        s = 0.0
        for k, w in w_items:
            val = float(per_manifest_variants[k][v][metric_key])
            if not math.isfinite(val):
                val = -1.0
            s += (w / tot) * val
        scores[v] = s
    best_v = eligible[0]
    for v in eligible[1:]:
        if scores[v] > scores[best_v]:
            best_v = v
    return {
        "best_variant": best_v,
        "best_score": scores[best_v],
        "scores": dict(scores),
        "weights": {k: w / tot for k, w in w_items},
        "per_manifest_best": {
            k: float(per_manifest_variants[k][best_v][metric_key]) for k, _ in w_items
        },
    }


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rho with average ranks for ties (pure Python, used for proxy-vs-5ds validation)."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("spearman requires two equal-length sequences with >= 2 items")

    def _ranks(vals: Sequence[float]) -> List[float]:
        idx = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and vals[idx[j + 1]] == vals[idx[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[idx[k]] = avg
            i = j + 1
        return ranks

    rx, ry = _ranks(xs), _ranks(ys)
    n = float(len(xs))
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    return cov / math.sqrt(vx * vy)


def _proxy_jf_from_eval_json(obj: Mapping[str, Any]) -> float:
    """Extract a single-manifest J&F from an `ensemble_eval` / `evaluate_manifest_distill` JSON."""
    if "results" in obj and isinstance(obj["results"], Mapping) and obj["results"]:
        vals = [float(v["JF_mean"]) for v in obj["results"].values() if isinstance(v, Mapping) and "JF_mean" in v]
        if len(vals) != 1:
            raise ValueError(f"expected exactly one manifest result in eval JSON, got {len(vals)}")
        return vals[0]
    if "summary" in obj and "JF_mean" in obj["summary"]:
        return float(obj["summary"]["JF_mean"])
    if "JF_mean" in obj:
        return float(obj["JF_mean"])
    raise ValueError("could not find JF_mean in eval JSON")


def correlate_proxy_with_5ds(spec: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Spearman(proxy, 5-ds) vs Spearman(DAVIS, 5-ds) + top-1 agreement across checkpoints."""
    rows = []
    for item in spec:
        pj = item.get("proxy_jf")
        if pj is None:
            pj = _proxy_jf_from_eval_json(json.loads(Path(str(item["proxy_json"])).read_text(encoding="utf-8")))
        rows.append({"name": str(item["name"]), "proxy": float(pj), "five_ds": float(item["five_ds"]),
                     "davis17": float(item["davis17"]) if item.get("davis17") is not None else None})
    if len(rows) < 3:
        raise ValueError("need >= 3 checkpoints to correlate")
    five = [r["five_ds"] for r in rows]
    out: Dict[str, Any] = {
        "n": len(rows),
        "spearman_proxy_vs_5ds": spearman_rank_correlation([r["proxy"] for r in rows], five),
        "top1_5ds": max(rows, key=lambda r: r["five_ds"])["name"],
        "top1_proxy": max(rows, key=lambda r: r["proxy"])["name"],
        "rows": rows,
    }
    if all(r["davis17"] is not None for r in rows):
        out["spearman_davis_vs_5ds"] = spearman_rank_correlation([r["davis17"] for r in rows], five)
        out["top1_davis"] = max(rows, key=lambda r: r["davis17"])["name"]
        for w in (0.25, 0.5):
            mix = [w * r["davis17"] + (1.0 - w) * r["proxy"] for r in rows]
            out[f"spearman_mix{int(w * 100)}_vs_5ds"] = spearman_rank_correlation(mix, five)
    return out


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def _cli(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Wave-22 leak-free multi-dataset selection proxy builder")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Build & verify val_select_proxy.json")
    b.add_argument("--full-manifest", default=DEFAULT_FULL_MANIFEST)
    b.add_argument("--eval-manifests", nargs="+", default=list(DEFAULT_EVAL_MANIFESTS))
    b.add_argument("--train-manifests", nargs="+", default=list(DEFAULT_TRAIN_MANIFESTS))
    b.add_argument("--n-hard", type=int, default=32)
    b.add_argument("--n-general", type=int, default=32)
    b.add_argument("--seed", type=int, default=DEFAULT_PROXY_SEED)
    b.add_argument("--out", default=DEFAULT_PROXY_OUT)
    v = sub.add_parser("verify", help="Verify an existing proxy manifest is train-free & eval-free")
    v.add_argument("--proxy", default=DEFAULT_PROXY_OUT)
    v.add_argument("--eval-manifests", nargs="+", default=list(DEFAULT_EVAL_MANIFESTS))
    v.add_argument("--train-manifests", nargs="+", default=list(DEFAULT_TRAIN_MANIFESTS))
    c = sub.add_parser(
        "correlate",
        help="Rank-correlate proxy J&F vs final 5-ds (and DAVIS vs 5-ds) across evaluated checkpoints",
    )
    c.add_argument(
        "--spec",
        required=True,
        help="JSON list of {name, proxy_json (ensemble_eval --manifest <proxy> output), five_ds, davis17}",
    )
    c.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if args.cmd == "correlate":
        rep = correlate_proxy_with_5ds(json.loads(Path(args.spec).read_text(encoding="utf-8")))
        if args.out:
            _atomic_write_json(args.out, rep)
        print(json.dumps(rep, indent=2))
        return 0
    if args.cmd == "build":
        man = build_selection_proxy_manifest(
            args.full_manifest,
            args.eval_manifests,
            args.train_manifests,
            n_hard=args.n_hard,
            n_general=args.n_general,
            seed=args.seed,
        )
        rep = verify_selection_proxy_disjoint(man, args.eval_manifests, args.train_manifests)
        _atomic_write_json(args.out, man)
        print(json.dumps({"out": args.out, "verify": rep, "build": man["select_proxy_build"],
                          "total_frames": man["total_frames"]}, indent=2))
    else:
        rep = verify_selection_proxy_disjoint(args.proxy, args.eval_manifests, args.train_manifests)
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
