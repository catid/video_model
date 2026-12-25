#!/usr/bin/env python3
r"""Run PR-2K streaming VOS evaluation with an optional G63A lease per model.

    python -B run_g63a_eval_vos_streaming.py --pr2i-root /path/to/second \
        --ckpt soup7.pt --window 24 --img-size 1024 --tta hflip_ms640 \
        --ms-img-size 1152 --tta-fusion hellinger --ms640-weight 0.65 --g63a-tta-graphs \
        --shard 0/8 --out results --g63a-stats-json stats/rank0.json
    python -B run_g63a_eval_vos_streaming.py --merge-shards results

For persistent evaluation, pass --g63a-ckpt-list jobs.json with a list of
{"ckpt": "soup.pt", "out": "results", "which": "ema"} entries. Optional
name and stats_json fields identify each run. --g63a-frame-cache-gb sets
the decoded frame budget in GiB (default 32, zero disables caching).

Use --g63a-strict-graphs for full-window, attached one-query replay and
--g63a-share-video-stem to pack matching rows once per view. Strict TTA
still needs --g63a-tta-graphs or an explicit positive graph count.
For --g63a-balance-shards use --max-videos 0 with --video-batch 1 or
--max-batch-objs 1. Repeat the flag on merge to restore native order.

Use distinct sidecars per rank. The default retains BF16 rounding. Both
bf16_hyena and fp8_fast can change predictions. PR-2K owns all scoring,
checkpoint loading, sharding, and official output files. With
--g63a-require-eligible every loaded model must replay a graph or run
accelerated kernels eagerly. Strict TTA uses eager kernels by default.
Runtime dispatch can only be verified after evaluation, so check the exit
status before consuming a shard.

With G1 streaming and --g63a-triton-objbank, bf16_hyena and fp8_fast
enable suffix decoding by default. Use --no-g63a-objbank-suffix to disable it. Explicitly enabling
--g63a-objbank-suffix in bf16_exact relaxes the bitwise parity guarantee.

Use --g63a-belady-stem-cache with --mem-policy spread --stream-spread-v2 for
index-only next-use eviction and fixed per-view RGB feature slabs.
In the 1,000-frame W24 spread-v2 regression, bf16_exact defaults to LRU64
and matches untouched PR-2K LRU64 bitwise (0.0 ULP). Belady at capacity
64, 128 or inf encodes misses individually and matches untouched PR-2K
cap=inf bitwise (0.0 ULP). Against LRU64 the change in stem miss batching
allows up to 5e-6 absolute error on CPU FP32. The measured GB300 BF16
maximum is 0.0166015625 on this fixture.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import wraps
import hashlib
import importlib.util
import json
import math
import os
import shutil
from pathlib import Path
import sys
import tempfile
from threading import Lock, get_ident
import time
from types import SimpleNamespace
from unittest.mock import patch


_WAVE = "G66A-Run-G63A-Eval-VOS-Streaming-Runner"
_VERSION = "v4"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_EVAL_SHA256 = "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_ROOT = _REPO.parent / "cache/walnut_pr2k_src"


def _parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--pr2i-root", type=Path)
    parser.add_argument("--g63a-mode", choices=("off", "bf16_exact", "bf16_hyena", "fp8_fast"),
                        default="bf16_exact")
    parser.add_argument("--g63a-stats-json", type=Path)
    parser.add_argument("--g63a-ckpt-list", type=Path)
    parser.add_argument("--g63a-frame-cache-gb", type=float, default=32.0)
    parser.add_argument("--g63a-require-eligible", action="store_true")
    parser.add_argument("--g63a-max-graphs", type=int)
    parser.add_argument("--g63a-max-graph-batch", type=int, default=2)
    parser.add_argument("--g63a-max-graph-vram-gib", type=float)
    parser.add_argument("--g63a-tta-graphs", action="store_true")
    parser.add_argument("--g63a-strict-graphs", action="store_true")
    parser.add_argument("--g63a-share-video-stem", action="store_true")
    parser.add_argument("--g63a-balance-shards", action="store_true")
    parser.add_argument("--g63a-no-graphs", action="store_true")
    parser.add_argument("--g63a-g1-streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--g63a-objbank-suffix", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--g63a-triton-objbank", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--g63a-belady-stem-cache", "--g63a-belady-stem", dest="g63a_belady_stem",
                        action=argparse.BooleanOptionalAction, default=False)
    opts, forwarded = parser.parse_known_args(argv)
    opts.features = {}
    if opts.g63a_mode == "bf16_exact" and (opts.g63a_share_video_stem or opts.g63a_strict_graphs):
        if opts.g63a_share_video_stem and opts.g63a_belady_stem:
            parser.error("--g63a-share-video-stem conflicts with --g63a-belady-stem-cache")
        if opts.g63a_objbank_suffix:
            parser.error("strict exact evaluation cannot use --g63a-objbank-suffix")
    if "--" in forwarded:
        forwarded.remove("--")
    if not math.isfinite(opts.g63a_frame_cache_gb) or opts.g63a_frame_cache_gb < 0:
        parser.error("--g63a-frame-cache-gb must be finite and nonnegative")
    if opts.g63a_ckpt_list:
        conflicts = {"--ckpt", "--out", "--out-dir", "--merge-shards", "--merge-only", "--self-test"}
        if any(arg.partition("=")[0] in conflicts for arg in forwarded):
            parser.error("--g63a-ckpt-list conflicts with merge, self-test and single checkpoint paths")
    if opts.g63a_max_graphs is not None and opts.g63a_max_graphs < 0:
        parser.error("--g63a-max-graphs must be nonnegative")
    if opts.g63a_max_graph_batch < 0:
        parser.error("--g63a-max-graph-batch must be nonnegative")
    # Inspect PR-2K's options on either side of the separator without
    # consuming them. Defaults match the pinned streaming evaluator.
    context = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    context.add_argument("--mode", default="strict")
    context.add_argument("--tta", default="none")
    context.add_argument("--window", type=int, default=8)
    context.add_argument("--no-rgb-stem-cache", dest="use_rgb_stem_cache", action="store_false")
    context.add_argument("--mem-policy", default="quality")
    context.add_argument("--stream-spread-v2", action="store_true")
    context.add_argument("--replay-mem-jsonl")
    evaluation, _ = context.parse_known_args(forwarded)
    opts.use_rgb_stem_cache = evaluation.use_rgb_stem_cache
    opts.belady_stem_active = (opts.g63a_mode != "off" and opts.g63a_belady_stem
                               and opts.use_rgb_stem_cache and evaluation.mem_policy == "spread"
                               and evaluation.stream_spread_v2 and evaluation.replay_mem_jsonl is None)
    opts.window = evaluation.window
    tta = evaluation.tta != "none"
    tta_graphs = opts.g63a_tta_graphs and tta
    strict_default = evaluation.mode == "strict" and tta and not tta_graphs and opts.g63a_max_graphs is None
    if opts.g63a_max_graphs is None:
        opts.g63a_max_graphs = 8 if tta_graphs else 4
    if opts.g63a_max_graph_vram_gib is None:
        if opts.g63a_strict_graphs:
            # A strict B=2 T=24 1024² graph alone measures about 50.4 GiB.
            multi_view = tta and not strict_default and opts.g63a_max_graphs > 0
            opts.g63a_max_graph_vram_gib = 144.0 if multi_view else 80.0
        else:
            opts.g63a_max_graph_vram_gib = 128.0 if tta_graphs else 48.0
    if not math.isfinite(opts.g63a_max_graph_vram_gib) or opts.g63a_max_graph_vram_gib < 0:
        parser.error("--g63a-max-graph-vram-gib must be finite and nonnegative")
    disabled = (opts.g63a_no_graphs or opts.g63a_max_graphs == 0
                or opts.g63a_max_graph_batch == 0 or opts.g63a_max_graph_vram_gib <= 0.0
                or strict_default)
    opts.allow_cuda_graphs = False if disabled else "auto"
    return opts, forwarded


def _discover_root(explicit):
    candidates = [explicit] if explicit is not None else [*sys.path, _DEFAULT_ROOT]
    for candidate in candidates:
        path = Path(candidate).expanduser().resolve()
        root = path.parent if (path / "second_opt/__init__.py").is_file() else path
        if ((root / "src/second_opt/__init__.py").is_file()
                and (root / "results_vos/eval_vos_streaming.py").is_file()):
            return root
    location = explicit or f"PYTHONPATH or {_DEFAULT_ROOT}"
    raise ValueError(f"Cannot find PR-2K b920b5e at {location}. "
                     "Pass --pr2i-root /path/to/second")


@contextmanager
def _evaluator(root):
    # Import the checkout before the lab package, which itself imports second_opt.
    path = root / "results_vos/eval_vos_streaming.py"
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != _EVAL_SHA256:
        raise RuntimeError(f"Expected PR-2K b920b5e streaming evaluator at {path}")
    original = sys.path[:]
    try:
        sys.path[:0] = [str(root / "src"), str(root), str(_REPO)]
        spec = importlib.util.find_spec("second_opt")
        if not spec or not spec.origin or Path(spec.origin).resolve() != root / "src/second_opt/__init__.py":
            raise RuntimeError(f"second_opt already loaded from a different checkout than {root}")
        from results_vos import eval_vos_streaming as ev

        if Path(ev.__file__).resolve() != path:
            raise RuntimeError(f"Mixed streaming evaluators, expected {path}")
        # b920b5e spells this --out. Extend only its temporary parser so main
        # receives the exact original argument vector, including --out-dir=...
        build = ev.build_arg_parser

        def build_parser():
            parser = build()
            parser.add_argument("--out-dir", dest="out", type=Path, help="Alias for --out")
            # argparse interpolates help with %, including b920b5e's literal "0.000%".
            for action in parser._actions:
                if action.dest == "which":
                    action.type = lambda value: "raw" if value == "model" else value
                    action.help = "Checkpoint weights (--which model is an alias for raw)"
                if action.help:
                    action.help = action.help.replace("0.000%", "0.000%%")
            parser.epilog = ("Runner options include --pr2i-root PATH, --g63a-mode "
                             "{off,bf16_exact,bf16_hyena,fp8_fast} (default bf16_exact), "
                             "--g63a-ckpt-list PATH, --g63a-frame-cache-gb FLOAT (default 32, 0 disables), "
                             "--g63a-stats-json PATH, --g63a-require-eligible, --g63a-no-graphs, "
                             "--[no-]g63a-g1-streaming (default on), --[no-]g63a-triton-objbank (default off), "
                             "--[no-]g63a-objbank-suffix (auto with G1 and Triton in bf16_hyena and fp8_fast), "
                             "--[no-]g63a-belady-stem-cache (spread-v2 only, default off), "
                             "--g63a-strict-graphs (prioritize full strict windows), "
                             "--g63a-share-video-stem (share LRU row assembly), "
                             "--g63a-balance-shards (strict whole-video balance and exact-order merge, "
                             "use --video-batch 1 or --max-batch-objs 1 and --max-videos 0), "
                             "--g63a-max-graphs N (default 4, zero disables capture), "
                             "--g63a-max-graph-batch B (default 2), and --g63a-max-graph-vram-gib G "
                             "(default 48.0). Strict TTA needs a positive N or --g63a-tta-graphs "
                             "to enable capture. With TTA, --g63a-tta-graphs defaults to 8 graphs "
                             "and 128 GiB. Zero limits or --g63a-no-graphs disable capture.")
            return parser

        with patch.object(ev, "build_arg_parser", build_parser):
            yield ev
    finally:
        sys.path[:] = original


def _objbank_suffix(opts):
    return "auto" if opts.g63a_objbank_suffix is None else opts.g63a_objbank_suffix


def _geometry(ev, args):
    tta = "hflip_ms640" if args.tta == "hflip_ms1152" else args.tta
    ms = ev.resolve_ms_img_size(args.img_size, 1152 if args.tta == "hflip_ms1152" else args.ms_img_size)
    sides = [args.img_size]
    if tta in ("ms640", "hflip_ms640"):
        sides.append(ms)
    return dict(sides=sides, views=len(sides) * (2 if "hflip" in tta else 1),
                tta=tta, fusion=args.tta_fusion, weight=args.ms640_weight, native=args.stream_native_640,
                window=args.window, dtype=args.dtype, suffix=args.use_query_only_last_n,
                cache=args.use_rgb_stem_cache, ring=args.use_device_frame_ring,
                max_batch_objs=max(1, args.max_batch_objs), video_batch=args.video_batch)


def _configure_features(ev, opts, args, report):
    if not (opts.g63a_strict_graphs or opts.g63a_share_video_stem) or args.merge_shards or args.self_test:
        return
    geometry = _geometry(ev, args)
    report.update(strict_graphs=opts.g63a_strict_graphs, share_video_stem=opts.g63a_share_video_stem,
                  geometry=geometry)
    sides = tuple(dict.fromkeys(s for s in geometry["sides"] if s in (640, 768, 1024, 1152)))
    for ok, why in ((opts.g63a_mode == "bf16_exact", "precision"), (args.mode == "strict", "mode"),
                    (args.dtype == "bfloat16", "dtype"), (args.use_query_only_last_n, "suffix"),
                    (args.use_rgb_stem_cache, "cache"), (2 <= args.window <= 24 and sides, "geometry")):
        if not ok:
            report["strict_inactive"] = why
            return
    if opts.g63a_strict_graphs:
        opts.g63a_max_graph_batch = min(opts.g63a_max_graph_batch, geometry["max_batch_objs"])
    opts.features = dict(strict_graphs=opts.g63a_strict_graphs, share_video_stem=opts.g63a_share_video_stem,
                         strict_sides=sides)


def _install(model, opts):
    # Merge, help and off never import the accelerator or query a CUDA device.
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a

    if g63a._COMMIT != _COMMIT:
        raise RuntimeError("G63A and runner target different PR-2K commits")
    return g63a.install_pr2i_w24_streaming_eval_accel(
        model, mode=opts.g63a_mode, allow_live_repo=True, max_graphs=opts.g63a_max_graphs,
        max_graph_batch=opts.g63a_max_graph_batch,
        max_graph_vram_gib=opts.g63a_max_graph_vram_gib,
        allow_cuda_graphs=opts.allow_cuda_graphs, window=opts.window,
        enable_g1_streaming=opts.g63a_g1_streaming, enable_triton_objbank=opts.g63a_triton_objbank,
        enable_objbank_suffix=_objbank_suffix(opts), **opts.features)


def _provenance(opts):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

    contract = None
    if opts.g63a_mode == "bf16_exact" and opts.use_rgb_stem_cache:
        contract = g63a.stem_cache_parity_contract(belady=opts.belady_stem_active)
    policy = (dict(strict_graphs=opts.g63a_strict_graphs, share_video_stem=opts.g63a_share_video_stem,
                   strict_policy_version=1) if opts.features else {})
    return dict(**policy, name="G63A", version=g63a._VERSION, revision=g63a._REVISION,
                stem_cache_parity_contract=contract,
                belady_parity_oracle=contract["bitwise_oracle"] if contract and opts.belady_stem_active else None,
                enable_belady_stem=opts.g63a_belady_stem, use_rgb_stem_cache=opts.use_rgb_stem_cache,
                belady_stem_active=opts.belady_stem_active,
                enable_spatial_spectra=opts.g63a_mode == "bf16_exact",
                precision_mode=opts.g63a_mode, enable_g1_streaming=opts.g63a_g1_streaming,
                enable_triton_objbank=opts.g63a_triton_objbank, enable_ic2_causal_guard=True,
                enable_objbank_suffix=g63a._resolve_objbank_suffix(
                    _objbank_suffix(opts), opts.g63a_mode, opts.g63a_triton_objbank, opts.g63a_g1_streaming),
                source_sha256=g63a._sha(g63a._MODULE), g71c_sha256=g63a._sha(Path(g71c.__file__)),
                runner_sha256=g63a._sha(Path(__file__)), upstream_tree_sha256=g63a._TREE,
                providers_sha256={k: g63a._sha(v) for k, v in g63a._PROVIDERS.items()})


_COUNTERS = ("captures", "replays", "graph_hits", "eager_fallback_calls", "graph_invalidations",
             "graph_cap_hits", "batch_cap_skips", "graph_oom_fallbacks", "graph_pressure_evictions",
             "objbank_suffix_calls", "objbank_init_skips", "prefix_skips", "g26_qkv", "g29_fft",
             "g28c_fft", "fp8_sdpa", "exact_fft72", "scaled_mm")


_STEM_COUNTERS = ("stem_row_assembly_reuses", "stem_rows", "stem_misses", "direct_graph_stages",
                  "direct_graph_stage_fallbacks", "direct_graph_bytes")


def _add_counts(dest, src, sign=1):
    for k, v in src.items():
        if isinstance(v, dict):
            _add_counts(dest.setdefault(k, {}), v, sign)
        else:
            dest[k] = dest.get(k, 0) + sign * v


def _lease_delta(snapshot, before):
    if not before:
        return snapshot
    delta = dict(snapshot)
    for key, value in snapshot.items():
        if type(value) is int and not key.startswith(("max_", "retained_", "current_", "peak_", "activation_")):
            delta[key] = value - before.get(key, 0)
    delta["by_resolution"] = {
        size: {k: v - before.get("by_resolution", {}).get(size, {}).get(k, 0) for k, v in counts.items()}
        for size, counts in snapshot.get("by_resolution", {}).items()}
    for name in ("by_shape", "miss_batches"):
        if name in snapshot:
            delta[name] = {}
            _add_counts(delta[name], snapshot[name])
            _add_counts(delta[name], before.get(name, {}), -1)
    return delta


def _add_resolutions(result, snapshot):
    for size, counts in snapshot.get("by_resolution", {}).items():
        totals = result.setdefault(size, {})
        for name, count in counts.items():
            totals[name] = totals.get(name, 0) + count


@contextmanager
def _hook_loader(ev, opts, report, sweep=None):
    native = ev.load_streaming_model
    leases = []

    @wraps(native)
    def load(*args, **kwargs):
        if opts.g63a_require_eligible and opts.g63a_mode == "off":
            raise RuntimeError("--g63a-require-eligible cannot run a model in off mode")
        if sweep is None:
            result = native(*args, **kwargs)
        else:
            result = sweep.load(native, report, *args, **kwargs)
            report["ckpt_sha256"] = result[1]["ckpt_sha256"]
        swapped = report.get("swapped", False)
        report["models_loaded"] += int(not swapped)
        if opts.g63a_mode != "off":
            if swapped:
                lease = sweep.lease
            else:
                lease = _install(result[0], opts)
                if sweep is None:
                    stack.callback(lease.close)
                else:
                    sweep.cleanup.callback(lease.close)
                    sweep.lease = lease
                    if sweep.admission_frozen:
                        lease.freeze_admission()
            if opts.features and not any(key == id(lease.state) for key, *_ in leases):
                from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a
                if getattr(lease.state, "strict_graphs", False) or getattr(lease.state, "share_video_stem", False):
                    stack.enter_context(g63a.video_stem_scope(ev, lease.state))
                else:
                    report["strict_inactive"] = "architecture"
            before = sweep.before_swap if swapped else None
            leases.append((id(lease.state), lease, before))
            if opts.g63a_require_eligible and not lease.state.eligible():
                raise RuntimeError("G63A ineligible model architecture")
            # The pinned _make_cfg_meta expands ckpt_meta before hashing
            # for both protocols. Keep sweep counters outside that identity.
            report["accelerator"] = _provenance(opts)
            report["enable_objbank_suffix"] = report["accelerator"]["enable_objbank_suffix"]
            return result[0], dict(result[1], accelerator=report["accelerator"])
        return result

    try:
        with ExitStack() as stack, patch.object(ev, "load_streaming_model", load):
            if opts.belady_stem_active:
                from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a
                stack.enter_context(g63a.belady_stem_cache(ev))
            yield
    finally:
        # G63A retains final counters after close, with no retained graphs.
        # Leases close in reverse order. The first lease for each state has
        # the final cumulative counters, even if the loader reused a model.
        report["leases"] = []
        by_state = {}
        for state_id, lease, before in leases:
            snapshot = _lease_delta(lease.stats(), before)
            report["leases"].append(snapshot)
            by_state.setdefault(state_id, snapshot)
        by_resolution = report["by_resolution"] = {}
        for lease_stats in by_state.values():
            _add_resolutions(by_resolution, lease_stats)
            if "by_shape" in lease_stats:
                for name in ("by_shape", "miss_batches"):
                    _add_counts(report.setdefault(name, {}), lease_stats.get(name, {}))
                for key in _STEM_COUNTERS:
                    if key in lease_stats:
                        report[key] = report.get(key, 0) + lease_stats[key]
        for key in _COUNTERS:
            report[key] = sum(row.get(key, 0) for row in by_state.values())
        report["max_graph_batch"] = opts.g63a_max_graph_batch
        report["max_graph_vram_gib"] = opts.g63a_max_graph_vram_gib
        report["eligible"] = bool(leases) and all(
            ((report.get("swapped") or row.get("captures", 0) > 0) and row.get("replays", 0) > 0)
            or (row.get("eager_fallback_calls", 0) > 0 and row.get("g26_qkv", 0) > 0)
            for row in report["leases"])

    # CPU or unsupported shapes can delegate every call to native kernels.
    if opts.g63a_require_eligible and leases and not report["eligible"] and report.get("shard_videos") != []:
        raise RuntimeError(f"G63A ineligible, expected accelerated dispatch, got {report['leases']}")


def _check_sidecar(path, root):
    if (path.resolve().is_relative_to(root) or path.name == "summary.json"
            or path.match("shard_*_of_*.objects.json") or path.match("per_frame*.jsonl")):
        raise ValueError("Use a separate --g63a-stats-json path outside PR-2K and its official outputs")


def _write_stats(path, report):
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _native_outputs(ev, args):
    """Mirror the pinned evaluator's JSON and JSONL destinations before it opens them."""
    rank, count = ev._parse_shard(args.shard)
    if args.out is None:
        return
    if count > 1:
        if args.protocol == "both":
            raise ValueError("--protocol both is only supported for single-shard runs")
        stem = f"shard_{rank}_of_{count}"
        yield args.out / f"{stem}.objects.json"
        yield args.out / f"per_frame.{stem}.jsonl"
    else:
        for folder in (("official", "internal") if args.protocol == "both" else ("",)):
            yield args.out / folder / "summary.json"
            yield args.out / folder / "per_frame.jsonl"


def _check_existing_json(path, suffix):
    if not path.is_file() or path.suffix.lower() != suffix:
        raise ValueError(f"Refusing to overwrite a non-JSON artifact: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            if suffix == ".jsonl":
                for line in handle:
                    json.loads(line)
            else:
                json.load(handle)
    except ValueError as exc:
        raise ValueError(f"Refusing to overwrite a non-JSON artifact: {path}") from exc


def _discovery_inputs(datasets, data_root, manifest, blocklist, subset):
    """Mirror verify_eval_firewall and the pinned evaluator's dataset controls."""
    root = Path(data_root)
    yield root / "sav/sav_test/sav_test.txt"
    for path in (blocklist, subset):
        if path is not None:
            yield Path(path)
    splits = {"davis2017": "davis2017/DAVIS/ImageSets/2017/val.txt",
              "lvos_v2": "lvos_v2/valid/valid/meta.json", "sav": "sav/sav_val/sav_val.txt"}
    for dataset in datasets:
        name = dataset.strip().lower()
        if name in splits:
            yield root / splits[name]
    if manifest is None:
        return
    yield Path(manifest)
    mpath = Path(manifest).resolve()
    if "test_videos" in mpath.name:
        raise RuntimeError(f"Refusing to evaluate on test manifest: {mpath}")
    # verify_manifest_sha256 checks both names, in this order.
    yield mpath.with_suffix(".sha256")
    yield Path(f"{mpath}.sha256")
    if mpath.is_file():
        data = json.loads(mpath.read_text())
        if isinstance(data, Mapping):
            # Keep symlink components until each signature check or preflight resolve.
            base = Path(data.get("cache_root", mpath.parent))
            for shard in data.get("shards", ()):
                yield base / shard["path"] / "meta.json"


def _locations(path):
    # Atomic sidecar writes replace the directory entry itself. Native opens follow it.
    return {path.resolve(), path.parent.resolve() / path.name}


def _reject_link(path):
    if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
        raise ValueError(f"linked balanced output: {path}")


def _validate_outputs(ev, root, args, sidecar_path, protected, *, balance=False):
    def check(path, sidecar=False, tree=False):
        dest = path.resolve()
        if balance:
            _reject_link(path)
            if sidecar and ".g63a" in dest.parts:
                raise ValueError("reserved .g63a sidecar directory")
        if sidecar and path.suffix.lower() != ".json":
            raise ValueError(f"Sweep stats sidecar must have a .json suffix: {path}")
        if sidecar and (dest.is_relative_to(root) or any(
                p.name == "summary.json" or p.match("per_frame*.jsonl")
                or p.match("shard_*_of_*.objects.json") for p in (path, dest))):
            raise ValueError("Use a separate sidecar outside PR-2K and official output files")
        locations = _locations(path)
        for location in locations:
            if location.is_relative_to(root):
                raise ValueError(f"Output inside PR-2K: {path}")
            if (any(parent.is_file() or parent in protected for parent in location.parents)
                    or any(location in p.parents for p in protected)):
                raise ValueError(f"Output conflicts with a parent or child path: {path}")
        exists = dest.exists()
        if locations & protected or (exists and any(p.exists() and dest.samefile(p) for p in protected)):
            raise ValueError(f"Use separate paths for inputs and outputs: {path}")
        if exists and tree:
            if not dest.is_dir():
                raise ValueError(f"Expected a PNG output directory: {path}")
            # PNG names depend on discovery. A linked descendant can redirect
            # writes outside the reserved tree, even to a later checkpoint.
            for child in dest.rglob("*"):
                if ((child.is_symlink() and (child.is_dir() or child.suffix == ".png"))
                        or (child.suffix == ".png" and child.is_file() and child.stat().st_nlink > 1)):
                    raise ValueError(f"Linked PNG output conflicts with parent or child protection: {child}")
        elif exists:
            _check_existing_json(dest, ".json" if sidecar else path.suffix)
        protected.update(locations)

    if sidecar_path:
        check(sidecar_path, sidecar=True)
    if balance and args.merge_shards is not None:
        _reject_link(args.merge_shards)
        _reject_link(args.merge_shards / ".g63a")
        for name in ("summary.json", "per_frame.jsonl"):
            check(args.merge_shards / name)
        return
    if args.out is not None:
        if balance:
            rank, count = ev._parse_shard(args.shard)
            if count > 1:
                if args.max_videos != 0:
                    raise ValueError("balanced shards require --max-videos 0, use --video-subset-manifest for a slice")
                if args.mode != "strict":
                    raise ValueError("balanced shards require --mode strict")
                _reject_link(args.out)
                _reject_link(args.out / ".g63a")
                check(_plan_path(args.out, rank, count))
        for path in _native_outputs(ev, args):
            check(path)
        if args.save_png:
            for folder in (("official", "internal") if args.protocol == "both" else ("",)):
                check(args.out / folder / "preds_png", tree=True)


def _prepare_ckpt_list(ev, root, opts, args, forwarded):
    if args.ckpt or args.out or args.self_test or args.merge_shards:
        raise ValueError("Put ckpt and out inside --g63a-ckpt-list and omit merge/self-test")
    spec = opts.g63a_ckpt_list
    entries = json.loads(spec.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and entries.keys() == {"checkpoints"}:
        entries = entries["checkpoints"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a nonempty list or an object containing only checkpoints")
    jobs = []
    directories = set()
    controls = _discovery_inputs(args.datasets.split(","), args.data_root, args.val_manifest,
                                 args.val_blocklist, args.video_subset_manifest)
    protected = set()
    for path in (spec, args.replay_mem_jsonl, *controls):
        if path is not None:
            protected.update(_locations(path))
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.keys() - {"ckpt", "out", "out_dir", "which", "name", "stats_json"}:
            raise ValueError(f"invalid checkpoint entry or unknown keys at index {index}")
        out = entry.get("out", entry.get("out_dir"))
        if "out_dir" in entry and entry["out_dir"] != out:
            raise ValueError(f"conflicting out and out_dir at index {index}")
        if any(not isinstance(v, str) or not v.strip() for v in (entry.get("ckpt"), out, entry.get("stats_json", "-"))):
            raise ValueError(f"expected nonempty ckpt, out and optional stats_json paths at index {index}")
        ckpt = Path(entry["ckpt"])
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        protected.update(_locations(ckpt))
        directory = Path(out).resolve()
        if directory in directories:
            raise ValueError(f"duplicate out directory {directory}")
        directories.add(directory)
        name = entry.get("name", f"{index}-{ckpt.stem}")
        which = entry.get("which", args.which)
        if not isinstance(name, str) or which not in ("ema", "raw", "model"):
            raise ValueError(f"invalid name or which at index {index}")
        argv = [*forwarded, f"--ckpt={ckpt}", f"--out={out}", f"--which={which}"]
        parsed = ev.build_arg_parser().parse_args(argv)
        jobs.append((name, argv, parsed, Path(entry["stats_json"]) if "stats_json" in entry else None))

    # Protect all inputs, including later checkpoints, before enabling any failure sidecars.
    for _, _, parsed, stats in jobs:
        _validate_outputs(ev, root, parsed, stats, protected, balance=opts.g63a_balance_shards)
    if opts.g63a_stats_json:
        _validate_outputs(ev, root, args, opts.g63a_stats_json, protected, balance=opts.g63a_balance_shards)
    return jobs


_BALANCE_VERSION = "strict-lpt-2"


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _video(t):
    return t.dataset, t.video_id


def _cost_vector(t, window, max_batch_objs, views):
    f, o, u, s = t.n_frames, t.n_objects, t.estimated_work, t.expected_scored_object_frames
    if (any(type(x) is not int for x in (window, f, o, u, s, *t.object_ids)) or
            window < 2 or min(o, f, u) < 1 or s < 0 or len(set(t.object_ids)) != o or len(t.object_ids) != o):
        raise ValueError(f"invalid video descriptor or window for {_video(t)}")
    d, r = divmod(u, o)
    m = max(1, max_batch_objs)

    def slots(a):
        k = min(a, window - 2)
        return k * (k + 3) // 2 + (a - k) * window

    length = (o - r) * slots(d) + r * slots(d + 1)
    groups = d * ((o + m - 1) // m) + (r + m - 1) // m
    return max(1, views * (length + window * groups + f) + s), u, f, groups


def _balance_tasks(tasks, num_shards, *, window, max_batch_objs, views, rounds=12):
    """Integer-only LPT followed by bounded, deterministic whole-video exchanges."""
    if type(num_shards) is not int or num_shards < 1 or window < 2:
        raise ValueError("invalid shard count or window")
    costs = {_video(t): _cost_vector(t, window, max_batch_objs, views) for t in tasks}
    if len(costs) != len(tasks) or len({t.recording_key for t in tasks}) != len(tasks):
        raise ValueError("duplicate video or recording key")
    bins = [[] for _ in range(num_shards)]
    loads = [(0,) * 4 for _ in bins]
    if num_shards == 1:
        return [list(tasks)]
    for t in sorted(tasks, key=lambda t: (-costs[_video(t)][0], -t.n_frames, -t.n_objects,
                                          t.dataset, t.video_id, t.recording_key)):
        rank = min(range(num_shards), key=lambda i: (loads[i][0], i))
        bins[rank].append(t)
        loads[rank] = tuple(map(sum, zip(loads[rank], costs[_video(t)])))

    totals = tuple(map(sum, zip(*loads)))

    def score(load):
        return max(((1_000_000 * num_shards * x + d - 1) // d
                    for x, d in zip(load, totals) if d), default=0)

    for _ in range(min(12, rounds)):
        scores = list(map(score, loads))
        i = scores.index(max(scores))
        best = sorted(scores, reverse=True)
        swap = None
        for j, other in enumerate(bins):
            if j == i:
                continue
            for a, left in enumerate(bins[i]):
                for b, right in enumerate(other):
                    delta = tuple(y - x for x, y in zip(costs[_video(left)], costs[_video(right)]))
                    new_i = tuple(x + dx for x, dx in zip(loads[i], delta))
                    new_j = tuple(x - dx for x, dx in zip(loads[j], delta))
                    trial = scores.copy()
                    trial[i], trial[j] = score(new_i), score(new_j)
                    trial.sort(reverse=True)
                    if trial < best:
                        best, swap = trial, (j, a, b, new_i, new_j)
        if swap is None:
            break
        j, a, b, loads[i], loads[j] = swap
        bins[i][a], bins[j][b] = bins[j][b], bins[i][a]
    return [sorted(bucket, key=_video) for bucket in bins]


def _completion_order(bucket, limit):
    # Advance the rolling strict pool to the next completion, preserving slot
    # order on ties and appending refills after all survivors.
    active = []
    pending = iter(bucket)
    while True:
        while len(active) < limit and (t := next(pending, None)) is not None:
            active.append((t, t.n_frames))
        if not active:
            return
        ticks = min(n for _, n in active)
        for t, n in active:
            if n == ticks:
                yield list(_video(t))
        active = [(t, n - ticks) for t, n in active if n > ticks]


def _make_plan(ev, native, tasks, count, options):
    if any(type(options[k]) is not int or options[k] < 1
           for k in ("window", "max_batch_objs", "video_batch", "views")):
        raise ValueError("invalid balanced evaluation options")
    kwargs = {k: options[k] for k in ("window", "max_batch_objs", "views")}
    mixed = options["video_batch"] > 1 and options["max_batch_objs"] > 1
    bins = _balance_tasks(tasks, count, rounds=0 if mixed else 12, **kwargs)
    legacy = [native(tasks, i, count) for i in range(count)]
    if mixed:
        # Moving individual videos could change convolution companions.
        bins = legacy
    cohort = ev.compute_expected_cohort_meta(tasks)
    expected_objects = sorted((*_video(t), oid) for t in tasks for oid in t.object_ids)
    for partition in (legacy, bins):
        flat = [t for bucket in partition for t in bucket]
        if (sorted(map(_video, flat)) != sorted(map(_video, tasks))
                or sorted((*_video(t), oid) for t in flat for oid in t.object_ids) != expected_objects
                or ev.compute_expected_cohort_meta(flat) != cohort):
            raise RuntimeError("shard plan lost or duplicated cohort members")

    descriptors = [dict(dataset=t.dataset, video_id=t.video_id, recording_key=t.recording_key,
                        object_ids=sorted(t.object_ids), n_frames=t.n_frames, n_objects=t.n_objects,
                        n_eval_frames=t.n_eval_frames, estimated_work=t.estimated_work,
                        expected_scored_object_frames=t.expected_scored_object_frames)
                   for t in sorted(tasks, key=_video)]
    loads = [[sum(c) for c in zip(*(_cost_vector(t, **kwargs) for t in bucket))] or [0] * 4 for bucket in bins]
    total = sum(row[0] for row in loads)
    largest = max((_cost_vector(t, **kwargs)[0] for t in tasks), default=0)
    order = sorted(range(count), key=lambda i: f"shard_{i}_of_{count}.objects.json")
    plan = dict(version=_BALANCE_VERSION, count=count, options=options, tasks=descriptors, cohort=cohort,
                balance_inactive="mixed_video_batches" if mixed else None,
                buckets=[[list(_video(t)) for t in bucket] for bucket in bins],
                record_order=[list(_video(t)) for i in order for t in legacy[i]],
                row_order=[key for i in order for key in _completion_order(legacy[i], options["video_batch"])],
                loads=loads, nonempty=sum(map(bool, bins)), lower_bound=count * largest / total if total else 0.)
    return bins, plan


def _plan_path(out, rank, count):
    return out / ".g63a" / f"plan_{rank}_of_{count}.json"


def _physical(out, rank, count):
    stem = f"shard_{rank}_of_{count}"
    return out / f"{stem}.objects.json", out / f"per_frame.{stem}.jsonl"


def _binding(out, plan, rank, schedules):
    obj, rows = _physical(out, rank, plan["count"])
    payload = json.loads(obj.read_bytes())
    cfg = payload["config"]
    if (payload["shard_idx"] != rank or payload["num_shards"] != plan["count"]
            or payload.get("expected_cohort") != plan["cohort"]
            or cfg["config_hash"] != _digest({k: v for k, v in cfg.items() if k != "config_hash"})[:16]):
        raise ValueError("shard rank, cohort or config hash mismatch")
    return dict(rank=rank, plan=plan, plan_sha256=_digest(plan), schedules=schedules,
                ckpt_sha256=payload["ckpt_sha256"],
                config_hash=cfg["config_hash"], objects_sha256=_sha(obj), rows_sha256=_sha(rows))


@contextmanager
def _partition_scope(ev, opts, args, report, sweep=None):
    if not opts.g63a_balance_shards or args.self_test or args.merge_shards or args.out is None:
        yield
        return
    rank, count = ev._parse_shard(args.shard)
    if count == 1:
        yield
        return
    native = ev.partition_tasks_lpt
    owner = get_ident()
    path = _plan_path(args.out, rank, count)
    plan = None
    schedules = {}

    def observe(task):
        # Record only the assigned videos, at the evaluator's own lazy read.
        # No second read of prompt masks or access to the GT loader.
        def build_inputs():
            video, gt = task.build_inputs()
            if _video(video) != _video(task) or video.recording_key != task.recording_key:
                raise ValueError("balanced recording key mismatch")
            schedules[task.recording_key] = dict(
                eval_frame_indices=list(video.eval_frame_indices),
                object_prompts={str(obj.object_id): obj.prompt_frame_idx for obj in video.objects})
            return video, gt

        return replace(task, build_inputs=build_inputs)

    @wraps(native)
    def partition(tasks, shard_idx, num_shards):
        nonlocal plan
        if get_ident() != owner:
            return native(tasks, shard_idx, num_shards)
        if (shard_idx, num_shards) != (rank, count) or plan is not None:
            raise RuntimeError("unexpected balanced partition request")
        options = dict(_geometry(ev, args), protocol=args.protocol, sav_fps=args.sav_fps,
                       mem_policy=args.mem_policy, spread_v2=args.stream_spread_v2)
        if options["video_batch"] <= 0:
            cuda = (ev.torch.cuda.is_available() if args.device == "auto" else args.device.startswith("cuda"))
            options["video_batch"] = 4 if cuda else 1
        bins, plan = _make_plan(ev, native, tasks, count, options)
        digest = _digest(plan)
        if sweep is not None:
            if sweep.plan_digest not in (None, digest):
                raise RuntimeError("balanced cohort changed during checkpoint list")
            sweep.plan_digest = digest
        report.update(plan_sha256=digest, shard_load=plan["loads"][rank], shard_videos=plan["buckets"][rank],
                      balance_inactive=plan["balance_inactive"], nonempty_ranks=plan["nonempty"],
                      indivisible_lower_bound=plan["lower_bound"])
        return [observe(task) for task in bins[rank]]

    # Invalidate an earlier success before any physical shard can be replaced.
    _write_stats(path, {"pending": True})
    with patch.object(ev, "partition_tasks_lpt", partition):
        yield
    if plan is None:
        raise RuntimeError("missing balanced partition")
    binding = _binding(args.out, plan, rank, schedules)
    videos = {(t["dataset"], t["video_id"]): t for t in plan["tasks"]}
    _attach_schedules(videos, plan["buckets"][rank], schedules)
    _validate_rank(args.out, rank, plan, videos)
    _write_stats(path, dict(binding, binding_sha256=_digest(binding)))


def _record_key(row):
    if type(row["object_id"]) is not int:
        raise ValueError("invalid object ID in balanced output")
    return row["dataset"], row["video_id"], row["object_id"]


def _attach_schedules(videos, bucket, schedules):
    if not isinstance(schedules, dict) or set(schedules) != {videos[tuple(v)]["recording_key"] for v in bucket}:
        raise ValueError("missing or unexpected balanced recording schedules")
    for v in bucket:
        video = videos[tuple(v)]
        schedule = schedules[video["recording_key"]]
        indices, prompts = schedule["eval_frame_indices"], schedule["object_prompts"]
        if (len(indices) != video["n_eval_frames"]
                or any(type(i) is not int or not 0 <= i < video["n_frames"] for i in indices)
                or indices != sorted(set(indices))
                or set(prompts) != set(map(str, video["object_ids"]))
                or any(type(i) is not int or not 0 <= i < video["n_frames"] for i in prompts.values())):
            raise ValueError("invalid balanced evaluation schedule")
        videos[tuple(v)] = dict(video, eval_frame_indices=indices, object_prompts=prompts)


def _check_rows(path, records, videos):
    """Check the same strictly post-prompt evaluation indices as score_video."""
    remaining, prompts, expected = {}, {}, {}
    for record in records:
        key = _record_key(record)
        video = videos[key[:2]]
        if record.get("recording_key") != video["recording_key"]:
            raise ValueError("balanced recording key mismatch")
        prompt = record.get("prompt_frame_idx")
        if (type(prompt) is not int or not 0 <= prompt < video["n_frames"]
                or ("object_prompts" in video and prompt != video["object_prompts"][str(key[2])])):
            raise ValueError("invalid balanced prompt frame")
        prompts[key] = prompt
        count = remaining[key] = record["independent"]["n_scored"]
        if type(count) is not int or count < 0:
            raise ValueError("invalid scored frame count")
        indices = video.get("eval_frame_indices")
        if indices is None and video.get("n_eval_frames") == video["n_frames"]:
            indices = range(video["n_frames"])
        if indices is not None:
            expected[key] = [i for i in indices if i > prompt]
            if count != len(expected[key]):
                raise ValueError("object scored frame count mismatch")
    blocks = {}
    last_key = last_frame = None
    with path.open("rb") as stream:
        for raw in stream:
            row = json.loads(raw)
            key, frame = _record_key(row), row["frame_idx"]
            video = key[:2]
            if (not raw.endswith(b"\n") or remaining.get(key, 0) <= 0 or type(frame) is not int
                    or not prompts[key] < frame < videos[video]["n_frames"]
                    or row.get("recording_key", videos[video]["recording_key"]) != videos[video]["recording_key"]):
                raise ValueError("invalid or extra per-frame row")
            if last_key is None or last_key[:2] != video:
                if video in blocks:
                    raise ValueError("noncontiguous video rows")
                blocks[video] = [stream.tell() - len(raw), 0]
            elif key < last_key or (key == last_key and frame <= last_frame):
                raise ValueError("duplicate or out-of-order per-frame row")
            if key in expected and frame != expected[key][-remaining[key]]:
                raise ValueError("per-frame row outside expected scored schedule")
            remaining[key] -= 1
            last_key, last_frame = key, frame
            blocks[video][1] += len(raw)
    if any(remaining.values()):
        raise ValueError("missing per-frame rows")
    return blocks


def _validate_rank(out, rank, plan, videos):
    obj, rows = _physical(out, rank, plan["count"])
    records = json.loads(obj.read_bytes())["object_records"]
    expected = [(ds, name, oid) for ds, name in plan["buckets"][rank]
                for oid in videos[ds, name]["object_ids"]]
    if list(map(_record_key, records)) != expected:
        raise ValueError(f"shard {rank} membership mismatch")
    counts = {tuple(v): 0 for v in plan["buckets"][rank]}
    for r in records:
        counts[_record_key(r)[:2]] += r["independent"]["n_scored"]
    if any(n != videos[v]["expected_scored_object_frames"] for v, n in counts.items()):
        raise ValueError("video frame count mismatch")
    _check_rows(rows, records, videos)


def _merge_balanced(ev, out):
    """Run native validation/reduction in isolation, restoring its original summation order."""
    _reject_link(out)
    _reject_link(out / ".g63a")
    paths = sorted((out / ".g63a").glob("plan_*.json"))
    if not paths:
        raise ValueError("missing balanced plans")
    for p in paths:
        _reject_link(p)
    first = json.loads(paths[0].read_bytes())
    plan = first.get("plan", {})
    count = len(paths)
    if (plan.get("version") != _BALANCE_VERSION or plan.get("count") != count or count < 2
            or set(paths) != {_plan_path(out, i, count) for i in range(count)}):
        raise ValueError("missing or inconsistent balanced plans")
    expected = {p for i in range(count) for p in _physical(out, i, count)}
    if expected != set(out.glob("shard_*_of_*.objects.json")) | set(out.glob("per_frame.shard_*_of_*.jsonl")):
        raise ValueError("unexpected or missing physical shards")
    tasks = [SimpleNamespace(**t) for t in plan["tasks"]]
    _, regenerated = _make_plan(ev, ev.partition_tasks_lpt, tasks, count, plan["options"])
    if _digest(regenerated) != _digest(plan):
        raise ValueError("stale balanced plan")
    videos = {_video(t): vars(t) for t in tasks}
    order = [(ds, vid, oid) for ds, vid in plan["record_order"] for oid in videos[ds, vid]["object_ids"]]
    aggregate = ev.aggregate_streaming_metrics
    owner = get_ident()
    records = []

    @wraps(aggregate)
    def ordered(physical, *, config_meta):
        if get_ident() != owner:
            return aggregate(physical, config_meta=config_meta)
        by_key = {_record_key(r): r for r in physical}
        if len(by_key) != len(physical) or set(by_key) != set(order):
            raise ValueError("incomplete or overlapping object records")
        records.extend(by_key[key] for key in order)
        return aggregate(records, config_meta=config_meta)

    with tempfile.TemporaryDirectory(dir=out, prefix=".g63a-merge-") as tmp:
        work = Path(tmp)
        for i in range(count):
            for path in _physical(out, i, count):
                _reject_link(path)
                shutil.copyfile(path, work / path.name)
            saved = json.loads(_plan_path(out, i, count).read_bytes())
            schedules = saved.get("schedules")
            binding = _binding(work, plan, i, schedules)
            if _digest(saved) != _digest(dict(binding, binding_sha256=_digest(binding))):
                raise ValueError(f"stale or corrupt balanced binding for rank {i}")
            _attach_schedules(videos, plan["buckets"][i], schedules)
            _validate_rank(work, i, plan, videos)
        with patch.object(ev, "aggregate_streaming_metrics", ordered):
            summary = ev.merge_shard_outputs(work)
        combined = work / "per_frame.jsonl"
        blocks = _check_rows(combined, records, videos)
        ordered_rows = work / "ordered.jsonl"
        with combined.open("rb") as src, ordered_rows.open("wb") as dst:
            for video in plan["row_order"]:
                block = blocks.pop(tuple(video), None)
                if block is not None:
                    offset, size = block
                    src.seek(offset)
                    dst.write(src.read(size))
        if blocks or ordered_rows.stat().st_size != combined.stat().st_size:
            raise ValueError("incomplete legacy JSONL order")
        # Publish the native summary last. Roll back the first replacement
        # if the second fails, leaving no partially successful merge.
        target = out / "per_frame.jsonl"
        backup = work / "previous.jsonl"
        if target.exists():
            shutil.copyfile(target, backup)
        ordered_rows.replace(target)
        try:
            (work / "summary.json").replace(out / "summary.json")
        except BaseException:
            if backup.exists():
                backup.replace(target)
            else:
                target.unlink()
            raise
    return summary


def _file_identity(path):
    if path is None:
        return None
    resolved = os.path.realpath(path)
    try:
        stat = os.stat(resolved)
    except FileNotFoundError:
        # The evaluator treats a missing blocklist as empty.
        return resolved, None
    return resolved, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _discovery_media(tasks, root, protocol, sav_fps):
    # Track directory membership and hash the one mask/image read per video
    # during discovery. Other frames are decoded separately by the frame cache.
    for task in tasks:
        dataset = getattr(task, "dataset", None)
        if dataset == "davis2017":
            base = root / "davis2017/DAVIS"
            yield base / "JPEGImages/Full-Resolution" / task.video_id
            ann = base / "Annotations/Full-Resolution" / task.video_id
            if protocol == "internal":
                internal = base / "Annotations_unsupervised/Full-Resolution" / task.video_id
                yield internal
                if internal.is_dir():
                    ann = internal
            yield ann
            yield min(ann.glob("*.png"))
        elif dataset == "lvos_v2":
            base = root / "lvos_v2/valid/valid"
            images = base / "JPEGImages" / task.video_id
            yield images
            yield base / "Annotations" / task.video_id
            yield min(images.glob("*.jpg"))
        elif dataset == "sav":
            base = root / "sav/sav_val"
            images = base / "JPEGImages_24fps" / task.video_id
            ann = base / "Annotations_6fps" / task.video_id
            yield images
            yield ann
            objects = [d for d in ann.iterdir() if d.is_dir()]
            yield from objects
            if sav_fps == 6:
                stems = {p.stem for d in objects for p in d.glob("*.png")}
                yield min((p for p in images.glob("*.jpg") if p.stem in stems), key=lambda p: p.stem)
            else:
                yield min(images.glob("*.jpg"))


def _discovery_dep_signature(paths, previous=None):
    # Include absent optional files so creating a lockfile or split invalidates a hit.
    identities = tuple(map(_file_identity, paths))
    if previous is not None and identities != previous[0]:
        # Let native discovery validate a retargeted manifest before opening it.
        return None
    return identities, tuple(_sha(p) if p.is_file() else None for p in paths)


def _cache_discovery(stack, ev, subset_manifest=None):
    # Only cache task descriptors. VideoTask.build_inputs still constructs a fresh GT loader.
    discover, subset = ev.discover_val_videos, ev.apply_video_subset_manifest
    discovered, subsets = {}, {}

    def discover_once(datasets, **kwargs):
        datasets = tuple(datasets)
        key = (datasets, tuple(sorted(kwargs.items())))
        if key in discovered:
            tasks, firewall, paths, signature = discovered[key]
            if _discovery_dep_signature(paths, signature) == signature:
                return list(tasks), firewall
            del discovered[key]
            subsets.clear()
        tasks, firewall = discover(datasets, **kwargs)
        root = Path(kwargs.get("data_root", getattr(ev, "DEFAULT_DATA_ROOT", ".")))
        manifest = kwargs.get("val_manifest_path", getattr(ev, "DEFAULT_VAL_MANIFEST", None))
        blocklist = kwargs.get("val_blocklist_path", getattr(ev, "DEFAULT_VAL_BLOCKLIST", None))
        paths = tuple(_discovery_inputs(datasets, root, manifest, blocklist, subset_manifest))
        paths += tuple(_discovery_media(tasks, root, kwargs.get("protocol", "official"), kwargs.get("sav_fps", 6)))
        discovered[key] = tasks, firewall, paths, _discovery_dep_signature(paths)
        return list(tasks), firewall

    def subset_once(all_tasks, manifest_path, firewall):
        key = tuple(map(id, all_tasks)), _discovery_dep_signature((Path(manifest_path),)), id(firewall)
        if key not in subsets:
            subsets[key] = subset(all_tasks, manifest_path, firewall=firewall)
        tasks, meta = subsets[key]
        return list(tasks), dict(meta)

    stack.enter_context(patch.object(ev, "discover_val_videos", discover_once))
    stack.enter_context(patch.object(ev, "apply_video_subset_manifest", subset_once))


def _cache_frames(stack, ev, budget, stats):
    stats.update(budget_bytes=budget, hits=0, misses=0, evictions=0, peak_bytes=0)
    if not budget:
        return
    cache = OrderedDict()
    used = 0
    lock = Lock()
    decode = ev.preload_video_frames_u8
    decode_pair = ev.preload_video_frames_u8_pair

    def clone(groups):
        return tuple([t.clone() for t in frames] for frames in groups)

    def cached_decode(kind, decoder, frame_paths, sizes, max_workers, use_inter_area, resize_policy):
        nonlocal used
        key = (kind, tuple(map(_file_identity, frame_paths)), *map(int, sizes), bool(use_inter_area), resize_policy)
        with lock:
            cached = cache.get(key)
            if cached is None:
                stats["misses"] += 1
            else:
                stats["hits"] += 1
                cache.move_to_end(key)
        if cached is not None:
            return clone(cached[0])

        frames = decoder(frame_paths, *sizes, max_workers=max_workers, use_inter_area=use_inter_area,
                         resize_policy=resize_policy)
        groups = (frames,) if kind == "single" else frames
        size = sum(t.numel() * t.element_size() for group in groups for t in group)
        if not size or size > budget:
            return groups
        with lock:
            if key not in cache:
                while used + size > budget:
                    _, (evicted, removed) = cache.popitem(last=False)
                    used -= removed
                    del evicted
                    stats["evictions"] += 1
                cache[key] = (clone(groups), size)
                used += size
                stats["peak_bytes"] = max(stats["peak_bytes"], used)
        return groups

    @wraps(decode)
    def preload(frame_paths, img_size, *, max_workers=16, use_inter_area=False, resize_policy="legacy"):
        return cached_decode("single", decode, frame_paths, (img_size,), max_workers, use_inter_area, resize_policy)[0]

    @wraps(decode_pair)
    def preload_pair(frame_paths, img_size, native_hi_size=640, *, max_workers=16, use_inter_area=False,
                     resize_policy="legacy"):
        return cached_decode("pair", decode_pair, frame_paths, (img_size, native_hi_size), max_workers,
                             use_inter_area, resize_policy)

    stack.enter_context(patch.object(ev, "preload_video_frames_u8", preload))
    stack.enter_context(patch.object(ev, "preload_video_frames_u8_pair", preload_pair))


def _checkpoint_fields(payload):
    """The pinned load_streaming_model metadata precedence, including legacy training stamps."""
    cfg = payload.get("model_config")
    if not isinstance(cfg, Mapping):
        cfg = {}
    preset = payload.get("model_preset")
    if preset is None:
        preset = cfg.get("preset_name")
    if not preset:
        raise KeyError("missing 'model_preset' / 'model_config.preset_name'")

    def stamp(key, default="unstamped"):
        for source in (payload, payload.get("meta"), payload.get("training_config"), cfg):
            value = source.get(key) if isinstance(source, Mapping) else None
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    return dict(model_preset=str(preset), step=payload.get("step"), best_ema_decay=payload.get("best_ema_decay"),
                ckpt_rgb_norm=stamp("rgb_norm", "imagenet").lower(), ckpt_router_rev=stamp("router_rev"),
                ckpt_tf32_mode=stamp("tf32_mode").lower())


class _Sweep:
    """Keep only the current model, lease and checkpoint metadata across native main calls."""

    def __init__(self, ev, report, stack):
        self.ev = ev
        self.args = None
        self.report = report
        self.cleanup = stack.enter_context(ExitStack())
        self.model = self.meta = self.lease = self.signature = None
        self.plan_digest = None
        self.admission_frozen = False
        self.before_swap = None

    def compatibility(self, payload, state, kwargs):
        fields = _checkpoint_fields(payload)
        return (fields["model_preset"], payload.get("model_config"), payload.get("arch_overrides"),
                payload.get("g3_qm_cfg"), payload.get("g5_alf_slim_cfg"),
                fields["ckpt_rgb_norm"], fields["ckpt_tf32_mode"],
                str(kwargs.get("device", "cpu")), kwargs.get("hyena_backend", "auto"),
                bool(kwargs.get("g5_router_compat")), self.args.rgb_norm, self.args.imagenet_norm,
                self.args.override_arch1, self.args.override_arch2, self.args.override_causal_best,
                {key: (tensor.shape, tensor.dtype) for key, tensor in state.items()})

    def try_swap(self, path, kwargs, entry):
        ev = self.ev
        path = Path(path).resolve()
        sha = ev._compute_file_sha256(path)
        payload = ev.torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        which = kwargs.get("which", "ema")
        state = ev.load_checkpoint_state_dict(payload, which=which)
        if self.compatibility(payload, state, kwargs) != self.signature:
            return None
        # Native strict load excludes nonpersistent buffers (e.g. SIREN axes).
        # With identical geometry they are constants, but the lease validates all registrations.
        if state.keys() != self.model.state_dict().keys():
            return None
        state = dict(state)
        for name, buffer in self.model.named_buffers(remove_duplicate=False):
            if name not in state:
                state[name] = buffer.detach().clone()

        # Geometry, effective TF32 and patch counts are invariant within this lease.
        meta = dict(self.meta, **_checkpoint_fields(payload), ckpt_path=str(path), ckpt_sha256=sha, which=which)
        if not meta["g5_router_compat"]:
            rev = meta["ckpt_router_rev"]
            meta["router_rev"] = "g5_bitexact_v2" if rev == "unstamped" else rev
        start = time.perf_counter()
        self.before_swap = self.lease.stats()
        self.lease.swap_weights_inplace(state)
        entry.update(swapped=True, swap_wall_s=time.perf_counter() - start)
        self.report["swap_wall_s"] += entry["swap_wall_s"]
        self.report["weight_swaps"] += 1
        self.meta = meta
        return self.model, meta

    def load(self, native, entry, ckpt_path, **kwargs):
        if self.model is not None:
            if self.lease is not None:
                result = self.try_swap(ckpt_path, kwargs, entry)
                if result is not None:
                    return result
            self.cleanup.close()
            self.model = self.meta = self.lease = self.signature = None
            self.report["stream_rebuilds"] += 1
            entry["rebuilt"] = True

        ev = self.ev
        torch = ev.torch
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            # Unstamped loads must start with the same precision as a cold process.
            self.cleanup.callback(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
            self.cleanup.callback(setattr, torch.backends.cudnn, "allow_tf32", torch.backends.cudnn.allow_tf32)
        select = ev.load_checkpoint_state_dict

        def observe(payload, which):
            state = select(payload, which=which)
            self.signature = self.compatibility(payload, state, kwargs)
            return state

        # Observe the native selection once, without retaining its mmap or loading twice.
        with patch.object(ev, "load_checkpoint_state_dict", observe):
            self.model, self.meta = native(ckpt_path, **kwargs)
        return self.model, self.meta


def _run_ckpt_list(ev, jobs, opts, report):
    template = dict(report)
    report.update(mode="ckpt_list", g63a_mode=opts.g63a_mode, weight_swaps=0, stream_rebuilds=0,
                  swap_wall_s=0., frame_cache={}, entries=[], eligible=False)
    numerator, denominator = opts.g63a_frame_cache_gb.as_integer_ratio()
    with ExitStack() as stack:
        _cache_discovery(stack, ev, jobs[0][2].video_subset_manifest)
        _cache_frames(stack, ev, (numerator << 30) // denominator, report["frame_cache"])
        sweep = _Sweep(ev, report, stack)
        for name, argv, args, stats in jobs:
            sweep.args = args
            entry = dict(template, name=name, ckpt=str(args.ckpt), out=str(args.out), which=args.which,
                         ckpt_sha256=None, swapped=False, rebuilt=False, swap_wall_s=0., by_resolution={})
            report["entries"].append(entry)
            start = time.perf_counter()
            try:
                with _partition_scope(ev, opts, args, entry, sweep), _hook_loader(ev, opts, entry, sweep):
                    ev.main(argv)
                    if not sweep.admission_frozen and opts.features.get("strict_graphs"):
                        sweep.admission_frozen = True
                        if sweep.lease is not None:
                            sweep.lease.freeze_admission()
                entry["success"] = True
            finally:
                entry["wall_s"] = time.perf_counter() - start
                for key in (*_COUNTERS, "models_loaded"):
                    report[key] = report.get(key, 0) + entry.get(key, 0)
                _add_resolutions(report["by_resolution"], entry)
                if "by_shape" in entry:
                    for hist in ("by_shape", "miss_batches"):
                        _add_counts(report.setdefault(hist, {}), entry.get(hist, {}))
                    for key in _STEM_COUNTERS:
                        if key in entry:
                            report[key] = report.get(key, 0) + entry[key]
                for key in ("hits", "misses", "evictions", "peak_bytes"):
                    report["frame_cache_" + key] = report["frame_cache"][key]
                if stats:
                    _write_stats(stats, entry)
    report.update(success=True, eligible=all(row["eligible"] for row in report["entries"]))


def main(argv=None):
    opts, forwarded = _parse_args(argv)
    root = _discover_root(opts.pr2i_root)
    sidecar = None if opts.g63a_ckpt_list or opts.g63a_balance_shards else opts.g63a_stats_json
    if sidecar is not None:
        _check_sidecar(sidecar, root)
    report = dict(wave=_WAVE, version=_VERSION, commit=_COMMIT, pr2i_root=str(root),
                  allow_cuda_graphs=opts.allow_cuda_graphs, max_graphs=opts.g63a_max_graphs,
                  tta_graphs=opts.g63a_tta_graphs, by_resolution={},
                  mode=opts.g63a_mode, models_loaded=0, success=False)
    start = time.perf_counter()
    try:
        with patch.object(sys, "dont_write_bytecode", True), _evaluator(root) as ev:
            args = None
            if opts.g63a_ckpt_list or opts.g63a_balance_shards or opts.g63a_strict_graphs or opts.g63a_share_video_stem:
                args = ev.build_arg_parser().parse_args(forwarded)
                _configure_features(ev, opts, args, report)
            if opts.g63a_ckpt_list:
                jobs = _prepare_ckpt_list(ev, root, opts, args, forwarded)
                sidecar = opts.g63a_stats_json
                return _run_ckpt_list(ev, jobs, opts, report)
            if opts.g63a_balance_shards:
                protected = set()
                controls = [] if args.merge_shards else _discovery_inputs(
                    args.datasets.split(","), args.data_root, args.val_manifest, args.val_blocklist,
                    args.video_subset_manifest)
                for path in (args.ckpt, args.replay_mem_jsonl, *controls):
                    if path is not None:
                        protected.update(_locations(path))
                _validate_outputs(ev, root, args, opts.g63a_stats_json, protected, balance=True)
                sidecar = opts.g63a_stats_json
                report["balance_shards"] = True
                if args.merge_shards is not None and not args.self_test:
                    summary = _merge_balanced(ev, args.merge_shards)
                    print(json.dumps(summary["macro"], indent=2))
                    report["success"] = True
                    return
            with _partition_scope(ev, opts, args, report), _hook_loader(ev, opts, report):
                result = ev.main(forwarded)
        report["success"] = True
        return result
    finally:
        if sidecar is not None:
            report["wall_s"] = time.perf_counter() - start
            try:
                _write_stats(sidecar, report)
            except OSError as exc:
                if report["success"]:
                    raise
                print(f"Could not write G63A stats to {sidecar}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
