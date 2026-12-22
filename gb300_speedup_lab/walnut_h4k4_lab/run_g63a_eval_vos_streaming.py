#!/usr/bin/env python3
r"""Run PR-2K streaming VOS evaluation with an optional G63A lease per model.

    python -B run_g63a_eval_vos_streaming.py --pr2i-root /path/to/second \
        --ckpt soup7.pt --window 24 --img-size 1024 --tta hflip_ms640 \
        --ms-img-size 1152 --tta-fusion hellinger --ms640-weight 0.65 --g63a-tta-graphs \
        --shard 0/8 --out results --g63a-stats-json stats/rank0.json
    python -B run_g63a_eval_vos_streaming.py --merge-shards results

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
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import time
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
    parser.add_argument("--g63a-require-eligible", action="store_true")
    parser.add_argument("--g63a-max-graphs", type=int)
    parser.add_argument("--g63a-max-graph-batch", type=int, default=2)
    parser.add_argument("--g63a-max-graph-vram-gib", type=float)
    parser.add_argument("--g63a-tta-graphs", action="store_true")
    parser.add_argument("--g63a-no-graphs", action="store_true")
    parser.add_argument("--g63a-g1-streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--g63a-objbank-suffix", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--g63a-triton-objbank", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--g63a-belady-stem-cache", "--g63a-belady-stem", dest="g63a_belady_stem",
                        action=argparse.BooleanOptionalAction, default=False)
    opts, forwarded = parser.parse_known_args(argv)
    if "--" in forwarded:
        forwarded.remove("--")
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
    if opts.g63a_max_graph_vram_gib is None:
        opts.g63a_max_graph_vram_gib = 128.0 if tta_graphs else 48.0
    if not math.isfinite(opts.g63a_max_graph_vram_gib) or opts.g63a_max_graph_vram_gib < 0:
        parser.error("--g63a-max-graph-vram-gib must be finite and nonnegative")
    strict_default = evaluation.mode == "strict" and tta and not tta_graphs and opts.g63a_max_graphs is None
    disabled = (opts.g63a_no_graphs or opts.g63a_max_graphs == 0
                or opts.g63a_max_graph_batch == 0 or opts.g63a_max_graph_vram_gib <= 0.0
                or strict_default)
    opts.allow_cuda_graphs = False if disabled else "auto"
    if opts.g63a_max_graphs is None:
        opts.g63a_max_graphs = 8 if tta_graphs else 4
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
                if action.help:
                    action.help = action.help.replace("0.000%", "0.000%%")
            parser.epilog = ("Runner options include --pr2i-root PATH, --g63a-mode "
                             "{off,bf16_exact,bf16_hyena,fp8_fast} (default bf16_exact), "
                             "--g63a-stats-json PATH, --g63a-require-eligible, --g63a-no-graphs, "
                             "--[no-]g63a-g1-streaming (default on), --[no-]g63a-triton-objbank (default off), "
                             "--[no-]g63a-objbank-suffix (auto with G1 and Triton in bf16_hyena and fp8_fast), "
                             "--[no-]g63a-belady-stem-cache (spread-v2 only, default off), "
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
        enable_objbank_suffix=_objbank_suffix(opts))


def _provenance(opts):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g63a
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

    contract = None
    if opts.g63a_mode == "bf16_exact" and opts.use_rgb_stem_cache:
        contract = g63a.stem_cache_parity_contract(belady=opts.belady_stem_active)
    return dict(name="G63A", version=g63a._VERSION, revision=g63a._REVISION,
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


@contextmanager
def _hook_loader(ev, opts, report):
    native = ev.load_streaming_model
    leases = []

    @wraps(native)
    def load(*args, **kwargs):
        if opts.g63a_require_eligible and opts.g63a_mode == "off":
            raise RuntimeError("--g63a-require-eligible cannot run a model in off mode")
        result = native(*args, **kwargs)
        report["models_loaded"] += 1
        if opts.g63a_mode != "off":
            lease = _install(result[0], opts)
            stack.callback(lease.close)
            leases.append((id(lease.state), lease))
            if opts.g63a_require_eligible and not lease.state.eligible():
                raise RuntimeError("G63A ineligible model architecture")
            # The pinned _make_cfg_meta expands ckpt_meta before hashing
            # for both protocols. Keep merge-only and off runs native.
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
        for state_id, lease in leases:
            snapshot = lease.stats()
            report["leases"].append(snapshot)
            by_state.setdefault(state_id, snapshot)
        by_resolution = report["by_resolution"] = {}
        for lease_stats in by_state.values():
            for size, counts in lease_stats.get("by_resolution", {}).items():
                totals = by_resolution.setdefault(size, {})
                for name, count in counts.items():
                    totals[name] = totals.get(name, 0) + count
        for key in ("captures", "replays", "graph_hits", "eager_fallback_calls",
                    "graph_cap_hits", "batch_cap_skips", "graph_oom_fallbacks",
                    "graph_pressure_evictions", "objbank_suffix_calls", "objbank_init_skips"):
            report[key] = sum(row.get(key, 0) for row in by_state.values())
        report["max_graph_batch"] = opts.g63a_max_graph_batch
        report["max_graph_vram_gib"] = opts.g63a_max_graph_vram_gib
        report["eligible"] = bool(leases) and all(
            (row.get("captures", 0) > 0 and row.get("replays", 0) > 0)
            or (row.get("eager_fallback_calls", 0) > 0 and row.get("g26_qkv", 0) > 0)
            for row in report["leases"])

    # CPU or unsupported shapes can delegate every call to native kernels.
    if opts.g63a_require_eligible and leases and not report["eligible"]:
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


def main(argv=None):
    opts, forwarded = _parse_args(argv)
    root = _discover_root(opts.pr2i_root)
    sidecar = opts.g63a_stats_json
    if sidecar is not None:
        _check_sidecar(sidecar, root)
    report = dict(wave=_WAVE, version=_VERSION, commit=_COMMIT, pr2i_root=str(root),
                  allow_cuda_graphs=opts.allow_cuda_graphs, max_graphs=opts.g63a_max_graphs,
                  tta_graphs=opts.g63a_tta_graphs, by_resolution={},
                  mode=opts.g63a_mode, models_loaded=0, success=False)
    start = time.perf_counter()
    try:
        with patch.object(sys, "dont_write_bytecode", True), _evaluator(root) as ev:
            with _hook_loader(ev, opts, report):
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
