"""Wave G63A-PR2I-W24-Soup7-Streaming-Eval-Accel-SM103 v5.3.

Use with the PR-2K patched sources and the repository root on PYTHONPATH.

    with install_pr2i_w24_streaming_eval_accel(adapter):
        predictions = adapter.step_chunk(frames, indices)

Stock Soup7 retains its training FP8 flag and uses BF16 in ordinary eval.
The default bf16_exact retains PR-2K's FFT rounding. Opt into
bf16_hyena for accelerated Hyena transforms with BF16 attention, or
fp8_fast to also use FP8 SDPA. Both opt-in modes can change predictions.
Use with a fixed eval model and a single inference stream. Use
lease.swap_weights_inplace between videos for compatible checkpoints.
Patched video calls and weight swaps exclude each other across all models.
Validated swaps clear all live Belady stem caches.
Graphs share a bounded cache within the lease. Prefixes and overflow use
the same kernels eagerly. Replays return owned outputs.
PR-2K owns the device frame ring and per-video cache if attached. Without
them, four RGB windows are matched by full content before prompt addition.
This comparison synchronizes CUDA. Prefer the attached cache for throughput.
CUDA synchronization debugging bypasses the unattached cache.
In the 1,000-frame W24 spread-v2 regression, bf16_exact defaults to native
miss batching and matches untouched PR-2K LRU64 bitwise (0.0 ULP).
Opt-in --g63a-belady-stem-cache encodes misses individually. At capacity
64, 128 or inf it matches untouched PR-2K cap=inf bitwise (0.0 ULP).
Against LRU64, different stem miss batches give a maximum absolute error
bounded by 5e-6 on CPU FP32 and measured at 0.0166015625 on GB300 BF16.
Unsupported shapes, CPU, training and outer tracing retain native model dispatch.

Run --bench --warmup 4 --iters 8 under the GPU1 guard for paired timings.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext, contextmanager
from copy import deepcopy
from functools import wraps, cache
from dataclasses import dataclass
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import weakref
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

_WAVE = "G63A-PR2I-W24-Soup7-Streaming-Eval-Accel-SM103"
_VERSION = "v5"
_REVISION = "v5.3"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_ROOT = _MODULE.parents[3]
_WORK = _ROOT / "cache/tmp_g72c"
_SRC = _ROOT / "cache/walnut_pr2k_src/src"
SOUP7 = _ROOT / "cache/soup7_b1_b5_a1b4k_b7a.pt"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g63a_pr2i_w24_soup7_streaming_eval_accel_gb300_bench.json"
_TREE = "b287200ee57a688a43e53c6f096d4f96b1e885e186a3fbd01694b05c7a05bd03"
_EVAL = "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
_SOUP = "ac89f45e6cf2e3b3c8dece66c38bdd1629b6dffc3a226791e58ce6ac193cda5a"


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _source():
    spec = importlib.util.find_spec("second_opt")
    if spec is None or not spec.origin:
        raise RuntimeError("put the PR-2K src directory on PYTHONPATH")
    return Path(spec.origin).resolve().parents[1]


def verify_pr2i_hashes(pin=None, *, allow_live_repo=True):
    """Pin the patched source tree and the actual streaming entry point."""
    if pin not in (None, _COMMIT, _COMMIT[:7]):
        raise ValueError(f"unsupported PR-2K pin {pin!r}")
    if type(allow_live_repo) is not bool:
        raise TypeError("allow_live_repo must be a bool")
    src = _source()
    if not allow_live_repo and src != _SRC.resolve():
        raise RuntimeError("live repository disabled")
    tree = hashlib.sha256()
    hashes = {}
    for path in sorted((src / "second_opt").rglob("*")):
        if path.is_symlink() or path.suffix == ".so":
            raise RuntimeError(f"unexpected source {path}")
        if path.suffix not in (".py", ".cu"):
            continue
        rel = path.relative_to(src)
        key = ".".join(rel.with_suffix("").parts) if path.suffix == ".py" else rel.as_posix()
        hashes[key] = _sha(path)
        tree.update(rel.as_posix().encode() + b"\0" + bytes.fromhex(hashes[key]))
    ev = src.parent / "results_vos/eval_vos_streaming.py"
    hashes["eval_vos_streaming"] = _sha(ev)
    if ev.is_symlink() or tree.hexdigest() != _TREE or hashes["eval_vos_streaming"] != _EVAL:
        raise RuntimeError(f"PR-2K b920b5e SHA-256 mismatch at {src}")
    # Check only the pinned modules and the evaluator's two import paths.
    for key in hashes:
        if not key.startswith("second_opt."):
            continue
        name = key.removesuffix(".__init__")
        mod = sys.modules.get(name)
        if mod is None:
            continue
        path = Path(mod.__file__).resolve()
        expected = src.joinpath(*name.split("."))
        package = key.endswith(".__init__")
        expected_file = expected / "__init__.py" if package else expected.with_suffix(".py")
        if (path != expected_file or mod.__name__ != name
                or getattr(mod.__spec__, "origin", None) != str(expected_file)
                or (package and [Path(p).resolve() for p in mod.__path__] != [expected])):
            raise RuntimeError(f"mixed sources for {name} at {path}")
    for name in ("results_vos.eval_vos_streaming", "eval_vos_streaming"):
        mod = sys.modules.get(name)
        if mod is not None and Path(mod.__file__).resolve() != ev:
            raise RuntimeError("mixed streaming evaluator")
    return hashes


def files_sha256():
    hashes = verify_pr2i_hashes()
    tests = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
    g71c = _MODULE.parent / "g71c_teacher_g1_objbank_ic2_sm103.py"
    runner = _MODULE.with_name("run_g63a_eval_vos_streaming.py")
    hashes.update(module=_sha(_MODULE), tests=_sha(tests), g71c=_sha(g71c), soup7=_sha(SOUP7),
                  runner=_sha(runner), runner_tests=_sha(tests.with_name("test_" + runner.name)))
    hashes.update({k: _sha(v) for k, v in _PROVIDERS.items()})
    hashes["davis_manifest"] = _sha(_MANIFEST)
    hashes.update({f"{_CLIP}/{path.name}": _sha(path) for path in _clip_paths()[1]})
    return hashes


def _load():
    verify_pr2i_hashes()
    from second_opt.vos.self_kd import validate_cleanroom_teacher_source
    from results_vos import eval_vos_streaming as ev

    verify_pr2i_hashes()
    validate_cleanroom_teacher_source(SOUP7)
    if _sha(SOUP7) != _SOUP:
        raise RuntimeError("wrong Soup7 SHA-256")
    validate_cleanroom_teacher_source(SOUP7, torch.load(SOUP7, weights_only=True, mmap=True, map_location="cpu"))
    model, meta = ev.load_streaming_model(SOUP7, which="ema", device="cuda", hyena_backend="triton")
    if len(model.state_dict()) != 366 or meta["ckpt_rgb_norm"] != "minus1_1" or meta["ckpt_sha256"] != _SOUP:
        raise RuntimeError("unexpected Soup7 metadata")
    if model.training or any(getattr(b.mixer, "_frozen_teacher_fp8_eval", False) for b in model.blocks):
        raise RuntimeError("expected ordinary Soup7 evaluation")
    return ev, model, meta


_DAVIS = Path("/home/catid/video_data")
_MANIFEST = _DAVIS / "unified/davis2017/val.jsonl"
_CLIP = "bike-packing"


@cache
def _clip_paths():
    with _MANIFEST.open() as f:
        clip = next(row for row in map(json.loads, f) if row["video"] == _CLIP)
    return clip, sorted((_DAVIS / clip["media"]["dir"]).glob("*.jpg"))[:36]


@cache
def _davis(size):
    """Two actual first-frame labels, reused for all paired isolation checks."""
    import numpy as np
    from PIL import Image
    from pycocotools import mask

    clip, paths = _clip_paths()
    shape = (size, size)
    frames = []
    for path in paths:
        with Image.open(path) as im:
            frames.append(np.asarray(im.convert("RGB").resize(shape, Image.Resampling.BILINEAR)))
    prompts = []
    for track in clip["tracks"][:2]:
        index = track["frames"].index(int(paths[0].stem))
        rle = dict(size=[clip["height"], clip["width"]], counts=track["masks"][index])
        pm = Image.fromarray(mask.decode(rle)).resize(shape, Image.Resampling.NEAREST)
        prompts.append(torch.from_numpy(np.array(pm)).float()[None])
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous(), prompts


_CASES = [(24, 1024, n, tta) for tta in (False, True) for n in (4, 8, 12)]
_CASES += [(24, 768, 8, False), (16, 1024, 8, False)]


def _name(w, size, n, tta):
    return f"w{w}_{size}_n{n}_" + ("hflip_ms1152" if tta else "1pass")


def _window(ev, model, w, size, n, tta, seed=63, steps=2, attached=False, davis=False, perturb_history=False):
    cfg = ev.SlidingWindowConfig(window_size=w, img_size=size, rgb_norm="minus1_1",
                                 tta="hflip_ms640" if tta else "none", ms_img_size=1152 if tta else 0,
                                 tta_fusion="hellinger" if tta else "conf_clamped")
    ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cuda")
    if davis:
        rgb, prompts = _davis(size)
        frames = rgb.cuda()
        if perturb_history:
            # Exactly the frames discarded by the next window. Slot zero
            # and every byte visible to the measured query stay identical.
            frames[1:n+1].bitwise_not_()
        prompt, alternate = (pm.cuda() for pm in prompts)
    else:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        frames = torch.randint(256, (w + (steps - 1) * n, 3, size, size),
                               generator=gen, device="cuda", dtype=torch.uint8)
        prompt = torch.zeros((1, size, size), device="cuda")
        prompt[:, size//4:size//2, size//6:size//2] = 1
        alternate = prompt.flip(-1)
    windows = [[frames[0], *frames[1+i*n:w+i*n]] for i in range(steps)]

    if attached:
        ad.attach_video_caches(
            frame_ring=ev._VideoFrameDeviceRing(device=ad.device, img_size=size, pinned_indices=[0]),
            all_frames_u8=list(frames),
            stem_cache=ev._VideoRGBStemCache(pinned_indices=[0]),
        )

    def run(index=0, other=False):
        if attached:
            ad._stem_cache.clear_step_f2()
        ids = [0, *range(1 + index*n, w + index*n)]
        mask = alternate if other else prompt
        return ad._forward_windows_tta_batch([windows[index]], [mask], adapters=[ad], n_new=n,
                                             slice_to_n_new=True, window_frame_ids_batch=[ids])
    return ad, run


def _profile(ad, run, repeats=3):
    """Time nested PR-2K methods without block hooks (which change pending residual dispatch)."""
    spans, parents = [], []

    def timed(fn, label):
        @wraps(fn)
        def measure(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            spans.append((label, start, end, parents[-1] if parents else None))
            parents.append(label)
            start.record()
            out = fn(*args, **kwargs)
            end.record()
            parents.pop()
            return out
        return measure

    rows, exclusive = [], []
    with ExitStack() as stack:
        for path, mod in ad.model.named_modules():
            if path.count(".") > 3 or isinstance(mod, (torch.nn.ModuleList, torch.nn.Sequential)):
                continue
            for method in ("forward", "forward_5d_pending", "forward_flat_registers_pending",
                           "_forward_pre_trunk", "forward_flat_registers", "_forward_from_qkv",
                           "_run_norm1_qkv_pending", "_apply_norm2_mlp_pair", "_run_sdpa", "_router_logits"):
                fn = getattr(mod, method, None)
                if fn is not None:
                    label = f"{path or 'model'}.{method}"
                    stack.enter_context(patch.object(mod, method, timed(fn, label)))
        for _ in range(repeats):
            spans.clear()
            timed(run, "adapter")()
            torch.cuda.synchronize()
            row = defaultdict(float)
            own = defaultdict(float)
            for label, start, end, parent in spans:
                ms = start.elapsed_time(end)
                row[label] += ms
                own[label] += ms
                if parent:
                    own[parent] -= ms
            exclusive.append(own)
            rows.append(row)

    def ranked(samples):
        return dict(sorted(((k, statistics.median(r[k] for r in samples)) for k in samples[0]),
                           key=lambda x: -x[1]))

    return dict(inclusive_ms=ranked(rows), self_ms=ranked(exclusive), repeats=repeats)


def _profiles(ev, model, warmup):
    profiles = {}
    for case in _CASES[:-1]:
        key = _name(*case)
        ad, run = _window(ev, model, *case)
        print("Profiling", key, flush=True)
        for _ in range(warmup):
            run()
        torch.cuda.synchronize()
        profiles[key] = _profile(ad, run)
        print(list(profiles[key]["self_ms"].items())[:6], flush=True)
    return profiles


def _parity(ref, output, mode="bf16_exact"):
    """Measure approximation error separately from the bitwise parity gate."""
    results = {}
    for key, a, b in zip(("mask_logits", "occ_logits", "pred_iou"), ref, output, strict=True):
        if a is None and b is None:
            continue
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"{key} output contract changed")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise AssertionError(f"{key} nonfinite")
        same = torch.equal(a, b)
        diff = 0.0 if same else (a - b).abs().max().item()
        cosine = 1.0 if same else torch.nn.functional.cosine_similarity(
            a.double().flatten(), b.double().flatten(), dim=0).item()
        row = dict(shape=list(a.shape), max_abs=diff, cosine=cosine, exact=same)
        if key == "mask_logits":
            left, right = a > 0, b > 0
            union = int((left | right).sum())
            intersection = int((left & right).sum())
            row.update(iou=intersection / union if union else 1.0,
                       intersection=intersection, union=union)
        if mode == "bf16_exact" and not same:
            raise AssertionError(f"{key} failed BF16 parity {row}")
        results[key] = row
    return results


def _summary(checks):
    def summarize(key):
        rows = [check[key] for check in checks if key in check]
        if not rows:
            return None
        out = dict(max_abs=max(r["max_abs"] for r in rows), min_cosine=min(r["cosine"] for r in rows),
                   exact=all(r["exact"] for r in rows))
        if key == "mask_logits":
            out.update(min_iou=min(r["iou"] for r in rows), empty_unions=sum(r["union"] == 0 for r in rows))
        return out
    return {key: summarize(key) for key in ("mask_logits", "occ_logits", "pred_iou")}


def _measure(run, warmup, iters):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for i in range(warmup):
        run(i)
    torch.cuda.synchronize()
    preparation = (time.perf_counter() - begin) * 1000
    torch.cuda.reset_peak_memory_stats()
    wall, events, outputs = [], [], []
    for i in range(iters):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        begin = time.perf_counter()
        out = run(warmup + i)
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - begin) * 1000)
        events.append(start.elapsed_time(end))
        outputs.append(out)
    return outputs, dict(warmup_ms=preparation, step_ms=wall, median_ms=statistics.median(wall), cuda_ms=events,
                         cuda_median_ms=statistics.median(events),
                         peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30)


def _reset_video(ad, lease):
    if ad._stem_cache is not None:
        ad._stem_cache.clear()
        ad._frame_ring.clear()
    if lease:
        lease.state.clear()


def _isolation(ad, run, lease, isolated):
    # Each isolated call has fresh RGB caches. The reverse sequence
    # interleaves windows and prompts without clearing the RGB history.
    checks = {}
    for name, i, other in (("original", 0, False), ("next_window", 1, False),
                           ("after_window", 0, False), ("other_object", 0, True),
                           ("after_object", 0, False)):
        if isolated:
            if name.startswith("after"):
                continue
            _reset_video(ad, lease)
        checks[name] = run(i, other)
        if isolated and ad._stem_cache is not None and i == 0:
            # Revisiting a window reuses the triplets, but PR-2K recomputes
            # missing s2 features on just the suffix. Match that batch size
            # without introducing a different window or object.
            checks["repeat_" + name] = run(i, other)
    if torch.equal(checks["original"][0], checks["next_window"][0]) or torch.equal(
            checks["original"][0], checks["other_object"][0]):
        raise AssertionError("degenerate window/object probe")
    return checks


def _paired(ev, model, case, warmup, iters, *, attached=False):
    w, size, n, tta = case
    result = dict(window=w, img_size=size, n_new=n, slice_to_n_new=True, video_caches=attached,
                  views=4 if tta else 1, tta="hflip_ms1152" if tta else "none",
                  ms_img_size=1152 if tta else 0, tta_fusion="hellinger" if tta else "conf_clamped")
    variants = ("bare", *_MODES)
    cold = {}
    for order, arms in (("forward", variants), ("reverse", variants[::-1])):
        result[order] = {}
        outputs, probes = {}, {}
        for arm in arms:
            ad, run = _window(ev, model, *case, steps=warmup + iters, attached=attached)
            scope = nullcontext() if arm == "bare" else install_pr2i_w24_streaming_eval_accel(ad, mode=arm)
            with scope as lease:
                outputs[arm], row = _measure(run, warmup, iters)
                if attached:
                    row["native_stem_misses"] = ad._stem_cache.misses
                    row["native_ring_misses"] = ad._frame_ring.misses
                    unique = w + (warmup + iters - 1) * n
                    if (ad._stem_cache.misses != unique * result["views"]
                            or ad._frame_ring.misses != unique):
                        raise AssertionError("unexpected RGB cache use")
                if lease:
                    stats = row["warmup_and_timed_frames"] = lease.stats()
                    if (stats.get("replays") != (warmup + iters) * result["views"]
                            or stats.get("captures") != (2 if tta else 1)
                            or (arm == "fp8_fast" and stats.get("fp8_sdpa") != 4 * stats["replays"])):
                        raise AssertionError(f"inactive {arm} path {stats}")
                probe_ad, probe_run = _window(ev, model, *case, attached=attached, davis=True)
                probes[arm] = _isolation(probe_ad, probe_run, lease, order == "forward")
                del probe_ad, probe_run
                if order == "forward":
                    alt, altered = _window(ev, model, *case, attached=attached, davis=True, perturb_history=True)
                    _reset_video(alt, lease)
                    altered(other=True)
                    probes[arm]["perturbed_history"] = altered(1)
                    del alt, altered
                result[order][arm] = row
            print(_name(*case), f"video_caches={attached}", order, arm, row["median_ms"], flush=True)
            del ad, run, scope, lease
        if order == "forward":
            cold = probes
        else:
            # Record cold versus rolling differences for every arm, including
            # changes when PR-2K recomputes the uncached s2 suffix.
            result["cold_to_rolling"] = {
                arm: _parity(cold[arm]["next_window"], probes[arm]["next_window"], "fp8_fast")
                for arm in variants
            }
            if attached:
                result["cold_to_repeat"] = {
                    arm: _parity(cold[arm]["original"], cold[arm]["repeat_original"], "fp8_fast")
                    for arm in variants
                }
        for mode in _MODES:
            fast = result[order][mode]
            fast["timed_parity"] = [_parity(a, b, mode)
                                    for a, b in zip(outputs["bare"], outputs[mode], strict=True)]
            fast["parity"] = {k: _parity(a, probes[mode][k], mode) for k, a in probes["bare"].items()}
            if order == "reverse":
                # Compare two rolling calls with identical cache geometry,
                # changing *only* the discarded history and previous prompt.
                prefix = "repeat_" if attached else ""
                references = dict(original="original", next_window="perturbed_history",
                                  after_window=prefix + "original", other_object=prefix + "other_object",
                                  after_object=prefix + "original")
                fast["isolation"] = {k: _parity(cold[mode][ref], probes[mode][k], mode)
                                     for k, ref in references.items()}
        del outputs, probes
    orders = ("forward", "reverse")
    medians = {arm: statistics.fmean(result[o][arm]["median_ms"] for o in orders) for arm in variants}
    summary = result["summary"] = dict(mean_median_ms=medians)
    for mode in _MODES:
        rows = [result[o][mode] for o in orders]
        checks = [check for r in rows for check in [*r["parity"].values(), *r["timed_parity"]]]
        isolation = rows[1]["isolation"]

        def leak(*keys):
            return max(m["max_abs"] for k in keys for m in isolation[k].values())

        summary[mode] = dict(speedup=medians["bare"] / medians[mode], **_summary(checks),
                             cross_window_leak=leak("original", "next_window", "after_window"),
                             cross_object_leak=leak("other_object", "after_object"))
        if leak(*isolation) != 0:
            raise AssertionError(f"stale {mode} state at {case}: {isolation}")
    return result


def _ablate(ev, model, case):
    """Cumulative end-to-end stages with native caches, plus a nonempty DAVIS check."""
    rows = {}
    specs = [("bare", None), ("layout_visibility", set()), ("graph", set()),
             ("g26", {"g26"}), ("hyena", {"g26", "fft"}),
             ("fp8_sdpa", {"g26", "fft", "sdpa"}),
             ("fp8_mlp", {"g26", "fft", "sdpa", "linear"})]
    previous = None
    for label, stages in specs:
        if label == "hyena" and case[1] == 768:
            continue
        ad, run = _window(ev, model, *case, attached=True, steps=5)
        scope = nullcontext() if stages is None else install_pr2i_w24_streaming_eval_accel(ad)
        with scope as lease:
            if lease:
                lease.state.stages = stages
                if label == "layout_visibility":
                    lease.state.allow_cuda_graphs = False
            _, timing = _measure(run, 2, 3)
            if lease:
                timing["dispatch"] = lease.stats()
            _, clip = _window(ev, model, *case, attached=True, davis=True)
            out = clip()
            if stages is None:
                ref = out
            timing["parity"] = _parity(ref, out, "fp8_fast")
            current = timing["median_ms"]
            timing["delta_ms"] = current - previous if previous is not None else 0.0
            timing["speedup"] = rows["bare"]["median_ms"] / current if rows else 1.0
            previous = current
            rows[label] = timing
            print("ablation", _name(*case), label, current, timing["parity"]["mask_logits"], flush=True)
    return rows


def _hygiene():
    import ast
    import subprocess

    tests = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
    if _MODULE.stat().st_mtime_ns > tests.stat().st_mtime_ns:
        raise RuntimeError("G63A tests predate implementation")
    diff = subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO, text=True).splitlines()
    pyc = [str(f) for path in (_REPO, _WORK, _source()) for f in path.rglob("*.pyc")]
    allowed = sys.stdlib_module_names | {"torch", "numpy", "PIL", "pycocotools", "pytest",
                                       "second_opt", "results_vos", "gb300_speedup_lab"}
    imports = set()
    for path in (_MODULE, tests):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module.split(".")[0])
    unexpected = sorted(imports - allowed)
    if diff or pyc or unexpected:
        raise RuntimeError(f"G63A release check failed {diff=} {pyc=} {unexpected=}")
    return dict(git_diff=diff, pyc=pyc, imports=sorted(imports), proprietary_imports=unexpected,
                module_mtime_ns=_MODULE.stat().st_mtime_ns, tests_mtime_ns=tests.stat().st_mtime_ns)


def _rollup(tables, mode):
    cases = [row for table in tables for row in table.values()]
    davis = [metrics for row in cases for order in ("forward", "reverse")
             for metrics in row[order][mode]["parity"].values()]
    timed = [metrics for row in cases for order in ("forward", "reverse")
             for metrics in row[order][mode]["timed_parity"]]
    if any(c["mask_logits"]["union"] == 0 for c in davis):
        raise RuntimeError("empty DAVIS isolation mask")
    return dict(davis=_summary(davis), timed=_summary(timed), all_checks=_summary(davis + timed),
                cross_window_leak=max(r["summary"][mode]["cross_window_leak"] for r in cases),
                cross_object_leak=max(r["summary"][mode]["cross_object_leak"] for r in cases))


def benchmark(*, warmup=4, iters=8):
    from torch._dynamo.utils import counters, graph_break_reasons

    if warmup < 1 or iters < 1:
        raise ValueError("positive warmup and iters required")
    env = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1",
               TRITON_DEFAULT_FP_FUSION="1", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(_WORK))
    if any(os.getenv(k) != v for k, v in env.items()):
        raise RuntimeError("expected the guarded GPU1 environment")
    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3)
            or "GB300" not in torch.cuda.get_device_name()):
        raise RuntimeError("requires GB300 GPU1")
    _hygiene()
    hashes = files_sha256()
    ev, model, meta = _load()
    counters.clear()
    graph_break_reasons.clear()
    profiles = _profiles(ev, model, warmup)
    ablation = {_name(*c): _ablate(ev, model, c) for c in _CASES if c[0] == 24 and c[2] == 8}
    bench = {_name(*c): _paired(ev, model, c, warmup, iters) for c in _CASES}
    attached = {_name(*c): _paired(ev, model, c, warmup, iters, attached=True) for c in _CASES}
    breaks = max(len(graph_break_reasons), sum(counters["graph_break"].values()))
    if breaks or files_sha256() != hashes:
        raise RuntimeError("graph break or files changed during benchmark")
    modes = {mode: _rollup((bench, attached), mode) for mode in _MODES}
    attention = [b.mixer for b in model.blocks if b.kind == "A"]
    return dict(wave=_WAVE, version=_VERSION, hygiene=_hygiene(), commit=_COMMIT, pin=_COMMIT[:7], stale_sections=[],
                files_sha256=hashes, checkpoint=str(SOUP7), checkpoint_meta=meta, model_keys=len(model.state_dict()),
                source=str(_source()), allow_live_repo=True, gpu_index=1, gpu=torch.cuda.get_device_name(),
                environment=env, torch_version=torch.__version__, graph_breaks=breaks,
                input="Seed 63, uint8 CUDA RGB, fixed slot 0, rolling memory, n_new fresh frames per step",
                adapter="SlidingWindowStreamingAdapter._forward_windows_tta_batch",
                bench_with_video_caches=attached, profile_method="Bare CUDA events, median over three complete calls. "
                "Self time excludes instrumented children. Inclusive times overlap.",
                modes=modes, default_mode="bf16_exact", new_triton_kernels=[], new_gluon_kernels=[],
                cross_window_leak=max(r["cross_window_leak"] for r in modes.values()),
                cross_object_leak=max(r["cross_object_leak"] for r in modes.values()),
                isolation=f"DAVIS 2017 val {_CLIP}, tracks 1 and 2. Independent leases of the same mode. "
                "For next_window, invert every discarded RGB frame and change the previous prompt. "
                "Compare interleaved queries with independent same-object calls. For video cache hits, "
                "repeat the reference query to match native s2 recomputation. Record cold vs rolling and "
                "cold vs repeat convolution batch differences separately, including bare PR-2K.",
                parity_method="Against bare PR-2K with matching video cache setting on each timed window and "
                "DAVIS probe. FP64 flattened cosine and pooled foreground IoU at logits > 0. Empty unions score "
                "one and are counted separately. No empty DAVIS unions allowed.",
                ablation=ablation, ablation_method="Cumulative median step times with native video caches. "
                "Two warmups then three rolling windows, plus untimed parity on the first DAVIS window. "
                "G26 uses native norm and standalone AsymKV QKV. Hyena adds G29 at 1024 and G28c at 1152. "
                "Both FFT variants change foreground masks and are excluded from bf16_exact. "
                "The final scaled_mm MLP pilot is excluded from all modes.",
                timing="Synchronized wall milliseconds for _forward_windows_tta_batch including all views and fusion",
                dtype="bfloat16", native_use_fp8_sdpa=all(mx.use_fp8_sdpa for mx in attention),
                native_frozen_teacher_fp8_eval=any(getattr(mx, "_frozen_teacher_fp8_eval", False) for mx in attention),
                graph_cache_capacity=_GRAPH_CAP,
                warmup=warmup, iters=iters,
                profile=profiles, bench=bench)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iters", type=int, default=8)
    args = parser.parse_args()
    report = benchmark(warmup=args.warmup, iters=args.iters)
    tmp = _WORK / BENCH_JSON.name
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if tmp.stat().st_mtime_ns <= report["hygiene"]["tests_mtime_ns"]:
        raise RuntimeError("benchmark does not postdate tests")
    tmp.replace(BENCH_JSON)
    for section in ("bench", "bench_with_video_caches"):
        for case, result in report[section].items():
            print(section, case, result["summary"])


_MODES = {
    "bf16_exact": {"g26"},
    "bf16_hyena": {"g26", "fft"},
    "fp8_fast": {"g26", "fft", "sdpa"},
}
_GRAPH_CAP = 4
_AUTO_VRAM = object()
_RESOLUTION_COUNTERS = ("captures", "replays", "graph_hits", "eager_fallback_calls", "objbank_suffix_calls",
                        "g29_fft", "g28c_fft", "fp8_sdpa", "g26_qkv")
# Registry transitions may take the metadata lock, never the execution lock.
@dataclass
class _CorruptFlag:
    corrupt: bool = False


_INSTALL_LOCK = threading.RLock()
_LIVE_STATES = weakref.WeakSet()
_MODEL_LIFETIMES = weakref.WeakValueDictionary()
_CORRUPT_LOCK = threading.RLock()
_CORRUPT_FLAGS: dict[int, tuple[weakref.ref, _CorruptFlag]] = {}


def _corrupt_flag(model):
    key = id(model)
    with _CORRUPT_LOCK:
        entry = _CORRUPT_FLAGS.get(key)
        if entry is not None and entry[0]() is model:
            return entry[1]
        try:
            def _cleanup(_ref, k=key):
                with _CORRUPT_LOCK:
                    cur = _CORRUPT_FLAGS.get(k)
                    if cur is not None and cur[0] is _ref:
                        del _CORRUPT_FLAGS[k]

            ref = weakref.ref(model, _cleanup)
        except TypeError:
            try:
                attrs = vars(model)
            except TypeError:
                return _CorruptFlag(False)
            flag = attrs.get("_g63a_corrupt_flag")
            if not isinstance(flag, _CorruptFlag):
                flag = attrs["_g63a_corrupt_flag"] = _CorruptFlag(False)
            return flag
        flag = _CorruptFlag(False)
        _CORRUPT_FLAGS[key] = (ref, flag)
        return flag
_CAPTURE_LOCK = threading.RLock()
_REPO = _MODULE.parents[2]
_PROVIDERS = {
    "g26": _MODULE.with_name("g26_1024_fp8sdpa_bwd_pad128_sm103.py"),
    "g28c": _MODULE.with_name("g28c_hyena72_1152_and_eval_fastpath_sm103.py"),
    "g29": _MODULE.with_name("g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py"),
    "cudnn_fp8_sdpa_probe": _REPO / "gb300_speedup_lab/fp8_trunk/cudnn_fp8_sdpa_probe.py",
    "fa3d_fused_fp8_sdpa": _REPO / "gb300_speedup_lab/fp8_trunk/fa3d_fused_fp8_sdpa.py",
}


@cache
def _providers():
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g26_1024_fp8sdpa_bwd_pad128_sm103 as g26,
        g28c_hyena72_1152_and_eval_fastpath_sm103 as g28c,
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
    )
    from gb300_speedup_lab.fp8_trunk import cudnn_fp8_sdpa_probe, fa3d_fused_fp8_sdpa

    modules = (g26, g28c, g29, cudnn_fp8_sdpa_probe, fa3d_fused_fp8_sdpa)
    if any(Path(mod.__file__).resolve() != path for mod, path in zip(modules, _PROVIDERS.values(), strict=True)):
        raise RuntimeError("mixed G63A providers")
    verify_pr2i_hashes()
    return SimpleNamespace(**dict(zip(_PROVIDERS, modules, strict=True)))


def _pool_kv(mx, thw):
    return thw is not None and thw[0] > 1 and min(thw[1], thw[2]) >= mx.asym_kv_min_hw


def _g26_qkv(block, x_base, pending_res, *, thw, n_prefix_tokens, return_y,
             attn_mask=None, salience_map=None):
    """G46's G26 AsymKV path with native RMSNorm rounding for the Soup7 residual stream."""
    mx = block.mixer
    if (return_y or attn_mask is not None or n_prefix_tokens != 8
            or x_base.ndim != 3 or x_base.size(0) < 1 or x_base.size(2) != 2048
            or not _pool_kv(mx, thw)):
        return type(block)._run_norm1_qkv_pending(
            block, x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
            return_y=return_y, attn_mask=attn_mask, salience_map=salience_map)
    b = x_base.size(0)
    if pending_res is None:
        total, h = x_base, block.norm1(x_base)
    else:
        total, h = block.norm1.add_norm(x_base, pending_res)
    q, k, v = _providers().g26.g26_standalone_fa3d_asymkv_qkv(
        h.reshape(-1, 2048), mx.wq.weight, mx.wk.weight, mx.wv.weight, b, x_base.size(1),
        n_prefix_tokens, *thw, mx.asym_kv_stride, False)
    return total, None, q.view(b, -1, 2048), k.view(b, -1, 2048), v.view(b, -1, 2048), True


def _pack_linear(layer):
    scale = layer.weight.abs().amax().float().clamp_min(1e-12) / 448
    weight = (layer.weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).t()
    return scale, weight


def _scaled_linear(layer, pins, counts, refresh=None):
    # Pilot only. Dynamic input scales belong to this invocation, never to a
    # previous frame or object. Weights can be packed once for a frozen graph.
    probe = _providers().cudnn_fp8_sdpa_probe
    scale, weight = _pack_linear(layer)
    if refresh is not None:
        refresh.linear.append((layer, (scale, weight)))
    pins.extend((scale, weight))

    def linear(x):
        mat = x.reshape(-1, layer.in_features)
        if mat.size(0) % 16:
            return type(layer).forward(layer, x)
        with torch.autocast("cuda", enabled=False):
            quant, scales = probe._quantize_do_fp8_fused(mat, scale, 1.0)
            out = torch._scaled_mm(quant, weight, scale_a=scales[:1], scale_b=scale,
                                   out_dtype=torch.bfloat16, use_fast_accum=True)
        counts["scaled_mm"] += 1
        return out.view(*x.shape[:-1], -1)
    return linear


def _spectrum_key(weight, fh, fw, dtype):
    return weight.data_ptr(), weight._version, fh, fw, dtype, weight.device


def _spatial_config(mx):
    gen, mask = mx.kernel_gen, mx.mask
    return (id(mx), mx.backend, mx.spatial_temporal_mode, mx.kernel_channels, mx.allow_reduced_precision,
            id(gen), gen.l_cache, gen.coord_step_t, gen.coord_step_h, gen.coord_step_w,
            gen.num_layers, gen.hidden_dim, gen.out_dim, gen.omega_const_val,
            gen.omega_scale_min, gen.omega_scale_max, id(mask), mask.min_std, mask.max_std)


def _spatial_signature(mx):
    # The generator includes nonpersistent coordinate and frequency buffers.
    # nvSubQ also folds the shortcut into the cached spectrum.
    tensors = (mx.shortcut, *mx.kernel_gen.parameters(), *mx.kernel_gen.buffers(),
               *mx.mask.parameters(), *mx.mask.buffers())
    return (_spatial_config(mx),
            tuple((id(t), t.data_ptr(), t._version, t.device, t.dtype, t.shape, t.stride()) for t in tensors))


class _SpatialFilters(dict):
    """Share only the spatial part of PR-2K's joint filter across temporal lengths."""

    def __init__(self, mixer, spatial, counts, refresh=None):
        self.refresh = refresh
        super().__init__()
        self.mixer = mixer
        self.spatial = spatial
        self.counts = counts

    def _key(self, key):
        _, _, h, w, *options = key
        return (*_spatial_signature(self.mixer), 2 * h, 2 * w, *options)

    def get(self, key, default=None):
        if self.spatial is None or key[0] != "2d1d":
            return super().get(key, default)
        spatial_key = self._key(key)
        joint_key = (key[1], spatial_key)
        if joint_key in self:
            return self[joint_key]
        entry = self.spatial.get(spatial_key)
        if entry is None:
            return default
        hw, spec = entry
        with torch.inference_mode(False), torch.no_grad():
            temporal = self.mixer.temporal_kernel(
                key[1], conditioning=None, causal=key[4], out_dtype=key[-1]).contiguous()
        value = hw, temporal, spec
        if self.refresh is not None:
            self.refresh.filters.append((self.mixer, key, value))
        super().__setitem__(joint_key, value)
        self.counts["spatial_hits"] += 1
        return value

    def __setitem__(self, key, value):
        if self.refresh is not None:
            self.refresh.filters.append((self.mixer, key, value))
        if self.spatial is not None and key[0] == "2d1d":
            hw, _, spec = value
            spatial_key = self._key(key)
            self.spatial[spatial_key] = hw, spec
            key = (key[1], spatial_key)
            self.counts["spatial_builds"] += 1
        super().__setitem__(key, value)


def _exact_fft72(hyena, x, k, shortcut, crop_h, crop_w, spatial=None, refresh=None):
    """Bound the 1152 view's FP32 cuFFT workspace without changing spatial transforms."""
    # The pinned PR-2K fallback transforms each (channel, frame) independently.
    # Keep whole kernel groups together. The crop and shortcut use PR-2K's
    # original rounding, including the separate FP32 inverse normalization.
    spectrum = None
    if spatial is not None and not k.is_inference():
        key = _spectrum_key(k, 144, 144, x.dtype)
        spectrum = spatial.get(key)
        if spectrum is None:
            spectrum = torch.fft.rfft2(k.float(), s=(144, 144))
            spatial[key] = spectrum
        if refresh is not None:
            refresh.exact[k] = spectrum

    def part(features, kernels, skip, cached):
        b, c, t, h, w = features.shape
        ck = kernels.size(1)
        n = 144
        bins = n * (n // 2 + 1)
        padded = features.new_zeros((b, c, t, n, n), dtype=torch.float32)
        padded[..., :h, :w].copy_(features)
        xs = torch.fft.rfft2(padded)
        del padded
        ks = cached if cached is not None else torch.fft.rfft2(kernels.float(), s=(n, n))
        ys = torch.empty_like(xs)
        hyena._w10_cufft_cmul_2d_fwd_safe_kernel[((bins + 255) // 256, ck)](
            torch.view_as_real(xs), torch.view_as_real(ks), torch.view_as_real(ys),
            b, c, ck, t, bins, GROUP_SIZE=c // ck, FILM_BATCHED=False, BLOCK_M=256, num_warps=4)
        del xs, ks
        y = torch.fft.irfft2(ys, s=(n, n), norm="forward")
        y[..., crop_h:crop_h+h, crop_w:crop_w+w].mul_(1. / (n * n))
        return hyena._hyena640_crop_cast_add_shortcut_safe_op(
            y, features, skip, crop_h, crop_w, h, w, hyena._w10_dtype_to_code(features.dtype))

    specs = (None, None) if spectrum is None else spectrum.chunk(2, 1)
    groups = zip(x.chunk(2, 1), k.chunk(2, 1), shortcut.chunk(2), specs, strict=True)
    return torch.cat([part(*group) for group in groups], dim=1)


@contextmanager
def _engines(model, size, stages, pins, counts, *, eager_cache=None, spatial=None, refresh=None):
    """Scope the same kernel routes to eager calls or graph warmup and capture."""
    from second_opt.vos import hyena_nd

    p = _providers()
    tid = threading.get_ident()
    with _CAPTURE_LOCK, ExitStack() as stack:
        def sdpa(q, k, v, *, attn_mask=None, is_causal=False):
            if (is_causal or attn_mask is not None or q.shape[1] != k.shape[1]
                    or q.dtype != torch.bfloat16 or q.shape[-1] != 128):
                raise RuntimeError("unexpected Soup7 SDPA signature")
            counts["fp8_sdpa"] += 1
            return p.cudnn_fp8_sdpa_probe.cudnn_fp8_sdpa(q, k, v)

        def qkv(block, *args, **kw):
            result = _g26_qkv(block, *args, **kw)
            counts["g26_qkv"] += int(result[-1])
            return result

        for block in model.blocks:
            mx = block.mixer
            if block.kind == "A":
                if "g26" in stages:
                    stack.enter_context(patch.object(block, "_run_norm1_qkv_pending", MethodType(qkv, block)))
                if "sdpa" in stages:
                    stack.enter_context(patch.object(mx, "_run_sdpa", sdpa))
            if "linear" in stages and hasattr(block.mlp, "w1"):
                for layer in (block.mlp.w1, block.mlp.w2):
                    stack.enter_context(patch.object(layer, "forward", _scaled_linear(layer, pins, counts, refresh)))
            if block.kind == "H":
                # Private cached kernels prevent a bare prewarm from silently
                # bypassing G29 or retaining spectra for the whole prefix ramp.
                filters = eager_cache.get(mx) if eager_cache is not None else None
                if filters is None:
                    shared = spatial if size in (1024, 1152) else None
                    filters = _SpatialFilters(mx, shared, counts, refresh)
                    if eager_cache is not None:
                        eager_cache[mx] = filters
                pins.append(filters)
                stack.enter_context(patch.object(mx, "_eval_filter_cache", filters))

        if "fft" in stages and size == 1024:
            # G29 only routes this thread. Its release restores both upstream
            # modules. Private evaluation spectra are retained by this graph.
            g29 = p.g29
            g29.patch_g29_hyena_tc_fft_btchw(_teacher_scoped=True)
            stack.callback(g29.unpatch_g29_hyena_tc_fft_btchw, _teacher_scoped=True)
            owner = SimpleNamespace(enable_hyena_tc_fft_eval=True)
            stack.enter_context(patch.object(g29._TLS, "active_g29_teacher_v2", owner, create=True))
            native = hyena_nd.nvsubq_eval_fftconv2d_btchw

            def tc_fft(x, bundle):
                if threading.get_ident() == tid and g29._hyena_caller_in_scope():
                    side = g29._lookup_eval_kf_side(bundle[0])
                    if side is not None and side[2] == 128 and side[3] == torch.cuda.current_stream().cuda_stream:
                        # The same stream builds, captures and consumes the
                        # spectra. Pin them even on runtimes without capture IDs.
                        kfh, sg = side[:2]
                        if eager_cache is not None or torch.cuda.is_current_stream_capturing():
                            if refresh is not None:
                                refresh.record_g29(bundle[0], kfh, sg)
                            pins.extend((kfh, sg))
                            counts["g29_fft"] += 1
                            return g29.g29_hyena_tc_fft_eval_fwd_op(x, kfh, sg, bundle[1], 128)
                return native(x, bundle)

            stack.enter_context(patch.object(hyena_nd, "nvsubq_eval_fftconv2d_btchw", tc_fft))

        if (eager_cache is not None or spatial is not None) and "fft" not in stages and size == 1152:
            original = hyena_nd._hyena640_fftconv2d_fwd_op

            def exact72(x, k, shortcut, crop_h, crop_w):
                if (threading.get_ident() != tid or x.ndim != 5 or x.size(1) != 2048
                        or x.shape[-2:] != (72, 72) or x.dtype != torch.bfloat16
                        or k.shape != (1, 256, 143, 143) or shortcut.shape != (2048,)
                        or (crop_h, crop_w) != (71, 71)):
                    return original(x, k, shortcut, crop_h, crop_w)
                counts["exact_fft72"] += 1
                return _exact_fft72(hyena_nd, x, k, shortcut, crop_h, crop_w, spatial, refresh)

            stack.enter_context(patch.object(hyena_nd, "_hyena640_fftconv2d_fwd_op", exact72))

        if "fft" in stages and size == 1152:
            g28c = p.g28c
            original = hyena_nd._hyena640_fftconv2d_fwd_op
            spectra = {} if eager_cache is None else eager_cache.setdefault("spectra", {})
            pins.append(spectra)

            def hyena72(x, k, shortcut, crop_h, crop_w):
                if threading.get_ident() != tid or not g28c.router_eligible(x, k, crop_h, crop_w):
                    return original(x, k, shortcut, crop_h, crop_w)
                n = g28c.alias_free_fft_len(x.size(-1), k.size(-1), crop_w)
                if k not in spectra:
                    spectra[k] = g28c.compute_khat(k, n)
                    if refresh is not None:
                        refresh.g28c.append((k, n, spectra[k]))
                counts["g28c_fft"] += 1
                return g28c.hyena72_conv_khat(x, *spectra[k], shortcut, crop_h, crop_w, n)

            stack.enter_context(patch.object(hyena_nd, "_hyena640_fftconv2d_fwd_op", hyena72))
        yield


@dataclass(frozen=True)
class _Call:
    n: int
    diag: bool
    update: bool
    frontier: int | None
    bank_meta: tuple = ()
    carry_suppressed: bool = False
    ic2_causal_proto: bool = False
    objbank_suffix: bool = False

    def kwargs(self, inputs):
        kw = dict(query_only_last_n=self.n, return_occ_diag=self.diag)
        if self.update:
            kw.update(update_objbank_state=True, objbank_update_last_n=self.frontier)
        if self.bank_meta:
            from second_opt.vos.object_bank_v1 import ObjectBankState

            fields = dict(self.bank_meta)
            fields.update((k[5:], v) for k, v in inputs.items() if k.startswith("bank."))
            kw["objbank_state"] = ObjectBankState(**fields)
        return kw


def _teacher_diagnostics(model):
    yield model, "_last_mid_tap"
    mid = getattr(model, "mid_corr_block", None)
    if mid is not None:
        orig = getattr(mid, "_orig_mod", mid)
        yield orig, "_last_mid_delta_x"
        yield orig, "_pre_occ_last"
        if orig is not mid and "_pre_occ_last" in vars(mid):
            yield mid, "_pre_occ_last"


@contextmanager
def _preserve_teacher_diagnostics(model):
    missing = object()
    saved = [(module, name, getattr(module, name, missing)) for module, name in _teacher_diagnostics(model)]
    try:
        yield
    finally:
        for module, name, value in saved:
            if value is not missing:
                setattr(module, name, value)
            elif hasattr(module, name):
                delattr(module, name)


def _table_dispatch(name, getter, lock, active):
    # Keep the wrapper independent of the lifetime of any one registration.
    @wraps(getter)
    def lookup(*args, **kwargs):
        with lock:
            frames = active.get(threading.get_ident())
            callback = frames[-1][1] if frames else None
        if callback is None:
            return getter(*args, **kwargs)
        return callback(name, getter, *args, **kwargs)

    return lookup


@contextmanager
def _hyena_table_hooks(names, callback):
    """Share one dispatcher per PR-2K getter across teacher and student."""
    from second_opt.vos import hyena_nd

    lock, registry = vars(hyena_nd).setdefault("_G77_TABLE_HOOK_DISPATCHER", (threading.Lock(), {}))
    tid, token = threading.get_ident(), object()
    installed = []
    try:
        with lock:
            for name in names:
                if name not in registry:
                    getter, active = getattr(hyena_nd, name), {}
                    setattr(hyena_nd, name, _table_dispatch(name, getter, lock, active))
                    registry[name] = getter, active
                _, active = registry[name]
                active.setdefault(tid, []).append((token, callback))
                installed.append(name)
        yield
    finally:
        with lock:
            for name in installed:
                getter, active = registry[name]
                frames = active[tid]
                frames[:] = [frame for frame in frames if frame[0] is not token]
                if not frames:
                    del active[tid]
                if not active:
                    setattr(hyena_nd, name, getter)
                    del registry[name]


def _pin_hyena_tables(stack, state, pins):
    """Use the exact warmup tables during capture, even after global eviction."""
    tables = {}

    def lookup(name, getter, *args, **kwargs):
        key = name, args, tuple(kwargs.items())
        if key not in tables:
            if state.capturing:
                raise RuntimeError(f"missing warmup for {name}{key}")
            table = getter(*args, **kwargs).copy()
            tables[key] = table
            pins.extend(_leaves(table))
        return tables[key]

    # PR-2K's cached Toeplitz path looks up a separate KW=1 table even
    # with a warm filter. The diagonal projection and cuFFT phase are backward-only.
    names = ("_w10_get_1d_dft_tables", "_get_temporal_dft_tables", "_get_spatial_2d_dft_tables")
    stack.enter_context(_hyena_table_hooks(names, lookup))


def _build_filter(mx, key, captured):
    """Mirror pinned HyenaND3D._forward_from_qkv for captured teacher geometries."""
    from second_opt.vos import hyena_nd as hyena

    mode, t, h, w, causal, triton = key[:6]
    shape = (t if mode == "3d" else 1, h, w)
    if mx._can_use_fused_siren3_mask(None, triton):
        kernel = mx._run_fused_siren3_mask_bhl(shape, out_is_bf16=False)
    else:
        blh, coords = mx.kernel_gen(shape, conditioning=None, use_triton=triton)
        kernel = mx.mask.apply_and_to_bhl(blh, coords, use_triton=triton)
    if mode == "3d":
        if causal:
            kernel = kernel[:, :, t - 1:]
        return kernel.contiguous(), 0 if causal else t - 1, h - 1, w - 1

    hw = kernel.squeeze(2).contiguous()
    dtype = key[-1]
    temporal = mx.temporal_kernel(t, conditioning=None, causal=causal, out_dtype=dtype).contiguous()
    # Use the route selected at capture. Eligibility may have been patched by G29.
    spec = captured[2]
    if spec is not None:
        if spec[0] == "nvsubq_kf":
            bundle = hyena.nvsubq_build_eval_kf(hw, mx.shortcut, h - 1, w - 1, key[7], dtype)
            spec = ("nvsubq_kf", key[7], bundle)
        elif spec[0] == "toep_w10":
            fw = spec[1]
            table = hyena._w10_get_1d_dft_tables(w, hw.size(-1), fw, w - 1, hw.device)
            spec = ("toep_w10", fw, *hyena._w10_launch_rfft1d_k(hw, fw, table, hyena._dot_prec_for_dtype(dtype)))
        else:
            raise RuntimeError(f"unsupported captured Hyena spectrum {spec[0]}")
    return hw, temporal, spec


class _RefreshPlan:
    """References into warmup storage, independent of subsequent cache eviction."""

    def __init__(self):
        self.linear = []
        self.filters = []
        self.exact = {}
        self.g28c = []
        self.g29 = []

    def record_g29(self, kf, kfh, sg):
        for _, key, value in self.filters:
            if key[0] != "2d1d":
                continue
            hw, _, spec = value
            if spec is not None and spec[0] == "nvsubq_kf" and spec[2][0] is kf:
                self.g29.append((kf, hw, key[2] - 1, key[3] - 1, key[7], (kfh, sg)))
                return
        raise RuntimeError("G29 spectrum has no captured Hyena filter")

    def destinations(self):
        for _, dst in self.linear:
            yield dst
        for _, _, dst in self.filters:
            yield dst
        yield from self.exact.values()
        for *_, dst in self.g28c:
            yield dst
        for *_, dst in self.g29:
            yield dst


def _leaves(tree):
    if isinstance(tree, torch.Tensor):
        yield tree
    elif isinstance(tree, dict):
        for item in tree.values():
            yield from _leaves(item)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from _leaves(item)


def _refresh_graphs(plans):
    # One write per physical buffer across views, query counts and temporal lengths.
    written = set()

    def update(dst, make):
        leaves = list(_leaves(dst))
        if all(t.data_ptr() in written for t in leaves):
            return
        for old, new in zip(leaves, _leaves(make()), strict=True):
            if old.shape != new.shape or old.dtype != new.dtype:
                raise RuntimeError("captured buffer shape or dtype changed")
            ptr = old.data_ptr()
            if ptr not in written and ptr != new.data_ptr():
                # Some spectra and packed weights were allocated in inference mode.
                with torch.inference_mode() if old.is_inference() else nullcontext():
                    old.copy_(new)
            written.add(ptr)

    filters = defaultdict(list)
    for plan in plans:
        for layer, dst in plan.linear:
            update(dst, lambda: _pack_linear(layer))
        for mx, key, dst in plan.filters:
            filters[mx, key].append(dst)
    for (mx, key), destinations in filters.items():
        # Keep at most one fresh filter tuple live across all query shapes.
        fresh = _build_filter(mx, key, destinations[0])
        for dst in destinations:
            update(dst, lambda: fresh)
        del fresh
    for plan in plans:
        for hw, dst in plan.exact.items():
            update(dst, lambda: torch.fft.rfft2(hw.float(), s=(144, 144)))
        for hw, n, dst in plan.g28c:
            update(dst, lambda: _providers().g28c.compute_khat(hw, n))
        for kf, hw, h, w, n, dst in plan.g29:
            provider = _providers().g29
            # The original version-bound lookup is stale. Replays own the
            # pinned pair directly and refresh never registers another side entry.
            with provider._LOCK:
                provider._EVAL_KF_TC_SIDE.pop(id(kf), None)
            update(dst, lambda: provider.build_kf_hat_general(hw.detach(), h, w, n))


_POOL_CACHES = {
    "second_opt.vos.corr_kernels": ("_COORD_CACHE",),
    "second_opt.vos.hyena_nd": ("_DFT_CACHE", "_SPATIAL_2D_DFT_CACHE", "_CONV1D_T_DIAG_CACHE",
                                "_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE", "_W10_BWD_PHASE_CACHE"),
    "second_opt.vos.attention_3d": ("_CUDNN_CONST_SCALARS_CACHE", "_CUDNN_DEV_SCRATCH_CACHE"),
    "gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe": ("_CONST_SCALARS_CACHE",),
    "gb300_speedup_lab.walnut_h4k4_lab.g29_128m_fp8_staircase_and_fast_teacher_v2_sm103": ("_DFT_MATS_CACHE",),
    "second_opt.vos.sm103_speedups.gluon_nvfp4_hyena_sm103": (
        "_GLUON_HYENA_DFT_CACHE", "_GLUON_EMPTY_SENTINELS", "_GLUON_Q64_DESC_CACHE"),
    "second_opt.vos.nvfp4_mlp": ("_RHT16_MAT_CACHE", "_RHT64_BF16_CACHE", "_GPU_SR_SEED_BUFS"),
    "second_opt.vos.nvfp4_qkv": ("_EMPTY_SENTINELS",),
    "second_opt.vos.metrics": ("_DISK_KERNEL_CACHE", "_DISK_KERNEL_TORCH_CACHE"),
    "second_opt.vos.data": ("_SPATIAL_COORD_CACHE",),
    "second_opt.vos.loss_kernels_q4": ("_DUMMY_CACHE", "_ONES_CACHE", "_SCRATCH_CACHE"),
}


def _pin_runtime_caches(model, pins):
    # eval_eager_guard restores dicts in place between checkpoints. Keep the
    # leaves themselves, including values in dict subclasses opaque to PyTree.
    from second_opt.vos.regional_compile import _INSTANCE_CACHE_ATTRS

    seen = {id(t) for t in pins}

    def pin(owner, names):
        for name in names:
            for tensor in _leaves(getattr(owner, name, None)):
                if id(tensor) not in seen:
                    pins.append(tensor)
                    seen.add(id(tensor))

    names = (*_INSTANCE_CACHE_ATTRS, "_cached_rope", "_w1_bf16_shadow", "_w2_bf16_shadow")
    for module in model.modules():
        pin(module, names)
    for path, names in _POOL_CACHES.items():
        if (module := sys.modules.get(path)) is not None:
            pin(module, names)


_STRICT_SIDES = (640, 768, 1024, 1152)
_TRIPLET = ("f4_rgb", "x_rgb", "phi_in_n")


def _graph_key(call, attached, inputs):
    return call, attached, tuple((k, t.shape, t.stride(), t.dtype) for k, t in sorted(inputs.items()))


def _call_policy(model, n, diag=False, update=False, frontier=None, meta=(), suffix=False):
    from second_opt.vos import object_bank_v1 as bank

    return _Call(n, diag, update, frontier, tuple(meta), objbank_suffix=suffix,
                 carry_suppressed=bank.is_checkpoint_or_aux_replay_active(),
                 ic2_causal_proto=getattr(getattr(model.decoder, "iter_corr", None),
                                          "ic2_causal_proto", False))


def _validate_640_filters(refresh, model, t):
    # These are the only representations _build_filter can regenerate in place.
    expected = {b.mixer for b in model.blocks if b.kind == "H"}
    if (model.config.patch_size != 16 or not expected or refresh.exact or refresh.g28c or refresh.g29
            or {mx for mx, _, _ in refresh.filters} != expected):
        raise RuntimeError("unverified 640 Hyena capture")
    for _, key, value in refresh.filters:
        if key[1:4] != (t, 40, 40):
            raise RuntimeError("unexpected 640 Hyena grid")
        if key[0] == "3d" and len(value) == 4 and isinstance(value[0], torch.Tensor):
            continue
        if key[0] == "2d1d" and len(value) == 3 and all(isinstance(v, torch.Tensor) for v in value[:2]):
            spec = value[2]
            if spec is None or (spec and (
                    (spec[0] == "nvsubq_kf" and len(spec) == 3 and spec[1] == key[7])
                    or (spec[0] == "toep_w10" and len(spec) == 4)) and any(True for _ in _leaves(spec))):
                continue
        raise RuntimeError("unsupported captured 640 Hyena spectrum")


class _StaleGraphInputs(RuntimeError):
    pass


def _input_storage(t):
    return (id(t), t.data_ptr(), t.storage_offset(), tuple(t.shape), t.stride(), t.dtype, t.device,
            t.is_neg(), t.is_conj(), t._is_view(), any(step < 0 for step in t.stride()))


class _Replay:
    """One immutable model signature and one static view geometry per captured graph."""

    def __init__(self, state, inputs, call, attached):
        self.pins = []
        self.refresh = _RefreshPlan()
        self._capture_inputs(inputs)
        self.graph = torch.cuda.CUDAGraph()
        self.stream = state.capture_stream
        model = state.model
        size = inputs["rgb"].size(-1)
        calls = defaultdict(int)
        self.stream.wait_stream(torch.cuda.current_stream())
        with _preserve_teacher_diagnostics(model), torch.cuda.stream(self.stream), \
                torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False), \
                _engines(model, size, state.stages, self.pins, calls,
                         spatial=state.spatial_filters, refresh=self.refresh), ExitStack() as stack:
            local = state._lifetime.local
            static_stem = None
            if attached:
                payload = {k: t for k, t in self.inputs.items() if k not in ("rgb", "prompt") and not k.startswith("bank.")}
            else:
                # Keep the direct PR-2K correlation path. Substituting an
                # encoded triplet here changes the slot-zero convolution.
                static_stem = (self.inputs["rgb"], self.inputs["prompt"], (self.inputs["s2"], self.inputs["s4"]))
                payload = None

            extra = call.kwargs(self.inputs)

            def forward():
                from second_opt.vos.pre_mem_vis import vis_pre_model_output_hook

                # Arm each pass separately. run_model bypasses the public
                # model entry points, which mask this slot on reentry.
                previous = getattr(local, "static_stem", None)
                local.static_stem = static_stem
                try:
                    out = state.run_model(self.inputs["rgb"], self.inputs["prompt"], calls,
                                          cached_rgb_stem=payload, **extra)
                finally:
                    local.static_stem = previous
                # Consume the model hook's transient field during capture.
                # Replay must also return an owned pre_occ_logits on every call.
                return vis_pre_model_output_hook(model, (), out)

            _pin_hyena_tables(stack, state, self.pins)
            forward()
            _pin_runtime_caches(model, self.pins)
            self.stream.synchronize()
            torch.cuda.empty_cache()
            calls.clear()
            state.capturing = True
            try:
                with torch.cuda.graph(self.graph, stream=self.stream, pool=state.graph_pool):
                    self.outputs = forward()
            finally:
                state.capturing = False
            _pin_runtime_caches(model, self.pins)
        if size == 640:
            _validate_640_filters(self.refresh, model, inputs["rgb"].size(1))
        self.calls = dict(calls)
        patch_size = model.config.patch_size
        thw = (inputs["rgb"].size(1), size // patch_size, size // patch_size)
        pooled = sum(_pool_kv(b.mixer, thw) for b in model.blocks if b.kind == "A")
        fft = {1024: "g29_fft", 1152: "g28c_fft"}.get(size)
        for stage, key, expected in (("sdpa", "fp8_sdpa", 4), ("g26", "g26_qkv", pooled), ("fft", fft, 4)):
            if stage in state.stages and key and self.calls.get(key, 0) != expected:
                raise RuntimeError(f"expected {expected} {key} calls, got {self.calls}")

    def _capture_inputs(self, inputs):
        self.inputs = {k: t.clone() for k, t in inputs.items()}
        # Hold the originals even if a dictionary entry is later replaced.
        self._captured = {k: (t, _input_storage(t)) for k, t in self.inputs.items()}

    def _check_inputs(self):
        if (self.inputs.keys() != self._captured.keys()
                or any(self.inputs[k] is not original or _input_storage(original) != descriptor
                       for k, (original, descriptor) in self._captured.items())):
            raise _StaleGraphInputs("captured graph input storage changed")

    def replay(self, inputs, *, staged=False):
        self._check_inputs()
        for key, value in inputs.items():
            if staged and value is self.inputs[key] and key in (*_TRIPLET, "f2_rgb"):
                continue
            self.inputs[key].copy_(value)
        self.graph.replay()
        # PR-2K returns owned tensors. Neither view fusion nor a later replay
        # may change an earlier caller's output.
        if "objbank_aux" in self.outputs or "objbank_next_state" in self.outputs:
            from second_opt.vos.graft_harness import clone_detached_tree
            return clone_detached_tree(self.outputs)
        return {k: v.clone() for k, v in self.outputs.items()}


# A view contains the raw RGB data and pre-prompt feature maps only.
class _View:
    def __init__(self, frames, tags, f2, f4):
        self.frames = frames.clone()
        self.index = {tag: i for i, tag in enumerate(tags)}
        # The decoder may retain or modify the s2 skip. Prompt addition
        # allocates a new s4 tensor in PR-2K, so the original s4 stays private.
        self.f2 = f2.clone()
        self.f4 = f4


def _rows(x, indices):
    return torch.cat([x[:, i:i+1] for i in indices], dim=1)


def _merge(saved, fresh, hits):
    new = iter(fresh.split(1, dim=1))
    return torch.cat([next(new) if j is None else saved[:, j:j+1] for j in hits], dim=1)


def _stateless(model):
    return (model.id_bank is None and model.config.objbank_mode == "none"
            and all(getattr(x, "objbank_mode", "none") == "none"
                    for x in (model.decoder, model.mid_corr_block)))


def _has_hooks(module, *, children_only=False, check_training=False):
    registry = torch.nn.modules.module
    if (registry._global_forward_hooks or registry._global_forward_pre_hooks
            or registry._global_backward_hooks or registry._global_backward_pre_hooks):
        return True
    return any((check_training and m.training) or m._forward_hooks or m._forward_pre_hooks
               or m._backward_hooks or m._backward_pre_hooks
               for m in module.modules() if not children_only or m is not module)


def _cuda_eval(x):
    return (x.is_cuda and not torch.is_grad_enabled() and not torch.backends.cudnn.benchmark and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_device_capability(x.device) == (10, 3))


def _spread_uses(spread, n_frames, prompts, window, chunk):
    """Predict history requests from indices alone. Visibility nudges remain evaluator-only."""
    uses = defaultdict(list)
    start = 0
    prompts = sorted(prompts)
    while start < n_frames:
        # Like prepare_next_step, split a chunk at each newly prompted object.
        active = bisect_right(prompts, start)
        boundary = prompts[active] if active < len(prompts) else n_frames
        end = min(start + chunk, boundary)
        for prompt in prompts[:active]:
            first = max(start, prompt + 1)
            if first >= end:
                continue
            for index in spread(first - prompt - 1, window - 1 - (end - first), spread_v2=True):
                uses[prompt + 1 + index].append(end - 1)
        start = end
    return uses


def stem_cache_parity_contract(*, belady):
    """Describe the bf16_exact regression independently of the runtime video."""
    return dict(
        scope="W24 spread-v2, 1000 frames, prompt 0, chunk 1, no TTA, seed 42 tiny teacher 32x32",
        policy="Belady" if belady else "LRU",
        capacities=[64, 128, "inf"] if belady else [64],
        bitwise_oracle="untouched native PR-2K cap=inf" if belady else "untouched native PR-2K LRU64",
        max_ulp=0.0,
        stem_miss_batching="per frame" if belady else "native",
        vs_native_lru64=dict(cpu_fp32_atol=5e-6 if belady else 0.0,
                             gb300_bf16_measured_max_abs=0.0166015625 if belady else 0.0),
    )


class _BeladyStem:
    """Mixin for the pinned evaluator. Triplet views are borrowed until the next insertion."""

    def __init__(self, *, uses, **kwargs):
        super().__init__(**kwargs)
        self.uses = uses
        self.slabs = {}
        self.slots = defaultdict(dict)
        self.consumed = defaultdict(Counter)

    def get_triplet(self, view_key, f_idx):
        # PR-2K deduplicates misses but gathers once per consumer, including
        # cache hits. Different TTA views consume independent schedules.
        result = super().get_triplet(view_key, f_idx)
        self.consumed[view_key][int(f_idx)] += 1
        return result

    def _next(self, view_key, frame, now):
        times = self.uses.get(frame, ())
        i = bisect_left(times, now)
        if i < len(times) and times[i] == now:
            # Never advance past a future request on an unscheduled read.
            i = min(i + self.consumed[view_key][frame], bisect_right(times, now, i))
        return times[i] if i < len(times) else math.inf

    def put_triplet(self, view_key, f_idx, f4_rgb, x_rgb, phi_in_n, *, protected=None):
        frame = int(f_idx)
        features = (f4_rgb, x_rgb, phi_in_n)
        entries = self._entries[view_key]
        slots = self.slots[view_key]
        if view_key not in self.slabs:
            self.slabs[view_key] = tuple(x.new_empty((self.capacity, *x.shape)) for x in features)
        slabs = self.slabs[view_key]
        if any((x.shape, x.dtype, x.device) != (s.shape[1:], s.dtype, s.device)
               for x, s in zip(features, slabs, strict=True)):
            raise ValueError("RGB stem feature layout changed within a view")
        if frame not in entries:
            self.misses += 1
            if len(slots) < self.capacity:
                slots[frame] = len(slots)
            else:
                protected = protected or set()
                now = max(protected, default=frame)
                candidates = (k for k in slots if k not in self.pinned and k not in protected)
                victim = max(candidates, key=lambda k: (self._next(view_key, k, now), -k), default=None)
                if victim is None and frame in self.pinned:
                    # When a new prompt joins a full protected window, move one
                    # non-prompt to step storage so the new anchor stays pinned.
                    victim = next(k for k in slots if k not in self.pinned)
                    entries[victim] = tuple(x.clone() for x in entries[victim])
                elif victim is not None:
                    del entries[victim]
                if victim is not None:
                    slots[frame] = slots.pop(victim)
        if frame in slots:
            entries[frame] = tuple(s[slots[frame]].copy_(x.detach())
                                   for s, x in zip(slabs, features, strict=True))
        else:
            # A multi-object protected union may exceed capacity. Never overwrite
            # a live row. Own only the excess rows until this step completes.
            entries[frame] = tuple(x.detach().clone() for x in features)

    def clear_step_f2(self):
        super().clear_step_f2()
        self.consumed.clear()
        for view, entries in self._entries.items():
            if len(entries) > self.capacity:
                for frame in entries.keys() - self.slots[view].keys():
                    del entries[frame]

    def clear(self):
        super().clear()
        self.slabs.clear()
        self.slots.clear()
        self.consumed.clear()


_BELADY_ENCODERS = {}
_BELADY_LOCK = threading.RLock()
_BELADY_CACHES = weakref.WeakSet()


def _per_frame_stem(model, threads):
    """Make a cache miss independent of which other frames were evicted."""
    native = model.encode_rgb_stem_2d

    def encode(frames_rgb, *, include_f2=True):
        # PR-2K recursively expands a single CPU frame to a stride-zero pair
        # to select oneDNN's batched algorithm. Leave that internal call intact.
        if (model.training or torch.is_grad_enabled() or frames_rgb.shape[1] != 1 or frames_rgb.size(0) <= 1
                or (frames_rgb.device.type == "cpu" and frames_rgb.stride(0) == 0)):
            return native(frames_rgb, include_f2=include_f2)
        rows = [native(frame, include_f2=include_f2) for frame in frames_rgb.split(1)]
        return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}

    @wraps(native)
    def dispatch(*args, **kwargs):
        if torch.compiler.is_compiling():
            return native(*args, **kwargs)
        with _BELADY_LOCK:
            active = threading.get_ident() in threads
        return (encode if active else native)(*args, **kwargs)

    return patch.object(model, "encode_rgb_stem_2d", dispatch)


@contextmanager
def _belady_encoder(model):
    """Share one patch per model while counting overlapping scopes per thread."""
    key, thread = id(model), threading.get_ident()
    with _BELADY_LOCK:
        if key not in _BELADY_ENCODERS:
            threads = Counter()
            stack = ExitStack()
            stack.enter_context(_per_frame_stem(model, threads))
            _BELADY_ENCODERS[key] = threads, stack
        threads, stack = _BELADY_ENCODERS[key]
        threads[thread] += 1
    try:
        yield
    finally:
        with _BELADY_LOCK:
            threads[thread] -= 1
            if not threads[thread]:
                del threads[thread]
            if not threads:
                del _BELADY_ENCODERS[key]
                stack.close()


@contextmanager
def belady_stem_cache(ev):
    """Upgrade new spread-v2 caches with the cap=inf parity contract."""
    class Cache(_BeladyStem, ev._VideoRGBStemCache):
        pass

    registered = set()

    def upgrade(video, ad):
        cache = video._stem_cache
        if (cache is not None and ad.cfg.mem_policy == "spread"
                and ad.cfg.stream_spread_v2 and video.replay_mem_map is None):
            model = getattr(ad, "model", None)
            if id(model) not in registered and getattr(model, "encode_rgb_stem_2d", None) is not None:
                stack.enter_context(_belady_encoder(model))
                registered.add(id(model))
            # Pinned indices are a set, but several objects can share a prompt.
            prompts = video.prompt_idx_by_oid.values() if hasattr(video, "prompt_idx_by_oid") else cache.pinned
            uses = _spread_uses(ev._evenly_spread_indices, video.n_frames, prompts,
                                ad.cfg.window_size, video.chunk_n)
            video._stem_cache = Cache(capacity=cache.capacity, pinned_indices=cache.pinned, uses=uses)
            with _INSTALL_LOCK:
                _BELADY_CACHES.add(video._stem_cache)

    with ExitStack() as stack, _video_registration(ev, belady=upgrade):
        yield


def _safe_root_hooks(model):
    from second_opt.vos.pre_mem_vis import vis_pre_model_output_hook

    hooks = model._forward_hooks
    return (not model._forward_pre_hooks and not model._backward_hooks and not model._backward_pre_hooks
            and (not hooks or (len(hooks) == 1 and next(iter(hooks.values())) is vis_pre_model_output_hook)))


def _shared_stem_rows(state, frames, view, caches, ids):
    """Pinned evaluator lines 2796-2858. Preserve the ordered miss batch and every LRU touch."""
    misses, protected, queries = {}, defaultdict(set), set()
    for bi, (cache, fids) in enumerate(zip(caches, ids)):
        queries.add((cache, fids[-1]))
        for pos, fi in enumerate(fids):
            protected[cache].add(fi)
            if not cache.has_frame(view, fi) and (cache, fi) not in misses:
                misses[cache, fi] = frames[bi, pos]
    if misses:
        batch = torch.stack(list(misses.values())).unsqueeze(1)
        enc = state.model.encode_rgb_stem_2d(batch, include_f2=any(key in queries for key in misses))
        for mi, (cache, fi) in enumerate(misses):
            cache.put_triplet(view, fi, *(enc[k][mi, 0] for k in _TRIPLET), protected=protected[cache])
            if enc.get("f2_rgb") is not None and (cache, fi) in queries:
                cache.put_f2(view, fi, enc["f2_rgb"][mi, 0])

    # Keep all referenced tensors alive. The memo is local to this view,
    # generation and call. Copies into separate B rows never alias the LRU.
    rows = {k: [] for k in (*_TRIPLET, "f2_rgb")}
    seen, seen_f2 = {}, {}
    for bi, (cache, fids) in enumerate(zip(caches, ids)):
        trips = [cache.get_triplet(view, fi) for fi in fids]
        src = seen.setdefault((cache, fids, tuple(map(id, trips))), bi)
        for k, items in zip(_TRIPLET, zip(*trips)):
            rows[k].append((src, items))
        if "f2_rgb" in rows:
            f2 = cache.get_f2(view, fids[-1])
            if f2 is None:
                del rows["f2_rgb"]
            else:
                i = seen_f2.setdefault((cache, fids[-1], id(f2)), bi)
                rows["f2_rgb"].append((i, (f2,)))
    with state.lock:
        key = f"{view}/{frames.size(-1)}/{len(misses)}"
        state.miss_batches[key] = state.miss_batches.get(key, 0) + 1
    state._record(frames, stem_rows=len(ids), stem_misses=len(misses),
                  stem_row_assembly_reuses=len(ids) - len(seen))
    return rows


def _pack_rows(rows, dest=None):
    result = {}
    for k, group in rows.items():
        if dest is None:
            packed = []
            for i, (src, items) in enumerate(group):
                packed.append(torch.stack(items) if i == src else packed[src])
            result[k] = torch.stack(packed)
        else:
            for i, (src, items) in enumerate(group):
                if i == src:
                    torch.stack(items, out=dest[k][i])
                else:
                    dest[k][i].copy_(dest[k][src])
            result[k] = dest[k]
    return result


def _stage_candidate(state, frames, prompt, rows):
    """Validate all dense stack descriptors and storage before the first write."""
    if ("f2_rgb" not in rows or not state.graphs or frames.size(1) != state.window
            or state._signature(frames.device) != state.graph_signature
            or not state.refs or not _safe_root_hooks(state.model)
            or _has_hooks(state.model, children_only=True, check_training=True)):
        return None
    descriptors = dict(rgb=frames, prompt=prompt)
    sources = {frames.untyped_storage().data_ptr(), prompt.untyped_storage().data_ptr()}
    for name, group in rows.items():
        sample = group[0][1][0]
        for _, items in group:
            for item in items:
                if (type(item) is not torch.Tensor or item.shape != sample.shape
                        or item.device != frames.device or item.dtype != sample.dtype
                        or item.layout != torch.strided or item.dtype not in (torch.bfloat16, torch.float32)):
                    return None
                sources.add(item.untyped_storage().data_ptr())
        descriptors[name] = torch.empty((len(group), len(group[0][1]), *sample.shape),
                                        device="meta", dtype=sample.dtype)
    call = _call_policy(state.model, 1)
    key = _graph_key(call, True, descriptors)
    plan = state.graphs.get(key)
    if plan is None:
        return None
    try:
        plan._check_inputs()
    except _StaleGraphInputs:
        state._retire_stale_inputs()
        return None
    if (_graph_key(call, True, plan.inputs) != key
            or not state._strict_target(frames, 1, plan.inputs)):
        return None
    for dst in plan.inputs.values():
        ptr = dst.untyped_storage().data_ptr()
        if not ptr or ptr in sources or dst.device != frames.device:
            return None
        sources.add(ptr)
    return SimpleNamespace(owner=state, generation=state.generation, plan=plan, key=key,
                           rgb=frames, prompt=prompt, used=False, slot=None)


def _shared_forward(state, frames, prompt, rows):
    local = state._lifetime.local
    candidate = _stage_candidate(state, frames, prompt, rows) if state.strict_graphs else None
    try:
        local.borrowing = candidate is not None
        payload = _pack_rows(rows, candidate.plan.inputs if candidate else None)
        if candidate:
            candidate.payload = payload
            local.ticket = candidate
        return state.model(frames, prompt, return_aux=False, query_only_last_n=1, cached_rgb_stem=payload)
    finally:
        local.ticket = None
        local.borrowing = False
        if state.strict_graphs and not (candidate and candidate.used):
            state._record(frames, direct_graph_stage_fallbacks=1)


def _shared_eligible(ev, state, ad, frames, prompt, view, adapters, ids, opts):
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

    if (not state.refs or state._lifetime.owner is not state or not state.share_video_stem
            or state.model.forward is not state._lifetime.model_wrapper
            or state.model._call_impl is not state._lifetime.call_wrapper
            or getattr(state.model, "_compiled_call_impl", None) is not None
            or ad.cfg.window_size != state.window or ad.device.type != frames.device.type
            or not _cuda_eval(frames) or not _stateless(state.model) or not state.eligible()
            or not _safe_root_hooks(state.model) or _has_hooks(state.model, children_only=True, check_training=True)
            or frames.ndim != 5 or frames.dtype != torch.float32 or prompt.dtype != torch.float32
            or prompt.device != frames.device or not frames.is_contiguous() or not prompt.is_contiguous()
            or view not in ("512", "512_hflip", "640", "640_hflip")
            or opts.get("diag_out") is not None or opts.get("slice_to_n_new") is not True
            or type(opts.get("n_new", 1)) is not int or opts.get("n_new", 1) != 1
            or set(opts) - {"view_key", "adapters", "n_new", "slice_to_n_new", "window_frame_ids_batch", "diag_out"}):
        return False
    b, t, c, h, w = frames.shape
    return (b > 0 and 1 < t <= state.window and c == 3 and h == w
            and w in (_STRICT_SIDES if state.strict_graphs else _STRICT_SIDES[1:])
            and (not state.strict_sides or w in state.strict_sides) and prompt.shape == (b, 1, h, w)
            and adapters is not None and ids is not None and len(adapters) == len(ids) == b
            and adapters[0] is ad and len(set(map(id, adapters))) == b
            and all(type(a) is ev.SlidingWindowStreamingAdapter and a.model is ad.model and a.cfg == ad.cfg
                    and not a._alf_active and not a._objbank_persistent and a._supports_cached_rgb_stem
                    and a._supports_query_only_last_n and a.cfg.use_query_only_last_n and a.cfg.use_rgb_stem_cache
                    and not a.cfg.diag_occ_components and type(a._stem_cache) is ev._VideoRGBStemCache for a in adapters)
            and all(len(row) == t and all(type(i) is int for i in row) for row in ids)
            and g71c._query_suffix_eligible(state.model, t_frames=t, n_query=1)
            and state._signature(frames.device) is not None)


_VIDEO_DISPATCHERS = {}
_ACTIVE_DISPATCH_CALLS = set()


def _swapping_model_locked(model, span=None):
    if not (active := [s for s in _LIVE_STATES if s._swap_intervals]):
        return False
    if any(s.model is model for s in active):
        return True
    span = _model_intervals(model) if span is None else span
    return any(_intervals_overlap(s._swap_intervals, span) for s in active)


class _VideoDispatcher:
    """Share thread-local evaluator patches and exclude swaps globally while calls run."""

    def __init__(self, ev):
        self.registrations = {}
        cls, runner = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
        native, ensure = cls._run_model_batch, runner._ensure_video_caches_for_adapter
        native_tta = cls._forward_windows_tta_batch

        def release_call(call_tok):
            with _INSTALL_LOCK:
                _ACTIVE_DISPATCH_CALLS.discard(call_tok)

        def reserve_call(call):
            # Both sides reserve under _INSTALL_LOCK. Nested calls keep independent
            # tokens so a swap cannot enter between TTA views or during cache setup.
            if any(s._swap_intervals for s in _LIVE_STATES):
                raise RuntimeError("cannot run video evaluation during weight swap")
            call_tok = object()
            call.callback(release_call, call_tok)
            _ACTIVE_DISPATCH_CALLS.add(call_tok)

        @wraps(ensure)
        def create(video, ad):
            with ExitStack() as call:
                with _INSTALL_LOCK:
                    reserve_call(call)
                    belady = None
                    if video._stem_cache is None:
                        thread = threading.get_ident()
                        belady = next((upgrade for tid, _, upgrade, _ in reversed(self.registrations.values())
                                       if tid == thread and upgrade is not None), None)
                ensure(video, ad)
                if belady is not None:
                    belady(video, ad)

        @wraps(native_tta)
        def tta(ad, *args, **kwargs):
            with ExitStack() as call:
                with _INSTALL_LOCK:
                    reserve_call(call)
                return native_tta(ad, *args, **kwargs)

        @wraps(native)
        def run(ad, frames_btchw, prompt_b1hw, **opts):
            thread = threading.get_ident()
            with ExitStack() as call:
                with _INSTALL_LOCK:
                    reserve_call(call)
                    state = next((s for tid, s, _, _ in reversed(self.registrations.values())
                                  if tid == thread and s is not None and s.refs > 0 and ad.model is s.model), None)
                    if state is not None:
                        # Admit the entire call, including native fallbacks, before close can retire it.
                        call.enter_context(state._lifetime.call(state))
                if state is None:
                    return native(ad, frames_btchw, prompt_b1hw, **opts)
                return _video_run(ev, state, native, ad, frames_btchw, prompt_b1hw, opts)

        self._targets = (
            (cls, "_run_model_batch", native, run),
            (cls, "_forward_windows_tta_batch", native_tta, tta),
            (runner, "_ensure_video_caches_for_adapter", ensure, create),
        )

    def install(self):
        for owner, name, _, replacement in self._targets:
            setattr(owner, name, replacement)

    def restore(self):
        for owner, name, original, replacement in reversed(self._targets):
            if getattr(owner, name, None) is replacement:
                setattr(owner, name, original)


@contextmanager
def video_stem_scope(ev, state):
    """Dispatch this thread's video evaluation while excluding weight swaps.

    As in native PR-2K, the caller's runner owns its ev._VideoRGBStemCache.
    Create fresh runners after swap_weights_inplace, as the --g63a-ckpt-list
    loop in run_g63a_eval_vos_streaming.py does for each checkpoint.
    Like CPython's RLock and ExitStack, scope teardown assumes synchronous
    Python exception semantics rather than async SIGINT mid-cleanup.
    """
    if _sha(Path(ev.__file__)) != _EVAL:
        raise RuntimeError("unexpected streaming evaluator for video stem sharing")
    with _video_registration(ev, state=state):
        yield


@contextmanager
def _video_registration(ev, *, state=None, belady=None):
    token = object()
    with _INSTALL_LOCK:
        reg_span = _model_intervals(state.model) if state is not None else ()
        if state is not None and _swapping_model_locked(state.model, reg_span):
            raise RuntimeError("cannot enter video scope during weight swap")
        dispatcher = _VIDEO_DISPATCHERS.get(ev)
        created = dispatcher is None
        if created:
            dispatcher = _VideoDispatcher(ev)
        try:
            if created:
                dispatcher.install()
                _VIDEO_DISPATCHERS[ev] = dispatcher
            dispatcher.registrations[token] = threading.get_ident(), state, belady, reg_span
        except BaseException:
            # Roll back before releasing _INSTALL_LOCK so no peer sees abandoned patches.
            dispatcher.registrations.pop(token, None)
            if not dispatcher.registrations:
                dispatcher.restore()
                if _VIDEO_DISPATCHERS.get(ev) is dispatcher:
                    del _VIDEO_DISPATCHERS[ev]
            raise
    try:
        yield
    finally:
        with _INSTALL_LOCK:
            dispatcher.registrations.pop(token, None)
            if not dispatcher.registrations:
                dispatcher.restore()
                if _VIDEO_DISPATCHERS.get(ev) is dispatcher:
                    del _VIDEO_DISPATCHERS[ev]


def _video_run(ev, state, native, ad, frames_btchw, prompt_b1hw, opts):
    unhandled = object()
    local = state._lifetime.local
    if (torch.compiler.is_compiling() or getattr(local, "in_view", False)
            or getattr(local, "diagnostics", None) is not None):
        return native(ad, frames_btchw, prompt_b1hw, **opts)
    view = opts.get("view_key", "512")
    adapters, ids = opts.get("adapters"), opts.get("window_frame_ids_batch")
    local.in_view, local.view = True, view
    try:
        if state.share_video_stem:
            with state._dispatch_lock, torch.inference_mode(), torch.amp.autocast(
                    device_type=ad.device.type, dtype=ad._amp_dtype, enabled=ad._use_amp):
                if _shared_eligible(ev, state, ad, frames_btchw, prompt_b1hw, view, adapters, ids, opts):
                    rows = _shared_stem_rows(state, frames_btchw, view, [a._stem_cache for a in adapters],
                                             [tuple(row) for row in ids])
                    out = _shared_forward(state, frames_btchw, prompt_b1hw, rows)
                else:
                    out = unhandled
            if out is not unhandled:
                # Same tail and optional fields as PR-2K lines 2878-2892.
                ml = out["mask_logits"][:, -1:, 0].float()
                occ = out.get("occ_logits")
                iou = out.get("pred_iou")
                if iou is None and isinstance(out.get("mem_quality"), Mapping):
                    iou = out["mem_quality"].get("pred_iou")

                def tail(x):
                    return x[:, -1:, 0].float() if x.ndim == 3 else x[:, -1:].float()

                ol = torch.full(ml.shape[:2], 6., device=ml.device, dtype=torch.float32) if occ is None else tail(occ)
                return ml, ol, tail(iou) if isinstance(iou, torch.Tensor) else None
        return native(ad, frames_btchw, prompt_b1hw, **opts)
    finally:
        local.in_view, local.view = False, "unknown"


def _module_dispatch():
    # Distinguish nn.Module's call to forward from a direct forward inside
    # a hook, including one that passes exactly the same arguments. CPython
    # 3.12+ can check the caller without materializing a frame object.
    if hasattr(sys, "_getframemodulename"):
        return sys._getframemodulename(2) == torch.nn.modules.module.__name__
    return sys._getframe(2).f_globals is vars(torch.nn.modules.module)


class _ModelLifetime:
    """Shared by overlapping generations, including retired calls still in hooks."""

    def __init__(self, model):
        self.model = model
        self.lock = threading.RLock()
        self.dispatch_lock = threading.RLock()
        self.local = threading.local()
        self.diag_slots = {}
        self.diag_owner = None
        self.diag_modules = []
        self.pending_diag_owner = None
        self.inflight = 0
        self.pending_diag_clear = False
        self.pending_diagnostics = ()
        self.owner = None
        self.users = 0
        self.patches = ExitStack()
        self.call_wrapper = self.model_wrapper = self.stem_wrapper = None
        self.suffix_installed = False
        self._corrupt = _corrupt_flag(model)

    @property
    def corrupt_weights(self):
        return self._corrupt.corrupt

    def _bind_diagnostics(self, mid):
        # PR-2K reads, slices and clears this attribute inside unmodified
        # forward bodies as well as in the model output hook. Route all those
        # accesses through one invocation slot, without changing other models.
        name = "_pre_occ_last"
        original = type(mid)

        def read(module):
            if torch.compiler.is_compiling():
                return module.__dict__.get(name)
            slot = getattr(self.local, "diagnostics", None)
            if slot is not None:
                return slot.get(module)
            # An observer outside forward can still inspect a paused call.
            with self.lock:
                for active in reversed(self.diag_slots.values()):
                    if module in active:
                        return active[module]
                return vars(module).get(name)

        def write(module, value):
            if torch.compiler.is_compiling():
                module.__dict__[name] = value
                return
            slot = getattr(self.local, "diagnostics", None)
            if slot is not None:
                slot[module] = value
            else:
                with self.lock:
                    vars(module)[name] = value
                    self.diag_owner = object() if value is not None else None

        class ScopedMid(original):
            __slots__ = ()
            _pre_occ_last = property(read, write, lambda module: write(module, None))

        def restore():
            if type(mid) is ScopedMid:
                object.__setattr__(mid, "__class__", original)

        object.__setattr__(mid, "__class__", ScopedMid)
        self.diag_modules.append(mid)
        self.patches.callback(restore)

    def _diagnostics(self):
        # Live slots disappear with their invocation. Deferred cleanup
        # targets only the idle field and its owner at retirement.
        return [(module, name, vars(module).get(name) if name == "_pre_occ_last" else getattr(module, name, None))
                for module, name in _teacher_diagnostics(self.model)]

    def _flush_diagnostics(self):
        same_owner = self.diag_owner is self.pending_diag_owner
        for module, name, produced in self.pending_diagnostics:
            if name == "_pre_occ_last" and not same_owner:
                continue
            if produced is not None and getattr(module, name, None) is produced:
                setattr(module, name, None)
        self.pending_diagnostics = ()
        self.pending_diag_owner = None
        self.pending_diag_clear = False

    def clear_diagnostics(self):
        with self.lock:
            self.pending_diag_owner = self.diag_owner
            self.pending_diagnostics = self._diagnostics()
            self.pending_diag_clear = True
            if not self.inflight:
                self._flush_diagnostics()

    @contextmanager
    def call(self, state=None, *, forward=False, invocation=False):
        with self.lock:
            if state is None:
                state = self.owner
            if state is not None:
                if state._swap_intervals:
                    raise RuntimeError("cannot enter model during weight swap")
                state._inflight_calls += 1
            self.inflight += 1
            if invocation:
                parent = getattr(self.local, "diagnostics", None)
                token = object()
                previous_owner = self.diag_owner
                self.local.diagnostics = self.diag_slots[token] = dict.fromkeys(self.diag_modules)
        # A stem pre-hook can reenter even with the very same input objects.
        saved = getattr(self.local, "static_stem", None)
        if saved is not None:
            self.local.static_stem = None
        completed = False
        try:
            yield state
            completed = True
        finally:
            if saved is not None:
                self.local.static_stem = saved
            with self.lock:
                self.inflight -= 1
                if state is not None:
                    state._inflight_calls -= 1
                cleanup = state is not None and not state._inflight_calls and state._cleanup_pending
                if cleanup:
                    state._cleanup_pending = False
                if self.pending_diag_clear and forward:
                    # Record late teacher taps before output hooks replace them.
                    self.pending_diagnostics = self._diagnostics()
                if invocation:
                    slot = self.diag_slots.pop(token)
                    self.local.diagnostics = parent
                    # Commit only to the idle field we entered with. A later
                    # direct forward or external write may already own it.
                    if parent is None and (self.diag_owner is previous_owner or self.diag_owner is None):
                        self.diag_owner = None
                        for module, value in slot.items():
                            if self.pending_diag_clear and (forward or not completed):
                                value = None
                            vars(module)["_pre_occ_last"] = value
                            if value is not None:
                                self.diag_owner = token
                if self.pending_diag_clear and not self.inflight:
                    self._flush_diagnostics()
                detach = not self.inflight and not self.users and self.owner is None
            if cleanup:
                state._finish_restore()
            if detach:
                with _INSTALL_LOCK, self.lock:
                    self._detach_if_idle()

    def bind_model(self, state, g71c):
        self.owner = state
        if self.model_wrapper is not None:
            return
        model = self.model
        for module, name in _teacher_diagnostics(model):
            if name == "_pre_occ_last":
                self._bind_diagnostics(module)
        call_impl = model._call_impl
        native = type(model).forward

        # Keep tracking native calls through PR-2K's output hook even
        # between final close and completion of a retiring generation.
        @wraps(call_impl)
        def call(*args, **kwargs):
            if torch.compiler.is_compiling():
                return call_impl(*args, **kwargs)
            with self.call(invocation=True):
                ticket = getattr(self.local, "ticket", None)
                if ticket is not None and ticket.slot is None:
                    # Claim before any pre-hook. A nested module call gets its
                    # own slot even when the caller passes identical tensors.
                    ticket.slot = self.local.diagnostics
                return call_impl(*args, **kwargs)

        @wraps(native)
        def forward(mod, frames_rgb, prompt_mask, **kw):
            if self._corrupt.corrupt:
                raise RuntimeError("G63A weights are corrupted after an incomplete swap rollback")
            if torch.compiler.is_compiling():
                return native(mod, frames_rgb, prompt_mask, **kw)
            # Only nn.Module's dispatch shares the slot through its hooks.
            # A direct forward from a pre/post hook starts a fresh invocation.
            direct = getattr(self.local, "diagnostics", None) is None or not _module_dispatch()
            with self.call(forward=True, invocation=direct) as active:
                if active is None:
                    return native(mod, frames_rgb, prompt_mask, **kw)
                return active._evaluate(mod, frames_rgb, prompt_mask, kw)

        self.patches.callback(g71c._restore_attr, model, "_call_impl", vars(model).get("_call_impl"), call)
        self.call_wrapper = model._call_impl = call
        self.model_wrapper = MethodType(forward, model)
        self.patches.callback(g71c._restore_attr, model, "forward", None, self.model_wrapper)
        model.forward = self.model_wrapper

    def stem_forward(self, frames, prompt_mask, **kwargs):
        if self._corrupt.corrupt:
            raise RuntimeError("G63A weights are corrupted after an incomplete swap rollback")
        if not torch.compiler.is_compiling():
            slot = getattr(self.local, "claimed_stem", None)
            if slot is not None:
                if (slot and frames is slot[0] and prompt_mask is slot[1]
                        and (not kwargs or (len(kwargs) == 1 and kwargs.get("valid_objects", False) is None))
                        and _module_dispatch()):
                    self.local.claimed_stem = ()
                    return slot[2]
                stem = self.model.stem
                return type(stem).forward(stem, frames, prompt_mask, **kwargs)
        owner = self.owner
        if owner is not None:
            return owner.forward(frames, prompt_mask, **kwargs)
        stem = self.model.stem
        return type(stem).forward(stem, frames, prompt_mask, **kwargs)

    def attach(self, state, g71c):
        # Under _INSTALL_LOCK. Native calls can outlive the last user.
        if self.stem_wrapper is None:
            stem = self.model.stem
            call_impl = stem._call_impl

            @wraps(call_impl)
            def call(*args, **kwargs):
                if torch.compiler.is_compiling():
                    return call_impl(*args, **kwargs)
                local = self.local
                slot = getattr(local, "static_stem", None)
                parent = getattr(local, "claimed_stem", None)
                if slot is None and parent is None:
                    return call_impl(*args, **kwargs)
                # Claim before pre-hooks. A nested stem masks the claim even
                # if the hook passes the very same objects and keywords.
                # The empty tuple forces native dispatch until the hook exits.
                local.static_stem = None
                local.claimed_stem = slot if slot is not None else ()
                try:
                    return call_impl(*args, **kwargs)
                finally:
                    local.claimed_stem = parent

            self.patches.callback(g71c._restore_attr, stem, "_call_impl", vars(stem).get("_call_impl"), call)
            stem._call_impl = call
            self.stem_wrapper = self.stem_forward
            self.patches.callback(g71c._restore_attr, stem, "forward", None, self.stem_wrapper)
            stem.forward = self.stem_wrapper
        self.users += 1
        state.extensions.callback(self.release)
        if state.enable_objbank_suffix and not self.suffix_installed:
            # G71-C also wraps _call_impl. Unwind both wrappers in LIFO order.
            with ExitStack() as decoder:
                g71c._install_suffix_decoder(decoder, self.model)
                self.patches.enter_context(decoder.pop_all())
            self.suffix_installed = True

    def _detach_if_idle(self):
        if not self.users and not self.inflight and self.owner is None:
            self.suffix_installed = False
            self.call_wrapper = self.model_wrapper = self.stem_wrapper = None
            self.patches.close()
            self.diag_modules.clear()
            self.diag_owner = None

    def release(self):
        with _INSTALL_LOCK, self.lock:
            self.users -= 1
            self._detach_if_idle()


def _tensor_byte_interval(t):
    lo = hi = 0
    for stride, size in zip(t.stride(), t.shape):
        if size > 1:
            delta = (size - 1) * stride
            if delta < 0:
                lo += delta
            else:
                hi += delta
    base = t.data_ptr()
    step = t.element_size()
    return str(t.device), base + lo * step, base + (hi + 1) * step


def _weight_intervals(weights):
    raw = sorted(_tensor_byte_interval(t) for t in weights
                 if t.layout == torch.strided and t.numel() and not t.is_meta and not t._is_zerotensor())
    merged = []
    for device, start, end in raw:
        if merged and merged[-1][0] == device and start <= merged[-1][2]:
            prev_dev, prev_start, prev_end = merged[-1]
            if end > prev_end:
                merged[-1] = (prev_dev, prev_start, end)
        else:
            merged.append((device, start, end))
    return tuple(merged)


def _intervals_overlap(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        da, la, ha = a[i]
        db, lb, hb = b[j]
        if da < db or (da == db and ha <= lb):
            i += 1
        elif db < da or hb <= la:
            j += 1
        else:
            return True
    return False


def _expert_shadows(model):
    for module in model.modules():
        for name in ("_w1_bf16_shadow", "_w2_bf16_shadow"):
            shadow = getattr(module, name, None)
            if isinstance(shadow, torch.Tensor):
                yield shadow


def _model_intervals(model):
    if not issubclass(type(model), torch.nn.Module):
        return ()
    return _weight_intervals((*model.parameters(), *model.buffers(), *_expert_shadows(model)))


_MISSING_SHADOW = object()


def _shadow_meta(t):
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided or t.is_meta or t._is_zerotensor():
        return None
    return (t.data_ptr(), t.untyped_storage(), t.storage_offset(), tuple(t.shape), tuple(t.stride()))


@dataclass
class _ExpertSnapshot:
    module: torch.nn.Module
    s1: torch.Tensor | None
    s2: torch.Tensor | None
    was_valid: bool
    weight_attrs: tuple
    meta: tuple

    @classmethod
    def capture(cls, module):
        s1 = getattr(module, "_w1_bf16_shadow", None)
        s2 = getattr(module, "_w2_bf16_shadow", None)
        valid = s1 is not None and s2 is not None and getattr(module, "_bf16_shadow_valid", True)
        if valid and hasattr(module, "_get_valid_bf16_shadows"):
            a, b = module._get_valid_bf16_shadows(module.w1.device, torch.bfloat16)
            valid = a is s1 and b is s2
        attrs = tuple(getattr(w, "_gmoe_bf16_shadow", _MISSING_SHADOW) for w in (module.w1, module.w2))
        return cls(module, s1, s2, valid, attrs, (_shadow_meta(s1), _shadow_meta(s2)))

    def has_shadows(self):
        return self.s1 is not None or self.s2 is not None

    def can_refresh_inplace(self):
        m = self.module
        return all(
            isinstance(s, torch.Tensor) and s.shape == w.shape and s.device == w.device
            and s.dtype == torch.bfloat16 and s.layout == torch.strided and s.is_contiguous()
            and not s.is_meta and not s.is_inference() and not s._is_zerotensor()
            and not s.is_neg() and not s.is_conj()
            for s, w in ((self.s1, m.w1), (self.s2, m.w2))
        )

    def restore_storage(self):
        for s, meta in ((self.s1, self.meta[0]), (self.s2, self.meta[1])):
            if s is not None and meta is not None:
                ptr, storage, offset, shape, stride = meta
                if (s.data_ptr() != ptr or s.storage_offset() != offset
                        or tuple(s.shape) != shape or tuple(s.stride()) != stride):
                    s.set_(storage, offset, shape, stride)

    def storage_matches(self):
        m = self.module
        return (
            m._w1_bf16_shadow is self.s1
            and m._w2_bf16_shadow is self.s2
            and self.meta[0] is not None
            and self.meta[1] is not None
            and m._w1_bf16_shadow.data_ptr() == self.meta[0][0]
            and m._w2_bf16_shadow.data_ptr() == self.meta[1][0]
            and m._w1_bf16_shadow.storage_offset() == self.meta[0][2]
            and m._w2_bf16_shadow.storage_offset() == self.meta[1][2]
            and tuple(m._w1_bf16_shadow.shape) == self.meta[0][3]
            and tuple(m._w2_bf16_shadow.shape) == self.meta[1][3]
            and tuple(m._w1_bf16_shadow.stride()) == self.meta[0][4]
            and tuple(m._w2_bf16_shadow.stride()) == self.meta[1][4]
        )

    def restore(self, failed):
        m = self.module
        m._w1_bf16_shadow, m._w2_bf16_shadow = self.s1, self.s2
        for weight, attr in zip((m.w1, m.w2), self.weight_attrs, strict=True):
            if attr is _MISSING_SHADOW:
                vars(weight).pop("_gmoe_bf16_shadow", None)
            else:
                weight._gmoe_bf16_shadow = attr
        if self.was_valid and not any(id(t) in failed for t in (m.w1, m.w2, self.s1, self.s2)):
            m.mark_bf16_shadows_valid()
        else:
            m.invalidate_bf16_shadows()


def _validate_swap_destinations(model):
    # Include nonpersistent buffers and repeated registrations. Detached state_dict
    # entries alone cannot tell us whether the registered tensors are leaves.
    intervals = []
    seen = set()
    for tensors in (model.named_parameters(remove_duplicate=False),
                    model.named_buffers(remove_duplicate=False)):
        for name, dst in tensors:
            if id(dst) in seen:
                continue
            seen.add(id(dst))
            if (dst.layout != torch.strided or dst.is_meta or not dst.is_leaf or dst.is_inference()
                    or dst._is_zerotensor() or dst.is_neg() or dst.is_conj()):
                raise RuntimeError(f"destination {name} is not writable for in-place swap")
            if not dst.numel():
                continue
            span = 1
            for stride, size in sorted((s, n) for s, n in zip(dst.stride(), dst.shape) if n > 1):
                if stride < span:
                    raise RuntimeError(f"destination {name} has internally overlapping or invalid strides")
                span += (size - 1) * stride
            # Absolute half-open byte intervals also catch distinct storage wrappers.
            start = dst.data_ptr()
            intervals.append((str(dst.device), start, start + span * dst.element_size()))
    intervals.sort()
    for (device, _, end), (other, start, _) in zip(intervals, intervals[1:]):
        if device == other and start < end:
            raise RuntimeError("destination parameters share overlapping storage; cannot swap weights in place")
    return tuple(intervals)


def _swap_pairs(model, state_dict):
    if not isinstance(state_dict, Mapping):
        raise TypeError("swap_weights_inplace requires a state dict mapping")
    expected = dict(model.named_parameters(remove_duplicate=False))
    expected.update(model.named_buffers(remove_duplicate=False))
    if state_dict.keys() != expected.keys():
        # A caller iterating named_parameters/buffers sees only the first name of each tie.
        expected = dict(model.named_parameters())
        expected.update(model.named_buffers())
        if state_dict.keys() != expected.keys():
            raise ValueError("swap_weights_inplace keys differ from named parameters and buffers")
    pairs = {}
    for name, dst in expected.items():
        src = state_dict[name]
        if (not isinstance(src, torch.Tensor) or src.layout != torch.strided or src.is_meta
                or src._is_zerotensor() or src.is_inference() or src.is_quantized):
            raise ValueError(f"{name} must be a materialized non-inference tensor")
        if (src.shape != dst.shape or src.is_floating_point() != dst.is_floating_point()
                or (not src.is_floating_point() and src.dtype != dst.dtype)):
            raise ValueError(f"{name} incompatible shape or dtype family")
        if src.is_floating_point() or src.is_complex():
            if not src.isfinite().all() or (src.dtype != dst.dtype and not src.to(dst.dtype).isfinite().all()):
                raise ValueError(f"nonfinite checkpoint weight at {name}")
        if id(dst) in pairs and not torch.equal(src, pairs[id(dst)][1]):
            raise ValueError(f"conflicting values for tied weight {name}")
        pairs[id(dst)] = dst, src
    return list(pairs.values())


def _validate_strict_options(strict_graphs, share_video_stem, strict_sides):
    if type(strict_graphs) is not bool or type(share_video_stem) is not bool:
        raise TypeError("strict_graphs and share_video_stem must be bool")
    if (type(strict_sides) is not tuple or any(type(s) is not int or s not in _STRICT_SIDES for s in strict_sides)
            or len(set(strict_sides)) != len(strict_sides)):
        raise ValueError("strict_sides must be a tuple of distinct supported square sides")


def _graph_budget(limit, strict, max_graphs):
    if limit is not _AUTO_VRAM:
        return limit
    if strict:
        return 144.0 if max_graphs > _GRAPH_CAP else 80.0
    return 48.0


class _RGBWindows:
    def __init__(self, model, mode="bf16_exact", *, max_graphs=_GRAPH_CAP, max_graph_vram_gib=_AUTO_VRAM,
                 max_graph_batch=2, allow_cuda_graphs="auto", window=24,
                 strict_graphs: bool = False, share_video_stem: bool = False, strict_sides=()):
        _validate_strict_options(strict_graphs, share_video_stem, strict_sides)
        self.strict_graphs = strict_graphs and mode == "bf16_exact"
        self.share_video_stem = share_video_stem and mode == "bf16_exact"
        self.strict_sides = strict_sides
        self.admission_frozen = False
        self.generation = 0
        self.by_shape = {}
        self.miss_batches = {}
        self.graph_ledger = {}
        self.pool_bytes = 0
        if type(max_graph_batch) is not int or max_graph_batch < 0:
            raise ValueError("max_graph_batch must be a nonnegative int")
        self.max_graph_batch = max_graph_batch
        self.vram_cap_tripped = False
        self.peak_graph_bytes = 0
        self.max_captured_batch = 0
        self.graph_device = None
        self.extensions = ExitStack()
        self.g1 = None
        self.enable_triton_objbank = False
        self.enable_objbank_suffix = False
        self.mode = mode
        self.stages = _MODES[mode].copy()
        self.max_graphs = max_graphs
        self.max_graph_vram_gib = _graph_budget(max_graph_vram_gib, self.strict_graphs, max_graphs)
        self.allow_cuda_graphs = allow_cuda_graphs
        self.window = window
        self.graph_bytes = self.graph_live_bytes = 0
        self.eager_filters = {}
        # Approximate G29 spectra are stream-local and stay on their existing path.
        self.spatial_filters = {} if "fft" not in self.stages else None
        self.eager_signature = None
        self.capturing = False
        self.graphs = {}
        self.capture_stream = self.graph_pool = None
        self.graph_signature = None
        self.by_resolution = defaultdict(lambda: dict.fromkeys(_RESOLUTION_COUNTERS, 0))
        self.counters = defaultdict(int, objbank_suffix_calls=0, captures=0, replays=0, graph_hits=0, graph_cap_hits=0,
                                    eager_fallback_calls=0, prefix_skips=0, graph_invalidations=0,
                                    batch_cap_skips=0, graph_oom_fallbacks=0, graph_pressure_evictions=0)
        if self.share_video_stem:
            self.counters.update(stem_row_assembly_reuses=0, stem_rows=0, stem_misses=0,
                                 direct_graph_stages=0, direct_graph_stage_fallbacks=0, direct_graph_bytes=0)
        self.model = model
        self.stem = model.stem
        self.views = []
        self.slots = []
        self.signature = self.weights = None
        self._swap_intervals = ()
        self.belady_caches = weakref.WeakSet()
        with _INSTALL_LOCK:
            # A swap releases the registry lock before any device work.
            if _swapping_model_locked(model):
                raise RuntimeError("another live G63A state is swapping shared weight storage")
            _LIVE_STATES.add(self)
            self._lifetime = _MODEL_LIFETIMES.get(id(model))
            if self._lifetime is None:
                self._lifetime = _MODEL_LIFETIMES[id(model)] = _ModelLifetime(model)
        self.lock = self._lifetime.lock
        self._dispatch_lock = self._lifetime.dispatch_lock
        self._inflight_calls = 0
        self._cleanup_pending = False
        self._restored = False
        self.refs = 0
        self.padded_frames = 0
        self.reused_frames = self.encoded_frames = self.layout_calls = self.visibility_calls = 0

    @property
    def _corrupt_weights(self):
        return self._lifetime._corrupt.corrupt

    def clear(self):
        self.views.clear()
        self.signature = self.weights = None

    def swap_weights_inplace(self, state_dict):
        """Replace weights between videos while retaining captured graph addresses.

        PR-2K runners own their ev._VideoRGBStemCache objects. Use fresh runners
        after a swap, as run_g63a_eval_vos_streaming.py --g63a-ckpt-list does.
        Active video calls exclude swaps even across disjoint models. Only
        after validation do we invalidate all registered Belady caches, since
        an encoder can delegate to another model or change storage ownership.
        """
        # Never wait for a dispatch that may itself be entering a lease API.
        if not self._dispatch_lock.acquire(blocking=False):
            raise RuntimeError("swap during active dispatch")
        try:
            # swap_guard sits outside stack so self.lock releases before clear_swap takes _INSTALL_LOCK.
            with ExitStack() as swap_guard, ExitStack() as stack, torch.inference_mode(False), torch.no_grad():
                with _INSTALL_LOCK:
                    stack.enter_context(self.lock)
                    intervals = self._reserve_swap(swap_guard)
                pairs, refresh = self._prepare_swap_locked(state_dict, intervals)
                # Keep the reservation, but release self.lock to preserve registry-first lock order.
                stack.close()
                with _INSTALL_LOCK:
                    stack.enter_context(self.lock)
                    if self._restored:
                        raise RuntimeError("cannot swap weights on a retired state")
                    self.belady_caches = weakref.WeakSet(_BELADY_CACHES)
                self._swap_locked(pairs, refresh)
        finally:
            self._dispatch_lock.release()

    def _reserve_swap(self, swap_guard=None):
        if self._restored:
            raise RuntimeError("cannot swap weights on a retired state")
        if self._swap_intervals:
            raise RuntimeError("weight swap already in progress")
        if _ACTIVE_DISPATCH_CALLS:
            raise RuntimeError("cannot swap during active video evaluation")
        if self._inflight_calls or self._lifetime.inflight or self.capturing:
            raise RuntimeError("cannot swap with active inflight calls")
        model = self.model
        if model.training or not _safe_root_hooks(model) or _has_hooks(model, children_only=True, check_training=True):
            raise RuntimeError("swap requires eval mode without user hooks")
        intervals = _validate_swap_destinations(model)
        shadows = _weight_intervals(_expert_shadows(model))
        if _intervals_overlap(intervals, shadows):
            raise RuntimeError("expert shadows overlap weight storage")
        intervals = tuple(sorted((*intervals, *shadows)))
        # Scopes can outlive their lease and its entry in _LIVE_STATES.
        for dispatcher in _VIDEO_DISPATCHERS.values():
            for _, reg_state, _, reg_span in dispatcher.registrations.values():
                if reg_state is not None and (reg_state.model is model or _intervals_overlap(intervals, reg_span)
                                              or _intervals_overlap(intervals, _model_intervals(reg_state.model))):
                    raise RuntimeError("cannot swap during active video evaluation")
        for other in _LIVE_STATES:
            if other is not self and _intervals_overlap(intervals, other._swap_intervals or _model_intervals(other.model)):
                raise RuntimeError("another live G63A state shares weight storage")

        def clear_swap():
            with _INSTALL_LOCK:
                self._swap_intervals = ()

        if swap_guard is not None:
            swap_guard.callback(clear_swap)
        self._swap_intervals = intervals
        return intervals

    def _prepare_swap_locked(self, state_dict, intervals):
        # Validate all weights and captured refresh buffers before the first write.
        model = self.model
        if self.graphs and self.graph_signature != self._signature(self.graph_device):
            raise RuntimeError("captured model signature changed before swap")
        pairs = _swap_pairs(model, state_dict)
        sources = _weight_intervals(state_dict.values())
        if _intervals_overlap(intervals, sources):
            raise ValueError("source aliases destination weight storage")
        plans = [graph.refresh for graph in self.graphs.values()]
        buffers = {(dst.device, dst.data_ptr()): dst for dst, _ in pairs if dst.numel()}
        plan_dests = []
        for plan in plans:
            for tree in plan.destinations():
                for dst in _leaves(tree):
                    if dst.numel():
                        plan_dests.append(dst)
                    buffers.setdefault((dst.device, dst.data_ptr()), dst)
        if plan_dests and _intervals_overlap(_weight_intervals(plan_dests), _weight_intervals(_expert_shadows(model))):
            raise RuntimeError("captured refresh buffer overlaps expert shadow storage")
        # PR-2K's CUDA loader materializes RoutedExperts shadows as plain
        # attributes. Captured expert kernels can read these addresses directly.
        experts = [_ExpertSnapshot.capture(m) for m in model.modules()
                   if callable(getattr(m, "refresh_bf16_shadows_from_weights", None))]
        refresh_experts = set()
        for expert in experts:
            if plans and expert.has_shadows():
                if not expert.can_refresh_inplace():
                    raise RuntimeError("captured expert shadow storage cannot be refreshed in place")
                refresh_experts.add(id(expert))
            elif expert.was_valid:
                refresh_experts.add(id(expert))
        if refresh_experts:
            shadow_intervals = sorted(
                _tensor_byte_interval(dst)
                for expert in experts if id(expert) in refresh_experts
                for dst in (expert.s1, expert.s2)
                if isinstance(dst, torch.Tensor) and dst.numel()
            )
            for (device, _, end), (other, start, _) in zip(shadow_intervals, shadow_intervals[1:]):
                if device == other and start < end:
                    raise RuntimeError("expert shadows share overlapping storage; cannot refresh in place")
        for expert in experts:
            # Share the transaction's backups and restore each address once.
            for dst in (expert.s1, expert.s2):
                if isinstance(dst, torch.Tensor) and dst.numel():
                    buffers.setdefault((dst.device, dst.data_ptr()), dst)

        if _intervals_overlap(_weight_intervals(buffers.values()), sources):
            raise ValueError("source aliases captured buffer storage")
        return pairs, (plans, buffers, experts, refresh_experts)

    def _swap_locked(self, pairs, refresh):
        plans, buffers, experts, refresh_experts = refresh
        devices = {dst.device for dst, _ in pairs if dst.is_cuda}
        if self.graph_device is not None:
            devices.add(self.graph_device)

        def synchronize():
            for device in devices:
                torch.cuda.synchronize(device)
            if self.capture_stream is not None:
                self.capture_stream.synchronize()

        def stream():
            return torch.cuda.stream(self.capture_stream) if self.capture_stream is not None else nullcontext()

        synchronize()
        with stream():
            backups = [(dst, dst.clone()) for dst in buffers.values()]
        flag = self._lifetime._corrupt
        was_corrupt = flag.corrupt
        # Write-ahead quarantine before the first mutation: any interrupt or
        # incomplete rollback stays fail-closed until a verified commit/restore.
        flag.corrupt = True
        self.generation += 1  # Invalidate call-local staging even on rollback.
        try:
            with stream():
                for dst, src in pairs:
                    dst.copy_(src, non_blocking=dst.is_cuda)
                for expert in experts:
                    if id(expert) in refresh_experts:
                        expert.module.refresh_bf16_shadows_from_weights()
                    else:
                        expert.module.invalidate_bf16_shadows()
                if plans:
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False,
                                        enabled=self.capture_stream is not None):
                        _refresh_graphs(plans)
                    for expert in experts:
                        if id(expert) in refresh_experts and not expert.storage_matches():
                            raise RuntimeError("captured expert shadow storage changed during swap")
                synchronize()
            self._clear_weight_caches()
        except BaseException as failure:
            rollback_error = None
            rollback_ok = False
            failed = set()
            try:
                with stream():
                    for expert in experts:
                        try:
                            expert.restore_storage()
                        except Exception as exc:
                            for s in (expert.s1, expert.s2):
                                if s is not None:
                                    failed.add(id(s))
                            if rollback_error is None:
                                rollback_error = exc
                with stream(), torch.inference_mode():
                    pending = list(reversed(backups))
                    for attempt in range(2):
                        next_pending = []
                        for dst, old in pending:
                            try:
                                torch.ops.aten.copy_.default(dst, old)
                            except Exception as exc:
                                next_pending.append((dst, old, exc))
                        if not next_pending:
                            break
                        pending = [(dst, old) for dst, old, _ in next_pending]
                        if attempt == 1:
                            for dst, _, exc in next_pending:
                                failed.add(id(dst))
                                if rollback_error is None:
                                    rollback_error = exc
                    for expert in experts:
                        try:
                            expert.restore(failed)
                        except Exception as exc:
                            if rollback_error is None:
                                rollback_error = exc
                if plans:
                    for expert in experts:
                        if id(expert) in refresh_experts and not expert.storage_matches():
                            if rollback_error is None:
                                rollback_error = RuntimeError("captured expert shadow storage relocated during rollback")
                            expert.module.invalidate_bf16_shadows()
                rollback_ok = rollback_error is None
            finally:
                sync_ok = False
                try:
                    synchronize()
                    sync_ok = True
                finally:
                    if rollback_ok and sync_ok and not was_corrupt:
                        # Rollback advances version counters. Snapshot the caller's stream.
                        try:
                            if self.capture_stream is not None:
                                self.graph_signature = self._signature(self.graph_device)
                        except BaseException:
                            self._drop_graphs_after_corrupt_rollback()
                            raise
                        else:
                            flag.corrupt = False
                    else:
                        self._drop_graphs_after_corrupt_rollback()
            if rollback_error is not None:
                raise failure from rollback_error
            raise
        else:
            flag.corrupt = False

    def _drop_graphs_after_corrupt_rollback(self):
        if self.graphs or self.capture_stream is not None:
            self.counters["graph_invalidations"] += 1
        with self.lock:
            graphs, self.graphs = self.graphs, {}
            self.graph_ledger.clear()
            self.pool_bytes = 0
            self.graph_signature = None
            self.capture_stream = self.graph_pool = self.graph_device = None
            self.graph_live_bytes = self.graph_bytes = self.max_captured_batch = 0
        graphs.clear()
        try:
            self._clear_weight_caches()
        except BaseException:
            pass
        with self.lock:
            if not self._restored:
                self._lifetime.clear_diagnostics()

    def _clear_weight_caches(self):
        self.clear()
        for cache in self.belady_caches:
            _BeladyStem.clear(cache)
        self.eager_filters.clear()
        self.eager_signature = None
        if self.spatial_filters is not None:
            self.spatial_filters.clear()
        for module in self.model.modules():
            if hasattr(module, "_eval_filter_cache"):
                module._eval_filter_cache.clear()
        self._drain_g29()
        if self.capture_stream is not None:
            self.graph_signature = self._signature(self.graph_device)

    def eligible(self):
        from second_opt.vos.attention_3d import FlashAttention3D
        from second_opt.vos.hyena_nd import HyenaND3D
        blocks = self.model.blocks
        if self.model.config.d_model != 2048 or "".join(b.kind for b in blocks) != "HHAAHHAA":
            return False
        for block in blocks:
            mx = block.mixer
            if block.causal_temporal or getattr(mx, "causal_temporal", False):
                return False
            if block.kind == "H":
                if type(mx) is not HyenaND3D or not mx._eval_filter_cache_enabled or mx.film_mode != "none":
                    return False
            elif (type(mx) is not FlashAttention3D or not mx.asym_kv_pool or mx.asym_kv_stride != 2
                  or mx.asym_kv_topk_k or mx.is_causal or mx.enable_gqa or mx.head_dim != 128
                  or (mx.use_fp8_sdpa and bool(getattr(mx, "_frozen_teacher_fp8_eval", False)))
                  or getattr(mx, "_sdpa_override", None) is not None
                  or "_run_sdpa" in vars(mx) or "_run_norm1_qkv_pending" in vars(block)
                  or any(type(lin) is not torch.nn.Linear or lin.bias is not None
                         for lin in (mx.wq, mx.wk, mx.wv))):
                return False
        return True

    def _drain_g29(self):
        if "fft" in self.stages and _providers.cache_info().currsize:
            g29 = _providers().g29
            with g29._LOCK:
                g29._drain_dead_eval_kf_locked()

    def _retire_stale_inputs(self):
        # Every graph shares a pool. Drain before releasing any captured storage.
        with self.lock:
            self.counters["graph_invalidations"] += 1
        self._reset_graphs()

    def _reset_graphs(self):
        if (self.graphs or self.capture_stream is not None) and self.graph_device is not None:
            torch.cuda.synchronize(self.graph_device)
        with self.lock:
            graphs, self.graphs = self.graphs, {}
            self.graph_ledger.clear()
            self.pool_bytes = 0
            self.graph_signature = None
            self.capture_stream = self.graph_pool = self.graph_device = None
            self.graph_live_bytes = self.graph_bytes = self.max_captured_batch = 0
        graphs.clear()
        self.eager_filters.clear()
        if self.spatial_filters is not None:
            self.spatial_filters.clear()
        self.eager_signature = None
        # Retirement scheduled its own cleanup before releasing the
        # entry wrappers. Never schedule another one after teardown.
        with self.lock:
            if not self._restored:
                self._lifetime.clear_diagnostics()
        # Dropping the private filter caches queues dead kf IDs in G29.
        # Drain them now, preserving entries owned by other models.
        self._drain_g29()

    def _evict_for_vram(self, *, counter_key: str, preserve_eager_sig: bool = False):
        """Must be called outside any active except block so failed frames are freed."""
        saved_sig = self.eager_signature if preserve_eager_sig else None
        self.clear()
        self._reset_graphs()
        gc.collect()
        self._drain_g29()
        torch.cuda.empty_cache()
        if preserve_eager_sig:
            self.eager_signature = saved_sig
        with self.lock:
            self.vram_cap_tripped = True
            self.counters[counter_key] += 1

    def _trace(self, shape, **events):
        if shape is not None:
            with self.lock:
                row = self.by_shape.setdefault(shape, {})
                for key, value in events.items():
                    row[key] = row.get(key, 0) + value

    def _strict_refusal(self, inputs):
        """Cold admission only. A speculative estimate never evicts a live plan."""
        rgb = inputs["rgb"]
        b, t, side = rgb.size(0), rgb.size(1), rgb.size(-1)
        if self.allow_cuda_graphs is False:
            return "disabled"
        if self.counters["graph_invalidations"]:
            return "invalidated"
        if self.vram_cap_tripped:
            return "pressure_latch"
        if b > self.max_graph_batch:
            self.counters["batch_cap_skips"] += 1
            return "batch_cap"
        if t != self.window:
            self.counters["prefix_skips"] += int(t < self.window)
            return "prefix" if t < self.window else "window"
        if self.admission_frozen:
            return "frozen"
        if self.strict_sides and side not in self.strict_sides:
            return "unconfigured_side"
        # Give the first layout of each B1/B2 geometry priority across both
        # scales before consuming the remaining slots with larger B or variants.
        covered = {(v["side"], v["batch"]) for v in self.graph_ledger.values()}
        primary = [(s, batch) for batch in range(1, min(2, self.max_graph_batch) + 1)
                   for s in self.strict_sides if (s, batch) not in covered]
        reserve = [] if (side, b) in primary else primary
        if len(self.graphs) + len(reserve) >= self.max_graphs:
            self.counters["graph_cap_hits"] += 1
            return "graph_cap" if len(self.graphs) >= self.max_graphs else "reserved_slots"

        # One serialized pool grows with the largest workload. Static buffers
        # live alongside it for every layout. Scale *both* axes on a transition.
        area = b * side**2
        target = [area, *(s*s*batch for s, batch in reserve)]
        largest = max((v["batch"] * v["side"]**2 for v in self.graph_ledger.values()), default=0)
        payload = sum(t.nbytes for t in inputs.values())
        static = math.ceil(1.25 * payload * sum(target) / area)
        growth = (math.ceil(self.pool_bytes * max(0, max(target) - largest) / largest)
                  if largest else max(target) * payload // area)
        needed = static + growth
        if self.max_graph_vram_gib is not None and self.graph_bytes + needed >= self.max_graph_vram_gib * 2**30:
            self.counters["graph_cap_hits"] += 1
            return "vram_budget"
        if rgb.is_cuda:
            free = torch.cuda.mem_get_info(rgb.device)[0]
            # Keep private-pool idle out of default allocator headroom.
            available = free + max(0, torch.cuda.memory_reserved(rgb.device)
                                   - torch.cuda.memory_allocated(rgb.device) - self.pool_bytes)
            if available < needed + max(2**30, 2 * payload):
                return "device_headroom"
        return None

    def _can_capture(self, inputs, *, update=False):
        """Called only on misses. A full cache remains replayable until close."""
        if self.strict_graphs:
            with self.lock:
                return self._strict_refusal(inputs) is None
        if (self.admission_frozen or self.allow_cuda_graphs is False
                or self.counters["graph_invalidations"] or self.vram_cap_tripped):
            return False
        if self.max_graph_batch == 0 or inputs["rgb"].size(0) > self.max_graph_batch:
            with self.lock:
                self.counters["batch_cap_skips"] += 1
            return False
        # A batched initialization graph can occupy nearly the entire
        # pool. Reserve capped auto capture for the recurring carry shape.
        if (self.allow_cuda_graphs == "auto" and self.max_graph_vram_gib is not None
                and self.enable_triton_objbank and update and inputs["rgb"].size(0) > 1
                and "bank.global_frame_step" not in inputs):
            with self.lock:
                self.counters["objbank_init_skips"] += 1
            return False
        if len(self.graphs) >= self.max_graphs:
            with self.lock:
                self.counters["graph_cap_hits"] += 1
            return False
        if self.max_graph_vram_gib is not None:
            cur = self.graph_bytes
            in_bytes = sum(t.nbytes for t in inputs.values())
            b = inputs["rgb"].size(0)
            if self.graphs and self.max_captured_batch > 0:
                if b <= self.max_captured_batch:
                    est_next = int(in_bytes * 1.25)
                else:
                    est_next = max(in_bytes, int(cur * b / self.max_captured_batch) - cur)
            else:
                est_next = in_bytes
            if cur + est_next >= self.max_graph_vram_gib * 2**30:
                with self.lock:
                    self.counters["graph_cap_hits"] += 1
                return False
        if self.allow_cuda_graphs == "auto" and inputs["rgb"].size(1) < self.window:
            with self.lock:
                self.counters["prefix_skips"] += 1
            return False
        return True

    def run_model(self, frames, prompt, counts, **kw):
        if self.g1 is not None and self.g1._g1_available(self.model):
            counts["g1_streaming"] += 1
            return self.g1._g1_corrgdn2_forward(self.model, frames, prompt,
                                               _objbank_suffix=self.enable_objbank_suffix, _counts=counts, **kw)
        return type(self.model).forward(self.model, frames, prompt, **kw)

    def _record(self, frames, **counts):
        h, w = frames.size(-2), frames.size(-1)
        with self.lock:
            row = self.by_resolution[str(w) if h == w else f"{h}x{w}"]
            for key, value in counts.items():
                self.counters[key] += value
                if key in row:
                    row[key] += value

    def _prepare_eager(self, frames):
        self._record(frames, eager_fallback_calls=1)
        size = frames.size(-1)
        if frames.size(0) > self.max_graph_batch and self.graphs and frames.is_cuda:
            free_b = torch.cuda.mem_get_info(frames.device)[0]
            graph_idle = 0
            if self.graph_pool is not None:
                segs = torch.cuda.memory_snapshot(mempool_id=self.graph_pool, include_traces=False)
                graph_idle = sum(s["total_size"] - s["allocated_size"] for s in segs)
            default_idle = max(
                0,
                torch.cuda.memory_reserved(frames.device) - torch.cuda.memory_allocated(frames.device) - graph_idle,
            )
            eager_avail = free_b + default_idle
            if self.strict_graphs:
                # The legacy peak estimate can exceed total device capacity.
                # Only preempt when even a single BF16 token grid cannot fit.
                # _run_eager still handles real allocation failures and retries.
                need_b = frames.size(0) * frames.size(1) * (size // 16)**2 * 2048 * 2
            else:
                need_b = max(48 * 2**30, int(frames.size(0) * 28 * 2**30 * (frames.size(1) / 24.0) * (size / 1024.0) ** 2))
            if eager_avail < need_b:
                self._evict_for_vram(counter_key="graph_pressure_evictions", preserve_eager_sig=True)

    def _eager(self, frames, prompt, kw):
        with self._lifetime.call(self), self._dispatch_lock:
            return self._run_eager(frames, prompt, kw)

    def _run_eager(self, frames, prompt, kw):
        size = frames.size(-1)
        if not self._restored:
            self._prepare_eager(frames)

        def _run_once():
            # Keep only the latest temporal length per resolution. G28c spectra
            # reference their filter keys, so discard both together on a T change.
            with self.lock:
                cache = None if self._restored else self.eager_filters.setdefault(size, {})
                spatial = self.spatial_filters
            if cache is None:
                return type(self.model).forward(self.model, frames, prompt, **kw)
            if cache.get("length") != frames.size(1):
                cache.clear()
                cache["length"] = frames.size(1)
            # Cached spatial filters retain this counter object across calls.
            calls = cache.setdefault("calls", defaultdict(int))
            calls.clear()
            try:
                with _engines(self.model, size, self.stages, [], calls, eager_cache=cache,
                              spatial=spatial):
                    return self.run_model(frames, prompt, calls, **kw)
            finally:
                self._record(frames, **calls)

        oom = False
        try:
            return _run_once()
        except torch.cuda.OutOfMemoryError:
            if not (self.graphs or self.views):
                raise
            oom = True
        if oom:
            # Outside except so CPython drops the failed traceback and activations before gc/retry.
            if not self._restored:
                self._evict_for_vram(counter_key="graph_oom_fallbacks", preserve_eager_sig=True)
            return _run_once()

    def _capture(self, inputs, call, attached, signature):
        oom = False
        plan = None
        before = 0
        try:
            if self.capture_stream is None:
                self.graph_device = inputs["rgb"].device
                self.capture_stream = torch.cuda.Stream(device=self.graph_device)
                self.graph_signature = signature
                self.graph_pool = torch.cuda.graph_pool_handle()
            before = torch.cuda.memory_allocated(self.graph_device)
            plan = _Replay(self, inputs, call, attached)
        except torch.cuda.OutOfMemoryError:
            self.capturing = False
            oom = True
        if oom:
            # Outside except so _Replay's failed frame and pool refs are released before gc/empty_cache.
            del plan
            self._evict_for_vram(counter_key="graph_oom_fallbacks")
            return None
        # Static inputs and pinned filters live outside the shared pool.
        # Count their live storage plus reserved (including idle) pool space.
        live_delta = max(0, torch.cuda.memory_allocated(self.graph_device) - before)
        new_live = self.graph_live_bytes + live_delta
        segments = torch.cuda.memory_snapshot(mempool_id=self.graph_pool, include_traces=False)
        pool_total = sum(s["total_size"] for s in segments)
        idle = sum(s["total_size"] - s["allocated_size"] for s in segments)
        new_total = max(new_live + idle, pool_total)
        if self.strict_graphs:
            # Floor the measured delta with retained storage outside the pool.
            # Warmup may have freed unrelated allocations during capture.
            storage = {}
            for resident in (*self.graphs.values(), plan):
                for tensor in _leaves((resident.inputs, resident.outputs, resident.pins,
                                       list(resident.refresh.destinations()))):
                    buf = tensor.untyped_storage()
                    ptr = buf.data_ptr()
                    if not any(s["address"] <= ptr < s["address"] + s["total_size"] for s in segments):
                        storage[ptr] = buf.nbytes()
            new_total = max(new_total, pool_total + sum(storage.values()))
        with self.lock:
            self.peak_graph_bytes = max(self.peak_graph_bytes, new_total)
        if self.max_graph_vram_gib is not None and new_total > self.max_graph_vram_gib * 2**30:
            del plan
            self._evict_for_vram(counter_key="graph_cap_hits")
            return None
        with self.lock:
            if self.strict_graphs:
                rgb = inputs["rgb"]
                self.graph_ledger[id(plan)] = dict(side=rgb.size(-1), batch=rgb.size(0), length=rgb.size(1),
                                                   input_bytes=sum(t.nbytes for t in inputs.values()),
                                                   pool_bytes=pool_total, increment_bytes=new_total - self.graph_bytes)
                self.pool_bytes = pool_total
            self.graph_live_bytes = new_live
            self.graph_bytes = new_total
            self.max_captured_batch = max(self.max_captured_batch, inputs["rgb"].size(0))
        self._record(inputs["rgb"], captures=1)
        return plan

    def _signature(self, device):
        tensors = (*self.model.parameters(), *self.model.buffers())
        if any(t.is_inference() or t.device != device for t in tensors):
            return None
        shadows = tuple(
            (id(s), s.data_ptr(), str(s.device), s.dtype, s.shape, s.stride())
            if isinstance(s, torch.Tensor) else (type(s), id(s))
            for m in self.model.modules() if callable(getattr(m, "refresh_bf16_shadows_from_weights", None))
            for s in (getattr(m, "_w1_bf16_shadow", None), getattr(m, "_w2_bf16_shadow", None))
        )
        return (tuple((id(t), t.data_ptr(), t._version, t.dtype, t.shape, t.stride()) for t in tensors),
                shadows,
                tuple(_spatial_config(b.mixer) for b in self.model.blocks if b.kind == "H"),
                tuple((b.mixer.asym_kv_min_hw, bool(getattr(b.mixer, "_frozen_teacher_fp8_eval", False)))
                      for b in self.model.blocks if b.kind == "A"),
                torch.cuda.current_stream(device).cuda_stream, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.deterministic, torch.get_float32_matmul_precision())

    def _strict_target(self, frames, n, cached):
        from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

        return (self.strict_graphs and type(n) is int and n == 1 and 2 <= self.window <= 24
                and (frames.size(-1) != 640 or self.model.config.patch_size == 16)
                and isinstance(cached, Mapping) and all(k in cached for k in _TRIPLET)
                and all(isinstance(v, torch.Tensor) and v.device == frames.device
                        and v.shape[:2] == frames.shape[:2] for k, v in cached.items() if k in _TRIPLET)
                and _stateless(self.model) and not getattr(getattr(self.model, "alf", None), "active", False)
                and g71c._query_suffix_eligible(self.model, t_frames=frames.size(1), n_query=1))

    def patch_model(self):
        from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

        model = self.model
        native = type(model).forward

        allowed = {"query_only_last_n", "cached_rgb_stem", "return_aux", "return_occ_diag"}
        if self.enable_triton_objbank:
            allowed.update(("objbank_state", "update_objbank_state", "objbank_update_last_n"))

        fallback_native = object()
        fallback_eager = object()

        def evaluate(mod, frames_rgb, prompt_mask, kw):
            if self._lifetime._corrupt.corrupt:
                raise RuntimeError("G63A weights are corrupted after an incomplete swap rollback")
            # PR-2K omits the suffix keyword when the entire window is requested.
            n = kw.get("query_only_last_n", frames_rgb.size(1) if frames_rgb.ndim == 5 else None)
            shape = ticket = None
            if (self.strict_graphs or self.share_video_stem) and frames_rgb.ndim == 5:
                b, t, _, _, side = frames_rgb.shape
                shape = f"{side}/{b}/{t}/{n if type(n) is int else 'invalid'}"
                local = self._lifetime.local
                self._trace(shape, requests=1, rows=b, prefix=int(t < self.window),
                            over_batch=int(b > self.max_graph_batch),
                            attached=int(kw.get("cached_rgb_stem") is not None),
                            diagnostic=int(bool(kw.get("return_occ_diag"))),
                            **{"view_" + getattr(local, "view", "unknown"): 1})
                if getattr(local, "borrowing", False):
                    ticket = getattr(local, "ticket", None)
                    if (ticket is None or ticket.owner is not self or ticket.slot is not local.diagnostics
                            or ticket.rgb is not frames_rgb
                            or ticket.prompt is not prompt_mask or ticket.payload is not kw.get("cached_rgb_stem")):
                        self._trace(shape, native=1, native_reentry=1)
                        if ticket is not None and ticket.payload is kw.get("cached_rgb_stem"):
                            kw["cached_rgb_stem"] = {k: v.clone() for k, v in ticket.payload.items()}
                        return native(mod, frames_rgb, prompt_mask, **kw)
                    local.ticket = None
            if (not self.refs or mod is not model or mod.training
                    or not torch.is_inference_mode_enabled() or not _cuda_eval(frames_rgb)
                    or (not self.enable_triton_objbank and not _stateless(mod))
                    or frames_rgb.dtype != torch.float32 or frames_rgb.ndim != 5
                    or frames_rgb.size(0) < 1 or not 1 <= frames_rgb.size(1) <= 24 or frames_rgb.size(2) != 3
                    or frames_rgb.size(3) != frames_rgb.size(4)
                    or (frames_rgb.size(4) not in (768, 1024, 1152) and not (
                        frames_rgb.size(4) == 640 and (not self.strict_sides or 640 in self.strict_sides)
                        and self._strict_target(frames_rgb, n, kw.get("cached_rgb_stem"))))
                    or prompt_mask.shape != (frames_rgb.size(0), 1, *frames_rgb.shape[-2:])
                    or prompt_mask.dtype != torch.float32 or prompt_mask.device != frames_rgb.device
                    or type(n) is not int or not 1 <= n <= frames_rgb.size(1)
                    or kw.get("return_aux", False) or set(kw) - allowed):
                if shape is not None:
                    if mod.training or not self.refs:
                        reason = "inactive"
                    elif not torch.is_inference_mode_enabled() or not _cuda_eval(frames_rgb):
                        reason = "execution"
                    elif type(n) is not int or not 1 <= n <= t or kw.get("return_aux") or set(kw) - allowed:
                        reason = "arguments"
                    elif frames_rgb.dtype != torch.float32 or prompt_mask.dtype != torch.float32:
                        reason = "dtype"
                    else:
                        reason = "geometry_or_policy"
                    self._trace(shape, native=1, **{"native_" + reason: 1})
                return native(mod, frames_rgb, prompt_mask, **kw)
            with torch.cuda.device(frames_rgb.device):
                with self._dispatch_lock:
                    result = dispatch(mod, frames_rgb, prompt_mask, n, kw, shape, ticket)
                    if ticket is not None and (result is fallback_eager or result is fallback_native):
                        kw["cached_rgb_stem"] = {k: v.clone() for k, v in ticket.payload.items()}
                    if result is fallback_eager:
                        self._trace(shape, eager=1)
                        return self._eager(frames_rgb, prompt_mask, kw)
                # Native child hooks can reenter lease APIs. Run them after dispatch unlocks.
                if result is fallback_native:
                    self._trace(shape, native=1)
                    return native(mod, frames_rgb, prompt_mask, **kw)
                return result

        def dispatch(mod, frames_rgb, prompt_mask, n, kw, shape, ticket):
            # Execution is serialized by _dispatch_lock. Even after _has_hooks
            # succeeds, arbitrary hooks can appear on the next child call.
            with self.lock:
                active = bool(self.refs)
            if (not active or not self.eligible()
                    or _has_hooks(mod, children_only=True, check_training=True)
                    or (self.strict_graphs and not _safe_root_hooks(mod))):
                self._trace(shape, native_arch_or_hooks=1)
                return fallback_native
            signature = self._signature(frames_rgb.device)
            if signature is None:
                self._trace(shape, native_signature=1)
                return fallback_native
            if self.capture_stream is not None and signature != self.graph_signature:
                self._trace(shape, signature_changes=1)
                # Never alternate capture pools on changing streams or
                # weights. A new lease is needed to capture again.
                with self.lock:
                    self.counters["graph_invalidations"] += 1
                self._reset_graphs()
            if self.eager_signature is not None and signature != self.eager_signature:
                # Startup filters can go stale before the first capture.
                self.eager_filters.clear()
                if self.spatial_filters is not None:
                    self.spatial_filters.clear()
                self.eager_signature = None
            inputs = dict(rgb=frames_rgb, prompt=prompt_mask)
            incoming = kw.get("objbank_state")
            meta = []
            if incoming is not None:
                for name, value in vars(incoming).items():
                    if isinstance(value, torch.Tensor):
                        inputs["bank." + name] = value
                    else:
                        meta.append((name, value))
            update = kw.get("update_objbank_state", False)
            frontier = kw.get("objbank_update_last_n")
            t = frames_rgb.size(1)
            suffix = (self.enable_objbank_suffix and self.g1 is not None and self.g1._g1_available(mod)
                      and self.g1._suffix_eligible(mod, t_frames=t, n_query=n, update_objbank_state=update,
                                                   objbank_update_last_n=frontier))
            call = _call_policy(mod, n, kw.get("return_occ_diag", False), update, frontier, meta, suffix)
            cached = kw.get("cached_rgb_stem")
            if cached is not None:
                if set(cached) - {"f4_rgb", "x_rgb", "phi_in_n", "f2_rgb"}:
                    self._trace(shape, native_payload=1)
                    return fallback_native
                if "f2_rgb" not in cached and (suffix or (_stateless(mod) and (
                        n == t or g71c._query_suffix_eligible(mod, t_frames=t, n_query=n)))):
                    # PR-2K drops this suffix feature between steps. Both
                    # forms must hit one plan. Forward the synthesized
                    # feature on overflow too, without mutating the caller.
                    s2_oom = False
                    f2 = None
                    try:
                        f2 = mod.stem.encode_s2_only(frames_rgb[:, -n:]).unflatten(
                            0, (frames_rgb.size(0), n))
                    except torch.cuda.OutOfMemoryError:
                        if not (self.graphs or self.views):
                            raise
                        s2_oom = True
                    if s2_oom:
                        self._evict_for_vram(counter_key="graph_oom_fallbacks", preserve_eager_sig=True)
                        f2 = mod.stem.encode_s2_only(frames_rgb[:, -n:]).unflatten(
                            0, (frames_rgb.size(0), n))
                    self._trace(shape, f2_syntheses=1)
                    cached = kw["cached_rgb_stem"] = dict(cached, f2_rgb=f2)
                inputs.update(cached)
                # Full-window bank decoding recomputes s2 when given only a
                # suffix. Omit that unused static input so a later cache
                # hit without step-local f2 can replay the very same plan.
                if (not suffix and mod.config.objbank_mode != "none" and n < t
                        and "f2_rgb" in cached and cached["f2_rgb"].size(1) == n):
                    del inputs["f2_rgb"]
            # Decide before running an unattached stem. Eager dispatch
            # must never allocate static inputs or encode a window twice.
            key = _graph_key(call, cached is not None, inputs)
            with self.lock:
                plan = self.graphs.get(key)
            staged = (ticket is not None and plan is ticket.plan and ticket.key == key
                      and ticket.generation == self.generation and signature == self.graph_signature
                      and all(plan.inputs.get(k) is v for k, v in cached.items()))
            if ticket is not None and not staged:
                # A concurrent retirement or a changed contract cannot borrow.
                kw["cached_rgb_stem"] = {k: v.clone() for k, v in cached.items()}
                inputs.update(kw["cached_rgb_stem"])
            reason = None
            if plan is None:
                if self.strict_graphs:
                    with self.lock:
                        reason = (self._strict_refusal(inputs) if self._strict_target(frames_rgb, n, cached)
                                  and not update and incoming is None else "non_target")
                elif not self._can_capture(inputs, update=call.update):
                    reason = "legacy_policy"
            if reason:
                self._trace(shape, **{"eager_" + reason: 1})
                inputs.clear()
                self.eager_signature = signature
                return fallback_eager
            if cached is None:
                stem_oom = False
                try:
                    inputs["s2"], inputs["s4"] = mod.stem(frames_rgb, prompt_mask)
                except torch.cuda.OutOfMemoryError:
                    if not (self.graphs or self.views):
                        raise
                    stem_oom = True
                if stem_oom:
                    self._trace(shape, eager_stem_oom=1)
                    del plan
                    inputs.clear()
                    self._evict_for_vram(counter_key="graph_oom_fallbacks", preserve_eager_sig=True)
                    self.eager_signature = signature
                    return fallback_eager
            was_hit = plan is not None
            if plan is None:
                self._trace(shape, capture_attempts=1)
                plan = self._capture(inputs, call, cached is not None, signature)
                if plan is None:
                    self._trace(shape, eager_capture_failed=1)
                    inputs.clear()
                    self.eager_signature = signature
                    return fallback_eager
                with self.lock:
                    self.graphs[key] = plan
                self._trace(shape, captures=1)
            replay_oom = False
            out = None
            try:
                if staged:
                    out = plan.replay(inputs, staged=True)
                    ticket.used = True
                    self._record(frames_rgb, direct_graph_stages=1,
                                 direct_graph_bytes=sum(v.nbytes for v in cached.values()))
                else:
                    out = plan.replay(inputs)
            except _StaleGraphInputs:
                if staged:
                    kw["cached_rgb_stem"] = {k: v.clone() for k, v in cached.items()}
                self._retire_stale_inputs()
                self.eager_signature = signature
                return fallback_eager
            except torch.cuda.OutOfMemoryError:
                if staged:
                    # The caller still borrows static inputs. Do not destroy
                    # their owner or repeat an already committed LRU transaction.
                    raise
                replay_oom = True
            if replay_oom:
                self._trace(shape, eager_replay_oom=1)
                del plan, out
                inputs.clear()
                self._evict_for_vram(counter_key="graph_oom_fallbacks", preserve_eager_sig=True)
                self.eager_signature = signature
                return fallback_eager
            # Undo capture's manual hook on the owned replay result. As in
            # native forward, only the outer module hook publishes the plural
            # key. Direct forward leaves it in this invocation's field.
            if isinstance(out, dict) and "pre_occ_logits" in out and self._lifetime.diag_modules:
                self._lifetime.local.diagnostics[self._lifetime.diag_modules[0]] = out.pop("pre_occ_logits")
            self._trace(shape, replays=1, graph_hits=int(was_hit), first_replays=int(not was_hit))
            self._record(frames_rgb, replays=1, graph_hits=int(was_hit), **plan.calls)
            return out

        self._evaluate = evaluate
        with self.lock:
            self._lifetime.bind_model(self, g71c)

    def _ready(self, frames):
        stem = self.stem
        if (self.model.training or (not self.enable_triton_objbank and not _stateless(self.model))
                or stem._channels_last_input
                or _has_hooks(stem, check_training=True)):
            return False
        params = list(stem.parameters())
        if any(p.dtype != torch.float32 or p.device != frames.device for p in params):
            return False
        # A content snapshot also catches EMA swaps through .data and
        # inference parameters without a version counter.
        signature = (frames.device, torch.cuda.current_stream(frames.device).cuda_stream,
                     torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic,
                     tuple((p.shape, p.stride()) for p in params))
        weights = torch.cat([p.flatten() for p in params]).view(torch.int32)
        if signature != self.signature or not torch.equal(self.weights, weights):
            self.clear()
            self.signature, self.weights = signature, weights
        return True

    def forward(self, frames, prompt_mask, **kwargs):
        if self._lifetime._corrupt.corrupt:
            raise RuntimeError("G63A weights are corrupted after an incomplete swap rollback")
        stem = self.stem
        native = type(stem).forward
        if (torch.compiler.is_compiling() or not self.refs or not _cuda_eval(frames)
                or torch.cuda.get_sync_debug_mode()
                or frames.dtype != torch.float32 or frames.ndim != 5 or not frames.is_contiguous()
                or frames.size(0) < 1 or not 1 <= frames.size(1) <= 24 or frames.size(2) != 3
                or frames.shape[3] != frames.shape[4] or frames.shape[4] not in (768, 1024, 1152)
                or prompt_mask.ndim != 4 or prompt_mask.shape[:2] != (frames.size(0), 1)
                or any(v is not None for v in kwargs.values())):
            return native(stem, frames, prompt_mask, **kwargs)
        with self._lifetime.call(self), self._dispatch_lock:
            if self.refs and self._ready(frames):
                return self._encode(frames, prompt_mask, kwargs)
            self.clear()
        return native(stem, frames, prompt_mask, **kwargs)

    def _encode(self, frames, prompt_mask, kwargs):
        stem = self.stem
        # These cheap samples only nominate candidates. Check every bit of
        # every matched frame before reusing any feature, including on a
        # repeated frame number, a reset, or a change of object or TTA view.
        sampled = frames[:, :, :, ::128, ::128].transpose(0, 1)
        tags = [x.tobytes() for x in sampled.contiguous().cpu().numpy()]
        b, t = frames.shape[:2]
        f2 = f4 = None
        count = 0
        pad = 0
        with self.lock:
            views = tuple(self.views)
        for view in reversed(views):
            if view.frames.shape != frames.shape:
                continue
            hits = [view.index.get(tag) for tag in tags]
            old = [j for j in hits if j is not None]
            if not old:
                continue
            matched = [i for i, j in enumerate(hits) if j is not None]
            if not torch.equal(_rows(view.frames, old).view(torch.int32),
                               _rows(frames, matched).view(torch.int32)):
                continue
            count = len(old)
            if count == t:
                f2, f4 = _rows(view.f2, old), _rows(view.f4, old)
            else:
                new = [i for i, j in enumerate(hits) if j is None]
                # On SM103 the first stem convolution changes reduction order
                # at five flattened frames. Stay in the full window's regime
                # for small misses. PR-2K's own video cache is never padded.
                missing = len(new)
                pad = max(0, min(t, (5 + b - 1) // b) - missing) if frames.is_cuda else 0
                s2, s4 = stem.encode_rgb_2d(_rows(frames, new + [new[0]] * pad))
                f2, f4 = _merge(view.f2, s2[:, :missing], hits), _merge(view.f4, s4[:, :missing], hits)
            break
        if f2 is None:
            f2, f4 = stem.encode_rgb_2d(frames)
        new_view = _View(frames, tags, f2, f4) if b <= 2 else None
        with self.lock:
            if not self._restored:
                if count:
                    self.views.remove(view)
                self.padded_frames += b * pad
                self.encoded_frames += b * (t - count)
                self.reused_frames += b * count
                if b <= 2:
                    if len(self.views) == 4:
                        self.views.pop(0)
                    self.views.append(new_view)
        return f2.flatten(0, 1), stem.add_prompt_to_f4(f4, prompt_mask, **kwargs)

    def patch_block(self, block):
        # The native depthwise + norm and pointwise kernels use NHWC
        # internally. Keep that layout between them and return the original
        # contiguous layout before a following convolution or correlation.
        native = type(block).forward

        @wraps(native)
        def forward(mod, x):
            if (torch.compiler.is_compiling() or not self.refs or mod is not block or mod.training
                    or self.model.training or (not self.enable_triton_objbank and not _stateless(self.model))
                    or not (self.capturing or _cuda_eval(x))
                    or x.dtype != torch.bfloat16 or x.ndim != 4 or not x.is_contiguous()
                    or x.shape[1] not in (64, 128, 192) or x.shape[2] != x.shape[3]
                    or x.shape[2] not in (96, 128, 144, 192, 256, 288, 384, 512, 576)
                    or _has_hooks(mod)):
                return native(mod, x)
            with self.lock:
                self.layout_calls += 1
            return native(mod, x.contiguous(memory_format=torch.channels_last)).contiguous()

        self.patch(block, MethodType(forward, block))

    def patch_visibility(self, head):
        native = type(head).forward

        @wraps(native)
        def forward(mod, x, prompt_mask):
            if (torch.compiler.is_compiling() or not self.refs or mod is not head or mod.training
                    or self.model.training or (not self.enable_triton_objbank and not _stateless(self.model))
                    or not (self.capturing or _cuda_eval(x))
                    or x.ndim != 5 or not 1 <= x.size(1) <= 24
                    or x.dtype not in (torch.bfloat16, torch.float32)
                    or type(mod.proj) is not torch.nn.Linear or mod.proj.bias is not None
                    or "forward" in vars(mod.proj) or mod.proj.in_features != 2048
                    or _has_hooks(mod)):
                return native(mod, x, prompt_mask)

            # The pre-projection mask protects *gradients* in training. In
            # BF16 inference any nonfinite input to a dense dot product
            # (including overflow on cast) makes the projected frame
            # nonfinite, even for a zero weight. PR-2K thus applies the
            # identical invalid-frame mask and NaN output policy on the
            # narrow tensor. Keep all subsequent reductions unchanged.
            with self.lock:
                self.visibility_calls += 1
            projected = mod.proj(x.to(torch.bfloat16))
            tail = SimpleNamespace(proj=torch.nn.Identity(), proj_dim=mod.proj_dim,
                                   fc1=mod.fc1, fc2=mod.fc2)
            return native(tail, projected, prompt_mask)

        self.patch(head, MethodType(forward, head))

    def patch(self, module, wrapper):
        self.slots.append((module, wrapper))
        module.forward = wrapper

    def _retire(self):
        # Called under _INSTALL_LOCK and the metadata lock. Detach only
        # replaceable entry points. A running call still owns its extensions.
        self._restored = True
        if self._lifetime.owner is self:
            self._lifetime.owner = None
        for module, wrapper in reversed(self.slots):
            if vars(module).get("forward") is wrapper:
                del module.forward
        self.slots.clear()
        self._cleanup_pending = bool(self._inflight_calls)
        self._lifetime.clear_diagnostics()
        self._lifetime._detach_if_idle()
        return not self._cleanup_pending

    def _finish_restore(self):
        # Extension callbacks and device synchronization run without any
        # lifecycle lock, including on the last call's exceptional exit.
        self._evaluate = None  # Release the dispatch closure and its model references.
        with ExitStack() as cleanup:
            cleanup.callback(self._release_graphs)
            cleanup.callback(self.clear)
            cleanup.callback(self.extensions.close)

    def _release_graphs(self):
        # Retired calls and their queued kernels still read shared storage.
        self._reset_graphs()
        with _INSTALL_LOCK:
            _LIVE_STATES.discard(self)

    def restore(self):
        with _INSTALL_LOCK, self.lock:
            cleanup = not self._restored and self._retire()
        if cleanup:
            self._finish_restore()


class _Lease:
    def __init__(self, state):
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed_stats = None
        with _INSTALL_LOCK, state.lock:
            self.state = state
            self.closed = False
            state.refs += 1

    @staticmethod
    def _retained(s):
        return dict(retained_graphs=len(s.graphs), retained_views=len(s.views),
                    current_graph_vram_gib=s.graph_bytes / 2**30)

    @staticmethod
    def _snapshot(s):
        extra = {}
        if s.strict_graphs or s.share_video_stem:
            extra = dict(strict_graphs=s.strict_graphs, share_video_stem=s.share_video_stem,
                         by_shape=deepcopy(s.by_shape), miss_batches=s.miss_batches.copy(),
                         activation_generation=s.generation,
                         admission_frozen=s.admission_frozen, vram_cap_tripped=s.vram_cap_tripped,
                         graph_ledger=deepcopy(list(s.graph_ledger.values())),
                         resident_keys=[hashlib.sha256(repr(key).encode()).hexdigest() for key in s.graphs])
        return dict(**extra, mode=s.mode, revision=_REVISION, enable_g1_streaming=s.g1 is not None,
                    enable_triton_objbank=s.enable_triton_objbank, enable_objbank_suffix=s.enable_objbank_suffix,
                    **s.counters, by_resolution={k: v.copy() for k, v in s.by_resolution.items()},
                    **_Lease._retained(s), encoded=s.encoded_frames,
                    max_graphs=s.max_graphs, max_graph_batch=s.max_graph_batch,
                    allow_cuda_graphs=s.allow_cuda_graphs,
                    max_graph_vram_gib=s.max_graph_vram_gib,
                    peak_graph_vram_gib=s.peak_graph_bytes / 2**30,
                    padded=s.padded_frames, reused=s.reused_frames,
                    layout_calls=s.layout_calls, visibility_calls=s.visibility_calls)

    def stats(self):
        # Never hold the publication lock while waiting for a metadata update.
        with self._lock:
            if self.closed:
                return deepcopy(self._closed_stats)
            state = self.state
        with state.lock:
            # Close may have frozen this lease while we waited for state.lock.
            if self._closed_stats is not None:
                return deepcopy(self._closed_stats)
            return self._snapshot(state)

    def freeze_admission(self):
        with self._close_lock:
            if self.closed:
                raise RuntimeError("cannot freeze a closed lease")
            state = self.state
            if not state._dispatch_lock.acquire(blocking=False):
                raise RuntimeError("cannot freeze during active dispatch")
            try:
                with state.lock:
                    state.admission_frozen = True
            finally:
                state._dispatch_lock.release()

    def swap_weights_inplace(self, state_dict):
        """Pass independent tensors for all named parameters and buffers, including nonpersistent buffers.

        Swap between videos, with no patched video calls active on any model.
        A validated swap clears all Belady caches. Native caches stay with their
        callers, so create fresh runners as --g63a-ckpt-list does.
        """
        with self._close_lock:
            if self.closed:
                raise RuntimeError("cannot swap weights on a closed lease")
            self.state.swap_weights_inplace(state_dict)

    def close(self):
        with self._close_lock:
            if self.closed:
                return
            state = self.state
            with _INSTALL_LOCK, state.lock:
                self._closed_stats = self._snapshot(state)
                state.refs -= 1
                cleanup = False
                if not state.refs:
                    cleanup = state._retire()
                    # Retired resources belong only to calls already in flight.
                    self._closed_stats.update(retained_graphs=0, retained_views=0, current_graph_vram_gib=0.)
            with self._lock:
                self.closed = True
                self.state = None
        if cleanup:
            state._finish_restore()

    restore = uninstall = close

    def __enter__(self):
        with self._lock:
            if self.closed:
                raise RuntimeError("closed accelerator")
            return self

    def __exit__(self, *exc):
        self.close()


def _resolve_objbank_suffix(value, mode, enable_triton_objbank, enable_g1_streaming):
    if isinstance(value, str):
        if value != "auto":
            raise ValueError("enable_objbank_suffix must be bool or 'auto'")
        return enable_triton_objbank and enable_g1_streaming and mode in ("bf16_hyena", "fp8_fast")
    if type(value) is not bool:
        raise TypeError("enable_objbank_suffix must be bool or 'auto'")
    if value and not (enable_triton_objbank and enable_g1_streaming):
        raise ValueError("enable_objbank_suffix requires enable_triton_objbank=True and enable_g1_streaming=True")
    return value


def install_pr2i_w24_streaming_eval_accel(model=None, *, adapter=None, mode="bf16_exact", allow_live_repo=True,
                                         max_graphs: int = _GRAPH_CAP, max_graph_vram_gib=_AUTO_VRAM,
                                         max_graph_batch: int = 2, allow_cuda_graphs: bool | str = "auto",
                                         window: int | None = None, enable_g1_streaming: bool = True,
                                         enable_triton_objbank: bool = False,
                                         enable_objbank_suffix: bool | str = "auto",
                                         strict_graphs: bool = False, share_video_stem: bool = False,
                                         strict_sides: tuple[int, ...] = ()):
    """Install on a PR-2K model or adapter until the returned lease is closed.

    G1 streaming is enabled by default. Persistent object banks
    require enable_triton_objbank. Each replay copies the caller's bank
    tensors into static inputs and returns independently owned carry.
    With G1 and Triton ObjectBank, auto enables suffix decoding in bf16_hyena
    and fp8_fast. Explicit opt-in under bf16_exact relaxes bitwise parity.
    bf16_exact uses G26 and CUDA graphs. bf16_hyena adds the approximate
    G28c/G29 Hyena kernels at 1152/1024. fp8_fast also uses cuDNN FP8 SDPA.
    strict_graphs limits new captures to attached one-query full windows
    on exact stateless teachers. share_video_stem enables video_stem_scope
    in the runner. Both are opt-in and use the pinned evaluator's LRU.
    Auto skips prefixes shorter than window, which defaults to the adapter's
    window size or 24 for a bare model. With a VRAM cap, auto also skips
    batched bank initialization to reserve space for steady-state carry.
    False or max_graphs=0 or max_graph_batch=0 runs the kernels eagerly.
    Defaults are four graphs and batch two. An omitted VRAM cap selects
    48 GiB, or 80 GiB for strict graphs (144 GiB above four graphs).
    Pass max_graph_vram_gib=None to disable the cap. Batches above
    max_graph_batch skip capture, overshooting captures reset and latch eager
    fallback, and high-batch eager calls release graphs under VRAM pressure/OOM.
    """
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError(f"expected mode in {tuple(_MODES)}")
    if type(max_graphs) is not int or max_graphs < 0:
        raise ValueError("max_graphs must be a nonnegative integer")
    if type(max_graph_batch) is not int or max_graph_batch < 0:
        raise ValueError("max_graph_batch must be a nonnegative integer")
    if (max_graph_vram_gib is not _AUTO_VRAM and max_graph_vram_gib is not None
            and (type(max_graph_vram_gib) not in (int, float)
                 or not math.isfinite(max_graph_vram_gib) or max_graph_vram_gib < 0)):
        raise ValueError("max_graph_vram_gib must be finite and nonnegative")
    if type(allow_cuda_graphs) is not bool and allow_cuda_graphs != "auto":
        raise ValueError("allow_cuda_graphs must be True, False or 'auto'")
    if window is not None and (type(window) is not int or not 1 <= window <= 24):
        raise ValueError("window must be an integer from 1 through 24")
    if type(enable_g1_streaming) is not bool or type(enable_triton_objbank) is not bool:
        raise TypeError("enable_g1_streaming and enable_triton_objbank must be bool")
    enable_objbank_suffix = _resolve_objbank_suffix(
        enable_objbank_suffix, mode, enable_triton_objbank, enable_g1_streaming)
    _validate_strict_options(strict_graphs, share_video_stem, strict_sides)
    if (strict_graphs or share_video_stem) and mode == "bf16_exact" and enable_objbank_suffix:
        raise ValueError("strict exact evaluation cannot enable relaxed object bank suffix")
    verify_pr2i_hashes(allow_live_repo=allow_live_repo)
    from second_opt.vos.models import CorrHyena4DV3, HighResBoundaryStem, ConvNeXtBlock2D
    from second_opt.vos.pre_mem_vis import PreMemVisHead

    if adapter is not None and model is not None and getattr(adapter, "model", None) is not model:
        raise ValueError("adapter and model disagree")
    target = model if adapter is None else adapter
    model = target if isinstance(target, CorrHyena4DV3) else getattr(target, "model", None)
    if not isinstance(model, CorrHyena4DV3) or type(model.stem) is not HighResBoundaryStem:
        raise TypeError("expected a PR-2K CorrHyena4DV3 or its sliding-window adapter")
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g71c

    if not _stateless(model) or getattr(target, "_objbank_persistent", False):
        if (not enable_triton_objbank or model.id_bank is not None
                or g71c.bank.normalize_objbank_mode(model.config.objbank_mode) not in g71c.WRITER_MODES):
            raise ValueError("G63A requires a stateless model or an enabled Triton object bank")
    if (strict_graphs or share_video_stem) and (
            mode != "bf16_exact" or not _stateless(model) or getattr(getattr(model, "alf", None), "active", False)):
        strict_graphs = share_video_stem = False
    max_graph_vram_gib = _graph_budget(max_graph_vram_gib, strict_graphs, max_graphs)
    if enable_g1_streaming:
        g71c._streaming_trunk(objbank_suffix=enable_objbank_suffix)
    blocks = [mod for mod in model.modules() if type(mod) is ConvNeXtBlock2D]
    with ExitStack() as rollback, _INSTALL_LOCK:
        stem = model.stem
        life = _MODEL_LIFETIMES.get(id(model))
        if life is not None and life.users:
            owner = life.owner
            if owner is not None:
                if (owner.enable_triton_objbank != enable_triton_objbank
                        or owner.enable_objbank_suffix != enable_objbank_suffix
                        or (owner.g1 is not None) != enable_g1_streaming):
                    raise ValueError("conflicting G71-C options on model")
                if owner.mode != mode:
                    raise ValueError("conflicting accelerator mode on model")
                if ((owner.max_graphs, owner.max_graph_vram_gib, owner.max_graph_batch, owner.allow_cuda_graphs) !=
                        (max_graphs, max_graph_vram_gib, max_graph_batch, allow_cuda_graphs)
                        or (owner.strict_graphs, owner.share_video_stem, owner.strict_sides) !=
                        (strict_graphs, share_video_stem, strict_sides)
                        or (window is not None and window != owner.window)):
                    raise ValueError("conflicting graph policy on model")
                return _Lease(owner)
        if "forward" in vars(stem) and (life is None or vars(stem)["forward"] is not life.stem_wrapper):
            raise RuntimeError("stem.forward already overridden")
        if "forward" in vars(model) and (life is None or vars(model)["forward"] is not life.model_wrapper):
            raise RuntimeError("model.forward already overridden")
        if window is None:
            window = getattr(getattr(target, "cfg", None), "window_size", 24)
        state = _RGBWindows(model, mode, max_graphs=max_graphs, max_graph_vram_gib=max_graph_vram_gib,
                            max_graph_batch=max_graph_batch,
                            allow_cuda_graphs=allow_cuda_graphs, window=window,
                            strict_graphs=strict_graphs, share_video_stem=share_video_stem, strict_sides=strict_sides)
        try:
            state.extensions.enter_context(g71c.install_g71c_ic2_causal_guard(model))
            state.enable_objbank_suffix = enable_objbank_suffix
            if enable_g1_streaming:
                state.g1 = g71c
            if enable_triton_objbank:
                state.extensions.enter_context(g71c.install_g71c_objbank_triton())
                state.enable_triton_objbank = True
            state._lifetime.attach(state, g71c)
            state.patch_model()
            head = getattr(model.mid_corr_block, "vis_pre_head", None)
            if type(head) is PreMemVisHead and "forward" not in vars(head):
                state.patch_visibility(head)
            for mod in blocks:
                if "forward" not in vars(mod):
                    state.patch_block(mod)
            return _Lease(state)
        except BaseException:
            # Unpublish a partial install before another thread can join it.
            # Run the actual cleanup after releasing the registry lock.
            with state.lock:
                if state._retire():
                    rollback.callback(state._finish_restore)
            raise


if __name__ == "__main__":
    sys.path.insert(0, str(_REPO))
    if importlib.util.find_spec("second_opt") is None:
        sys.path[:0] = [str(_SRC), str(_SRC.parent)]
    main()
