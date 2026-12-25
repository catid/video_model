"""Certify an exported G62 SlimB+IC2 QM-K2 checkpoint with G63B v3.

Run this file directly with --ckpt student.pt --out-json cert.json and
--pr2i-root /path/to/walnut. Auto prefers EMA, then raw weights. Wrapped
checkpoints must load directly in the PR-2I evaluator. Bare state dicts
require --preset and use a temporary evaluator checkpoint.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import importlib.util
from itertools import cycle, islice
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any

import torch


_WAVE = "G66B-Run-G63B-Certify-128M-Ckpt-Runner"
_VERSION = "v6.2"
_SHIFTS_PX = (1, 2, 1, 0, -1, -2, -1, 0)
_MIN_ITERS = 512
_REPLAY_SCOPE = "g66b_saturated_replay"
_FULL_WINDOW_ATOL = 5e-4
_FULL_WINDOW_RTOL = 1e-4
_MAX_QM_STATE_RMS = 10.0
_CONTROLLER_CHOICES = dict(kv_policy=("fifo", "spread", "transformed_age_qual"),
                           quality_mode=("fg_conf", "occ_fg_conf"))
_CONTROLLER_FLOATS = ("min_commit_qual", "qm_prompt_alpha", "ic2_dyn_decay", "anchor_warp_min_dice")
_CONTROLLER_BOOLS = ("qm_vis_gate", "ic2_slot_aligned", "mf_delayed_rel", "pool_kv", "zero_copy_kv", "area_rescue")
_QUALITY_STATE = ("_rescue_streak", "_rescue_prev_area", "_last_anchor_dice")
_G63B = "093578e32a61e36b69fd08a1290152e2763d9dd0"
_G63B_SHA = "e6fc4225186d90666db7dec05908eab6661710aaf02128e36c32f71152c44567"
_PR2I = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_LAB = _MODULE.parent
_TESTS = _LAB / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_DEFAULT_ROOT = _REPO.parent / "cache/walnut_pr2k_src"
_STATE_KEYS = {"ema_state_dict": "ema", "model_state_dict": "raw", "state_dict": "raw"}


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _source(root):
    if root is None:
        spec = importlib.util.find_spec("second_opt")
        if spec and spec.origin:
            return Path(spec.origin).resolve().parents[1]
        root = _DEFAULT_ROOT
    root = Path(root).expanduser().resolve()
    src = root if (root / "second_opt").is_dir() else root / "src"
    if not (src / "second_opt/__init__.py").is_file():
        raise ValueError(f"missing PR-2I package in {src}, check --pr2i-root")
    return src


@contextmanager
def _release(src):
    # The lab package imports second_opt at initialization. Select the checkout
    # before importing the package, including when invoked as a standalone file.
    original = sys.path[:]
    sys.path[:0] = [str(src), str(_REPO)]
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

        if g._VERSION != "v3" or g._COMMIT != _PR2I or _sha(Path(g.__file__)) != _G63B_SHA:
            raise RuntimeError("expected G63B v3 with the PR-2K source pins")
        if g._verify(allow_live_repo=True) != src:
            raise RuntimeError(f"PR-2I import did not resolve to {src}")
        yield g
    finally:
        sys.path[:] = original


def files_sha256(g, src, ckpt):
    # G63B.files_sha256 is for a teacher run. Pin the inference sources and
    # the actual student here, without requiring a teacher checkpoint.
    hashes = g.g62.verify_pr2i_stage3_hashes(_PR2I, allow_live_repo=True)
    paths = dict(module=_MODULE, tests=_TESTS, checkpoint=ckpt, g63b=Path(g.__file__),
                 g63b_tests=g._TESTS, g62=Path(g.g62.__file__), g28=Path(g._provider().__file__),
                 run_g63b_eval=_LAB / "run_g63b_eval_vos_streaming.py",
                 eval_vos_streaming=g._eval_path(src))
    for name in ("looped_moe_128m", "alf_and_query_mask_dropin",
                 "phase7_128m_online_distill", "stateful_streaming_128m"):
        paths[name] = _LAB / (name + ".py")
    hashes.update({name: _sha(path) for name, path in paths.items()})
    hashes["pr2i_tree"] = g.g62._TREE_SHA256
    return hashes


@contextmanager
def _evaluator(path):
    import cv2

    threads, opencl = cv2.getNumThreads(), cv2.ocl.useOpenCL()
    spec = importlib.util.spec_from_file_location("_g66b_eval_vos_streaming", path)
    ev = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ev
    try:
        spec.loader.exec_module(ev)
        yield ev
    finally:
        sys.modules.pop(spec.name, None)
        cv2.setNumThreads(threads)
        cv2.ocl.setUseOpenCL(opencl)


def _state_siblings(payload):
    """Audit all recognized containers, even ones the native evaluator cannot select."""
    siblings = {}
    for key in (*_STATE_KEYS, "student_state_dict", "model"):
        state = payload.get(key)
        if state is not None:
            if not isinstance(state, Mapping):
                raise ValueError(f"expected a mapping for {key}")
            siblings[key] = state
    return siblings


def _select_state(ckpt, which):
    """Select one state without stripping training heads or retrying a bad EMA."""
    if not isinstance(ckpt, Mapping):
        raise ValueError("expected a checkpoint mapping")
    siblings = _state_siblings(ckpt)
    if (which in ("auto", "raw") and ckpt and not siblings
            and all(isinstance(k, str) and torch.is_tensor(v) for k, v in ckpt.items())):
        return "raw", None, ckpt
    for key, kind in _STATE_KEYS.items():
        if which in ("auto", kind) and ckpt.get(key) is not None:
            break
    else:
        raise ValueError(f"no {which} weights in checkpoint (expected {', '.join(_STATE_KEYS)})")
    state = ckpt[key]
    if not isinstance(state, Mapping) or not state:
        raise ValueError(f"expected nonempty {key}")
    return kind, key, state


def _tensor_paths(value, path=(), ancestors=frozenset()):
    """Visit each tensor by path, including aliases in other weight containers."""
    if torch.is_tensor(value):
        yield path
    elif isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if id(value) in ancestors:
            raise ValueError("cyclic checkpoint container")
        ancestors = ancestors | {id(value)}
        if isinstance(value, Mapping):
            yield from _tensor_paths(getattr(value, "_metadata", None), (*path, "_metadata"), ancestors)
        items = value.items() if isinstance(value, Mapping) else enumerate(value)
        for index, (key, child) in enumerate(items):
            if isinstance(value, Mapping) and not isinstance(key, str):
                yield from _tensor_paths(key, (*path, "<key>", index), ancestors)
            yield from _tensor_paths(child, (*path, key), ancestors)


@dataclass(frozen=True)
class _Checkpoint:
    path: Path
    sha256: str
    payload: Mapping
    which: str
    key: str | None
    state: Mapping

    @classmethod
    def load(cls, path, sha256, which):
        # The weights-only loader supports set but needs an explicit opt-in for frozenset.
        with torch.serialization.safe_globals([frozenset]):
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        return cls(path, sha256, payload, *_select_state(payload, which))

    def _state_mappings(self):
        """Map allowed tensor path prefixes to their state dicts, including siblings."""
        if self.key is None:
            return {(): self.state}
        return {(key,): state for key, state in _state_siblings(self.payload).items()}

    def extra_tensor_paths(self, expected):
        states = self._state_mappings()
        return [".".join(map(str, path)) for path in _tensor_paths(self.payload)
                if path[:-1] not in states or path[-1] not in expected]

    def missing_tensor_paths(self, expected):
        return [".".join((*prefix, name)) for prefix, state in self._state_mappings().items()
                for name in sorted(expected) if not torch.is_tensor(state.get(name))]


def _model_config(g, ckpt, preset):
    if ckpt.key is None and not preset:
        raise ValueError("a bare state dict requires --preset")
    config = ckpt.payload.get("model_config")
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise ValueError("expected a model_config mapping")
    args = ckpt.payload.get("args")
    names = {"--preset": preset, "model_preset": ckpt.payload.get("model_preset"),
             "model_config.preset_name": config.get("preset_name")}
    if isinstance(args, Mapping):
        names["args.model_preset"] = args.get("model_preset")
    declared = {k: v for k, v in names.items() if v is not None}
    if not declared:
        raise ValueError("missing checkpoint preset (model_preset or model_config.preset_name)")
    for key, name in declared.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"empty or invalid {key}")
    if len(set(declared.values())) != 1:
        raise ValueError(f"conflicting presets: {declared}")
    if next(iter(declared.values())) != g._PRESET:
        raise ValueError(f"expected the G63B preset {g._PRESET}, got {declared}")
    return config


def _build_student(g, ckpt, preset):
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm

    config = _model_config(g, ckpt, preset)
    # Validate the serialized types before the model constructor can coerce them.
    policy = g._checkpoint_dustbin(ckpt.payload, ckpt.state)
    rope_policy = g._checkpoint_u1_rope(ckpt.payload, ckpt.state)
    opts = {k: v for k, v in config.items() if k in models.VOSModelConfig.__dataclass_fields__
            and k not in ("preset_name", "hyena_backend", "grad_checkpoint")}
    if opts:
        model = models.build_vos_model(g._PRESET, hyena_backend="pytorch", grad_checkpoint=False, **opts)
    else:
        # The named upstream preset alone is wider than G62. Use G63B's
        # canonical 128M overrides when only weights were exported.
        model = g._student("cpu", 512)
    raw = ckpt.payload.get("g3_qm_cfg")
    if opts or raw is not None:
        cfg = qm.QueryMaskRefinerConfig(**raw) if raw is not None else None
        qm.patch_walnut_h4k4_query_mask_k2(model, cfg=cfg, strict_pattern=False, iter1_aux=False)
    if model.qm_refiner.active_loop_k != 2 or not model.config.causal_temporal:
        raise ValueError("expected a causal QM-K2 student")
    g._restore_dustbin(model, policy)
    g._restore_u1_rope(model, rope_policy)
    g._restore_ablations(model, g._checkpoint_ablations(ckpt.state), ckpt.state)
    return model.eval().requires_grad_(False)


def _check_weights(g, model, state, policy=None, ablations=None, rope_policy=None):
    """Catch loader casts that lose information and any subsequent in-place updates."""
    g._check_dustbin(model, policy if policy is not None else g._checkpoint_dustbin({}, state))
    g._check_u1_rope(model, rope_policy if rope_policy is not None else g._checkpoint_u1_rope({}, state))
    if hasattr(model, "blocks") or ablations is not None:
        g._check_ablations(model, ablations if ablations is not None else g._checkpoint_ablations(state))
    actual = model.state_dict()
    if actual.keys() != state.keys():
        raise RuntimeError("model and checkpoint keys differ")
    for name, original in state.items():
        value = actual[name].cpu()
        if (name not in g._ABLATION_KEYS and value.is_floating_point() and original.dtype != value.dtype
                and (not original.isfinite().all() or not original.to(dtype=value.dtype).isfinite().all())):
            raise ValueError(f"nonfinite checkpoint weight at {name}")
        if (not torch.isfinite(value).all() or not torch.isfinite(original).all()
                or (name in g._ABLATION_KEYS and
                    (not value.float().isfinite().all() or not original.float().isfinite().all()))):
            raise RuntimeError(f"nonfinite checkpoint weight at {name}")
        if original.dtype != value.dtype or not g._bitwise(value, original):
            raise RuntimeError(f"checkpoint weight changed at {name}")


def _load_eval(ev, ckpt, student, device):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    # A wrapped checkpoint must stand on its own, even with sparse metadata.
    path, sha = ckpt.path, ckpt.sha256
    native = ckpt.key is not None
    with ExitStack() as stack:
        if not native:
            scratch = stack.enter_context(tempfile.TemporaryDirectory(prefix="g66b_eval_"))
            payload = dict(model_config=student.config.to_dict(), model_preset=student.config.preset_name,
                           model_state_dict=ckpt.state)
            path = Path(scratch) / "student.pt"
            torch.save(payload, path)
            sha = _sha(path)
        options = dict(which=ckpt.which, device=device, hyena_backend="triton" if device.type == "cuda" else "pytorch")
        if hasattr(ev, "load_checkpoint_state_dict"):
            model, meta = g._load_native(ev, ev.load_streaming_model, path, **options)
            g._check_ablations(model, g._checkpoint_ablations(ckpt.state))
        else:
            model, meta = ev.load_streaming_model(path, **options)
        if (meta["which"] != ckpt.which or meta["ckpt_sha256"] != sha
                or meta["model_preset"] != student.config.preset_name):
            raise RuntimeError("evaluator loaded a different checkpoint, preset or weight selection")
    policy = g._checkpoint_dustbin(ckpt.payload, ckpt.state)
    rope_policy = g._checkpoint_u1_rope(ckpt.payload, ckpt.state)
    g._check_dustbin(student, policy)
    g._check_u1_rope(student, rope_policy)
    g._restore_dustbin(model, policy)
    if hasattr(ev, "load_checkpoint_state_dict"):
        g._check_u1_rope(model, rope_policy)
    else:
        g._restore_u1_rope(model, rope_policy)
    return model.requires_grad_(False), meta, native


@torch.no_grad()
def _infer_video(ev, model, meta):
    """Exercise the native strict adapter on disk-backed RGB and one prompt."""
    import numpy as np
    from PIL import Image

    device = next(model.parameters()).device
    size = 256 if device.type == "cuda" else 64
    cfg = ev.SlidingWindowConfig(window_size=16, img_size=size, rgb_norm=meta["ckpt_rgb_norm"],
                                 dtype="bfloat16" if device.type == "cuda" else "float32")
    with tempfile.TemporaryDirectory(prefix="g66b_rgb_") as scratch, ev.eval_eager_guard(model):
        paths = tuple(Path(scratch) / f"{i:05}.png" for i in range(3))
        prompt = np.zeros((size, size), dtype=bool)
        prompt[16:48, 12:36] = True
        for i, path in enumerate(paths):
            rgb = np.zeros((size, size, 3), dtype=np.uint8)
            rgb[np.roll(prompt, 4*i, axis=1)] = [240, 180, 80]
            Image.fromarray(rgb).save(path)
        video = ev.VideoInferenceInput(
            dataset="synthetic", video_id="g66b", recording_key="synthetic:g66b",
            frame_paths=paths, frame_stems=tuple(p.stem for p in paths), orig_hw=prompt.shape,
            eval_frame_indices=(0, 1, 2), fps=6., objects=(ev.ObjectInferencePrompt(1, 0, prompt),),
            allow_multi_object_merge=False)
        result = ev.infer_video(video, lambda: ev.SlidingWindowStreamingAdapter(model, cfg, device=device),
                                mode="strict", img_size=size, io_workers=1)
    masks = result.indep_masks_packed[1]
    if result.n_forwards != 2 or set(masks) != {1, 2} or any(m.size * 8 != prompt.size for m in masks.values()):
        raise RuntimeError("incomplete infer_video predictions")
    return dict(passed=True, mode="strict", frames=len(paths), size=size, device=device.type,
                n_forwards=result.n_forwards, predicted_frames=sorted(masks))


def _ring_check(stream, count, probe):
    """Validate physical geometry and shared chronological history across all four banks."""
    from gb300_speedup_lab.walnut_h4k4_lab.g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 import _check_history, _qm_state

    _check_history(stream, count)
    state = _qm_state(stream)
    # _qm_probe replays query 2 with only the carried query state suppressed.
    # This intervention is on stream state, never on the model's parameters.
    first, change, effect = probe
    if state is None or first.shape != state.shape:
        raise RuntimeError("missing QM state")
    last = (state.float() - first.float()).abs().amax((1, 2))
    qm = stream._student.qm_refiner
    activity = torch.stack((change, last, effect["qm_coarse_logits"], effect["mask_logits"]))
    if not all(t.isfinite().all() for t in (activity, qm.delta_gates, qm.out_gate)):
        raise RuntimeError("nonfinite QM carry or gates")
    delta, out = int(qm.delta_gates.count_nonzero()), int(qm.out_gate.count_nonzero())
    return dict(qm_active=bool(delta and out and (activity > 0).all()), delta_gates_nonzero=delta,
                out_gate_nonzero=out, query_1_to_2_max_abs=change.tolist(),
                query_1_to_last_max_abs=last.tolist(),
                suppressed_logits_max_abs={k: v.tolist() for k, v in effect.items()})


def _window_metrics(errors, full, atol, rtol):
    """Compare each head in the infinity norm over all frames and objects."""
    max_abs = dict(zip(full, errors.amax(0).tolist(), strict=True))
    ref_max_abs = {k: float(v.float().abs().amax()) for k, v in full.items()}
    if not all(math.isfinite(x) for x in (*max_abs.values(), *ref_max_abs.values())):
        raise RuntimeError("nonfinite full-window logits or differences")
    # Relative error is undefined for a zero reference with nonzero drift.
    # In that case only atol contributes to the gate.
    max_rel = {k: max_abs[k] / ref if ref else (None if max_abs[k] else 0.)
               for k, ref in ref_max_abs.items()}
    limits = {k: atol + rtol * ref for k, ref in ref_max_abs.items()}
    return dict(atol=atol, rtol=rtol, max_abs=max_abs, ref_max_abs=ref_max_abs,
                max_rel=max_rel, limits=limits, passed=all(max_abs[k] <= limits[k] for k in full))


@torch.no_grad()
def _causal_window(g, student, objects, atol=_FULL_WINDOW_ATOL, rtol=_FULL_WINDOW_RTOL):
    # Keep G63B v3's independent native reference, prefix sequence and all
    # suffix interventions. Only the full-vs-stream comparison is approximate.
    size = 64
    frames, prompt, _ = g.g62.procedural_batch(1, size, objects, seed=g._SEED)
    inputs = frames.expand(objects, -1, -1, -1, -1).contiguous()
    masks = prompt.transpose(0, 1).contiguous()

    def batch(x):
        out = student(x, masks, return_aux=False)
        return {k: out[k].transpose(0, 2) for k in g._LOGITS}

    full = batch(inputs)
    with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=False) as stream:
        probe = g._qm_probe(stream, frames[:, 0], prompt, frames[:, 1:3].unbind(1))
        errors = []
        for t in range(16):
            out = stream.reset(frames[:, 0], prompt) if t == 0 else stream.step(frames[:, t])
            errors.append(g._delta(out, {k: v[:, t:t+1] for k, v in full.items()}))
        qm = _ring_check(stream, 15, probe)
    errors = torch.stack(errors)
    leaks = []
    for cut in range(1, 16):
        changed = inputs.clone()
        changed[:, cut:].neg_()
        perturbed = batch(changed)
        leaks.append(g._delta({k: v[:, :cut] for k, v in full.items()},
                              {k: v[:, :cut] for k, v in perturbed.items()}))
    leak = torch.stack(leaks).amax(0)
    g._gate(leak, 0., "future-frame leakage")
    return dict(device="cpu", dtype="float32", size=size, objects=objects, frames=16,
                per_frame_max_abs=errors.amax(1).tolist(), future_frame_max_abs=float(leak.max()),
                suffix_cuts=len(leaks), qm=qm, **_window_metrics(errors, full, atol, rtol))


def _check_parity(row, dtype):
    errors = [*row["max_abs"].values(), row["qm_state_max_abs"]]
    if (row["frames"] != 64 or row["replays"] != 64 or row["graph_count"] != 15
            or not row["persistent_reset"] or row["cross_video_max_abs"] != 0.
            or not all(x == 0. for x in errors)):
        raise RuntimeError(f"{dtype} graph/eager or reset parity failed: {row}")
    row["tolerance"] = 0.
    return row


def _replay_counts(events, iters):
    """Exclude profiler setup/teardown fences. Require positive evidence of every launch."""
    scopes = [e.time_range for e in events if e.name == _REPLAY_SCOPE]
    if len(scopes) != 1:
        raise RuntimeError("missing or ambiguous replay profiler scope")
    scope = scopes[0]
    replay = [e for e in events if scope.start <= e.time_range.start < scope.end]
    launches = sum(e.name.startswith("cudaGraphLaunch") for e in replay)
    if launches != iters:
        raise RuntimeError(f"incomplete CUDA replay trace: {launches} launches for {iters} queries")
    # cudaMemcpyAsync does not expose direction in its runtime event. Kineto
    # reports the transfer separately, potentially after the CPU range ends.
    # There is no legitimate D2H in this isolated pass, even asynchronously.
    dtoh = sum("Memcpy DtoH" in e.name for e in events)

    def sync_count(record, *apis):
        # Kineto can omit driver API names but still emit the underlying
        # synchronization. Count nested runtime/driver/sync records once.
        ranges = sorted((e.time_range.start, getattr(e.time_range, "end", None) or e.time_range.start)
                        for e in replay
                        if e.name == record or e.name.startswith(apis))
        count, end = 0, -math.inf
        for start, stop in ranges:
            if start >= end:
                count += 1
            end = max(end, stop)
        return count

    stream = sync_count("Stream Sync", "cudaStreamSynchronize", "cuStreamSynchronize")
    device = sync_count("Context Sync", "cudaDeviceSynchronize", "cuCtxSynchronize")
    event = sync_count("Event Sync", "cudaEventSynchronize", "cuEventSynchronize")
    return dict(graph_launches=launches, stream_syncs=stream, device_syncs=device,
                event_syncs=event, d2h_copies=dtoh, host_syncs=stream + device + event + dtoh)


def _profile_replay(graph, frames, mask, warmup, iters):
    """Replay the same saturated clip separately to keep CUPTI out of event timing."""
    graph.reset(frames[0], mask)
    for frame in frames[1:warmup+1]:
        graph.step(frame)
    if any(not b.valid.all() for b in graph._engine.kv_banks.values()):
        raise RuntimeError("profiling requires 14 committed history frames per object")
    activity = torch.profiler.ProfilerActivity
    activities = [activity.CPU, {activity.CUDA: ["CUDA_RUNTIME", "CUDA_DRIVER", "GPU_MEMCPY"]}]
    config = torch.profiler._ExperimentalConfig(enable_cuda_sync_events=True)
    with torch.profiler.profile(activities=activities, experimental_config=config) as prof:
        # Positive control outside the measured range for driver-only fences.
        torch.cuda.current_stream().synchronize()
        with torch.profiler.record_function(_REPLAY_SCOPE):
            for frame in frames[warmup+1:]:
                graph.step(frame)
    events = prof.events()
    if not any(e.name == "Stream Sync" for e in events):
        raise RuntimeError("missing CUDA synchronization activity in replay profiler")
    return _replay_counts(events, iters)


def _paired(g, eager, graph, frames, mask, warmup, iters, target, state_bytes):
    measure = g.g62._bind(g._measure, _ring_check=_ring_check)
    arms = dict(eager=eager, g63b=graph)
    pairs = {}
    for direction, order in (("fwd", ("eager", "g63b")), ("rev", ("g63b", "eager"))):
        pair = {arm: measure(arms[arm], frames, mask, warmup, iters) for arm in order}
        metrics = pair["g63b"]
        # G63B brackets only the timed step loop with sync debug in error
        # mode and samples cumulative allocation counters on both sides.
        if (metrics.get("sync_debug") is not True or metrics["replays"] != iters
                or any(metrics["allocator_deltas"].values()) or graph.state_breakdown() != state_bytes):
            raise RuntimeError(f"non-static replay in {direction}")
        g._gate(g._delta(graph._outputs, eager._outputs), 0., "paired final frame")
        profile = _profile_replay(graph, frames, mask, warmup, iters)
        if profile["host_syncs"]:
            raise RuntimeError(f"non-static replay in {direction}: {profile}")
        metrics.update(profiler=profile, cpu_gpu_syncs=profile["host_syncs"],
                       replay_allocations=metrics["allocator_deltas"]["allocation.all.allocated"],
                       state_bytes=graph.state_breakdown(), passed=metrics["fps"] >= target)
        print(f"{frames[0].shape[-1]} {direction} mean/median/p95 "
              f"ms {metrics['ms_per_frame']:.4f}/{metrics['median_ms']:.4f}/{metrics['p95_ms']:.4f} "
              f"FPS {metrics['fps']:.2f}/{metrics['median_fps']:.2f}/{metrics['p95_fps']:.2f} "
              f"syncs={metrics['cpu_gpu_syncs']} allocs={metrics['replay_allocations']}", flush=True)
        pair.update(order=list(order), speedup=metrics["fps"] / pair["eager"]["fps"])
        pairs[direction] = pair
    ms = {arm: statistics.fmean(pair[arm]["ms_per_frame"] for pair in pairs.values()) for arm in arms}
    return dict(paired=pairs, warmup=warmup, iters=iters, target_fps=target,
                eager_fps=1000 / ms["eager"], g63b_fps=1000 / ms["g63b"], speedup=ms["eager"] / ms["g63b"],
                passed=all(pair["g63b"]["passed"] for pair in pairs.values()))


def _state_errors(name, left, right):
    if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
            or left.shape != right.shape or left.dtype != right.dtype or left.device != right.device):
        raise RuntimeError(f"long-horizon parity failed for {name} layout")
    # Equality to a finite value also guarantees finiteness on the other arm.
    return (left != right) | ~right.isfinite()


def _recurrent_mismatch(eager, graph, *, expected_step: int | None = None):
    """Check G28's prompt anchors and live state on device before the next tick."""
    mismatch = False
    missing = object()

    def pair(a, b, name):
        left, right = getattr(a, name, missing), getattr(b, name, missing)
        if left is missing and right is missing:
            return None, None
        if left is missing or right is missing or (left is None) != (right is None):
            raise RuntimeError(f"long-horizon parity failed for {name} presence")
        return left, right

    def check(a, b, name, expected=None):
        nonlocal mismatch
        left, right = pair(a, b, name)
        if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
            mismatch |= _state_errors(name, left, right).any()
            if expected is not None:
                mismatch |= (right != expected).any()
        elif right is not None:
            # Some decoder flags are Python scalars in stand-ins.
            mismatch |= type(left) is not type(right) or left != right
            if isinstance(right, float):
                mismatch |= not math.isfinite(right)
            if expected is not None:
                mismatch |= right != expected

    def names(state):
        result = set(getattr(state, "__dict__", ()))
        if is_dataclass(state):
            result.update(f.name for f in fields(state))
        return result

    def check_fields(a, b, *, skip=()):
        for name in (names(a) | names(b)).difference(skip):
            check(a, b, name)

    check(eager, graph, "step_t", expected_step)
    anchors = {"_prompt_mask_t0", "_prompt_area_t", "_last_q", "phi0_in", "m0_2ch_in",
               "phi_prev_in", "phi0_mid", "m0_2ch_mid", "phi_prev_mid", "qm_state",
               "qm_seed", "ic2_slots", "mf_reliability", *_QUALITY_STATE}
    for engine in (eager, graph):
        anchors.update(k for k, v in vars(engine).items() if isinstance(v, torch.Tensor))
    for name in anchors - {"step_t"}:
        check(eager, graph, name)

    for name in ("gdn2_states", "hyena_states", "q_bhld_bufs", "_cg_out"):
        left, right = pair(eager, graph, name)
        if right is None:
            continue
        if left.keys() != right.keys():
            raise RuntimeError(f"long-horizon parity failed for {name} layers")
        for layer, state in right.items():
            if name != "hyena_states":
                mismatch |= _state_errors(f"{name}[{layer}]", left[layer], state).any()
            else:
                # Only G28's BF16 Triton pre-FFT kernel writes qk_scratch.
                # The fallback leaves torch.empty storage untouched.
                _, qk = pair(left[layer], state, "qk_scratch")
                unused = ()
                if qk is not None and not (qk.is_cuda and qk.dtype == torch.bfloat16):
                    from gb300_speedup_lab.walnut_h4k4_lab.g28_128m_o1_stream_sm103 import _G28B2HyenaState
                    if isinstance(state, _G28B2HyenaState):
                        unused = ("qk_scratch",)
                check_fields(left[layer], state, skip=unused)

    for name in ("motion_state", "dec_state"):
        a, b = pair(eager, graph, name)
        if b is not None:
            check_fields(a, b)

    a, b = pair(eager, graph, "mf_state")
    if b is not None:
        check_fields(a, b, skip=("k_bank", "m_bank"))
        # Step zero pins the prompt. The final running-best slot has no timestamp.
        live = None
        if getattr(b, "step_bank", None) is not None:
            live = b.step_bank >= 0
            live = torch.cat((live, torch.ones_like(live[:, :1])), dim=1)
        for name in ("k_bank", "m_bank"):
            left, right = pair(a, b, name)
            if right is not None:
                bad = _state_errors(name, left, right)
                mismatch |= bad.any() if live is None else (bad.any(dim=(2, 3)) & live).any()

    left_banks, right_banks = pair(eager, graph, "kv_banks")
    if right_banks is None:
        return mismatch
    if left_banks.keys() != right_banks.keys():
        raise RuntimeError("long-horizon parity failed for KV layers")
    for layer, gb in right_banks.items():
        eb = left_banks[layer]
        check(eb, gb, "prompt_step", 0)
        for name in ("phys", "step", "valid", "qual", "t0_k", "t0_v", "v_scratch"):
            check(eb, gb, name)
        buffers = {name: pair(eb, gb, name) for name in ("buf_k", "buf_v")}
        if all(right is None for _, right in buffers.values()):
            continue
        if (eb.L0, eb.L, eb.cap_dyn) != (gb.L0, gb.L, gb.cap_dyn):
            raise RuntimeError("long-horizon parity failed for KV layout")
        # Map logical occupancy to physical addresses without indexing by potentially
        # corrupt metadata. Reduce in BHLD order to avoid gathering entire KV banks.
        slots = torch.arange(gb.cap_dyn + 1, device=gb.phys.device)
        live = ((gb.phys[..., None] == slots) & gb.valid[..., None]).any(1)
        for name, (left, right) in buffers.items():
            if right is None:
                continue
            bad = _state_errors(name, left, right)
            mismatch |= bad[:, :, :gb.L0].any()
            dynamic = bad[:, :, gb.L0:].unflatten(2, (gb.cap_dyn + 1, gb.L))
            mismatch |= (dynamic.any(dim=(1, 3, 4)) & live).any()
    return mismatch


def _step_idx_mismatch(eager, graph, expected: int) -> bool:
    return any(type(idx) is not int or idx != expected for idx in (eager.step_idx, graph.step_idx))


def _long_parity(g, eager, graph, frames, mask, *, protect_recent=0, max_qm_rms=_MAX_QM_STATE_RMS):
    """Check logits and recurrent state at every step, with cumulative gates."""
    eager.reset(frames[0], mask)
    graph.reset(frames[0], mask)
    if _step_idx_mismatch(eager, graph, 1):
        raise RuntimeError("long-horizon parity requires integer step_idx == 1 on both arms after reset")
    start = graph.replays
    errors, health, rows = [], [], {}
    engines = (eager._engine, graph._engine)
    if any(len(engine.kv_banks) != 4 for engine in engines):
        raise RuntimeError("long-horizon parity requires four KV banks per arm")
    if engines[0].kv_banks.keys() != engines[1].kv_banks.keys():
        raise RuntimeError("long-horizon parity requires matching KV layers")
    cfg = graph._engine.cfg
    rescue = getattr(cfg, "area_rescue", False)
    min_dice = getattr(cfg, "anchor_warp_min_dice", 0.)
    reset_mismatch = False
    for engine in engines:
        if (getattr(engine.cfg, "area_rescue", False), getattr(engine.cfg, "anchor_warp_min_dice", 0.)) != (rescue, min_dice):
            raise RuntimeError("long-horizon parity requires matching quality controllers")
        for name, enabled in zip(_QUALITY_STATE, (rescue, rescue, min_dice), strict=True):
            if enabled:
                t = getattr(engine, name, None)
                dtype = torch.int32 if name == "_rescue_streak" else torch.float32
                if (not isinstance(t, torch.Tensor) or t.dtype != dtype or t.shape != engine._last_q.shape
                        or t.device != engine._last_q.device):
                    raise RuntimeError(f"invalid {name} buffer after reset")
                reset_mismatch |= (t != 0).any()
    zero_copy = bool(getattr(cfg, "zero_copy_kv", True))
    if zero_copy != bool(getattr(eager._engine.cfg, "zero_copy_kv", True)):
        raise RuntimeError("long-horizon parity requires matching zero_copy_kv")
    max_phys = 15 if zero_copy else 14
    provider = g._provider()
    first = next(iter(graph._engine.kv_banks.values()))
    ticks = torch.arange(1, 2049, device=first.step.device, dtype=torch.long)
    banks = [bank for engine in engines for bank in engine.kv_banks.values()]
    admitted = None
    replacements = []
    for i, frame in enumerate(frames[1:2049], 1):
        # Both arms commit in place. Snapshot the shared plan inputs before replay.
        prior = provider._G28B2KVBankBHLD(
            cap_dyn=14, prompt_step=first.prompt_step.clone(), step=first.step.clone(),
            valid=first.valid.clone(), phys=first.phys.clone(), qual=first.qual.clone())
        a, b = eager.step(frame), graph.step(frame)
        bad_step_idx = _step_idx_mismatch(eager, graph, i + 1)
        finite_tick = provider._finite_rows(b["mask_logits"]) & provider._finite_rows(b["occ_logits"])
        commit_ok = finite_tick
        if min_dice:
            commit_ok = finite_tick & (graph._engine._last_anchor_dice >= min_dice)
        expected = prior.plan_commit(
            graph._engine._last_q, ticks[i-1:i], policy=cfg.kv_policy, protect_recent=cfg.protect_recent,
            min_gap=cfg.mem_min_gap, num_key=cfg.num_key, min_commit_qual=cfg.min_commit_qual,
            zero_copy=zero_copy, admissible=commit_ok)
        states = torch.stack([engine.qm_state.float() for engine in engines])
        rms = states.square().mean(dim=(-2, -1)).sqrt().amax()
        qm = (states[0] - states[1]).abs().amax()
        steps = torch.stack([bank.step for bank in banks])
        valid = torch.stack([bank.valid for bank in banks])
        phys = torch.stack([bank.phys for bank in banks])
        qual = torch.stack([bank.qual for bank in banks])
        if steps.ndim != 3 or steps.size(-1) != 14 or any(t.shape != steps.shape for t in (valid, phys, qual)):
            raise RuntimeError("long-horizon parity requires [B, 14] KV metadata")
        # A rejected prefix is legal. Once a bank admits history, even one
        # empty tick must fail the cumulative gate, including between reports.
        occupied = valid.any(-1)
        admitted = occupied if admitted is None else admitted | occupied
        dropped = (admitted & ~occupied).any()
        mismatch = (steps != expected["step"]).any() | (valid != expected["valid"]).any()
        mismatch |= (phys != expected["phys"]).any() | (qual != expected["qual"]).any()
        mismatch |= (steps != graph.fifo_step).any() | (valid != (steps > 0)).any() | (steps > i).any()
        # G28 appends on the right. Empty entries form a prefix with both sentinels set to -1.
        adjacent = valid[..., :-1] & valid[..., 1:]
        mismatch |= (~valid & (steps != -1)).any() | (valid[..., :-1] & ~valid[..., 1:]).any()
        mismatch |= (adjacent & (steps[..., :-1] >= steps[..., 1:])).any()
        # All banks share one commit plan. Check common-mode corruption as well as divergence.
        sorted_phys = phys.sort(dim=-1).values
        mismatch |= ((phys < 0) | (phys >= max_phys)).any()
        mismatch |= (sorted_phys[..., 1:] == sorted_phys[..., :-1]).any()
        mismatch |= ~qual.isfinite().all()
        mismatch |= (valid & ((qual < 0.) | (qual > 1.))).any() | (~valid & (qual != -1.)).any()
        # The prompt consumes tick zero in both the streamer and G28.
        mismatch |= bad_step_idx
        if i == 1:
            mismatch |= reset_mismatch
        mismatch |= _recurrent_mismatch(*engines, expected_step=i + 1)
        if min_dice:
            mismatch |= (~commit_ok & (graph._engine._last_q != 0)).any()
        if rescue:
            streak, area = graph._engine._rescue_streak, graph._engine._rescue_prev_area
            mismatch |= ((streak < 0) | (streak > i) | (area < 0) | ((streak == 0) != (area == 0))).any()
            mismatch |= ((streak >= 2) & (graph._engine._last_q > 0.16)).any()
        if protect_recent:
            previous = prior.step
            current = graph.fifo_step
            replaced = (previous > 0).all(-1) & (current[:, -1] == i)
            lost = (previous[:, -protect_recent:] != current[:, -protect_recent-1:-1]).any(-1)
            mismatch |= (replaced & lost).any()
            replacements.append(replaced)
        errors.append(torch.cat((g._delta(a, b), qm[None], mismatch[None].float())))

        # Read the actual scores before replay overwrites them. FIFO defaults
        # to fg_conf, so also evaluate the occupancy-aware score on its logits.
        quality = [engine._last_q for engine in engines]
        for engine, out in zip(engines, (a, b), strict=True):
            if engine.cfg.quality_mode != "occ_fg_conf":
                quality.append(provider.g28b2_frame_quality(
                    out["mask_logits"], out["occ_logits"], mode="occ_fg_conf", prompt_area=engine._prompt_area_t))
        finite_quality = torch.stack(quality).isfinite().all()
        finite_logits = finite_tick.all() & a["mask_logits"].isfinite().all() & a["occ_logits"].isfinite().all()
        health.append(torch.stack((rms, ~finite_quality, ~finite_logits, dropped)))
        if i in (64, 512, 2048):
            diff = torch.stack(errors).amax(0)
            peak, bad_quality, bad_logits, lost_history = torch.stack(health).amax(0).tolist()
            slots = 1 + int(valid.sum(-1).amin())
            if not math.isfinite(peak) or peak > max_qm_rms:
                raise RuntimeError(f"invalid qm_state RMS at {i}: {peak}")
            if bad_quality or bad_logits:
                raise RuntimeError(f"nonfinite quality or logits through {i}")
            if lost_history or slots <= 1:
                raise RuntimeError(f"empty dynamic KV history through {i}")
            if not (diff == 0).all() or graph.replays - start != i:
                raise RuntimeError(f"long-horizon parity failed at {i}: {diff.tolist()}")
            rows[str(i)] = dict(replays=i, max_abs=dict(zip((*g._LOGITS, "qm_state", "slot_mismatch"),
                                                           diff.tolist(), strict=True)),
                                qm_state_rms_max=peak, quality_finite=True, logits_finite=True,
                                kv_slots_stored=slots, fifo_step=graph.fifo_step.tolist())
    if len(rows) != 3:
        raise RuntimeError("long-horizon parity needs 2048 frames")
    if protect_recent:
        count = int(torch.stack(replacements).sum())
        if not count:
            raise RuntimeError("protected controller never replaced a saturated slot")
        rows["2048"]["protected_replacements"] = count
    return rows


def _arm_dispatch(name, stream):
    counts = dict(gdn2_gluon_calls=stream.gdn2_gluon_calls, gdn2_wave6_calls=stream.gdn2_wave6_calls)
    # Two GDN2 layers per logical frame, excluding capture and warmup inside reset.
    if getattr(stream, "logical_frames", 0) <= 0:
        raise RuntimeError(f"GDN2 dispatch missing logical frames in {name}")
    expected = 2 * len(stream._engines) * stream.logical_frames if stream.dtype == torch.bfloat16 else 0
    if stream.gdn2_gluon_calls != expected or stream.gdn2_wave6_calls != 0:
        raise RuntimeError(f"GDN2 dispatch failure in {name}: expected {expected} Gluon, got {counts}")
    return dict(logical_frames=stream.logical_frames, **counts)


def _dispatch(eager, graph):
    return dict(dispatch=dict(eager=_arm_dispatch("eager", eager), graph=_arm_dispatch("graph", graph)))


def _isolation(g, pair, reference, shared, frames, mask, *, delay=5):
    """Compare both objects with uninterrupted K=1 runs, including each prompt."""
    from gb300_speedup_lab.walnut_h4k4_lab.run_g63b_eval_vos_streaming import _TrackState

    def tick(stream, obj, t, start):
        if t == start:
            return stream.reset(frames[t], mask[:, obj:obj+1])
        return stream.step(frames[t])

    def track(obj, start):
        saved = {}
        for t in range(start, len(frames)):
            out = tick(reference, obj, t, start)
            saved[t] = {k: out[k].clone() for k in g._LOGITS}
            saved[t]["qm_state"] = reference._engine.qm_state.clone()
            for name in _QUALITY_STATE:
                value = getattr(reference._engine, name, None)
                if value is not None:
                    saved[t][name] = value.clone()
        return saved

    errors = {}

    def check(case, obj, t, actual, expected, lane=0):
        for key, value in expected.items():
            observed = (actual._outputs[key][:, :, lane:lane+1] if key in g._LOGITS
                        else getattr(actual._engines[lane], key, None))
            if observed is None or not value.isfinite().all() or not g._bitwise(observed, value):
                raise RuntimeError(f"{case} isolation failed for object {obj} at {t}: {key}")
            errors.setdefault(case, []).append((observed.float() - value.float()).abs().amax())

    if mask.size(1) != 2 or not 0 < delay < len(frames) - 1:
        raise ValueError("isolation requires two prompts and queries after the delayed prompt")
    refs = [track(0, 0), track(1, 0)]
    for t, frame in enumerate(frames):
        if t == 0:
            pair.reset(frame, mask)
        else:
            pair.step(frame)
        for obj in (0, 1):
            check("simultaneous", obj, t, pair, refs[obj][t], obj)

    for case, offset in (("interleaved_aba", 0), ("staggered_prompt", delay)):
        if offset:
            refs[1] = track(1, offset)
        parked = {}
        for t in range(len(frames)):
            for obj, start in enumerate((0, offset)):
                if t < start:
                    continue
                if t > start:
                    parked[obj].restore(shared)
                tick(shared, obj, t, start)
                check(case, obj, t, shared, refs[obj][t])
                if t == start:
                    parked[obj] = _TrackState(shared)
                else:
                    parked[obj].save(shared)
    peaks = {f"{case}_max_abs": float(torch.stack(values).amax()) for case, values in errors.items()}
    return dict(delayed_prompt_frame=delay, queries=len(frames) - 1, bitwise=True, **peaks)


def _normalize_minus1_1(frame, rgb_norm):
    if rgb_norm == "minus1_1":
        return frame
    if rgb_norm not in ("imagenet", "none"):
        raise ValueError(f"unsupported rgb_norm: {rgb_norm!r}")
    u01 = ((frame.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    if rgb_norm == "none":
        return u01
    mean = u01.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = u01.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (u01 - mean) / std


def _visible_prompt(g, size, dtype, objects, device, seed, rgb_norm="minus1_1"):
    """Give visibility-gated students a foreground matching the prompt mask."""
    frames, mask, _ = g.g62.procedural_batch(1, size, objects, seed=seed, device=device)
    frame = _normalize_minus1_1(frames[:, 0], rgb_norm)
    # A contiguous FP32 view would otherwise retain all 16 procedural frames.
    frame = frame.to(dtype=dtype, copy=rgb_norm == "minus1_1").contiguous()
    return frame, mask.to(dtype=torch.float32).contiguous()


def _motion_cycle(frame0):
    """Move one pixel per tick, reusing only four translated frames even at 1024²."""
    views = {dx: frame0.roll(dx, -1) for dx in set(_SHIFTS_PX) if dx}
    views[0] = frame0
    return tuple(views[dx] for dx in _SHIFTS_PX)


def _parity_clip(frames, min_gap):
    # Start with the original two QM probe shifts. Between motion bursts
    # leave at least a full native window of independent noise and ensure
    # the next appearance is strictly beyond the controller's minimum gap.
    motion = _motion_cycle(frames[0])
    period = len(motion) + max(16, min_gap)
    clip = list(frames)
    for start in range(1, len(clip), period):
        clip[start:start+len(motion)] = motion[:len(clip)-start]
    return tuple(clip)


@torch.no_grad()
def _stream_case(g, student, size, dtype, objects=1, *, warmup=0, iters=0, target=None, controller=None,
                 rgb_norm="minus1_1", max_qm_rms=_MAX_QM_STATE_RMS):
    device = next(student.parameters()).device
    seed = g._SEED + size if target is not None else g._SEED
    frames, mask = g._video(size, max(2048 if target is not None else 64, warmup + iters), dtype, objects, device, seed)
    use_visible = target is not None or bool(controller and controller.get("qm_vis_gate"))

    def open_stream(graph):
        return closing(g.build_pr2i_128m_o1_cudagraph_streamer(
            student, k_mem=16, dtype=dtype, cuda_graph=graph, allow_live_repo=True, **(controller or {})))

    with open_stream(False) as eager, open_stream(True) as graph:
        if use_visible:
            prompt, mask = _visible_prompt(g, size, dtype, objects, device, seed, rgb_norm)
            min_gap = graph._engine.cfg.mem_min_gap
            frames = _parity_clip((prompt, *frames[1:]), min_gap)
        graph.reset(frames[0], mask)
        graph.step(frames[1])
        initial = graph.state_breakdown()
        parity = g.g62._bind(g._parity.__wrapped__, _ring_check=_ring_check)
        row = _check_parity(parity(eager, graph, frames, mask), dtype)
        if initial["total_bytes"] <= 0 or row["state_bytes"] != initial:
            raise RuntimeError("recurrent state size changed during parity/reset")
        if objects == 2:
            # Each shared stream must be cold when parking the first prompt.
            for name, pair, captured in (("isolation", graph, True), ("eager_isolation", eager, False)):
                with open_stream(captured) as reference, open_stream(captured) as shared:
                    row[name] = _isolation(g, pair, reference, shared, frames, mask)
                    row[name + "_dispatch"] = dict(reference=_arm_dispatch("reference", reference),
                                                   shared=_arm_dispatch("shared", shared))
        if target is None:
            return dict(row, **_dispatch(eager, graph))
        horizons = _long_parity(g, eager, graph, frames, mask, max_qm_rms=max_qm_rms,
                                protect_recent=(controller or {}).get("protect_recent", 0))
        if controller and controller.get("pool_kv"):
            if any(b.L0 != 4 * b.L for b in graph._engine.kv_banks.values()):
                raise RuntimeError("pool_t_gt_0 did not pool the dynamic KV")
        # Generate the measured suffix before extending warmup so both policies
        # and both arms see exactly the same seeded independent queries.
        timing_seed = 1234
        timing_frames, _ = g._video(size, warmup + iters, dtype, objects, device, timing_seed)
        timing_prompt, timing_mask = _visible_prompt(g, size, dtype, objects, device, timing_seed, rgb_norm)
        timing_frames = (timing_prompt, *timing_frames[1:])
        if controller and (controller.get("kv_policy") == "transformed_age_qual"
                           or controller.get("anchor_warp_min_dice")):
            # Budget a full motion cycle per slot so even a single reliable
            # pose recurs beyond the gap. Each arm and profiling still verify
            # all 14 real admissions after reset, outside the measured loop.
            queries = timing_frames[warmup+1:]
            motion = _motion_cycle(timing_frames[0])
            cycles_per_slot = 1 + min_gap // len(motion)
            warmup = max(warmup, min_gap + 14 * cycles_per_slot * len(motion))
            prefix = islice(cycle(motion), warmup)
            timing_frames = (timing_frames[0], *prefix, *queries)
        timed = _paired(g, eager, graph, timing_frames, timing_mask, warmup, iters, target, initial)
        return dict(size=size, batch=1, objects=objects, k_mem=16, dtype=str(dtype), parity=row,
                    state_bytes=initial, state_bytes_constant=True, seed=seed, timing_seed=timing_seed,
                    controller=controller, initial_query_shifts_px=list(_SHIFTS_PX[:2]), horizons=horizons,
                    **_dispatch(eager, graph), **timed)


def _audit_controllers(g, device):
    """Always audit the baseline and two-slot specializations, independent of the timed policy."""
    provider = g._provider()
    phys = torch.arange(14, device=device).view(1, 14)
    step = torch.tensor([[*range(100, 1201, 100), 1201, 1202]], device=device)
    qual = torch.ones_like(step, dtype=torch.float32)
    now = step.new_tensor([1203])
    expected = {}
    for recent in (0, 2):
        plan, kernel = provider._launch_age_plan(step, phys, qual, step >= 0, now, qual.new_ones(1),
                                                 .12, protect_recent=recent)
        victim = provider._compute_kv_evict_idx_int64(
            policy="transformed_age_qual", fifo_valid=(step >= 0)[:, None], fifo_step=step[:, None],
            prompt_step=step.new_zeros((1, 1)), cur_step=now, fifo_qual=qual[:, None], protect_recent=recent)
        keep = phys[:, :13] + (phys[:, :13] >= victim).long()
        if not torch.equal(plan["keep"], keep) or (int(victim) >= 12) != (recent == 0):
            raise RuntimeError(f"age planner parity failed for protect_recent={recent}")
        expected[hashlib.sha256(kernel.asm["ptx"].encode()).hexdigest()] = recent
    return _check_age_ptx(g.audit_sm103a(), expected)


def _check_age_ptx(audit, expected):
    for row in audit:
        if row["kernel"] == "_g28b2_age_plan_kernel" and row["ptx_sha256"] in expected:
            row["protect_recent"] = expected[row["ptx_sha256"]]
    if {r["protect_recent"] for r in audit if "protect_recent" in r} != {0, 2}:
        raise RuntimeError("missing protect_recent PTX specialization")
    return audit


def _environment():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("G63B certification requires Blackwell SM103")
    import triton

    device = torch.device("cuda", torch.cuda.current_device())
    return device, dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                        torch=str(torch.__version__), triton=triton.__version__, cuda=torch.version.cuda)


@contextmanager
def _cpu_threads():
    # The T=16 reference uses tiny 64x64 inputs, even on a large GB300 host.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, threads))
        yield
    finally:
        torch.set_num_threads(threads)


def _validated_controller_overrides(overrides):
    normalized = dict(overrides)
    for key, value in overrides.items():
        flag = "--g63b-" + key.replace("_", "-")
        if key in _CONTROLLER_CHOICES:
            if not isinstance(value, str) or value not in _CONTROLLER_CHOICES[key]:
                raise ValueError(f"{flag} must be one of {_CONTROLLER_CHOICES[key]}")
        elif key in _CONTROLLER_FLOATS:
            if type(value) not in (int, float) or not 0. <= value <= 1. or not math.isfinite(value):
                raise ValueError(f"{flag} must be finite and in [0, 1]")
            normalized[key] = float(value) + 0.0
        elif key in _CONTROLLER_BOOLS:
            if type(value) is not bool:
                raise ValueError(f"{flag} must be a boolean")
        else:
            raise ValueError(f"unsupported controller override: {key}")
    return normalized


def _controller_overrides(args) -> dict[str, Any]:
    keys = (*_CONTROLLER_CHOICES, *_CONTROLLER_FLOATS, *_CONTROLLER_BOOLS)
    overrides = {key: value for key in keys if (value := getattr(args, "g63b_" + key, None)) is not None}
    return _validated_controller_overrides(overrides)


def _validated_qm_rms(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("--max-qm-state-rms must be finite and positive")
    return float(value) + 0.0


def _max_qm_state_rms(args):
    value = getattr(args, "max_qm_state_rms", None)
    return _MAX_QM_STATE_RMS if value is None else _validated_qm_rms(value)


def _controller_provenance(g, recent, *, controller_overrides=None, **policies):
    g._provider()._validate_protect_recent(recent, 14)
    controller = dict(g.FULL_CONTROLLER, protect_recent=recent)
    if controller_overrides:
        controller.update(_validated_controller_overrides(controller_overrides))
    if "max_qm_state_rms" in policies:
        policies["max_qm_state_rms"] = _validated_qm_rms(policies["max_qm_state_rms"])
    config = dict(k_mem=16, controller=controller, **policies)
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return dict(config, config_hash=hashlib.sha256(encoded).hexdigest())


def certify(args):
    controller_overrides = _controller_overrides(args)
    max_qm_rms = _max_qm_state_rms(args)
    if args.iters < _MIN_ITERS:
        raise ValueError(f"certification requires at least {_MIN_ITERS} timed queries per arm")
    path = args.ckpt.expanduser().resolve(strict=True)
    src = _source(args.pr2i_root)
    with _release(src) as g, _cpu_threads():
        hashes = files_sha256(g, src, path)
        ckpt = _Checkpoint.load(path, hashes["checkpoint"], args.which)
        cpu = _build_student(g, ckpt, args.preset)
        expected = cpu.state_dict()
        extras = ckpt.extra_tensor_paths(expected)
        missing = ckpt.missing_tensor_paths(expected)
        # Report missing/extra tensors below, otherwise reject malformed
        # siblings before inspecting runtime policies or loading weights.
        if not extras and not missing:
            for prefix, state in ckpt._state_mappings().items():
                g._validate_state_schema(state, expected, ".".join(prefix) or "state_dict")
        policy = g._checkpoint_dustbin(ckpt.payload, ckpt.state) or g._module_dustbin(cpu.config)
        serialized_rope = g._checkpoint_u1_rope(ckpt.payload, ckpt.state)
        rope_policy = g._effective_u1_rope_policy(cpu)
        overrides = {key: value for key in ("u1_ref_hw", "dustbin_ref_tokens")
                     if (value := getattr(args, key, None)) is not None}
        # Audit the original checkpoint first. In particular, bare weights
        # need their original config when wrapped for the native evaluator.
        effective_rope = (g._u1_rope_settings(True, overrides["u1_ref_hw"])
                          if "u1_ref_hw" in overrides else rope_policy)
        effective_dustbin = (g._dustbin_settings(True, overrides["dustbin_ref_tokens"])
                             if "dustbin_ref_tokens" in overrides else policy)
        policies = dict(u1_rope_policy=effective_rope, dustbin_policy=effective_dustbin)
        max_qm_override = getattr(args, "max_qm_state_rms", None)
        deployment = bool(controller_overrides) or max_qm_override is not None
        config = policies.copy() if serialized_rope is not None or overrides or deployment else {}
        if max_qm_override is not None:
            config["max_qm_state_rms"] = max_qm_rms
        provenance = _controller_provenance(g, args.g63b_protect_recent,
                                            controller_overrides=controller_overrides, **config)
        ablations = g._checkpoint_ablations(ckpt.state)
        checkpoint = dict(path=str(path), checkpoint_sha256=ckpt.sha256, which=ckpt.which,
                          requested_which=args.which, state_key=ckpt.key, preset=cpu.config.preset_name,
                          dustbin=policy, ablations=ablations, u1_rope_policy=rope_policy,
                          tensors=len(ckpt.state), extra_tensors=len(extras), extra_tensor_paths=extras,
                          missing_tensor_paths=missing)
        report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                      commit=_PR2I, g63b_base_commit=_G63B, g63b_version=g._VERSION, source=str(src),
                      allow_live_repo=True, seed=g._SEED, checkpoint=checkpoint, provenance=provenance,
                      require_active_qm=args.require_active_qm, passed=False, policy_overrides=overrides,
                      **policies,
                      full_window_atol=args.full_window_atol, full_window_rtol=args.full_window_rtol)
        if controller_overrides:
            report["deployment_policy_overrides"] = controller_overrides
        if "max_qm_state_rms" in config:
            report["max_qm_state_rms"] = max_qm_rms
        # Preserve the audit result even when strict loading would reject the
        # selected state itself. Never strip unexpected tensors to make it fit.
        if extras or missing:
            return report
        cpu.load_state_dict(ckpt.state, strict=True)
        _check_weights(g, cpu, ckpt.state, policy, ablations, rope_policy)
        device, env = _environment()
        with _evaluator(g._eval_path(src)) as ev:
            student, meta, native = _load_eval(ev, ckpt, cpu, device)
            _check_weights(g, student, ckpt.state, policy, ablations, rope_policy)
            if overrides:
                for model in (cpu, student):
                    g.apply_u1_rope_and_dustbin_policy(model, **overrides)
                policy, rope_policy = effective_dustbin, effective_rope
            smoke = _infer_video(ev, student, meta)
        checkpoint.update(parameters=sum(p.numel() for p in student.parameters()),
                          build_vos_model_strict=True, eval_vos_streaming_strict=True,
                          eval_original_file=native, eval_ckpt_sha256=meta["ckpt_sha256"],
                          rgb_norm=meta["ckpt_rgb_norm"], tf32_mode=meta["tf32_mode"], infer_video=smoke)
        causal = {str(k): _causal_window(g, cpu, k, args.full_window_atol, args.full_window_rtol)
                  for k in (1, 2)}
        _check_weights(g, cpu, ckpt.state, policy, ablations, rope_policy)
        if not all(row["passed"] for row in causal.values()):
            return dict(report, environment=env, causal_window=causal)
        del cpu
        bench, full = {}, {}
        # Keep the stabilized FIFO baseline fixed across deployment overrides.
        fifo = dict(kv_policy="fifo", protect_recent=0, quality_mode="occ_fg_conf", qm_vis_gate=True,
                    qm_prompt_alpha=g.FULL_CONTROLLER["qm_prompt_alpha"])
        g._provider().reset_runtime_compiled_manifest()
        for results, controller in ((bench, fifo), (full, provenance["controller"])):
            for size, target in ((512, args.min_fps_512), (1024, args.min_fps_1024)):
                results[str(size)] = _stream_case(g, student, size, torch.bfloat16, warmup=args.warmup,
                                                  iters=args.iters, target=target, controller=controller,
                                                  rgb_norm=meta["ckpt_rgb_norm"], max_qm_rms=max_qm_rms)
        fp32 = _stream_case(g, student, 512, torch.float32)
        isolation = (provenance["controller"] if controller_overrides.get("area_rescue")
                     or controller_overrides.get("anchor_warp_min_dice") else None)
        multi = _stream_case(g, student, 1024, torch.bfloat16, objects=2, controller=isolation,
                             rgb_norm=meta["ckpt_rgb_norm"])
        audit = _audit_controllers(g, device)
        names = {r["kernel"] for r in audit}
        # The FIFO baseline stages KV even when the full arm disables pooling or zero-copy.
        if not {"_g28b2_age_plan_kernel", "_g28b2_fa3d_kv_prep_stage_bhld_kernel"} <= names:
            raise RuntimeError("missing controller PTX")
        if ablations["gdn2_l5_soft_occ_freeze"]:
            missing = {"_g28b2_gdn2_occ_freeze_kernel", "_g28b2_gdn2_occ_commit_kernel"} - names
            if missing:
                raise RuntimeError(f"missing occupancy freeze PTX for {sorted(missing)}")
        if ablations["qm_absent_null_sink"] and "_g28b2_qm_absent_sink_blend_kernel" not in names:
            raise RuntimeError("missing QM sink blend PTX")
        _check_weights(g, student, ckpt.state, policy, ablations, rope_policy)
        if files_sha256(g, src, path) != hashes:
            raise RuntimeError("source or checkpoint changed during certification")
        checkpoint["weights_unchanged"] = True
        qm_active = bool(bench["512"]["parity"]["qm"]["graph"]["qm_active"]
                         and full["512"]["parity"]["qm"]["graph"]["qm_active"])
        fps_passed = all(row["passed"] for row in (*bench.values(), *full.values()))
        translated = (provenance["controller"]["kv_policy"] == "transformed_age_qual"
                      or provenance["controller"].get("anchor_warp_min_dice"))
        warmup_note = " (translated poses for the full controller)" if translated else ""
        return dict(report, environment=env,
                    causal_window=causal, fp32_parity=fp32, k2_parity=multi,
                    qm_active=qm_active,
                    qm_probe="Both 512 BF16 K=1 graphs compare query 2 logits with and without query 1 "
                             "carry on translations of a visible prompt.",
                    timing=f"After a visible prompt, warmup{warmup_note} and "
                           "verification of 14 occupied slots, CUDA events time the same independent "
                           "queries including input copies for both policies.",
                    full_controller=full, ptx_audit=audit,
                    warmup=args.warmup, iters=args.iters, bench=bench,
                    passed=fps_passed and (qm_active is True or not args.require_active_qm))


def _write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            json.dump(report, handle, allow_nan=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    if __package__:
        from .run_g63b_eval_vos_streaming import _add_policy_args
    else:
        from run_g63b_eval_vos_streaming import _add_policy_args
    _add_policy_args(parser)
    # Reuse the shared converters and SetOnce action, including across spellings.
    for name in ("u1-ref-hw", "dustbin-ref-tokens"):
        original = parser._option_string_actions["--" + name]
        parser.add_argument("--g63b-" + name, dest=original.dest, action=type(original),
                            type=original.type, metavar=original.metavar, help=original.help)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--which", choices=("auto", "ema", "raw"), default="auto", help="weight selection")
    parser.add_argument("--pr2i-root", type=Path, help="Walnut checkout or src directory")
    parser.add_argument("--g63b-protect-recent", type=int, choices=range(14), default=0,
                        help="newest dynamic slots protected from transformed-age eviction")
    for key, choices in _CONTROLLER_CHOICES.items():
        parser.add_argument("--g63b-" + key.replace("_", "-"), choices=choices, default=None)
    for key in _CONTROLLER_FLOATS:
        parser.add_argument("--g63b-" + key.replace("_", "-"), type=float, default=None)
    for key in _CONTROLLER_BOOLS:
        parser.add_argument("--g63b-" + key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-qm-state-rms", type=float, default=None,
                        help=f"override the long-horizon QM state RMS limit of {_MAX_QM_STATE_RMS}")
    parser.add_argument("--warmup", type=int, default=32, help="untimed steps per arm")
    parser.add_argument("--iters", type=int, default=_MIN_ITERS, help="timed queries per arm")
    parser.add_argument("--min-fps-512", type=float, default=250., help="minimum graph FPS in each order at 512")
    parser.add_argument("--min-fps-1024", type=float, default=100., help="minimum graph FPS in each order at 1024")
    parser.add_argument("--full-window-atol", type=float, default=_FULL_WINDOW_ATOL,
                        help="absolute tolerance for FP32 full-window vs streaming logits")
    parser.add_argument("--full-window-rtol", type=float, default=_FULL_WINDOW_RTOL,
                        help="relative tolerance times each full-window head's peak absolute logit")
    parser.add_argument("--preset", help="G63B preset (required for bare state dicts)")
    parser.add_argument("--require-active-qm", action=argparse.BooleanOptionalAction, default=True,
                        help="require the QM-K2 carry to affect query 2")
    parser.add_argument("--fail-on-gate", action="store_true", help="exit 1 after writing a failed gate")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.warmup < 14:
        parser.error("warmup must fill 14 slots")
    if not all(math.isfinite(v) and v >= 0 for v in (args.min_fps_512, args.min_fps_1024)):
        parser.error("minimum FPS must be finite and nonnegative")
    if not all(math.isfinite(v) and v >= 0 for v in (args.full_window_atol, args.full_window_rtol)):
        parser.error("full-window tolerances must be finite and nonnegative")
    out = args.out_json.expanduser()
    if out.resolve() == args.ckpt.expanduser().resolve():
        parser.error("--out-json would overwrite --ckpt")
    try:
        _controller_overrides(args)
        _max_qm_state_rms(args)
        report = certify(args)
        _write_json(out, report)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(f"{'PASS' if report['passed'] else 'FAIL'}  {out}")
    return int(args.fail_on_gate and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
