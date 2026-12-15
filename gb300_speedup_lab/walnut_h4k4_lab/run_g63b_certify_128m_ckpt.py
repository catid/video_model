"""Certify an exported G62 SlimB+IC2 QM-K2 checkpoint with G63B v2.

Run this file directly with --ckpt student.pt --out-json cert.json and
--pr2i-root /path/to/walnut. Auto prefers EMA, then raw weights. Wrapped
checkpoints must load directly in the PR-2I evaluator. Bare state dicts
require --preset and use a temporary evaluator checkpoint.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import torch


_WAVE = "G66B-Run-G63B-Certify-128M-Ckpt-Runner"
_VERSION = "v4"
_FULL_WINDOW_ATOL = 5e-4
_FULL_WINDOW_RTOL = 1e-4
_G63B = "093578e32a61e36b69fd08a1290152e2763d9dd0"
_G63B_SHA = "372b762031d893177e0782da15fcb79951dd283e8c536e31783f372c2bd23614"
_PR2I = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_LAB = _MODULE.parent
_TESTS = _LAB / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_LIVE = _REPO.parent / "cache/tmp_g63b/sim_live_walnut_pr2i"
_STATE_KEYS = {"ema_state_dict": "ema", "model_state_dict": "raw", "state_dict": "raw"}


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _source(root):
    if root is None:
        spec = importlib.util.find_spec("second_opt")
        if spec and spec.origin:
            return Path(spec.origin).resolve().parents[1]
        root = next((p for p in (_LIVE, Path("/home/catid/second")) if p.is_dir()),
                    _REPO.parent / "cache/walnut_pr2i_src")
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

        if g._VERSION != "v2" or g._COMMIT != _PR2I or _sha(Path(g.__file__)) != _G63B_SHA:
            raise RuntimeError("expected G63B v2 at 093578e for PR-2I b920b5e")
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


def _select_state(ckpt, which):
    """Select one state without stripping training heads or retrying a bad EMA."""
    if not isinstance(ckpt, Mapping):
        raise ValueError("expected a checkpoint mapping")
    if (which in ("auto", "raw") and ckpt and _STATE_KEYS.keys().isdisjoint(ckpt)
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
        items = value.items() if isinstance(value, Mapping) else enumerate(value)
        for key, child in items:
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
        return {(key,): state for key in _STATE_KEYS
                if isinstance(state := self.payload.get(key), Mapping)}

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
    return model.eval().requires_grad_(False)


def _check_weights(g, model, state):
    """Catch loader casts that lose information and any subsequent in-place updates."""
    actual = model.state_dict()
    if actual.keys() != state.keys():
        raise RuntimeError("model and checkpoint keys differ")
    for name, original in state.items():
        value = actual[name].cpu()
        if not g._bitwise(value, original.to(value.dtype)) or not g._bitwise(value.to(original.dtype), original):
            raise RuntimeError(f"checkpoint weight changed at {name}")


def _load_eval(ev, ckpt, student, device):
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
        model, meta = ev.load_streaming_model(
            path, which=ckpt.which, device=device, hyena_backend="triton" if device.type == "cuda" else "pytorch")
        if (meta["which"] != ckpt.which or meta["ckpt_sha256"] != sha
                or meta["model_preset"] != student.config.preset_name):
            raise RuntimeError("evaluator loaded a different checkpoint, preset or weight selection")
    return model.requires_grad_(False), meta, native


@torch.no_grad()
def _infer_video(ev, model, meta):
    """Exercise the native strict adapter on disk-backed RGB and one prompt."""
    import numpy as np
    from PIL import Image

    device = next(model.parameters()).device
    size = 64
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
    """G63B's FIFO checks, with QM activity measured even for unopened gates."""
    engine = stream._engine
    if (int(engine.step_t) != count + 1 or len(engine.gdn2_states) != 2 or len(engine.kv_banks) != 4
            or not all(torch.isfinite(t).all() and t.count_nonzero() for t in engine.gdn2_states.values())):
        raise RuntimeError("missing or stale temporal state")
    for bank in engine.kv_banks.values():
        if bank.L0 != bank.L or bank.buf_k.size(2) != 16 * bank.L or bank.buf_k.shape != bank.buf_v.shape:
            raise RuntimeError("wrong KV bank geometry")
        if count >= 14:
            history = torch.arange(count - 13, count + 1, device=stream.device)
            if not torch.equal(bank.step, history.expand_as(bank.step)):
                raise RuntimeError("wrong KV history after wraparound")

    # _qm_probe replays query 2 with only the carried query state suppressed.
    # This intervention is on stream state, never on the model's parameters.
    first, change, effect = probe
    if engine.qm_state is None or first.shape != engine.qm_state.shape:
        raise RuntimeError("missing QM state")
    last = (engine.qm_state.float() - first.float()).abs().amax((1, 2))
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
    # Keep G63B v2's independent native reference, prefix sequence and all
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
        # A detected sync raises inside _measure. Only a completed, guarded
        # loop can certify the absence of syncs.
        metrics.update(cpu_gpu_syncs=int(not metrics["sync_debug"]),
                       replay_allocations=metrics["allocator_deltas"]["allocation.all.allocated"],
                       state_bytes=graph.state_breakdown(), passed=metrics["fps"] >= target)
        pair.update(order=list(order), speedup=metrics["fps"] / pair["eager"]["fps"])
        pairs[direction] = pair
    ms = {arm: statistics.fmean(pair[arm]["ms_per_frame"] for pair in pairs.values()) for arm in arms}
    return dict(paired=pairs, warmup=warmup, iters=iters, target_fps=target,
                eager_fps=1000 / ms["eager"], g63b_fps=1000 / ms["g63b"], speedup=ms["eager"] / ms["g63b"],
                passed=all(pair["g63b"]["passed"] for pair in pairs.values()))


@torch.no_grad()
def _stream_case(g, student, size, dtype, objects=1, *, warmup=0, iters=0, target=None):
    device = next(student.parameters()).device
    seed = g._SEED + size if target is not None else g._SEED
    frames, mask = g._video(size, max(64, warmup + iters), dtype, objects, device, seed)

    def open_stream(graph):
        return closing(g.build_pr2i_128m_o1_cudagraph_streamer(
            student, k_mem=16, dtype=dtype, cuda_graph=graph, allow_live_repo=True))

    with open_stream(False) as eager, open_stream(True) as graph:
        graph.reset(frames[0], mask)
        graph.step(frames[1])
        initial = graph.state_breakdown()
        parity = g.g62._bind(g._parity.__wrapped__, _ring_check=_ring_check)
        row = _check_parity(parity(eager, graph, frames, mask), dtype)
        if initial["total_bytes"] <= 0 or row["state_bytes"] != initial:
            raise RuntimeError("recurrent state size changed during parity/reset")
        if target is None:
            return row
        timed = _paired(g, eager, graph, frames[:1 + warmup + iters], mask, warmup, iters, target, initial)
        return dict(size=size, batch=1, objects=objects, k_mem=16, dtype=str(dtype), parity=row,
                    state_bytes=initial, state_bytes_constant=True, seed=seed, **timed)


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


def certify(args):
    path = args.ckpt.expanduser().resolve(strict=True)
    src = _source(args.pr2i_root)
    with _release(src) as g, _cpu_threads():
        hashes = files_sha256(g, src, path)
        ckpt = _Checkpoint.load(path, hashes["checkpoint"], args.which)
        cpu = _build_student(g, ckpt, args.preset)
        expected = set(cpu.state_dict())
        extras = ckpt.extra_tensor_paths(expected)
        missing = ckpt.missing_tensor_paths(expected)
        checkpoint = dict(path=str(path), checkpoint_sha256=ckpt.sha256, which=ckpt.which,
                          requested_which=args.which, state_key=ckpt.key, preset=cpu.config.preset_name,
                          tensors=len(ckpt.state), extra_tensors=len(extras), extra_tensor_paths=extras,
                          missing_tensor_paths=missing)
        report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                      commit=_PR2I, g63b_commit=_G63B, g63b_version=g._VERSION, source=str(src),
                      allow_live_repo=True, seed=g._SEED, checkpoint=checkpoint,
                      require_active_qm=args.require_active_qm, passed=False,
                      full_window_atol=args.full_window_atol, full_window_rtol=args.full_window_rtol)
        # Preserve the audit result even when strict loading would reject the
        # selected state itself. Never strip unexpected tensors to make it fit.
        if extras or missing:
            return report
        if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in ckpt.state.items()):
            raise ValueError(f"{ckpt.key} must map names to tensors")
        cpu.load_state_dict(ckpt.state, strict=True)
        device, env = _environment()
        _check_weights(g, cpu, ckpt.state)
        with _evaluator(g._eval_path(src)) as ev:
            student, meta, native = _load_eval(ev, ckpt, cpu, device)
            _check_weights(g, student, ckpt.state)
            smoke = _infer_video(ev, student, meta)
        checkpoint.update(parameters=sum(p.numel() for p in student.parameters()),
                          build_vos_model_strict=True, eval_vos_streaming_strict=True,
                          eval_original_file=native, eval_ckpt_sha256=meta["ckpt_sha256"],
                          rgb_norm=meta["ckpt_rgb_norm"], tf32_mode=meta["tf32_mode"], infer_video=smoke)
        causal = {str(k): _causal_window(g, cpu, k, args.full_window_atol, args.full_window_rtol)
                  for k in (1, 2)}
        _check_weights(g, cpu, ckpt.state)
        if not all(row["passed"] for row in causal.values()):
            return dict(report, environment=env, causal_window=causal)
        del cpu
        bench = {}
        for size, target in ((512, args.min_fps_512), (1024, args.min_fps_1024)):
            bench[str(size)] = _stream_case(g, student, size, torch.bfloat16, warmup=args.warmup,
                                            iters=args.iters, target=target)
        fp32 = _stream_case(g, student, 512, torch.float32)
        multi = _stream_case(g, student, 128, torch.bfloat16, objects=2)
        _check_weights(g, student, ckpt.state)
        if files_sha256(g, src, path) != hashes:
            raise RuntimeError("source or checkpoint changed during certification")
        checkpoint["weights_unchanged"] = True
        qm_active = bench["512"]["parity"]["qm"]["graph"]["qm_active"]
        fps_passed = all(row["passed"] for row in bench.values())
        return dict(report, environment=env,
                    causal_window=causal, fp32_parity=fp32, k2_parity=multi,
                    qm_active=qm_active,
                    qm_probe="512 BF16 K=1 graph, query 2 with and without query 1 carry",
                    timing="CUDA events around step including input copy. Each arm resets after warmup.",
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--which", choices=("auto", "ema", "raw"), default="auto", help="weight selection")
    parser.add_argument("--pr2i-root", type=Path, help="Walnut checkout or src directory")
    parser.add_argument("--warmup", type=int, default=32, help="untimed steps per arm")
    parser.add_argument("--iters", type=int, default=128, help="timed queries per arm")
    parser.add_argument("--min-fps-512", type=float, default=225., help="minimum graph FPS in each order at 512")
    parser.add_argument("--min-fps-1024", type=float, default=85., help="minimum graph FPS in each order at 1024")
    parser.add_argument("--full-window-atol", type=float, default=_FULL_WINDOW_ATOL,
                        help="absolute tolerance for FP32 full-window vs streaming logits")
    parser.add_argument("--full-window-rtol", type=float, default=_FULL_WINDOW_RTOL,
                        help="relative tolerance times each full-window head's peak absolute logit")
    parser.add_argument("--preset", help="G63B preset (required for bare state dicts)")
    parser.add_argument("--require-active-qm", action=argparse.BooleanOptionalAction, default=True,
                        help="require the QM-K2 carry to affect query 2")
    parser.add_argument("--fail-on-gate", action="store_true", help="exit 1 after writing a failed gate")
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iters < 2:
        parser.error("warmup must be nonnegative and the QM probe needs at least two iterations")
    if not all(math.isfinite(v) and v >= 0 for v in (args.min_fps_512, args.min_fps_1024)):
        parser.error("minimum FPS must be finite and nonnegative")
    if not all(math.isfinite(v) and v >= 0 for v in (args.full_window_atol, args.full_window_rtol)):
        parser.error("full-window tolerances must be finite and nonnegative")
    out = args.out_json.expanduser()
    if out.resolve() == args.ckpt.expanduser().resolve():
        parser.error("--out-json would overwrite --ckpt")
    try:
        report = certify(args)
        _write_json(out, report)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(f"{'PASS' if report['passed'] else 'FAIL'}  {out}")
    return int(args.fail_on_gate and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
