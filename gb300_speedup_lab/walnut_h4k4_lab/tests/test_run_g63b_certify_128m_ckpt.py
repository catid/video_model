"""G66B checkpoint tests, with optional GPU1 dustbin parity coverage."""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

with pytest.MonkeyPatch.context() as _imports:
    _cache = Path(__file__).resolve().parents[4] / "cache"
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(_cache / "walnut_pr2k_src/src"))
    _imports.setattr(torch.cuda, "is_available", lambda: False)
    _imports.setattr(torch.cuda, "device_count", lambda: 0)
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as runner


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch, request):
    if "dustbin_device" in request.fixturenames:
        return
    monkeypatch.setenv("SECOND_HYENA_OWNED_CUDA_BUILD", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialization in CPU test"))
    monkeypatch.setattr(runner, "_audit_controllers", lambda g, device: [
        dict(kernel="_g28b2_age_plan_kernel"), dict(kernel="_g28b2_fa3d_kv_prep_stage_bhld_kernel"),
        dict(kernel="_g28b2_gdn2_occ_freeze_kernel"), dict(kernel="_g28b2_gdn2_occ_commit_kernel"),
        dict(kernel="_g28b2_qm_absent_sink_blend_kernel")])


def test_source_prefers_explicit_then_importable_then_patched_mirror(tmp_path, monkeypatch):
    second = tmp_path / "second"
    package = second / "src/second_opt"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda _: spec)
    assert runner._source(None) == second / "src"
    mirror = _cache / "walnut_pr2k_src"
    assert runner._source(mirror) == mirror / "src"
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda _: None)
    assert runner._source(None) == mirror / "src"


@pytest.mark.parametrize("keys,request_kind,chosen,kind", [
    (["ema_state_dict", "model_state_dict", "state_dict"], "auto", "ema_state_dict", "ema"),
    (["model_state_dict", "state_dict"], "auto", "model_state_dict", "raw"),
    (["state_dict"], "auto", "state_dict", "raw"),
    (["ema_state_dict", "model_state_dict"], "raw", "model_state_dict", "raw"),
    (["state_dict"], "raw", "state_dict", "raw"),
    (["ema_state_dict"], "ema", "ema_state_dict", "ema"),
])
def test_weight_selection_round_trip(tmp_path, keys, request_kind, chosen, kind):
    path = tmp_path / "student.pt"
    torch.save({key: {"weight": torch.tensor(i)} for i, key in enumerate(keys)}, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    which, key, state = runner._select_state(ckpt, request_kind)
    assert (which, key) == (kind, chosen)
    assert state is ckpt[chosen] and state["weight"].item() == keys.index(chosen)


@pytest.mark.parametrize("key,kind", [("model_state_dict", "ema"), ("ema_state_dict", "raw")])
def test_no_silent_fallback(key, kind):
    with pytest.raises(ValueError, match="weights"):
        runner._select_state({key: {"weight": torch.ones(1)}}, kind)
    with pytest.raises(ValueError, match="ema_state_dict"):
        runner._select_state({"ema_state_dict": {}, "model_state_dict": {"weight": torch.ones(1)}}, "auto")


@pytest.mark.parametrize("name", ["writer_aux.conv.weight", "module.writer_aux.proj.bias",
                                  "student.g54.head", "G54_aux.weight"])
def test_training_tensors_are_reported_without_stripping(tmp_path, name):
    state = {"ok": torch.zeros(1), name: torch.ones(1)}
    path = tmp_path / "student.pt"
    torch.save({"model_state_dict": state, name: state[name]}, path)
    ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
    assert ckpt.extra_tensor_paths({"ok"}) == [f"model_state_dict.{name}", name]
    assert name in ckpt.state


def _tiny_student(*args):
    student = torch.nn.Linear(1, 1, bias=False)
    student.config = SimpleNamespace(preset_name="preset")
    return student


@pytest.fixture
def checkpoint_cli(tmp_path, monkeypatch):
    path, out = tmp_path / "student.pt", tmp_path / "cert.json"
    monkeypatch.setattr(runner, "_build_student", _tiny_student)
    monkeypatch.setattr(runner, "_environment", lambda: pytest.fail("invalid checkpoint reached GPU setup"))

    def run(payload, which="auto", *, passed=False):
        torch.save(dict(payload, model_preset="preset"), path)
        code = runner.main(["--ckpt", str(path), "--out-json", str(out), "--which", which, "--fail-on-gate"])
        assert code == (0 if passed else 1)
        report = json.loads(out.read_text())
        assert report["version"] == "v6.2" and report["passed"] is passed
        assert ("bench" in report) is passed
        return report["checkpoint"]

    return run


@pytest.mark.parametrize("request_kind,chosen,kind", [
    ("auto", "ema_state_dict", "ema"),
    ("ema", "ema_state_dict", "ema"),
    ("raw", "model_state_dict", "raw"),
])
def test_clean_dual_checkpoint_passes(checkpoint_cli, monkeypatch, request_kind, chosen, kind):
    payload = dict(ema_state_dict={"weight": torch.ones(1, 1)},
                   model_state_dict={"weight": torch.zeros(1, 1)})

    def load(filename, *, which, **kwargs):
        assert which == kind
        model = _tiny_student()
        model.load_state_dict(payload[chosen], strict=True)
        return model, dict(which=which, ckpt_sha256=runner._sha(filename), model_preset="preset",
                           ckpt_rgb_norm="imagenet", tf32_mode="fp32_strict")

    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
    monkeypatch.setattr(runner, "_evaluator", lambda _: nullcontext(SimpleNamespace(load_streaming_model=load)))
    monkeypatch.setattr(runner, "_infer_video", lambda *_: {})
    monkeypatch.setattr(runner, "_causal_window", lambda *_: {"passed": True})
    monkeypatch.setattr(runner, "_stream_case", lambda *a, **k: dict(
        passed=True, parity={"qm": {"graph": {"qm_active": True}}}))
    cert = checkpoint_cli(payload, request_kind, passed=True)
    assert (cert["which"], cert["state_key"]) == (kind, chosen)
    assert cert["extra_tensors"] == 0 and cert["extra_tensor_paths"] == []
    assert cert["missing_tensor_paths"] == []


@pytest.mark.parametrize("fifo,full", [(True, True), (False, True), (True, False)])
def test_certify_requires_active_qm_in_both_512_graphs(tmp_path, monkeypatch, fifo, full):
    path = tmp_path / "student.pt"
    student = _tiny_student()
    torch.save(dict(model_state_dict=student.state_dict()), path)
    meta = dict(ckpt_sha256=runner._sha(path), ckpt_rgb_norm="imagenet", tf32_mode="fp32_strict")
    monkeypatch.setattr(runner, "_build_student", lambda *_: student)
    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
    monkeypatch.setattr(runner, "_evaluator", lambda _: nullcontext())
    monkeypatch.setattr(runner, "_load_eval", lambda *_: (student, meta, True))
    monkeypatch.setattr(runner, "_infer_video", lambda *_: {})
    monkeypatch.setattr(runner, "_causal_window", lambda *_: {"passed": True})

    def stream_case(g, model, size, dtype, *, controller=None, **kwargs):
        if controller is None:
            return {}
        assert kwargs["rgb_norm"] == "imagenet" and controller["qm_vis_gate"]
        active = size == 512 and {"fifo": fifo, "transformed_age_qual": full}[controller["kv_policy"]]
        return dict(passed=True, parity={"qm": {"graph": {"qm_active": active}}})

    monkeypatch.setattr(runner, "_stream_case", stream_case)
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", "unused", "--require-active-qm"])
    report = runner.certify(args)
    assert report["bench"]["512"]["parity"]["qm"]["graph"]["qm_active"] is fifo
    assert report["full_controller"]["512"]["parity"]["qm"]["graph"]["qm_active"] is full
    assert report["qm_active"] is (fifo and full)
    assert report["passed"] is (fifo and full)


@pytest.mark.parametrize("case,paths", [
    ("nested", ["g54_export.writer_aux.proj.weight", "g54_export.history.0.0.other"]),
    ("unselected", ["model_state_dict.writer_aux.proj.bias"]),
    ("alias", ["optimizer_state_dict.weight"]),
    ("selected", ["ema_state_dict.writer_aux.proj.weight"]),
])
def test_extra_tensors_fail_cli_gate(checkpoint_cli, case, paths):
    state = {"weight": torch.ones(1, 1)}
    payload = dict(ema_state_dict=state)
    if case == "nested":
        payload["g54_export"] = {"writer_aux": {"proj": {"weight": torch.ones(1)}},
                                 "history": [({"other": torch.zeros(1)},)]}
    elif case == "unselected":
        payload["model_state_dict"] = dict(state, **{"writer_aux.proj.bias": torch.zeros(1)})
    elif case == "alias":
        payload["model_state_dict"] = payload["optimizer_state_dict"] = state
    else:
        state["writer_aux"] = {"proj.weight": torch.ones(1)}
    cert = checkpoint_cli(payload)
    assert cert["which"] == "ema"
    assert cert["extra_tensors"] == len(paths) > 0
    assert cert["extra_tensor_paths"] == paths


@pytest.mark.parametrize("key", ["model_state_dict", "state_dict"])
def test_incomplete_sibling_fails_before_gpu_setup(checkpoint_cli, key):
    cert = checkpoint_cli({"ema_state_dict": {"weight": torch.ones(1, 1)}, key: {}})
    assert cert["extra_tensors"] == 0
    assert cert["missing_tensor_paths"] == [f"{key}.weight"]


@pytest.mark.parametrize("container", [set, frozenset])
def test_set_tensor_fails_before_gpu_setup(checkpoint_cli, container):
    cert = checkpoint_cli(dict(ema_state_dict={"weight": torch.ones(1, 1)},
                               history=container([torch.zeros(1)])))
    assert cert["extra_tensors"] == 1
    assert cert["extra_tensor_paths"] == ["history.0"]


@pytest.mark.parametrize("metadata,preset,error", [
    ({"model_preset": "preset", "model_config": {"preset_name": "other"}}, None, "conflicting"),
    ({"model_preset": "preset"}, "other", "conflicting"),
    ({"model_preset": "preset", "args": {"model_preset": "other"}}, None, "conflicting"),
    ({"model_preset": "", "model_config": {"preset_name": "preset"}}, None, "empty"),
    ({"model_config": {"preset_name": "  "}}, None, "empty"),
    ({"model_config": {}, "model_preset": None}, None, "missing"),
    ({"model_config": [], "model_preset": "preset"}, None, "mapping"),
])
def test_bad_metadata_fails_closed(metadata, preset, error):
    with pytest.raises(ValueError, match=error):
        runner._model_config(SimpleNamespace(_PRESET="preset"),
                             SimpleNamespace(payload=metadata, key="model_state_dict"), preset)


@pytest.mark.parametrize("metadata", [
    {"model_config": {"preset_name": "preset"}},
    {"model_preset": "preset", "model_config": {}},
    {"args": {"model_preset": "preset"}},
])
def test_sparse_metadata_always_verifies_original_file(tmp_path, metadata):
    path = tmp_path / "weights.pt"
    torch.save(dict(metadata, model_state_dict={"w": torch.ones(1)}), path)
    ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
    runner._model_config(SimpleNamespace(_PRESET="preset"), ckpt, None)
    student = SimpleNamespace(config=SimpleNamespace(preset_name="preset"))
    digest = ckpt.sha256

    def load(filename, *, which, **kwargs):
        assert filename == path and which == "raw"
        return torch.nn.Identity(), dict(ckpt_sha256=digest, which=which, model_preset="preset")

    ev = SimpleNamespace(load_streaming_model=load)
    _, meta, native = runner._load_eval(ev, ckpt, student, torch.device("cpu"))
    assert native and meta["ckpt_sha256"] == runner._sha(path)
    digest = "wrong"
    with pytest.raises(RuntimeError, match="different checkpoint"):
        runner._load_eval(ev, ckpt, student, torch.device("cpu"))


def test_evaluator_rejects_non_native_alias_without_repackaging(tmp_path):
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": {"w": torch.ones(1)}, "model_preset": "preset"}, path)
    ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
    src = runner._source(None)
    with runner._release(src) as g, runner._evaluator(g._eval_path(src)) as ev:
        with pytest.raises(KeyError, match="model_state_dict"):
            runner._load_eval(ev, ckpt, None, torch.device("cpu"))
    assert runner._sha(path) == ckpt.sha256


@pytest.mark.parametrize("passed,flag,code", [(True, True, 0), (False, False, 0), (False, True, 1)])
def test_cli_fps_exit_after_writing(monkeypatch, tmp_path, passed, flag, code):
    path = tmp_path / "cert.json"
    report = {"version": "v6.2", "passed": passed, "stale_sections": []}

    def certify(args):
        assert (args.warmup, args.iters, args.which) == (32, 512, "auto")
        assert (args.min_fps_512, args.min_fps_1024) == (250., 100.)
        assert (args.full_window_atol, args.full_window_rtol) == (5e-4, 1e-4)
        assert args.pr2i_root == tmp_path and args.preset is None
        assert args.require_active_qm is True
        return report

    monkeypatch.setattr(runner, "certify", certify)
    argv = ["--ckpt", "student.pt", "--out-json", str(path), "--pr2i-root", str(tmp_path)]
    assert runner.main(argv + (["--fail-on-gate"] if flag else [])) == code
    assert json.loads(path.read_text()) == report


def test_cli_guards_checkpoint_and_gates(tmp_path):
    path = tmp_path / "student.pt"
    path.write_bytes(b"unchanged")
    alias = tmp_path / "report.json"
    alias.symlink_to(path)
    for args in (["--out-json", str(alias)], ["--out-json", "cert.json", "--min-fps-512", "nan"],
                 ["--out-json", "cert.json", "--full-window-atol", "-1"],
                 ["--out-json", "cert.json", "--full-window-rtol", "inf"]):
        with pytest.raises(SystemExit) as exc:
            runner.main(["--ckpt", str(path), *args])
        assert exc.value.code == 2
    assert path.read_bytes() == b"unchanged"


def test_write_is_atomic_and_cleans_up_failures(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "cert.json"
    runner._write_json(path, {"old": True})
    replace = runner.os.replace
    seen = []

    def inspect(stage, dest):
        assert stage.parent == dest.parent == path.parent
        assert stage != path and dest == path
        assert json.loads(dest.read_text()) == {"old": True}
        assert json.loads(stage.read_text()) == {"new": True}
        seen.append(stage)
        if len(seen) == 1:
            raise OSError("replace failed")
        replace(stage, dest)

    monkeypatch.setattr(runner.os, "replace", inspect)
    with pytest.raises(ValueError):
        runner._write_json(path, {"nan": float("nan")})
    with pytest.raises(OSError, match="replace failed"):
        runner._write_json(path, {"new": True})
    assert list(path.parent.iterdir()) == [path]
    runner._write_json(path, {"new": True})
    assert len(seen) == 2 and json.loads(path.read_text()) == {"new": True}
    assert list(path.parent.iterdir()) == [path]


@torch.no_grad()
def _scaled_logits(g):
    # Use signed peak logits from the actual trained export when available.
    # Keep the regression runnable on hosts without the half-GB checkpoint.
    path = _cache / "g62_trained_student_128m.pt"
    if not path.exists():
        return 10 * torch.tensor([-0.85, 0.11, 1.70])
    with runner._cpu_threads():
        ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
        model = runner._build_student(g, ckpt, None)
        model.load_state_dict(ckpt.state, strict=True)
        frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=g._SEED)
        output = model(frames, prompt, return_aux=False)
        heads = [output[k].flatten() for k in g._LOGITS]
        return 10 * torch.stack([v[v.abs().argmax()] for v in heads])


@pytest.mark.parametrize("drift,passed", [(2.6e-4, True), (1e-2, False)])
def test_trained_scale_window_gate(tmp_path, monkeypatch, drift, passed):
    """Exercise the CLI gate and all 15 causal cuts with a controlled FP32 drift."""
    path, out = tmp_path / "scaled.pt", tmp_path / "cert.json"
    student = _tiny_student()
    torch.save(dict(model_state_dict=student.state_dict()), path)
    with runner._release(runner._source(None)) as g:
        logits = _scaled_logits(g)

        def forward(x, masks, return_aux):
            return {k: logits[i].expand(x.size(0), 16, 1) for i, k in enumerate(g._LOGITS)}

        def stream(model, *, cuda_graph):
            def query(frame, *args):
                return {k: (logits[i] + (drift if i == 1 else 0.)).expand(1, 1, model.objects)
                        for i, k in enumerate(g._LOGITS)}
            return nullcontext(SimpleNamespace(reset=query, step=query))

        def probe(stream, frame, prompt, queries):
            student.objects = prompt.shape[1]

        student.forward = forward
        monkeypatch.setattr(g, "PR2ICUDAGraph128MStreamer", stream)
        monkeypatch.setattr(g, "_qm_probe", probe)
        monkeypatch.setattr(runner, "_ring_check", lambda *_: {})
        monkeypatch.setattr(runner, "_build_student", lambda *_: student)
        monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
        monkeypatch.setattr(runner, "_evaluator", lambda _: nullcontext())
        meta = dict(ckpt_sha256=runner._sha(path), ckpt_rgb_norm="minus1_1", tf32_mode="fp32_strict")
        monkeypatch.setattr(runner, "_load_eval", lambda *_: (student, meta, True))
        monkeypatch.setattr(runner, "_infer_video", lambda *_: {})
        monkeypatch.setattr(runner, "_stream_case", lambda *a, **k: dict(
            passed=True, parity={"qm": {"graph": {"qm_active": True}}}))
        args = ["--ckpt", str(path), "--out-json", str(out), "--fail-on-gate"]
        assert runner.main(args) == int(not passed)
        report = json.loads(out.read_text())
        assert report["passed"] is passed
        for row in report["causal_window"].values():
            assert row["passed"] is passed and row["future_frame_max_abs"] == 0
            assert row["max_abs"]["occ_logits"] == pytest.approx(drift, abs=1e-7)
            assert row["ref_max_abs"] == dict(zip(g._LOGITS, logits.abs().tolist(), strict=True))
            assert row["max_rel"]["occ_logits"] == pytest.approx(drift / float(logits[1].abs()), abs=1e-6)
        if passed:
            assert runner.main(args + ["--full-window-atol=0", "--full-window-rtol=0"]) == 1
            assert not json.loads(out.read_text())["passed"]

            def leaky(x, masks, return_aux):
                out = forward(x, masks, return_aux)
                out["mask_logits"] = out["mask_logits"] + 1e-4 * x[0, -1, 0, 0, 0]
                return out

            student.forward = leaky
            with pytest.raises(RuntimeError, match="future-frame leakage"):
                runner._causal_window(g, student, 1, atol=1., rtol=1.)


def test_relative_allowance_is_per_head():
    full = dict(mask=torch.tensor(-10.), occ=torch.tensor(0.))
    errors = torch.tensor([[1.4e-3, 0.]])
    assert runner._window_metrics(errors, full, 5e-4, 1e-4)["passed"]
    assert not runner._window_metrics(errors.flip(1), full, 5e-4, 1e-4)["passed"]
    with pytest.raises(RuntimeError, match="nonfinite"):
        runner._window_metrics(errors.fill_(float("nan")), full, 5e-4, 1e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_strict_parity_includes_qm_and_reset(dtype):
    row = dict(frames=64, replays=64, graph_count=15, persistent_reset=True, cross_video_max_abs=0.,
               max_abs={"mask_logits": 1e-5}, qm_state_max_abs=0.)
    with pytest.raises(RuntimeError, match="parity"):
        runner._check_parity(row, dtype)
    row["max_abs"]["mask_logits"] = 0.
    assert runner._check_parity(row, dtype)["tolerance"] == 0.
    for key in ("qm_state_max_abs", "cross_video_max_abs"):
        with pytest.raises(RuntimeError, match="parity"):
            runner._check_parity(dict(row, **{key: 1e-8}), dtype)


@pytest.mark.parametrize("failure", ["create", "reset", "step"])
def test_error_closes_every_constructed_stream(failure):
    closed = []
    model = torch.nn.Linear(1, 1)

    def build(student, *, k_mem, dtype, cuda_graph, allow_live_repo):
        assert student is model and k_mem == 16 and allow_live_repo
        if cuda_graph and failure == "create":
            raise RuntimeError(failure)

        def fail(*args):
            raise RuntimeError(failure)

        return SimpleNamespace(close=lambda: closed.append(cuda_graph),
                               reset=fail if failure == "reset" else lambda *_: None, step=fail)

    g = SimpleNamespace(_SEED=1, _video=lambda *_: ((1, 2), 0),
                        build_pr2i_128m_o1_cudagraph_streamer=build)
    with pytest.raises(RuntimeError, match=failure):
        runner._stream_case(g, model, 512, torch.bfloat16)
    assert closed == ([False] if failure == "create" else [True, False])


@pytest.mark.parametrize("iters", [2, 511])
def test_short_benchmark_cannot_certify(tmp_path, iters, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--ckpt", "student.pt", "--out-json", str(tmp_path / "cert.json"),
                     "--iters", str(iters)])
    assert exc.value.code == 2
    assert "at least 512" in capsys.readouterr().err


def test_profiler_scope_counters_and_missing_launches():
    def event(name, start, end=0):
        return SimpleNamespace(name=name, time_range=SimpleNamespace(start=start, end=end))

    trace = [event("cudaDeviceSynchronize", 1), event(runner._REPLAY_SCOPE, 2, 10),
             event("cudaGraphLaunch", 3), event("cudaMemcpyAsync", 4), event("Memcpy DtoD", 5),
             event("cudaGraphLaunch", 6), event("cudaDeviceSynchronize", 10)]
    assert runner._replay_counts(trace, 2)["host_syncs"] == 0
    with pytest.raises(RuntimeError, match="incomplete"):
        runner._replay_counts(trace, 3)
    with pytest.raises(RuntimeError, match="scope"):
        runner._replay_counts([], 2)
    trace.extend([event("cudaStreamSynchronize", 7), event("cudaDeviceSynchronize", 8),
                  event("cudaMemcpyAsync", 9), event("Memcpy DtoH (Device -> Pageable)", 11)])
    assert runner._replay_counts(trace, 2)["host_syncs"] == 3


@pytest.mark.parametrize("fault", ["slow", "alloc", "sync", "invalid_sync", "profile", "state", "replay", None])
def test_paired_requires_both_directions_and_static_replay(fault, monkeypatch):
    calls = []
    eager = SimpleNamespace(_outputs={})
    state = dict(total_bytes=128)
    graph = SimpleNamespace(_outputs={}, state_breakdown=lambda: {} if fault == "state" else state)
    frames = (torch.empty(1, 3, 16, 16),) * 161
    monkeypatch.setattr(runner, "_profile_replay", lambda *_: dict(host_syncs=int(fault == "profile")))

    def measure(stream, video, mask, warmup, iters):
        assert video is frames and (warmup, iters) == (32, 128)
        calls.append(stream is graph)
        fps = 224 if fault == "slow" and len(calls) == 3 else 226
        sync_debug = "off" if fault == "invalid_sync" else fault != "sync"
        return dict(fps=fps, ms_per_frame=1000 / fps, sync_debug=sync_debug,
                    median_ms=4., p95_ms=5., median_fps=250., p95_fps=260.,
                    replays=127 if fault == "replay" else 128,
                    allocator_deltas={"allocation.all.allocated": int(fault == "alloc")})

    g = SimpleNamespace(_measure=measure, g62=SimpleNamespace(_bind=lambda fn, **_: fn),
                        _gate=lambda *_: None, _delta=lambda *_: None)
    if fault in ("alloc", "sync", "invalid_sync", "profile", "state", "replay"):
        with pytest.raises(RuntimeError, match="non-static"):
            runner._paired(g, eager, graph, frames, None, 32, 128, 225., state)
    else:
        row = runner._paired(g, eager, graph, frames, None, 32, 128, 225., state)
        assert calls == [False, True, True, False]
        assert row["passed"] is (fault is None)
        assert row["paired"]["fwd"]["g63b"]["passed"]
        for pair in row["paired"].values():
            assert pair["g63b"]["sync_debug"] is True and pair["g63b"]["cpu_gpu_syncs"] == 0


def test_normalize_minus1_1():
    frame = torch.tensor([-2., 0., 2.], dtype=torch.bfloat16).view(1, 1, 1, 3).expand(1, 3, 1, 3)
    assert runner._normalize_minus1_1(frame, "minus1_1") is frame
    unit = torch.tensor([0., .5, 1.]).expand_as(frame)
    torch.testing.assert_close(runner._normalize_minus1_1(frame, "none"), unit)
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    torch.testing.assert_close(runner._normalize_minus1_1(frame, "imagenet"), (unit - mean) / std)
    with pytest.raises(ValueError, match="unsupported rgb_norm: 'unknown'"):
        runner._normalize_minus1_1(frame, "unknown")


@pytest.mark.parametrize("objects", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_visible_prompt(objects, dtype):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    args = (g, 32, dtype, objects, "cpu", 1234)
    frame, mask = runner._visible_prompt(*args)
    assert frame.shape == (1, 3, 32, 32) and frame.dtype == dtype and frame.is_contiguous()
    assert mask.shape == (1, objects, 32, 32) and mask.dtype == torch.float32 and mask.is_contiguous()
    assert frame.untyped_storage().nbytes() == frame.nbytes
    repeat, repeat_mask = runner._visible_prompt(*args)
    assert torch.equal(frame, repeat) and torch.equal(mask, repeat_mask)
    rgb = frame[0].float()
    background = rgb[:, ~mask[0].bool().any(0)].mean(1)
    for obj in mask[0].bool():
        assert obj.any()
        assert (rgb[:, obj].mean(1) - background).max() > .5
    raw, expected_mask, _ = g.g62.procedural_batch(1, 32, objects, seed=1234, device="cpu")
    assert torch.equal(frame, raw[:, 0].to(dtype)) and torch.equal(mask, expected_mask)
    unit, unit_mask = runner._visible_prompt(*args, rgb_norm="none")
    assert torch.equal(mask, unit_mask) and torch.equal(unit, ((raw[:, 0] + 1) * .5).to(dtype))


@pytest.mark.parametrize("gap", [4, 20])
def test_parity_clip_keeps_seeded_noise_between_motion_bursts(gap):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    original, _ = g._video(16, 2048, torch.float32, 1, "cpu", g._SEED + 16)
    frames = runner._parity_clip(original, gap)
    assert len(frames) == 2049 and frames[0] is original[0]
    assert torch.equal(frames[1], frames[0].roll(1, -1))
    assert torch.equal(frames[2], frames[0].roll(2, -1))
    # Independent queries retain their original positions and pixel values.
    poses = [frames[0].roll(dx, -1) for dx in range(-2, 3)]
    returns, last = [], 0
    for i, frame in enumerate(frames[1:], 1):
        if torch.equal(frame, original[i]):
            continue
        assert any(torch.equal(frame, pose) for pose in poses)
        if i > last + 1:
            assert i - last > gap
            returns.append(i)
        last = i
    assert len(returns) > 14 and returns[-1] > 2000


@pytest.mark.parametrize("controller,target", [
    (None, None), ({"qm_vis_gate": True}, None), ({"kv_policy": "fifo"}, 100.),
])
def test_stream_case_prompt_and_seeded_queries(monkeypatch, controller, target):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    size, dtype, gap = 16, torch.float32, 20
    state = dict(total_bytes=4)
    seen = {}

    def stream(*args, **kwargs):
        return SimpleNamespace(_engine=SimpleNamespace(cfg=SimpleNamespace(mem_min_gap=gap)),
                               reset=lambda *_: None, step=lambda *_: None, close=lambda: None,
                               state_breakdown=lambda: state)

    def parity(eager, graph, frames, mask):
        seen["parity"] = frames, mask
        return dict(state_bytes=state, frames=64, replays=64, graph_count=15, persistent_reset=True,
                    cross_video_max_abs=0., max_abs={"mask_logits": 0.}, qm_state_max_abs=0.)

    def paired(g, eager, graph, frames, mask, warmup, iters, target, initial):
        seen["timing"] = frames, mask
        assert (warmup, iters) == (14, 32)
        return {}

    monkeypatch.setattr(g, "build_pr2i_128m_o1_cudagraph_streamer", stream)
    monkeypatch.setattr(g, "_parity", SimpleNamespace(__wrapped__=parity))
    monkeypatch.setattr(runner, "_long_parity", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "_paired", paired)
    monkeypatch.setattr(runner, "_dispatch", lambda *_: {})
    options = {} if target is None else dict(warmup=14, iters=32, rgb_norm="imagenet")
    runner._stream_case(g, _tiny_student(), size, dtype, controller=controller, target=target, **options)

    seed = g._SEED if target is None else g._SEED + size
    expected, prompt_mask = g._video(size, 64 if target is None else 2048, dtype, 1, "cpu", seed)
    if controller is not None:
        norm = options.get("rgb_norm", "minus1_1")
        prompt, prompt_mask = runner._visible_prompt(g, size, dtype, 1, "cpu", seed, norm)
        expected = runner._parity_clip((prompt, *expected[1:]), gap)
    frames, mask = seen["parity"]
    assert torch.equal(mask, prompt_mask) and torch.equal(torch.stack(frames), torch.stack(expected))
    if target is not None:
        frames, mask = seen["timing"]
        prompt, prompt_mask = runner._visible_prompt(g, size, dtype, 1, "cpu", 1234, "imagenet")
        original, _ = g._video(size, 14 + 32, dtype, 1, "cpu", 1234)
        assert torch.equal(frames[0], prompt) and torch.equal(mask, prompt_mask)
        assert torch.equal(torch.stack(frames[1:]), torch.stack(original[1:]))


def test_absent_student_warmup_and_protected_replacements(monkeypatch):
    """Score actual pixels and run G28's CPU admission and eviction code on both arms."""
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    provider = g._provider()
    controller = dict(g.FULL_CONTROLLER, protect_recent=2)
    state = dict(total_bytes=128)
    size, requested, iters = 16, 14, 512

    class Stream:
        def __init__(self, student, *, k_mem, dtype, cuda_graph, allow_live_repo, **policy):
            assert policy == controller and policy["min_commit_qual"] == .12
            cfg = provider.G28B2StreamConfig(k_mem=k_mem, **{
                k: v for k, v in policy.items() if k != "pool_kv"})
            banks = {i: provider._G28B2KVBankBHLD(cap_dyn=k_mem - 2) for i in range(4)}
            for bank in banks.values():
                prompt = torch.zeros(1, 1, 4, 1, dtype=dtype)
                bank.stage_t0(prompt, prompt)
                bank.ensure_allocated(1, 1, 1, 1, torch.device("cpu"), dtype)
            self._engine = SimpleNamespace(cfg=cfg, kv_banks=banks, qm_state=torch.zeros(1, 1, 1))
            self.fifo_step = banks[0].step
            self.replays = 0

        def reset(self, frame, mask):
            # Admit only one early pose (dx=+2, first seen at tick 2 <= min_gap)
            # to verify the warmup budget still saturates all 14 slots strictly after min_gap.
            self.motion_poses = [frame.roll(dx, -1) for dx in range(-2, 3)]
            self.admit_poses = [frame.roll(2, -1)]
            self.tick, self.commits, self.noise = 0, [], []
            for bank in self._engine.kv_banks.values():
                bank.reset_inplace()

        def step(self, frame):
            self.tick += 1
            self.replays += 1
            in_motion = any(torch.equal(frame, pose) for pose in self.motion_poses)
            visible = any(torch.equal(frame, pose) for pose in self.admit_poses)
            engine = self._engine
            cfg = engine.cfg
            engine._last_q = torch.tensor([.75 if visible else .01])
            # Also require a strict gap, even after the prompt.
            last = self.commits[-1] if self.commits else 0
            plan = engine.kv_banks[0].plan_commit(
                engine._last_q, torch.tensor([self.tick]), policy=cfg.kv_policy,
                min_gap=cfg.mem_min_gap, num_key=cfg.num_key, min_commit_qual=cfg.min_commit_qual,
                zero_copy=cfg.zero_copy_kv, protect_recent=cfg.protect_recent,
                admissible=torch.tensor([self.tick - last > cfg.mem_min_gap]))
            for bank in engine.kv_banks.values():
                bank.pending = True
                bank.apply_commit_inplace(plan)
            if self.fifo_step[0, -1] == self.tick:
                assert visible and self.tick - last > cfg.mem_min_gap
                self.commits.append(self.tick)
            if not in_motion:
                self.noise.append(self.tick)
                assert not plan["accept"].item()
            elif not visible:
                assert not plan["accept"].item()
            return dict.fromkeys(g._LOGITS, engine._last_q)

        def state_breakdown(self):
            return state

        def close(self):
            pass

    def paired(g, eager, graph, frames, mask, warmup, count, target, initial):
        # _long_parity has just run. Check rejections both before and after saturation.
        assert eager.commits == graph.commits and len(graph.commits) > 14
        assert eager.noise == graph.noise and len(graph.noise) > 1024
        assert graph.noise[0] < graph.commits[13] < graph.noise[-1] < 2049
        assert graph.commits[-1] > 1024
        replacements = len(graph.commits) - 14

        original, _ = g._video(size, requested + iters, torch.float32, 1, "cpu", 1234)
        prompt, prompt_mask = runner._visible_prompt(g, size, torch.float32, 1, "cpu", 1234)
        assert torch.equal(mask, prompt_mask) and torch.equal(frames[0], prompt)
        assert count == iters and len(frames) == 1 + warmup + iters
        assert torch.equal(torch.stack(frames[warmup+1:]), torch.stack(original[requested+1:]))
        for stream in (eager, graph):
            stream.reset(frames[0], mask)
            for frame in frames[1:warmup+1]:
                stream.step(frame)
            assert len(stream.commits) >= 14 and not stream.noise
            assert not torch.equal(frames[1], frames[0])
            assert all(bank.valid.all() for bank in stream._engine.kv_banks.values())
            history = stream.fifo_step.clone()
            for frame in frames[warmup+1:]:
                stream.step(frame)
                assert torch.equal(stream.fifo_step, history)
            assert len(stream.noise) == iters
        assert eager.commits == graph.commits
        return dict(warmup=warmup, iters=count, expected_replacements=replacements)

    parity = dict(state_bytes=state, frames=64, replays=64, graph_count=15, persistent_reset=True,
                  cross_video_max_abs=0., max_abs={"mask_logits": 0.}, qm_state_max_abs=0.)
    monkeypatch.setattr(g, "build_pr2i_128m_o1_cudagraph_streamer", Stream)
    monkeypatch.setattr(g, "_parity", SimpleNamespace(__wrapped__=lambda *_: parity))
    monkeypatch.setattr(runner, "_paired", paired)
    monkeypatch.setattr(runner, "_dispatch", lambda *_: {})
    row = runner._stream_case(g, _tiny_student(), size, torch.float32, warmup=requested,
                              iters=iters, target=100., controller=controller)
    assert row["controller"] == controller and row["initial_query_shifts_px"] == [1, 2]
    assert row["horizons"]["2048"]["kv_slots_stored"] == 15
    assert row["horizons"]["2048"]["protected_replacements"] == row["expected_replacements"]


@pytest.fixture
def qm_stream(monkeypatch):
    """Run G63B's actual parity/reset and carry probe on small CPU stand-ins."""
    student = torch.nn.Module()
    student.qm_refiner = torch.nn.ParameterDict({"out_gate": torch.ones(1), "delta_gates": torch.ones(2)})
    student.eval().requires_grad_(False)
    closed = []

    class Stream:
        device = torch.device("cpu")

        def __init__(self, model, *, dtype, cuda_graph, **kwargs):
            self._student, self.dtype, self.replays = model, dtype, 0
            self.vis_gate = kwargs.get("qm_vis_gate", False)
            self.gdn2_gluon_calls, self.gdn2_wave6_calls = 2, 0
            self._graphs = [object() for _ in range(15)] if cuda_graph else []
            state = torch.zeros(1, 1, 1)
            buf = torch.zeros(1, 1, 16)
            bank = SimpleNamespace(L=1, L0=1, buf_k=buf, buf_v=buf, step=torch.arange(51, 65))
            cfg = SimpleNamespace(kv_policy="fifo", asym_kv_mode="match_causal_full", mem_min_gap=4)
            self._engine = SimpleNamespace(cfg=cfg,
                                           qm_state=state, _anchor_ptr_sig=state.data_ptr,
                                           gdn2_states=dict.fromkeys(range(2), torch.ones(1)),
                                           kv_banks=dict.fromkeys(range(4), bank))

            self._engines = (self._engine,)
            self.logical_frames = 1

        def _pointers_now(self):
            return self._engine._anchor_ptr_sig()

        def output(self):
            state = self._engine.qm_state
            return dict(occ_logits=state, mask_logits=state[..., None, None], qm_coarse_logits=state[..., None, None])

        def reset(self, frame, mask):
            self.foreground = mask[0, 0].bool()
            self._engine.step_t = 1
            self._engine.qm_state.fill_(frame.flatten()[0])
            return self.output()

        def step(self, frame):
            self.replays += int(bool(self._graphs))
            self._engine.step_t += 1
            if self.vis_gate:
                # A small shift retains foreground contrast, unlike rolled white noise.
                rgb = frame[0].float()
                contrast = rgb[:, self.foreground].mean(1) - rgb[:, ~self.foreground].mean(1)
                if contrast.max() < .5:
                    return self.output()
            self._engine.qm_state.add_(self._student.qm_refiner.delta_gates[0])
            return self.output()

        def state_breakdown(self):
            return dict(total_bytes=4)

        def close(self):
            closed.append(bool(self._graphs))

    with runner._release(runner._source(None)) as g:
        monkeypatch.setattr(g, "build_pr2i_128m_o1_cudagraph_streamer", Stream)
        yield g, student, closed


def test_active_carry_uses_state_only_and_replays_borrowed_outputs(qm_stream):
    g, student, closed = qm_stream
    snapshot = {k: v.clone() for k, v in student.state_dict().items()}
    row = runner._stream_case(g, student, 16, torch.bfloat16)
    assert row["qm"]["graph"]["qm_active"] and row["qm"]["eager"]["qm_active"]
    assert row["cross_video_max_abs"] == 0 and row["replays"] == 64
    assert closed == [True, False]
    runner._check_weights(g, student, snapshot)
    bad = dict(snapshot, **{"qm_refiner.out_gate": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="weight changed"):
        runner._check_weights(g, student, bad)


def test_absent_calibrated_qm_requires_visible_prompt_and_live_gates(qm_stream, monkeypatch):
    g, student, _ = qm_stream

    def probe():
        row = runner._stream_case(g, student, 32, torch.bfloat16, controller={"qm_vis_gate": True})
        assert row["qm"]["graph"] == row["qm"]["eager"]
        return row["qm"]["graph"]

    def noise_prompt(g, size, dtype, objects, device, seed, rgb_norm):
        frames, mask = g._video(size, 64, dtype, objects, device, seed)
        return frames[0], mask

    with monkeypatch.context() as patch:
        patch.setattr(runner, "_visible_prompt", noise_prompt)
        noise = probe()
    assert not noise["qm_active"] and noise["delta_gates_nonzero"] == 2
    assert noise["suppressed_logits_max_abs"] == {"qm_coarse_logits": [0.], "mask_logits": [0.]}
    visible = probe()
    assert visible["qm_active"] and all(v[0] > 0 for v in visible["suppressed_logits_max_abs"].values())
    student.qm_refiner.delta_gates.zero_()
    frozen = probe()
    assert not frozen["qm_active"] and frozen["delta_gates_nonzero"] == 0


def test_bare_requires_preset_and_cannot_supply_ema(tmp_path):
    path = tmp_path / "bare.pt"
    torch.save({"weight": torch.ones(1)}, path)
    ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
    with pytest.raises(ValueError, match="requires --preset"):
        runner._model_config(SimpleNamespace(_PRESET="preset"), ckpt, None)
    with pytest.raises(ValueError, match="no ema"):
        runner._select_state(ckpt.payload, "ema")
    for invalid in ({}, {"w": torch.ones(1), "step": 1}, {"model_state_dict": torch.ones(1)}):
        with pytest.raises(ValueError):
            runner._select_state(invalid, "raw")


@pytest.mark.parametrize("which,active,flags", [
    pytest.param("auto", True, [], id="auto-active-qm-pass"),
    pytest.param("raw", False, ["--no-require-active-qm"], id="raw-frozen-qm-override"),
])
def test_bare_323_tensor_strict_load_and_qm_gate(tmp_path, monkeypatch, which, active, flags):
    path, out = tmp_path / "bare.pt", tmp_path / "cert.json"
    src = runner._source(None)

    @torch.no_grad()
    def stream_case(g, student, size, dtype, **kwargs):
        if kwargs.get("target") is not None:
            assert kwargs["controller"]["protect_recent"] == 0
        # Substitute a real CPU carry probe for the 512 BF16 graph probe.
        if size != 512 or dtype != torch.bfloat16:
            return dict(passed=True)
        frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=g._SEED)
        with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=False) as stream:
            probe = g._qm_probe(stream, frames[:, 0], prompt, frames[:, 1:3].unbind(1))
            qm = runner._ring_check(stream, 2, probe)
        return dict(passed=True, parity={"qm": {"graph": qm}})

    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {"test": True}))
    monkeypatch.setattr(runner, "_stream_case", stream_case)
    monkeypatch.setattr(runner, "_causal_window", lambda *_: {"passed": True})
    monkeypatch.setattr(runner, "_infer_video", lambda *_: {})
    with runner._release(src) as g, runner._cpu_threads(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(66)
        model = g._student("cpu", 512).eval().requires_grad_(False)
        if active:
            model.qm_refiner.delta_gates.fill_(0.1)
            model.qm_refiner.out_gate.fill_(0.1)
        assert len(model.state_dict()) == 323
        torch.save(model.state_dict(), path)
        del model
        digest = runner._sha(path)
        assert runner.main(["--ckpt", str(path), "--out-json", str(out), "--which", which,
                            "--preset", g._PRESET, "--fail-on-gate", *flags]) == 0
    report = json.loads(out.read_text())
    assert report["passed"] and report["qm_active"] is active
    assert report["require_active_qm"] is (not flags)
    cert = report["checkpoint"]
    assert cert["which"] == "raw" and cert["requested_which"] == which and cert["state_key"] is None
    assert cert["tensors"] == 323 and cert["extra_tensors"] == 0 and cert["weights_unchanged"]
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"]
    assert not cert["eval_original_file"] and cert["eval_ckpt_sha256"] != digest
    assert cert["checkpoint_sha256"] == digest == runner._sha(path)


def test_pinned_cpu_student_strict_load_smoke_and_frozen_qm_fails(tmp_path, monkeypatch):
    """Run both real loaders, infer_video and all causal cuts. Stub only the GPU work."""
    src = runner._source(None)
    path, out = tmp_path / "student.pt", tmp_path / "cert.json"
    calls = []

    def stream_case(g, student, size, dtype, objects=1, **kwargs):
        calls.append((size, dtype, objects, kwargs.get("target")))
        if kwargs.get("target") is not None:
            controller = kwargs["controller"]
            assert controller["protect_recent"] == (0 if controller["kv_policy"] == "fifo" else 2)
        assert not student.training and not any(t.requires_grad for t in student.parameters())
        assert not student.qm_refiner.delta_gates.count_nonzero()
        assert not student.qm_refiner.out_gate.count_nonzero()
        return dict(passed=True, parity={"qm": {"graph": {"qm_active": False}}})

    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {"test": True}))
    monkeypatch.setattr(runner, "_stream_case", stream_case)
    with runner._release(src) as g, runner._cpu_threads(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(66)
        model = g._student("cpu", 64).eval().requires_grad_(False)
        torch.save(dict(model_preset=g._PRESET, model_config=model.config.to_dict(),
                        g3_qm_cfg=model.qm_refiner.cfg.to_dict(), rgb_norm=g.g62.RGB_NORM,
                        g54_export={"extra_tensors": 0}, ema_state_dict=model.state_dict()), path)
        del model
        hashes = runner.files_sha256(g, src, path)
        assert hashes["g63b"] == runner._G63B_SHA
        assert hashes["run_g63b_eval"] == runner._sha(runner._LAB / "run_g63b_eval_vos_streaming.py")
        assert hashes["tests"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        assert hashes["module"] == runner._sha(runner._MODULE)
        assert hashes.items() >= g.g62._STAGE3_PINS.items()
        assert runner.main(["--ckpt", str(path), "--out-json", str(out), "--pr2i-root", str(src.parent),
                            "--g63b-protect-recent", "2", "--min-fps-512", "231", "--min-fps-1024", "99", "--fail-on-gate"]) == 1
    assert calls == [(512, torch.bfloat16, 1, 231.), (1024, torch.bfloat16, 1, 99.),
                     (512, torch.bfloat16, 1, 231.), (1024, torch.bfloat16, 1, 99.),
                     (512, torch.float32, 1, None), (1024, torch.bfloat16, 2, None)]
    report = json.loads(out.read_text())
    assert report["provenance"] == runner._controller_provenance(g, 2)
    assert report["policy_overrides"] == {}
    assert report["u1_rope_policy"] == report["checkpoint"]["u1_rope_policy"] == g._u1_rope_settings(True, (4, 4))
    assert report["dustbin_policy"] == report["checkpoint"]["dustbin"]
    assert all(row["passed"] for row in report["bench"].values())
    assert report["require_active_qm"] and not report["qm_active"]
    assert not report["passed"] and report["version"] == "v6.2" and report["stale_sections"] == []
    assert report["files_sha256"] == hashes and report["allow_live_repo"]
    cert = report["checkpoint"]
    assert cert["checkpoint_sha256"] == cert["eval_ckpt_sha256"] == hashes["checkpoint"] == runner._sha(path)
    assert cert["eval_original_file"] and cert["which"] == "ema" and cert["weights_unchanged"]
    assert cert["dustbin"] == dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024)
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"] and cert["extra_tensors"] == 0
    assert cert["infer_video"]["predicted_frames"] == [1, 2]
    for k in (1, 2):
        row = report["causal_window"][str(k)]
        assert row["objects"] == k and row["suffix_cuts"] == 15 and row["future_frame_max_abs"] == 0.
        assert not row["qm"]["qm_active"] and row["qm"]["delta_gates_nonzero"] == 0


def test_certify_base_commit_and_g63b_sha():
    assert runner._G63B_SHA == runner._sha(runner._LAB / "g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103.py")
    assert runner._G63B.startswith("093578e")


@pytest.mark.parametrize("gluon,wave", [(0, 0), (1000, 1)])
def test_bf16_dispatch_must_be_gluon(gluon, wave):
    arm = SimpleNamespace(dtype=torch.bfloat16, gdn2_gluon_calls=gluon, gdn2_wave6_calls=wave,
                          logical_frames=4, _engines=(None,))
    with pytest.raises(RuntimeError, match="GDN2 dispatch"):
        runner._dispatch(arm, arm)


def test_trained_controller_policy_and_source_pin():
    with runner._release(runner._source(None)) as g:
        assert g._VERSION == "v3" and runner._VERSION == "v6.2"
        assert g.FULL_CONTROLLER == dict(protect_recent=0, kv_policy="transformed_age_qual", quality_mode="occ_fg_conf",
                                         min_commit_qual=.12, qm_prompt_alpha=.0625, qm_vis_gate=True,
                                         ic2_dyn_decay=.94, ic2_slot_aligned=True, mf_delayed_rel=True,
                                         pool_kv=True, zero_copy_kv=True)


@pytest.mark.parametrize("api,counter", [
    ("cuStreamSynchronize", "stream_syncs"),
    ("cuStreamSynchronize_ptsz", "stream_syncs"),
    ("cuCtxSynchronize", "device_syncs"),
    ("cuEventSynchronize", "event_syncs"),
])
def test_driver_sync_inside_512_launch_trace(api, counter):
    def event(name, start, end=None):
        return SimpleNamespace(name=name, time_range=SimpleNamespace(start=start, end=end))

    events = [event(runner._REPLAY_SCOPE, 1, 515), event(api, 0), event(api, 515)]
    events.extend(event("cudaGraphLaunch", i) for i in range(2, 514))
    assert runner._replay_counts(events, 512)["host_syncs"] == 0
    events.append(event(api, 514))
    counts = runner._replay_counts(events, 512)
    assert counts[counter] == counts["host_syncs"] == 1


def test_kineto_sync_records_include_driver_only_and_deduplicate_runtime():
    def event(name, start, end):
        return SimpleNamespace(name=name, time_range=SimpleNamespace(start=start, end=end))

    trace = [event("Stream Sync", 0, 1), event(runner._REPLAY_SCOPE, 2, 20),
             event("cudaGraphLaunch", 3, 4), event("cudaStreamSynchronize", 5, 10),
             event("cuStreamSynchronize", 6, 9), event("Stream Sync", 7, 8),
             event("Stream Sync", 11, 12), event("Context Sync", 13, 14),
             event("Event Sync", 15, 16), event("Context Sync", 20, 21)]
    counts = runner._replay_counts(trace, 1)
    assert counts["host_syncs"] == 4 and counts["stream_syncs"] == 2
    assert counts["event_syncs"] == counts["device_syncs"] == 1


@pytest.mark.parametrize("arm", ["eager", "graph"])
@pytest.mark.parametrize("gluon,wave", [(0, 0), (6, 0), (8, 1)])
def test_dispatch_rejects_one_bad_arm(arm, gluon, wave):
    streams = {name: SimpleNamespace(dtype=torch.bfloat16, logical_frames=4, _engines=(None,),
                                     gdn2_gluon_calls=8, gdn2_wave6_calls=0) for name in ("eager", "graph")}
    streams[arm].gdn2_gluon_calls = gluon
    streams[arm].gdn2_wave6_calls = wave
    with pytest.raises(RuntimeError, match=f"GDN2 dispatch failure in {arm}"):
        runner._dispatch(**streams)


@pytest.mark.parametrize("fault,reason", [
    ("rms", "qm_state RMS"), ("quality", "nonfinite quality"), ("empty", "empty dynamic"),
    ("drop_early", "empty dynamic KV history through 64"),
    ("drop_middle", "empty dynamic KV history through 512"),
    ("drop_late", "empty dynamic KV history through 2048"),
    ("timestamp", "parity failed"), ("mask_logits", "nonfinite"), ("occ_logits", "nonfinite"),
])
def test_long_parity_rejects_matching_unhealthy_streams(fault, reason):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    class Stream:
        def reset(self, frame, mask):
            self.replays = 0
            banks = {i: SimpleNamespace(step=torch.ones(1, 1, dtype=torch.long),
                                        valid=torch.ones(1, 1, dtype=torch.bool)) for i in range(4)}
            self.fifo_step = banks[0].step
            self._engine = SimpleNamespace(kv_banks=banks, cfg=SimpleNamespace(quality_mode="occ_fg_conf"),
                                           qm_state=torch.ones(1, 1, 1), _last_q=torch.ones(1))

        def step(self, frame):
            self.replays += 1
            bad = self.replays == 4
            self._engine.qm_state.fill_(1e6 if bad and fault == "rms" else 1.)
            self._engine._last_q.fill_(float("nan") if bad and fault == "quality" else 1.)
            drop_at = {"drop_early": 4, "drop_middle": 65, "drop_late": 2047}.get(fault)
            empty = fault == "empty" or self.replays == drop_at
            for i, bank in self._engine.kv_banks.items():
                bank.step.fill_(-1 if empty else 1 + int(bad and i == 3 and fault == "timestamp"))
                bank.valid.fill_(not empty)
            return {k: torch.tensor([float("inf") if bad and k == fault else 0.]) for k in g._LOGITS}

    with pytest.raises(RuntimeError, match=reason):
        runner._long_parity(g, Stream(), Stream(), [None] * 2049, None)


@pytest.mark.parametrize("fault", [None, "simultaneous", "interleaved_aba", "staggered_prompt"])
def test_k2_checks_each_schedule_against_independent_tracks(fault):
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g

    class Stream:
        def __init__(self, role, objects=1):
            self.role, self.resets = role, 0
            self._engines = tuple(SimpleNamespace(qm_state=torch.zeros(1)) for _ in range(objects))
            self._engine = e = self._engines[0]
            e.kv_banks, e.dec_state = {}, SimpleNamespace()
            e._prompt_area_t = e.phi0_in = e.m0_2ch_in = e.phi0_mid = e.m0_2ch_mid = None
            e._anchor_ptr_sig = e.qm_state.data_ptr
            e._materialize_prompt_kv = lambda: None
            e._snapshot_mutable_state = lambda: [(e.qm_state, e.qm_state.clone())]
            self._outputs = {k: torch.zeros(1, 1, objects) for k in g._LOGITS}

        def reset(self, frame, mask):
            self.resets += 1
            self.step_idx = 0
            for i, engine in enumerate(self._engines):
                engine.qm_state.fill_(mask[0, i].item())
            return self.step(frame)

        def step(self, frame):
            self.step_idx += 1
            for i, engine in enumerate(self._engines):
                engine.qm_state.add_(frame + self.step_idx)
                for out in self._outputs.values():
                    out[0, 0, i] = engine.qm_state[0]
            if ((self.role == "pair" and fault == "simultaneous")
                    or (self.role == "shared" and self.resets == 2 and fault == "interleaved_aba")
                    or (self.role == "shared" and self.resets == 4 and fault == "staggered_prompt")):
                if self.step_idx == 2:
                    self._outputs["occ_logits"][..., -1] += 1
            return self._outputs

    args = (g, Stream("pair", 2), Stream("reference"), Stream("shared"), range(6), torch.tensor([[1., 9.]]))
    if fault:
        with pytest.raises(RuntimeError, match=f"{fault} isolation"):
            runner._isolation(*args, delay=2)
    else:
        row = runner._isolation(*args, delay=2)
        assert row["bitwise"] and row["delayed_prompt_frame"] == 2
        assert all(row[f"{case}_max_abs"] == 0 for case in ("simultaneous", "interleaved_aba", "staggered_prompt"))


def test_stream_case_requires_cold_eager_isolation(monkeypatch):
    state = dict(total_bytes=1)
    student = torch.nn.Linear(1, 1)
    calls = []

    def build(model, *, cuda_graph, **kwargs):
        return SimpleNamespace(captured=cuda_graph, reset=lambda *_: None, step=lambda *_: None,
                               close=lambda: None, state_breakdown=lambda: state)

    def isolation(g, pair, reference, shared, frames, mask):
        assert pair.captured == reference.captured == shared.captured
        assert reference is not shared and shared is not pair
        calls.append(shared.captured)
        if not shared.captured:
            raise RuntimeError("interleaved_aba isolation failed")

    monkeypatch.setattr(runner, "_isolation", isolation)
    monkeypatch.setattr(runner, "_arm_dispatch", lambda *_: {})
    parity = dict(state_bytes=state, frames=64, replays=64, graph_count=15, persistent_reset=True,
                  cross_video_max_abs=0., max_abs={"mask_logits": 0.}, qm_state_max_abs=0.)
    g = SimpleNamespace(_SEED=1, _video=lambda *_: ((1, 2), 0),
                        _parity=SimpleNamespace(__wrapped__=lambda *_: parity),
                        g62=SimpleNamespace(_bind=lambda fn, **_: fn),
                        build_pr2i_128m_o1_cudagraph_streamer=build)
    with pytest.raises(RuntimeError, match="interleaved_aba isolation failed"):
        runner._stream_case(g, student, 16, torch.bfloat16, objects=2)
    assert calls == [True, False]


@pytest.fixture(scope="module")
def dustbin_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("ref_tokens", [256, 1024, 4096])
def test_checkpoint_native_dustbin(dustbin_device, size, ref_tokens):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _check_native_dustbin

    with runner._release(runner._source(None)) as g, runner._cpu_threads():
        policy = dict(scale_norm_dustbin=True, dustbin_ref_tokens=ref_tokens)
        config = g._student("cpu", size).config.to_dict()
        payload = dict(model_preset=g._PRESET, model_config=dict(config, **policy))
        ckpt = SimpleNamespace(payload=payload, key="ema_state_dict", state={})
        student = runner._build_student(g, ckpt, None).to(dustbin_device)
        assert g._dustbin_policy(student) == policy
        with g.build_pr2i_128m_o1_cudagraph_streamer(student, allow_live_repo=True) as stream:
            assert stream.dustbin == policy
            _check_native_dustbin(stream._engine, size, ref_tokens)


@pytest.mark.parametrize("invalid", [float("nan"), 0, "on", None])
def test_invalid_dustbin_policy_rejected_before_constructor(invalid):
    with runner._release(runner._source(None)) as g:
        payload = dict(model_preset=g._PRESET, model_config=dict(scale_norm_dustbin=invalid))
        ckpt = SimpleNamespace(payload=payload, key="ema_state_dict", state={})
        with pytest.raises(ValueError, match="scale_norm_dustbin"):
            runner._build_student(g, ckpt, None)


def test_matching_nonfinite_anchor_weight_fails_certification():
    with runner._release(runner._source(None)) as g:
        anchor = torch.nn.Module()
        anchor.register_parameter("dustbin_cos", torch.nn.Parameter(torch.tensor(float("inf"))))
        with pytest.raises(RuntimeError, match="nonfinite.*dustbin_cos"):
            runner._check_weights(g, anchor, {"dustbin_cos": anchor.dustbin_cos.detach().clone()})


def test_age_ptx_requires_both_protection_specializations():
    expected = {"a": 0, "b": 2}
    rows = [dict(kernel="_g28b2_age_plan_kernel", ptx_sha256=sha) for sha in expected]
    with pytest.raises(RuntimeError, match="missing protect_recent"):
        runner._check_age_ptx(rows[:1], expected)
    assert [r["protect_recent"] for r in runner._check_age_ptx(rows, expected)] == [0, 2]


def test_protected_controller_parser_and_provenance():
    parser = runner._parser()
    required = ["--ckpt", "in", "--out-json", "out"]
    with runner._release(runner._source(None)) as g:
        def provenance(*extra):
            args = parser.parse_args([*required, *extra])
            return runner._controller_provenance(g, args.g63b_protect_recent)

        baseline = provenance()
        assert baseline == provenance("--g63b-protect-recent", "0")
        protected = provenance("--g63b-protect-recent", "2")
        assert protected["config_hash"] != baseline["config_hash"]
        assert protected["controller"] == dict(g.FULL_CONTROLLER, protect_recent=2)
        assert baseline["controller"] == g.FULL_CONTROLLER and g.FULL_CONTROLLER["protect_recent"] == 0
        assert provenance("--g63b-protect-recent", "13")["controller"]["protect_recent"] == 13
        for invalid in ("-1", "14", "2.0", "True"):
            with pytest.raises(SystemExit):
                provenance("--g63b-protect-recent", invalid)
        for invalid in (-1, 14, 2., True):
            with pytest.raises(ValueError, match="protect_recent"):
                runner._controller_provenance(g, invalid)


@torch.no_grad()
def test_real_s2_protected_controller_saturation_reset(dustbin_device):
    path = _cache / "g71_refs/s2_student_clean_final.pt"
    if not path.is_file():
        pytest.skip("requires real S2 student checkpoint")
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", "unused",
                                        "--g63b-protect-recent", "2"])
    with runner._release(runner._source(None)) as g, runner._cpu_threads():
        ckpt = runner._Checkpoint.load(path, runner._sha(path), args.which)
        student = runner._build_student(g, ckpt, None)
        student.load_state_dict(ckpt.state, strict=True)
        controller = runner._controller_provenance(g, args.g63b_protect_recent)["controller"]
        cuda = dustbin_device == "cuda"
        dtype, size = (torch.bfloat16, 512) if cuda else (torch.float32, 64)
        student.to(dustbin_device)
        frames, mask = g._video(size, 64, dtype, 1, dustbin_device, 1234)
        if not cuda:
            # Independent noise at 64² can fail every quality gate. Translate the
            # prompt frame so saturation still requires real accepted writes.
            frames = tuple(frames[0].roll(i % 4, -1) for i in range(65))
        with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=False, **controller) as eager:
            eager.reset(frames[0], mask)
            outputs = []
            replacements = 0
            for i, frame in enumerate(frames[1:], 1):
                previous = eager.fifo_step.clone() if i > 14 else None
                out = eager.step(frame)
                outputs.append({k: out[k].clone() for k in g._LOGITS})
                if previous is not None and (previous > 0).all() and eager.fifo_step[0, -1] == i:
                    assert torch.equal(eager.fifo_step[:, -3:-1], previous[:, -2:])
                    replacements += 1
            assert replacements and (eager.fifo_step > 0).all()
            history = eager.fifo_step.clone()
        with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=cuda, **controller) as replay:
            for _ in range(2):
                replay.reset(frames[0], mask)
                assert replay.fifo_step is None or (replay.fifo_step == -1).all()
                for ref, frame in zip(outputs, frames[1:], strict=True):
                    assert (g._delta(ref, replay.step(frame)) == 0).all()
                assert torch.equal(history, replay.fifo_step)
            assert replay.replays == (128 if cuda else 0)


@pytest.mark.parametrize("direct_g65", [False, True])
@torch.no_grad()
def test_g74_near_saturated_causal_window(direct_g65):
    with runner._release(runner._source(None)) as g, runner._cpu_threads(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(74)
        if direct_g65:
            from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

            student = g65._student(torch.device("cpu"), 64).eval()
            g65._install_sink(student)
            g65._soft_freeze(student)
            assert student.qm_refiner._cross_attn.__func__ is g65._sink_attention
        else:
            student = g._student("cpu", 64).eval()
            g._restore_ablations(student, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
        student.requires_grad_(False)
        qm = student.qm_refiner
        qm.absent_null_sink.fill_(32.)
        qm.ca_q.weight.zero_()
        qm.ca_q.weight[:, 0] = 32.
        qm.delta_gates.fill_(.1)
        qm.out_gate.fill_(.1)
        qm.mask_bias.fill_(16.)
        row = runner._causal_window(g, student, 1, atol=1e-5, rtol=0.)
        assert row["passed"], row["max_abs"]
        assert row["future_frame_max_abs"] == 0. and row["suffix_cuts"] == 15


@torch.no_grad()
def test_g74_certify_combined_ablations(tmp_path, monkeypatch):
    path = tmp_path / "ablations.pt"
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with runner._release(runner._source(None)) as g, runner._cpu_threads(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(74)
        student = g._student("cpu", 64).eval()
        g._restore_ablations(student, flags)
        student.qm_refiner.absent_null_sink.normal_(std=0.25)
        student.qm_refiner.delta_gates.fill_(0.1)
        student.qm_refiner.out_gate.fill_(0.1)
        student.blocks[5].mixer.occ_freeze_scale.fill_(1.75)
        student.blocks[5].mixer.occ_freeze_bias.fill_(-0.5)
        torch.save(dict(model_preset=g._PRESET, model_config=student.config.to_dict(),
                        g3_qm_cfg=student.qm_refiner.cfg.to_dict(), rgb_norm=g.g62.RGB_NORM,
                        ema_state_dict=student.state_dict()), path)
        del student

    def stream_case(g, student, *args, **kwargs):
        assert g._model_ablations(student) == flags
        assert student.qm_refiner.absent_null_sink.count_nonzero()
        return dict(passed=True, parity={"qm": {"graph": {"qm_active": True}}})

    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
    monkeypatch.setattr(runner, "_stream_case", stream_case)
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", str(tmp_path / "cert.json")])
    report = runner.certify(args)
    cert = report["checkpoint"]
    assert report["passed"] and cert["ablations"] == flags
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"]
    assert cert["eval_original_file"] and cert["which"] == "ema" and cert["weights_unchanged"]
    assert cert["tensors"] == 326 and cert["extra_tensors"] == 0 and not cert["missing_tensor_paths"]
    for objects in ("1", "2"):
        row = report["causal_window"][objects]
        assert row["passed"] and row["suffix_cuts"] == 15 and row["future_frame_max_abs"] == 0.
        assert row["atol"] == 5e-4 and row["rtol"] == 1e-4 and row["qm"]["qm_active"]


def test_g74_partial_freeze_fails_before_gpu(tmp_path, monkeypatch):
    path = tmp_path / "partial.pt"
    with runner._release(runner._source(None)) as g, runner._cpu_threads():
        student = g._student("cpu", 64).eval()
        state = student.state_dict()
        state["blocks.5.mixer.occ_freeze_scale"] = torch.ones(())
        torch.save(dict(model_preset=g._PRESET, model_config=student.config.to_dict(),
                        model_state_dict=state), path)
        del student, state
    monkeypatch.setattr(runner, "_environment", lambda: pytest.fail("partial checkpoint reached GPU setup"))
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", str(tmp_path / "cert.json")])
    report = runner.certify(args)
    cert = report["checkpoint"]
    assert not report["passed"] and not any(cert["ablations"].values())
    assert cert["extra_tensors"] == 1 and cert["missing_tensor_paths"] == []
    assert cert["extra_tensor_paths"] == ["model_state_dict.blocks.5.mixer.occ_freeze_scale"]


@torch.no_grad()
def test_g74_bare_ablations_strict_load(tmp_path):
    path = tmp_path / "bare.pt"
    src = runner._source(None)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with runner._release(src) as g, runner._cpu_threads():
        model = g._student("cpu", 512).eval()
        g._restore_ablations(model, flags)
        model.qm_refiner.absent_null_sink.fill_(0.125)
        torch.save(model.state_dict(), path)
        del model
        ckpt = runner._Checkpoint.load(path, runner._sha(path), "auto")
        student = runner._build_student(g, ckpt, g._PRESET)
        student.load_state_dict(ckpt.state, strict=True)
        with runner._evaluator(g._eval_path(src)) as ev:
            loaded, meta, native = runner._load_eval(ev, ckpt, student, torch.device("cpu"))
        assert not native and meta["g65_ablations"] == flags
        runner._check_weights(g, loaded, ckpt.state)


def test_g74_stray_metadata_tensor(checkpoint_cli):
    state = _tiny_student().state_dict()
    state._metadata[""]["writer_aux"] = torch.ones(1)
    report = checkpoint_cli(dict(model_state_dict=state))
    assert report["extra_tensor_paths"] == ["model_state_dict._metadata..writer_aux"]


def test_g74_integer_source_is_not_a_float_weight():
    with runner._release(runner._source(None)) as g:
        model = _tiny_student()
        state = {"weight": torch.ones(1, 1, dtype=torch.long)}
        model.load_state_dict(state, strict=True)
        with pytest.raises(RuntimeError, match="weight changed"):
            runner._check_weights(g, model, state)


@pytest.mark.parametrize("index,bad", [
    (0, torch.ones(256, dtype=torch.long)), (0, torch.zeros(1, 256)), (0, torch.full((256,), torch.nan)),
    (1, torch.tensor(1e50, dtype=torch.float64)),
    (1, torch.tensor(1)), (1, torch.ones(1, 1, 1)), (1, torch.tensor(torch.inf)), (2, torch.tensor(-torch.inf)),
])
def test_g74_malformed_raw_sibling_before_gpu(index, bad, tmp_path, monkeypatch):
    path = tmp_path / "dual.pt"
    with runner._release(runner._source(None)) as g:
        names = g._ABLATION_KEYS
    valid = dict(zip(names, (torch.zeros(256), torch.ones(()), torch.zeros(1)), strict=True))
    torch.save(dict(ema_state_dict=valid, model_state_dict={**valid, names[index]: bad}), path)
    # Keep the key audit real, without constructing a 128M model for each malformed sibling.
    student = SimpleNamespace(config=SimpleNamespace(preset_name="preset"), state_dict=lambda: valid)
    monkeypatch.setattr(runner, "_build_student", lambda *_: student)
    monkeypatch.setattr(runner, "_environment", lambda: pytest.fail("malformed sibling reached GPU setup"))
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", str(tmp_path / "report.json")])
    with pytest.raises(ValueError, match=names[index]):
        runner.certify(args)


@pytest.mark.parametrize("which,other", [("raw", "ema_state_dict"), ("ema", "model_state_dict")])
@pytest.mark.parametrize("name", ["qm_refiner.delta_gates", "qm_refiner.ca_q.weight"])
def test_g74_certify_ordinary_sibling_schema(which, other, name, tmp_path, monkeypatch):
    path = tmp_path / "dual.pt"
    valid = {"qm_refiner.delta_gates": torch.ones(2, 256), "qm_refiner.ca_q.weight": torch.ones(256, 256)}
    student = SimpleNamespace(config=SimpleNamespace(preset_name="preset"), state_dict=lambda: valid)
    monkeypatch.setattr(runner, "_build_student", lambda *_: student)
    monkeypatch.setattr(runner, "_environment", lambda: pytest.fail("malformed sibling reached GPU setup"))
    args = runner._parser().parse_args(["--ckpt", str(path), "--which", which, "--out-json", "unused"])
    tensor = valid[name]
    for bad in (torch.tensor(1), tensor.long(), tensor.flatten(), torch.full_like(tensor, torch.nan),
                torch.full_like(tensor, 1e50, dtype=torch.float64)):
        payload = dict(ema_state_dict=valid, model_state_dict=valid)
        payload[other] = {**valid, name: bad}
        torch.save(payload, path)
        with pytest.raises(ValueError, match=f"{other}.{name}"):
            runner.certify(args)


@pytest.mark.parametrize("both", [False, True])
def test_g74_certify_rejects_destination_overflow(tmp_path, monkeypatch, both):
    path = tmp_path / "overflow.pt"
    with runner._release(runner._source(None)) as g, runner._cpu_threads():
        student = g._student("cpu", 64)
        if both:
            g._restore_ablations(student, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
        state = student.state_dict()
        name = "qm_refiner.delta_gates"
        state[name] = torch.full_like(state[name], 1e50, dtype=torch.float64)
        torch.save(dict(model_preset=g._PRESET, model_config=student.config.to_dict(),
                        g3_qm_cfg=student.qm_refiner.cfg.to_dict(), model_state_dict=state), path)
    monkeypatch.setattr(runner, "_environment", lambda: pytest.fail("overflow reached GPU setup"))
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", "unused"])
    with pytest.raises(ValueError, match="nonfinite checkpoint weight at model_state_dict.qm_refiner.delta_gates"):
        runner.certify(args)


def test_g74_bitwise_weight_audit_rejects_fp32_overflow():
    with runner._release(runner._source(None)) as g:
        scale = g._ABLATION_KEYS[1]
        model = SimpleNamespace(state_dict=lambda: {scale: torch.tensor([1e50], dtype=torch.float64)})
        with pytest.raises(RuntimeError, match="nonfinite.*occ_freeze_scale"):
            runner._check_weights(g, model, model.state_dict())


def test_g74_tensor_mapping_key_in_metadata(checkpoint_cli):
    state = _tiny_student().state_dict()
    state._metadata[""]["nested"] = [{("hidden", torch.ones(1)): 0}]
    report = checkpoint_cli(dict(model_state_dict=state))
    assert report["extra_tensor_paths"] == ["model_state_dict._metadata..nested.0.<key>.0.1"]


@pytest.mark.parametrize("key", ["ema_state_dict", "model_state_dict", "state_dict", "student_state_dict", "model"])
def test_g74_non_mapping_sibling(key):
    selected = "ema_state_dict" if key != "ema_state_dict" else "model_state_dict"
    payload = {selected: {"weight": torch.ones(1)}, key: None}
    assert runner._select_state(payload, "auto")[1] == selected
    payload[key] = []
    with pytest.raises(ValueError, match=key):
        runner._select_state(payload, "auto")


def test_g74_stale_commit_cannot_satisfy_certification(tmp_path, monkeypatch):
    with runner._release(runner._source(None)) as g:
        provider = g._provider()
        model = _tiny_student()
        model.blocks = torch.nn.ModuleList(torch.nn.Module() for _ in range(6))
        block = model.blocks[5]
        block.mixer = torch.nn.Module()
        block._gdn2_accepts_occ_freeze = block.mixer.use_occ_freeze = True
        block.mixer.register_buffer("occ_freeze_scale", torch.ones(()))
        block.mixer.register_buffer("occ_freeze_bias", torch.zeros(1))
        path = tmp_path / "freeze.pt"
        torch.save(dict(model_state_dict=model.state_dict()), path)
        meta = dict(ckpt_sha256=runner._sha(path), ckpt_rgb_norm="imagenet", tf32_mode="fp32_strict")
        commit = "_g28b2_gdn2_occ_commit_kernel"
        monkeypatch.setattr(provider, "_RUNTIME_COMPILED_KERNELS", {0: (commit, object())})

    def stream_case(g, *args, **kwargs):
        assert 0 not in provider.get_runtime_compiled_manifest()
        for name in ("_g28b2_age_plan_kernel", "_g28b2_fa3d_kv_prep_stage_bhld_kernel",
                     "_g28b2_gdn2_occ_freeze_kernel"):
            provider._record_runtime_kernel(name, object())
        return dict(passed=True)

    monkeypatch.setattr(runner, "_build_student", lambda *_: model)
    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
    monkeypatch.setattr(runner, "_evaluator", lambda _: nullcontext())
    monkeypatch.setattr(runner, "_load_eval", lambda *_: (model, meta, True))
    monkeypatch.setattr(runner, "_infer_video", lambda *_: {})
    monkeypatch.setattr(runner, "_causal_window", lambda *_: {"passed": True})
    monkeypatch.setattr(runner, "_stream_case", stream_case)
    monkeypatch.setattr(runner, "_audit_controllers", lambda *_: [
        dict(kernel=name) for name, _ in provider.get_runtime_compiled_manifest().values()])
    args = runner._parser().parse_args(["--ckpt", str(path), "--out-json", "unused"])
    with pytest.raises(RuntimeError, match=commit):
        runner.certify(args)


def test_cli_policy_integer_bounds():
    parser = runner._parser()
    base = ["--ckpt", "in.pt", "--out-json", "out.json"]
    grid, tokens = "--u1-ref-hw", "--dustbin-ref-tokens"
    limit = 1 << 24
    args = parser.parse_args([*base, grid, str(limit), tokens, str(limit)])
    assert args.u1_ref_hw == (limit, limit) and args.dustbin_ref_tokens == limit
    for oversized in (limit + 1, 10**400):
        for flag, value in ((grid, str(oversized)), (grid, f"32,{oversized}"), (tokens, str(oversized))):
            with pytest.raises(SystemExit) as exc:
                parser.parse_args([*base, flag, value])
            assert exc.value.code == 2


def test_u1_cli_and_invalid_policy_flags():
    parser = runner._parser()
    base = ["--ckpt", "in.pt", "--out-json", "out.json"]
    args = parser.parse_args(base)
    assert args.u1_ref_hw is args.dustbin_ref_tokens is None
    args = parser.parse_args([*base, "--u1-ref-hw=32,64", "--dustbin-ref-tokens", "4096"])
    assert args.u1_ref_hw == (32, 64) and args.dustbin_ref_tokens == 4096
    for flags in (["--u1-ref-hw", "64,0"], ["--u1-ref-hw", "4.0"], ["--u1-ref-hw=32,32,32"],
                  ["--u1-ref-hw=4", "--u1-ref-hw=8"], ["--dustbin-ref-tokens", "0"],
                  ["--dustbin-ref-tokens=-1"], ["--dustbin-ref-tokens=4.0"]):
        with pytest.raises(SystemExit):
            parser.parse_args([*base, *flags])


@torch.no_grad()
def test_u1_checkpoint_and_effective_certification_policies(tmp_path, monkeypatch):
    path, out = tmp_path / "student.pt", tmp_path / "out.json"
    with runner._release(runner._source(None)) as g, runner._cpu_threads():
        student = g._student("cpu", 64).eval()
        native = g._u1_rope_policy(student)
        state = student.state_dict()
        base = g._u1_rope_settings(True, (32, 48))
        policy = dict(base, overrides={"blocks.1.mixer": native})
        payload = dict(model_config=student.config.to_dict(), model_preset=g._PRESET,
                       g3_qm_cfg=student.qm_refiner.cfg.to_dict(), ema_state_dict=state,
                       u1_rope_policy=policy, dustbin_policy=g._dustbin_policy(student))
        torch.save(payload, path)
        state._metadata[""]["g65_u1_rope"] = native
        with pytest.raises(ValueError, match="conflicting"):
            runner._build_student(g, SimpleNamespace(payload=payload, key="ema_state_dict", state=state), None)
        del student, state, payload

    def check(model):
        assert g._u1_rope_policy(model) == rope and g._dustbin_policy(model) == dustbin
        checks.append(True)

    def stream_case(g, model, *args, **kwargs):
        check(model)
        return dict(passed=True, parity={"qm": {"graph": {"qm_active": True}}})

    monkeypatch.setattr(runner, "_environment", lambda: (torch.device("cpu"), {}))
    monkeypatch.setattr(runner, "_infer_video", lambda ev, model, meta: check(model))
    monkeypatch.setattr(runner, "_causal_window", lambda g, model, *_: {"passed": check(model) is None})
    monkeypatch.setattr(runner, "_stream_case", stream_case)
    for flags, rope, dustbin in (
            ([], policy, g._dustbin_settings(False, 1024)),
            (["--u1-ref-hw", "64", "--dustbin-ref-tokens", "4096"],
             g._u1_rope_settings(True, (64, 64)), g._dustbin_settings(True, 4096))):
        checks = []
        assert runner.main(["--ckpt", str(path), "--out-json", str(out), *flags]) == 0
        report = json.loads(out.read_text())
        assert report["passed"] and len(checks) == 9
        assert report["checkpoint"]["u1_rope_policy"] == policy
        assert report["u1_rope_policy"] == report["provenance"]["u1_rope_policy"] == rope
        assert report["dustbin_policy"] == report["provenance"]["dustbin_policy"] == dustbin
        assert report["provenance"]["config_hash"] != runner._controller_provenance(g, 0)["config_hash"]
