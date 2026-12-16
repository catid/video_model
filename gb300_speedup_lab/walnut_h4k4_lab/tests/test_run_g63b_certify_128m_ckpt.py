"""CPU-only checks for the G66B checkpoint runner. No device discovery or capture."""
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
        _imports.syspath_prepend(str(_cache / "walnut_pr2j_v7_src/src"))
    _imports.setattr(torch.cuda, "is_available", lambda: False)
    _imports.setattr(torch.cuda, "device_count", lambda: 0)
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as runner


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("SECOND_HYENA_OWNED_CUDA_BUILD", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialization in CPU test"))


def test_source_prefers_explicit_then_importable_then_patched_mirror(tmp_path, monkeypatch):
    second = tmp_path / "second"
    package = second / "src/second_opt"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda _: spec)
    assert runner._source(None) == second / "src"
    mirror = _cache / "walnut_pr2j_v7_src"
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
        assert report["version"] == "v4" and report["passed"] is passed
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
    report = {"version": "v4", "passed": passed, "stale_sections": []}

    def certify(args):
        assert (args.warmup, args.iters, args.which) == (32, 128, "auto")
        assert (args.min_fps_512, args.min_fps_1024) == (225., 85.)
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


@pytest.mark.parametrize("fault", ["slow", "alloc", "sync", "invalid_sync", "state", "replay", None])
def test_paired_requires_both_directions_and_static_replay(fault):
    calls = []
    eager = SimpleNamespace(_outputs={})
    state = dict(total_bytes=128)
    graph = SimpleNamespace(_outputs={}, state_breakdown=lambda: {} if fault == "state" else state)
    frames = tuple(range(161))

    def measure(stream, video, mask, warmup, iters):
        assert video is frames and (warmup, iters) == (32, 128)
        calls.append(stream is graph)
        fps = 224 if fault == "slow" and len(calls) == 3 else 226
        sync_debug = "off" if fault == "invalid_sync" else fault != "sync"
        return dict(fps=fps, ms_per_frame=1000 / fps, sync_debug=sync_debug,
                    replays=127 if fault == "replay" else 128,
                    allocator_deltas={"allocation.all.allocated": int(fault == "alloc")})

    g = SimpleNamespace(_measure=measure, g62=SimpleNamespace(_bind=lambda fn, **_: fn),
                        _gate=lambda *_: None, _delta=lambda *_: None)
    if fault in ("alloc", "sync", "invalid_sync", "state", "replay"):
        with pytest.raises(RuntimeError, match="non-static"):
            runner._paired(g, eager, graph, frames, None, 32, 128, 225., state)
    else:
        row = runner._paired(g, eager, graph, frames, None, 32, 128, 225., state)
        assert calls == [False, True, True, False]
        assert row["passed"] is (fault is None)
        assert row["paired"]["fwd"]["g63b"]["passed"]
        for pair in row["paired"].values():
            assert pair["g63b"]["sync_debug"] is True and pair["g63b"]["cpu_gpu_syncs"] == 0


def test_active_carry_uses_state_only_and_replays_borrowed_outputs(monkeypatch):
    """Exercise G63B's actual parity/reset and carry probe on small CPU stand-ins."""
    student = torch.nn.Module()
    student.qm_refiner = torch.nn.ParameterDict({"out_gate": torch.ones(1), "delta_gates": torch.ones(2)})
    student.eval().requires_grad_(False)
    snapshot = {k: v.clone() for k, v in student.state_dict().items()}
    closed = []

    class Stream:
        device = torch.device("cpu")

        def __init__(self, model, *, dtype, cuda_graph, **kwargs):
            self._student, self.dtype, self.replays = model, dtype, 0
            self._graphs = [object() for _ in range(15)] if cuda_graph else []
            state = torch.zeros(1, 1, 1)
            buf = torch.zeros(1, 1, 16)
            bank = SimpleNamespace(L=1, L0=1, buf_k=buf, buf_v=buf, step=torch.arange(51, 65))
            self._engine = SimpleNamespace(qm_state=state, _anchor_ptr_sig=state.data_ptr,
                                           gdn2_states=dict.fromkeys(range(2), torch.ones(1)),
                                           kv_banks=dict.fromkeys(range(4), bank))

        def output(self):
            state = self._engine.qm_state
            return dict(occ_logits=state, mask_logits=state[..., None, None], qm_coarse_logits=state[..., None, None])

        def reset(self, frame, mask):
            self._engine.step_t = 1
            self._engine.qm_state.fill_(frame.flatten()[0])
            return self.output()

        def step(self, frame):
            self.replays += int(bool(self._graphs))
            self._engine.step_t += 1
            self._engine.qm_state.add_(self._student.qm_refiner.delta_gates[0])
            return self.output()

        def state_breakdown(self):
            return dict(total_bytes=4)

        def close(self):
            closed.append(bool(self._graphs))

    with runner._release(runner._source(None)) as g:
        monkeypatch.setattr(g, "build_pr2i_128m_o1_cudagraph_streamer", Stream)
        row = runner._stream_case(g, student, 16, torch.bfloat16)
        assert row["qm"]["graph"]["qm_active"] and row["qm"]["eager"]["qm_active"]
        assert row["cross_video_max_abs"] == 0 and row["replays"] == 64
        assert closed == [True, False]
        runner._check_weights(g, student, snapshot)
        bad = dict(snapshot, **{"qm_refiner.out_gate": torch.zeros(1)})
        with pytest.raises(RuntimeError, match="weight changed"):
            runner._check_weights(g, student, bad)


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
        assert hashes["tests"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        assert hashes["module"] == runner._sha(runner._MODULE)
        assert hashes.items() >= g.g62._STAGE3_PINS.items()
        assert runner.main(["--ckpt", str(path), "--out-json", str(out), "--pr2i-root", str(src.parent),
                            "--min-fps-512", "231", "--min-fps-1024", "99", "--fail-on-gate"]) == 1
    assert calls == [(512, torch.bfloat16, 1, 231.), (1024, torch.bfloat16, 1, 99.),
                     (512, torch.float32, 1, None), (128, torch.bfloat16, 2, None)]
    report = json.loads(out.read_text())
    assert all(row["passed"] for row in report["bench"].values())
    assert report["require_active_qm"] and not report["qm_active"]
    assert not report["passed"] and report["version"] == "v4" and report["stale_sections"] == []
    assert report["files_sha256"] == hashes and report["allow_live_repo"]
    cert = report["checkpoint"]
    assert cert["checkpoint_sha256"] == cert["eval_ckpt_sha256"] == hashes["checkpoint"] == runner._sha(path)
    assert cert["eval_original_file"] and cert["which"] == "ema" and cert["weights_unchanged"]
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"] and cert["extra_tensors"] == 0
    assert cert["infer_video"]["predicted_frames"] == [1, 2]
    for k in (1, 2):
        row = report["causal_window"][str(k)]
        assert row["objects"] == k and row["suffix_cuts"] == 15 and row["future_frame_max_abs"] == 0.
        assert not row["qm"]["qm_active"] and row["qm"]["delta_gates_nonzero"] == 0


def test_certify_base_commit_and_g63b_sha():
    assert runner._G63B_SHA == runner._sha(runner._LAB / "g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103.py")
    assert runner._G63B.startswith("093578e")
