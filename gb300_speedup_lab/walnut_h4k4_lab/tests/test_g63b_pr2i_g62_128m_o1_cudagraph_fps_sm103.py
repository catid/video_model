"""G63B v3 release tests against the PR-2J-v7 patched sources."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tempfile
from pathlib import Path

import pytest
import torch

with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(Path(__file__).resolve().parents[4] / "cache/walnut_pr2j_v7_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def release():
    original = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(g._SEED)
            g._verify()
            yield
    finally:
        torch.set_num_threads(original)


@pytest.fixture(scope="module")
def exported():
    return g.export_clean_student(size=64, train_step=True)


def _assert_active_qm(qm, objects):
    assert qm["delta_gates_nonzero"] > 0
    effect = qm["suppressed_logits_max_abs"]
    for values in (qm["query_1_to_2_max_abs"], qm["query_1_to_last_max_abs"],
                   effect["qm_coarse_logits"], effect["mask_logits"]):
        assert len(values) == objects
        assert all(math.isfinite(x) and x > 0 for x in values)


def _assert_parity(result, objects):
    assert result["objects"] == objects
    assert result["qm_state_max_abs"] <= result["tolerance"]
    for arm in ("eager", "graph"):
        _assert_active_qm(result["qm"][arm], objects)


def test_release_and_origins(monkeypatch):
    assert g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    assert g._VERSION == "v3" and g.g62._VERSION == "v1"
    root = g._verify(allow_live_repo=True)
    assert g._sha(g._eval_path(root)) == "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
    assert len(g.g62.verify_pr2i_stage3_hashes()) == 102
    if root != g._SRC:
        with pytest.raises(RuntimeError, match="disabled"):
            g._verify(allow_live_repo=False)
    monkeypatch.setattr(g.g62, "_VERSION", "v2")
    with pytest.raises(RuntimeError, match="G62 v1"):
        g._verify()


def test_real_g62_export_and_native_loaders(exported):
    student, cert = exported
    assert not student.training and not any(p.requires_grad for p in student.parameters())
    assert cert["training"]["steps"] == 2 and cert["training"]["grad_norm"] > 0.
    assert cert["training"]["delta_gates_nonzero"] == student.qm_refiner.delta_gates.count_nonzero() > 0
    assert cert["parameters"] == 128840476
    assert cert["extra_tensors"] == cert["bitwise_max_abs"] == 0
    assert cert["removed_writer_tensors"] == 7
    assert cert["future_frame_max_abs"] == 0
    assert cert["tensors"] == len(student.state_dict()) == 323
    assert not any("writer_aux" in name for name in student.state_dict())
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"]
    assert cert["which"] == "raw" and "qm_online_state" in cert["fields"]
    assert not g.g62.g57._BRIDGES and not g.g62.g59._bridges


@pytest.mark.parametrize("objects", [1, 2])
def test_native_causal_batch_all_prefixes(exported, objects):
    row = g.check_causal_window(exported[0], objects=objects)
    _assert_active_qm(row["qm"], objects)
    assert row["future_frame_max_abs"] == 0
    assert len(row["per_frame_max_abs"]) == 16 and row["suffix_cuts"] == 15
    assert max(row["max_abs"].values()) <= 1e-5


def test_channels_last_pack_preserves_student(exported):
    student, _ = exported
    original = {k: (t.data_ptr(), t.stride()) for k, t in student.state_dict().items()}
    packed = g._pack_convolutions(student)
    assert packed.stem is not student.stem and packed.stem._channels_last_input
    assert packed.blocks is student.blocks
    for module in packed.decoder.modules():
        if isinstance(module, torch.nn.Conv2d):
            assert module.weight.is_contiguous(memory_format=torch.channels_last)
    state = student.state_dict()
    assert original == {k: (t.data_ptr(), t.stride()) for k, t in state.items()}
    for k, t in packed.state_dict().items():
        assert torch.equal(t, state[k])


def test_fifo_wrap_reset_and_close(exported):
    model, _ = exported
    hooks = tuple(model._load_state_dict_post_hooks)
    frames, mask = g._video(64, 64, torch.float32, 1, torch.device("cpu"), 11)
    stream = g.build_pr2i_128m_o1_cudagraph_streamer(model)
    with stream:
        probe = g._qm_probe(stream, frames[0], mask, frames[1:3])
        want = stream.reset(frames[0], mask)["mask_logits"].clone()
        borrowed = stream.step(frames[1])["mask_logits"]
        ptr = borrowed.data_ptr()
        mem = stream.state_breakdown()
        for x in frames[2:]:
            assert stream.step(x)["mask_logits"].data_ptr() == ptr
        assert mem == stream.state_breakdown()
        assert not torch.equal(want, borrowed)
        _assert_active_qm(g._ring_check(stream, 64, probe), 1)
        stream._engine.qm_state.copy_(probe[0])
        with pytest.raises(RuntimeError, match="inactive QM carry"):
            g._ring_check(stream, 64, probe)
        stream.reset(frames[-1], 1-mask)
        stream.step(frames[2])
        assert torch.equal(stream.reset(frames[0], mask)["mask_logits"], want)
        assert stream.step_idx == 1
        assert all(not b.valid.any() for b in stream._engine.kv_banks.values())
    stream.restore()
    assert not stream.graph_active and tuple(model._load_state_dict_post_hooks) == hooks
    with pytest.raises(RuntimeError, match="closed"):
        stream.step(frames[1])


def test_two_independent_objects(exported):
    model, _ = exported
    frames, masks = g._video(64, 3, torch.float32, 2, torch.device("cpu"), 14)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], masks)
        pair = stream.step(frames[1])
        assert pair["mask_logits"].shape == (1, 1, 2, 64, 64)
        assert pair["occ_logits"].shape == (1, 1, 2)
        assert not torch.equal(*pair["mask_logits"].unbind(2))
        with pytest.raises(ValueError, match="object count"):
            stream.reset(frames[0], masks[:, :1])
        with g.PR2ICUDAGraph128MStreamer(model) as single:
            for i in range(2):
                single.reset(frames[0], masks[:, i:i+1])
                one = single.step(frames[1])
                for key in g._LOGITS:
                    torch.testing.assert_close(pair[key][:, :, i:i+1], one[key], atol=1e-5, rtol=0.)


def test_reset_rejects_buffer_and_submodule_changes():
    model = g._student("cpu", 64).eval().requires_grad_(False)
    frames, mask = g._video(64, 1, torch.float32, 1, torch.device("cpu"), 13)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], mask)
        model.qm_refiner.train()
        assert not model.training
        with pytest.raises(RuntimeError, match="student changed"):
            stream.reset(frames[0], mask)
    model.eval()
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], mask)
        next(model.buffers()).add_(1)
        with pytest.raises(RuntimeError, match="student changed"):
            stream.reset(frames[0], mask)


def test_contract_rejects_invalid_inputs(exported):
    model, _ = exported
    f = torch.randn(1, 3, 64, 64)
    with pytest.raises(ValueError, match="k_mem"):
        g.PR2ICUDAGraph128MStreamer(model, k_mem=4)
    with pytest.raises(ValueError, match="CUDA"):
        g.PR2ICUDAGraph128MStreamer(model, cuda_graph=True)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        with pytest.raises(RuntimeError, match="reset"):
            stream.step(f)
        with pytest.raises(ValueError, match="K=1"):
            stream.reset(f, torch.ones(1, 3, 64, 64))
        with pytest.raises(ValueError, match="RGB"):
            stream.reset(f[:, :1], torch.ones(1, 1, 64, 64))
        stream.reset(f, torch.ones(1, 1, 64, 64))
        with pytest.raises(ValueError, match="geometry"):
            stream.step(f[:, :, :32])
    with pytest.raises(ValueError, match="warmup"):
        g.benchmark(warmup=0, iters=1)


@pytest.mark.parametrize("instruction", ["atom.global.add.u32", "div.u64", "@!%p1 bar.sync 0"])
def test_audit_rejects_bad_ptx(instruction):
    with pytest.raises(RuntimeError, match="unsafe"):
        g._audit_ptx("bad", f".target sm_103a\n.visible .entry bad() {{\n{instruction};\n}}")


def test_fingerprints_and_report_if_current():
    hashes = g.files_sha256()
    for name, path in {"module": g._MODULE, "tests": Path(__file__),
                       "g62": Path(g.g62.__file__), "g28": Path(g._provider().__file__),
                       "eval_vos_streaming": g._eval_path(g._verify())}.items():
        assert hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashes["soup7"] == "ac89f45e6cf2e3b3c8dece66c38bdd1629b6dffc3a226791e58ce6ac193cda5a"
    if not g.BENCH_JSON.exists():
        return
    raw = g.BENCH_JSON.read_bytes()
    row = json.loads(raw)
    assert row["stale_sections"] == []
    # Only the byte-pinned v2 archive qualifies as a historical result.
    if hashlib.sha256(raw).hexdigest() == "0fc22b4fa734342e0e92a9df6d558498a0c2b8adba6036c088da8c4f2e82cb1b":
        assert row["version"] == "v2"
        archived = row["files_sha256"]
        assert archived.keys() == hashes.keys()
        assert {k for k in hashes if archived[k] != hashes[k]} == {
            "module", "tests", "g28", "g62", "g62_tests", "attention_3d", "self_kd", "eval_vos_streaming",
            "second_opt.vos.attention_3d", "second_opt.vos.data", "second_opt.vos.ema_clip",
            "second_opt.vos.self_kd", "second_opt.vos.train_vos", "second_opt.vos.vos_aug_triton",
        }
    else:
        assert row["version"] == "v3" and row["files_sha256"] == hashes
        assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns < g.BENCH_JSON.stat().st_mtime_ns
    assert (row["warmup"], row["iters"]) == (32, 128)
    assert row["passed"] and row["ptx_audit"]
    assert row["export"]["training"]["steps"] == 2
    assert row["export"]["training"]["delta_gates_nonzero"] > 0
    _assert_active_qm(row["causal_window"]["qm"], 1)
    _assert_parity(row["fp32_parity"], 1)
    _assert_parity(row["k2_parity"], 2)
    for size, (fps, ms) in g._TARGETS.items():
        bench = row["bench"][str(size)]
        assert bench["passed"] and bench["g63b_fps"] >= fps
        _assert_parity(bench["parity"], 1)
        for direction, order in (("fwd", ["eager", "g63b"]), ("rev", ["g63b", "eager"])):
            pair = bench["paired"][direction]
            assert pair["order"] == order
            for arm in order:
                _assert_active_qm(pair[arm]["qm"], 1)
            metrics = pair["g63b"]
            assert metrics["replays"] == 128 and metrics["fps"] >= fps and metrics["ms_per_frame"] <= ms
            assert not any(metrics["allocator_deltas"].values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU1")
@pytest.mark.parametrize("size,dtype,objects", [
    (512, torch.bfloat16, 1), (1024, torch.bfloat16, 1),
    (512, torch.float32, 1), (256, torch.bfloat16, 2),
])
def test_gpu1_captured_prefix_wrap_reset_and_zero_alloc(exported, size, dtype, objects):
    assert torch.cuda.get_device_capability() == (10, 3)
    model = g._student("cuda", exported[0].config.img_size).eval().requires_grad_(False)
    model.load_state_dict(exported[0].state_dict(), strict=True)
    assert model.qm_refiner.delta_gates.count_nonzero() > 0
    frames, prompt = g._video(size, 64, dtype, objects, torch.device("cuda"), 91)
    with (g.PR2ICUDAGraph128MStreamer(model, dtype=dtype, cuda_graph=False) as eager,
          g.PR2ICUDAGraph128MStreamer(model, dtype=dtype) as graph):
        result = g._parity(eager, graph, frames, prompt)
        _assert_parity(result, objects)
        assert max(result["max_abs"].values()) <= (1e-3 if dtype == torch.bfloat16 else 1e-5)
        assert result["cross_video_max_abs"] == 0. and result["graph_count"] == 15
        assert result["replays"] == 64
        metrics = g._measure(graph, frames, prompt, 32, 32)
        _assert_active_qm(metrics["qm"], objects)
        assert metrics["replays"] == 32 and not any(metrics["allocator_deltas"].values())
    assert not graph.graph_active and graph._engine is None


def test_hygiene_scans_active_verify_root(tmp_path, monkeypatch):
    alt_src = tmp_path / "alt_src"
    alt_src.mkdir()
    monkeypatch.setattr(g, "_verify", lambda: alt_src)
    monkeypatch.setattr(g.subprocess, "check_output", lambda *a, **kw: b"")
    with tempfile.NamedTemporaryFile(dir=alt_src, suffix=".pyc"), pytest.raises(RuntimeError, match="unexpected bytecode"):
        g._hygiene()


def test_freeze_and_post_prompt_carry():
    student = g._student("cpu", 64).eval()
    assert any(p.requires_grad for p in student.parameters())
    frames, mask = g._video(64, 18, torch.float32, 1, "cpu", 123)
    with g.PR2ICUDAGraph128MStreamer(student, **dict(g.FULL_CONTROLLER, qm_prompt_alpha=1.,
                                                       min_commit_qual=1.)) as st:
        assert not any(p.requires_grad for p in student.parameters())
        st.reset(frames[0], mask)
        e = st._engine
        seed = e.qm_seed.clone()
        for x in frames[1:]:
            st.step(x)
        assert torch.equal(seed, e.qm_seed) and torch.equal(e.qm_state, seed)
        assert e.ic2_slots.nbytes == 7280 and e.ic2_slots.count_nonzero() == 0
        assert (st.fifo_step == -1).all()
        assert e.mf_state.best_score.item() == pytest.approx(.95)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU1")
def test_controller_bf16_replay_and_slot_alignment():
    model = g._student("cuda", 256).eval()
    frames, mask = g._video(256, 32, torch.bfloat16, 2, "cuda", 59)
    options = dict(g.FULL_CONTROLLER, min_commit_qual=0.)
    with (g.PR2ICUDAGraph128MStreamer(model, **options) as graph,
          g.PR2ICUDAGraph128MStreamer(model, **options, cuda_graph=False) as eager):
        for s in (graph, eager):
            s.reset(frames[0], mask)
            assert sum(e.qm_seed.nbytes for e in s._engines) == 2 * 8192
            assert sum(e.ic2_slots.nbytes for e in s._engines) == 2 * 7280
        for frame in frames[1:]:
            a, b = eager.step(frame), graph.step(frame)
            assert all(torch.equal(a[k], b[k]) for k in g._LOGITS)
            for i, (left, right) in enumerate(zip(eager._engines, graph._engines, strict=True)):
                assert torch.equal(left.ic2_slots, right.ic2_slots)
                for bank in right.kv_banks.values():
                    assert torch.equal(bank.step, eager.fifo_step[i:i+1])
        assert graph.gdn2_gluon_calls == 2 * 66 and graph.gdn2_wave6_calls == 0
        assert (graph.fifo_step > 0).all()


def test_rejects_changed_grad_flags_between_episodes():
    student = g._student("cpu", 64).eval()
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 3)
    with g.PR2ICUDAGraph128MStreamer(student) as stream:
        next(student.parameters()).requires_grad_(True)
        with pytest.raises(RuntimeError, match="student changed"):
            stream.reset(frames[0], prompt)


@pytest.mark.parametrize("aligned", [True, False])
@pytest.mark.parametrize("fault", ["occupancy_and_carry", "features"])
def test_nonfinite_query_cannot_poison_next_frame(aligned, fault):
    student = g._student("cpu", 64).eval()
    frames, mask = g._video(64, 3, torch.float32, 1, "cpu", 123)
    options = dict(g.FULL_CONTROLLER, ic2_slot_aligned=aligned, min_commit_qual=0. if aligned else .12)
    with g.PR2ICUDAGraph128MStreamer(student, **options) as stream:
        stream.reset(frames[0], mask)
        stream.step(frames[1])
        engine = stream._engine
        state = {k: v for k, v in vars(engine.dec_state).items()
                 if k.startswith("ic2_") and torch.is_tensor(v)}
        if aligned:
            assert engine.ic2_slots.numel() == 1820
            assert engine.ic2_slots.count_nonzero() > 0
            state["slots"] = engine.ic2_slots
            state["timestamps"] = stream.fifo_step
        state["qm"] = engine.qm_state
        prior = {k: v.clone() for k, v in state.items()}

        def poison(_module, _inputs, out):
            return torch.full_like(out, float("nan"))

        def poison_carry(_module, _inputs, out):
            return (*out[:2], torch.full_like(out[2], float("nan")), *out[3:])

        if fault == "occupancy_and_carry":
            with (student.decoder.occ_head.register_forward_hook(poison),
                  student.qm_refiner.register_forward_hook(poison_carry)):
                rejected = stream.step(frames[2])
                assert rejected["occ_logits"].isnan().all()
        else:
            with student.decoder.iter_corr.s8_sem_proj.register_forward_hook(poison):
                stream.step(frames[2])
        assert engine._last_q.item() == 0.
        for name, value in state.items():
            assert torch.equal(value, prior[name]), name
        recovered = stream.step(frames[3])
        assert all(torch.isfinite(x).all() for x in (*state.values(), *recovered.values()))


def test_frame_percentiles_use_individual_latencies_and_rates():
    stats = g._frame_percentiles([1., 2., 4.])
    assert stats == pytest.approx(dict(median_ms=2., p95_ms=3.8, median_fps=500., p95_fps=950.))
    for samples in ([1.], [0., 1.], [float("nan"), 1.]):
        with pytest.raises(RuntimeError, match="timings"):
            g._frame_percentiles(samples)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU1"))])
def test_nonfinite_prompt_matches_clean_reset_and_queries(device):
    student = g._student(device, 64).eval()
    frames, prompt = g._video(64, 3, torch.float32, 2, device, 123)
    dirty = prompt.clone()
    dirty[0, 0, 0, :3] = prompt.new_tensor([float("nan"), float("inf"), -float("inf")])
    rgb = frames[0].clone()
    rgb[0, 0, 0, 0] = float("nan")
    with g.PR2ICUDAGraph128MStreamer(student, **g.FULL_CONTROLLER) as stream:
        def clip(frame, mask):
            out = stream.reset(frame, mask)
            engine = stream._engine
            result = [engine.qm_state.clone(), engine.qm_seed.clone(), out["mask_logits"].clone()]
            for x in frames[1:]:
                result.append(stream.step(x)["mask_logits"].clone())
            return result

        observed = clip(rgb, dirty)
        reference = clip(rgb.nan_to_num(), prompt)
        assert dirty[0, 0, 0, 0].isnan() and rgb[0, 0, 0, 0].isnan()
        for actual, expected in zip(observed, reference, strict=True):
            assert actual.isfinite().all() and torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU1"))])
def test_nan_rgb_query_and_four_clean_frames(device):
    student = g._student(device, 64).eval()
    frames, prompt = g._video(64, 8, torch.float32, 1, device, 123)
    frames[4][0, 1, 20, 21] = float("nan")
    with g.PR2ICUDAGraph128MStreamer(student, **g.FULL_CONTROLLER) as stream:
        stream.reset(frames[0], prompt)
        masks = []
        for frame in frames[1:]:
            out = stream.step(frame)
            assert all(t.isfinite().all() for t in out.values())
            masks.append(out["mask_logits"].clone())
        assert all(t.isfinite().all() for t, _ in stream._engine._snapshot_mutable_state())
        assert frames[4][0, 1, 20, 21].isnan()
        stream.reset(frames[0], prompt)
        for frame, expected in zip(frames[1:], masks, strict=True):
            assert torch.equal(stream.step(frame.nan_to_num())["mask_logits"], expected)
