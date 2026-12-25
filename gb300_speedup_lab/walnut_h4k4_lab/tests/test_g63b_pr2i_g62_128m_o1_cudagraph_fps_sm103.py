"""G63B v3 release tests against the PR-2K patched sources."""
from __future__ import annotations

from copy import copy, deepcopy
import gc
import hashlib
import importlib.util
import json
import math
import tempfile
import weakref
from pathlib import Path

import pytest
import torch

with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(Path(__file__).resolve().parents[4] / "cache/walnut_pr2k_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g63b_pr2i_g62_128m_o1_cudagraph_fps_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def release(tmp_path_factory):
    original = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(g._SEED)
            g._verify()
            with pytest.MonkeyPatch.context() as patches:
                patches.setattr(g, "_WORK", tmp_path_factory.mktemp("g63b"))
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
        # G79 (c4b95d5) changed the teacher provider after this v2 benchmark.
        assert hashes["g29"] == "37de1330953230b91106a544e6dcda15fb2b1737638cca0a60d0f8f100b8c54f"
        assert {k for k in hashes if archived[k] != hashes[k]} == {
            "module", "tests", "g28", "g29", "g62", "g62_tests", "attention_3d", "self_kd", "eval_vos_streaming",
            "second_opt.vos.attention_3d", "second_opt.vos.data", "second_opt.vos.ema_clip",
            "second_opt.vos.self_kd", "second_opt.vos.train_vos", "second_opt.vos.vos_aug_triton",
            "q4", "second_opt.vos.models", "second_opt.vos.loss_kernels_q4",
            "second_opt.vos.object_bank_v1", "second_opt.vos.graft_harness",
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
@pytest.mark.parametrize("recent", [0, 2])
def test_controller_bf16_replay_and_slot_alignment(recent):
    model = g._student("cuda", 256).eval()
    frames, mask = g._video(256, 32, torch.bfloat16, 2, "cuda", 59)
    options = dict(g.FULL_CONTROLLER, min_commit_qual=0., protect_recent=recent)
    with (g.PR2ICUDAGraph128MStreamer(model, **options) as graph,
          g.PR2ICUDAGraph128MStreamer(model, **options, cuda_graph=False) as eager):
        for s in (graph, eager):
            s.reset(frames[0], mask)
            assert sum(e.qm_seed.nbytes for e in s._engines) == 2 * 8192
            assert sum(e.ic2_slots.nbytes for e in s._engines) == 2 * 7280
        for t, frame in enumerate(frames[1:], 1):
            a, b = eager.step(frame), graph.step(frame)
            if recent and t > recent:
                assert graph.fifo_step[:, -3:].tolist() == [[t-2, t-1, t]] * 2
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
@pytest.mark.parametrize("fault", ["occupancy_and_carry", "features", "final_mask"])
def test_nonfinite_query_cannot_poison_next_frame(aligned, fault):
    student = g._student("cpu", 64).eval()
    frames, mask = g._video(64, 3, torch.float32, 1, "cpu", 123)
    options = dict(g.FULL_CONTROLLER, ic2_slot_aligned=aligned, min_commit_qual=0.)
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

        if fault == "final_mask":
            def bad_pixel(_module, _inputs, out):
                out[..., 0, 0] = float("nan")
                return out

            with student.decoder.s2_convex_up.register_forward_hook(bad_pixel):
                rejected = stream.step(frames[2])
                assert rejected["mask_logits"].isnan().sum() == 1
        elif fault == "occupancy_and_carry":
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


@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("ref_tokens", [256, 1024, 4096])
def test_stream_native_dustbin(size, ref_tokens):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _check_native_dustbin

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = dict(scale_norm_dustbin=True, dustbin_ref_tokens=ref_tokens)
    student = g._student(device, size, **policy).eval()
    with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=False) as eager:
        assert eager.dustbin == policy
        _check_native_dustbin(eager._engine, size, ref_tokens)
        if device == "cuda":
            frames, mask = g._video(size, 16, torch.bfloat16, 1, device, g._SEED)
            with g.PR2ICUDAGraph128MStreamer(student, cuda_graph=True) as graph:
                assert graph.dustbin == policy
                eager.reset(frames[0], mask)
                graph.reset(frames[0], mask)
                for frame in frames[1:]:
                    left, right = eager.step(frame), graph.step(frame)
                    assert all(g._bitwise(left[k], right[k]) for k in g._LOGITS)
                assert graph.replays == 16
        student.mid_corr_block.mf_bank.dustbin_ref_tokens += 1
        with pytest.raises(RuntimeError, match="student changed"):
            eager.reset(torch.zeros(1, 3, size, size, device=device), torch.ones(1, 1, size, size, device=device))


def test_mid_mask_nan_query_two_and_four_clean_queries():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(124)
        student = g._student("cpu", 64).eval()
    frames, mask = g._video(64, 6, torch.float32, 1, "cpu", 123)

    def one_nan(_module, _inputs, out):
        out[0, 0] = float("nan")
        return out

    with g.PR2ICUDAGraph128MStreamer(student, **g.FULL_CONTROLLER) as stream:
        stream.reset(frames[0], mask)
        stream.step(frames[1])
        engine = stream._engine
        mf = engine.mf_state
        protected = (mf.k_bank, mf.m_bank, mf.step_bank, mf.conf_bank, engine.ic2_slots, engine.qm_state)
        before = [x.clone() for x in protected]
        with student.mid_corr_block.mf_bank.mid_mask_head.register_forward_hook(one_nan):
            stream.step(frames[2])
        assert engine._last_q.item() == 0
        for old, new in zip(before, protected, strict=True):
            assert torch.equal(old, new)
        assert torch.isfinite(engine.gdn2_states[5]).all()
        for frame in frames[3:]:
            assert torch.isfinite(stream.step(frame)["mask_logits"]).all()
            assert torch.isfinite(mf.m_bank).all()
            assert torch.isfinite(engine.gdn2_states[5]).all()
            for state in engine.hyena_states.values():
                assert torch.isfinite(state.hist_ring).all() and torch.isfinite(state.h_ring_blc).all()


def test_dustbin_policy_strict_and_immutable_after_reset():
    settings = dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)
    student = g._student("cpu", 64, **settings).eval()
    assert g._dustbin_policy(student) == settings
    frames, mask = g._video(64, 1, torch.float32, 1, "cpu", 123)
    mods = (student.anchor_cv_in, student.mid_corr_block.mf_bank)
    with g.PR2ICUDAGraph128MStreamer(student) as stream:
        stream.reset(frames[0], mask)
        for key, changed in (("dustbin_ref_tokens", 4096), ("scale_norm_dustbin", False)):
            for mod in mods:
                setattr(mod, key, changed)
            with pytest.raises(RuntimeError, match="student changed"):
                stream.step(frames[1])
            assert stream.step_idx == 1
            for mod in mods:
                setattr(mod, key, settings[key])
        stream.step(frames[1])
    for invalid in (float("nan"), 1, "off", None):
        mods[0].scale_norm_dustbin = invalid
        with pytest.raises(ValueError, match="scale_norm_dustbin"):
            g._dustbin_policy(student)
        with pytest.raises(ValueError, match="scale_norm_dustbin"):
            g._student("cpu", 64, scale_norm_dustbin=invalid)


def test_clean_export_roundtrips_nondefault_dustbin():
    policy = dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)
    clean, cert = g.export_clean_student(size=64, **policy)
    assert g._dustbin_policy(clean) == cert["dustbin"] == policy
    assert cert["bitwise_max_abs"] == 0.


def test_protect_recent_validated_and_frozen():
    model = g._student("cpu", 64).eval()
    frames, mask = g._video(64, 1, torch.float32, 1, "cpu", 8)
    for invalid in (True, False, -1, 14, 2., "2"):
        with pytest.raises(ValueError, match="protect_recent"):
            g.build_pr2i_128m_o1_cudagraph_streamer(model, protect_recent=invalid)
    with g.build_pr2i_128m_o1_cudagraph_streamer(model, protect_recent=2) as stream:
        stream.reset(frames[0], mask)
        assert stream._engine.cfg.protect_recent == 2
        object.__setattr__(stream._engine.cfg, "protect_recent", 0)
        with pytest.raises(RuntimeError, match="protect_recent"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires GPU1"))])
def test_protect_recent_zero_matches_implicit_baseline_through_wrap(device):
    model = g._student(device, 64).eval()
    frames, mask = g._video(64, 21, torch.float32, 1, device, 8)
    opts = dict(kv_policy="transformed_age_qual", zero_copy_kv=True, min_commit_qual=0.)
    with (g.PR2ICUDAGraph128MStreamer(model, **opts) as baseline,
          g.PR2ICUDAGraph128MStreamer(model, **opts, protect_recent=0) as explicit):
        for t, frame in enumerate(frames):
            a, b = [s.step(frame) if t else s.reset(frame, mask) for s in (baseline, explicit)]
            assert all(torch.equal(a[key], b[key]) for key in g._LOGITS)
            if t:
                assert torch.equal(baseline.fifo_step, explicit.fifo_step)


@pytest.mark.parametrize("bad", [
    None, {}, {"overrides": []},
    dict(scale_norm_dustbin=0, dustbin_ref_tokens=1024),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=True),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024, extra=1),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024, overrides={}),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024, overrides={"mf": None}),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024,
         overrides={"mf": dict(scale_norm_dustbin=True, dustbin_ref_tokens=0)}),
    dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024,
         overrides={"mf": dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024)}),
])
def test_invalid_serialized_dustbin_rejected(bad):
    state = torch.nn.Linear(1, 1).state_dict()
    state._metadata[""]["g65_dustbin"] = bad
    with pytest.raises(ValueError, match="dustbin"):
        g._checkpoint_dustbin({}, state)


def test_dustbin_declarations_and_modules_must_match():
    model = g._student("cpu", 64)
    state = model.state_dict()
    base = g._dustbin_policy(model)
    policy = dict(base, overrides={"missing": g._dustbin_settings(True, 256)})
    state._metadata[""]["g65_dustbin"] = policy
    with pytest.raises(ValueError, match="unknown dustbin"):
        g._restore_dustbin(model, g._checkpoint_dustbin({}, state))
    with pytest.raises(ValueError, match="conflicting checkpoint"):
        g._checkpoint_dustbin({"dustbin_policy": base}, state)
    with pytest.raises(ValueError, match="model_config"):
        g._checkpoint_dustbin({"model_config": dict(base, dustbin_ref_tokens=256)}, state)


@pytest.mark.parametrize("sink,freeze", [(False, False), (True, False), (False, True), (True, True)])
def test_g74_ablation_contract(sink, freeze):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _build_mini_slimb_128m_qm

    assert g._ABLATION_KEYS == ("qm_refiner.absent_null_sink", "blocks.5.mixer.occ_freeze_scale",
                                "blocks.5.mixer.occ_freeze_bias")
    model = _build_mini_slimb_128m_qm(d_model=64)
    expected = dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=freeze)
    assert g._model_ablations(model) == g._checkpoint_ablations({}) == dict.fromkeys(expected, False)
    g._restore_ablations(model, expected)
    assert g._model_ablations(model) == g._checkpoint_ablations(model.state_dict()) == expected
    g._check_ablations(model, expected)
    with pytest.raises(RuntimeError, match="ablations"):
        g._check_ablations(model, dict(expected, qm_absent_null_sink=not sink))
    if sink:
        qm = model.qm_refiner
        assert qm._cross_attn.__func__ is g._sink_attention
        assert isinstance(qm.absent_null_sink, torch.nn.Parameter) and qm.absent_null_sink._no_weight_decay
        assert qm.absent_null_sink.shape == (qm.d_q,) and not qm.absent_null_sink.count_nonzero()
    if freeze:
        block = model.blocks[5]
        mixer = block.mixer
        assert block._gdn2_qkv_accepts_occ_freeze
        assert mixer.occ_freeze_scale.item() == 1.
        assert mixer.occ_freeze_bias.item() == 0.
        for param in (mixer.occ_freeze_scale, mixer.occ_freeze_bias):
            assert isinstance(param, torch.nn.Parameter) and param._no_weight_decay
        scale, bias = mixer.occ_freeze_scale, mixer.occ_freeze_bias
        g._restore_ablations(model, expected)
        assert mixer.occ_freeze_scale is scale and mixer.occ_freeze_bias is bias
        model.mid_corr_block.mf_bank = None
        with pytest.raises(ValueError, match="midpoint"):
            g._restore_ablations(model, expected)


@pytest.mark.parametrize("legacy", [False, True])
@torch.no_grad()
def test_g74_strict_native_roundtrip(tmp_path, monkeypatch, legacy):
    from second_opt.vos import models

    model = g._student("cpu", 64).eval()
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    g._restore_ablations(model, flags)
    model.qm_refiner.absent_null_sink.normal_()
    model.qm_refiner.delta_gates.fill_(0.1)
    model.qm_refiner.out_gate.fill_(0.1)
    model.blocks[5].mixer.occ_freeze_scale.fill_(1.5)
    model.blocks[5].mixer.occ_freeze_bias.fill_(-0.625)
    if legacy:
        mixer = model.blocks[5].mixer
        for name in ("occ_freeze_scale", "occ_freeze_bias"):
            value = getattr(mixer, name).detach().bfloat16()
            delattr(mixer, name)
            mixer.register_buffer(name, value)
        assert g._model_ablations(model) == flags
        assert len(g._ablation_snapshot(model)[0]) == 3
    state = model.state_dict()
    payload = dict(model_preset=g._PRESET, model_config=model.config.to_dict(),
                   g3_qm_cfg=model.qm_refiner.cfg.to_dict(), model_state_dict=state)
    path = tmp_path / "student.pt"
    torch.save(payload, path)
    build = models.build_vos_model
    loaded, meta = g._load_eval(path, torch.device("cpu"))
    assert models.build_vos_model is build and not loaded._load_state_dict_pre_hooks
    assert loaded._g65_ablations == meta["g65_ablations"] == g._model_ablations(loaded) == flags
    for name in g._ABLATION_KEYS:
        assert loaded.get_parameter(name)._no_weight_decay
    if legacy:
        assert next(loaded.parameters()).dtype == torch.float32
        assert all(loaded.get_parameter(k).dtype == torch.bfloat16 for k in g._ABLATION_KEYS[1:])
    actual = loaded.state_dict()
    assert actual.keys() == state.keys()
    assert all(g._bitwise(actual[k], v) for k, v in state.items())
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=g._SEED)
    full = model(frames, prompt, return_aux=False)
    out = loaded(frames, prompt, return_aux=False)
    assert all(g._bitwise(out[k], v) for k, v in full.items() if torch.is_tensor(v))
    cert = g._certify_export(model, loaded, frames, prompt)
    if legacy:
        g._restore_ablations(model, flags, state)
        g._check_ablation_weights(state, model, "promoted")
        assert all(model.get_parameter(key)._no_weight_decay for key in g._ABLATION_KEYS)
    assert cert["bitwise_max_abs"] == cert["extra_tensors"] == cert["future_frame_max_abs"] == 0
    with g.PR2ICUDAGraph128MStreamer(loaded, cuda_graph=False) as stream:
        stream.reset(frames[:, 0], prompt)
        block = loaded.blocks[5]
        for owner, name in ((loaded.qm_refiner, "absent_null_sink"), (block.mixer, "occ_freeze_scale"),
                            (block.mixer, "occ_freeze_bias"), (block.mixer, "use_occ_freeze"),
                            (block, "_gdn2_accepts_occ_freeze"), (block, "_gdn2_qkv_accepts_occ_freeze")):
            original = getattr(owner, name)
            if isinstance(original, bool):
                replacement = not original
            elif isinstance(original, torch.nn.Parameter):
                replacement = torch.nn.Parameter(original.clone(), requires_grad=False)
            else:
                replacement = original.clone()
            setattr(owner, name, replacement)
            with pytest.raises(RuntimeError, match="student changed"):
                stream.step(frames[:, 1])
            setattr(owner, name, original)
        mid = loaded.mid_corr_block
        for owner, name, replacement in ((loaded, "mid_requery_idx", loaded.mid_requery_idx + 1),
                                         (loaded, "mid_requery_idx", float(loaded.mid_requery_idx)),
                                         (loaded, "mid_corr_block", torch.nn.Identity()),
                                         (mid, "mf_bank", torch.nn.Identity()),
                                         (block, "_gdn2_qkv_accepts_occ_freeze", 1)):
            original = getattr(owner, name)
            setattr(owner, name, replacement)
            with pytest.raises(RuntimeError, match="student changed"):
                stream._check(frames[:, 1])
            setattr(owner, name, original)
        with monkeypatch.context() as patch:
            patch.setattr(torch, "equal", lambda *_: pytest.fail("host sync on replay"))
            stream._check(frames[:, 1])
        pointers = stream._pointers_now()
        stream._engine._drop_cudagraph_locked()
        assert stream._pointers_now() != pointers
        with pytest.raises(RuntimeError, match="student changed"):
            stream.step(frames[:, 1])

    with g.PR2ICUDAGraph128MStreamer(loaded, cuda_graph=False) as stream:
        stream.reset(frames[:, 0], prompt)
        stream._engine._invalidate_weight_caches()
        with pytest.raises(RuntimeError, match="student changed"):
            stream.step(frames[:, 1])

    with g.PR2ICUDAGraph128MStreamer(loaded, cuda_graph=False) as stream:
        stream.reset(frames[:, 0], prompt)
        del loaded.qm_refiner._cross_attn
        with pytest.raises(RuntimeError, match="student changed"):
            stream.step(frames[:, 1])

    bias = state.pop(g._ABLATION_KEYS[2])
    assert g._checkpoint_ablations(state) == dict(flags, gdn2_l5_soft_occ_freeze=False)
    assert not g._checkpoint_ablations({g._ABLATION_KEYS[2]: torch.zeros(())})["gdn2_l5_soft_occ_freeze"]
    torch.save(payload, path)
    constructed = []

    def record(*args, **kwargs):
        constructed.append(build(*args, **kwargs))
        return constructed[-1]

    monkeypatch.setattr(models, "build_vos_model", record)
    with pytest.raises(ValueError, match="occ_freeze_scale"):
        g._load_eval(path, torch.device("cpu"))
    assert models.build_vos_model is record and not constructed
    # The pre-hook now rejects missing ordinary keys even for a sole raw state.
    state[g._ABLATION_KEYS[2]] = bias
    del state["qm_refiner.delta_gates"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="model_state_dict keys differ from model state"):
        g._load_eval(path, torch.device("cpu"))
    assert models.build_vos_model is record and not constructed[0]._load_state_dict_pre_hooks


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
                    reason="requires GB300")
@torch.no_grad()
def test_g74_bf16_gluon_graph_replay(exported):
    model = g._student("cuda", 64).eval()
    model.load_state_dict(exported[0].state_dict(), strict=True)
    g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    rng = torch.Generator(device="cuda").manual_seed(74)
    model.qm_refiner.absent_null_sink.normal_(std=0.25, generator=rng)
    frames, prompt = g._video(512, 64, torch.bfloat16, 1, torch.device("cuda"), 74)
    with (g.PR2ICUDAGraph128MStreamer(model, cuda_graph=False) as eager,
          g.PR2ICUDAGraph128MStreamer(model) as graph):
        result = g._parity(eager, graph, frames, prompt)
        _assert_parity(result, 1)
        metrics = g._measure(graph, frames, prompt, 32, 32)
        assert metrics["replays"] == 32 and not any(metrics["allocator_deltas"].values())
        for stream in (eager, graph):
            assert stream.gdn2_gluon_calls == 2 * stream.logical_frames
            assert stream.gdn2_wave6_calls == 0


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3), reason="requires GB300"))])
@torch.no_grad()
def test_g74_sink_matches_g65_with_one_projection(amp, device, monkeypatch):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _build_mini_slimb_128m_qm

    model = _build_mini_slimb_128m_qm(d_model=64, device=device)
    g65._install_sink(model)
    assert g._model_ablations(model)["qm_absent_null_sink"]
    qm = model.qm_refiner
    qm.absent_null_sink.normal_()
    inputs = (torch.randn(2, qm.num_queries, qm.d_q), torch.randn(2, 19, qm.d_q),
              torch.randn(2, 19, qm.d_q), torch.randn(2, 1, 19) * 12.)
    inputs = tuple(t.to(device) for t in inputs)
    calls, blends = [], []
    provider = g._provider()
    blend = provider.g28b2_qm_absent_sink_blend

    def record(*args, **kwargs):
        blends.append(args[-1].dtype)
        return blend(*args, **kwargs)

    monkeypatch.setattr(provider, "g28b2_qm_absent_sink_blend", record)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        expected = g65._sink_attention(qm, *inputs)
        with qm.ca_q.register_forward_hook(lambda *_: calls.append(1)):
            actual = g._sink_attention(qm, *inputs)
        assert calls == [1]
        assert blends == [actual.dtype]
        if device == "cpu":
            assert g._bitwise(actual, expected)
            spatial = type(qm)._cross_attn(qm, *inputs)
            reference = provider._qm_absent_sink_blend_torch(
                qm.ca_q(inputs[0]), qm.absent_null_sink, inputs[-1].sigmoid(), spatial)
            assert g._bitwise(actual, reference)
        torch.testing.assert_close(actual, expected, atol=.016 if amp else 2e-6, rtol=0)
        with torch.enable_grad():
            grad_out = g._sink_attention(qm, *inputs)
            assert blends == [actual.dtype, grad_out.dtype]
            torch.testing.assert_close(grad_out, g65._sink_attention(qm, *inputs), atol=.016 if amp else 2e-6, rtol=0)


@pytest.mark.parametrize("direct_g65", [False, True])
@torch.no_grad()
def test_g74_streamer_sink_projections(direct_g65):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65

    model = g._student("cpu", 64).eval()
    if direct_g65:
        g65._install_sink(model)
    else:
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=False))
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=74)
    calls = []
    with g.PR2ICUDAGraph128MStreamer(model, cuda_graph=False) as stream, model.qm_refiner.ca_q.register_forward_hook(
            lambda *_: calls.append(1)):
        stream.reset(frames[:, 0], prompt)
        assert len(calls) == 2
        calls.clear()
        stream.step(frames[:, 1])
        assert len(calls) == 2


def test_g74_sink_orphans_and_inactive_parameters():
    from types import MethodType

    model = g._student("cpu", 64).eval()
    model.blocks[5].mixer.occ_freeze_scale = torch.nn.Parameter(torch.ones(()))
    with pytest.raises(ValueError, match="clean"):
        g.PR2ICUDAGraph128MStreamer(model)
    qm = model.qm_refiner
    qm._cross_attn = MethodType(g._sink_attention, qm)
    with pytest.raises(RuntimeError, match="ablations"):
        g._model_ablations(model)
    qm.absent_null_sink = torch.nn.Parameter(torch.zeros(qm.d_q))
    def _sink_attention(self, *args):
        return type(self)._cross_attn(self, *args)

    _sink_attention.__module__ = g._sink_attention.__module__
    for bad in (None, MethodType(_sink_attention, qm), MethodType(type(qm)._cross_attn, qm),
                MethodType(g._sink_attention, model)):
        qm._cross_attn = bad
        with pytest.raises(RuntimeError, match="ablations"):
            g._model_ablations(model)


def test_g74_versioned_ablations_and_flags():
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _build_mini_slimb_128m_qm

    model = _build_mini_slimb_128m_qm(d_model=64)
    g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    block = model.blocks[5]
    for bad in ("False", 1, None):
        block._gdn2_qkv_accepts_occ_freeze = bad
        with pytest.raises(RuntimeError, match="occupancy flags"):
            g._model_ablations(model)
    block._gdn2_qkv_accepts_occ_freeze = False
    assert g._model_ablations(model)["gdn2_l5_soft_occ_freeze"]
    with torch.inference_mode():
        block.mixer.occ_freeze_scale = torch.nn.Parameter(torch.ones(()))
    with pytest.raises(ValueError, match="inference_mode"):
        g._model_ablations(model)


def test_g74_concurrent_native_loads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from second_opt.vos import models, model_soup

    class QM(torch.nn.Module):
        _cross_attn = None

    def build():
        model = torch.nn.Module()
        qm = model.qm_refiner = QM()
        qm.d_q = 256
        qm.base_queries = torch.zeros(1, 256)
        return model

    monkeypatch.setattr(models, "build_vos_model", build)
    entered, proceed = threading.Event(), threading.Event()

    def load(payload, pause):
        from second_opt.vos.models import build_vos_model
        state = load_checkpoint_state_dict(payload, which="raw")  # injected by _load_native
        if pause:
            entered.set()
            assert proceed.wait(10)
        model = build_vos_model()
        model.load_state_dict(state, strict=True)
        return model, {}

    def run(i):
        state = {g._ABLATION_KEYS[0]: torch.full((256,), float(i))}
        return g._load_native(model_soup, load, dict(model_state_dict=state), i == 0)[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(run, 0)
        assert entered.wait(10)
        try:
            others = [pool.submit(run, i) for i in range(1, 4)]
            assert not models.build_vos_model()._load_state_dict_pre_hooks
        finally:
            proceed.set()
        for i, future in enumerate([first, *others]):
            model = future.result(timeout=15)
            assert not model._load_state_dict_pre_hooks
            assert (model.qm_refiner.absent_null_sink == i).all()
    assert models.build_vos_model is build


@pytest.mark.parametrize("which,other", [("raw", "ema_state_dict"), ("ema", "model_state_dict"),
                                         ("raw", None), ("ema", None)])
def test_g74_native_ordinary_sibling_schema(monkeypatch, which, other):
    from second_opt.vos import models, model_soup

    def build():
        model = torch.nn.Module()
        model.qm_refiner = torch.nn.Module()
        model.qm_refiner.delta_gates = torch.nn.Parameter(torch.zeros(2, 256))
        model.qm_refiner.ca_q = torch.nn.Linear(256, 256, bias=False)
        return model

    def load(payload):
        from second_opt.vos.models import build_vos_model
        state = load_checkpoint_state_dict(payload, which=which)  # injected by _load_native
        model = build_vos_model()
        model.load_state_dict(state, strict=True)
        return model, {}

    monkeypatch.setattr(models, "build_vos_model", build)
    valid = build().state_dict()
    for name, tensor in valid.items():
        with torch.inference_mode():
            inference = tensor.clone()
        for bad in (torch.tensor(1), tensor.long(), tensor.flatten(), torch.full_like(tensor, torch.nan),
                    torch.full_like(tensor, 1e50, dtype=torch.float64), torch._efficientzerotensor(tensor.shape), inference):
            selected = model_soup.STATE_DICT_KEYS[which]
            payload = {selected: valid}
            payload[other or selected] = {**valid, name: bad}
            with pytest.raises(ValueError, match=f"{other or selected}.{name}"):
                g._load_native(model_soup, load, payload)


@pytest.mark.parametrize("both", [False, True])
def test_g74_native_rejects_destination_overflow(tmp_path, both):
    model = g._student("cpu", 64)
    if both:
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    state = model.state_dict()
    name = "qm_refiner.delta_gates"
    state[name] = torch.full_like(state[name], 1e50, dtype=torch.float64)
    path = tmp_path / "overflow.pt"
    torch.save(dict(model_preset=g._PRESET, model_config=model.config.to_dict(),
                    g3_qm_cfg=model.qm_refiner.cfg.to_dict(), model_state_dict=state), path)
    with pytest.raises(ValueError, match="nonfinite checkpoint weight at model_state_dict.qm_refiner.delta_gates"):
        g._load_eval(path, torch.device("cpu"))


def test_g74_native_rejects_invalid_sources_before_build():
    from second_opt.vos import model_soup

    def load(payload):
        load_checkpoint_state_dict(payload, which="raw")  # injected by _load_native
        pytest.fail("malformed state reached construction")

    sink, scale, bias = g._ABLATION_KEYS
    for key, bad in ((scale, torch.tensor(1)), (bias, torch.tensor(torch.nan)),
                     (sink, torch.full((256,), torch.inf)), (scale, torch.ones(1, 1, 1)),
                     (sink, torch.zeros(255)), (bias, 1.)):
        state = {sink: torch.ones(256), scale: torch.ones(()), bias: torch.zeros(1), key: bad}
        with pytest.raises(ValueError, match=key):
            g._load_native(model_soup, load, dict(model_state_dict=state))
    valid = {sink: torch.ones(256), scale: torch.ones(()), bias: torch.zeros(1)}
    with pytest.raises(ValueError, match="writer_aux"):
        g._load_native(model_soup, load, dict(model_state_dict=valid, writer_aux=torch.ones(1)))
    for name in ("ema_state_dict", "state_dict", "student_state_dict", "model"):
        for bad in (42, {}, {scale: torch.ones(())}, {sink: torch.ones(256)},
                    {**valid, sink: torch.ones(256, dtype=torch.long)}, {**valid, sink: torch.zeros(255)},
                    {**valid, bias: torch.tensor(torch.nan)}, {**valid, scale: torch.tensor(1e50, dtype=torch.float64)}):
            with pytest.raises(ValueError):
                g._load_native(model_soup, load, {"model_state_dict": valid, name: bad})
    from collections import OrderedDict
    sibling = OrderedDict(valid)
    for metadata in ({"": {"nested": {torch.ones(()): "hidden"}}}, torch.ones(())):
        sibling._metadata = metadata
        with pytest.raises(ValueError, match="unexpected checkpoint tensor.*_metadata"):
            g._load_native(model_soup, load, dict(model_state_dict=valid, ema_state_dict=sibling))


@torch.no_grad()
def test_g74_g65_active_export_and_post_close_native(tmp_path):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g62_pr2i_stage3_realsoup_repin_sm103 import ProbeTeacher

    torch.random.default_generator.manual_seed(74)
    raw = g65._student(torch.device("cpu"), 64)
    raw.qm_refiner.out_gate.fill_(.1)
    raw.qm_refiner.delta_gates.fill_(.1)
    raw.qm_refiner.ca_q.weight.normal_(std=.25)
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=74)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with g65.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3, **flags) as bridge:
        raw.qm_refiner.absent_null_sink.normal_(std=.25)
        raw.blocks[5].mixer.occ_freeze_bias.fill_(-.625)
        active = bridge.export_clean_student()
        assert g._model_ablations(raw) == g._model_ablations(active) == flags
        cert = g._certify_export(raw.eval(), active, frames, prompt)
        assert cert["bitwise_max_abs"] == 0.
        active.blocks[5].mixer.occ_freeze_bias.zero_()
        with pytest.raises(RuntimeError, match="changed ablation weight"):
            g._certify_export(raw, active, frames, prompt)
        del active
        # Copy the active weights through G65's own restoration hook without
        # retaining training hooks or sharing the bridge's temporary tensors.
        active_ref = g65._student(torch.device("cpu"), 64).eval()
        active_ref.load_state_dict(raw.state_dict(), strict=True)
        assert g._model_ablations(active_ref) == flags
        assert active_ref.qm_refiner.absent_null_sink.data_ptr() != raw.qm_refiner.absent_null_sink.data_ptr()
    assert not any(g._model_ablations(raw).values())
    clean = bridge.export_clean_student()
    with pytest.raises(RuntimeError, match="raw and clean ablations differ"):
        g._certify_export(raw, clean, frames, prompt)
    cert = g._certify_export(active_ref, clean, frames, prompt)
    assert cert["bitwise_max_abs"] == cert["future_frame_max_abs"] == 0.
    del active_ref
    path = tmp_path / "post_close.pt"
    torch.save(dict(model_config=clean.config.to_dict(), model_preset=g._PRESET,
                    g3_qm_cfg=clean.qm_refiner.cfg.to_dict(), model_state_dict=clean.state_dict()), path)
    loaded, meta = g._load_eval(path, torch.device("cpu"))
    assert loaded._g65_ablations == meta["g65_ablations"] == g._model_ablations(loaded) == flags
    for key in g._ABLATION_KEYS:
        assert g._bitwise(loaded.state_dict()[key], clean.state_dict()[key])


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
                    reason="requires GB300")
@torch.no_grad()
def test_g74_gpu_graph_against_native_pr2k_g65(exported):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as runner

    device = torch.device("cuda")
    native = g65._student(device, 64).eval()
    native.load_state_dict(exported[0].state_dict(), strict=True)
    g65._install_sink(native)
    g65._soft_freeze(native)
    native.qm_refiner.absent_null_sink.normal_(std=.25, generator=torch.Generator(device=device).manual_seed(74))
    native.blocks[5].mixer.occ_freeze_bias.fill_(-.625)
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=74)
    frames, prompt = frames.to(device), prompt.to(device)
    full = native(frames, prompt, return_aux=False)
    model = g._student(device, 64).eval()
    g._restore_ablations(model, g._checkpoint_ablations(native.state_dict()))
    model.load_state_dict(native.state_dict(), strict=True)
    assert native.qm_refiner._cross_attn.__func__ is g65._sink_attention
    assert model.qm_refiner._cross_attn.__func__ is g._sink_attention
    expected = {k: full[k].transpose(0, 2) for k in g._LOGITS}
    errors = []
    with g.PR2ICUDAGraph128MStreamer(model, dtype=torch.float32, cuda_graph=True) as stream:
        for i, frame in enumerate(frames.unbind(1)):
            out = stream.reset(frame, prompt) if i == 0 else stream.step(frame)
            errors.append(g._delta(out, {k: v[:, i:i+1] for k, v in expected.items()}))
        assert stream.graph_active and stream.replays == 15
    row = runner._window_metrics(torch.stack(errors), expected, runner._FULL_WINDOW_ATOL, runner._FULL_WINDOW_RTOL)
    assert row["passed"], row


@torch.no_grad()
def test_freeze_native_multi_object_forward():
    model = g._student("cpu", 64).eval()
    g._restore_ablations(model, dict(qm_absent_null_sink=False, gdn2_l5_soft_occ_freeze=True))
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 2, seed=g._SEED)
    assert frames.shape[:2] == (1, 16) and prompt.shape[:2] == (1, 2)
    out = model(frames, prompt, valid_objects=torch.tensor([[True, True]]), return_aux=False)
    assert out["mask_logits"].numel() == 16 * 2 * 64 * 64
    assert out["mask_logits"].isfinite().all()


def test_freeze_midpoint_time_major_valid_objects():
    class Mid(torch.nn.Module):
        def forward(self, x, prompt_mask, *, valid_objects):
            return {"occ_logit_mid": torch.arange(32.).reshape(1, 16, 2)}

    out = g._mid_occ_reduce_forward(Mid(), torch.zeros(1, 16), torch.zeros(1, 2, 4, 4),
                                    valid_objects=torch.tensor([[False, True]]))
    assert torch.equal(out["occ_logit_mid"], torch.arange(1., 32., 2.).view(1, 16))


def test_g65_sink_metadata_on_external_student():
    model = g._student("cpu", 64)
    state = model.state_dict()
    state[g._ABLATION_KEYS[0]] = torch.ones(model.qm_refiner.d_q)
    flags = g._checkpoint_ablations(state)
    metadata = state._metadata[""]
    for bad in (0, True, float("nan"), float("inf"), "25"):
        metadata["qm_absent_null_sink_lr_scale"] = bad
        with pytest.raises(ValueError, match="lr_scale"):
            g._restore_ablations(model, flags, state)
        assert not hasattr(model.qm_refiner, "absent_null_sink")
    metadata["qm_absent_null_sink_lr_scale"] = 25.
    g._restore_ablations(model, flags, state)
    model.load_state_dict(state, strict=True)
    sink = model.qm_refiner.absent_null_sink
    assert sink._muon_lr_scale == sink._lr_scale == model.qm_refiner._g65_absent_null_sink_lr_scale == 25.
    assert not g._provider()._model_has_any_hooks(model)


@pytest.mark.parametrize("bad", [0, False, "64", (), (64,), [64, 64, 64], [True, 2], [2, False],
                                 (0, 32), (32, -1), (32., 64), [64, "32"]])
def test_u1_rope_settings_strict(bad):
    with pytest.raises(ValueError, match="rope_ref_hw"):
        g._u1_rope_settings(True, bad)


def test_policy_integer_bounds():
    limit = 1 << 24
    assert g._dustbin_settings(True, limit)["dustbin_ref_tokens"] == limit
    assert g._u1_rope_settings(True, (limit, limit))["rope_ref_hw"] == [limit, limit]
    for oversized in (limit + 1, 10**400):
        with pytest.raises(ValueError, match="dustbin_ref_tokens"):
            g._dustbin_settings(True, oversized)
        for dims in ((oversized, 32), [32, oversized]):
            with pytest.raises(ValueError, match="rope_ref_hw"):
                g._u1_rope_settings(True, dims)


def test_u1_rope_schema_and_selected_checkpoint_state():
    base = dict(fov_norm_rope=True, rope_ref_hw=[64, 32])
    other = dict(fov_norm_rope=False, rope_ref_hw=None)
    assert g._u1_rope_settings(True, (64, 32)) == base
    assert g._u1_rope_settings(False, None) == other
    for flag in (0, 1, None, "on", 1.):
        with pytest.raises(ValueError, match="fov_norm_rope"):
            g._u1_rope_settings(flag, None)
    for invalid in (None, {}, {"fov_norm_rope": True}, dict(base, extra=True), dict(base, overrides={}),
                    dict(base, overrides=[]), dict(base, overrides={"": other}), dict(base, overrides={1: other}),
                    dict(base, overrides={"a": base}), dict(base, overrides={"a": dict(other, extra=1)})):
        with pytest.raises(ValueError, match="u1_rope"):
            g._validated_u1_rope(invalid)
    state = torch.nn.Linear(1, 1).state_dict()
    assert g._checkpoint_u1_rope({"model_config": base}, state) is None
    payload = {"u1_rope_policy": dict(base, rope_ref_hw=(64, 32))}
    assert g._checkpoint_u1_rope(payload, state) == base
    state._metadata[""]["g65_u1_rope"] = base
    assert g._checkpoint_u1_rope({}, state) == g._checkpoint_u1_rope(payload, state) == base
    with pytest.raises(ValueError, match="conflicting"):
        g._checkpoint_u1_rope({"u1_rope_policy": other}, state)
    state._metadata[""] = None
    with pytest.raises(ValueError, match="metadata"):
        g._checkpoint_u1_rope({}, state)


@torch.no_grad()
def test_u1_rope_native_noop_restore_overrides_and_replay_guard():
    model = g._student("cpu", 64).eval()
    mixers = dict(g._rope_mixers(model))
    assert list(mixers) == [f"blocks.{i}.mixer" for i in (1, 2, 3, 5, 6, 7)]
    native = g._u1_rope_settings(True, (4, 4))
    assert g._u1_rope_policy(model) == native
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    rgb = torch.stack(frames, 1)
    before = model(rgb, prompt, return_aux=False)
    caches = [m._get_rope((1, 4, 4), rgb.device) for m in mixers.values()]
    versions = [t._version for t in model.buffers()]
    g._restore_u1_rope(model, None)
    g.apply_u1_rope_and_dustbin_policy(model)
    assert g._effective_u1_rope_policy(model) == native
    assert g._dustbin_policy(model) == g._dustbin_settings(False, 1024)
    assert [t._version for t in model.buffers()] == versions
    for mixer, cached in zip(mixers.values(), caches, strict=True):
        assert mixer._get_rope((1, 4, 4), rgb.device) is cached
    after = model(rgb, prompt, return_aux=False)
    assert all(g._bitwise(before[k], after[k]) for k in g._LOGITS)
    base = g._u1_rope_settings(True, (64, 64))
    with pytest.raises(ValueError, match="unknown u1_rope"):
        g._restore_u1_rope(model, dict(base, overrides={"missing": native}))
    assert g._u1_rope_policy(model) == native
    policy = dict(base, overrides={"blocks.1.mixer": g._u1_rope_settings(False, None),
                                   "blocks.7.mixer": g._u1_rope_settings(True, (32, 48))})
    g._restore_u1_rope(model, policy)
    assert g._effective_u1_rope_policy(model) == policy
    assert model.blocks[5].mixer._default_rope_ref_hw == (64, 64)
    assert model.blocks[7].mixer._default_rope_ref_hw == (32, 48)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        assert stream.u1_rope_policy == policy
        stream.reset(frames[0], prompt)
        for i in (5, 7):
            mixer = model.blocks[i].mixer
            original = mixer._rope_ref_hw
            mixer.set_fov_norm_rope(True, ref_hw=(17, 19))
            with pytest.raises(RuntimeError, match="u1_rope"):
                stream.step(frames[1])
            with pytest.raises(RuntimeError, match="serialized u1_rope"):
                g._check_u1_rope(model, policy)
            assert stream.step_idx == 1
            mixer.set_fov_norm_rope(True, ref_hw=original)


@torch.no_grad()
def test_u1_rope_replay_checks_live_flags_without_tensor_ops_or_allocations():
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoTensorOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"unexpected tensor operation during replay check: {func}")

    model = g._student("cpu", 64).eval()
    attn, gdn = model.blocks[2].mixer, model.blocks[5].mixer
    assert attn.use_3d_rope is True and gdn.use_2d_rope is True
    assert not hasattr(gdn, "use_3d_rope")
    attn.use_2d_rope = False  # Exercise an explicitly disabled flag as well as missing flags.
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], prompt)
        frame = frames[1]
        for _ in range(8):
            stream._check(frame)
        with NoTensorOps(), torch.autograd.profiler.profile(profile_memory=True, use_kineto=False) as prof:
            for _ in range(64):
                stream._check(frame)
        assert sum(max(0, event.cpu_memory_usage) for event in prof.function_events) == 0

        tensor = torch.tensor(True)
        bank = model.mid_corr_block.mf_bank
        for owner, name, policy, changes in (
            (attn, "use_3d_rope", "u1_rope", (False, 1, tensor)),
            (gdn, "use_2d_rope", "u1_rope", (False, 1, tensor)),
            (attn, "use_2d_rope", "u1_rope", (True, 0)),
            (attn, "_fov_norm_rope", "u1_rope", (False, tensor)),
            (attn, "_rope_ref_hw", "u1_rope", ((tensor, 4),)),
            (bank, "scale_norm_dustbin", "dustbin", (True, tensor)),
            (bank, "dustbin_ref_tokens", "dustbin", (True, tensor)),
        ):
            original = getattr(owner, name)
            for value in changes:
                setattr(owner, name, value)
                with NoTensorOps(), pytest.raises(RuntimeError, match=policy):
                    stream.step(frame)
            delattr(owner, name)
            with NoTensorOps(), pytest.raises(RuntimeError, match=policy):
                stream.step(frame)
            setattr(owner, name, original)
        for value in (False, None):
            gdn.use_3d_rope = value
            with NoTensorOps(), pytest.raises(RuntimeError, match="u1_rope"):
                stream.step(frame)
        del gdn.use_3d_rope
        stream._check(frame)
        assert stream.step_idx == 1 and stream.replays == 0

    for mixer, flag in ((attn, "use_3d_rope"), (gdn, "use_2d_rope")):
        for invalid in (1, None, tensor):
            setattr(mixer, flag, invalid)
            with NoTensorOps(), pytest.raises(ValueError, match=flag):
                g._policy_owners(model)
        setattr(mixer, flag, True)


@torch.no_grad()
def test_u1_rope_replay_rejects_in_place_list_mutation():
    model = g._student("cpu", 64).eval()
    ref = [32, 32]
    model.blocks[2].mixer._rope_ref_hw = ref
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], prompt)
        ref[0] = 64
        assert stream.u1_rope_policy["overrides"]["blocks.2.mixer"]["rope_ref_hw"] == [32, 32]
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@torch.no_grad()
def test_u1_rope_replay_rejects_replaced_mixer_with_same_policy():
    model = g._student("cpu", 64).eval()
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        stream.reset(frames[0], prompt)
        block = model.blocks[2]
        block.mixer = copy(block.mixer)
        assert g._u1_rope_policy(model) == stream.u1_rope_policy
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@torch.no_grad()
def test_u1_rope_replay_rejects_replaced_block():
    student = g._student("cpu", 64).eval()
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    replacement = deepcopy(student.blocks[2])
    replacement.mixer.set_fov_norm_rope(True, ref_hw=(17, 19))
    with g.PR2ICUDAGraph128MStreamer(student) as stream:
        stream.reset(frames[0], prompt)
        student.blocks[2] = replacement
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@torch.no_grad()
def test_u1_rope_replay_rejects_changed_container_and_nonblock_owner():
    student = g._student("cpu", 64).eval()
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    student.extra_rope = torch.nn.Identity().eval()
    student.extra_rope._fov_norm_rope = True
    student.extra_rope._rope_ref_hw = (4, 4)
    with g.PR2ICUDAGraph128MStreamer(student) as stream:
        stream.reset(frames[0], prompt)
        blocks = student.blocks
        student.blocks = torch.nn.ModuleList(blocks).eval()
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        student.blocks = blocks
        blocks.append(torch.nn.Identity().eval())
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        del blocks[-1]
        student.extra_rope = copy(student.extra_rope)
        with pytest.raises(RuntimeError, match="u1_rope"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@torch.no_grad()
@pytest.mark.parametrize("attr", ["anchor_cv_in", "mid_corr_block", "mid_corr_block.mf_bank"])
def test_dustbin_replay_rejects_replaced_owner_with_same_policy(attr):
    student = g._student("cpu", 64).eval()
    frames, prompt = g._video(64, 1, torch.float32, 1, "cpu", 78)
    path, _, leaf = attr.rpartition(".")
    parent = student.get_submodule(path)
    replacement = deepcopy(getattr(parent, leaf))
    with g.PR2ICUDAGraph128MStreamer(student) as stream:
        stream.reset(frames[0], prompt)
        setattr(parent, leaf, replacement)
        assert g._dustbin_policy(student) == stream.dustbin
        with pytest.raises(RuntimeError, match="dustbin"):
            stream.step(frames[1])
        assert stream.step_idx == 1


@torch.no_grad()
def test_u1_rope_dustbin_dual_resolution_native_parity():
    from second_opt.vos.models import CorrHyena4DV3
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g28_128m_o1_stream_sm103 import _check_native_dustbin

    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(78)
        model = g._student(device, 512).eval()
    assert isinstance(model, CorrHyena4DV3)
    assert g._u1_rope_policy(model) == g._u1_rope_settings(True, (32, 32))
    g.apply_u1_rope_and_dustbin_policy(model, u1_ref_hw=(64, 64), dustbin_ref_tokens=4096)
    for size in (512, 1024):
        h = size // model.config.patch_size
        frames, prompt = g._video(size, 1, torch.float32, 1, device, 78)
        native = model(torch.stack(frames, 1), prompt, return_aux=False)
        with g.PR2ICUDAGraph128MStreamer(model) as stream:
            assert stream.u1_rope_policy == g._u1_rope_settings(True, (64, 64))
            assert stream.dustbin == g._dustbin_settings(True, 4096)
            engine = stream._engine
            for i, frame in enumerate(frames):
                out = stream.step(frame) if i else stream.reset(frame, prompt)
                # Full-window and T=1 FP32 reductions use different operation orders.
                for key in g._LOGITS:
                    torch.testing.assert_close(out[key], native[key][:, i:i+1], atol=1e-5, rtol=0.)
            # Require bitwise parity for both policy-dependent computations,
            # including the centered pooled keys used by the full controller.
            for _, mixer in g._rope_mixers(model):
                expected = mixer._get_rope((1, h, h), device)
                if getattr(mixer, "use_2d_rope", False):
                    actual = engine._get_gdn2_rope(mixer, h, h, device)
                else:
                    actual = engine._get_step_rope(mixer, h, h, True, device)
                    pooled = mixer._get_asym_kv_rope((2, h, h), device, stride=mixer.asym_kv_stride)
                    expected = (*expected, *(t[h*h:] for t in pooled))
                assert all(g._bitwise(a, b) for a, b in zip(actual, expected, strict=True))
        with g.PR2ICUDAGraph128MStreamer(model) as stream:
            _check_native_dustbin(stream._engine, size, 4096)


@torch.no_grad()
def _check_swap(device, size, objects, ablations, dtype=torch.float32):
    graph = device.type == "cuda"
    frames, prompt = g._video(size, 17 if graph else 3, dtype, objects, device, 80)
    old, new = (g._student(device, 64).eval() for _ in range(2))
    if ablations:
        for model in (old, new):
            g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
        new.qm_refiner.absent_null_sink.normal_()
        new.blocks[5].mixer.occ_freeze_scale.fill_(1.25)
        new.blocks[5].mixer.occ_freeze_bias.fill_(-0.5)
    new.qm_refiner.delta_gates.fill_(0.1)
    new.qm_refiner.out_gate.fill_(0.1)

    def pointers(stream):
        rope = tuple(tuple(t.data_ptr() for pair in e._gdn2_rope_cache.values() for t in pair)
                     for e in stream._engines)
        if graph:
            assert all(rope)
        return (stream._storage_pointers(), stream._input.data_ptr(),
                {k: v.data_ptr() for k, v in stream._outputs.items()}, rope)

    with (g.PR2ICUDAGraph128MStreamer(old, cuda_graph=graph, dtype=dtype) as stream,
          g.PR2ICUDAGraph128MStreamer(new, cuda_graph=graph, dtype=dtype) as cold):
        stream.reset(frames[0], prompt)
        stream.step(frames[1])
        graphs = tuple(stream._graphs)
        assert len(graphs) == (15 if graph else 0)
        before = pointers(stream)
        gens = [e._cache_gen for e in stream._engines]
        state = {key: value.cpu() for key, value in new.state_dict().items()}
        stream.swap_weights_inplace(state)
        assert stream.step_idx == 0
        with pytest.raises(RuntimeError, match="reset"):
            stream.step(frames[1])
        for i, frame in enumerate(frames):
            out = stream.step(frame) if i else stream.reset(frame, prompt)
            ref = cold.step(frame) if i else cold.reset(frame, prompt)
            for key in g._LOGITS:
                assert torch.equal(out[key].contiguous().view(torch.int16),
                                   ref[key].contiguous().view(torch.int16)), (i, key)
        assert tuple(stream._graphs) == graphs
        assert pointers(stream) == before
        assert [e._cache_gen for e in stream._engines] == gens
        assert all(g._bitwise(v.cpu(), state[k]) for k, v in old.state_dict().items())


@pytest.mark.parametrize("ablations", [False, True])
def test_swap_weights_cpu(ablations):
    _check_swap(torch.device("cpu"), 64, 2 if ablations else 1, ablations)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
                    reason="requires GB300")
@pytest.mark.parametrize("size", [512, 1024])
@pytest.mark.parametrize("objects", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ablations", [False, True])
def test_swap_weights_graph(size, objects, dtype, ablations):
    _check_swap(torch.device("cuda"), size, objects, ablations, dtype)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
                    reason="requires GB300")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_swap_before_reset_binds_cuda_stream(dtype):
    device = torch.device("cuda")
    owner, other = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(owner):
        model = g._student(device, 64).eval()
        g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
        frames, mask = g._video(512, 1, dtype, 1, device, 80)
        with g.PR2ICUDAGraph128MStreamer(model, dtype=dtype) as stream:
            state = model.state_dict()
            key = "blocks.0.mixer.wq.weight"
            state[key] = torch.zeros_like(state[key], device="cpu")
            stream.swap_weights_inplace(state)
            assert stream._owner == owner
            with torch.cuda.stream(other), pytest.raises(RuntimeError, match="use the same CUDA stream"):
                stream.reset(frames[0], mask)
            stream.reset(frames[0], mask)
            stream.step(frames[1])
            assert stream.graph_active and stream.replays == 1
            assert not model.blocks[0].mixer.wq.weight.count_nonzero()


@torch.no_grad()
def test_swap_aliased_weights():
    model = g._student("cpu", 64).eval()
    q, k = "blocks.0.mixer.wq.weight", "blocks.0.mixer.wk.weight"
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        state = model.state_dict()
        old_q, old_k = state[q].clone(), state[k].clone()
        state[q], state[k] = state[k], state[q]
        stream.swap_weights_inplace(state)
        state = model.state_dict()
        assert torch.equal(state[q], old_k) and torch.equal(state[k], old_q)
        state[q] = state[q].T
        stream.swap_weights_inplace(state)
        assert torch.equal(model.state_dict()[q], old_k.T)
        state = model.state_dict()
        state[q] = torch._neg_view(state[q])
        stream.swap_weights_inplace(state)
        assert torch.equal(model.state_dict()[q], -old_k.T)


@pytest.mark.parametrize("layout", ["identical", "partial", "expanded", "strided", "negative", "disjoint"])
@torch.no_grad()
def test_swap_destination_storage(layout):
    model = g._student("cpu", 64).eval()
    q, k = "blocks.0.mixer.wq.weight", "blocks.0.mixer.wk.weight"
    requested = model.state_dict()
    installed = requested.copy()
    weight = requested[q]
    error = "destination parameters share overlapping storage"
    if layout == "identical":
        installed[k] = weight
    elif layout in ("partial", "disjoint"):
        flat = torch.ones(2 * weight.numel())
        offset = 1 if layout == "partial" else weight.numel()
        installed[q] = flat[:weight.numel()].view_as(weight)
        installed[k] = flat[offset:offset + weight.numel()].view_as(weight)
    elif layout == "negative":
        installed[k] = torch._neg_view(requested[k])
        error = "not writable"
    else:
        installed[k] = requested[k].as_strided(weight.shape, (0 if layout == "expanded" else 1, 1))
        error = "internally overlapping"
    model.load_state_dict(installed, assign=True)
    requested[q] = torch.zeros_like(weight)
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        if layout == "disjoint":
            stream.swap_weights_inplace(requested)
            assert all(torch.equal(model.state_dict()[key], requested[key]) for key in (q, k))
            return
        before = {key: installed[key].clone() for key in (q, k)}
        with pytest.raises(RuntimeError, match=error):
            stream.swap_weights_inplace(requested)
        assert tuple(t._version for t in stream._weights) == stream._versions
        assert all(torch.equal(model.state_dict()[key], value) for key, value in before.items())


@torch.no_grad()
def test_swap_distinct_students_sharing_storage():
    model, alias = (g._student("cpu", 64).eval() for _ in range(2))
    alias.load_state_dict(model.state_dict(), assign=True)
    q = "blocks.0.mixer.wq.weight"
    state = model.state_dict()
    original = state[q].clone()
    key = ("cpu", state[q].untyped_storage().data_ptr())
    state[q] = torch.zeros_like(original)
    with g.PR2ICUDAGraph128MStreamer(model) as first:
        with g.PR2ICUDAGraph128MStreamer(alias) as second:
            for stream in (first, second):
                with pytest.raises(RuntimeError, match="another live G63B streamer shares weight storage"):
                    stream.swap_weights_inplace(state)
                assert tuple(t._version for t in stream._weights) == stream._versions
            assert torch.equal(alias.state_dict()[q], original)
        assert set(g._LIVE_STORAGE_OWNERS[key]) == {first}
        first.swap_weights_inplace(state)
        assert not model.state_dict()[q].count_nonzero()
    assert key not in g._LIVE_STORAGE_OWNERS
    transient = g.PR2ICUDAGraph128MStreamer(alias)
    ref = weakref.ref(transient)
    del transient
    gc.collect()
    assert ref() is None and key not in g._LIVE_STORAGE_OWNERS


@pytest.mark.parametrize("failure", ["transfer", "copy", "rollback"])
@torch.no_grad()
def test_swap_failure_preserves_student(monkeypatch, failure):
    model = g._student("cpu", 64).eval()
    q, k = "blocks.0.mixer.wq.weight", "blocks.0.mixer.wk.weight"
    original = model.state_dict()
    state = original.copy()
    before = {name: original[name].clone() for name in (q, k)}
    for name in before:
        state[name] = torch.zeros_like(original[name])
    transfer, copy_into = torch.Tensor.to, torch.Tensor.copy_
    staged = []

    def fail_transfer(t, *args, **kwargs):
        if "device" in kwargs:
            if t is state[q]:
                staged.append(q)
            if t is state[k]:
                assert staged == [q]
                raise RuntimeError("injected transfer failure")
        return transfer(t, *args, **kwargs)

    def fail_copy(t, *args, **kwargs):
        result = copy_into(t, *args, **kwargs)
        if t.data_ptr() == original[k].data_ptr():
            assert not original[q].count_nonzero()
            raise RuntimeError("injected copy failure")
        return result

    restore = torch.ops.aten.copy_.default

    def fail_restore(t, backup):
        if t.data_ptr() == original[k].data_ptr():
            raise RuntimeError("injected rollback failure")
        return restore(t, backup)

    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        if failure == "transfer":
            monkeypatch.setattr(torch.Tensor, "to", fail_transfer)
        else:
            monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
        if failure == "rollback":
            monkeypatch.setattr(torch.ops.aten.copy_, "default", fail_restore)
        versions = stream._versions
        with pytest.raises(RuntimeError, match="injected (transfer|copy) failure") as exc:
            stream.swap_weights_inplace(state)
        assert torch.equal(original[q], before[q])
        if failure == "rollback":
            assert str(exc.value.__cause__) == "injected rollback failure"
            assert not original[k].count_nonzero()
        else:
            assert torch.equal(original[k], before[k])
        if failure == "transfer":
            assert tuple(p._version for p in stream._weights) == versions
        else:
            assert stream._engine is None


def test_swap_rejects_invalid_state_and_closes_on_mutation_error(monkeypatch):
    model = g._student("cpu", 64).eval()
    state = model.state_dict()
    key = "qm_refiner.delta_gates"
    t = state[key]
    with torch.inference_mode():
        inference = t.clone()
    with g.PR2ICUDAGraph128MStreamer(model) as stream:
        versions = stream._versions
        missing = state.copy()
        del missing[key]
        with pytest.raises(TypeError):
            stream.swap_weights_inplace([])
        for bad in (missing, dict(state, extra=t), *(dict(state, **{key: v}) for v in (
                inference, t.long(), t.unsqueeze(0), torch.full_like(t, float("nan")),
                torch.full_like(t, float("inf")), torch.full_like(t, 1e100, dtype=torch.float64)))):
            with pytest.raises(ValueError):
                stream.swap_weights_inplace(bad)
            assert tuple(p._version for p in stream._weights) == versions
        model.qm_refiner.train()
        with pytest.raises(RuntimeError, match="student changed"):
            stream.swap_weights_inplace(state)
        model.eval()

        def fail():
            raise KeyboardInterrupt

        monkeypatch.setattr(stream._engine, "refresh_weight_caches_inplace", fail)
        before = t.clone()
        state[key] = t + 1
        with pytest.raises(KeyboardInterrupt):
            stream.swap_weights_inplace(state)
        assert torch.equal(t, before)
        assert stream._engine is None
        with pytest.raises(RuntimeError, match="streamer closed"):
            stream.swap_weights_inplace(state)


@torch.no_grad()
def test_shared_student_swap_and_fft_cache(monkeypatch):
    model = g._student("cpu", 64).eval()
    frames, mask = g._video(64, 1, torch.float32, 1, "cpu", 80)
    with g.PR2ICUDAGraph128MStreamer(model) as first, g.PR2ICUDAGraph128MStreamer(model) as second:
        first.reset(frames[0], mask)
        second.reset(frames[0], mask)
        engine = first._engine
        hw = next(iter(engine._hyena_w_cache.values()))
        kf, scale = torch.zeros(2), torch.zeros(1)
        hw.kf_nvsubq = (kf, scale, 32, 1, 2)
        build = engine._build_hyena_weights

        def with_fft(mixer, sig):
            fresh = build(mixer, sig)
            if sig is hw.sig:
                fresh.kf_nvsubq = (torch.ones_like(kf), torch.ones_like(scale), 32, 1, 2)
            return fresh

        monkeypatch.setattr(engine, "_build_hyena_weights", with_fft)
        linear = model.blocks[0].mixer.wq
        engine._lin(torch.ones(1, linear.in_features), linear, torch.bfloat16)
        key = (id(linear), torch.bfloat16, linear.weight.device)
        packed = engine._lin_w_cache[key][1]
        versions = linear.weight._version, model.blocks[0].mixer.shortcut._version
        state = {k: t.clone() for k, t in model.state_dict().items()}
        state["blocks.0.mixer.wq.weight"].zero_()
        generation = first._weight_gen
        original = linear.weight.clone()
        with pytest.raises(RuntimeError, match="all live streamers"):
            first.swap_weights_inplace(state)
        with pytest.raises(RuntimeError, match="all live streamers"):
            first._swap_shared_weights(state, (first, first))
        assert torch.equal(linear.weight, original)
        second_q = second._engine._hyena_w_cache[0].w_qkv_cat[:linear.out_features]
        assert torch.equal(second_q, original)
        assert second._weight_gen == first._weight_gen == generation
        second.step(frames[1])
        first._swap_shared_weights(state, (first, second))
        assert second._weight_gen == first._weight_gen == generation + 1
        assert not second_q.count_nonzero()
        assert not packed.count_nonzero() and engine._lin_w_cache[key][1] is packed
        assert kf.min() == scale.min() == 1
        hw.kf_nvsubq = None  # Restore the CPU FFT path before running the next episode.
        monkeypatch.setattr(engine, "_build_hyena_weights", build)
        assert (linear.weight._version, model.blocks[0].mixer.shortcut._version) == tuple(v + 1 for v in versions)
        assert first.step_idx == second.step_idx == 0
        left, right = first.reset(frames[0], mask), second.reset(frames[0], mask)
        assert all(g._bitwise(left[key], right[key]) for key in g._LOGITS)
        second._weight_gen = generation
        with pytest.raises(RuntimeError, match="stale student weight generation"):
            second.step(frames[1])
        with pytest.raises(RuntimeError, match="stale student weight generation"):
            second.reset(frames[0], mask)
        second.close()
        first.swap_weights_inplace(model.state_dict())
        assert first._weight_gen == generation + 2


@pytest.mark.parametrize("alias_kind", ["dlpack", "numpy"])
@torch.no_grad()
def test_swap_rejects_cross_student_byte_interval_aliasing(alias_kind):
    a = g._student("cpu", 64).eval()
    b = g._student("cpu", 64).eval()
    torch.nn.utils.vector_to_parameters(
        torch.nn.utils.parameters_to_vector(a.parameters()), a.parameters()
    )
    q = "blocks.0.mixer.wq.weight"
    sd_b = b.state_dict()
    if alias_kind == "dlpack":
        sd_b[q] = torch.from_dlpack(a.state_dict()[q])
    else:
        sd_b[q] = torch.from_numpy(a.state_dict()[q].numpy())
    b.load_state_dict(sd_b, assign=True)
    # Distinct storage bases, identical virtual byte interval!
    assert a.state_dict()[q].untyped_storage().data_ptr() != b.state_dict()[q].untyped_storage().data_ptr()
    assert a.state_dict()[q].data_ptr() == b.state_dict()[q].data_ptr()
    before_q = a.state_dict()[q].clone()
    state_zero = {k: t.clone() for k, t in a.state_dict().items()}
    state_zero[q].zero_()
    with g.PR2ICUDAGraph128MStreamer(a) as sa, g.PR2ICUDAGraph128MStreamer(b) as sb:
        with pytest.raises(RuntimeError, match="shares weight storage"):
            sa.swap_weights_inplace(state_zero)
        assert torch.equal(a.state_dict()[q], before_q)
        sb.close()
        sa.swap_weights_inplace(state_zero)
        assert not a.state_dict()[q].count_nonzero()


def test_g82_restore_ablations_preserves_freeze_lr_scale_and_detects_drift():
    student = g._student("cpu", 64).eval()
    flags = dict(qm_absent_null_sink=False, gdn2_l5_soft_occ_freeze=True)
    g._restore_ablations(student, flags)
    mixer = student.blocks[5].mixer
    g._tag_freeze(mixer, 5.0)
    assert g._freeze_lr_scale(mixer) == 5.0
    assert mixer.occ_freeze_scale._lr_scale == 5.0
    assert mixer.occ_freeze_scale._muon_lr_scale == 5.0
    assert mixer.occ_freeze_bias._lr_scale == 5.0
    assert mixer.occ_freeze_bias._muon_lr_scale == 5.0

    # Drift between mixer metadata and any parameter LR tag must fail closed.
    mixer.occ_freeze_bias._lr_scale = 2.0
    with pytest.raises(ValueError, match="inconsistent gdn2_l5_occ_freeze_lr_scale"):
        g._freeze_lr_scale(mixer)
    g._tag_freeze(mixer, 5.0)

    # Restoring from a state with freeze-scale metadata preserves scale 5.0.
    state = student.state_dict()
    state._metadata[""]["gdn2_l5_occ_freeze_lr_scale"] = 5.0
    restored = g._student("cpu", 64).eval()
    g._restore_ablations(restored, flags, state)
    assert g._freeze_lr_scale(restored.blocks[5].mixer) == 5.0

    # Restoring a legacy state without freeze-scale metadata onto a scale-5 destination resets to 1.0.
    legacy = student.state_dict()
    legacy._metadata[""].pop("gdn2_l5_occ_freeze_lr_scale", None)
    g._restore_ablations(restored, flags, legacy)
    assert g._freeze_lr_scale(restored.blocks[5].mixer) == 1.0


def test_g82_native_evaluator_preserves_both_ablation_lr_scales(tmp_path):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g65
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as cert

    student = g._student("cpu", 64).eval()
    g65.prepare_g65_student_for_ddp(
        student,
        qm_absent_null_sink=True,
        gdn2_l5_soft_occ_freeze=True,
        qm_absent_null_sink_lr_scale=3.5,
        gdn2_l5_occ_freeze_lr_scale=5.0,
    )
    sd = student.state_dict()
    assert sd._metadata[""]["qm_absent_null_sink_lr_scale"] == 3.5
    assert sd._metadata[""]["gdn2_l5_occ_freeze_lr_scale"] == 5.0
    ckpt = tmp_path / "both_scales.pt"
    torch.save(
        dict(
            model_preset=g._PRESET,
            model_config=student.config.to_dict(),
            g3_qm_cfg=student.qm_refiner.cfg.to_dict(),
            rgb_norm=g.g62.RGB_NORM,
            ema_state_dict=sd,
        ),
        ckpt,
    )
    with cert._evaluator(g._eval_path(g.g62.g57._source())) as ev:
        loaded, _meta = g._load_native(
            ev, ev.load_streaming_model, str(ckpt), which="ema", device=torch.device("cpu")
        )
    assert g._sink_lr_scale(loaded.qm_refiner) == 3.5
    assert g._freeze_lr_scale(loaded.blocks[5].mixer) == 5.0
    assert loaded.blocks[5].mixer.occ_freeze_scale._lr_scale == 5.0
    assert loaded.blocks[5].mixer.occ_freeze_bias._muon_lr_scale == 5.0
    teacher = g._student("cpu", 64).eval()
    teacher.config.causal_temporal = False
    with g65.install_g65_stage3_train_accel(teacher, loaded.train(), compile_student=False, cuda_graph=False) as bridge:
        exported = bridge.state_dict_with_aux()
        assert exported._metadata["student"]["qm_absent_null_sink_lr_scale"] == 3.5
        assert exported._metadata["student"]["gdn2_l5_occ_freeze_lr_scale"] == 5.0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA graphs"))])
@torch.no_grad()
def test_shared_stem_bitwise_swap_invalidation_and_scope_cleanup(device):
    graph = device == "cuda"
    dtype = torch.bfloat16 if graph else torch.float32
    model = g._student(device, 64).eval()
    frames, masks = g._video(64, 4, dtype, 2, device, 84)
    with pytest.raises(TypeError, match="share_video_stem"):
        g.PR2ICUDAGraph128MStreamer(model, share_video_stem=1)
    options = dict(g.FULL_CONTROLLER, area_rescue=True, anchor_warp_min_dice=.05, dtype=dtype)
    with g.PR2ICUDAGraph128MStreamer(model, share_video_stem=True, **options) as stream:
        def track(arm, obj, indexed):
            result = []
            for i, rgb in enumerate(frames):
                kw = {"frame_idx": i} if indexed else {}
                out = arm.step(rgb, **kw) if i else arm.reset(rgb, masks[:, obj:obj+1], **kw)
                result.append(tuple(out[key].clone() for key in g._LOGITS))
            return result

        def compare(left, right):
            for a, b in zip(left, right, strict=True):
                assert all(g._bitwise(x, y) for x, y in zip(a, b, strict=True))

        with stream.video_stem_scope(len(frames)):
            first = track(stream, 0, True)
            graphs = (*stream._graphs, stream._stem_graph)
            assert len(stream._graphs) == (15 if graph else 0)
            assert (stream._stem_graph is not None) == graph
            with g.PR2ICUDAGraph128MStreamer(model, **options) as baseline:
                compare(first, track(baseline, 0, False))
                compare(track(stream, 1, True), track(baseline, 1, False))
            assert (stream.stem_cache_hits, stream.stem_cache_misses) == (5, 5)
            state = model.state_dict()
            key = next(k for k, v in state.items() if k.startswith("stem.s2_in.") and v.ndim == 4)
            state[key] = -state[key]
            stream.swap_weights_inplace(state)
            assert stream._stem_keys == [None] * len(frames)
            second = track(stream, 0, True)
            assert any(not g._bitwise(a[0], b[0]) for a, b in zip(first, second))
            with g.PR2ICUDAGraph128MStreamer(model, **options) as cold:
                compare(second, track(cold, 0, False))
            assert stream.stem_cache_misses == 10
            assert (*stream._graphs, stream._stem_graph) == graphs
        assert stream._stem_slots is stream._stem_keys is None
        with pytest.raises(RuntimeError, match="reset"):
            stream.step(frames[1])
        with pytest.raises(AttributeError):
            stream.share_video_stem = False
        with pytest.raises(RuntimeError, match="interrupted"), stream.video_stem_scope(2):
            stream.reset(frames[-1], masks[:, :1], frame_idx=0)
            raise RuntimeError("interrupted")
        assert stream._stem_slots is stream._stem_keys is None
        with pytest.raises(RuntimeError, match="reset"):
            stream.step(frames[1])
        with stream.video_stem_scope(2):
            stream.reset(frames[0], masks[:, :1], frame_idx=0)
            assert stream.stem_cache_misses == 12
            if graph:
                assert stream.stem_replays == stream.stem_cache_misses - 1
                before = torch.cuda.memory_stats()["allocation.all.allocated"]
                stream.step(frames[1], frame_idx=1)
                stream.step(frames[1], frame_idx=1)
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    assert stream._stem_graph is stream._stem is stream._stem_slots is None


@torch.no_grad()
def test_shared_stem_k2_and_disabled_controller_identity():
    model = g._student("cpu", 64).eval()
    frames, masks = g._video(64, 2, torch.float32, 2, "cpu", 85)
    with (g.PR2ICUDAGraph128MStreamer(model) as baseline,
          g.PR2ICUDAGraph128MStreamer(model, area_rescue=False, anchor_warp_min_dice=0.,
                                       share_video_stem=True) as shared):
        for i, frame in enumerate(frames):
            a, b = (s.step(frame) if i else s.reset(frame, masks) for s in (baseline, shared))
            assert all(g._bitwise(a[key], b[key]) for key in g._LOGITS)
        assert shared.stem_cache_hits == shared.stem_cache_misses == len(frames)
        assert baseline.stem_cache_hits == baseline.stem_cache_misses == 0
        assert all(e._rescue_streak is e._rescue_prev_area is e._last_anchor_dice is None
                   for e in shared._engines)
