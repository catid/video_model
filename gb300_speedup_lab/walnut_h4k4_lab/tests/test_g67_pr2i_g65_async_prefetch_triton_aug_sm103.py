"""Integration, graph and input safety tests for G67."""
from contextlib import closing, ExitStack
import gc
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import weakref
import zlib

import pytest
import torch

with pytest.MonkeyPatch.context() as imports:
    if importlib.util.find_spec("second_opt") is None:
        imports.syspath_prepend(str(Path(__file__).resolve().parents[4] / "cache/walnut_pr2k_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g67_pr2i_g65_async_prefetch_triton_aug_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g62_pr2i_stage3_realsoup_repin_sm103 import (
        ProbeTeacher, tiny,
    )

gpu = pytest.mark.skipif(os.environ.get("G67_TEST_DEVICE") != "cuda", reason="guarded GPU1 suite")


@pytest.fixture
def manifest():
    with tempfile.TemporaryDirectory() as root:
        yield g._fixture(Path(root), 64, 16)
    assert not Path(root).exists()


def _batch():
    x, p, y = g.g65.g62.procedural_batch(2, 64, 2, seed=67)
    valid = torch.ones(2, 16, dtype=torch.bool)
    return g.data.VOSBatch(x, p[:, :1], y[:, :, :1], valid, valid, None, torch.tensor([.25, 1.]),
                           torch.zeros(2, dtype=torch.long), prompt_masks_k=p.float().clone(),
                           target_masks_k=y.float(), valid_objects=torch.ones(2, 2, dtype=torch.bool))


@pytest.mark.parametrize("chunks", [1, 4])
def test_stage3_view_snapshots_per_call_hard_flag(chunks):
    batch = _batch()
    for name in ("frames", "target_masks", "target_masks_k", "valid_frame_mask", "present_mask"):
        value = getattr(batch, name)
        setattr(batch, name, torch.cat([value] * chunks, dim=1))
    flag = torch.tensor(True)
    for hard in (True, False, True):
        view = g.stage3_view(batch, rollout_chunks=chunks, hard_gt_only=flag)
        flag.logical_not_()
        assert view.hard_gt_only is hard and view.options()["hard_gt_only"] is hard
        assert all(chunk.hard_gt_only is hard for chunk in view.chunks())
    with pytest.raises(TypeError, match="hard_gt_only"):
        g.stage3_view(batch, rollout_chunks=chunks, hard_gt_only=torch.empty((), device="meta"))


def test_release_pins(monkeypatch):
    assert g._SRC == g.g65._SRC == g.g65.g62._SRC
    assert g._verify() == g.g65.g61._source()
    assert g._VERSION == g.g65._VERSION == "v6"
    assert g._G65_SHA256 == g.g65._sha(g.g65._MODULE)
    for module in (g.g65, g):
        assert module._MODULE.stat().st_mtime_ns < module._TESTS.stat().st_mtime_ns
    with patch.object(g, "_G65_SHA256", "0" * 64), pytest.raises(RuntimeError, match="G65 v6 source"):
        g._verify()
    assert g._header()["stale_sections"] == []
    assert g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    assert g._LOOKAHEAD == 2 and g.g65.g62.RGB_NORM == "minus1_1"
    for version in ("v4", "v5"):
        monkeypatch.setattr(g.g65.g63a, "_VERSION", version)
        g._verify()
    monkeypatch.setattr(g.g65.g63a, "_VERSION", "v6")
    with pytest.raises(RuntimeError, match="incompatible"):
        g._verify()
    monkeypatch.setattr(g.g65, "_VERSION", "v2")
    with pytest.raises(RuntimeError, match="v6"):
        g._verify()


def test_report_release_and_backend(manifest, monkeypatch):
    path = manifest.parent / "bench.json"
    monkeypatch.setattr(g, "BENCH_JSON", path)
    header = g._header()
    assert header["source"] == str(g.g65.g61._source())
    assert header["loss_backend"] == "g65._MaskKL"
    assert header["student_ckpt_sha256"] == g.g65._S2_STUDENT_SHA256
    for change in (dict(version="v2"), dict(stale_sections=["bench"]), dict(source="/other/src"),
                   dict(student_ckpt_sha256="0"*64),
                   dict(loss_backend="triton"), dict(rgb_norm="imagenet"), dict(aug_config={})):
        path.write_text(json.dumps({**header, **change}))
        with pytest.raises(RuntimeError, match="stale release"):
            g.validate_report()


@pytest.mark.parametrize("ddp", [False, True])
@pytest.mark.parametrize("override", [None, Path("override.pt")])
def test_benchmark_passes_student_checkpoint_to_g65(ddp, override):
    options = {} if override is None else dict(student_ckpt=override)
    with patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "empty_cache"), \
            patch.object(g.g65, "_make", side_effect=FileNotFoundError("checkpoint")) as make, \
            pytest.raises(FileNotFoundError, match="checkpoint"):
        if ddp:
            g._smoke(ProbeTeacher(), None, 0, **options)
        else:
            g._sweep(ProbeTeacher(), None, 512, 12, "async_aug", 67, 3, **options)
    assert make.call_args.kwargs["student_ckpt"] == (override or g.g65._S2_STUDENT)


def _assert_requires_trained_student_and_zero_fallback(validate, row):
    for change in (dict(student_ckpt=None), dict(student_ckpt_sha256=""), dict(student_ckpt_sha256="x"*64),
                   dict(student_ckpt_sha256="0"*64), g.g65._student_binding(g._TESTS)):
        with patch.dict(row, change), pytest.raises(RuntimeError, match="student_ckpt"):
            validate()
    with patch.dict(row["engines"], stair_fallback=1), pytest.raises(RuntimeError, match="staircase fallback"):
        validate()
    with patch.dict(row["engines"]), pytest.raises(RuntimeError, match="staircase fallback"):
        del row["engines"]["stair_fallback"]
        validate()


def test_paired_summary_and_sweep_validation(tmp_path, monkeypatch):
    path = tmp_path / "student.pt"
    path.write_bytes(b"student")
    binding = g.g65._student_binding(path)
    mbs, size = 12, 512
    orders = {}
    for key, arms in (("forward", g._ARMS), ("reverse", g._ARMS[::-1])):
        order = orders[key] = {}
        for arm in arms:
            ms = {"sync_noaug": 8., "sync_aug": 12., "async_aug": 10.}[arm]
            aug_ms = 0. if arm == "sync_noaug" else 2.
            async_io = arm == "async_aug"
            sample = dict(aug_ms=aug_ms, step_ms=ms, fetch_host_ms=2., io_stall_ms=1., preprocess_ms=2.,
                          long_window_clips=3, metrics=dict(dict.fromkeys(g.g65._FIELDS, 1.), step_vetoed=0))
            cold = dict(advice="POSIX_FADV_DONTNEED", read_bytes=8192, rgb_pages=4, resident_rgb_pages=0,
                        advisory_fd_lookups=int(async_io))
            seed = g._SEED + int(key == "reverse")
            order[arm] = dict(arm=arm, seed=seed, aug_seed=seed*1000003 + 17293, augment=bool(aug_ms),
                              loss_backend=g._LOSS_BACKEND, iters=3, samples=[sample.copy() for _ in range(3)],
                              cold_io=cold, fadvise_lookahead=2 if async_io else 0, long_window_indexed_before_eviction=True,
                              aug_ms=aug_ms, ms_per_step=ms, median_ms=ms, clips_per_s=1000*mbs/ms, io_stall_ms=1.,
                              warmup=g.g65._SINGLE_WARMUP+1, graph_replays=3, teacher_chunks=3, teacher_replays=9,
                              replay_fraction=1., graph_breaks=0,
                              **binding,
                              engines=dict(stair_fallback=0, vetoed_steps=0, train_captures=1, captures=1, train_replays=4, replays=18),
                              peak_vram_gib=10., peak_reserved_gib=20., teardown=g._TEARDOWN.copy())
    case = dict(hw=size, mbs=mbs, frames=16, objects=2, orders=orders, summary=g._summary(orders, mbs),
                fixture=dict(clips=240, bytes=2**31, removed=True))
    assert case["summary"]["speedup"] == 1.2
    with pytest.raises(RuntimeError, match="unexpected S2"):
        g._validate_case(case, size, mbs)
    monkeypatch.setattr(g.g65, "_S2_STUDENT_SHA256", binding["student_ckpt_sha256"])
    g._validate_case(case, size, mbs)
    with pytest.raises(RuntimeError, match="student_ckpt"):
        g._validate_case(case, size, mbs, g.g65._student_binding(g._TESTS))
    _assert_requires_trained_student_and_zero_fallback(
        lambda: g._validate_case(case, size, mbs), orders["reverse"]["async_aug"])
    sync = orders["forward"]["sync_aug"]
    for obj, change in ((sync, dict(augment=False)), (sync, dict(aug_seed=0)),
                        (sync, dict(teacher_chunks=0, teacher_replays=0)),
                        (sync["engines"], dict(replays=0)), (sync["engines"], dict(replays=17)),
                        (sync["engines"], dict(train_replays=0)), (sync["engines"], dict(train_replays=3)),
                        (sync, dict(long_window_indexed_before_eviction=False)),
                        (sync["cold_io"], dict(resident_rgb_pages=1)),
                        (sync["samples"][0], dict(aug_ms=0.)), (sync["samples"][0], dict(long_window_clips=1)),
                        (case["summary"], dict(speedup=8/10))):
        with patch.dict(obj, change), pytest.raises(RuntimeError):
            g._validate_case(case, size, mbs)


def test_metric_types_use_identity():
    class Equal(type):
        def __eq__(cls, other):
            pytest.fail("compared metric type by equality")

        @property
        def __mro__(cls):
            pytest.fail("consulted metric MRO descriptor")

    class Metric(float, metaclass=Equal):
        @property
        def __class__(self):
            pytest.fail("consulted metric class descriptor")

    assert not g._valid_metrics(Metric(1.))

    metrics = dict(dict.fromkeys(g.g65._FIELDS, 1.), step_vetoed=0)
    assert g._valid_metrics(metrics)
    metrics["loss"] = Metric(1.)
    assert not g._valid_metrics(metrics)

    class Label(str):
        def __hash__(self):
            if fail_hash:
                pytest.fail("hashed a disguised metric key")
            return hash("grad_norm")

        def __eq__(self, other):
            pytest.fail("compared a disguised metric key")

    fail_hash = False
    metrics = dict(dict.fromkeys(g.g65._FIELDS, 1.), step_vetoed=0)
    metrics[Label("wrong")] = metrics.pop("grad_norm")
    ordered = g.g65.OrderedDict(metrics)
    fail_hash = True
    assert not g._valid_metrics(metrics)
    assert not g._valid_metrics(ordered)


def test_ddp_reconciles_engines_rank_and_metrics(tmp_path, monkeypatch):
    path = tmp_path / "student.pt"
    path.write_bytes(b"student")
    binding = g.g65._student_binding(path)
    probe = dict(future_frame_max_abs=0., future_frame_grad_max_abs=0., endpoint_grad_max_abs=1.)
    ranks = []
    for rank, (host, _) in enumerate(g.g65._HOSTS):
        ranks.append(dict(
            rank=rank, hostname=host, backend="nccl", world_size=2, gpu_index=1, gpu="GB300",
            hw=512, mbs=2, frames=16, static_graph=True, writer_static_graph=True,
            warmup=12, iters=4, graph_replays=4, teacher_chunks=1, teacher_replays=4, replay_fraction=1.,
            **binding,
            engines=dict(stair_fallback=0, vetoed_steps=0, train_captures=1, captures=1, train_replays=5, replays=17),
            metrics=[dict(dict.fromkeys(g.g65._FIELDS, 1.), step_vetoed=0) for _ in range(16)],
            graph_breaks=0, reducer_warnings=0, nan_count=0, sync_max_abs=0., shared_view_max_abs=0.,
            teardown=g._TEARDOWN.copy(), loss_backend=g._LOSS_BACKEND, causality=dict(t7=probe, t15=probe),
            replay_parity=dict(loss_abs_delta=0., student_gradient_cosine=1., writer_aux_gradient_cosine=1.),
            export=dict(bitwise_max_abs=0., extra_tensors=0, future_frame_max_abs=0., build_vos_model_strict=True,
                        eval_vos_streaming_strict=True, bitwise_state_tensors=1, tensors=1, channels_last_bitwise=True)))
    ddp = dict(**binding, backend="nccl", world_size=2, ranks=ranks, graph_breaks=0, sync_max_abs=0., reducer_warnings=0)
    with pytest.raises(RuntimeError, match="unexpected S2"):
        g._validate_ddp(ddp)
    monkeypatch.setattr(g.g65, "_S2_STUDENT_SHA256", binding["student_ckpt_sha256"])
    g._validate_ddp(ddp)
    with pytest.raises(RuntimeError, match="student_ckpt"):
        g._validate_ddp(ddp, g.g65._student_binding(g._TESTS))
    row = ranks[1]
    _assert_requires_trained_student_and_zero_fallback(lambda: g._validate_ddp(ddp), row)
    engines, metrics = row["engines"], row["metrics"]
    for obj, change in ((engines, dict(replays=0)), (engines, dict(replays=16)),
                        (engines, dict(vetoed_steps=1)), (engines, dict(train_replays=0)), (engines, dict(train_replays=4)),
                        (engines, dict(captures=0)), (row, dict(teacher_chunks=0, teacher_replays=0)),
                        (row, dict(backend="gloo")), (row, dict(world_size=1)),
                        (row, dict(metrics=[])), (row, dict(metrics=metrics[:-1])),
                        (row, dict(metrics=[{}] + metrics[1:])), (metrics[-1], dict(grad_norm=0.)),
                        (metrics[-1], dict(grad_norm=10001.)), (metrics[-1], dict(step_vetoed=1)),
                        (metrics[0], dict(loss=float("inf")))):
        with patch.dict(obj, change), pytest.raises(RuntimeError):
            g._validate_ddp(ddp)


def test_sim_live_walnut_pr2k(manifest):
    root = g.g65.g61._source()
    live = manifest.parent / "sim_live_walnut_pr2k"
    src = live / "src"
    for path in (root / "second_opt").rglob("*"):
        if path.suffix in (".py", ".cu"):
            dest = src / path.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
    evaluator = Path("results_vos/eval_vos_streaming.py")
    (live / evaluator).parent.mkdir()
    shutil.copyfile(root.parent / evaluator, live / evaluator)
    assert not (live / ".mirrored_commit").exists()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(map(str, (src, g._MODULE.parents[2]))))
    script = """
import sys
from pathlib import Path
from gb300_speedup_lab.walnut_h4k4_lab import g67_pr2i_g65_async_prefetch_triton_aug_sm103 as g
root = Path(sys.argv[1])
assert g._verify(allow_live_repo=True) == root
assert g._header()["source"] == str(root)
with g.build_g67_stage3_prefetch_aug_loader(sys.argv[2], "cpu", batch_size=1) as batches:
    assert next(batches).frames.shape == (1, 16, 3, 64, 64)
try:
    g._verify(allow_live_repo=False)
except RuntimeError as exc:
    assert "disabled" in str(exc)
else:
    raise AssertionError("live source accepted with allow_live_repo=False")
with (root / "second_opt/vos/vos_aug_triton.py").open("a") as f:
    f.write("# changed")
try:
    g._verify()
except RuntimeError as exc:
    assert "SHA-256" in str(exc)
else:
    raise AssertionError("modified live source accepted")
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(src), str(manifest)],
                   cwd=live, env=env, check=True, timeout=120)


@pytest.mark.parametrize("module", [g.data, g.aug])
def test_reject_mixed_source(module, monkeypatch):
    monkeypatch.setattr(module, "__file__", __file__)
    with pytest.raises(RuntimeError, match="source"):
        g._verify()


@pytest.mark.parametrize("void", [255., -1., float("nan")])
def test_void_prompt_padding_and_supervision(void):
    batch = _batch()
    batch.ignore_pixel_mask = torch.zeros(2, 16, 64, 64, dtype=torch.bool)
    batch.ignore_pixel_mask[0, 0, :4] = True
    batch.prompt_masks_k[0, :, :8] = 1.
    batch.target_masks_k[0, 0, :, 4:6] = void
    batch.prompt_masks_k[0, :, 6:8] = void
    batch.target_masks_k[0, 7] = void
    batch.valid_objects[0, 1] = False
    batch.is_pad = torch.tensor([False, True])
    batch.supervise_frame_mask = torch.zeros_like(batch.valid_frame_mask)
    batch.supervise_frame_mask[:, (0, 7, 15)] = True
    view = g.stage3_view(batch)
    assert torch.equal(view.frames, batch.frames)
    assert view.target_masks.dtype == torch.bool
    assert not view.target_masks[0, 7].any() and view.ignore_pixel_mask[0, 7].all()
    assert view.prompt.isfinite().all() and not view.prompt[0, :, :8].any()
    assert not view.prompt[0, 1].any() and not view.prompt[1].any()
    assert not view.valid_objects[1].any() and not view.valid_frame_mask[1].any()
    assert view.supervise_frame_mask.nonzero().tolist() == [[0, 7], [0, 15]]
    assert not view.supervise_frame_mask[:, 0].any()
    assert batch.supervise_frame_mask[:, 0].all()
    assert torch.equal(view.sample_weights, batch.sample_weights)


def test_prefix_context_does_not_follow_annotation_gaps():
    batch = _batch()
    batch.valid_frame_mask[:, 7] = False
    batch.target_masks_k[:, 7] = float("nan")
    batch.supervise_frame_mask = torch.ones_like(batch.valid_frame_mask)
    batch.supervise_frame_mask[:, 5] = False
    batch.valid_objects[1] = False
    view = g.stage3_view(batch)
    assert view.context_frame_mask.all() and torch.equal(view.label_valid_mask, batch.valid_frame_mask)
    assert not view.ignore_pixel_mask[:, 7].any() and not view.target_masks[:, 7].any()
    assert not view.supervise_frame_mask[:, (0, 5, 7)].any()
    expected = batch.valid_frame_mask & batch.supervise_frame_mask
    expected[:, 0] = False
    assert torch.equal(view.supervise_frame_mask, expected)
    assert not view.prompt[1].any() and torch.equal(view.frames, batch.frames)
    # One invalid channel ends the prefix, but no other element is replaced.
    batch.frames[0, 9, 1, 2, 3] = float("inf")
    batch.frames[0, 11, 2, 3, 4] = float("nan")
    damaged = g.stage3_view(batch)
    assert damaged.context_frame_mask[0, :9].all() and not damaged.context_frame_mask[0, 9:].any()
    assert not damaged.supervise_frame_mask[0, 9:].any() and damaged.label_valid_mask[0, 9:].all()
    assert torch.equal(damaged.frames, batch.frames.nan_to_num(posinf=0.))
    assert damaged.context_frame_mask[1].all() and not damaged.valid_objects[1].any()


def test_sparse_view_opt_in_ignores_missing_values_and_respects_real_void():
    batch = _batch()
    batch.valid_frame_mask[:, 7] = False
    batch.ignore_pixel_mask = torch.zeros_like(batch.target_masks, dtype=torch.bool)
    batch.ignore_pixel_mask[1, 7, 0, 0, 0] = True
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), unlabeled_kd_gate=True) as b:
        results = []
        for value in (0., 255., float("nan")):
            batch.target_masks_k[:, 7] = value
            view = g.stage3_view(batch)
            out = view.forward(b)
            assert out.endpoints.mask_gate[0, 0].all()
            assert not out.endpoints.occ_gate[1, 0].any()
            results.append(out.loss.detach())
        torch.testing.assert_close(results, [results[0]] * 3, rtol=0, atol=0)
        metrics = view.train_step(b, b.make_optimizer())
        assert 0 < metrics["grad_norm"] < 1e3 and not metrics["step_vetoed"]


def test_invalid_frame_zero_disables_prompt():
    batch = _batch()
    batch.frames[:, 0, 0, 0, 0] = float("inf")
    view = g.stage3_view(batch)
    assert not view.valid_objects.any() and not view.prompt.any()
    batch.frames = batch.frames[:, :-1]
    with pytest.raises(ValueError, match="16"):
        g.stage3_view(batch)


def test_strided_rectangular_view_and_optional_distractor():
    batch = _batch()
    for key in ("frames", "target_masks_k", "prompt_masks_k"):
        setattr(batch, key, getattr(batch, key)[..., 1::2])
    empty = g.stage3_view(batch)
    assert not batch.frames.is_contiguous() and all(t.is_contiguous() for t in empty if torch.is_tensor(t))
    assert torch.equal(empty.frames, batch.frames)
    assert empty.distractor_mask.shape == (2, 16, 1, 64, 32)
    assert empty.distractor_mask.dtype == torch.bool and not empty.distractor_mask.any()
    batch.distractor_mask = batch.target_masks_k[:, :, 1:].byte().transpose(-1, -2).contiguous().transpose(-1, -2)
    view = g.stage3_view(batch)
    assert view.distractor_mask.is_contiguous() and view.distractor_mask.dtype == torch.bool
    assert batch.distractor_mask.any() and not view.distractor_mask.any()
    assert [t.stride() for t in empty if torch.is_tensor(t)] == [t.stride() for t in view if torch.is_tensor(t)]
    batch.distractor_mask = batch.target_masks_k
    with pytest.raises(ValueError, match="distractor_mask"):
        g.stage3_view(batch)


def test_writer_receives_distractors_for_forward_and_update():
    from second_opt.vos.object_bank_v1 import compute_objbank_writer_aux_loss
    batch = _batch()
    batch.distractor_mask = torch.zeros_like(batch.target_masks, dtype=torch.bool)
    batch.distractor_mask[:, 1:, :, 8:24, 24:48] = True
    view = g.stage3_view(batch)
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny().train()) as bridge:
        original = bridge._writer_loss
        with patch.object(bridge, "_writer_loss", wraps=original) as writer:
            out = view.forward(bridge)
            expected, _ = compute_objbank_writer_aux_loss(
                {"mid": out.writer_aux}, mask_logits=out.mask_logits, target_masks=view.target_masks,
                distractor_mask=view.distractor_mask, **view.validity())
            torch.testing.assert_close(out.writer_aux_loss, expected, rtol=0, atol=0)
            view.train_step(bridge, bridge.make_optimizer())
            assert writer.call_count == 2 and bridge._writer_loss is writer
            for call in writer.call_args_list:
                mask = call.kwargs["distractor_mask"]
                assert mask.any() and torch.equal(mask, view.distractor_mask)
            batch.distractor_mask = None
            g.stage3_view(batch).forward(bridge)
            assert not writer.call_args.kwargs["distractor_mask"].any()
        assert bridge._writer_loss is original


def test_g65_same_augmented_prefixes_and_void_loss():
    teacher, student = ProbeTeacher(), tiny().train()
    batch = _batch()
    batch.target_masks_k[0, 7] = 255
    batch.valid_frame_mask[:, 3] = False
    batch.frames[:, 3] = float("nan")
    seen = []
    hook = student.register_forward_pre_hook(lambda _, args: seen.append(args[:2]))
    try:
        with g.g65.install_g65_stage3_train_accel(teacher, student) as bridge:
            view = g.stage3_view(batch)
            out = view.forward(bridge)
            assert len(seen) == 1 and len(teacher.calls) == 2
            x, p = seen[0]
            assert x.isfinite().all() and not x[:, 3].any()
            for n, (rgb, prompt) in zip((8, 16), teacher.calls, strict=True):
                assert torch.equal(rgb, x[:, :n].repeat_interleave(2, 0))
                assert torch.equal(prompt, p.reshape(-1, 1, 64, 64))
            assert not out.endpoints.mask_gate[0, 0].any()
            assert not out.endpoints.occ_gate[0, 0].any()
            assert out.loss.isfinite()
            opt = bridge.make_optimizer()
            result = view.train_step(bridge, opt)
            assert torch.isfinite(result["loss"]) and result["grad_norm"] > 0
            assert teacher.scale.grad is None
    finally:
        hook.remove()


def test_cold_memmap_and_prefetch_lifetime(manifest):
    assert g._evict(manifest)["resident_rgb_pages"] == 0
    a = g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=2, n_slots=3, dtype=torch.float32)
    with pytest.raises(LookupError), a:
        pf = a.prefetcher
        assert isinstance(pf, g.data.AsyncVOSBatchPrefetcher)
        assert pf._use_posix_fadvise and pf._fadvise_lookahead == 2
        assert pf.aug_kwargs["occ_aug_v2"] and pf.aug_kwargs["b1_paste_to_distractor"]
        first = next(a)
        assert first.target_masks.shape == (2, 16, 1, 64, 64)
        a.set_aug_probs(scale_jitter_prob=.9, long_window_prob=1., long_window_endpoint_only=True)
        assert a.get_aug_probs()["scale_jitter_prob"] == .9
        last = next(a)
        assert last.supervise_frame_mask[:, -1].all() and not last.supervise_frame_mask[:, :-1].any()
        raise LookupError
    a.close()
    assert not pf._thread.is_alive() and pf.loader._pool is None
    assert a.prefetcher is None and not a.teardown["live_threads"]
    with pytest.raises(RuntimeError, match="closed"):
        next(a)


def test_adapter_borrows_existing_bridge(manifest):
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny().train()) as bridge:
        with g.wrap_g65_with_async_prefetch_augs(bridge, manifest, batch_size=2, dtype=torch.float32) as adapter:
            assert adapter.prefetcher.get_target_size() == g.g65._raw(bridge.student).config.img_size
            metrics = adapter.train_step(bridge.make_optimizer())
            assert all(torch.isfinite(v) for v in metrics.values())
        assert bridge.active and adapter.closed
    assert not bridge.active


def test_explicit_pr2i_kwargs(manifest):
    cpus = {min(os.sched_getaffinity(0))}
    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, "cpu", batch_size=2, target_t_len=16, target_hw=48, rgb_norm="minus1_1",
            load_siblings=True, max_siblings=2, enforce_cleanroom=True, eager_open_mmaps=False,
            long_window_seed=89, long_window_prob=0., long_window_mode="contiguous",
            shuffle=False, num_threads=2, worker_cpus=cpus, without_replacement_domain_queues=False,
            gpu_aug_backend="triton", fadvise_lookahead=3, use_posix_fadvise=False,
            double_buffer=False, load_distractors=False, training=True, augment=True,
            aug_kwargs=dict(occ_aug_prob=.25), scale_jitter_prob=.7) as a:
        pf = a.prefetcher
        loader = pf.loader
        ds = loader.dataset
        assert ds.max_siblings == 2 and ds.load_siblings and ds._lw_seed == 89
        assert not loader.shuffle and loader.num_threads == 2 and not loader.long_window_prob
        assert loader._worker_cpus == pf._worker_cpus == cpus
        assert loader.multi_obj_k == pf.multi_obj_k == 1
        assert pf.get_target_size() == 48 and pf._slot_t_len == 16 and pf.rgb_norm == "minus1_1"
        assert not pf._use_posix_fadvise and pf._fadvise_lookahead == 3 and not pf.load_distractors
        assert pf.aug_kwargs["occ_aug_prob"] == .25 and pf.aug_kwargs["scale_jitter_prob"] == .7
        assert next(a).frames.shape == (2, 16, 3, 48, 48)


@pytest.mark.parametrize("options", [dict(rgb_norm="imagenet"), dict(target_t_len=8),
                                     dict(aug_kwargs={"temporal_reverse_prob": .5})])
def test_rejected_config_preserves_caller_loader(manifest, options):
    loader = g.data.DistributedVOSLoader(g.data.VOSMemmapDataset(manifest), 1, num_threads=2)
    try:
        with patch.object(loader, "close", wraps=loader.close) as close:
            with pytest.raises(ValueError):
                g.build_g67_stage3_prefetch_aug_loader(loader, "cpu", **options)
            close.assert_not_called()
        assert loader._pool is not None and len(loader.next_indices()) == 1
    finally:
        loader.close()


def test_prefetcher_init_failure_closes_only_owned_loader(manifest):
    def fail(loader, device, **config):
        attempted.append(loader)
        raise RuntimeError("failed prefetcher")

    attempted = []
    with pytest.raises(RuntimeError, match="failed prefetcher"):
        g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=2, _factory=fail)
    assert attempted[0]._pool is None
    loader = g.data.DistributedVOSLoader(g.data.VOSMemmapDataset(manifest), 2)
    try:
        with pytest.raises(RuntimeError, match="failed prefetcher"):
            g.build_g67_stage3_prefetch_aug_loader(loader, "cpu", _factory=fail)
        assert attempted[1] is loader and loader._pool is not None
    finally:
        loader.close()


@pytest.mark.parametrize("owned,factory", [(False, g._GuardedPrefetcher), (True, g._TimedPrefetcher)])
def test_failed_stream_fence_rolls_back_started_worker(manifest, owned, factory):
    loader = manifest if owned else g.data.DistributedVOSLoader(
        g.data.VOSMemmapDataset(manifest), 2, num_threads=2, shuffle=False)
    started = []

    def fail_fence(stream):
        raise RuntimeError("stream fence failed")

    def start(loader, device, **config):
        pf = factory(loader, device, **config)
        started.append(pf)
        assert pf._thread.is_alive()
        if not owned:
            # Wait for a real speculative draw so a lost loader cursor is observable.
            with pf._ready_q.not_empty:
                assert pf._ready_q.not_empty.wait_for(lambda: bool(pf._ready_q.queue), timeout=5)
        pf.is_cuda = True
        pf._copy_stream = SimpleNamespace(wait_stream=fail_fence)
        return pf

    try:
        with patch.object(torch.cuda, "current_stream", return_value=object()), pytest.raises(
                RuntimeError, match="stream fence failed"):
            g.build_g67_stage3_prefetch_aug_loader(loader, "cpu", batch_size=2, _factory=start)
        pf, = started
        assert pf._stop.is_set() and not pf._thread.is_alive()
        if owned:
            assert pf.loader._pool is None
        else:
            assert pf.loader is loader and loader._pool is not None
            assert list(loader.next_indices()) == [0, 1]
    finally:
        if not owned:
            loader.close()


@pytest.mark.parametrize("loader_k,override,expected", [(3, None, 3), (1, 4, 4), (2, 1, 1)])
def test_existing_loader_object_count(loader_k, override, expected):
    loader = SimpleNamespace(batch_size=1, multi_obj_k=loader_k,
                             dataset=SimpleNamespace(t_len=16, height=64, width=64))

    def inspect_config(source, device, **config):
        assert source is loader and source.multi_obj_k == loader_k
        assert config["multi_obj_k"] == expected
        raise LookupError("checked before allocation")

    with pytest.raises(LookupError, match="checked before allocation"):
        g.build_g67_stage3_prefetch_aug_loader(loader, "cpu" if expected == 1 else "cuda",
                                               multi_obj_k=override, _factory=inspect_config)


@pytest.mark.parametrize("loader_k,override,device", [
    (1, 0, "cuda"), (1, 5, "cuda"), (1, 1.5, "cuda"), (5, None, "cuda"),
    (2, None, "cpu"), (1, 2, "cpu"),
])
def test_invalid_effective_object_count_before_factory(loader_k, override, device):
    loader = SimpleNamespace(batch_size=1, multi_obj_k=loader_k,
                             dataset=SimpleNamespace(t_len=16, height=64, width=64))
    with pytest.raises(ValueError, match="multi_obj_k|requires CUDA"):
        g.build_g67_stage3_prefetch_aug_loader(loader, device, multi_obj_k=override,
                                               _factory=lambda *a, **k: pytest.fail("allocated"))


def test_manifest_cannot_silently_clamp_object_count(manifest):
    with pytest.raises(ValueError, match="multi_obj_k"):
        g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=1, multi_obj_k=0,
                                               _factory=lambda *a, **k: pytest.fail("allocated"))


@pytest.mark.parametrize("b,h,w,options,match", [
    (1, 64, 63, {}, "divisible by 8"),
    (1, 0, 64, {}, "positive"),
    (1, 64, 0, {}, "positive"),
    (1, 32768, 65536, {}, "pixel limit"),
    (1, 2**30, 8, dict(target_hw=64), "int64"),
    (4, 8, 2**28 - 8, {}, "scratch"),
    (2048, 64, 64, dict(multi_obj_k=2), "grid-Y"),
    (1, 64, 64, dict(multi_obj_k=2, max_batch_size=2048), "grid-Y"),
    (1, 1024, 1024, dict(target_batch_size=4096), "grid-Y"),
    (1, 64, 64, dict(target_hw=65), "divisible by 8"),
    (1, 64, 64, dict(target_hw=46344), "pixel limit"),
])
def test_reject_unsafe_geometry_before_allocation(b, h, w, options, match):
    loader = SimpleNamespace(batch_size=b, multi_obj_k=1,
                             dataset=SimpleNamespace(t_len=16, height=h, width=w))
    with pytest.raises(ValueError, match=match):
        g.build_g67_stage3_prefetch_aug_loader(loader, "cuda", _factory=lambda *a, **k: pytest.fail("allocated"),
                                               **options)


def test_geometry_accepts_safe_rectangles_and_limit():
    g._check_geometry(1, 16, 63, 80)
    # These exceed the former int32 RGB, mask, square scratch or coordinate limits.
    g._check_geometry(43, 16, 1024, 1024)
    g._check_geometry(32, 16, 1024, 1024, k=4)
    g._check_geometry(48, 16, 512, 1024)
    g._check_geometry(1, 16, 2048, 2048)
    g._check_geometry(1, 16, 64, 64, target_hw=46336)
    g._check_geometry(1, 16, 32768, 65536, target_hw=512)
    g._check_geometry(2047, 16, 64, 64, k=2)
    g._check_geometry(4369, 5, 8, 8, k=3)  # exactly 65535


@pytest.mark.parametrize("b,k,hw,match", [(1, 0, 64, "multi_obj_k"), (1, 5, 64, "multi_obj_k"),
                                          (1, 4, 46344, "pixel limit"), (2048, 2, 64, "grid-Y")])
def test_runtime_geometry_before_triton_or_view_materialization(b, k, hw, match):
    rgb = torch.empty(b, 16, hw, hw, 3, device="meta")
    pf = SimpleNamespace(get_target_size=lambda: None, multi_obj_k=k, _aug_rng_lock=g.threading.RLock())
    with pytest.raises(ValueError, match=match):
        g._GuardedPrefetcher._run_gpu_aug_from_tensors(pf, rgb)
    y = torch.empty(b, 16, k, hw, hw, device="meta")
    batch = SimpleNamespace(frames=rgb.movedim(-1, 2), prompt_masks_k=y[:, 0], target_masks_k=y,
                            valid_frame_mask=torch.empty(b, 16, device="meta"))
    with pytest.raises(ValueError, match=match):
        g.stage3_view(batch)


def test_shrinking_target_releases_square_scratch(manifest):
    with g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=1, target_hw=128) as adapter:
        pf = adapter.prefetcher
        pf._triton_aug_scratch = g.aug._VOSAugScratch(device=torch.device("cpu"), max_hw=128)
        pf.set_target_size(48)
        assert pf.get_target_size() == 48 and pf._triton_aug_scratch is None
        assert next(adapter).frames.shape[-2:] == (48, 48)


@pytest.mark.parametrize("bsz", [1, 2])
def test_rectangular_sibling_distractors_from_memmap(bsz):
    with tempfile.TemporaryDirectory() as root:
        path = g._fixture(Path(root), 64, 16, width=80)
        with g.build_g67_stage3_prefetch_aug_loader(
                path, "cpu", batch_size=bsz, seed=173, load_siblings=True, long_window_prob=0.) as batches:
            ds = batches.prefetcher.loader.dataset
            assert ds.sibling_coverage_stats()["clips_with_siblings"] == len(ds)
            view = next(batches)
            assert view.frames.shape == (bsz, 16, 3, 64, 80)
            assert view.distractor_mask.shape == (bsz, 16, 1, 64, 80)
            assert view.distractor_mask.flatten(1).any(1).all()


@pytest.mark.parametrize("key,value", [("anchor_swap_prob", 1.), ("temporal_reverse_prob", .5),
                                       ("temporal_stride_prob", .5), ("tiny_zoom_prob", .1), ("scale_jitter_prob", -1.),
                                       ("copy_paste_prob", float("nan")), ("occ_aug_prob", 1.1)])
def test_schedule_safety(manifest, key, value):
    with g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=1) as a:
        before = a.get_aug_probs()
        with pytest.raises(ValueError):
            a.set_aug_probs(**{key: value})
        assert a.get_aug_probs() == before


@pytest.mark.parametrize("base_lw", [0., .3])
@pytest.mark.parametrize("direct", [False, True])
def test_clean_tail_always_rewinds_both_queues(manifest, base_lw, direct):
    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, "cpu", batch_size=2, long_window_prob=base_lw, n_slots=3) as a:
        base = a.get_aug_probs()
        assert base["temporal_reverse_prob"] == 0.  # Stage 3 keeps chronological order.
        next(a)
        a.set_aug_scale(.5)
        assert a.get_aug_probs()["occ_aug_prob"] == base["occ_aug_prob"] / 2
        next(a)
        pf = a.prefetcher
        with patch.object(pf, "flush_gpu_queue", wraps=pf.flush_gpu_queue) as flush:
            if direct:
                a.set_aug_probs(occ_aug_prob=0., long_window_prob=0., flush=False)
            else:
                a.set_aug_scale(0., flush=False, base_lw_prob=base_lw)
                assert all(v == 0. for k, v in a.get_aug_probs().items() if k.endswith("_prob"))
            flush.assert_called_once_with(flush_host=True, rewind_to_consumed=True)
            assert not pf._gpu_ready_q
        a.set_aug_scale(1.)
        assert a.get_aug_probs() == base
        with pytest.raises(ValueError, match="scale"):
            a.set_aug_scale(float("nan"))


@pytest.mark.parametrize("base_lw", [0., .3])
def test_pr2k_default_probs_cooldown(manifest, base_lw):
    # Exercise the real upstream defaults without enabling reversal in training.
    def native_defaults(loader, device, **options):
        assert options["temporal_reverse_prob"] == 0.
        del options["temporal_reverse_prob"]
        return g._GuardedPrefetcher(loader, device, **options)

    device = g.g65._gpu1()[0] if os.environ.get("G67_TEST_DEVICE") == "cuda" else "cpu"
    defaults = dict(hflip_prob=.5, affine_prob=.75, color_jitter_prob=.75, temporal_reverse_prob=.25)
    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, device, batch_size=2, long_window_prob=base_lw, _factory=native_defaults) as a:
        pf = a.prefetcher
        before = a.get_aug_probs()
        assert before["long_window_prob"] == base_lw
        assert {key: before[key] for key in defaults} == defaults
        with pytest.raises(ValueError, match="temporal_reverse_prob"):
            a.set_aug_scale(.5, base_lw_prob=base_lw)
        assert a.get_aug_probs() == before
        next(a)
        if pf.is_cuda:
            assert pf._gpu_ready_q
        generation = pf._config_gen
        with patch.object(pf, "flush_gpu_queue", wraps=pf.flush_gpu_queue) as flush:
            a.set_aug_scale(0., flush=False, base_lw_prob=base_lw)
            flush.assert_called_once_with(flush_host=True, rewind_to_consumed=True)
        assert pf._config_gen == generation + 1 and not pf._gpu_ready_q
        after = a.get_aug_probs()
        native = pf.get_aug_probs()
        for key in defaults:
            assert after[key] == native[key] == pf.aug_kwargs[key] == 0.
        assert all(after[key] == 0. for key in before if key.endswith("_prob"))
        with pytest.raises(ValueError, match="long_window_prob"):
            a.set_aug_scale(0., base_lw_prob=1.1)
        next(a)


@gpu
def test_clean_tail_gpu_no_stale_augmented_draw(manifest):
    device, _ = g.g65._gpu1()
    options = dict(batch_size=2, seed=6901, n_slots=5, gpu_queue_depth=2, long_window_prob=0.)
    draws = []
    for flush in (False, True):
        with g.build_g67_stage3_prefetch_aug_loader(manifest, device, **options) as a:
            next(a)
            assert a.prefetcher._gpu_ready_q
            a.set_aug_scale(0., flush=flush, base_lw_prob=0.)
            assert not a.prefetcher._gpu_ready_q
            draws.append(next(a))
    _assert_same_views(*draws)


@pytest.mark.parametrize("adapter_only", [False, True])
def test_hard_gt_only_switch(manifest, adapter_only):
    with g.g65.install_g65_stage3_train_accel(
            ProbeTeacher(), tiny(), hard_gt_only=not adapter_only, unlabeled_kd_gate=True) as bridge:
        with g.wrap_g65_with_async_prefetch_augs(
                bridge, manifest, batch_size=2, dtype=torch.float32, hard_gt_only=adapter_only) as a:
            view = next(a)
            assert view.hard_gt_only is adapter_only
            out = view.forward(bridge)
            assert out.loss == out.hard_loss and out.writer_aux_loss == out.kd_loss == 0.
            assert not out.endpoints.occ_gate.any() and not out.endpoints.mask_gate.any()
            initial = [v.detach().clone() for v in bridge.writer_aux.parameters()]
            row = a.train_step(bridge.make_optimizer())
            assert not bridge.teacher.calls
            assert all(torch.equal(v, old) for v, old in zip(bridge.writer_aux.parameters(), initial, strict=True))
            assert row["loss"] == row["q4_loss"] and row["mask_kd"] == row["occ_kd"] == 0.
            assert not row["step_vetoed"] and row["grad_norm"] > 0


def test_resume_cold_draws_and_no_reread_of_stale_batches(manifest):
    options = dict(batch_size=2, n_slots=3, seed=73, long_window_prob=0.)
    with g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", **options) as a:
        next(a)
        a.set_aug_probs(occ_aug_prob=1.)
        changed = next(a)
    with g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", **options) as b:
        next(b)
        b.set_aug_probs(occ_aug_prob=1., flush=False)
        ref = next(b)
    _assert_same_views(changed, ref)


def _assert_same_views(a, b):
    for name, x, y in zip(g.Stage3View._fields, a, b, strict=True):
        assert (torch.equal(x, y) if torch.is_tensor(x) else x == y), name


def test_cold_sources_are_indexed_before_eviction_and_seeded_identically(manifest):
    draws = {}
    for arm in g._ARMS:
        with g._source(manifest, 2, "cpu", arm, 73, multi_obj_k=1) as source:
            pf = source.prefetcher
            assert len(pf._lw_sampler) and not pf._draw_order_seq
            assert pf._use_posix_fadvise == (arm == "async_aug")
            assert pf.augment == (arm != "sync_noaug")
            gc.collect()
            assert g._evict(manifest)["resident_rgb_pages"] == 0
            pf.start_reads.set()
            draws[arm] = [next(source) for _ in range(3)]
            if arm != "async_aug":
                assert pf._draw_order_seq == 3 and not pf._thread.is_alive()
        del pf
        assert source.teardown == g._TEARDOWN
    for a, b in zip(draws["sync_aug"], draws["async_aug"], strict=True):
        _assert_same_views(a, b)
    assert any(not torch.equal(a.frames, b.frames)
               for a, b in zip(draws["sync_noaug"], draws["sync_aug"], strict=True))


def test_independent_pr2i_augmentation_parity(manifest):
    # Construct the upstream pipeline directly, with no G67 builder or view.
    ds = g.data.VOSMemmapDataset(manifest, load_siblings=True, enforce_cleanroom=True, **g._WINDOW)
    loader = g.data.DistributedVOSLoader(ds, 2, seed=78)
    with g.data.AsyncVOSBatchPrefetcher(loader, "cpu", dtype=torch.float32, target_t_len=16,
                                         load_distractors=True, n_slots=3, rgb_norm="minus1_1",
                                         **g._AUG) as reference:
        expected = [reference.next_batch() for _ in range(2)]
    with g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=2, seed=78,
                                                dtype=torch.float32, n_slots=3, load_siblings=True) as batches:
        for raw in expected:
            view = next(batches)
            assert torch.equal(view.frames, raw.frames)
            assert torch.equal(view.valid_frame_mask, raw.valid_frame_mask)
            assert torch.equal(view.prompt, raw.prompt_mask.masked_fill(view.ignore_pixel_mask[:, 0], 0.))
            assert torch.equal(view.target_masks, (raw.target_masks > .5) & ~view.ignore_pixel_mask)
            if raw.distractor_mask is not None:
                expected_dist = raw.distractor_mask & ~(view.ignore_pixel_mask | view.target_masks)
                assert torch.equal(view.distractor_mask, expected_dist & view.label_valid_mask[..., None, None, None])


@gpu
@pytest.mark.parametrize("bsz", [1, 2])
def test_rectangular_cuda_matches_independent_strided_triton_draw(bsz):
    device, _ = g.g65._gpu1()
    h, w, seed = 64, 80, 173
    g._WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=g._WORK) as root:
        path = g._fixture(Path(root), h, 16, width=w)
        with g.build_g67_stage3_prefetch_aug_loader(
                path, device, batch_size=bsz, seed=seed, load_siblings=True, long_window_prob=0., gpu_queue_depth=1) as batches:
            actual = batches.prefetcher.next_batch()
            scratch = batches.prefetcher._triton_aug_scratch
            assert scratch.stats_i.dtype == scratch.pix_cnt.dtype == torch.int64
        # Independently draw the same raw clips without running a prefetcher.
        ds = g.data.VOSMemmapDataset(path, load_siblings=True, enforce_cleanroom=True)
        loader = g.data.DistributedVOSLoader(ds, bsz, seed=seed, num_threads=1)
        slot = g.data._HostSlot(bsz, 16, h, w, pin=False, load_distractors=True)
        try:
            inputs = [v.numpy() for v in (slot.rgb, slot.masks_p, slot.valid, slot.present,
                                          slot.ignore_p, slot.weights, slot.ds_ids)]
            has_dist = []
            has_ignore = loader.fill_host_buffers(loader.next_indices(), *inputs,
                                                  distractor_buf=slot.distractor_p.numpy(),
                                                  has_distractor_out=has_dist, target_t_len=16)
            assert has_ignore and has_dist == [True]
        finally:
            loader.close()

        def strided(x):
            x = x.to(device)
            return torch.stack((x, x), dim=-1)[..., 1]

        # PR-2K's 32-slot augmentation ABI and rank-zero Philox seed. Build
        # these independently so a missing or misrouted G67 option is visible.
        probs = torch.tensor([.5, .75, .75, 0., .5, .45, 0., 0., 0., .55, 0., 0., 0., .25, .1, 0.,
                              0., 2., 8., .45, .6, .65, 0., 1., .35, .55, 1., 0., 0., 0., 0., 0.], device=device)
        rng = torch.Generator(device=device).manual_seed(seed * 1000003 + 17293)
        frames, prompt, target, valid, present, ignore, distractor, _ = g.aug.vos_aug_triton_forward(
            strided(slot.rgb), strided(slot.masks_p), strided(slot.valid.bool()),
            strided(slot.ignore_p), strided(slot.distractor_p), probs, has_ignore=True, has_distractor=True,
            b1_skip_mask=torch.zeros(bsz, device=device, dtype=torch.bool), scale_jitter_range=(.75, 1.35),
            temporal_stride_mode=None, rgb_norm="minus1_1",
            ever_has_prompt_jitter=False, ever_has_prompt_part_drop=False, clean_occ_pan=True, generator=rng,
            scratch_bufs=g.aug._VOSAugScratch(device=device))
        expected = (frames, prompt, target, valid, present, ignore, distractor)
        assert actual.frames.shape == (bsz, 16, 3, h, w)
        for got, ref in zip((actual.frames, actual.prompt_mask, actual.target_masks, actual.valid_frame_mask,
                             actual.present_mask, actual.ignore_pixel_mask, actual.distractor_mask), expected, strict=True):
            assert torch.equal(got, ref)


@gpu
def test_cuda_override_and_shrink_rebuilds_triton_scratch(manifest):
    device, _ = g.g65._gpu1()
    loader = g.data.DistributedVOSLoader(g.data.VOSMemmapDataset(manifest, load_siblings=True), 2)
    with g.build_g67_stage3_prefetch_aug_loader(loader, device, multi_obj_k=4, target_hw=128) as adapter:
        pf = adapter.prefetcher
        assert loader.multi_obj_k == 1 and pf.multi_obj_k == 4
        assert next(adapter).prompt.shape == (2, 4, 128, 128)
        assert pf._triton_aug_scratch.max_hw == 128
        pf.set_target_size(64)
        assert pf._triton_aug_scratch is None
        assert next(adapter).target_masks.shape == (2, 16, 4, 64, 64)
        assert pf._triton_aug_scratch.max_hw == 64


@gpu
def test_seeded_triton_sync_async_queue_depth_equivalence(manifest):
    device, _ = g.g65._gpu1()
    with g._source(manifest, 2, device, "sync_aug", 73) as source:
        expected = [next(source) for _ in range(4)]
        assert source.prefetcher._triton_aug_scratch is not None
        assert not source.prefetcher.double_buffer and source.prefetcher._draw_order_seq == len(expected)
    for depth in (1, 3):
        with g.build_g67_stage3_prefetch_aug_loader(
                manifest, device, batch_size=2, multi_obj_k=2, seed=73, gpu_queue_depth=depth) as source:
            assert source.prefetcher._gpu_queue_depth == depth
            for ref in expected:
                _assert_same_views(next(source), ref)


@gpu
def test_triton_effect_and_raw_future_isolation():
    audit = g.augmentation_audit(g.g65._gpu1()[0])
    assert audit["raw_future_rgb_t7_max_abs"] == 0 < audit["suffix_control_max_abs"]
    assert audit["void_pixels"] > 0 and 0 < audit["mixed_window_clips"] < audit["clips"]
    assert all(v["changed_clips"] > 0 for v in audit["ablations"].values())
    assert audit["ablations"]["b1_paste_to_distractor"]["distractor_pixels_added"] > 0


@gpu
def test_prefetch_stream_released_and_draws_reproducible(manifest):
    device, _ = g.g65._gpu1()
    opt = dict(batch_size=2, multi_obj_k=2, n_slots=3)
    with g.build_g67_stage3_prefetch_aug_loader(manifest, device, **opt) as a:
        stream = weakref.ref(a.prefetcher._copy_stream)
        assert a.prefetcher.gpu_aug_backend == "triton" and a.prefetcher.double_buffer
        draw = next(a)
        a.set_aug_probs(occ_aug_prob=.9)
        got = next(a)
    gc.collect()
    assert stream() is None and a.teardown["stream_drained"]
    with g.build_g67_stage3_prefetch_aug_loader(manifest, device, **opt) as a:
        _assert_same_views(draw, next(a))
        a.set_aug_probs(occ_aug_prob=.9)
        _assert_same_views(got, next(a))


@gpu
@pytest.mark.parametrize("unlabeled_kd_gate", [False, True])
@pytest.mark.parametrize("hard_gt_only", [False, True])
def test_soup7_ovis_unlabeled_t7(unlabeled_kd_gate, hard_gt_only):
    """Model an OVIS annotation gap on a decoded, augmented 16-frame clip."""
    device, _ = g.g65._gpu1()
    teacher = g.g65.g62.load_pr2i_frozen_soup_teacher(g.g65.SOUP7, device)
    with tempfile.TemporaryDirectory(dir=g._WORK) as root:
        path = g._fixture(Path(root), 512, 16)
        with g.g65._make(teacher, 512, g._MODE, False, unlabeled_kd_gate=unlabeled_kd_gate,
                         hard_gt_only=hard_gt_only) as b, \
                g.wrap_g65_with_async_prefetch_augs(b, path, batch_size=2, multi_obj_k=2,
                                                   long_window_prob=0.) as a:
            opt = b.make_optimizer()
            norms = []
            for _ in range(g.g65._SINGLE_WARMUP + 2):
                raw = a.prefetcher.next_batch()
                baseline = g.stage3_view(raw)
                assert baseline.supervise_frame_mask[:, 7].all()
                assert baseline.supervise_frame_mask[:, 8:].any()
                raw.valid_frame_mask[:, 7] = False
                raw.target_masks_k[:, 7] = float("nan")
                view = g.stage3_view(raw)
                assert view.context_frame_mask[:, 7].all() and not view.label_valid_mask[:, 7].any()
                assert not view.supervise_frame_mask[:, 7].any()
                assert torch.equal(view.supervise_frame_mask[:, 8:], baseline.supervise_frame_mask[:, 8:])
                assert torch.equal(view.frames[:, 7], raw.frames[:, 7])
                row = view.train_step(b, opt)
                assert row["loss"].isfinite() and not row["step_vetoed"]
                if hard_gt_only:
                    assert row["loss"] == row["q4_loss"] and row["writer_aux"] == 0.
                norms.append(row["grad_norm"].item())
                assert 0 < norms[-1] < 1e3
            assert b.stats["train_captures"] == 1 and b.stats["train_replays"] == 2
            print("OVIS t7", json.dumps(dict(unlabeled_kd_gate=unlabeled_kd_gate, hard_gt_only=hard_gt_only,
                                             grad_norms=norms, engines={k: int(v) for k, v in b.stats.items()}),
                                        allow_nan=False))


@gpu
def test_soup7_graph_replay_with_changing_validity():
    device, _ = g.g65._gpu1()
    teacher = g.g65.g62.load_pr2i_frozen_soup_teacher(g.g65.SOUP7, device)
    with tempfile.TemporaryDirectory(dir=g._WORK) as root:
        path = g._fixture(Path(root), 512, 16)
        with g.g65._make(teacher, 512, g._MODE, False) as b:
            opt = b.make_optimizer()
            writer = b._writer_loss
            bound = []

            def observe(*args, **kwargs):
                bound.append(kwargs["distractor_mask"].data_ptr())
                return writer(*args, **kwargs)

            b._writer_loss = observe
            with g.wrap_g65_with_async_prefetch_augs(b, path, batch_size=2, multi_obj_k=2) as a:
                for i in range(5):
                    if i == 3:
                        before = dict(b.stats)
                        a.set_aug_probs(long_window_prob=1., long_window_endpoint_only=True)
                    raw = a.prefetcher.next_batch()
                    if i == 2:
                        # Internal annotation gap at the first teacher endpoint.
                        baseline = g.stage3_view(raw)
                        assert baseline.supervise_frame_mask[:, 7].all()
                        assert baseline.supervise_frame_mask[:, 8:].any()
                        raw.valid_frame_mask[:, 7] = False
                        raw.target_masks_k[:, 7] = float("nan")
                    if i == 3:
                        raw.unknown_void_frames = torch.zeros_like(raw.valid_frame_mask)
                        raw.unknown_void_frames[0, 15] = True
                    view = g.stage3_view(raw)
                    if i == 2:
                        assert view.context_frame_mask[:, 7].all() and not view.label_valid_mask[:, 7].any()
                        assert not view.supervise_frame_mask[:, 7].any()
                        assert torch.equal(view.supervise_frame_mask[:, 8:], baseline.supervise_frame_mask[:, 8:])
                        assert torch.equal(view.frames[:, 7], raw.frames[:, 7])
                    view.distractor_mask[..., :16, :16] = bool(i % 2)
                    result = view.train_step(b, opt)
                    assert torch.isfinite(result["loss"]) and result["grad_norm"] > 0
                    if i == 2:
                        assert result["grad_norm"] < 1e3 and not result["step_vetoed"]
                        assert g._shared_view_delta(b, view) == 0.
                    if i >= g.g65._SINGLE_WARMUP:
                        fixed = g.Stage3View(*b._training_plan.inputs)
                        assert bound[-1] == fixed.distractor_mask.data_ptr() != view.distractor_mask.data_ptr()
                        assert torch.equal(fixed.distractor_mask, view.distractor_mask)
                        assert torch.equal(fixed.context_frame_mask, view.context_frame_mask)
                        assert torch.equal(fixed.label_valid_mask, view.label_valid_mask)
                        assert torch.equal(fixed.unknown_void_frames, view.unknown_void_frames)
                assert g._check_replays(b, before, 2)["graph_replays"] == 2
                assert not view.valid_objects[:, 1].any()
                assert not view.supervise_frame_mask[:, :-1].any()
                assert g._shared_view_delta(b, view) == 0
                assert all(row["future_frame_max_abs"] == 0
                           for row in g.g65._causal(b, view).values())


@pytest.mark.parametrize("objects", [1, 2])
@pytest.mark.parametrize("sink", [False, True])
def test_active_ablation_export_strict_and_native_reload(tmp_path, objects, sink):
    device = torch.device("cpu")
    raw = g.g65._student(device, 64)
    flags = dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=True)
    view = g.g65.g62.procedural_batch(1, 64, objects, seed=74)
    if objects > 1 and sink:
        g.g65.prepare_g65_student_for_ddp(raw)
    with patch.object(g, "_WORK", tmp_path), g.g65.install_g65_stage3_train_accel(
            ProbeTeacher(), raw, **flags) as bridge:
        with torch.no_grad():
            if sink:
                raw.qm_refiner.absent_null_sink.normal_(std=.25)
            raw.blocks[5].mixer.occ_freeze_bias.fill_(-.625)
        clean = bridge.export_clean_student()
        report = g._certify_ddp_export(raw, clean, view)
        assert report["build_vos_model_strict"] and report["eval_vos_streaming_strict"]
        assert report["bitwise_max_abs"] == report["future_frame_max_abs"] == 0.
        assert flags.items() <= report.items()
        assert report["channels_last_bitwise"]
        with patch.object(raw.blocks[5], "_gdn2_accepts_occ_freeze", False), pytest.raises(
                RuntimeError, match="ablations"):
            g._certify_ddp_export(raw, clean, view)
        if sink:
            with patch.object(raw.qm_refiner, "_cross_attn", clean.qm_refiner._cross_attn), pytest.raises(
                    RuntimeError, match="ablations"):
                g._certify_ddp_export(raw, clean, view)
    with pytest.raises(RuntimeError, match="changed student weights"):
        g._certify_ddp_export(raw, clean, view)


def test_detect_student_acceleration_without_regional_compile():
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    raw = torch.nn.Sequential(torch.nn.Linear(4, 4))
    other = torch.nn.Identity()
    lease = dict(model=raw, g61={})
    for context in (patch.dict(g29._STUDENT_INSTALL_STACK, {id(raw): [object()]}),
                    patch.object(g.g65.g61.g57.g55, "_TRAINING", lease),
                    patch.object(raw[0], "_compiled_call_impl", raw[0].forward),
                    patch.object(raw[0], "_g1_save_qkv_spatial_installed", True, create=True)):
        with context:
            assert g._live_student_acceleration(raw)
            assert not g._live_student_acceleration(other)
        assert not g._live_student_acceleration(raw)


def test_open_accelerated_export_preserves_training(tmp_path):
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm

    raw = g.g65._student(torch.device("cpu"), 64)
    g.g65.prepare_g65_student_for_ddp(raw, qm_absent_null_sink=True)
    view = g.g65.g62.procedural_batch(1, 64, 2, seed=74)
    with patch.object(g, "_WORK", tmp_path), g.g65.install_g65_stage3_train_accel(
            ProbeTeacher(), raw, qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True) as bridge, ExitStack() as stack:
        stack.callback(qm._g1.unpatch_walnut_h4k4_g1_fusions, raw)
        qm.apply_g1_fusions_preserving_g3_order(raw)
        for name in g.g65._DDP_REGIONS:
            if name != "writer_aux":
                region = getattr(raw, name)
                compiled = torch.compile(region.forward, backend="eager", fullgraph=True, dynamic=False)
                stack.enter_context(patch.object(region, "forward", compiled))
        clean = bridge.export_clean_student()
        # Force observable rounding drift even on a CPU backend that executes eager ops.
        def drift(module, inputs, output):
            return dict(output, mask_logits=output["mask_logits"] + .001)

        stack.enter_context(raw.register_forward_hook(drift))
        raw.train()
        report = g._certify_ddp_export(raw, clean, view)
        assert report["channels_last_bitwise"] and raw.training
        assert report["cross_layout_bf16_max_abs"]["mask_logits"] > 0


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("objects,field", [(1, "unc_logits"), (2, "agg_logits")])
def test_channels_last_export_rejects_missing_native_logits(tmp_path, accelerated, objects, field):
    device = torch.device("cpu")
    raw = g.g65.prepare_g65_student_for_ddp(g.g65._student(device, 64), qm_absent_null_sink=True)
    view = g.g65.g62.procedural_batch(1, 64, objects, seed=74)

    def omit_native_logits(module, inputs, output):
        if not module.stem._channels_last_input and inputs[1].size(1) == objects:
            output.pop(field)

    with patch.object(g, "_WORK", tmp_path), g.g65.install_g65_stage3_train_accel(
            ProbeTeacher(), raw, qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=False) as bridge:
        clean = bridge.export_clean_student()
        reference = g.g65._student(device, 64)
        with patch.object(g.g65, "_student", return_value=reference), \
                patch.object(raw, "_g1_save_qkv_spatial_installed", accelerated, create=True), \
                reference.register_forward_hook(omit_native_logits):
            assert g._live_student_acceleration(raw) == accelerated
            with pytest.raises(RuntimeError, match="native export changed output keys"):
                g._certify_ddp_export(raw, clean, view)


def test_channels_last_export_rejects_changed_agg_logits(tmp_path):
    raw = g.g65.prepare_g65_student_for_ddp(g.g65._student(torch.device("cpu"), 64))
    view = g.g65.g62.procedural_batch(1, 64, 2, seed=74)

    def tamper(module, inputs, output):
        assert module.stem._channels_last_input
        return dict(output, agg_logits=output["agg_logits"] + 1.)

    with patch.object(g, "_WORK", tmp_path), g.g65.install_g65_stage3_train_accel(
            ProbeTeacher(), raw, gdn2_l5_soft_occ_freeze=True) as bridge:
        clean = bridge.export_clean_student()
        raw.train()
        with raw.register_forward_hook(tamper), pytest.raises(RuntimeError, match="changed agg_logits"):
            g._certify_ddp_export(raw, clean, view)
        assert raw.training


def test_export_rejects_modified_student_before_inference():
    student = torch.nn.Linear(4, 4)
    clean = torch.nn.Linear(4, 4)
    clean.load_state_dict(student.state_dict(), strict=True)
    with torch.no_grad():
        clean.weight[0, 0].add_(1.)
    with pytest.raises(RuntimeError, match="changed student weights"):
        g._certify_ddp_export(student, clean, None)


@pytest.mark.parametrize("chunks, expected", [(1, g._CASES[0]), (3, (512, 2))])
def test_ablation_benchmark_batch_sizes(tmp_path, chunks, expected):
    with patch.object(g, "_WORK", tmp_path), patch.object(g.g65, "_gpu1", return_value=("cpu", "probe")), \
            patch.object(g.g65.g62, "load_pr2i_frozen_soup_teacher"), patch.object(g.g65, "_student_binding"), \
            patch.object(g, "_fixture", side_effect=RuntimeError("fixture reached")) as fixture, \
            pytest.raises(RuntimeError, match="fixture reached"):
        g.benchmark(rollout_chunks=chunks, qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    size, mbs = expected
    assert fixture.call_args.args[1:] == (size, 20 * mbs)


@pytest.mark.parametrize("sink, freeze", [(False, False), (True, False), (False, True), (True, True)])
def test_verify_every_teacher_chunk_and_training_replay(sink, freeze):
    counts = dict(stair_fallback=0, vetoed_steps=0, train_captures=1, captures=1, train_replays=1, replays=9)
    plan = SimpleNamespace(inputs=(torch.empty(12, 16, 3, 512, 512, device="meta"),))
    bridge = SimpleNamespace(_training_plan=plan, accelerated=True, hard_gt_only=False,
                             qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=freeze,
                             stats=dict(counts, train_replays=4, replays=18))
    assert g._check_replays(bridge, counts, 3)["teacher_chunks"] == 3
    bridge.stats["replays"] -= 1
    with pytest.raises(RuntimeError, match="frozen teacher replays"):
        g._check_replays(bridge, counts, 3)
    bridge.stats["train_replays"] -= 1
    with pytest.raises(RuntimeError, match="static replay"):
        g._check_replays(bridge, counts, 3)


def test_unknown_and_distractor_safety_on_both_paths():
    batch = _batch()
    batch.distractor_mask = torch.ones_like(batch.target_masks, dtype=torch.bool)
    batch.ignore_pixel_mask = torch.zeros_like(batch.target_masks_k, dtype=torch.bool)
    batch.ignore_pixel_mask[:, :, 1, :3] = True
    batch.unknown_void_frames = torch.zeros(2, 16, dtype=torch.bool)
    batch.unknown_void_frames[:, 7] = True
    batch.valid_frame_mask[:, 6] = False
    view = g.stage3_view(batch, unknown_void_frames=[[15], [15]])
    assert view.unknown_void_frames[:, 7::8].all() and view.context_frame_mask.all()
    assert not view.supervise_frame_mask[:, 7::8].any()
    assert not view.distractor_mask[:, (6, 7, 15)].any()
    assert not (view.distractor_mask & (view.target_masks | view.ignore_pixel_mask)).any()
    assert view.distractor_mask.any() and batch.distractor_mask.all()
    assert view.options()["unknown_void_frames"] is view.unknown_void_frames
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), unlabeled_kd_gate=True) as bridge:
        with patch.object(g.g65.g62, "endpoint_kd_loss", side_effect=AssertionError("unfused")), \
                patch.object(g.g65._MaskKL, "apply", wraps=g.g65._MaskKL.apply) as fused:
            out = view.forward(bridge)
            assert out.kd_loss == 0
            for grad in torch.autograd.grad(out.loss, (out.mask_logits, out.occ_logits)):
                assert not grad[:, 7::8].any()
            normal = g.stage3_view(_batch())
            normal.forward(bridge)
            normal.train_step(bridge, bridge.make_optimizer())
            assert fused.call_count == 3
            assert fused.call_args.args[3] is not None and fused.call_args.args[4] is not None


def test_manifest_void_is_distinct_from_unlabeled_after_stacking(manifest):
    meta = json.loads(manifest.read_text())
    for i, row in enumerate(meta["shards"][0]["clips"]):
        row["unknown_void_frames"] = [row["frame_indices"][7 if i % 2 == 0 else 15]]
    manifest.write_text(json.dumps(meta))
    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, "cpu", batch_size=1, target_batch_size=2, max_batch_size=2, shuffle=False,
            long_window_prob=0., augment=False) as adapter:
        batch = adapter.prefetcher.next_batch()
        assert batch.dataset_ids.tolist() == [0, 0]
        assert batch.unknown_void_frames.nonzero().tolist() == [[0, 7], [1, 15]]
        batch.valid_frame_mask[:, 3] = False
        view = g.stage3_view(batch)
        assert not view.unknown_void_frames[:, 3].any()
        assert not view.label_valid_mask[:, 3].any() and view.context_frame_mask.all()
        assert not view.supervise_frame_mask[view.unknown_void_frames].any()


def test_lazy_siblings_fd_defaults_and_zero_lookahead(manifest, monkeypatch):
    monkeypatch.delenv("VOS_SHARD_MAX_OPEN_FDS", raising=False)
    with patch.object(g.data.VOSShardHandle, "_ensure_open", side_effect=AssertionError("eager mmap")), \
            g.build_g67_stage3_prefetch_aug_loader(
                manifest, "cpu", batch_size=1, long_window_prob=0., _factory=g._TimedPrefetcher) as a:
        assert os.environ["VOS_SHARD_MAX_OPEN_FDS"] == "4096"
        assert not a.prefetcher.loader.dataset.load_siblings
        assert a.prefetcher._fadvise_lookahead == 2
        assert a.prefetcher.aug_kwargs["aug_clean_occ_pan"] is True
    monkeypatch.setenv("VOS_SHARD_MAX_OPEN_FDS", "128")
    with patch.object(g.data.DistributedVOSLoader, "peek_upcoming_indices", side_effect=AssertionError("peek")), \
            patch.object(os, "posix_fadvise", side_effect=AssertionError("advice")), \
            g.build_g67_stage3_prefetch_aug_loader(
                manifest, "cpu", batch_size=1, long_window_prob=0., lookahead=0) as a:
        assert os.environ["VOS_SHARD_MAX_OPEN_FDS"] == "128"
        assert a.prefetcher._fadvise_lookahead == 0
        next(a)
    with pytest.raises(ValueError, match="lookahead"):
        g.build_g67_stage3_prefetch_aug_loader(manifest, "cpu", batch_size=1, lookahead=-1)


def test_willneed_watermark_and_actual_window_sources(manifest):
    # Drive the synchronous worker explicitly to make the exact lookahead
    # boundary observable, including stitched windows from multiple clips.
    def collect(prob, depth):
        ranges, reads = [], []
        original = g.data.LongRecordingWindowSampler.read_entry_window_into

        def observed(sampler, entry, positions, *args, **kwargs):
            reads.append(tuple(dict.fromkeys(entry.frame_sources[int(t)][0] for t in positions)))
            return original(sampler, entry, positions, *args, **kwargs)

        def advise(fd, off, length, flag):
            assert flag == os.POSIX_FADV_WILLNEED
            ranges.append((os.fstat(fd).st_ino, off, length))

        with patch.object(os, "posix_fadvise", advise), \
                patch.object(g.data.LongRecordingWindowSampler, "read_entry_window_into", observed), \
                g.build_g67_stage3_prefetch_aug_loader(
                    manifest, "cpu", batch_size=1, shuffle=False, long_window_prob=prob,
                    lookahead=depth, _factory=g._SyncPrefetcher, augment=False) as a:
            views = [next(a) for _ in range(3)]
        return ranges, reads, views

    row = 16 * 64 * 64 * 3
    ranges, _, _ = collect(0., 2)
    assert len(set(ranges)) == len(ranges) == 10  # three draws and two pending, RGB + mask
    assert {off // row for _, off, n in ranges if n == row} == set(range(5))
    ref_ranges, sources, reference = collect(1., 0)
    assert not ref_ranges
    actual, draws, views = collect(1., 2)
    assert sources == draws and any(len(src) > 1 for src in sources)
    for a, b in zip(reference, views, strict=True):
        _assert_same_views(a, b)
    assert len(set(actual)) == len(actual)
    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, "cpu", batch_size=1, shuffle=False, long_window_prob=1.,
            lookahead=0, _factory=g._SyncPrefetcher, augment=False) as a:
        sampler = a.prefetcher._lw_sampler
        with patch.object(sampler, "read_entry_window_into", wraps=sampler.read_entry_window_into) as read:
            for _ in range(5):
                next(a)
            expected = {entry.frame_sources[int(t)][0] for call in read.call_args_list
                        for entry, positions in [call.args[:2]] for t in positions}
    assert {off // row for _, off, n in actual if n == row} == expected


def test_aug_controls_and_rank_affinity_before_slots(manifest):
    original = os.sched_getaffinity(0)
    cpus = {min(original)}
    seen = []

    def factory(loader, device, **options):
        seen.append(os.sched_getaffinity(0))
        assert options["worker_cpus"] == loader._worker_cpus == cpus
        return g._GuardedPrefetcher(loader, device, **options)

    with g.build_g67_stage3_prefetch_aug_loader(
            manifest, "cpu", batch_size=1, rank=1, world_size=2, num_threads=2, _factory=factory,
            worker_cpus={0: original, 1: cpus}, prompt_jitter_prob=.2, prompt_part_drop_prob=.3,
            aspect_crop_prob=.4, clean_occ_pan=False, aug_kwargs={"prompt_jitter_prob": .8}) as a:
        assert seen == [cpus] and os.sched_getaffinity(0) == original
        assert os.sched_getaffinity(a.prefetcher._thread.native_id) == cpus
        assert a.prefetcher.aug_kwargs["aug_clean_occ_pan"] is False
        for factor in (1., 0., .5):
            a.set_aug_scale(factor)
            probs = a.get_aug_probs()
            for key, p in (("prompt_jitter_prob", .2), ("prompt_part_drop_prob", .3), ("aspect_crop_prob", .4)):
                assert probs[key] == pytest.approx(p * factor)
        next(a)
    assert os.sched_getaffinity(0) == original


@pytest.mark.parametrize("mode", ["--bench", "--ddp"])
def test_cli_passthrough(mode, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g67", mode, "--rank", "0", "--use-fp8-staircase",
                                      "--student-ckpt", "override.pt",
                                      "--prompt-jitter-prob", ".4", "--prompt-part-drop-prob", ".2",
                                      "--aspect-crop-prob", ".3", "--no-clean-occ-pan", "--no-load-siblings",
                                      "--lookahead", "0", "--worker-cpus", "2", "3"])
    with patch.object(g, "files_sha256", return_value={}), \
            patch.object(g, "benchmark" if mode == "--bench" else "_ddp", return_value={"ranks": [{}]}) as run, \
            patch.object(g, "_save", side_effect=AssertionError("overwrote release results")):
        g.main()
        assert run.call_args.kwargs == dict(hard_gt_only=False, use_fp8_staircase=True, student_ckpt=Path("override.pt"),
            prompt_jitter_prob=.4, prompt_part_drop_prob=.2, aspect_crop_prob=.3,
            clean_occ_pan=False, load_siblings=False, eager_open_mmaps=False, lookahead=0, worker_cpus=[2, 3],
            rollout_aug=False)


def test_vanished_and_unknown_veto_hard_and_unlabeled_kd():
    batch = _batch()
    batch.target_masks_k[:, 7::8] = 0
    batch.target_vanished = torch.zeros_like(batch.valid_frame_mask)
    batch.target_vanished[0, 7] = True
    view = g.stage3_view(batch, target_vanished=[[], [15]], unknown_void_frames=[[15], [7]])
    assert view.target_vanished.nonzero().tolist() == [[0, 7], [1, 15]]
    assert view.unknown_void_frames.nonzero().tolist() == [[0, 15], [1, 7]]
    assert view.context_frame_mask.all() and batch.valid_frame_mask.all()
    assert not view.supervise_frame_mask[:, 7::8].any()
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), unlabeled_kd_gate=True) as bridge:
        out = view.forward(bridge)
        assert out.kd_loss.item() == 0.
        for term in (out.kd_loss, out.hard_loss):
            for grad in torch.autograd.grad(term, (out.mask_logits, out.occ_logits), retain_graph=True):
                assert not grad[:, 7::8].any()
        masks = []

        def record_mask(module, args, kwargs):
            masks.append(kwargs["valid_frame_mask"])

        with bridge.q4.register_forward_pre_hook(record_mask, with_kwargs=True):
            view.train_step(bridge, bridge.make_optimizer())
        assert masks and all(not mask[:, 7::8].any() for mask in masks)


def test_triton_source_erasure_vs_intentional_occlusion():
    # CPU interpretation of the exact packed-mask kernel. The post-warp
    # output is empty for every frame. Only base geometry distinguishes
    # accidental loss from an intentional clean pan or overlay.
    script = '''
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g67_pr2i_g65_async_prefetch_triton_aug_sm103 as g
masks = torch.full((1, 2, 16, 8, 1), 255, dtype=torch.uint8)
stats = torch.ones(1, 2, 16, 7, dtype=torch.int64)
source = torch.arange(16, dtype=torch.int32)
base = torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(16, 1)
base[7, 2] = 5.  # crop
masks[0, 1, 15] = 0
masks[0, 1, 15, 0, 0] = 1
valid = torch.ones(16, dtype=torch.bool)
objects = torch.ones(2, dtype=torch.bool)
present = torch.zeros(16, 2, dtype=torch.bool)
lost = torch.empty(16, 2, 2, dtype=torch.bool)
stats[0, 0, 7, 0] = 0  # genuinely absent
g._base_visibility[(32, 2)](masks, stats, source, base, valid, objects, present, lost,
                         8, 8, 1, 2, 2, 2, True, 2)
assert lost.all(-1).nonzero().tolist() == [[7, 1], [15, 1]], lost
'''
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1",
                            PYTHONPATH=os.pathsep.join(map(str, (g._SRC, g._MODULE.parents[2])))))


@pytest.mark.parametrize("policy", ["shared", "reclaimed", "repeat", "shared_window", "shared_repeat", "epoch_wrap"])
def test_two_batch_quota_lookahead_preserves_draws(manifest, policy):
    def collect(depth):
        ds = g.data.VOSMemmapDataset(manifest, load_siblings=False, **g._WINDOW)
        pool = (g.data.SharedManifestDomainCapPool(ds, total_budget_clips=16, shuffle=True)
                if policy.startswith("shared") else None)
        loader = g.data.DistributedVOSLoader(
            ds, 1, shuffle=False, seed=103 if policy == "shared_repeat" else 42, shared_quota_pool=pool,
            long_window_quota_pool=pool if policy == "shared_window" else None,
            long_window_domain_caps={"ovis": 2} if policy in ("repeat", "shared_repeat") else None,
            long_window_prob=float(policy in ("repeat", "shared_window", "shared_repeat")))
        if policy == "reclaimed":
            loader._reclaimed_indices.extend([9, 7, 13])
        if policy == "epoch_wrap":
            for i in range(14):
                assert loader.next_indices().tolist() == [i]
        advice, reads = [], []
        row = 16 * 64 * 64 * 3

        def advise(fd, off, size, flag):
            assert flag == os.POSIX_FADV_WILLNEED
            if size == row:
                advice.append(off // row)

        clip = ds.read_clip_into
        window = g.data.LongRecordingWindowSampler.read_entry_window_into

        def on_clip(index, *args, **kwargs):
            reads.append([index])
            return clip(index, *args, **kwargs)

        def on_window(sampler, entry, positions, *args, **kwargs):
            reads.append(list(g._sources(entry, positions)))
            return window(sampler, entry, positions, *args, **kwargs)

        with patch.object(os, "posix_fadvise", advise), patch.object(ds, "read_clip_into", on_clip), \
                patch.object(g.data.LongRecordingWindowSampler, "read_entry_window_into", on_window), \
                g.build_g67_stage3_prefetch_aug_loader(
                    loader, "cpu", augment=False, _factory=g._SyncPrefetcher, lookahead=depth) as adapter:
            views = [next(adapter)]
            initial = advice.copy()
            views.extend(next(adapter) for _ in range(2))
        return initial, reads, views

    disabled, expected, reference = collect(0)
    initial, reads, actual = collect(2)
    assert disabled == [] and reads == expected
    assert len(initial) == len(set(initial)) and set(initial) == {i for draw in expected for i in draw}
    if policy == "reclaimed":
        assert reads == [[9], [7], [13]]
    if policy == "epoch_wrap":
        assert reads == [[14], [15], [0]]
        assert sorted(initial) == [0, 14, 15]
    if policy == "repeat":
        assert sum(map(len, reads)) == 5 and reads[-1] == [2]
    if policy == "shared_repeat":
        assert reads == [[9, 11], [1, 3], [10]]
        assert sorted(initial) == [1, 3, 9, 10, 11]
    for a, b in zip(reference, actual, strict=True):
        _assert_same_views(a, b)


@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_stage3_view_and_long_void_bits(tmp_path, chunks):
    t = chunks*16
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=chunks)
    meta = json.loads(path.read_text())
    for row in meta["shards"][0]["clips"]:
        row["unknown_void_frames"] = [row["frame_indices"][i] for i in (7, 31, t-1)]
    path.write_text(json.dumps(meta))
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", batch_size=1, target_batch_size=2,
            max_batch_size=2, rollout_chunks=chunks, long_window_prob=0., augment=False, shuffle=False) as loader:
        batch = loader.prefetcher.next_batch()
        assert batch.unknown_void_frames.nonzero().tolist() == [[b, i] for b in (0, 1) for i in (7, 31, t-1)]
        batch.target_vanished[:, 17::16] = True
        batch.frames[0, 27] = float("nan")
        view = g.stage3_view(batch, rollout_chunks=chunks)
        assert view.rollout_chunks == chunks and view.frames.shape == (2, t, 3, 64, 64)
        assert not view.context_frame_mask[0, 27:].any()
        assert view.context_frame_mask[1].all()
        assert not view.supervise_frame_mask[view.unknown_void_frames | view.target_vanished].any()
        assert view.supervise_frame_mask[1, 16::16].all()
        for i, chunk in enumerate(view.chunks()):
            assert chunk.prompt is view.prompt and chunk.valid_objects is view.valid_objects
            for name in ("frames", "target_masks", "label_valid_mask", "ignore_pixel_mask", "context_frame_mask",
                         "supervise_frame_mask", "unknown_void_frames", "target_vanished", "distractor_mask"):
                assert torch.equal(getattr(chunk, name), getattr(view, name)[:, i*16:(i+1)*16])
        assert next(loader).rollout_chunks == chunks


@pytest.mark.parametrize("mode", ["--bench", "--ddp"])
@pytest.mark.parametrize("flag", [None, "--rollout-aug", "--no-rollout-aug"])
def test_rollout_cli(mode, flag, monkeypatch, capsys):
    argv = ["g67", mode, "--rank", "0", "--rollout-chunks", "4"]
    monkeypatch.setattr(sys, "argv", argv if flag is None else [*argv, flag])
    with patch.object(g, "files_sha256", return_value={}), \
            patch.object(g, "benchmark" if mode == "--bench" else "_ddp",
                         return_value={"cases": {"512:64": {"ranks": [{}]}}}) as run, \
            patch.object(g, "_validate_rollout"), \
            patch.object(g, "_save") as save:
        g.main()
        assert run.call_args.kwargs["rollout_aug"] is (flag == "--rollout-aug")
        if flag == "--rollout-aug":
            save.assert_not_called()
            assert mode[2:].lower() in capsys.readouterr().out.lower()
        else:
            assert save.call_args.args[0] == mode[2:] + "_64"
        assert run.call_args.kwargs["rollout_chunks"] == 4 and not run.call_args.kwargs["use_fp8_staircase"]


@gpu
@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_triton_prefetch(tmp_path, chunks):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=chunks)
    with g.build_g67_stage3_prefetch_aug_loader(path, device, batch_size=2, multi_obj_k=2,
            rollout_chunks=chunks, long_window_prob=0.) as loader:
        view = next(loader)
        assert view.frames.shape == (2, chunks*16, 3, 64, 64)
        assert view.target_vanished.shape == (2, chunks*16)
        assert all(part.frames.size(1) == 16 for part in view.chunks())


@pytest.mark.parametrize("length", [48, 64])
def test_rollout_every_suffix_preserves_earlier_outputs(length):
    rgb = torch.randint(256, (2, length, 32, 32, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(1))
    masks = torch.zeros(2, length, 32, 32)
    masks[:, :, 8:24, 8:24] = 1.
    valid = torch.ones(2, length, dtype=torch.bool)

    def draw(x, y, v):
        result, lost = g._augment_cpu(x, y, v, generator=torch.Generator().manual_seed(40),
            occ_aug_prob=1., b1_longstride_prob=1., copy_paste_prob=1., hard_distractor_prob=1.,
            scale_jitter_prob=.8, frame_blur_prob=.4, frame_photo_drift_prob=.25)
        return (*result, lost)

    baseline = draw(rgb, masks, valid)
    for cut in range(1, length):
        x, y, v = rgb.clone(), masks.clone(), valid.clone()
        x[:, cut:].bitwise_not_()
        y[:, cut:] = 0.
        v[:, cut:] = False
        changed = draw(x, y, v)
        for a, b in zip(baseline, changed, strict=True):
            if a is not None:
                assert torch.equal(a[:, :cut], b[:, :cut]), cut


@pytest.mark.parametrize("length,frame,seed", [
    (48, 15, 40), (64, 15, 70), (48, 7, 35), (48, 23, 31), (48, 31, 22),
    (48, 47, 3), (64, 7, 35), (64, 31, 77), (64, 63, 3),
    (48, 15, 35), (48, 23, 35), (48, 31, 35), (64, 15, 35), (64, 31, 35), (64, 63, 35),
])
def test_rollout_future_annotation_exact_zero(length, frame, seed):
    cut = frame
    torch.manual_seed(123)
    rgb = torch.randint(256, (1, length, 32, 32, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(1))
    masks = torch.zeros(1, length, 32, 32)
    masks[:, :, 8:24, 8:24] = 1
    changed = masks.clone()
    changed[:, frame] = 0

    def augment(y):
        return g._augment_cpu(rgb, y, torch.ones(1, length, dtype=torch.bool),
            hflip_prob=0., affine_prob=0., color_jitter_prob=0., temporal_reverse_prob=0.,
            b1_longstride_prob=.45, b1_occ_prob=.6, occ_aug_v2=True, occ_aug_prob=.5,
            occ_max_frames=4, rgb_norm="minus1_1", generator=torch.Generator().manual_seed(seed))[0]

    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=length//16) as bridge:
        def probe(z):
            x = z[0].float().detach().requires_grad_()
            sup = torch.zeros(1, length, dtype=torch.bool)
            sup[:, cut-7:cut] = True
            out = bridge(x, z[1][:, 0].float(), target_masks=z[1].bool(), supervise_frame_mask=sup)
            logits = out.mask_logits[:, :cut].float()
            grad, = torch.autograd.grad(out.hard_loss, x)
            assert grad[:, :cut].count_nonzero() and not grad[:, cut:].count_nonzero()
            return x[:, :cut].detach(), z[1][:, :cut], logits.detach(), out.occ_logits[:, :cut].detach(), out.hard_loss.detach(), grad[:, :cut]

        with patch.object(g.data, "gpu_vos_augment", wraps=g.data.gpu_vos_augment) as run:
            a, b = augment(masks), augment(changed)
            assert run.call_count == 2
            assert all(call.kwargs[k] == 0 for call in run.call_args_list for k in g._BASE_WARP)
        assert not torch.equal(a[1][:, frame], b[1][:, frame])
        for first, second in zip(probe(a), probe(b), strict=True):
            assert (first.float() - second.float()).abs().max().item() == 0.


def test_rollout_vanished_pixel_from_native_warp():
    script = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g67_pr2i_g65_async_prefetch_triton_aug_sm103 as g
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g65_pr2i_g62_stage3_train_accel_sm103 import ProbeTeacher, tiny

ident = (1., 0., 0., 0., 1., 0.)
src = torch.zeros(64, 64)
src[32, 32] = 1
warped, valid, present, down = g.aug.vos_aug_ref_warp_mask_and_vanish(src, ident, 16, 16)
assert down and not warped.any() and not valid and not present
packed = torch.zeros(1, 48, 64, 8, dtype=torch.uint8)
packed[:, 7::16, 32, 4] = 1
stats = torch.zeros(48, 7, dtype=torch.int64)
stats[7::16, 0] = 1
labels = torch.ones(1, 48, dtype=torch.bool)
labels[:, 7::16] = valid
pres = torch.zeros_like(labels)
lost = torch.empty_like(labels)
g._base_visibility[(48, 1)](packed, stats, torch.arange(48, dtype=torch.int32),
    torch.tensor(ident).repeat(48, 1), labels, None, pres, lost, 64, 64, 8, 16, 16, 1, True, 256, 48)
assert torch.equal(lost, ~labels)
zoom = (1.3, 0., 0., 0., 1.3, 0.)
src.zero_()
src[34, 34] = 1
warped, ok, survives, down = g.aug.vos_aug_ref_warp_mask_and_vanish(src, zoom, 64, 64)
assert down and ok and survives and warped.any()
single = torch.zeros(1, 1, 64, 8, dtype=torch.uint8)
single[0, 0, 34, 4] = 4
missing = torch.ones(1, dtype=torch.bool)
g._base_visibility[(1, 1)](single, torch.ones(1, 7, dtype=torch.int64), torch.zeros(1, dtype=torch.int32),
    torch.tensor(zoom), labels, None, pres, missing, 64, 64, 8, 64, 64, 1, False, 256, 1)
assert not missing.any()
batch = g.data.VOSBatch(torch.zeros(1, 48, 3, 16, 16), torch.ones(1, 1, 16, 16),
    torch.zeros(1, 48, 1, 16, 16), labels, pres, None, torch.ones(1), torch.zeros(1, dtype=torch.long))
batch.target_vanished = lost
view = g.stage3_view(batch, rollout_chunks=3)
with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3,
                                         unlabeled_kd_gate=True) as bridge:
    for chunk in view.chunks():
        assert chunk.target_vanished[0, 7] and not chunk.supervise_frame_mask[0, 7]
        mask = torch.zeros_like(chunk.target_masks, dtype=torch.float32, requires_grad=True)
        occ = torch.zeros(1, 16, 1, requires_grad=True)
        tm, to = torch.full_like(mask[:, 7::8], 4.), torch.full_like(occ[:, 7::8], 4.)
        def kd(veto):
            return g.g65._endpoint_kd(mask, occ, tm, to, chunk.target_masks, unlabeled_kd_gate=True,
                label_valid_mask=chunk.label_valid_mask, target_vanished=veto)
        control = kd(None)
        assert control.mask_gate[0, 0] and control.occ_gate[0, 0]
        hard, _ = bridge.q4(mask, chunk.target_masks.float(), occ_logits=occ, valid_objects=chunk.valid_objects,
                            valid_frame_mask=chunk.supervise_frame_mask, return_metrics=False)
        for loss in (hard, kd(chunk.target_vanished).loss):
            for grad in torch.autograd.grad(loss, (mask, occ)):
                assert grad[:, 7].abs().max().item() == 0.
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=90,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1",
                            PYTHONPATH=os.pathsep.join(map(str, (g._SRC, g._MODULE.parents[2])))))


def test_long_void_registry_and_engine_json():
    reads = g._ResolvedReads(None, None, 12)
    for i in range(1024):
        slots = reads._reserve([i, (1 << 63) + i])
        assert reads._resolve(torch.from_numpy(slots)).tolist() == [i, i - (1 << 63)]
    assert reads.patterns.nbytes == 13 * 8
    assert reads._reserve([0, 0]) == [0, 0]
    assert reads._resolve(torch.tensor([0])).item() == 0
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3,
                                             use_fp8_staircase=True) as bridge:
        bridge.stats["rollout_chunks"] = 3
        bridge.stats["extra"] = torch.tensor(1)
        report = g._check_replays(bridge, {}, 1)
        assert all(type(value) is int for value in report["engines"].values())
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("module", [g.g65, g])
@pytest.mark.parametrize("command", ["--bench", "--ddp"])
def test_both_rollout_cli_policies(module, command):
    args = ["bench", command, "--rank", "0", "--rollout-chunks", "3", "--teacher-window", "24",
            "--gdn2-l5-soft-occ-freeze", "--qm-absent-null-sink"]
    with patch.object(sys, "argv", args), patch.object(module, "files_sha256", return_value={}), \
            patch.object(module, "benchmark" if command == "--bench" else "_ddp",
                         return_value={"cases": {"512:48": {"ranks": [{}]}}}) as run:
        module.main()
    expected = dict(rollout_chunks=3, teacher_window=24, gdn2_l5_soft_occ_freeze=True, qm_absent_null_sink=True)
    assert expected.items() <= run.call_args.kwargs.items()


@gpu
@pytest.mark.parametrize("rollout_aug", [False, True])
def test_live_rollout_annotation_smoke(tmp_path, rollout_aug):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=3)
    raw = g.g65._load_student(g.g65._student(device, 64), g.g65._S2_STUDENT)
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher().to(device), raw, rollout_chunks=3) as bridge:
        report = g._rollout_causality(bridge, path, dict(rollout_chunks=3, rollout_aug=rollout_aug))
        for cut in range(7, 48, 8):
            check = report[str(cut)]
            assert check["annotation_changed"] and check["prefix_frames"] == cut
            assert check["max_abs"] == dict(rgb=0., targets=0., mask_logits=0., occ_logits=0., q4_loss=0., rgb_grad=0.)

def test_tiny_zoom_rejected_and_geometry_stable():
    assert g._AUG["tiny_zoom_prob"] == 0.
    rgb = torch.zeros((1, 48, 64, 64, 3), dtype=torch.uint8)
    masks = torch.zeros(1, 48, 64, 64)
    masks[:, :16, 4:10, 4:10] = 1
    masks[:, 16:, 4:24, 4:24] = 1
    valid = torch.ones(1, 48, dtype=torch.bool)
    opts = dict(hflip_prob=1., affine_prob=0., color_jitter_prob=0., temporal_reverse_prob=0.,
                occ_aug_prob=0., b1_longstride_prob=0., min_prompt_pixels=12, rgb_norm="minus1_1",
                generator=torch.Generator().manual_seed(7))
    with pytest.raises(ValueError, match="tiny_zoom_prob"):
        g._augment_cpu(rgb, masks, valid, tiny_zoom_prob=1., **opts)
    result, _ = g._augment_cpu(rgb, masks, valid, **opts)
    assert torch.equal(result[1][:, :, 0], masks.flip(-1))


@pytest.mark.parametrize("slots,draws", [(6, 1), (8, 2), (6, 15)])
def test_rollout_one_probability_snapshot_no_host_wait(slots, draws):
    import threading

    class Pending:
        def query(self):
            return False

        def synchronize(self):
            pytest.fail("host waited for an in-flight probability copy")

    pf = object.__new__(g._GuardedPrefetcher)
    pf._target_t_len = 64
    pf._aug_rng_lock = threading.RLock()
    pf._copy_stream = SimpleNamespace(record_event=Pending)
    pf._probs_host_ring = [torch.zeros(32) for _ in range(slots)]
    pf._probs_host_np_ring = [slot.numpy() for slot in pf._probs_host_ring]
    pf._probs_copy_events = [None] * slots
    pf._probs_gpu = torch.empty(32)
    pf._probs_ring_idx = 0
    pf._has_void_metadata = False
    pf.training = pf.augment = True
    pf.multi_obj_k = 1
    pf.get_target_size = lambda: 32
    pf._mark_vanished = lambda *args: None
    staged = []

    def plan(self, rgb, masks, *args):
        # Exercise the real pinned-ring staging code with all previous
        # copies pending, including beyond the normal in-flight depth.
        idx = self._probs_ring_idx
        self._stage_probs_to_gpu((float(len(staged)+1),))
        staged.append(self._probs_host_ring[idx])
        return object(), Pending(), None

    rgb = torch.zeros(1, 64, 32, 32, 3, dtype=torch.uint8)
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", plan):
        for _ in range(draws):
            pf._run_gpu_aug_from_tensors(rgb, rgb[..., 0], None, None, None)
    assert len(staged) == draws and pf._probs_ring_idx == draws % slots
    assert [buf[0].item() for buf in staged] == list(range(1, draws+1))


def test_rollout_causal_schedule_cannot_restore_overlays(tmp_path):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=4)
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", batch_size=1, rollout_chunks=4,
            long_window_prob=0., aug_kwargs=dict(occ_aug_prob=1., b1_longstride_prob=1.)) as adapter:
        for scale in (0., 1.):
            adapter.set_aug_scale(scale)
            adapter.set_aug_probs(occ_aug_prob=1., b1_longstride_prob=1., occluder_sweep_prob=1.)
            assert all(adapter.prefetcher.aug_kwargs.get(k, 0.) == 0. for k in g._BASE_TRITON)


@pytest.mark.parametrize("frames", [48, 64])
def test_rollout_two_resolution_rank_gate(frames):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g65_pr2i_g62_stage3_train_accel_sm103 import (
        _check_rollout_timing, _rollout_section,
    )
    binding = dict(student_ckpt=str(g.g65._S2_STUDENT), student_ckpt_sha256=g.g65._S2_STUDENT_SHA256)

    def evidence(samples):
        section = _rollout_section(binding, frames, samples=samples)
        for case in section["cases"].values():
            case.update(**binding, backend="nccl", world_size=2, graph_breaks=0, sync_max_abs=0., reducer_warnings=0)
            for row in case["ranks"]:
                causal = {str(i): dict(prefix_frames=i, annotation_changed=True,
                          max_abs=dict(rgb=0., targets=0., mask_logits=0., occ_logits=0., q4_loss=0., rgb_grad=0.))
                          for i in range(7, frames, 8)}
                row.update(static_graph=True, writer_static_graph=True, graph_breaks=0, reducer_warnings=0,
                    nan_count=0, sync_max_abs=0., teardown=g._TEARDOWN, loss_backend=g._LOSS_BACKEND,
                    shared_view_max_abs=0., teacher_chunks=frames//16, graph_replays=samples, teacher_replays=samples*(frames//16),
                    replay_fraction=1.,
                    causality=causal, export=dict(bitwise_max_abs=0., extra_tensors=0, future_frame_max_abs=0.,
                    build_vos_model_strict=True, eval_vos_streaming_strict=True, bitwise_state_tensors=1,
                    tensors=1, channels_last_bitwise=True))
        return section

    section = evidence(g.g65._MIN_ITERS)
    _check_rollout_timing(g._validate_rollout, section, frames, binding)
    with pytest.raises(RuntimeError, match="rollout"):
        g._validate_rollout(evidence(1), frames, binding)
    for case in section["cases"].values():
        ranks = case["ranks"]
        with patch.dict(case, ranks=ranks[:1]), pytest.raises(RuntimeError, match="rollout"):
            g._validate_rollout(section, frames, binding)
        with patch.dict(ranks[0]["metrics"][0], grad_norm=10001.), \
                patch.dict(ranks[1]["metrics"][0], grad_norm=10001.), pytest.raises(RuntimeError, match="rollout"):
            g._validate_rollout(section, frames, binding)
        row = ranks[1]
        for field in ("train_captures", "stem_calls", "prefix_calls", "shared_view_max_abs"):
            source = row if field == "shared_view_max_abs" else row["engines"]
            for missing in (True, False):
                with patch.dict(source), pytest.raises(RuntimeError, match="rollout"):
                    if missing:
                        del source[field]
                    else:
                        source[field] += 1
                    g._validate_replays(row, row["hw"], row["mbs"], binding, ddp=True, frames=frames)
        with patch.dict(row, shared_view_max_abs=False), pytest.raises(RuntimeError, match="rollout"):
            g._validate_replays(row, row["hw"], row["mbs"], binding, ddp=True, frames=frames)
        with patch.dict(row, shared_view_max_abs=False), pytest.raises(RuntimeError, match="DDP"):
            g._validate_ddp(case, binding, frames=frames, size=row["hw"])
        with patch.dict(ranks[1]["causality"]["15"]["max_abs"], q4_loss=1.), pytest.raises(RuntimeError):
            g._validate_rollout(section, frames, binding)


@pytest.mark.parametrize("chunks", [1, 3])
def test_rollout_veto_rejected(chunks):
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as bridge:
        row = dict.fromkeys(g.g65._FIELDS, torch.tensor(1.))
        row.update(grad_norm=torch.tensor(10001.), step_vetoed=torch.tensor(True))
        with pytest.raises(RuntimeError, match="vetoed"):
            g._step_metrics(bridge, row)
        row.update(step_vetoed=False, vetoed_steps=0)
        with pytest.raises(RuntimeError, match="norm"):
            g._step_metrics(bridge, row)
        row.update(grad_norm=torch.tensor(1.), vetoed_steps=1)
        with pytest.raises(RuntimeError, match="vetoed"):
            g._step_metrics(bridge, row)
        bridge.stats.update(rollout_chunks=chunks, vetoed_steps=1)
        with pytest.raises(RuntimeError, match="vetoed"):
            g._check_replays(bridge, {}, 1)

@gpu
def test_long_void_staging_nonblocking():
    device, _ = g.g65._gpu1()
    reads = g._ResolvedReads(None, None, 4)
    stream = torch.cuda.Stream(device=device)
    rows = []

    class Transfers(torch.utils._python_dispatch.TorchDispatchMode):
        copies = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.copy_.default and args[0].is_cuda and not args[1].is_cuda:
                assert args[1].is_pinned() and args[2] is True
                self.copies += 1
            return func(*args, **(kwargs or {}))

    with torch.cuda.stream(stream), Transfers() as trace:
        for i in range(10):
            slots = reads._reserve([i, (1 << 63) + i])
            idx = torch.from_numpy(slots).pin_memory().to(device, non_blocking=True)
            rows.append(reads._resolve(idx))
    stream.synchronize()
    assert trace.copies and torch.stack(rows).tolist() == [[i, i - (1 << 63)] for i in range(10)]


@pytest.mark.parametrize("module", [g.g65, g])
@pytest.mark.parametrize("command", ["--bench", "--ddp"])
def test_calibration_cli_and_loader_separation(module, command):
    expected = dict(absent_mask_kl_weight=.35, distractor_compete_weight=.15,
                    q4_occ_weight=1.5, q4_empty_max_logit_weight=.55,
                    q4_joint_empty_weight=.25, q4_occ_pos_weight=.85, q4_empty_topk_pixels=512)
    args = ["bench", command, "--rank", "0"]
    for name, value in expected.items():
        args.extend(["--g65-" + name.replace("_", "-"), str(value)])
    with patch.object(sys, "argv", args), patch.object(module, "files_sha256", return_value={}), \
            patch.object(module, "benchmark" if command == "--bench" else "_ddp",
                         return_value={"ranks": [{}]}) as run:
        module.main()
    assert expected.items() <= run.call_args.kwargs.items()
    if module is g:
        options = dict(run.call_args.kwargs, rollout_chunks=1)
        assert expected.items() <= g._bridge_options(options).items()
        assert not expected.keys() & options.keys()
        assert options["rollout_chunks"] == 1


def test_calibrated_stage3_view_excludes_void_and_vanished():
    batch = _batch()
    batch.target_masks_k[:, 7::8] = 0
    unknown = torch.zeros(2, 16, dtype=torch.bool)
    vanished = unknown.clone()
    unknown[0, 7] = vanished[1, 15] = True
    view = g.stage3_view(batch, unknown_void_frames=unknown, target_vanished=vanished)
    teacher = ProbeTeacher()
    with g.g65.install_g65_stage3_train_accel(
            teacher, tiny(), absent_mask_kl_weight=.5, unlabeled_kd_gate=True) as bridge:
        weight = torch.tensor(.5)
        bridge.absent_mask_kl_weight = weight
        weight.zero_()
        targets = [(torch.full_like(view.prompt, -6.), torch.full_like(view.prompt[..., 0, 0], -4.))] * 2
        with patch.object(bridge, "_targets", return_value=targets):
            out = view.forward(bridge)
        expected = ~(unknown | vanished)[:, 7::8, None]
        assert torch.equal(out.endpoints.mask_gate, expected.expand(-1, -1, 2))
        grad, = torch.autograd.grad(out.endpoints.mask_kl.sum(), out.mask_logits)
        assert not grad[unknown | vanished].any()
        assert grad[0, 15].any() and grad[1, 7].any()


@pytest.mark.parametrize("module,setting", [
    (module, name) for module in (g.g65, g)
    for name in ("absent_mask_kl_weight", "distractor_compete_weight", "q4_empty_topk_pixels", "warmup", "iters")
] + [(g, "use_fp8_staircase"), (g, "rollout_aug")])
def test_ddp_rejects_config_drift_before_teacher_load(module, setting):
    hashes = {"student_ckpt": "same"}
    options = dict(absent_mask_kl_weight=.25, distractor_compete_weight=.15, q4_empty_topk_pixels=512)

    expected = {**g.g65._CALIBRATION_DEFAULTS, **options}
    if module is g:
        options.update(use_fp8_staircase=True, rollout_chunks=4 if setting == "iters" else 1)

    def gather(local):
        if setting == "rollout_aug":
            if isinstance(local, bool):
                assert local is True
                return [local, False]
            return [local, local]
        sources, hard, calibration, rollout, execution = local
        assert sources == hashes and hard
        assert calibration == expected
        iters = 100 if module is g.g65 else (g.g65._MIN_ITERS if setting == "iters" else 4)
        warmup = 4 if rollout["rollout_chunks"] == 4 else 12
        assert execution == dict(warmup=warmup, iters=iters, use_fp8_staircase=module is g)
        peer_calibration, peer_execution = dict(calibration), dict(execution)
        if setting in calibration:
            peer_calibration[setting] = g.g65._CALIBRATION_DEFAULTS[setting]
        elif setting == "use_fp8_staircase":
            peer_execution[setting] = False
        else:
            peer_execution[setting] += 1
        return [local, (sources, hard, peer_calibration, rollout, peer_execution)]

    with patch.object(g.g65, "_gpu1", return_value=(torch.device("cpu"), "GB300")), \
            patch.object(module.socket, "gethostname", return_value=g.g65._HOSTS[0][0]), \
            patch.object(module.socket, "socket"), patch.object(module, "files_sha256", return_value=hashes), \
            patch.object(module.dist, "init_process_group"), patch.object(module.dist, "destroy_process_group"), \
            patch.object(g.g65, "_gather", side_effect=gather), \
            patch.object(g.g65.g62, "load_pr2i_frozen_soup_teacher") as load:
        error = "objective settings differ"
        if setting == "rollout_aug":
            options.update(rollout_aug=True, rollout_chunks=4)
            error = "DDP ranks disagree on rollout_aug"
        with pytest.raises(RuntimeError, match=error):
            args = (3, 100) if module is g.g65 else (hashes,)
            module._ddp(0, 29500, *args, hard_gt_only=True, **options)
        load.assert_not_called()


@pytest.mark.parametrize("chunks,warmup", [(3, 5), (4, 4)])
def test_ddp_rollout_replay_uses_shared_inputs(chunks, warmup):
    assert g._ddp_counts(dict(rollout_chunks=chunks)) == (warmup, g.g65._MIN_ITERS)
    x, p, y = g.g65.g62.procedural_batch(1, 64, 1)
    x, y = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y))
    view = g.Stage3View(x, p, y, distractor_mask=~y)
    fixed = view._replace(distractor_mask=view.distractor_mask.clone())
    bridge = SimpleNamespace(rollout_chunks=chunks, hard_gt_only=False, _training_plan=SimpleNamespace(inputs=fixed))
    assert g._shared_view_delta(bridge, view) == 0.
    fixed.distractor_mask[:, 16].logical_not_()
    with pytest.raises(RuntimeError, match="stale"):
        g._shared_view_delta(bridge, view)


def test_stage3_view_walnut_numeric_flags_and_distractors():
    batch = _batch()
    batch.distractor_mask = torch.ones_like(batch.target_masks, dtype=torch.float32)
    expected = g.stage3_view(batch).distractor_mask
    assert expected.any()
    for value in (math.nan, math.inf, -1., .5, 1.):
        batch.distractor_mask.fill_(value)
        assert torch.equal(g.stage3_view(batch).distractor_mask, expected & (value == 1.))
    for value in (.50000001, 1e100):
        batch.distractor_mask = torch.full_like(batch.target_masks, value, dtype=torch.float64)
        assert not g.stage3_view(batch).distractor_mask.any()
    for dtype, value in ((torch.int64, -1), (torch.int16, 1)):
        batch.distractor_mask = torch.full_like(batch.target_masks, value, dtype=dtype)
        assert torch.equal(g.stage3_view(batch).distractor_mask, expected & (value > 0))
    unknown = torch.tensor([[.25, .50, .75, math.nan, math.inf, -math.inf, -1., 0.]]).repeat(2, 2)
    vanished = torch.tensor([[.50000001, .75, -1e100, 0.]], dtype=torch.float64).repeat(2, 4)
    view = g.stage3_view(batch, unknown_void_frames=unknown, target_vanished=vanished)
    assert torch.equal(view.unknown_void_frames, ~unknown.float().isfinite() | (unknown.float() > .5))
    assert torch.equal(view.target_vanished, ~vanished.float().isfinite() | (vanished.float() > .5))
    assert not view.distractor_mask[view.unknown_void_frames | view.target_vanished].any()
    for bad in (torch.zeros((2, 16), dtype=torch.int16), unknown.to(torch.complex64)):
        with pytest.raises(ValueError, match="dtype"):
            g.stage3_view(batch, unknown_void_frames=bad)
        with pytest.raises(ValueError, match="dtype"):
            g.stage3_view(batch, target_vanished=bad)
    batch.distractor_mask = batch.distractor_mask.to(torch.complex64)
    with pytest.raises(ValueError, match="dtype"):
        g.stage3_view(batch)


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_stage3_view_inactive_object_padding_preserves_active_distractors(chunks):
    batch = _batch()
    for name in ("frames", "target_masks", "target_masks_k", "valid_frame_mask", "present_mask"):
        setattr(batch, name, torch.cat([getattr(batch, name)] * chunks, dim=1))
    y0 = batch.target_masks_k[:, :, :1].clone()
    batch.valid_objects = torch.tensor([[True, False], [True, False]])
    batch.prompt_masks_k[:, 1].zero_()
    band = torch.zeros((2, 16*chunks, 1, *y0.shape[-2:]), dtype=torch.bool)
    band[:, :, :, :, :32] = True
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny().eval(), rollout_chunks=chunks,
                                              distractor_compete_weight=.15) as bridge, torch.no_grad():
        batch.target_masks_k = torch.cat((y0, torch.zeros_like(y0)), 2)
        batch.distractor_mask = band.clone()
        ref_view = g.stage3_view(batch, rollout_chunks=chunks)
        ref_out = ref_view.forward(bridge)
        expected = ((ref_view.context_frame_mask & ref_view.label_valid_mask)[..., None, None, None]
                    & band & ~(y0 > .5))
        assert ref_view.distractor_mask.any() and torch.equal(ref_view.distractor_mask, expected)
        assert not ref_view.target_masks[:, :, 1].any()
        for bad_val in (-1., 1., math.nan):
            batch.target_masks_k = torch.cat((y0, torch.full_like(y0, bad_val)), 2)
            batch.distractor_mask = band.clone()
            view = g.stage3_view(batch, rollout_chunks=chunks)
            assert torch.equal(view.distractor_mask, expected)
            assert not view.target_masks[:, :, 1].any()
            out = view.forward(bridge)
            assert torch.equal(out.writer_aux_loss, ref_out.writer_aux_loss)
            assert torch.equal(out.hard_loss, ref_out.hard_loss)
            assert torch.equal(out.loss, ref_out.loss)


def test_rollout_replay_builder_checks_measured_teacher_deltas():
    before = dict(train_captures=1, train_replays=1, stem_calls=15, prefix_calls=18, rollout_chunks=9)
    stats = dict(train_captures=1, train_replays=3, stem_calls=25, prefix_calls=30, rollout_chunks=15,
                 stair_fallback=0)
    bridge = SimpleNamespace(stats=stats, rollout_chunks=3, hard_gt_only=False, _rollout_graph=True)
    assert g._check_replays(bridge, before, 2)["teacher_replays"] == 6
    for key in ("train_captures", "stem_calls", "prefix_calls"):
        with patch.dict(before, {key: before[key]-1}), pytest.raises(RuntimeError, match="teacher calls"):
            g._check_replays(bridge, before, 2)


@pytest.mark.parametrize("value", [1, "true", None])
def test_rollout_aug_requires_bool(value):
    for constructor in (g.G67Stage3AsyncPrefetchAugAdapter, g._GuardedPrefetcher):
        with pytest.raises(TypeError, match="rollout_aug must be bool"):
            constructor(None, "cpu", rollout_aug=value)
    with pytest.raises(TypeError, match="rollout_aug must be bool"):
        g._augment_cpu(None, None, None, rollout_aug=value)


@pytest.mark.parametrize("args", [("--pytest", "--cpu"), ("--validate",)])
def test_rollout_aug_rejects_non_training_cli(args, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["g67", *args, "--rollout-aug"])
    with pytest.raises(SystemExit) as exc:
        g.main()
    assert exc.value.code == 2
    assert "--rollout-aug requires --bench or --ddp" in capsys.readouterr().err


@pytest.mark.parametrize("chunks", [3, 4])
@pytest.mark.parametrize("backend", ["eager", " COMPILED ", True, False])
def test_rollout_aug_requires_triton_before_slots(chunks, backend):
    loader = SimpleNamespace(dataset=SimpleNamespace(t_len=16*chunks))
    with patch.object(g.data, "_HostSlot", side_effect=AssertionError("allocated host slot")):
        for ctor, options in ((g._GuardedPrefetcher, {}),
                              (g.G67Stage3AsyncPrefetchAugAdapter, dict(rollout_chunks=chunks))):
            if ctor is g.G67Stage3AsyncPrefetchAugAdapter and isinstance(backend, bool):
                continue  # The adapter supplies an explicit Triton default.
            with pytest.raises(ValueError, match="CUDA rollout_aug requires gpu_aug_backend='triton'"):
                key = "compile_gpu_aug" if isinstance(backend, bool) else "gpu_aug_backend"
                ctor(loader, "cuda", rollout_aug=True, **{key: backend}, **options)


@pytest.mark.parametrize("bad,error", [(True, TypeError), (g.np.bool_(True), TypeError),
                                       (torch.tensor(True), TypeError), (torch.tensor([1]), TypeError),
                                       (torch.tensor(1), TypeError), (0, ValueError),
                                       (g.np.timedelta64(750, "ns"), TypeError), (2**100, ValueError)])
def test_occ_min_frames_validation_before_allocation(bad, error):
    for ctor in (g._GuardedPrefetcher, g.G67Stage3AsyncPrefetchAugAdapter):
        for device in ("cpu", "cuda"):
            for options in (dict(occ_min_frames=bad), dict(aug_kwargs=dict(occ_min_frames=bad)),
                            dict(occ_min_frames=2, aug_kwargs=dict(occ_min_frames=bad))):
                with pytest.raises(error, match="occ_min_frames"):
                    ctor(None, device, **options)
    assert g._occ_min_frames(g.np.int64(3)) == 3


@pytest.mark.parametrize("backend", [dict(gpu_aug_backend="compiled"), dict(gpu_aug_backend=" COMPILED "),
                                     dict(compile_gpu_aug=True)])
def test_occ_min_frames_compiled_cuda_rejected_before_slots(backend):
    loader = SimpleNamespace(dataset=SimpleNamespace(t_len=16))
    for ctor in (g._GuardedPrefetcher, g.G67Stage3AsyncPrefetchAugAdapter):
        if ctor is g.G67Stage3AsyncPrefetchAugAdapter and "compile_gpu_aug" in backend:
            continue
        with pytest.raises(ValueError, match="compiled CUDA augmentation does not support occ_min_frames > 1"):
            ctor(loader, "cuda", occ_min_frames=4, **backend)


@pytest.mark.parametrize("compile_aug", [True, False])
@pytest.mark.parametrize("enabled", [False, True])
def test_adapter_preserves_explicit_triton_default(compile_aug, enabled):
    loader = SimpleNamespace(batch_size=1, dataset=SimpleNamespace(t_len=48, height=32, width=32))
    def factory(loader, device, **kwargs):
        assert kwargs["gpu_aug_backend"] == "triton"
        assert kwargs["compile_gpu_aug"] == compile_aug
        return SimpleNamespace(is_cuda=False, get_aug_probs=dict, get_long_window_config=dict)

    g.G67Stage3AsyncPrefetchAugAdapter(loader, "cuda", rollout_chunks=3, rollout_aug=enabled,
        compile_gpu_aug=compile_aug, occ_min_frames=4, _factory=factory)


def test_rollout_backend_resolution():
    loader = SimpleNamespace(dataset=SimpleNamespace(height=32))
    resolve = g._effective_gpu_backend
    assert resolve(loader, "cuda", {}, 1) == "eager"
    config = {}
    g._check_rollout_backend(True, 24, loader, "cuda", config, 1)
    assert config == dict(gpu_aug_backend="triton")
    assert resolve(loader, "cuda", dict(gpu_aug_backend=" TRITON ", compile_gpu_aug=True), 1) == "triton"
    assert resolve(loader, "cuda", dict(gpu_aug_backend="compiled"), 2) == "triton"
    assert resolve(loader, "cpu", dict(gpu_aug_backend="compiled"), 1) == "eager"
    loader.dataset.height = 256
    assert resolve(loader, "cuda", {}, 1) == "triton"
    assert resolve(loader, "cuda", dict(compile_gpu_aug=False), 1) == "eager"
    with pytest.raises(ValueError, match="Unsupported gpu_aug_backend"):
        resolve(loader, "cuda", dict(gpu_aug_backend="bad"), 2)


def test_rollout_direct_inherited_length_and_chronology(tmp_path):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=4)
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 1, shuffle=False)
    for key in ("temporal_reverse_prob", "anchor_swap_prob", "temporal_stride_prob", "tiny_zoom_prob"):
        for opts in ({key: .5}, dict(aug_kwargs={key: .5})):
            with pytest.raises(ValueError, match=key):
                g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, **opts)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, n_slots=3) as pf:
        assert pf._target_t_len is None and pf._effective_t_len() == 64
        assert pf.get_aug_probs()["temporal_reverse_prob"] == 0.
        for update in (pf.set_aug_probs, pf.set_chronology_probs):
            with pytest.raises(ValueError, match="temporal_reverse_prob"):
                update(temporal_reverse_prob=.5)
        with pytest.raises(ValueError, match="tiny_zoom_prob"):
            pf.set_aug_probs(None, None, .5)
        pf.set_batch_size(2)
        batch = pf.next_batch()
        assert batch.frames.shape[:2] == (2, 64)
        assert batch.dataset_ids.max() < 2**32


@pytest.mark.parametrize("t,enabled", [(16, False), (64, True), (64, False)])
def test_occ_min_frames_cuda_dispatch_with_inherited_length(t, enabled):
    import threading

    loader = SimpleNamespace(batch_size=1, dataset=SimpleNamespace(t_len=t, height=32, _unknown_void_local=None))

    def init(pf, *args, **kwargs):
        assert kwargs["aug_kwargs"]["occ_min_frames"] == 4
        pf._long_window_dataset = None
        pf._aug_rng_lock = threading.RLock()
        pf.multi_obj_k = 1
        pf.get_target_size = lambda: None

    def native(pf, rgb, masks):
        from second_opt.vos.vos_aug_triton import vos_aug_triton_forward
        return vos_aug_triton_forward(occ_max_frames=6)

    with patch.object(g.data.AsyncVOSBatchPrefetcher, "__init__", init), \
            patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", native), \
            patch.object(g.aug, "vos_aug_triton_forward", return_value=(None, None, None)) as run:
        opts = dict(occ_min_frames=4, target_t_len=16) if t == 16 else dict(aug_kwargs=dict(occ_min_frames=4))
        pf = g._GuardedPrefetcher(loader, "cuda", rollout_aug=enabled, **opts)
        pf._run_gpu_aug_from_tensors(torch.empty(1, t, 32, 32, 3))
        expected = dict(occ_min_frames=4) if t == 16 or enabled else {}
        run.assert_called_once_with(occ_max_frames=6, **expected)


@pytest.mark.parametrize("t", [48, 64])
def test_rollout_aug_cpu_default_chronology(t):
    rgb = torch.arange(t, dtype=torch.uint8).view(1, t, 1, 1, 1).expand(1, t, 16, 16, 3).contiguous()
    result, _ = g._augment_cpu(rgb, torch.ones(1, t, 16, 16), torch.ones(1, t, dtype=torch.bool),
                               rollout_aug=True, generator=torch.Generator().manual_seed(3),
                               hflip_prob=0., affine_prob=0., color_jitter_prob=0., dtype=torch.float32)
    assert (result[0][0, :, 0, 8, 8].diff() > 0).all()


@pytest.mark.parametrize("training,augment", [(True, False), (False, True)])
def test_rollout_multi_object_vanished_without_stats(training, augment):
    pf = object.__new__(g._GuardedPrefetcher)
    pf.training, pf.augment, pf.multi_obj_k = training, augment, 2
    pf._triton_aug_scratch = SimpleNamespace(stats_i=torch.full((2, 2, 48, 7), -1))
    masks = torch.zeros(2, 2, 48, 8, 1, dtype=torch.uint8)
    masks[:, 1, 7, 0] = 1
    masks[:, 0, 9, 0] = 128
    batch = SimpleNamespace(valid_objects=torch.tensor([[True, True], [True, False]]),
                            target_masks_k=torch.zeros(2, 48, 2, 8, 8))
    batch.target_masks_k[0, 9, 0, 0, 7] = 1
    with patch.object(g, "_base_visibility", None):
        pf._mark_vanished(batch, masks, 2, 48, 8, 8)
    assert batch.target_vanished.nonzero().tolist() == [[0, 7], [1, 9]]


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_rollout_aug_off_matches_native_policy(tmp_path, chunks):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=chunks)
    policy = {**g._AUG, **(g._BASE_TRITON if chunks > 1 else {})}
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, enforce_cleanroom=True, long_window_prob=0.)
    native = g.data.DistributedVOSLoader(ds, 1, seed=75, shuffle=False)
    with g.data.AsyncVOSBatchPrefetcher(native, "cpu", dtype=torch.bfloat16, target_t_len=16*chunks,
            load_distractors=True, n_slots=3, rgb_norm=g.g65.g62.RGB_NORM,
            aug_kwargs=dict(aug_clean_occ_pan=True), **policy) as pf:
        probs = pf.get_aug_probs()
        expected = pf.next_batch()
    options = dict(batch_size=1, seed=75, shuffle=False, long_window_prob=0., rollout_chunks=chunks, n_slots=3)
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **options) as implicit, \
            g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **options, rollout_aug=False) as explicit:
        for adapter in (implicit, explicit):
            assert adapter.rollout_aug is adapter.prefetcher._rollout_aug is False
            assert adapter.prefetcher.get_aug_probs() == probs
        if chunks > 1:
            explicit.set_aug_probs(**{k: 1. for k in g._BASE_TRITON if k != "temporal_reverse_prob"})
            for scale in (0., 1.):
                explicit.set_aug_scale(scale)
                assert all(explicit.get_aug_probs()[k] == 0. for k in g._BASE_TRITON)
            assert explicit.prefetcher.get_aug_probs() == probs
        a, b = implicit.prefetcher.next_batch(), explicit.prefetcher.next_batch()
        assert all(not hasattr(batch, "unknown_void_frames") for batch in (expected, a, b))
        for name in ("frames", "prompt_mask", "target_masks", "valid_frame_mask", "present_mask",
                     "ignore_pixel_mask", "distractor_mask", "dataset_ids"):
            ref = getattr(expected, name)
            for batch in (a, b):
                got = getattr(batch, name)
                assert (got is None if ref is None else torch.equal(got, ref)), name
        _assert_same_views(g.stage3_view(a, rollout_chunks=chunks), g.stage3_view(b, rollout_chunks=chunks))


@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_aug_policy_and_schedule(tmp_path, chunks):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=chunks)
    opts = dict(batch_size=1, rollout_chunks=chunks, rollout_aug=True, n_slots=3, long_window_prob=0.)
    locked = ("temporal_reverse_prob", "anchor_swap_prob", "temporal_stride_prob", "tiny_zoom_prob")
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts) as adapter:
        pf = adapter.prefetcher
        assert adapter.rollout_aug is pf._rollout_aug is pf._reads.rollout_aug is True
        base = adapter.get_aug_probs()
        assert dict(occ_aug_prob=.5, occluder_sweep_prob=.35, copy_paste_prob=.45, hard_distractor_prob=.35,
                    b1_longstride_prob=0., b1_occ_prob=.6, b1_dist_paste_prob=.65, camera_affine_prob=.55).items() <= base.items()
        assert dict(b1_paste_to_distractor=True, occ_aug_v2=True, occ_max_frames=4).items() <= pf.aug_kwargs.items()
        for key in locked:
            assert base[key] == 0.
            with pytest.raises(ValueError, match=key):
                adapter.set_aug_probs(**{key: .1})
        next(adapter)
        update = dict(occ_aug_prob=.9, hard_distractor_prob=.8, b1_longstride_prob=.2,
                      occluder_sweep_prob=.7, b1_mo_paste_prob=.3, copy_paste_prob=.1)
        adapter.set_aug_probs(**update)
        assert update.items() <= adapter.get_aug_probs().items()
        with patch.object(pf, "flush_gpu_queue", wraps=pf.flush_gpu_queue) as flush:
            adapter.set_aug_scale(0., flush=False)
            flush.assert_called_once_with(flush_host=True, rewind_to_consumed=True)
            assert not pf._gpu_ready_q
            assert all(v == 0. for k, v in adapter.get_aug_probs().items() if k.endswith("_prob"))
        adapter.set_aug_scale(1.)
        assert adapter.get_aug_probs() == base
    overrides = dict(b1_longstride_prob=.2, b1_occ_prob=.8, b1_dist_paste_prob=.7, b1_mo_paste_prob=.9,
                     hard_distractor_prob=0., occ_aug_prob=.1, occluder_sweep_prob=.6, occ_min_frames=2,
                     occ_max_frames=6, occ_aug_v2=False, b1_paste_to_distractor=False)
    for settings in (overrides, dict(aug_kwargs=overrides)):
        with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts, **settings) as adapter:
            assert overrides.items() <= adapter.prefetcher.aug_kwargs.items()
    for key in locked:
        with pytest.raises(ValueError, match=key):
            g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts, aug_kwargs={key: .1})
    for bad in (True, 1.5, "2"):
        with pytest.raises(TypeError, match="occ_min_frames"):
            g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts, occ_min_frames=bad)
    for bad in (0, -2):
        with pytest.raises(ValueError, match="occ_min_frames"):
            g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts, occ_min_frames=bad)
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", **opts, occ_min_frames=None) as adapter:
        assert "occ_min_frames" not in adapter.prefetcher.aug_kwargs


@pytest.mark.parametrize("t,seed", [(48, 3), (64, 2)])
def test_rollout_aug_cpu_occlusion_distractor_and_crop(t, seed):
    rgb = torch.randint(256, (1, t, 32, 32, 3), dtype=torch.uint8, generator=torch.Generator().manual_seed(75))
    masks = torch.zeros(1, t, 32, 32)
    masks[:, :, 8:24, 8:24] = 1
    valid = torch.ones(1, t, dtype=torch.bool)

    def draw(**settings):
        options = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., temporal_reverse_prob=0.,
                       b1_paste_to_distractor=True, return_distractor=True)
        options.update(settings)
        return g._augment_cpu(rgb, masks, valid, rollout_aug=True, generator=torch.Generator().manual_seed(seed),
                              **options)

    base, _ = draw()
    # Force a run spanning every propagation frame, including chunk boundaries.
    occ, lost = draw(occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=t-1, occ_max_frames=t-1)
    assert not lost.any() and not occ[1][:, 1:].any()
    twin, lost = draw(hard_distractor_prob=1.)
    assert not lost.any()
    for result in (occ, twin):
        assert torch.equal(result[1][:, 0], base[1][:, 0])
        for start in range(0, t, 16):
            part = slice(start+1, start+16)
            assert not torch.equal(result[0][:, part], base[0][:, part])
            assert not torch.equal(result[1][:, part], base[1][:, part])
            assert twin[4][:, part].any()
    masks[:, 7::16] = 0
    masks[:, 7::16, :2, :2] = 1
    _, lost = draw(affine_prob=1., scale_range=(2., 2.), max_rotation_deg=0.)
    assert lost.nonzero().tolist() == [[0, i] for i in range(7, t, 16)]


@pytest.mark.parametrize("t,seed,start", [(48, 7, 30), (64, 10, 19)])
def test_rollout_cpu_singleton_self_cutaway(tmp_path, t, seed, start):
    path = g._fixture(tmp_path, 32, 4, rollout_chunks=t//16)
    root = tmp_path / "shard_0000"
    rgb = torch.from_numpy(g.np.fromfile(root / "rgb.bin", dtype=g.np.uint8).reshape(4, t, 32, 32, 3))
    masks = torch.zeros(4, t, 32, 32)
    masks[:, :, 8:24, 8:24] = 1
    g.data.pack_bitmasks(masks.numpy()).tofile(root / "masks.bin")
    valid = torch.ones(1, t, dtype=torch.bool)
    cut = torch.zeros_like(valid)
    cut[:, start:start+4] = True
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=1.,
                occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    result, lost = g._augment_cpu(rgb[:1], masks[:1], valid, rollout_aug=True,
                                  generator=torch.Generator().manual_seed(seed), **opts)
    assert torch.equal(~result[1].bool().flatten(2).any(-1), cut)
    assert torch.equal(result[2], ~cut) and valid.all() and not lost.any()
    photo = dict(opts, color_jitter_prob=1., frame_photo_drift_prob=1., frame_blur_prob=1.)
    gen = torch.Generator().manual_seed(seed)
    result, lost = g._augment_cpu(rgb[:1], masks[:1], valid, rollout_aug=True, generator=gen, **photo)
    reference = torch.Generator().manual_seed(seed)
    native = g.data.gpu_vos_augment(rgb[:1], masks[:1], valid, temporal_reverse_prob=0.,
                                    generator=reference, **photo)
    assert torch.equal(result[0], native[0]) and torch.equal(gen.get_state(), reference.get_state())
    assert torch.equal(result[2], ~cut) and not lost.any()
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 1, shuffle=False)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, n_slots=3, aug_kwargs=opts) as pf:
        pf._aug_rng.manual_seed(seed)
        batch = pf.next_batch()
    assert torch.equal(batch.unknown_void_frames, cut)
    assert torch.equal(batch.valid_frame_mask, ~cut) and not batch.target_vanished.any()


@pytest.mark.parametrize("b,seed,start,settings", [
    (1, 1, 14, dict(hard_distractor_prob=1.)),
    (2, 7, 13, dict(copy_paste_prob=1.)),
    (1, 113, 37, dict(hard_distractor_prob=.35, occ_aug_prob=.5)),
    (1, 3, 13, {}), (2, 3, 21, {}),  # feathered, flipped donor boxes
    (1, 3, 13, dict(occ_aug_v2=False)),
    (1, 4, 5, {}),  # rolled foreground in same-background box
    (1, 5, None, dict(zoom_out_mean_pad=False)),  # reflection-padded M2 pan
])
def test_rollout_cpu_combined_paste_and_donor_box(b, seed, start, settings):
    rgb = torch.randint(256, (1, 48, 32, 32, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(75)).repeat(b, 1, 1, 1, 1)
    masks = torch.zeros(b, 48, 32, 32)
    region = slice(3, 11) if seed == 5 else slice(8, 24)
    masks[:, :, region, region] = 1
    valid = torch.ones(b, 48, dtype=torch.bool)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=1., frame_photo_drift_prob=1.,
                frame_blur_prob=1., occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    opts.update(settings)
    gen = torch.Generator().manual_seed(seed)
    result, lost = g._augment_cpu(rgb, masks, valid, rollout_aug=True, generator=gen, **opts)
    reference = torch.Generator().manual_seed(seed)
    native = g.data.gpu_vos_augment(rgb, masks, valid, temporal_reverse_prob=0., generator=reference, **opts)
    assert torch.equal(gen.get_state(), reference.get_state()) and torch.equal(result[0], native[0])
    expected = torch.zeros_like(valid)
    if start is not None:
        expected[0, start:start+4] = True
    if (b, seed) == (2, 3):
        expected[1, 3:7] = True  # The second row pans reflected foreground into background.
    if settings.get("copy_paste_prob"):
        expected[:] = True  # both siblings paste, including the guarded prompt halo
    empty = ~result[1][0].flatten(1).any(-1)
    assert empty.sum() == 4
    if seed == 5:
        assert empty.nonzero().flatten().tolist() == [40, 41, 42, 43]
    assert torch.equal(result[2], ~expected) and not lost.any()


@pytest.mark.parametrize("t,seed,start", [(24, 16, 20), (48, 0, 14)])
def test_rollout_direct_absent_recipient_same_recording(tmp_path, t, seed, start):
    path = g._fixture(tmp_path, 32, 4, rollout_chunks=3)
    root = tmp_path / "shard_0000"
    meta = json.loads(path.read_text())
    clips = meta["shards"][0]["clips"]
    clips[1], clips[2] = clips[2], clips[1]
    path.write_text(json.dumps(meta))
    rgb = g.np.fromfile(root / "rgb.bin", dtype=g.np.uint8).reshape(4, 48, 32, 32, 3)
    rgb[[1, 2]] = rgb[[2, 1]]
    rgb.tofile(root / "rgb.bin")
    masks = g.np.zeros((4, 48, 32, 32), dtype=g.np.uint8)
    masks[:, :, 8:24, 8:24] = 1
    masks[0, 1:] = 0
    g.data.pack_bitmasks(masks).tofile(root / "masks.bin")
    masks.any(axis=(2, 3)).astype(g.np.uint8).tofile(root / "present.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 2, shuffle=False)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=1.,
                occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, target_t_len=t, n_slots=3,
                              fadvise_lookahead=0, aug_kwargs=opts) as pf:
        pf._aug_rng.manual_seed(seed)
        batch = pf.next_batch()
    cut = torch.zeros(t, dtype=torch.bool)
    cut[start:start+4] = True
    assert batch.dataset_ids.max() < 2**32 and not batch.target_masks[0, 1:].any()
    assert torch.equal(batch.unknown_void_frames[0], cut)
    assert torch.equal(batch.valid_frame_mask[0], ~cut)
    assert not (batch.present_mask | batch.target_vanished)[batch.unknown_void_frames].any()


@pytest.mark.parametrize("b,seed,start", [(1, 0, 4), (1, 1, 18), (2, 5, 41)])
def test_rollout_cpu_m1_partial_and_full(b, seed, start):
    masks = torch.zeros(b, 48, 32, 32)
    masks[:, :, 10:22, 10:22] = 1
    rgb = (255 * masks[..., None]).byte().repeat(1, 1, 1, 1, 3)
    valid = torch.ones(b, 48, dtype=torch.bool)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=1.,
                occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    result, lost = g._augment_cpu(rgb, masks, valid, rollout_aug=True,
                                  generator=torch.Generator().manual_seed(seed), **opts)
    assert (~result[2][0]).nonzero().flatten().tolist() == list(range(start, start + 4))
    assert (~result[1][0].flatten(1).any(-1)).nonzero().flatten().tolist() == [start + 1, start + 2]
    assert not lost.any()


@pytest.mark.parametrize("match_zero", [True, False])
def test_rollout_cpu_m1_effective_donor_time(match_zero):
    masks = torch.zeros(2, 48, 32, 32)
    masks[:, :, 10:22, 10:22] = 1
    masks[1, 41:45] = 0
    rgb = torch.zeros(2, 48, 32, 32, 3, dtype=torch.uint8)
    rgb[1, 0 if not match_zero else slice(1, None)] = 127
    result, _ = g._augment_cpu(rgb, masks, torch.ones(2, 48, dtype=torch.bool), rollout_aug=True,
        generator=torch.Generator().manual_seed(5), hflip_prob=0., affine_prob=0., color_jitter_prob=0.,
        occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    assert (~result[2][0, 41:45] == match_zero).all()


@pytest.mark.parametrize("b,start", [(1, 5), (2, 1)])
@pytest.mark.parametrize("size", [32, 96])
def test_rollout_cpu_rolled_background_coverage(b, start, size):
    masks = torch.zeros(b, 48, size, size)
    masks[:, :, size//2-4:size//2+4, size//2-4:size//2+4] = 1
    rgb = (255 * masks[..., None]).byte().repeat(1, 1, 1, 1, 3)
    result, _ = g._augment_cpu(rgb, masks, torch.ones(b, 48, dtype=torch.bool), rollout_aug=True,
        generator=torch.Generator().manual_seed(4), hflip_prob=0., affine_prob=0., color_jitter_prob=0.,
        occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    run = slice(start, start + 4)
    assert not result[1][0, run].any()
    assert ((result[0][0, run] > 0).flatten(1).any(-1) == (size == 32)).all()
    assert (result[2][0, run] == (size == 96)).all()


def test_rollout_cpu_unchanged_rotated_donor(tmp_path):
    path = g._fixture(tmp_path, 32, 4, rollout_chunks=3)
    root = tmp_path / "shard_0000"
    rgb = g.np.fromfile(root / "rgb.bin", dtype=g.np.uint8).reshape(4, 48, 32, 32, 3)
    rgb[1] = rgb[0, :, ::-1, ::-1]
    rgb.tofile(root / "rgb.bin")
    masks = g.np.zeros((4, 48, 32, 32), dtype=g.np.uint8)
    masks[:, :, 12:20, 12:20] = 1
    g.data.pack_bitmasks(masks).tofile(root / "masks.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 2, shuffle=False)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=1.,
                occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, aug_kwargs=opts, n_slots=2) as pf:
        pf._aug_rng.manual_seed(3)
        batch = pf.next_batch()
    assert batch.unknown_void_frames[0].nonzero().flatten().tolist() == [21, 22, 23, 24]
    assert not batch.target_masks[0, 21:25].any()


@pytest.mark.parametrize("mode", ["copy", "distinct", "sweep"])
def test_rollout_cpu_same_recording_different_rgb(tmp_path, mode):
    path = g._fixture(tmp_path, 32, 4, rollout_chunks=3)
    _swap_fixture_rows(path, 2, 32, 48)
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 2, shuffle=False)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=0.)
    if mode == "copy":
        opts.update(copy_paste_prob=1.)
    elif mode == "distinct":
        opts.update(b1_longstride_prob=1., b1_dist_paste_prob=1., b1_occ_prob=0.)
    else:
        opts.update(occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, aug_kwargs=opts, n_slots=2,
                              fadvise_lookahead=0) as pf:
        pf._aug_rng.manual_seed(5 if mode == "sweep" else 0)
        batch = pf.next_batch()
    void = batch.unknown_void_frames
    if mode == "copy":
        assert void[0, 0] and void[:, 1:].all()
    elif mode == "distinct":
        assert void[0, 1:].any() and not void[0, 0]
    else:
        assert void[0, 42:44].all()
    assert not batch.valid_frame_mask[void].any()


def test_rollout_cpu_odd_batch_wraparound():
    rgb = torch.zeros(3, 48, 32, 32, 3, dtype=torch.uint8)
    rgb[1] = 127
    masks = torch.zeros(3, 48, 32, 32)
    masks[:, :, 10:22, 10:22] = 1
    result, _ = g._augment_cpu(rgb, masks, torch.ones(3, 48, dtype=torch.bool), rollout_aug=True,
        generator=torch.Generator().manual_seed(0), hflip_prob=0., affine_prob=0., color_jitter_prob=0.,
        copy_paste_prob=1.)
    assert result[2][:2].all() and not result[2][2, 1:].any()


def test_rollout_cpu_reciprocal_cutaway(tmp_path):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=3)
    _swap_fixture_rows(path, 4, 32, 48)
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", batch_size=2, rollout_chunks=3,
            rollout_aug=True, shuffle=False, long_window_prob=0., n_slots=2, lookahead=0) as adapter:
        adapter.prefetcher._aug_rng.manual_seed(6)
        batch = adapter.prefetcher.next_batch()
    assert batch.unknown_void_frames[0].nonzero().flatten().tolist() == [7, 8, 9, 10]
    assert not batch.valid_frame_mask[0, 7:11].any()
    assert all(not gate[0].any() for gate in _endpoint_gates(g.stage3_view(batch, rollout_chunks=3)))


def test_stacked_gpu_stage_owns_metadata_until_discard():
    pf = object.__new__(g._GuardedPrefetcher)
    reads = pf._reads = g._ResolvedReads(None, None, 2, rollout_aug=True)
    pf._slots = [SimpleNamespace(metadata_rows=reads._reserve([1 << i], [20 + i]),
                                 loader_state_after={"index": i}) for i in (7, 8)]
    indices = torch.tensor([int(slot.metadata_rows[0]) for slot in pf._slots])
    with reads.draw(staged=True):
        for i in range(2):
            pf._retain_slot(i)
        # PR-2K keeps only the last host slot's state on the H2D stage.
        state = pf._slots[-1].loader_state_after
    for j in range(100):
        slot = pf._slots[j % 2]
        slot.metadata_rows = reads._reserve([1 << (j % 64)], [j])
        slot.loader_state_after = {}
    void, rec = reads._resolve(indices, with_rec=True)
    assert void.tolist() == [128, 256] and rec.tolist() == [27, 28]
    assert dict(state) == {"index": 8} and len(reads.owners) == 4
    del state
    gc.collect()
    assert len(reads.owners) == 2


def test_rollout_committed_metadata_survives_flush(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time

    path = g._fixture(tmp_path, 32, 8, rollout_chunks=3)
    meta = json.loads(path.read_text())
    for i, row in enumerate(meta["shards"][0]["clips"]):
        row["unknown_void_frames"] = [row["frame_indices"][8 if i else 7]]
    path.write_text(json.dumps(meta))
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 1, shuffle=False)
    entered, resume = threading.Event(), threading.Event()
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, n_slots=2, gpu_queue_depth=1,
                              fadvise_lookahead=0, augment=False) as pf, ThreadPoolExecutor(1) as pool:
        resolve = pf._reads._resolve

        def pause(indices, **kwargs):
            entered.set()
            assert resume.wait(20)
            return resolve(indices, **kwargs)

        def filled():
            deadline = time.monotonic() + 10
            while pf._ready_q.qsize() < 2:
                assert time.monotonic() < deadline
                time.sleep(.005)

        with patch.object(pf._reads, "_resolve", pause):
            pending = pool.submit(pf.next_batch)
            try:
                assert entered.wait(10)
                filled()
                for _ in range(2):
                    pf.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)
                    filled()
            finally:
                resume.set()
            batch = pending.result(timeout=10)
    assert batch.unknown_void_frames.nonzero().tolist() == [[0, 7]]
    assert all(not gate.any() for gate in _endpoint_gates(g.stage3_view(batch, rollout_chunks=3)))


def test_rollout_cpu_clear_void_without_metadata():
    pf = object.__new__(g._GuardedPrefetcher)
    pf.is_cuda = pf._has_void_metadata = False
    pf._rollout_aug = True
    void = torch.zeros(1, 24, dtype=torch.bool)
    void[0, 7] = True
    batch = SimpleNamespace(frames=torch.empty(1, 24, 3, 8, 8), rollout_mo_void=void,
                            valid_frame_mask=torch.ones_like(void), present_mask=torch.ones_like(void),
                            target_vanished=torch.ones_like(void), distractor_mask=torch.ones(1, 24, 1, 8, 8))
    with patch.object(g, "_cpu_batch", return_value=batch):
        assert pf.next_batch() is batch
    assert torch.equal(batch.unknown_void_frames, void)
    for mask in (batch.valid_frame_mask, batch.present_mask, batch.target_vanished, batch.distractor_mask):
        assert mask[~void].all() and not mask[void].any()


@pytest.mark.parametrize("source", ["sibling", "next_window", "unrelated"])
def test_rollout_cpu_cutaway_and_full_ignore(tmp_path, source):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=3)
    root = tmp_path / "shard_0000"
    # Stack two native slots. Change the second draw to another window or recording.
    i = {"sibling": 1, "next_window": 2, "unrelated": 4}[source]
    meta = json.loads(path.read_text())
    clips = meta["shards"][0]["clips"]
    clips[1], clips[i] = clips[i], clips[1]
    path.write_text(json.dumps(meta))
    rgb = g.np.fromfile(root / "rgb.bin", dtype=g.np.uint8).reshape(8, 48, 32, 32, 3)
    rgb[[1, i]] = rgb[[i, 1]]
    rgb.tofile(root / "rgb.bin")
    ignore = g.np.zeros((2, 48, 32, 4), dtype=g.np.uint8)
    ignore[1, 15] = 255
    ignore.tofile(root / "ignore_masks.bin")
    g.np.array([1] + [0]*7, dtype=g.np.int32).tofile(root / "ignore_idx.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 1, shuffle=False)
    opts = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., occ_aug_prob=1.,
                occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, target_batch_size=2,
                              fadvise_lookahead=0, aug_kwargs=opts) as pf:
        pf._aug_rng.manual_seed(0)
        with patch.object(g.data, "gpu_vos_augment", wraps=g.data.gpu_vos_augment) as run:
            batch = pf.next_batch()
        assert not run.call_args_list[0].args[2][0, 15]
    assert not batch.target_masks[0, 14:18].any()
    expected = torch.zeros(2, 48, dtype=torch.bool)
    expected[0, 15] = True
    if source != "unrelated":
        expected[0, 14:18] = True
        expected[1, 28:32] = True  # other row draws M1, including partial coverage
    assert torch.equal(batch.unknown_void_frames, expected)
    assert batch.ignore_pixel_mask[0, 15].all()
    assert not (batch.valid_frame_mask | batch.present_mask | batch.target_vanished)[expected].any()
    assert batch.valid_frame_mask[0, 14].item() == (source == "unrelated")


def _rollout_void_fixture(root, chunks):
    path = g._fixture(root, 64, 8, rollout_chunks=chunks)
    meta = json.loads(path.read_text())
    positions = [*range(4, 16*chunks, 16), 16*chunks-1]
    for row in meta["shards"][0]["clips"]:
        row["unknown_void_frames"] = [row["frame_indices"][i] for i in positions]
    path.write_text(json.dumps(meta))
    return path, positions


@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_aug_cpu_void_before_planning(tmp_path, chunks):
    path, positions = _rollout_void_fixture(tmp_path, chunks)
    expected = torch.zeros(2, 16*chunks, dtype=torch.bool)
    expected[:, positions] = True
    with g.build_g67_stage3_prefetch_aug_loader(path, "cpu", batch_size=1, target_batch_size=2, n_slots=3,
            rollout_chunks=chunks, rollout_aug=True, long_window_prob=0., hard_distractor_prob=1.,
            occ_aug_prob=0., load_siblings=True) as adapter:
        with patch.object(g.data, "gpu_vos_augment", wraps=g.data.gpu_vos_augment) as run:
            batch = adapter.prefetcher.next_batch()
        assert torch.equal(run.call_args_list[0].args[2], ~expected)
        assert torch.equal(batch.unknown_void_frames, expected)
        assert not (batch.valid_frame_mask | batch.present_mask | batch.target_vanished)[expected].any()
        assert not batch.distractor_mask[expected].any()
        view = g.stage3_view(batch, rollout_chunks=chunks)
        assert view.context_frame_mask.all() and not view.supervise_frame_mask[expected].any()
        assert not view.distractor_mask[expected].any() and view.distractor_mask[~expected].any()


def test_rollout_aug_min_frames_binding_is_private():
    def native_draw():
        from second_opt.vos.vos_aug_triton import vos_aug_triton_forward
        return vos_aug_triton_forward(occ_max_frames=5)

    with patch.object(g.aug, "vos_aug_triton_forward", side_effect=lambda **kwargs: kwargs):
        draw = g._with_occ_min_frames(native_draw, 3)
        assert draw() == dict(occ_min_frames=3, occ_max_frames=5)
        assert native_draw() == dict(occ_max_frames=5)


@pytest.mark.parametrize("t,enabled", [(16, True), (24, True), (32, False), (48, False), (48, True), (64, True)])
def test_rollout_aug_host_void_cleared_after_native_reads(t, enabled):
    np = g.np

    def native(*args):
        # Every reader deliberately overwrites any pre-cleared values.
        args[-1][:] = 1

    class Loader:
        _shared_quota_pool = None
        dataset = SimpleNamespace(_unknown_void_local=[{3}, {10}], load_siblings=True,
                                  _sib_offsets=np.array([0, 1]), _sib_indices=np.array([1]),
                                  read_clip_into=native, read_multi_object_strided_into=native)

        def fill_host_buffers(self, indices, rgb, masks, valid, *args, long_window_sampler):
            self.dataset.read_clip_into(0, None, None, valid[0])
            self.dataset.read_multi_object_strided_into(0, 2*np.arange(t), 2, None, None, valid[1])
            entry = SimpleNamespace(unknown_void_local={t + 7})
            long_window_sampler.read_entry_window_into(entry, t + np.arange(t), None, None, valid[2])

    loader = Loader()
    sampler = SimpleNamespace(source_dataset=loader.dataset, read_entry_window_into=native)
    reads = g._ResolvedReads(loader, g._ReadAhead(0), 3, rollout_aug=enabled)
    valid = np.zeros((3, t), dtype=np.uint8)
    ids = np.zeros(3, dtype=np.int64)
    reads.fill([0, 0, 0], np.empty((3, t)), None, valid, None, None, None, ids, long_window_sampler=sampler)
    assert np.argwhere(valid == 0).tolist() == ([[0, 3], [1, 5], [2, 7]] if enabled and t > 16 else [])
    bits = torch.from_numpy(ids >> 32)
    assert (reads._resolve(bits) if t > 32 or (enabled and t > 16) else bits).tolist() == [1 << 3, 1 << 5, 1 << 7]


@pytest.mark.parametrize("void_prompt", [True, False])
def test_rollout_aug_bad_donor_prompt_kills_only_pasted_slot(void_prompt):
    pf = object.__new__(g._GuardedPrefetcher)
    pf._triton_aug_scratch = None
    valid = torch.ones(2, 48, dtype=torch.bool)
    void = torch.zeros_like(valid)
    if void_prompt:
        void[1, 0] = True
    else:
        valid[1, 0] = False
    valid[1, 9] = False
    original = torch.tensor([[True, False, True], [True, True, True]])
    batch = SimpleNamespace(valid_objects=torch.ones_like(original), valid_frame_mask=valid, present_mask=valid,
                            prompt_masks_k=torch.ones(2, 3, 4, 4), target_masks_k=torch.ones(2, 48, 3, 4, 4),
                            present_masks_k=torch.ones(2, 48, 3, dtype=torch.bool))
    batch.target_masks = batch.target_masks_k[:, :, :1]
    batch.prompt_mask = batch.prompt_masks_k[:, :1]
    assert batch.target_masks.data_ptr() == batch.target_masks_k.data_ptr()
    assert batch.prompt_mask.data_ptr() == batch.prompt_masks_k.data_ptr()
    surviving, _, extra = pf._mask_pasted_frames(batch, valid, original, void, None)
    assert batch.target_masks.data_ptr() == batch.target_masks_k.data_ptr()
    assert batch.prompt_mask.data_ptr() == batch.prompt_masks_k.data_ptr()
    assert not surviving.any() and torch.equal(extra, void)
    assert torch.equal(batch.valid_objects, original) and batch.valid_frame_mask[0].all()
    assert torch.equal(batch.prompt_masks_k.bool(), original[..., None, None].expand_as(batch.prompt_masks_k))
    assert torch.equal(batch.target_masks_k.bool(), original[:, None, :, None, None].expand_as(batch.target_masks_k))
    assert torch.equal(batch.present_masks_k, original[:, None].expand_as(batch.present_masks_k))


@pytest.mark.parametrize("metadata", [False, True])
def test_rollout_aug_first_enable_donor_time_map_and_inactive_slots(metadata):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    pf = object.__new__(g._GuardedPrefetcher)
    pf.is_cuda = pf._rollout_aug = True
    pf._slot_t_len = 64
    pf._has_void_metadata = metadata
    pf._reads = g._ResolvedReads(None, None, 4, rollout_aug=True)
    pf._aug_rng_lock = threading.RLock()
    pf._copy_stream = SimpleNamespace(record_event=lambda: None)
    pf.get_target_size = lambda: 32
    pf.multi_obj_k = 2
    pf.training = pf.augment = False
    # Emulate a larger scratch allocation with a nonidentity donor time map.
    source = torch.arange(64).repeat(4, 1)
    source[1] = source[1].roll(1)
    vt = torch.ones_like(source)
    vt[1, 12] = 3  # Fully ignored in output time, independent of the source roll.
    flags = torch.zeros_like(source)
    flags[0, 14:16] = g.aug.FLAG_ZERO_MASKS
    sb = torch.arange(4)[:, None].expand_as(source).clone()
    sb[0, 14] = 1  # Cross-clip cutaway. Frame 15 stays on the same clip.
    pf._triton_aug_scratch = SimpleNamespace(t_src=source.flatten(), valid_tmp=vt, flags=flags, src_b=sb)
    pf._aug_lock = threading.RLock()
    pf.aug_kwargs, pf._ever_enabled_augs = {}, set()
    adapter = object.__new__(g.G67Stage3AsyncPrefetchAugAdapter)
    adapter.prefetcher, adapter.closed = pf, False
    adapter.rollout_chunks, adapter.rollout_aug = 4, True
    adapter.get_aug_probs = lambda: dict(pf.aug_kwargs)
    valid = torch.ones(2, 64, dtype=torch.bool)
    valid[0, 9] = valid[1, 37] = False
    original = valid.clone()
    objects = torch.tensor([[True, False], [True, True]])
    void = torch.zeros_like(valid)
    ids = torch.tensor([3, 5])
    if metadata:
        void[0, 63] = void[1, 20] = True
        ids |= torch.from_numpy(pf._reads._reserve([1 << 63, 1 << 20])) << 32

    def plan(self, rgb, masks, valid_in, *args, **kwargs):
        # Enable after the wrapper enters super(), before the native snapshot.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(adapter.set_aug_probs, b1_mo_paste_prob=1., flush=False).result(timeout=5)
        assert self.aug_kwargs["b1_mo_paste_prob"] == 1.
        assert torch.equal(valid_in, original & ~void)
        return SimpleNamespace(frames=rgb, dataset_ids=ids, valid_objects=torch.ones_like(objects),
                               valid_frame_mask=valid_in, present_mask=valid_in,
                               present_masks_k=valid_in[..., None].expand(-1, -1, 2)), None, None

    pf._mark_vanished = lambda batch, *args: setattr(batch, "target_vanished", torch.ones_like(valid))
    rgb = torch.empty(2, 64, 32, 32, 3, dtype=torch.uint8)
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", plan), \
            patch.object(pf._reads, "_resolve", wraps=pf._reads._resolve) as resolve:
        batch, _, _ = pf._run_gpu_aug_from_tensors(rgb, None, valid, None, None, None, ids, obj_valid_g=objects)
        assert resolve.call_count == int(metadata)
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "next_batch", return_value=batch):
        batch = pf.next_batch()
    expected = void.clone()
    expected[0, [12, 14, 38]] = True
    expected[0, 21] = metadata
    assert torch.equal(valid, original) and batch.dataset_ids.tolist() == [3, 5]
    assert torch.equal(batch.unknown_void_frames, expected)
    assert torch.equal(batch.valid_frame_mask, original & ~expected)
    assert torch.equal(batch.present_mask, batch.valid_frame_mask)
    assert torch.equal(batch.present_masks_k, batch.valid_frame_mask[..., None].expand(-1, -1, 2))
    assert torch.equal(batch.target_vanished, ~expected)


def _endpoint_gates(view):
    truth = view.target_masks[:, :16]
    mask = torch.zeros_like(truth, dtype=torch.float32)
    occ = mask[..., 0, 0]
    kd = g.g65._endpoint_kd(mask, occ, torch.full_like(mask[:, 7::8], 8.), torch.full_like(occ[:, 7::8], 8.),
                            truth, valid_objects=view.valid_objects, label_valid_mask=view.label_valid_mask[:, :16],
                            supervise_frame_mask=view.supervise_frame_mask[:, :16],
                            unknown_void_frames=view.unknown_void_frames[:, :16],
                            target_vanished=view.target_vanished[:, :16], unlabeled_kd_gate=True)
    return kd.mask_gate[:, 0], kd.occ_gate[:, 0]


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("chunks,enabled", [(1, False), (1, True), (3, False), (3, True), (4, False)])
@pytest.mark.parametrize("training,augment", [(True, False), (True, True), (False, True)])
def test_rollout_identity_unlabeled_visible_kd(k, chunks, enabled, training, augment):
    batch = _batch()
    for name in ("frames", "valid_frame_mask", "present_mask", "target_masks", "target_masks_k"):
        x = getattr(batch, name)
        setattr(batch, name, torch.cat([x] * chunks, 1))
    batch.present_mask[:, 7] = False
    batch.valid_frame_mask[:, 7] = False
    batch.present_masks_k = batch.valid_frame_mask[..., None].expand(-1, -1, k)
    if k == 1:
        batch.prompt_masks_k = batch.target_masks_k = batch.valid_objects = None
    y = batch.target_masks_k if k == 2 else batch.target_masks
    assert y[:, 7].bool().flatten(2).any(-1).all()
    packed = torch.from_numpy(g.data.pack_bitmasks(y.transpose(1, 2).numpy()))
    pf = object.__new__(g._GuardedPrefetcher)
    pf.training, pf.augment, pf.multi_obj_k = training, augment, k
    pf._triton_aug_scratch = None
    pf._rollout_aug = enabled
    pf._mark_vanished(batch, packed, 2, 16 * chunks, 64, 64)
    legacy = k == 1 and not (enabled and chunks > 1)
    assert (batch.target_vanished[:, 7] == legacy).all()
    view = g.stage3_view(batch, rollout_chunks=chunks)
    assert all((gate == (not legacy)).all() for gate in _endpoint_gates(view))


def test_rollout_active_paste_m1_m3_donor_void():
    pf = object.__new__(g._GuardedPrefetcher)
    pf.is_cuda, pf._has_void_metadata = True, False
    batch = _batch()
    valid = batch.valid_frame_mask
    batch.present_masks_k = valid[..., None].expand(-1, -1, 2)
    flags = torch.zeros_like(valid, dtype=torch.int32)
    flags[:, 5:8] = g.aug.FLAG_OCC_BOX
    flags[:, 6] |= g.aug.FLAG_OCC_BOX_SAME_BG
    flags[:, 8] = g.aug.FLAG_OCC_SWEEP
    ob = torch.zeros(2, 16, g.aug.OCC_BOX_STRIDE)
    ob[:, :, 4] = torch.tensor([[1], [0]])
    ob[:, 5:7, 12] = 1  # Frame 7 has no live box.
    meta = torch.zeros(2, 16, g.aug.MAX_OVERLAYS, g.aug.OV_STRIDE)
    meta[:, :, :, 6] = torch.tensor([1, 0])[:, None, None]
    meta[:, :, 0, 12] = 1
    meta[:, :, 0, 13] = g.aug.OV_FLAG_IS_MO_PASTE
    count = torch.ones_like(flags)
    count[:, 3:5] = count[:, 10:12] = 2
    meta[:, 10, 1, 13] = g.aug.OV_FLAG_HAS_BBOX
    meta[:, 10, 1, 15:17] = torch.tensor([1e9, -1e9])
    meta[:, 11, 1, 7:9] = torch.tensor([12., 1.])
    stats = torch.ones(2, 2, 16, 7, dtype=torch.int64)
    stats[1, 1, 12, 0] = 0
    meta[0, 4, 1, 6] = 0  # Self-clone. Frame 3 has the donor sweep.
    pf._triton_aug_scratch = SimpleNamespace(t_src=torch.arange(16).repeat(2, 1), flags=flags,
        src_b=torch.arange(2)[:, None].expand_as(flags), ov_meta=meta, ov_cnt=count, occ_box=ob, stats_i=stats)
    count[:, 12:16] = 2
    meta[:, 12:16, 1, 13] = g.aug.OV_FLAG_HAS_BBOX
    meta[:, 12:16, 1, 15:19] = torch.tensor([[0., 3., -33.79, -17.33], [-4., -1., 0., 1.],
                                             [64., 65., 0., 1.], [0., 1., 64., 65.]])
    meta[:, 3, 1, 13] = g.aug.OV_FLAG_HAS_BBOX
    meta[:, 3, 1, 15:19] = torch.tensor([63., 67., -3., 0.])
    original = torch.tensor([[True, False], [True, True]])
    active, _, batch.rollout_mo_void = pf._mask_pasted_frames(batch, valid, original, None, pf._triton_aug_scratch)
    pf._clear_void(batch, batch.rollout_mo_void)
    assert active.nonzero().tolist() == [[0, 1]]
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "next_batch", return_value=batch):
        view = g.stage3_view(pf.next_batch())
    assert view.unknown_void_frames.nonzero().tolist() == [[0, 3], [0, 5]]
    assert torch.equal(view.supervise_frame_mask[:, 1:], ~view.unknown_void_frames[:, 1:])


def _run_interpreted(fn, *args):
    # Triton selects the interpreter when importing the kernel and its callees.
    script = "import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])"
    subprocess.run([sys.executable, "-B", "-c", script, __file__, fn.__name__, *args], check=True, timeout=60,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1",
                            PYTHONPATH=os.pathsep.join(map(str, (g._SRC, g._MODULE.parents[2])))))


@pytest.mark.parametrize("source", ["rgb", "recording", "unrelated"])
def test_rollout_triton_native_cutaway_ignore_and_kd(source):
    _run_interpreted(_native_cutaway_ignore_and_kd, source)


def _native_cutaway_ignore_and_kd(source):
    # Simulate a completed Triton draw with zeroed masks and cleared output ignore.
    import threading

    pf = object.__new__(g._GuardedPrefetcher)
    pf.is_cuda = pf._rollout_aug = pf.training = pf.augment = True
    pf._aug_rng_lock = threading.RLock()
    pf._copy_stream = SimpleNamespace(record_event=lambda: None)
    pf.get_target_size = lambda: None
    pf.multi_obj_k = 1
    pf._has_void_metadata = source != "rgb"
    ids = torch.tensor([3, 5])
    if pf._has_void_metadata:
        pf._reads = g._ResolvedReads(None, None, 4, rollout_aug=True)
        slots = pf._reads._reserve([0, 0], [11, 11 if source == "recording" else 12])
        ids |= torch.from_numpy(slots) << 32
    valid = torch.ones(2, 64, dtype=torch.bool)
    rgb = torch.zeros(2, 64, 16, 16, 3, dtype=torch.uint8)
    if source != "rgb":
        rgb[1] = 127
    ignore = torch.zeros(2, 64, 16, 2, dtype=torch.uint8)
    ignore[0, 7] = 255
    ignore[1, 7] = 255
    ignore[1, 7, 0, 1] = 254
    flags = torch.zeros_like(valid, dtype=torch.int32)
    flags[:, 7:10] = g.aug.FLAG_ZERO_MASKS
    sb = torch.arange(2)[:, None].expand_as(flags).clone()
    sb[:, 7:9] = sb.flip(0)[:, 7:9]  # Frame 9 is a clean pan.
    flags[:, 10:12] = g.aug.FLAG_OCC_BOX
    flags[:, 11] |= g.aug.FLAG_OCC_BOX_SAME_BG
    flags[:, 12] = g.aug.FLAG_OCC_SWEEP
    box = torch.zeros(2, 64, g.aug.OCC_BOX_STRIDE)
    box[:, :, 4] = torch.tensor([[1], [0]])
    box[:, 10:12, 12] = 1
    count = torch.zeros_like(flags)
    count[:, 13:17] = 1
    meta = torch.zeros(2, 64, g.aug.MAX_OVERLAYS, g.aug.OV_STRIDE)
    meta[:, :, 0, 6] = torch.tensor([[1], [0]])
    meta[:, :, 0, 7] = torch.arange(64)
    meta[:, 14, 0, 6] = torch.tensor([0, 1])  # self-clone
    meta[:, 15, 0, 13] = g.aug.OV_FLAG_HAS_BBOX
    meta[:, 15, 0, 17:19] = torch.tensor([1e9, -1e9])
    stats = torch.ones(2, 1, 64, 7, dtype=torch.int64)
    stats[:, 0, 16, 0] = 0
    pf._triton_aug_scratch = SimpleNamespace(flags=flags, src_b=sb, occ_box=box, ov_cnt=count,
                                             t_src=torch.arange(64).repeat(2, 1),
                                             ov_meta=meta, stats_i=stats)

    def plan(self, rgb, masks, valid_in, *args, **kwargs):
        assert (~valid_in).nonzero().tolist() == [[0, 7]]
        y = torch.ones(2, 64, 1, 16, 16)
        y[:, 7:10] = 0
        batch = g.data.VOSBatch(rgb.permute(0, 1, 4, 2, 3).float(), y[:, 0], y, valid, valid,
                                torch.zeros_like(y, dtype=torch.bool), torch.ones(2), ids,
                                distractor_mask=torch.ones_like(y, dtype=torch.bool))
        return batch, None, None

    pf._mark_vanished = lambda batch, *args: setattr(batch, "target_vanished", torch.zeros_like(valid))
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", plan):
        batch, _, _ = pf._run_gpu_aug_from_tensors(rgb, None, valid, ignore, None, None, ids, has_ignore=True)
    with patch.object(g.data.AsyncVOSBatchPrefetcher, "next_batch", return_value=batch):
        batch = pf.next_batch()
    view = g.stage3_view(batch, rollout_chunks=4)
    expected = torch.zeros_like(valid)
    expected[:, 7] = True  # The other row cuts to the fully ignored source.
    if source != "unrelated":
        expected[:, [7, 8, 10, 13]] = True
    assert batch.ignore_pixel_mask[0, 7].all() and not batch.ignore_pixel_mask[1, 7].any()
    assert torch.equal(batch.unknown_void_frames, expected) and valid.all()
    assert not batch.distractor_mask[expected].any() and not batch.present_mask[expected].any()
    assert not view.supervise_frame_mask[expected].any() and view.supervise_frame_mask[:, 9].all()
    assert all(not gate[0].any() for gate in _endpoint_gates(view))


def test_rollout_native_donor_source_frames_and_singleton():
    _run_interpreted(_native_donor_sources)


def _native_donor_sources():
    import threading

    t = 48
    for b in (1, 2):
        pf = object.__new__(g._GuardedPrefetcher)
        pf._rollout_aug = pf.training = pf.augment = True
        pf._has_void_metadata = False
        pf._aug_rng_lock = threading.RLock()
        pf._copy_stream = SimpleNamespace(record_event=lambda: None)
        pf.multi_obj_k = 1
        pf.get_target_size = lambda: None
        valid = torch.ones(b, t, dtype=torch.bool)
        flags = torch.zeros(b, t, dtype=torch.int32)
        source = torch.arange(t, dtype=torch.int32).repeat(b, 1)
        sb = torch.arange(b, dtype=torch.int32)[:, None].expand_as(flags).clone()
        ob = torch.zeros(b, t, g.aug.OCC_BOX_STRIDE)
        count = torch.zeros_like(flags)
        meta = torch.zeros(b, t, g.aug.MAX_OVERLAYS, g.aug.OV_STRIDE)
        rgb = torch.zeros(b, t, 16, 17, 3, dtype=torch.uint8)[:, :, :, :16]
        expected = torch.zeros_like(valid)
        if b == 1:
            flags[0, 7:10] = g.aug.FLAG_OCC_BOX
            flags[0, 8] |= g.aug.FLAG_OCC_BOX_SAME_BG
            ob[0, 7:9, 12] = 1
            count[0, 10] = 1  # live Evil Twin with db == 0
            expected[0, 7] = True
        else:
            rgb[1] = 123
            # Both directions of M1 fallback, including a nonidentity left
            # map. Candidate 1 at t=9 matches, candidate 0 does not.
            source[0, 7] = 17
            rgb[0, 17] = rgb[1, 0] = 42
            rgb[1, 8] = 0
            count[0, 7:10] = torch.tensor([1, 1, 2])
            meta[0, 7:10, :, 6] = 1
            meta[0, 9, 1, 7] = 8
            flags[0, 10:12] = g.aug.FLAG_ZERO_MASKS
            sb[0, 10:12] = 1
            source[1, 10:12] = torch.tensor([8, 0])
            rgb[1, 11] = 0
            flags[0, 12:14] = g.aug.FLAG_OCC_BOX
            ob[0, 12:14, 4] = ob[0, 12:14, 12] = 1
            ob[0, 12:14, 5] = torch.tensor([8, 0])
            rgb[1, 13] = 0
            expected[0, [7, 9, 10, 12]] = True
        pf._triton_aug_scratch = SimpleNamespace(t_src=source, flags=flags, src_b=sb, occ_box=ob,
            ov_cnt=count, ov_meta=meta, stats_i=torch.ones(b, 1, t, 7, dtype=torch.int64))
        pf._mark_vanished = lambda batch, *args: setattr(batch, "target_vanished", torch.zeros_like(valid))

        def native(self, dense, *args, **kwargs):
            if b > 1:
                assert dense.is_contiguous() and torch.equal(rgb, dense)
            return SimpleNamespace(frames=dense.permute(0, 1, 4, 2, 3), valid_frame_mask=valid,
                                   present_mask=valid), None, None

        class Copies(torch.utils._python_dispatch.TorchDispatchMode):
            copies = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func == torch.ops.aten.clone.default and args[0].shape == rgb.shape:
                    self.copies += 1
                return func(*args, **(kwargs or {}))

        with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", native), Copies() as trace:
            batch, _, _ = pf._run_gpu_aug_from_tensors(rgb, None, valid)
        assert trace.copies == int(b > 1)
        assert torch.equal(batch.rollout_mo_void, expected), batch.rollout_mo_void.nonzero()
        assert torch.equal(batch.valid_frame_mask, ~expected)


def test_rollout_exact_rgb_cpu_interpreter():
    _run_interpreted(_exact_rgb)


def _exact_rgb():
    rgb = torch.zeros(2, 4, 256, 256, 3, dtype=torch.uint8)
    rgb[1, 1, 1, 1:73] = 13  # misses the old 32x32 sample grid
    rgb[1, 2, -1, -1, -1] = 1
    check = torch.tensor([[True, True, True, False]]).repeat(2, 1)
    partial = torch.empty(2, 4, 32, dtype=torch.bool)
    source = torch.arange(4).repeat(2, 1)
    right = torch.where(check, torch.arange(8).view(2, 4).flip(0), -1)
    g._same_frame_rgb[(8, 32)](rgb, source, right, None, partial, 4, 1, 256*256*3, 256)
    assert partial.all(-1).tolist() == [[True, False, False, False]] * 2
    assert not partial[:, 3].any()


def test_rollout_full_ignore_partial_byte():
    packed = torch.tensor([[[[255, 7]], [[255, 3]], [[254, 255]]]], dtype=torch.uint8)
    assert g._fully_ignored(packed, 11).tolist() == [[True, False, False]]
    assert g._fully_ignored(packed[..., 1:], 3).tolist() == [[True, False, True]]


def test_rollout_aug_pasted_visibility_cpu_interpreter():
    # An empty output may be a crop, genuine absence or intentional occlusion.
    _run_interpreted(_pasted_visibility)


def _pasted_visibility():
    t = 48
    masks = torch.zeros(2, 2, t, 16, 2, dtype=torch.uint8)
    masks[1, 0, :, 6:12, 0] = 63  # exactly one 3x3 core, spanning a split boundary
    ignore = torch.zeros(2, t, 16, 2, dtype=torch.uint8)
    ignore[1, 5, 8, 0] = 4  # ignored center, even though eight neighbors remain
    ignore[1, 6, 6, 0] = 17  # seven taps still suffice
    ignore[1, 7, 6, 0] = 21  # six do not
    stats = torch.ones(2, 2, t, 7, dtype=torch.int64)
    stats[1, 0, 8, 0] = 0
    new = torch.tensor([[False, True]])
    present = torch.zeros(1, t, 2, dtype=torch.bool)
    not_void = torch.ones(1, t, dtype=torch.bool)
    count = torch.zeros(t, dtype=torch.int32)
    count[:11] = 2
    meta = torch.zeros(t, g.aug.MAX_OVERLAYS, g.aug.OV_STRIDE)
    ov = meta[:, 1]
    ov[:, 0] = ov[:, 4] = ov[:, 6] = ov[:, 12] = 1
    ov[:, 7] = torch.arange(t)
    ov[:, 13] = g.aug.OV_FLAG_IS_MO_PASTE
    ov[[0, 1, 2, 3, 4, 8, 9], 2] = 5.  # donor outside the image
    count[2] = 0  # clean pan
    present[0, 3, 1] = True
    not_void[0, 4] = False  # explicit void
    ov[9, 12] = 0  # no matching overlay
    partial = torch.empty(1, t, 2, 2, dtype=torch.bool)
    g._pasted_visibility[(2*t, 2)](masks, ignore, stats, count, meta, new, present, not_void, partial,
                                  16, 16, 2, 8, 8, 2, t, True, True, 32)
    assert partial.all(-1).nonzero().tolist() == [[0, 1, 1], [0, 5, 1], [0, 7, 1]], partial


def test_rollout_missing_recipient_pasted_crop_endpoint_kd():
    # Exercise the wrapper's actual NotVoid argument with a simulated native
    # draw. Both endpoints lack annotations, only the first loses the donor.
    _run_interpreted(_missing_recipient)


def _missing_recipient():
    import threading

    t = 24
    pf = object.__new__(g._GuardedPrefetcher)
    pf.is_cuda = pf._rollout_aug = pf.training = pf.augment = True
    pf._has_void_metadata = False
    pf._aug_rng_lock = threading.RLock()
    pf._copy_stream = SimpleNamespace(record_event=lambda: None)
    pf.get_target_size = lambda: 8
    pf.multi_obj_k = 2
    valid = torch.ones(2, t, dtype=torch.bool)
    valid[0, [7, 15]] = False
    rgb = torch.zeros(2, t, 16, 16, 3, dtype=torch.uint8)
    masks = torch.full((2, 2, t, 16, 2), 255, dtype=torch.uint8)
    count = torch.zeros(2, t, dtype=torch.int32)
    count[0, [7, 15]] = 1
    meta = torch.zeros(2, t, g.aug.MAX_OVERLAYS, g.aug.OV_STRIDE)
    ov = meta[0, :, 0]
    ov[:, 0] = ov[:, 4] = ov[:, 6] = ov[:, 12] = 1
    ov[:, 7] = torch.arange(t)
    ov[:, 13] = g.aug.OV_FLAG_IS_MO_PASTE
    ov[7, 2] = 5.
    pf._triton_aug_scratch = SimpleNamespace(t_src=torch.arange(t).repeat(2, 1),
        flags=torch.zeros_like(count), src_b=torch.arange(2)[:, None].expand_as(count),
        ov_cnt=count, ov_meta=meta, stats_i=torch.ones(2, 2, t, 7, dtype=torch.int64))
    original = torch.tensor([[True, False], [True, True]])
    pf._mark_vanished = lambda batch, *args: setattr(batch, "target_vanished", torch.zeros_like(valid))
    for ignored_prompt in (False, True):
        ignore = torch.zeros(2, t, 16, 2, dtype=torch.uint8)
        if ignored_prompt:
            ignore[0, 0] = 255
        batch = SimpleNamespace(frames=torch.zeros(2, t, 3, 8, 8), valid_frame_mask=valid, present_mask=valid,
            valid_objects=torch.ones_like(original), present_masks_k=valid[..., None].expand(-1, -1, 2),
            prompt_masks_k=torch.ones(2, 2, 8, 8), target_masks_k=torch.zeros(2, t, 2, 8, 8),
            ignore_pixel_mask=torch.zeros(2, t, 1, 8, 8, dtype=torch.bool))
        with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", return_value=(batch, None, None)):
            pf._run_gpu_aug_from_tensors(rgb, masks, valid, ignore, has_ignore=True, obj_valid_g=original)
        if ignored_prompt:
            assert batch.ignore_pixel_mask[0, 0].all() and batch.rollout_mo_void[0, 0]
            assert torch.equal(batch.valid_objects, original) and not batch.prompt_masks_k[0, 1].any()
            assert batch.rollout_mo_void[0, 15] and not batch.valid_frame_mask[0, 15]
            continue
        assert not batch.rollout_mo_void.any() and batch.target_vanished.nonzero().tolist() == [[0, 7]]
        y = batch.target_masks_k[:, :16]
        occ = y[..., 0, 0]
        kd = g.g65._endpoint_kd(y, occ, torch.full_like(y[:, 7::8], 8.), torch.full_like(occ[:, 7::8], 8.),
            y, valid_objects=batch.valid_objects, label_valid_mask=valid[:, :16], unlabeled_kd_gate=True,
            unknown_void_frames=batch.rollout_mo_void[:, :16], target_vanished=batch.target_vanished[:, :16])
        for gate in (kd.mask_gate, kd.occ_gate):
            assert not gate[0, 0].any() and gate[0, 1].all()


def _swap_fixture_rows(path, other, size, t):
    meta = json.loads(path.read_text())
    clips = meta["shards"][0]["clips"]
    clips[1], clips[other] = clips[other], clips[1]
    path.write_text(json.dumps(meta))
    for name, shape in (("rgb", (size, 3)), ("masks", (size // 8,))):
        file = path.parent / "shard_0000" / (name + ".bin")
        x = g.np.fromfile(file, dtype=g.np.uint8).reshape(len(clips), t, size, *shape)
        x[[1, other]] = x[[other, 1]]
        x.tofile(file)


def _rollout_triton_loader(path, device, chunks, b, *, rollout_aug=True, **settings):
    # Isolate the overlay from geometry, photometry and pre-existing sibling labels.
    probs = dict(g._BASE_TRITON, camera_affine_prob=0., scale_jitter_prob=0.,
                 frame_photo_drift_prob=0., frame_blur_prob=0.)
    probs.update(settings)
    return g.build_g67_stage3_prefetch_aug_loader(path, device, batch_size=b, multi_obj_k=2,
        rollout_chunks=chunks, rollout_aug=rollout_aug, shuffle=False, n_slots=3, gpu_queue_depth=1,
        long_window_prob=0., load_siblings=False, seed=75,
        aug_kwargs=dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0.), **probs)


def _check_rollout_overlay(base, view):
    assert torch.equal(view.prompt[:, 0], base.prompt[:, 0])
    assert torch.equal(view.target_masks[:, 0, 0], base.target_masks[:, 0, 0])
    assert not (view.target_masks & view.ignore_pixel_mask).any()
    assert not (view.distractor_mask & (view.target_masks | view.ignore_pixel_mask)).any()
    assert not view.target_vanished.any()


@gpu
@pytest.mark.parametrize("chunks", [3, 4])
@pytest.mark.parametrize("key,b", [("hard_distractor_prob", 1), ("copy_paste_prob", 2)])
def test_rollout_aug_triton_pastes(tmp_path, chunks, key, b):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=chunks)
    if b == 2:
        _swap_fixture_rows(path, 4, 64, 16 * chunks)
    with _rollout_triton_loader(path, device, chunks, b) as loader:
        base = next(loader)
    with _rollout_triton_loader(path, device, chunks, b, **{key: 1.}) as loader:
        view = next(loader)
    _check_rollout_overlay(base, view)
    assert not base.distractor_mask.any()
    for before, after in zip(base.chunks(), view.chunks(), strict=True):
        assert after.distractor_mask[:, 1:].any()
        assert not torch.equal(before.frames[:, 1:], after.frames[:, 1:])


@gpu
@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_aug_triton_sibling_paste_veto(tmp_path, chunks):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=chunks)
    with _rollout_triton_loader(path, device, chunks, 2, copy_paste_prob=1.) as loader:
        view = next(loader)
    assert view.unknown_void_frames[:, 0].all()
    for chunk in view.chunks():
        assert chunk.unknown_void_frames[:, 1:].any()
        assert not chunk.supervise_frame_mask[chunk.unknown_void_frames].any()
        assert not chunk.distractor_mask[chunk.unknown_void_frames].any()


@gpu
@pytest.mark.parametrize("mode,pan", [(.2, .9), (.6, .9), (.6, .1), (.9, .9)],
                         ids=["M1", "M2-cutaway", "M2-pan", "M3"])
def test_rollout_aug_triton_occlusion_modes(tmp_path, mode, pan):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=4)
    if pan < .5:
        # Keep both targets near the edge so clean pan never falls back to a cutaway.
        masks = g.np.zeros((8, 64, 64, 64), dtype=g.np.uint8)
        masks[:, :, 16:32, 5:17] = 1
        g.data.pack_bitmasks(masks).tofile(tmp_path / "shard_0000/masks.bin")
    # Adjacent fixture tracks share RGB. Give the cutaway donor a different image.
    with (tmp_path / "shard_0000/rgb.bin").open("r+b") as f:
        f.seek(64 * 64 * 64 * 3)
        f.write(bytes([127]) * (64 * 64 * 64 * 3))
    with _rollout_triton_loader(path, device, 4, 2) as loader:
        base = next(loader)

    def controlled_rand(*args, **kwargs):
        # PR-2K draws one Philox buffer. Pin the run length, start, mode and pan
        # choice while leaving donor geometry and all per-frame draws intact.
        values = torch.rand(*args, **kwargs)
        clip = values[:2*g.aug.N_CLIP_RAND].view(2, -1)
        clip[:, 41] = .01
        clip[:, 42] = (start + 5) / 60
        clip[:, 44] = mode
        clip[:, 45] = pan
        return values

    for start in range(0, 64, 16):
        # Disable queue top-up so the scratch still describes this exact draw.
        with _rollout_triton_loader(path, device, 4, 2, occ_aug_prob=1., occ_min_frames=4,
                                    double_buffer=False) as loader, \
                patch.object(g.aug, "torch", g._Overlay(torch, rand=controlled_rand)):
            view = next(loader)
            sc = loader.prefetcher._triton_aug_scratch
        _check_rollout_overlay(base, view)
        changed = (view.target_masks != base.target_masks).flatten(2).any(-1)
        assert changed[:, start+5:start+11].any()
        flags = sc.flags[:2][changed]
        overlays = sc.ov_cnt[:2][changed]
        if mode == .2:
            assert (overlays > 0).all()
            assert not (flags & (g.aug.FLAG_OCC_BOX | g.aug.FLAG_ZERO_MASKS)).any()
        elif mode == .6:
            assert (changed.sum(1) == 4).all()
            same = sc.src_b[:2] == torch.arange(2, device=device)[:, None]
            if pan < .5:
                assert same[changed].all() and not overlays.any()
                assert (sc.m_eff[:2][changed] != sc.m_base[:2][changed]).any(-1).all()
            else:
                assert not same[changed].any()
                assert (flags & g.aug.FLAG_ZERO_MASKS).all()
        else:
            assert (flags & g.aug.FLAG_OCC_BOX).all()
        assert not changed[:, :start].any() and not changed[:, start+16:].any()
        assert not torch.equal(view.frames[changed], base.frames[changed])


@gpu
@pytest.mark.parametrize("reappear,ignored", [(61, False), (62, False), (63, False), (61, True)])
def test_rollout_aug_triton_sweep_t64_bound(tmp_path, reappear, ignored):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=4)
    # PR-2K's 64-bit planner requires t_e < 61 and reappearance t < 62.
    # With only frame 60 in the sweep, exactly frame 61 can qualify.
    valid = torch.zeros(8, 64, dtype=torch.uint8)
    valid[:, [0, 60, reappear]] = 1
    valid.numpy().tofile(tmp_path / "shard_0000/valid.bin")
    if ignored:
        ignore = g.np.zeros((2, 64, 64, 8), dtype=g.np.uint8)
        ignore[1, reappear] = 255
        ignore.tofile(tmp_path / "shard_0000/ignore_masks.bin")
        g.np.ones(8, dtype=g.np.int32).tofile(tmp_path / "shard_0000/ignore_idx.bin")
    with _rollout_triton_loader(path, device, 4, 1, occluder_sweep_prob=1., double_buffer=False) as loader:
        view = next(loader)
        assert view.unknown_void_frames[0, reappear].item() == ignored
        flags = loader.prefetcher._triton_aug_scratch.flags[0]
        sweep = (flags & g.aug.FLAG_OCC_SWEEP) != 0
        assert not sweep[61:].any()
        assert sweep[60].item() == (reappear == 61 and not ignored)
        assert sweep.any().item() == (reappear == 61 and not ignored)


@gpu
@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_aug_triton_sweep_and_void(tmp_path, chunks):
    device, _ = g.g65._gpu1()
    path, positions = _rollout_void_fixture(tmp_path, chunks)
    t = 16 * chunks
    # Restrict reappearance candidates to one chunk per draw. The sweep window
    # must include a positive frame and leave another valid frame after it.
    for start in range(0, t, 16):
        valid = torch.zeros(8, t, dtype=torch.uint8)
        valid[:, 0] = valid[:, start+3:start+13] = valid[:, positions] = 1
        valid.numpy().tofile(tmp_path / "shard_0000/valid.bin")
        with _rollout_triton_loader(path, device, chunks, 1) as control, \
                _rollout_triton_loader(path, device, chunks, 1, occluder_sweep_prob=1.) as loader:
            # A strip grazing the edge can miss the only labeled foreground.
            for _ in range(8):
                base = next(control)
                batch = loader.prefetcher.next_batch()
                view = g.stage3_view(batch, rollout_chunks=chunks)
                _check_rollout_overlay(base, view)
                assert batch.unknown_void_frames[0].nonzero().flatten().tolist() == positions
                assert not batch.valid_frame_mask[:, positions].any()
                assert view.context_frame_mask.all() and not view.supervise_frame_mask[:, positions].any()
                assert not view.distractor_mask[:, positions].any()
                if not torch.equal(view.target_masks[:, start:start+16], base.target_masks[:, start:start+16]):
                    assert not torch.equal(view.frames[:, start:start+16], base.frames[:, start:start+16])
                    break
            else:
                pytest.fail(f"no visible sweep in chunk {start // 16}")


def _mo_draw_rand(*args, **kwargs):
    values = torch.rand(*args, **kwargs)
    clip = values[:2*g.aug.N_CLIP_RAND].view(2, -1)
    clip[:, 24:27] = .5  # Unit scale and zero translation for disjoint prompts.
    return values


@gpu
def test_rollout_aug_t16_active_paste_native_parity(tmp_path):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8)
    valid = torch.ones(8, 16, dtype=torch.uint8)
    valid[1, 9] = 0
    valid.numpy().tofile(tmp_path / "shard_0000/valid.bin")

    def native(loader, device, *, rollout_aug, **kwargs):
        return g.data.AsyncVOSBatchPrefetcher(loader, device, **kwargs)

    def draw(factory):
        with _rollout_triton_loader(path, device, 1, 2, b1_mo_paste_prob=1., rollout_aug=False,
                                    _factory=factory, double_buffer=False) as loader, \
                patch.object(g.aug, "torch", g._Overlay(torch, rand=_mo_draw_rand)):
            return loader.prefetcher.next_batch()

    expected = draw(native)
    with patch.object(g._GuardedPrefetcher, "_mask_pasted_frames", side_effect=AssertionError("T16 veto")):
        batch = draw(g._GuardedPrefetcher)
    assert batch.valid_objects.all() and batch.valid_frame_mask[0, 9] and not batch.valid_frame_mask[1, 9]
    assert not hasattr(batch, "rollout_mo_void") and not hasattr(batch, "unknown_void_frames")
    for name in ("frames", "valid_objects", "prompt_masks_k", "target_masks_k", "valid_frame_mask",
                 "present_mask", "present_masks_k", "ignore_pixel_mask", "distractor_mask"):
        ref = getattr(expected, name)
        actual = getattr(batch, name)
        assert (actual is None if ref is None else torch.equal(actual, ref)), name


@gpu
@pytest.mark.parametrize("t", [16, 64])
def test_occ_min_frames_triton_direct(tmp_path, t):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=t//16)
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, enforce_cleanroom=True, long_window_prob=0.)
    loader = g.data.DistributedVOSLoader(ds, 2, seed=75, shuffle=False)

    def cutaway(*args, **kwargs):
        values = _mo_draw_rand(*args, **kwargs)
        clip = values[:2*g.aug.N_CLIP_RAND].view(2, -1)
        clip[:, 41], clip[:, 44], clip[:, 45] = 0., .6, .9
        return values

    with g._GuardedPrefetcher(loader, device, gpu_aug_backend="triton", rollout_aug=t > 16,
            n_slots=3, double_buffer=False, temporal_reverse_prob=0., occ_aug_v2=True,
            occ_aug_prob=1., occ_min_frames=4, occ_max_frames=4) as pf, \
            patch.object(g.aug, "torch", g._Overlay(torch, rand=cutaway)):
        batch = pf.next_batch()
        flags = pf._triton_aug_scratch.flags[:2]
        cut = (flags & g.aug.FLAG_ZERO_MASKS) != 0
        assert (cut.count_nonzero(dim=1) == 4).all()
        if t > 16:
            # Adjacent sibling tracks have identical RGB, with no pasted slot.
            assert torch.equal(batch.unknown_void_frames, cut)
            assert not g.stage3_view(batch, rollout_chunks=4).supervise_frame_mask[cut].any()


@gpu
def test_rollout_aug_triton_ignored_cutaway_kd(tmp_path):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=3)
    root = tmp_path / "shard_0000"
    # Use an unrelated donor so only the original ignore can veto t=7.
    meta = json.loads(path.read_text())
    clips = meta["shards"][0]["clips"]
    clips[1], clips[4] = clips[4], clips[1]
    path.write_text(json.dumps(meta))
    rgb = g.np.fromfile(root / "rgb.bin", dtype=g.np.uint8).reshape(8, 48, 64, 64, 3)
    rgb[[1, 4]] = rgb[[4, 1]]
    rgb.tofile(root / "rgb.bin")
    ignore = g.np.zeros((2, 48, 64, 8), dtype=g.np.uint8)
    ignore[1, 7] = 255
    ignore.tofile(root / "ignore_masks.bin")
    g.np.array([1] + [0]*7, dtype=g.np.int32).tofile(root / "ignore_idx.bin")

    def cutaway(*args, **kwargs):
        values = _mo_draw_rand(*args, **kwargs)
        clip = values[:2*g.aug.N_CLIP_RAND].view(2, -1)
        clip[:, 42], clip[:, 44], clip[:, 45] = 5.5 / 44, .6, .9
        return values

    with _rollout_triton_loader(path, device, 3, 2, occ_aug_prob=1., occ_min_frames=4,
                                double_buffer=False) as loader, \
            patch.object(g.aug, "torch", g._Overlay(torch, rand=cutaway)):
        batch = loader.prefetcher.next_batch()
        assert (loader.prefetcher._triton_aug_scratch.flags[:2, 7] & g.aug.FLAG_ZERO_MASKS).all()
        view = g.stage3_view(batch, rollout_chunks=3)
    assert view.unknown_void_frames.nonzero().tolist() == [[0, 7], [1, 7]]
    assert batch.ignore_pixel_mask[0, 7].all()
    assert not batch.valid_frame_mask[:, 7].any() and not view.supervise_frame_mask[:, 7].any()
    assert all(not gate[0].any() for gate in _endpoint_gates(view))


@gpu
@pytest.mark.parametrize("case", ["crop_and_box", "ignored", "bad_prompt", "bad_sibling_prompt",
                                  "ignored_recipient", "cutaway", "m1", "m3"])
def test_rollout_aug_triton_pasted_supervision(tmp_path, case):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=3)
    root = tmp_path / "shard_0000"
    occ = case in ("crop_and_box", "cutaway", "m1", "m3")
    if case in ("ignored", "ignored_recipient"):
        idx = g.np.zeros(8, dtype=g.np.int32)
        idx[1 if case == "ignored" else 0] = 1
        idx.tofile(root / "ignore_idx.bin")
        ignore = g.np.zeros((2, 48, 64, 8), dtype=g.np.uint8)
        ignore[1, 12 if case == "ignored" else 0] = 255
        ignore.tofile(root / "ignore_masks.bin")
    elif case in ("bad_prompt", "bad_sibling_prompt"):
        if case == "bad_prompt":
            _swap_fixture_rows(path, 5, 64, 48)
        valid = torch.ones(8, 48, dtype=torch.uint8)
        valid[1, 0] = 0  # The stored mask is still positive.
        valid.numpy().tofile(root / "valid.bin")
    elif case == "crop_and_box":
        masks = g.np.zeros((8, 48, 64, 64), dtype=g.np.uint8)
        masks[::2, :, 16:32, 8:20] = 1
        masks[1::2, :, 16:32, 42:54] = 1
        # Translate the donor left 12 pixels. At t=6 the pasted object
        # lands inside the M3 box. At t=7 it leaves the image entirely.
        masks[1, 6:8] = 0
        masks[1, 6, 16:32, 20:32] = 1
        masks[1, 7, 16:32, :8] = 1
        g.data.pack_bitmasks(masks).tofile(root / "masks.bin")

    def controlled(*args, **kwargs):
        values = _mo_draw_rand(*args, **kwargs)
        clip = values[:2*g.aug.N_CLIP_RAND].view(2, -1)
        clip[:, 42] = 5.5 / 44  # four frames starting at t=6
        clip[:, 44:47] = .9
        if case == "m1":
            clip[:, 44] = .2
        if case == "cutaway":
            clip[:, 44] = .6
        if case == "crop_and_box":
            clip[:, 46] = .1  # Same-background M3 preserves supervision.
            clip[0, 25] = .5 + .375 / .9
        return values

    with _rollout_triton_loader(path, device, 3, 2, b1_mo_paste_prob=1., occ_aug_prob=float(occ),
                                occ_min_frames=4, double_buffer=False) as loader, \
            patch.object(g.aug, "torch", g._Overlay(torch, rand=controlled)):
        batch = loader.prefetcher.next_batch()
        sc = loader.prefetcher._triton_aug_scratch
        if case == "ignored_recipient":
            assert batch.unknown_void_frames[0, 0] and batch.ignore_pixel_mask[0, 0].all()
            assert not batch.valid_objects[0, 1] and not batch.prompt_masks_k[0, 1].any()
            assert not batch.target_masks_k[0, :, 1].any() and not batch.present_masks_k[0, :, 1].any()
            return
        if case in ("bad_prompt", "bad_sibling_prompt"):
            assert sc.stats_i.flatten()[2*48*7] > 0
            assert batch.valid_objects[0].tolist() == [True, False]
            assert batch.prompt_masks_k[0, 0].any()
            assert not batch.prompt_masks_k[0, 1].any() and not batch.target_masks_k[0, :, 1].any()
            assert not batch.present_masks_k[0, :, 1].any()
            assert batch.unknown_void_frames[0, 0]
            assert (batch.unknown_void_frames[0, 1:] == (case == "bad_sibling_prompt")).all()
            assert torch.equal(batch.valid_frame_mask[0], ~batch.unknown_void_frames[0])
            return
        assert batch.valid_objects.all()
        if case == "ignored":
            assert sc.valid_tmp[1, 12] != 1
            assert batch.unknown_void_frames[1, 12] and not batch.valid_frame_mask[1, 12]
            assert batch.unknown_void_frames[0, 12] and not batch.valid_frame_mask[0, 12]
        elif case in ("m1", "m3"):
            if case == "m1":
                assert (sc.ov_cnt[:2, 6:10] >= 2).all()
            else:
                assert (sc.flags[:2, 6:10] & g.aug.FLAG_OCC_BOX).all()
                assert not (sc.flags[:2, 6:10] & g.aug.FLAG_OCC_BOX_SAME_BG).any()
            expected = torch.zeros_like(batch.valid_frame_mask)
            expected[:, 6:10] = True
            assert torch.equal(batch.unknown_void_frames, expected)
            assert not g.stage3_view(batch, rollout_chunks=3).supervise_frame_mask[expected].any()
        elif case == "cutaway":
            cut = (sc.flags[:2] & g.aug.FLAG_ZERO_MASKS) != 0
            assert cut[:, 6:10].all() and torch.equal(batch.unknown_void_frames, cut)
            assert not batch.valid_frame_mask[cut].any() and not batch.present_masks_k[cut].any()
        else:
            assert (sc.flags[0, 6:8] & g.aug.FLAG_OCC_BOX).all()
            assert batch.valid_frame_mask[0, 6:8].all() and not batch.present_masks_k[0, 6:8, 1].any()
            assert batch.target_vanished[0].nonzero().flatten().tolist() == [7]


@gpu
@pytest.mark.parametrize("chunks", [3, 4])
def test_rollout_aug_triton_mo_donor_void_without_host_sync(tmp_path, chunks):
    device, _ = g.g65._gpu1()
    path, positions = _rollout_void_fixture(tmp_path, chunks)
    meta = json.loads(path.read_text())
    for row in meta["shards"][0]["clips"][::2]:
        row.pop("unknown_void_frames")
    path.write_text(json.dumps(meta))
    t = 16 * chunks
    valid = torch.ones(8, t, dtype=torch.uint8)
    valid[1::2, 9::16] = 0
    valid.numpy().tofile(tmp_path / "shard_0000/valid.bin")

    class NoHostReads(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten._local_scalar_dense.default:
                assert not args[0].is_cuda
            elif func == torch.ops.aten.copy_.default:
                assert args[0].is_cuda or not args[1].is_cuda
            elif func == torch.ops.aten._to_copy.default and args[0].is_cuda:
                assert torch.device(kwargs.get("device", args[0].device)).type == "cuda"
            return func(*args, **kwargs)

    class CheckedPrefetcher(g._GuardedPrefetcher):
        def _run_gpu_aug_from_tensors(self, *args, **kwargs):
            class Pending:
                def query(self):
                    return False

                def synchronize(self):
                    pytest.fail("waited for a pending probability copy")

            self._probs_copy_events[:] = [Pending() for _ in self._probs_copy_events]
            with NoHostReads(), ExitStack() as stack:
                for owner in (torch.cuda, torch.cuda.Stream, torch.cuda.Event):
                    stack.enter_context(patch.object(owner, "synchronize", side_effect=AssertionError("host sync")))
                return super()._run_gpu_aug_from_tensors(*args, **kwargs)

    with _rollout_triton_loader(path, device, chunks, 2) as loader:
        base = next(loader)
    assert base.valid_objects.tolist() == [[True, False]] * 2
    with _rollout_triton_loader(path, device, chunks, 2, b1_mo_paste_prob=1., _factory=CheckedPrefetcher) as loader, \
            patch.object(g.aug, "torch", g._Overlay(torch, rand=_mo_draw_rand)):
        batch = loader.prefetcher.next_batch()
        view = g.stage3_view(batch, rollout_chunks=chunks)
    _check_rollout_overlay(base, view)
    assert batch.valid_objects.all() and view.valid_objects.all()
    expected = torch.zeros_like(view.unknown_void_frames)
    expected[:, positions] = True
    expected[0, 9::16] = True
    assert torch.equal(batch.unknown_void_frames, expected)
    assert torch.equal(view.unknown_void_frames, expected)
    assert not batch.valid_frame_mask[expected].any() and not batch.present_mask[expected].any()
    assert not batch.present_masks_k[expected].any() and not batch.target_vanished[expected].any()
    assert batch.distractor_mask is None or not batch.distractor_mask[expected].any()
    assert view.context_frame_mask.all() and not view.supervise_frame_mask[expected].any()
    assert not view.distractor_mask[expected].any()
    for part in view.chunks():
        assert part.target_masks[:, :, 1].any() and part.supervise_frame_mask.any()


@pytest.mark.parametrize("case", ["copy", "pan", "mean", "box", "box_down", "twin1", "twin2",
                                  "feather", "occluders", "starved", "boundary", "ignored_corner", "wide_target"])
def test_rollout_native_donor_and_padding(case):
    _run_interpreted(_native_donor_and_padding, case)


def _native_donor_and_padding(case):
    import threading

    aug = g.aug
    sweep = case in ("ignored_corner", "wide_target")
    b = 2 if case in ("copy", "twin2", "feather", "occluders", "starved") else 1
    t, out = 48, 64 if sweep else 32
    k = 2 if case in ("box_down", "pan", "mean", "boundary", "starved") else 1
    has_ignore = case != "wide_target"
    h = 64 if case == "box_down" else out
    scale = h // out
    w, ow = (200, 200) if case == "boundary" else (h, out)
    sc = aug._VOSAugScratch(torch.device("cpu"))
    sc.ensure(b, k, t)
    sc.t_src[:b] = torch.arange(t)
    sc.src_b[:b] = torch.arange(b)[:, None]
    sc.valid_tmp.fill_(1)
    sc.m_base[:] = torch.tensor([1., 0., 0., 0., 1., 0.])
    sc.m_eff.copy_(sc.m_base)
    sc.obj_valid_pre.fill_(1)
    for buf in (sc.flags, sc.geo_flags, sc.ov_cnt, sc.ov_meta, sc.stats_i, sc.pix_cnt, sc.occ_box):
        buf.zero_()
    masks = torch.zeros(b, k, t, h, w)
    ignored = torch.zeros(b, t, h, w, dtype=torch.bool)
    probs = torch.zeros(32)
    probs[18] = 8
    draws = torch.full((b, aug.N_CLIP_RAND), .5)
    per_frame = torch.zeros(b, t, aug.N_FRAME_RAND)
    stats = sc.stats_i.view(-1, 7)[:b*k*t].view(b, k, t, 7)
    original = torch.ones(b, k, dtype=torch.bool)

    # Native dynamic loop indices support .to() inside the planners.
    def indices(*args):
        for i in range(*args):
            yield g.tl.full((), i, g.tl.int32)

    if sweep:
        if has_ignore:
            masks[0, 0, :, 40:52, 40:52] = 1
            stats[0, 0, :, :5] = torch.tensor([144, 40, 51, 40, 51])
            ignored[0, :, :32, :32] = True
            bright = ignored
        else:
            masks[0, 0, :, 24:40, 8:56] = 1
            stats[0, 0, :, :5] = torch.tensor([768, 24, 39, 8, 55])
            bright = masks[:, 0].bool()
        probs[24] = 1.
        draws.fill_(.81)
        planner = aug._plan_occ_sweep_kernel
        mp = torch.from_numpy(g.data.pack_bitmasks(masks.numpy()))
        with patch.dict(planner.rewrite().__globals__, range=indices), patch.object(
                aug._libdevice, "rint", lambda x: g.tl.floor(x + .5)):
            planner[(b,)](sc.stats_i, mp, sc.t_src, sc.valid_tmp, sc.m_base, sc.obj_valid_pre, None,
                probs, draws, sc.geo_flags, sc.flags, sc.occ_box, b, k, t, h, w, w//8, out, ow,
                *mp.stride()[:3], False)
        assert sc.flags[0, 11] & aug.FLAG_OCC_SWEEP, sc.flags[0].nonzero()
        sc.flags[0, :11] = sc.flags[0, 12:] = 0
    elif case.startswith("twin"):
        masks[:, 0, :, 4:12, 4:12] = 1
        ignored[0, 9, 7, 7] = True
        masks[0, 0, 10, 10:21, 10:21] = 1
        ignored[0, 10, 15, 15] = True
        bright = ignored
        probs[6] = draws[:, 29] = 1.
        planner = aug._plan_paste_overlays_kernel
        with patch.dict(planner.rewrite().__globals__, range=indices):
            planner[(b,)](sc.t_src, sc.m_base, sc.geo_flags, probs, draws, per_frame,
                sc.ov_cnt, sc.ov_meta, sc.obj_valid_pre, b, k, t, True, False)
        assert sc.ov_meta[0, 9, 0, 6] == 0
        sc.ov_cnt.zero_()
        sc.ov_cnt[0, 9:11] = 1
        sc.ov_meta[0, 10, 0, 2] = 3.25 * 2 / w
    elif case in ("feather", "starved"):
        masks[0, 0, :, 2:8, 2:8] = 1
        masks[1, 0, :, 12:22, 12:22] = 1
        bright = torch.zeros_like(ignored)
        if case == "starved":
            original[:, 1] = False
            sc.obj_valid_pre.flatten()[:b*k] = original.flatten().int()
            sc.m_base[1, 0, [2, 5]] = .25 * 2 / w
            ignored[1, 0, 10:24:2, 10:24:2] = True
            probs[22], draws[1, 50] = 1., 1.
            bright[1] = masks[1, 0].bool()
        else:
            probs[5], draws[:, 24] = 1., .625
            masks[0, 0, 8] = 0  # Keep the same-background source at (5, 5) clean.
            masks[1, 0, 7, 14, 14:16] = 0  # 7/9 core
            ignored[0, 7, 15, 15] = True
            masks[1, 0, 8, 5:20, 10:21] = 1
            ignored[1, 8, [5, 15], 15] = True
            bright.copy_(ignored)
            sc.flags[0, 8] = aug.FLAG_OCC_BOX | aug.FLAG_OCC_BOX_SAME_BG
            sc.occ_box[0, 8, :4] = torch.tensor([3.6, 27.4, 3.6, 27.4])
            sc.occ_box[0, 8, 12] = 1.
        aug._plan_paste_overlays_kernel[(b,)](sc.t_src, sc.m_base, sc.geo_flags, probs, draws, per_frame,
            sc.ov_cnt, sc.ov_meta, sc.obj_valid_pre, b, k, t, True, False)
        sc.ov_cnt.zero_()
        sc.ov_cnt[0, [0, 7] if case == "starved" else [7, 8]] = 1
    elif case == "occluders":
        masks[:, 0, :, 2:8, 2:8] = 1
        ignored[1, 7:9, 10:20, 10:20] = True
        bright = ignored
        sc.src_b[0, 7] = 1
        sc.flags[0, 7] = aug.FLAG_ZERO_MASKS
        sc.flags[0, 8] = aug.FLAG_OCC_BOX
        sc.occ_box[0, 8, :13] = torch.tensor([4, 27, 4, 27, 1, 8, 1, 0, 0, 0, 1, 0, 1])
    elif case == "boundary":
        masks[:, 0, :, 2:10, :20] = 1
        masks[:, 1, :, 2:10, -8:] = 1
        ignored[:, :, 16:20, -1] = True
        bright = masks[:, 1].bool() | ignored
        sc.m_eff[0, 7:9, 2] = .255
        sc.flags[0, 8] = aug.FLAG_OOB_MEAN_PAD
    elif case == "copy":
        masks[:, 0, :, 12:20, 12:20] = 1
        masks[0, 0, 7:9] = 0
        masks[0, 0, 7:9, 13:19, 13:19] = 1
        sc.valid_tmp[1, 7] = 0
        ignored[1, 8, 11:21, 11:21] = True
        sc.m_base[1, 9, 2] = .25 * 2 / h
        ignored[1, 9, 15, 15] = True
        probs[5] = 1.
        draws[:, 24] = .625  # unit scale
        aug._plan_paste_overlays_kernel[(b,)](sc.t_src, sc.m_base, sc.geo_flags, probs, draws, per_frame,
            sc.ov_cnt, sc.ov_meta, sc.obj_valid_pre, b, k, t, True, False)
        assert sc.ov_cnt[0, 7] == 1
        sc.ov_cnt[1].zero_()
        sc.ov_cnt[0, :7] = sc.ov_cnt[0, 10:] = 0
        bright = masks[:, 0].bool()
        bright[0] = False
        bright[1, 9] = ignored[1, 9]
    elif case.startswith("box"):
        masks[:, 0, :, 8*scale:16*scale, 8*scale:16*scale] = 1
        masks[:, 0, 5] = 0
        masks[:, 0, 5, 12*scale:20*scale, 12*scale:20*scale] = 1
        ignored[:, 5, 4*scale:7*scale, 12*scale:20*scale] = True
        ignored[:, 7, :2*scale, 8*scale:16*scale] = True
        sc.flags[0, [5, 7]] = aug.FLAG_OCC_BOX | aug.FLAG_OCC_BOX_SAME_BG
        sc.occ_box[0, 5, :4] = torch.tensor([4., 27., 4., 27.])
        sc.occ_box[0, 7, :4] = torch.tensor([0., 25., 0., 25.])
        sc.occ_box[0, [5, 7], 12] = 1.
        bright = ignored
    else:
        masks[:, 0, :, 2:10, 2:10] = 1
        masks[:, 1, :, 2:10, 26:] = 1
        ignored[:, 8, 16:20, 26:] = True
        bright = masks[:, 1].bool() | ignored
        stats[0, 0, :, :5] = torch.tensor([64, 2, 9, 2, 9])
        stats[0, 1, :, :5] = torch.tensor([48, 2, 9, 26, 31])
        sc.geo_flags.fill_(2 if case == "mean" else 0)
        probs[4] = 1.
        draws[:, 42], draws[:, 44], draws[:, 45] = 6.5/46, .6, .1
        planner = aug._finalize_overlays_and_photo_kernel
        with patch.dict(planner.rewrite().__globals__, range=indices):
            planner[(b,)](sc.stats_i, sc.t_src, sc.valid_tmp, sc.m_base, sc.geo_flags, sc.flags,
                probs, draws, per_frame, sc.m_eff, sc.src_b, sc.flags, sc.ov_cnt, sc.ov_meta,
                sc.occ_box, sc.cj_meta, sc.obj_valid_pre, sc.morph_meta,
                b, k, t, h, h, out, out, 2, 2, 1, True, True, True, True, False, False)
        assert sc.m_eff[0, 7, 2].item() == pytest.approx(.65375)
    stats[..., 0] = masks.sum((-2, -1)).long()
    packed = torch.from_numpy(g.data.pack_bitmasks(masks.numpy()))
    ip = torch.from_numpy(g.data.pack_bitmasks(ignored.numpy()))
    rgb = (bright.byte() * 255)[..., None].repeat(1, 1, 1, 1, 3)
    frames = torch.zeros(b, t, 3, out, ow)
    y = torch.zeros(b, t, k, out, ow)
    ign = torch.zeros(b, t, 1, out, ow, dtype=torch.bool)
    dist = torch.zeros_like(ign)
    geometry = (t, h, w, w//8, out, ow)
    strides = (*rgb.stride()[:4], *packed.stride()[:3], *ip.stride()[:2], 0, 0,
               *frames.stride()[:4], *y.stride()[:4])
    with patch.object(aug._libdevice, "rint", lambda x: g.tl.floor(x + .5)):
        if case in ("pan", "mean", "boundary", "occluders"):
            base_grid = (g.triton.cdiv(out*ow, 256), 9 if case in ("boundary", "occluders") else t)
            aug._vos_aug_base_warp_kernel[base_grid](rgb, packed, ip, ip, sc.src_b, sc.t_src, sc.m_eff,
                sc.flags, sc.ov_cnt, sc.cj_meta, sc.mean_rgb, sc.obj_valid_pre, frames, frames, y, ign,
                dist, sc.pix_cnt, *geometry, *strides, k, True, True, False, False, False, 0, 256, True, False)
        if case not in ("pan", "mean", "boundary"):
            meta = (sc.src_b, sc.t_src, sc.m_eff, sc.flags, sc.ov_cnt, sc.ov_meta, sc.occ_box, sc.obj_valid_pre)
            aug._launch_overlay_writers(rgb, packed, ip, ip, meta, sc.cj_meta, sc.mean_rgb, frames, frames,
                y, ign, dist, sc.pix_cnt, geometry, strides, k=k, has_ign=has_ignore, write_ign=True,
                has_dist_in=False, write_dist=True, is_down=h > out, out_dtype_code=0,
                minus1_1=True, blur_fp32=False)
        valid = torch.empty(b, t, dtype=torch.bool)
        objects = torch.empty(b, k, dtype=torch.bool)
        present = torch.empty(b, t, k, dtype=torch.bool)
        aug._post_stage1_finalize_kernel[(b,)](sc.valid_tmp, sc.flags, sc.obj_valid_pre, sc.pix_cnt, probs,
            valid, objects, present, sc.morph_cnt, sc.ppd_minmax, sc.ppd_cnt, b, k, t, False)
        if sweep:
            exposed = (frames[0, 11, 0] > .99) & ~y[0, 11, 0].bool() & ~ign[0, 11, 0]
            assert exposed.any()
            if not has_ignore:
                # The hard mask is erased even where the 1.5px edge leaves
                # a fractional contribution from the original white target.
                intensity = frames[0, 11, 0]
                edge = masks[0, 0, 11].bool() & ~y[0, 11, 0].bool() & (intensity > -.89) & (intensity < .99)
                assert edge.any()
                exposed |= edge
        elif case.startswith("twin"):
            assert dist[0, 9, 0, 7, 13] and frames[0, 9, 0, 7, 13] > -.6
            assert dist[0, 10, 0, 15, 11] and frames[0, 10, 0, 15, 11] > -.6
        elif case == "feather":
            assert dist[0, 7, 0, 15, 15] and frames[0, 7, 0, 15, 15].item() == pytest.approx(-5/9)
            assert not ign[0, 8, 0, 5, 15] and frames[0, 8, 0, 5, 15].item() == pytest.approx(-7/9)
            assert not ign[0, 8, 0, 15, 15] and frames[0, 8, 0, 15, 15] == -1
        elif case == "starved":
            assert objects[0].all() and y[0, 7, 1].sum() == 64
            assert ((frames[0, 7, 0] > .99) & ~ign[0, 7, 0]).sum() == 64
        elif case == "occluders":
            exposed = (frames[0, 7:9, 0] > .99) & ~ign[0, 7:9, 0]
            assert (exposed.sum((-2, -1)) == 100).all()
        elif case == "boundary":
            exposed = (frames[0, 7:9, 0, :, 174] > .99) & ~y[0, 7:9, :, :, 174].bool().any(1)
            assert (exposed.sum(-1) == 12).all() and not ign[0, 7:9, 0, :, 174].any()
        elif case == "copy":
            assert valid[0, 7] and not y[0, 7].any() and dist[0, 7].sum() == 36
            assert not dist[0, 8].any() and not (frames[0, 8] > -.999).any()
            assert frames[0, 9, 0, 15, 14] > -.6 and dist[0, 9, 0, 15, 14] and not ign[0, 9, 0, 15, 14]
        elif case.startswith("box"):
            assert not ign[0, 5, 0, 4:7, 12:20].any() and not ign[0, 7, 0, :2, 8:16].any()
            assert torch.allclose(frames[0, 5, 0, 4:7, 12], torch.tensor([-.2, -.6, -1.]))
            assert (frames[0, 7, 0, :2, 8:16] > -.999).all()
        else:
            exposed = (frames[0, 7, 0] > .99) & ~y[0, 7].bool().any(0) & ~ign[0, 7, 0]
            assert objects.all() and exposed.sum() == (80 if case == "pan" else 0)
        pf = object.__new__(g._GuardedPrefetcher)
        pf.is_cuda = pf.training = pf.augment = pf._rollout_aug = pf._has_void_metadata = True
        pf._aug_rng_lock = threading.RLock()
        pf._triton_aug_scratch = sc
        pf._copy_stream = SimpleNamespace(record_event=lambda: None)
        pf.get_target_size = lambda: out
        pf.multi_obj_k = k
        pf._last_gpu_aug_snap = dict(aug_kwargs=dict(zoom_out_mean_pad=case == "mean"))
        pf.aug_kwargs = dict(zoom_out_mean_pad=case != "mean")
        pf._reads = g._ResolvedReads(None, None, 4, rollout_aug=True)
        ids = torch.from_numpy(pf._reads._reserve([0]*b, [11, 11] if case == "starved" else list(range(11, 11+b)))) << 32
        batch = g.data.VOSBatch(frames, y[:, 0, :1], y[:, :, :1], valid, present[..., 0], ign, torch.ones(b),
            ids, target_masks_k=y, prompt_masks_k=y[:, 0], valid_objects=objects, present_masks_k=present,
            distractor_mask=dist)
        with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", return_value=(batch, None, None)):
            pf._run_gpu_aug_from_tensors(rgb, packed, valid, ip, ds_ids_g=ids,
                                         obj_valid_g=original if case == "starved" else objects, has_ignore=has_ignore)
        pf._finish_batch(batch)
        if sweep:
            assert ign[0, 11, 0][exposed].all() and batch.valid_frame_mask[0, 11]
        elif case.startswith("twin"):
            assert ign[0, 9, 0, 7, 13] and ign[0, 10, 0, 15, 11]
            assert not batch.unknown_void_frames[0, 9:11].any()
        elif case == "feather":
            assert ign[0, 7, 0, 15, 15] and ign[0, 8, 0, 5, 15] and not ign[0, 8, 0, 15, 15]
        elif case == "starved":
            view = g.stage3_view(batch, rollout_chunks=3)
            assert batch.valid_objects[0].tolist() == view.valid_objects[0].tolist() == [True, False]
            assert batch.unknown_void_frames[0, 7] and not view.supervise_frame_mask[0, 7]
            return
        elif case == "occluders":
            assert ign[0, 7:9, 0][exposed].all() and batch.valid_frame_mask[0, 7:9].all()
        elif case == "boundary":
            assert ign[0, 7:9, 0, :, 174][exposed].all() and not ign[0, 8, :, :, 175:].any()
        elif case == "copy":
            assert batch.unknown_void_frames.nonzero().tolist() == [[0, 7]]
            assert not batch.distractor_mask[0, 7].any() and not batch.target_vanished[0, 7]
            assert not g.stage3_view(batch, rollout_chunks=3).supervise_frame_mask[0, 7]
            assert ign[0, 9, 0, 15, 14] and not batch.distractor_mask[0, 9, 0, 15, 14]
            assert not ign[0, 9, 0, 15, 16] and batch.distractor_mask[0, 9, 0, 15, 16]
        elif case.startswith("box"):
            assert ign[0, 5, 0, 4:6, 12:20].all() and not ign[0, 5, 0, 6, 12:20].any()
            assert ign[0, 7, 0, :2, 8:16].all()
        else:
            assert ign[0, 7, 0][exposed].all()
            assert ign[0, 7].sum() == (80 if case == "pan" else 0)
            assert ign[0, 8, 0, 16:20, -10:].all() == (case == "pan")
        assert not (batch.distractor_mask & ign).any()
        assert batch.valid_frame_mask[0, 7] == (case != "copy")


def test_rollout_native_rejected_paste_and_box_feather():
    _run_interpreted(_native_rejected_paste_and_box_feather)


def _native_rejected_paste_and_box_feather():
    import threading

    aug = g.aug
    b, k, t, h = 2, 2, 48, 32
    sc = aug._VOSAugScratch(torch.device("cpu"))
    sc.ensure(b, k, t)
    sc.t_src[:b] = torch.arange(t)
    sc.src_b[:b] = torch.arange(b)[:, None]
    sc.valid_tmp.fill_(1)
    sc.flags.zero_()
    sc.ov_cnt.zero_()
    sc.ov_meta.zero_()
    sc.pix_cnt.zero_()
    sc.m_base[:] = torch.tensor([1., 0., 0., 0., 1., 0.])
    sc.m_eff.copy_(sc.m_base)
    original = torch.tensor([[True, False], [True, False]])
    sc.obj_valid_pre.flatten()[:b*k] = original.flatten().int()
    probs = torch.zeros(32)
    probs[18], probs[22] = 8, .75
    draws = torch.full((b, aug.N_CLIP_RAND), .5)
    draws[1, 50] = 1.
    aug._plan_paste_overlays_kernel[(b,)](
        sc.t_src, sc.m_base, sc.flags, probs, draws, torch.zeros(b, t, aug.N_FRAME_RAND),
        sc.ov_cnt, sc.ov_meta, sc.obj_valid_pre, b, k, t, False, False)
    assert sc.ov_cnt[0, 7] == 1 and sc.ov_meta[0, 7, 0, 12] == 1
    # Only interpret the prompt and the affected propagation tiles.
    sc.ov_cnt[0, 1:7] = sc.ov_cnt[0, 8:] = 0
    sc.flags[1, 7:9] = aug.FLAG_OCC_BOX | aug.FLAG_OCC_BOX_SAME_BG
    sc.occ_box[1, 7, :4] = torch.tensor([4., 27., 4., 27.])
    sc.occ_box[1, 8, :4] = torch.tensor([0., 16., 0., 16.])
    sc.occ_box[1, 7:9, 12] = 1.
    masks = torch.zeros(b, k, t, h, h)
    masks[:, 0, :, 12:20, 12:20] = 1
    masks[:, 0, 8] = 0
    masks[:, 0, 8, :8, :8] = 1
    rgb = (255 * masks[:, 0, ..., None]).byte().repeat(1, 1, 1, 1, 3)
    masks[0, 0, 7] = 0
    masks[0, 0, 7, 13:19, 13:19] = 1
    packed = torch.from_numpy(g.data.pack_bitmasks(masks.numpy()))
    sc.stats_i.reshape(-1, 7)[:b*k*t, 0] = masks.sum((-2, -1)).flatten().long()
    frames = torch.zeros(b, t, 3, h, h)
    y = torch.zeros(b, t, k, h, h)
    ign = torch.zeros(b, t, 1, h, h, dtype=torch.bool)
    meta = (sc.src_b, sc.t_src, sc.m_base, sc.flags, sc.ov_cnt, sc.ov_meta, sc.occ_box, sc.obj_valid_pre)
    strides = (*rgb.stride()[:4], *packed.stride()[:3], 0, 0, 0, 0, *frames.stride()[:4], *y.stride()[:4])
    # Interpreter libdevice lacks rint. All coordinates here are integral.
    with patch.object(aug._libdevice, "rint", lambda x: g.tl.floor(x + .5)):
        aug._launch_overlay_writers(rgb, packed, packed, packed, meta, sc.cj_meta, sc.mean_rgb, frames,
            frames, y, ign, None, sc.pix_cnt, (t, h, h, h//8, h, h), strides, k=k, has_ign=False,
            write_ign=True, has_dist_in=False, write_dist=False, is_down=False, out_dtype_code=0,
            minus1_1=True, blur_fp32=False)
        valid = torch.empty(b, t, dtype=torch.bool)
        objects = torch.empty_like(original)
        present = torch.empty(b, t, k, dtype=torch.bool)
        aug._post_stage1_finalize_kernel[(b,)](sc.valid_tmp, sc.flags, sc.obj_valid_pre, sc.pix_cnt, probs,
            valid, objects, present, sc.morph_cnt, sc.ppd_minmax, sc.ppd_cnt, b, k, t, False)
        assert not objects[0, 1] and y[0, 7, 1].sum() == 36
        aug._zero_invalid_k_slots_kernel[(4, b*t*k)](y, sc.obj_valid_pre, objects, t, k, h, h, *y.stride()[:4], 256)
        assert not y[0, 7].any() and ((frames[0, 7, :1] > 0) & ~ign[0, 7]).sum() == 36
        residual = frames[1, 8, :1] > -.999
        assert residual.sum() == 28 and not ign[1, 8][residual].any()
        clean_ignore = ign[1, 7].clone()
        pf = object.__new__(g._GuardedPrefetcher)
        pf._rollout_aug = pf.training = pf.augment = True
        pf._aug_rng_lock = threading.RLock()
        pf._triton_aug_scratch = sc
        pf._copy_stream = SimpleNamespace(record_event=lambda: None)
        pf.get_target_size = lambda: None
        pf.multi_obj_k = k
        pf._reads = g._ResolvedReads(None, None, 4, rollout_aug=True)
        slots = pf._reads._reserve([0, 0], [11, 11])
        ids = torch.from_numpy(slots) << 32
        batch = g.data.VOSBatch(frames, y[:, 0, :1], y[:, :, :1], valid, present[..., 0], ign, torch.ones(b),
            ids, target_masks_k=y, prompt_masks_k=y[:, 0], valid_objects=objects, present_masks_k=present)
        with patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", return_value=(batch, None, None)):
            pf._run_gpu_aug_from_tensors(rgb, packed, valid, ds_ids_g=ids, obj_valid_g=original)
        assert batch.rollout_mo_void[0, 7] and not batch.valid_frame_mask[0, 7] and not batch.target_vanished[0, 7]
        assert batch.ignore_pixel_mask[1, 8][residual].all()
        assert torch.equal(batch.ignore_pixel_mask[1, 7], clean_ignore) and batch.valid_frame_mask[1, 7]


@pytest.mark.parametrize("seed,lo,hi,ignored,void", [
    (4, 44, 52, True, True), (4, 44, 52, False, False), (4, 0, 8, False, True),
    (5, 6, 26, False, True), (5, 3, 11, False, False), (5, 3, 11, True, True),
])
def test_rollout_cpu_box_and_pan_support(seed, lo, hi, ignored, void):
    h = 96 if seed == 4 else 32
    masks = torch.zeros(1, 48, h, h)
    masks[:, :, lo:hi, lo:hi] = 1
    ignore = torch.zeros_like(masks, dtype=torch.bool)
    if ignored:
        region = slice(12, 20) if seed == 4 else slice(20, 26)
        ignore[:, :, region, region] = True
    if seed == 4:
        ignore[:, :, 80:82, 80:82] = True
    rgb = ((masks.bool() | ignore).byte() * 255)[..., None].repeat(1, 1, 1, 1, 3)
    valid = torch.ones(1, 48, dtype=torch.bool)
    result, lost = g._augment_cpu(rgb, masks, valid, ignore, rollout_aug=True,
        generator=torch.Generator().manual_seed(seed), hflip_prob=0., affine_prob=0., color_jitter_prob=0.,
        occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4, zoom_out_mean_pad=False,
        rgb_norm="minus1_1", dtype=torch.float32)
    run = slice(5, 9) if seed == 4 else slice(40, 44)
    expected = valid.clone()
    expected[:, run] = not void
    assert torch.equal(result[2], expected) and not lost.any()
    if seed == 4:
        assert result[3][0, run, 0, 80:82, 80:82].all()
        if lo == 0:
            assert ((result[0][0, run, 0, :8, :8] > -.999).sum((-2, -1)) == 28).all()
        if ignored:
            assert (result[0][0, run, 0, 44:52, 44:52] > .99).all()


@pytest.mark.parametrize("mode,seed,donor_frame,recipient_frame", [
    ("copy", 0, 7, 7), ("distinct", 0, 7, 7), ("sweep", 5, 41, 41),
    ("fallback", 5, 0, 41), ("cut", 0, 14, 14), ("box", 3, 21, 21), ("legacy", 3, 21, 21),
    ("two_hop", 0, 7, 7), ("three_hop", 2, 30, 30),
])
@pytest.mark.parametrize("ignored", [False, True, "partial"])
def test_rollout_cpu_bad_donor(mode, seed, donor_frame, recipient_frame, ignored):
    b = {"two_hop": 3, "three_hop": 4}.get(mode, 2)
    masks = torch.zeros(b, 48, 32, 32)
    masks[:, :, 8:24, 8:24] = 1
    if mode == "fallback":
        masks[1, 41:45] = 0
    rgb = torch.arange(b, dtype=torch.uint8)[:, None, None, None, None].expand(b, 48, 32, 32, 3).contiguous()
    valid = torch.ones(b, 48, dtype=torch.bool)
    ignore = torch.zeros_like(masks, dtype=torch.bool)
    if ignored == "partial":
        ignore[-1, donor_frame, 7:25, 7:25] = True
        rgb[-1, donor_frame, 8:24, 8:24] = 255
    elif ignored:
        ignore[-1, donor_frame] = True
    else:
        valid[-1, donor_frame] = False
    options = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., b1_paste_to_distractor=True,
                   return_distractor=True, occ_min_frames=4, occ_max_frames=4)
    if mode == "copy" or b > 2:
        options.update(copy_paste_prob=1.)
    if mode == "distinct" or b > 2:
        options.update(b1_longstride_prob=1., b1_dist_paste_prob=1., b1_occ_prob=0.)
        if mode == "three_hop":
            options["b1_occ_prob"] = 1.
    elif mode != "copy":
        options.update(occ_aug_prob=1., occ_aug_v2=mode != "legacy")
    result, lost = g._augment_cpu(rgb, masks, valid, ignore, rollout_aug=True,
                                  generator=torch.Generator().manual_seed(seed), **options)
    assert not result[2][0, recipient_frame] and not result[4][0, recipient_frame].any()
    assert not lost[0, recipient_frame] and result[2][0, 1]
    if mode == "fallback":
        assert not result[2][0, 41:45].any()
    if mode == "copy" and ignored == "partial":
        ignore[-1, donor_frame] = False
        ignore[-1, donor_frame, :2, :2] = True
        control, _ = g._augment_cpu(rgb, masks, valid, ignore, rollout_aug=True,
                                    generator=torch.Generator().manual_seed(seed), **options)
        assert control[2][0, donor_frame] and control[4][0, donor_frame].sum() == 144
        assert torch.equal(result[0], control[0])


@pytest.mark.parametrize("mean", [False, True])
def test_rollout_cpu_pan_skipped_b1(mean):
    masks = torch.zeros(1, 48, 32, 32)
    masks[:, :, 2:10, 2:10] = 1
    ignore = torch.zeros_like(masks, dtype=torch.bool)
    ignore[:, :, 26:, 26:] = True
    rgb = (255 * ignore.byte())[..., None].repeat(1, 1, 1, 1, 3)
    valid = torch.ones(1, 48, dtype=torch.bool)
    result, lost = g._augment_cpu(rgb, masks, valid, ignore, rollout_aug=True,
        generator=torch.Generator().manual_seed(5), hflip_prob=0., affine_prob=0., color_jitter_prob=0.,
        occ_aug_prob=1., occ_aug_v2=True, occ_min_frames=4, occ_max_frames=4, zoom_out_mean_pad=mean,
        b1_longstride_prob=.25, rgb_norm="minus1_1", dtype=torch.float32)
    expected = valid.clone()
    expected[:, 20:24] = mean
    assert torch.equal(result[2], expected) and not lost.any()
    exposed = (result[0][:, 20:24, :1] > .99) & ~result[3][:, 20:24]
    assert (exposed.sum((2, 3, 4)) == (0 if mean else 315)).all()


def test_rollout_cpu_two_hop_recording(tmp_path):
    path = g._fixture(tmp_path, 32, 8, rollout_chunks=3)
    _swap_fixture_rows(path, 4, 32, 48)
    masks = g.np.zeros((8, 48, 32, 32), dtype=g.np.uint8)
    masks[:, :, 8:24, 8:24] = 1
    g.data.pack_bitmasks(masks).tofile(tmp_path / "shard_0000" / "masks.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
    assert ds.recording_keys[0] == ds.recording_keys[2] != ds.recording_keys[1]
    loader = g.data.DistributedVOSLoader(ds, 3, shuffle=False)
    options = dict(hflip_prob=0., affine_prob=0., color_jitter_prob=0., copy_paste_prob=1.,
                   b1_longstride_prob=1., b1_dist_paste_prob=1., b1_occ_prob=0., b1_paste_to_distractor=True)
    with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, n_slots=2, aug_kwargs=options) as pf:
        pf._aug_rng.manual_seed(0)
        batch = pf.next_batch()
    assert batch.unknown_void_frames[0, 7] and not batch.valid_frame_mask[0, 7]
    assert not batch.distractor_mask[0, 7].any() and batch.valid_frame_mask[0, 10]


def test_rollout_concurrent_scratch_reset(tmp_path):
    _run_interpreted(_concurrent_scratch_reset, str(g._fixture(tmp_path, 16, 4, rollout_chunks=3)))


def _concurrent_scratch_reset(path):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    b, t = 2, 48
    valid = torch.ones(b, t, dtype=torch.bool)
    rgb = torch.zeros(b, t, 16, 16, 3, dtype=torch.uint8)
    for setter, value in (("set_target_size", 16), ("set_batch_size", 4)):
        ds = g.data.VOSMemmapDataset(path, load_siblings=False, long_window_prob=0.)
        loader = g.data.DistributedVOSLoader(ds, 2, shuffle=False)
        flushed, drawing, reset = (threading.Event() for _ in range(3))
        with g._GuardedPrefetcher(loader, "cpu", rollout_aug=True, n_slots=2, target_hw=32) as pf, \
                ThreadPoolExecutor(1) as pool:
            flush = pf.flush_gpu_queue

            def after_flush(**kwargs):
                result = flush(**kwargs)
                flushed.set()
                assert drawing.wait(10)
                return result

            class ObservedLock(type(threading.RLock())):
                def __enter__(self):
                    if drawing.is_set() and not self._is_owned():
                        reset.set()
                    return super().__enter__()

            pf._aug_rng_lock = ObservedLock()
            pf._triton_aug_scratch = g.aug._VOSAugScratch(torch.device("cpu"), max_hw=32)
            pf._mark_vanished = lambda batch, *args: setattr(batch, "target_vanished", torch.zeros_like(valid))

            def native(self, *args):
                if setter == "set_target_size":
                    assert self._triton_aug_scratch is None
                sc = g.aug._VOSAugScratch(torch.device("cpu"))
                sc.ensure(b, 1, t)
                sc.t_src[:b] = torch.arange(t)
                sc.src_b[:b] = torch.arange(b)[:, None]
                sc.ov_cnt.zero_()
                sc.ov_cnt[0, 7] = 1
                sc.ov_meta.zero_()
                sc.ov_meta[0, 7, 0, 6:8] = torch.tensor([1., 7.])
                sc.stats_i.fill_(1)
                sc.flags.zero_()
                self._triton_aug_scratch = sc
                drawing.set()
                # Target changes invalidate before flushing. Batch changes
                # reach the native post-flush reset while this draw is live.
                if setter == "set_target_size":
                    pending.result(timeout=10)
                else:
                    assert reset.wait(10) and not pending.done()
                assert self._triton_aug_scratch is sc
                return SimpleNamespace(frames=rgb.movedim(-1, 2), valid_frame_mask=valid, present_mask=valid,
                                       dataset_ids=torch.zeros(b, dtype=torch.long)), None, None

            with patch.object(pf, "flush_gpu_queue", after_flush), \
                    patch.object(g.data.AsyncVOSBatchPrefetcher, "_run_gpu_aug_from_tensors", native):
                pending = pool.submit(getattr(pf, setter), value)
                assert flushed.wait(10)
                with patch.object(pf, "_copy_stream", SimpleNamespace(record_event=lambda: None, synchronize=lambda: None)):
                    batch, _, _ = pf._run_gpu_aug_from_tensors(rgb, None, valid)
                    pending.result(timeout=10)
            assert batch.rollout_mo_void.nonzero().tolist() == [[0, 7]]
            assert not batch.valid_frame_mask[0, 7]


@pytest.mark.parametrize("affine", [False, True])
def test_rollout_cpu_bilinear_ignore_provenance(affine):
    masks = torch.zeros(2, 48, 32, 32)
    masks[:, :, 8:24, 8:24] = 1
    ignore = torch.zeros_like(masks, dtype=torch.bool)
    if affine:
        ignore[1, 7, 15, 15] = True
    else:
        ignore[0, 7, 10, 12] = True
    rgb = (ignore.byte() * 255)[..., None].repeat(1, 1, 1, 1, 3)
    valid = torch.ones(2, 48, dtype=torch.bool)
    result, _ = g._augment_cpu(rgb, masks, valid, ignore, rollout_aug=True,
        generator=torch.Generator().manual_seed(3 if affine else 0), hflip_prob=0., affine_prob=float(affine),
        color_jitter_prob=0., copy_paste_prob=1., b1_paste_to_distractor=True, return_distractor=True,
        rgb_norm="minus1_1", dtype=torch.float32)
    frames, _, supervised, ignored, dist = result
    intensity = (frames[0, 7, 0] + 1) / 2
    if affine:
        assert (intensity > 0).sum() == 6
        assert not supervised[0, 7] and not dist[0, 7].any()
    else:
        assert intensity[10, 12].item() == pytest.approx(5/9)
        assert supervised[0, 7] and ignored[0, 7, 0, 10, 12] and not dist[0, 7, 0, 10, 12]


@pytest.mark.parametrize("chunks,size", [(3, 512), (4, 1024)])
@pytest.mark.parametrize("infer", [True, False])
def test_g79_auto_adapter(chunks, size, infer):
    loader = SimpleNamespace(batch_size=1, dataset=SimpleNamespace(t_len=chunks*16, height=size, width=size))
    settings = {} if infer else dict(rollout_chunks=chunks, target_hw=size)
    pf = SimpleNamespace(is_cuda=False, get_aug_probs=dict, get_long_window_config=dict)
    with (g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks="auto") as bridge,
          patch.object(g, "_GuardedPrefetcher", return_value=pf) as factory):
        adapter = g.G67Stage3AsyncPrefetchAugAdapter(loader, "cpu", bridge=bridge, _factory=factory, **settings)
        assert adapter.rollout_chunks == chunks
        assert factory.call_args.kwargs["target_t_len"] == chunks * 16
        assert factory.call_args.kwargs["target_hw"] == size
        batch = _batch()
        for name in ("frames", "target_masks", "target_masks_k", "valid_frame_mask", "present_mask"):
            setattr(batch, name, torch.cat([getattr(batch, name)] * chunks, dim=1))
        assert g.stage3_view(batch, rollout_chunks=bridge.rollout_chunks).rollout_chunks == chunks
        bridge._rollout_graph = True
        bridge.stats.update(train_replays=2, train_captures=2, rollout_chunks=2*chunks,
                            prefix_calls=4*chunks, stem_calls=2*(2*chunks-1))
        before = dict(train_captures=2)
        with patch.dict(bridge._training_plans, {512: object(), 1024: object()}):
            assert g._check_replays(bridge, before, 2)["teacher_chunks"] == chunks
            bridge.stats["rollout_chunks"] += 1
            with pytest.raises(RuntimeError, match="rollout"):
                g._check_replays(bridge, before, 2)


def test_g79_auto_adapter_requires_unambiguous_geometry():
    dataset = SimpleNamespace(t_len=65, height=512, width=1024)
    loader = SimpleNamespace(batch_size=1, dataset=dataset)
    bridge = SimpleNamespace(rollout_chunks=(3, 4), student=SimpleNamespace(config=SimpleNamespace(img_size=1024)))
    adapter = g.G67Stage3AsyncPrefetchAugAdapter
    for length in (16, 49, 65, 80, None):
        dataset.t_len = length
        with pytest.raises(ValueError, match="specify rollout_chunks"):
            adapter(loader, "cpu", bridge=bridge)
    dataset.t_len = 64
    for chunks in (1, "auto", (3, 4)):
        with pytest.raises(ValueError, match="rollout_chunks"):
            adapter(loader, "cpu", bridge=bridge, rollout_chunks=chunks)
    with pytest.raises(ValueError, match="specify target_hw"):
        adapter(loader, "cpu", bridge=bridge)
    with patch.object(g, "_GuardedPrefetcher", return_value=SimpleNamespace(
            is_cuda=False, get_aug_probs=dict, get_long_window_config=dict)) as factory:
        adapter(loader, "cpu", bridge=bridge, rollout_chunks=3, target_hw=512, _factory=factory)
        assert factory.call_args.kwargs["target_hw"] == 512
        assert factory.call_args.kwargs["target_t_len"] == 48


@pytest.mark.parametrize("chunks", [3, 4])
def test_g79_cached_fp8_rollout_replays(chunks):
    steps = 2
    before = dict(train_captures=1, train_replays=4, stem_calls=9, prefix_calls=12, rollout_chunks=6)
    stats = dict(before, train_replays=4+steps, stem_calls=9+chunks*steps,
                 prefix_calls=12+2*chunks*steps, rollout_chunks=6+chunks*steps, stair_fallback=0)
    bridge = SimpleNamespace(stats=stats, rollout_chunks=(3, 4), teacher_mode="fp8_fast",
                             hard_gt_only=False, _rollout_graph=True)
    assert g._check_replays(bridge, before, steps)["teacher_replays"] == chunks*steps
    bridge._training_plan = SimpleNamespace(chunks=chunks, counts={"cached_rollout_steps": 1})
    assert g._check_replays(bridge, before, steps)["teacher_chunks"] == chunks
    stats["stem_calls"] = 9 + (2*chunks-1)*steps
    with pytest.raises(RuntimeError, match="teacher calls"):
        g._check_replays(bridge, before, steps)
    # An FP8 preference can still record the native route.
    bridge._training_plan.counts.clear()
    assert g._check_replays(bridge, before, steps)["teacher_chunks"] == chunks


def _g80_host_batch(loader):
    """Decode the native K=3 host draw independently of the device writer."""
    ds = loader.dataset
    b, t, h, w = loader.batch_size, ds.t_len, ds.height, ds.width
    slot = g.data._HostSlot(b, t, h, w, pin=False, multi_obj_k=3, load_distractors=True)
    inputs = (slot.rgb, slot.masks_p, slot.valid, slot.present, slot.ignore_p, slot.weights, slot.ds_ids)
    has_dist = []
    has_ignore = loader.fill_host_buffers(
        loader.next_indices(), *(v.numpy() for v in inputs), target_t_len=t, multi_obj_k=3,
        obj_valid_buf=slot.obj_valid.numpy(), distractor_buf=slot.distractor_p.numpy(),
        has_distractor_out=has_dist, long_window_prob=0.)
    assert has_ignore
    return _decode_k3_host_slot(slot, w, has_dist[0]), slot.masks_p


def _decode_k3_host_slot(slot, w, has_dist):
    unpack = g.data.unpack_bitmasks_torch
    masks = unpack(slot.masks_p, w).transpose(1, 2).bool()
    present = slot.present.transpose(1, 2).bool()
    ignore = unpack(slot.ignore_p, w).bool().unsqueeze(2)
    dist = unpack(slot.distractor_p, w).bool().unsqueeze(2) if has_dist else torch.zeros_like(ignore)
    rgb = slot.rgb.permute(0, 1, 4, 2, 3).float() / 127.5 - 1
    batch = g.data.VOSBatch(
        rgb, masks[:, 0, :1], masks[:, :, :1], slot.valid.bool(), present[:, :, 0], ignore,
        slot.weights, slot.ds_ids, distractor_mask=dist, prompt_masks_k=masks[:, 0].float(),
        target_masks_k=masks, valid_objects=slot.obj_valid.bool(), present_masks_k=present)
    return batch


@pytest.mark.parametrize("chunks", [1, 3, 4])
@pytest.mark.parametrize("objects", [2, 3])
def test_g80_k3_fixture_and_adapter(tmp_path, chunks, objects):
    t = 16 * chunks
    path = g._fixture(tmp_path, 64, 2*objects, rollout_chunks=chunks, objects=objects)
    assert g._G65_SHA256 == g.g65._sha(g.g65._MODULE)

    def host_factory(loader, device, **options):
        # Multi-object PR-2K augmentation is CUDA-only. Keep the actual loader
        # and adapter, replacing just the device prefetcher with a host draw.
        assert loader.multi_obj_k == options["multi_obj_k"] == 3
        assert options["target_t_len"] == t and options["gpu_aug_backend"] == "triton"
        batch, packed = _g80_host_batch(loader)
        return SimpleNamespace(loader=loader, is_cuda=False, get_aug_probs=dict, get_long_window_config=dict,
                               next_batch=lambda: batch, packed=packed)

    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(),
            rollout_chunks=1 if chunks == 1 else "auto") as bridge:
        adapter = g.wrap_g65_with_async_prefetch_augs(
            bridge, path, device="cuda", batch_size=2, multi_obj_k=3, _factory=host_factory,
            shuffle=False, long_window_prob=0., num_threads=1, target_hw=64)
        try:
            batch = adapter.prefetcher.next_batch()
            expected = torch.tensor([[True, True, objects == 3]] * 2)
            assert torch.equal(batch.valid_objects, expected)
            assert batch.target_masks_k.shape == (2, t, 3, 64, 64)
            assert batch.prompt_masks_k.shape == (2, 3, 64, 64)
            assert torch.equal(batch.present_masks_k, expected[:, None].expand(-1, t, -1))
            assert torch.equal(batch.present_masks_k, batch.target_masks_k.any((-2, -1)))
            assert batch.target_masks_k.sum(2).max() == 1
            pf = object.__new__(g._GuardedPrefetcher)
            pf.multi_obj_k, pf.training, pf._triton_aug_scratch = 3, False, None
            packed = adapter.prefetcher.packed
            pf._mark_vanished(batch, packed, 2, t, 64, 64)
            assert not batch.target_vanished.any()
            batch.distractor_mask.fill_(True)
            view = next(adapter)
            assert view.rollout_chunks == chunks and view.valid_objects.shape == (2, 3)
            assert torch.equal(view.valid_objects, expected)
            assert torch.equal(view.prompt, batch.prompt_masks_k)
            assert torch.equal(view.target_masks, batch.target_masks_k)
            assert torch.equal(view.ignore_pixel_mask, batch.ignore_pixel_mask.expand_as(view.target_masks))
            assert torch.equal(view.distractor_mask, ~(batch.ignore_pixel_mask | view.target_masks.any(2, True)))
            # Erase only the third output mask, leaving the source packed bits intact.
            batch.target_masks_k[1, -1, 2].zero_()
            pf._mark_vanished(batch, packed, 2, t, 64, 64)
            view = g.stage3_view(batch, rollout_chunks=chunks)
            assert view.target_vanished.shape == (2, t)
            assert view.target_vanished.nonzero().tolist() == ([[1, t-1]] if objects == 3 else [])
            assert not view.supervise_frame_mask[view.target_vanished].any()
        finally:
            adapter.prefetcher.loader.close()


@gpu
def test_g80_k3_sm103_rollout_aug_cpu_parity(tmp_path):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 12, rollout_chunks=3, objects=3)
    # A guaranteed flip exercises packed reads and output ordering without
    # depending on the GPU and CPU random generators producing identical draws.
    probs = dict(g._BASE_TRITON, camera_affine_prob=0., scale_jitter_prob=0.,
                 frame_photo_drift_prob=0., frame_blur_prob=0.)
    with g.build_g67_stage3_prefetch_aug_loader(
            path, device, batch_size=2, multi_obj_k=3, rollout_chunks=3, rollout_aug=True,
            shuffle=False, long_window_prob=0., seed=80, num_threads=1, gpu_queue_depth=1,
            dtype=torch.float32, aug_kwargs=dict(hflip_prob=1., affine_prob=0., color_jitter_prob=0.),
            **probs) as adapter:
        actual = adapter.prefetcher.next_batch()
        assert adapter.prefetcher._triton_aug_scratch is not None
        view = g.stage3_view(actual, rollout_chunks=3)
    ds = g.data.VOSMemmapDataset(path, load_siblings=True, enforce_cleanroom=True)
    loader = g.data.DistributedVOSLoader(ds, 2, seed=80, shuffle=False, num_threads=1, multi_obj_k=3)
    try:
        ref, _ = _g80_host_batch(loader)
    finally:
        loader.close()
    assert actual.valid_objects.all() and not view.target_vanished.any()
    assert torch.equal(actual.present_masks_k.cpu(), ref.present_masks_k)
    assert torch.equal(actual.valid_objects.cpu(), ref.valid_objects)
    assert torch.equal(view.prompt.cpu(), ref.prompt_masks_k.flip(-1))
    assert torch.equal(view.target_masks.cpu(), ref.target_masks_k.flip(-1))
    assert torch.equal(view.ignore_pixel_mask.cpu(), ref.ignore_pixel_mask.flip(-1).expand_as(ref.target_masks_k))
    assert torch.equal(view.distractor_mask.cpu(), ref.distractor_mask.flip(-1))
    torch.testing.assert_close(view.frames.cpu(), ref.frames.flip(-1), atol=2e-5, rtol=0.)


def test_g80_k3_strided_visibility_cpu():
    _run_interpreted(_g80_visibility)


def _g80_visibility():
    b, k, t = 2, 3, 48
    packed = torch.zeros(b, k, t, 8, 2, dtype=torch.uint8)
    packed[:, 2, [7, 23, 39], 4, 1] = 255
    stats = torch.zeros(b, k, t, 7, dtype=torch.int64)
    stats[..., 0] = packed.any((-2, -1))
    base = torch.tensor([1., 0., 0., 0., 1., 0.]).repeat(b, t, 1)
    base[:, [7, 23], 2] = 5.  # cropped out, while 39 remains in the base view
    sc = SimpleNamespace(stats_i=stats, m_base=base, t_src=torch.arange(t, dtype=torch.int32).repeat(b, 1))
    present = torch.zeros(b, k, t, dtype=torch.bool)
    present[:, 2, 23] = True
    objects = torch.tensor([[True, True, True], [True, True, False]]).T.contiguous().T
    batch = SimpleNamespace(frames=torch.zeros(b, t, 3, 4, 8), present_masks_k=present.transpose(1, 2),
                            valid_objects=objects, valid_frame_mask=torch.ones(b, t, dtype=torch.bool))
    pf = object.__new__(g._GuardedPrefetcher)
    pf.multi_obj_k, pf.training, pf.augment = k, True, True
    pf._mark_vanished(batch, packed, b, t, 8, 16, sc)
    assert batch.target_vanished.nonzero().tolist() == [[0, 7]], batch.target_vanished.nonzero()


def test_g81_g65_sha_and_bridge_options():
    assert g._G65_SHA256 == g.g65._sha(Path(g.g65.__file__))
    loader = dict(teacher_hflip_tta=True, rollout_chunks=3)
    assert g._bridge_options(loader)["teacher_hflip_tta"] is True
    assert loader == {"rollout_chunks": 3}


@pytest.mark.parametrize("chunks", [1, 3])
def test_g81_dual_resolution_replays_require_warmed_resident_plans(chunks):
    plans = {size: SimpleNamespace(inputs=(torch.empty(1, size),)) for size in (512, 1024)}
    before = dict(train_captures=2, train_replays=4, captures=2 if chunks == 1 else 0, replays=4)
    stats = dict(before, train_replays=6, replays=6 if chunks == 1 else 4, stair_fallback=0,
                 rollout_chunks=2*chunks, prefix_calls=4*chunks, stem_calls=2*(2*chunks-1))
    bridge = SimpleNamespace(stats=stats, accelerated=True, rollout_chunks=chunks, _rollout_graph=True,
                             hard_gt_only=False, _training_plan=plans[1024], _training_plans=plans,
                             _max_graph_shapes=2)
    assert g._check_replays(bridge, before, 2)["graph_replays"] == 2
    with patch.dict(stats, train_captures=3), pytest.raises(RuntimeError, match="replays?"):
        g._check_replays(bridge, before, 2)
    with patch.dict(before, train_captures=0), patch.dict(stats, train_captures=0), pytest.raises(RuntimeError):
        g._check_replays(bridge, before, 2)
    if chunks == 1:
        with patch.dict(stats, captures=3), pytest.raises(RuntimeError, match="static replay"):
            g._check_replays(bridge, before, 2)
    with patch.object(bridge, "_max_graph_shapes", 1), pytest.raises(RuntimeError):
        g._check_replays(bridge, before, 2)
    with patch.dict(plans, clear=True), pytest.raises(RuntimeError):
        g._check_replays(bridge, before, 2)


@pytest.mark.parametrize("size,batch,chunk", [(512, 3, 3), (1024, 2, 2), (1024, 4, 1), (512, 6, 2)])
@pytest.mark.parametrize("enabled", [False, True])
def test_g81_teacher_replays_and_shared_view_final_shard(size, batch, chunk, enabled):
    # Only the width selects the teacher cap. Keep CPU fixtures one row high.
    x = torch.arange(batch*size, dtype=torch.float32).view(batch, 1, 1, 1, size).expand(-1, 16, 3, -1, -1)
    p = torch.zeros(batch, 1, 1, size)
    p[1:, 0, 0, 0] = 1
    view = g.Stage3View(x, p, torch.zeros(batch, 16, 1, 1, size))
    before = dict(train_captures=1, captures=1, train_replays=1, replays=2)
    shards = batch // chunk
    expected = 2 * shards * (1 + enabled)
    stats = dict(before, train_replays=3, replays=2+expected, stair_fallback=0)
    bridge = SimpleNamespace(stats=stats, rollout_chunks=1, accelerated=True, teacher_hflip_tta=enabled,
                             hard_gt_only=False, _training_plan=SimpleNamespace(inputs=view),
                             _prepare_chunk=g.g65._prepare_chunk)
    report = g._check_replays(bridge, before, 2)
    assert report["teacher_chunks"] == shards and report["teacher_replays"] == expected
    x, p, obj, _ = view.prepare(bridge)
    if enabled:
        x, p = x.flip(-1), p.flip(-1)
    bridge._plan = SimpleNamespace(inputs=(x[-chunk:], p[-chunk:], obj[-chunk:]))
    assert g._shared_view_delta(bridge, view) == 0
    if shards > 1:
        bridge._plan.inputs = (x[:chunk], p[:chunk], obj[:chunk])
        with pytest.raises(RuntimeError, match="views differ"):
            g._shared_view_delta(bridge, view)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("hard", [False, True])
def test_g81_single_replays_and_last_view(enabled, hard):
    x, p, y = g.g65.g62.procedural_batch(1, 64, 2)
    view = g.Stage3View(x, p, y)
    before = dict(train_captures=1, train_replays=2, replays=4)
    steps = 3
    expected = 0 if hard else steps*(1 + enabled)
    stats = dict(before, train_replays=2+steps, captures=int(not hard), replays=4+expected, stair_fallback=0)
    bridge = SimpleNamespace(stats=stats, rollout_chunks=1, accelerated=True, teacher_hflip_tta=enabled,
                             hard_gt_only=hard, _training_plan=SimpleNamespace(inputs=view),
                             _prepare_chunk=g.g65._prepare_chunk)
    report = g._check_replays(bridge, before, steps)
    assert report["teacher_replays"] == expected and report["graph_replays"] == steps
    assert report["teacher_chunks"] == int(not hard)
    with patch.dict(stats, replays=stats["replays"]+1), pytest.raises(RuntimeError, match="teacher replays"):
        g._check_replays(bridge, before, steps)
    x, p, obj, _ = view.prepare(bridge)
    bridge._plan = SimpleNamespace(inputs=(x.flip(-1), p.flip(-1), obj) if enabled else (x, p, obj))
    assert g._shared_view_delta(bridge, view) == 0
    if not hard:
        bridge._plan.inputs = (x, p, obj) if enabled else (x.flip(-1), p.flip(-1), obj)
        with pytest.raises(RuntimeError, match="views differ"):
            g._shared_view_delta(bridge, view)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_g81_rollout_replays(enabled, cached):
    steps, chunks = 2, 3
    before = dict(train_captures=1, train_replays=3, stem_calls=15, prefix_calls=18, rollout_chunks=9)
    views = steps*(1 + enabled)
    stats = dict(before, train_replays=3+steps, rollout_chunks=9+steps*chunks, stair_fallback=0,
                 stem_calls=15+(chunks if cached else 2*chunks-1)*views, prefix_calls=18+2*chunks*views)
    plan = SimpleNamespace(chunks=chunks, counts={"cached_rollout_steps": int(cached)})
    bridge = SimpleNamespace(stats=stats, rollout_chunks=chunks, teacher_hflip_tta=enabled, hard_gt_only=False,
                             _rollout_graph=True, _training_plan=plan)
    report = g._check_replays(bridge, before, steps)
    assert report["graph_replays"] == steps and report["teacher_replays"] == chunks*views
    assert report["teacher_chunks"] == chunks
    for key in ("stem_calls", "prefix_calls"):
        with patch.dict(stats, {key: stats[key]-1}), pytest.raises(RuntimeError, match="teacher calls"):
            g._check_replays(bridge, before, steps)


def _g82_loader(root, tracks=3, *, sidecar="native", void=False, workers=1, k=3, chunks=1, length=None, batch_size=1):
    """Put targets, eligible neighbors and ignore in a single little-endian byte."""
    np = g.np
    n, t = 2 * tracks, length or 16 * chunks
    path = g._fixture(root, 32, n, objects=tracks, rollout_chunks=chunks, rollout_frames=length)
    folder = root / "shard_0000"
    masks = np.zeros((n, t, 32, 4), np.uint8)
    for row in range(n):
        masks[row, :, 0, 0] = 1 << (2 * (row % tracks))
    masks.tofile(folder / "masks.bin")
    ignore = np.zeros_like(masks[0])
    ignore[:, 0, 0] = 0x80
    ignore.tofile(folder / "ignore_masks.bin")
    valid = np.ones((n, t), np.uint8)
    valid[0, 3] = 0
    valid.tofile(folder / "valid.bin")
    if void:
        meta = json.loads(path.read_text())
        meta["shards"][0]["clips"][1]["unknown_void_frames"] = [5]
        path.write_text(json.dumps(meta))
    if sidecar != "missing":
        native = np.zeros_like(masks)
        if sidecar == "covered":
            native[:, :, 0, 0] = 0x95  # targets 0, 2, 4 and ignore 7
            native[:, [3, 5], 0, 0] = 0xff
        else:
            native[:, :, 0, 0] = 0xbf  # reserve bit 6 exclusively for the fourth sibling
            native[:, :, 1, 0] = np.arange(1, n+1)[:, None]
            native[:, :, 1, 1] = np.arange(1, t+1)
        idx = np.arange(n, dtype=np.int32)
        if sidecar == "negative":
            idx.fill(-1)
        idx.tofile(folder / "distractor_idx.bin")
        native.tofile(folder / "distractor_masks.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=True, eager_open_mmaps=False)
    loader = g.data.DistributedVOSLoader(ds, n if workers > 1 else batch_size, multi_obj_k=k,
                                         num_threads=workers, shuffle=False, long_window_prob=0.)
    ds.dataset_ids.fill(17)
    return loader


def _g82_fill(loader, fill, positions=None, *, load_dist=True, sampler=None):
    np = g.np
    b, k = loader.batch_size, loader.multi_obj_k
    t = loader.dataset.t_len if positions is None else len(positions)
    slot = g.data._HostSlot(b, t, 32, 32, pin=False, multi_obj_k=k, load_distractors=load_dist)
    inputs = (slot.rgb, slot.masks_p, slot.valid, slot.present, slot.ignore_p, slot.weights, slot.ds_ids)
    # Replay the same PR-2K draw. For index 0 this selects [2, 1, 0] with three
    # tracks (including identity stride), and [2, 1, 0, 3] with four tracks.
    loader._stride_rng = np.random.default_rng(70)
    flags = []
    with patch.object(g.data, "sample_monotonic_frame_indices", return_value=positions) as sample:
        slot.has_ignore = fill(
            np.arange(b), *(v.numpy() for v in inputs), target_t_len=t, multi_obj_k=k,
            obj_valid_buf=None if k == 1 else slot.obj_valid.numpy(),
            distractor_buf=slot.distractor_p.numpy() if load_dist else None,
            has_distractor_out=flags, long_window_prob=float(sampler is not None), long_window_sampler=sampler,
            long_span_stride_prob=float(positions is not None))
        assert sample.call_count == (0 if positions is None or sampler is not None else b)
    slot.has_distractor, = flags
    return slot


def _g82_same_draw(a, b):
    assert (a.has_ignore, a.has_distractor) == (b.has_ignore, b.has_distractor)
    for key in ("rgb", "masks_p", "valid", "present", "obj_valid", "ignore_p", "distractor_p", "weights", "ds_ids"):
        left, right = getattr(a, key), getattr(b, key)
        if left is not None:
            assert left.numpy().tobytes() == right.numpy().tobytes(), key


@pytest.mark.parametrize("bad", [1, "yes", g.np.bool_(True)])
def test_g82_restore_requires_bool(bad):
    for cls, args in ((g.G67Stage3AsyncPrefetchAugAdapter, (None, "cpu")),
                      (g._GuardedPrefetcher, (None, "cpu")), (g._ResolvedReads, (None, None, 1))):
        with pytest.raises(TypeError, match="^restore_native_distractors_k_gt_1 must be bool$"):
            cls(*args, restore_native_distractors_k_gt_1=bad)


@pytest.mark.parametrize("enabled", [False, True])
def test_g82_adapter_forwards_only_to_guarded_prefetcher(tmp_path, enabled):
    def host_init(pf, loader, device, **kwargs):
        assert "restore_native_distractors_k_gt_1" not in kwargs
        pf.loader, pf.is_cuda, pf._long_window_dataset = loader, False, None
        pf.get_aug_probs = pf.get_long_window_config = dict

    options = dict(restore_native_distractors_k_gt_1=True) if enabled else {}
    with closing(_g82_loader(tmp_path)) as loader, patch.object(g, "_verify"), \
            patch.object(g.data.AsyncVOSBatchPrefetcher, "__init__", autospec=True, side_effect=host_init):
        adapter = g.wrap_g65_with_async_prefetch_augs(
            SimpleNamespace(rollout_chunks=1), loader, device="cuda", target_hw=32, lookahead=0, **options)
        pf = adapter.prefetcher
        assert adapter.restore_native_distractors_k_gt_1 is enabled
        assert pf._restore_native_distractors_k_gt_1 is enabled
        assert pf._reads.restore_native_distractors_k_gt_1 is enabled
        slot = _g82_fill(loader, pf._reads.fill)
        assert slot.has_distractor is enabled
        assert slot.ds_ids.tolist() == [17]
        batch = SimpleNamespace(frames=slot.rgb, dataset_ids=slot.ds_ids)
        assert pf._finish_batch(batch) is batch and batch.dataset_ids.tolist() == [17]


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("strided", [False, True])
def test_g82_native_byte_parity(tmp_path, k, strided):
    positions = g.np.arange(0, 16, 2) if strided else None
    with closing(_g82_loader(tmp_path, k=k)) as loader:
        native = _g82_fill(loader, loader.fill_host_buffers, positions)
        assert native.has_distractor is (k == 1)
        assert bool(native.distractor_p.any()) is (k == 1)
        for options in ({}, dict(restore_native_distractors_k_gt_1=(k == 1))):
            reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, **options)
            _g82_same_draw(native, _g82_fill(loader, reads.fill, positions))
            assert not vars(reads._dist_scratch)


@pytest.mark.parametrize("tracks", [1, 2, 3, 4])
def test_g82_packed_union_and_padding(tmp_path, tracks):
    with closing(_g82_loader(tmp_path, tracks)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        slot = _g82_fill(loader, reads.fill)
        assert slot.has_ignore is True and slot.has_distractor is True
        assert slot.ds_ids.tolist() == [17]
        assert slot.valid[0].nonzero().flatten().tolist() == [i for i in range(16) if i != 3]
        n = min(tracks, 3)
        assert slot.obj_valid.tolist() == [[1]*n + [0]*(3-n)]
        assert not slot.masks_p[:, n:].any() and not slot.present[:, n:].any()
        # Slot zero's unique bit identifies the sidecar row independently of G67.
        first = int(slot.masks_p[0, 0, 0, 0, 0]).bit_length() // 2
        if tracks >= 3:
            assert slot.masks_p[0, :, 0, 0, 0].tolist() == [16, 4, 1]
        expected = torch.zeros_like(slot.distractor_p)
        expected[0, :, 0, 0] = {1: 0x3e, 2: 0x3a, 3: 0x2a, 4: 0x6a}[tracks]
        expected[0, :, 1, 0] = first + 1
        expected[0, :, 1, 1] = torch.arange(1, 17)
        expected[:, 3] = 0
        assert torch.equal(slot.distractor_p, expected)
        assert not (slot.distractor_p[:, None] & slot.masks_p).any()
        assert not (slot.distractor_p & slot.ignore_p).any()


@pytest.mark.parametrize("covered", [False, True])
def test_g82_strided_void_tail_and_seeded_permutation(tmp_path, covered):
    with closing(_g82_loader(tmp_path, sidecar="covered" if covered else "native", void=True)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        full = _g82_fill(loader, reads.fill)
        assert full.masks_p[0, :, 0, 0, 0].tolist() == [16, 4, 1]
        assert full.has_distractor is (not covered)
        assert full.ds_ids.item() == 17 | (1 << 37)
        assert (full.valid == 0).nonzero().tolist() == [[0, 3], [0, 5]]
        assert not full.distractor_p[0, [3, 5]].any()
        if covered:
            assert not full.distractor_p.any()
        else:
            assert full.distractor_p[0, 0, 1, 0] == 3
        _g82_same_draw(full, _g82_fill(loader, reads.fill))
        _g82_same_draw(full, _g82_fill(loader, reads.fill, g.np.arange(16)))
        for pos in (g.np.array([0, 3, 5, 8, 15]), g.np.array([0, 3, 5, 8, 15, 15, 15])):
            sub = _g82_fill(loader, reads.fill, pos)
            assert sub.has_distractor is (not covered)
            assert sub.ds_ids.item() == 17 | (1 << 34)
            assert torch.equal(sub.masks_p, full.masks_p[:, :, pos])
            assert torch.equal(sub.present, full.present[:, :, pos])
            for key in ("rgb", "ignore_p", "valid", "distractor_p"):
                expected = getattr(full, key)[:, pos]
                if key in ("valid", "distractor_p"):
                    expected[:, 5:] = 0
                assert torch.equal(getattr(sub, key), expected), key


def test_g82_overlay_follows_rollout_void_recording(tmp_path):
    with closing(_g82_loader(tmp_path, void=True, chunks=3)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, rollout_aug=True,
                                 restore_native_distractors_k_gt_1=True)
        read = loader.dataset.read_multi_object_into

        def overwrite_valid(index, k, rgb, masks, valid, *args, **kwargs):
            result = read(index, k, rgb, masks, valid, *args, **kwargs)
            valid[5] = 1  # Only G67's post-read record() can veto this frame.
            return result

        with patch.object(loader.dataset, "read_multi_object_into", overwrite_valid):
            slot = _g82_fill(loader, reads.fill)
        assert reads._resolve(slot.ds_ids >> 32).item() == 1 << 5
        assert not slot.valid[0, 5] and not slot.distractor_p[0, 5].any()
        assert slot.distractor_p[0, [4, 6, 47], 0, 0].tolist() == [0x2a]*3


@pytest.mark.parametrize("sidecar", ["negative", "missing"])
@pytest.mark.parametrize("tracks", [3, 4])
def test_g82_missing_native_sidecar(tmp_path, sidecar, tracks):
    with closing(_g82_loader(tmp_path, tracks, sidecar=sidecar)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        assert not _g82_fill(loader, reads.fill, load_dist=False).has_distractor
        assert not vars(reads._dist_scratch)
        for positions in (None, g.np.array([0, 3, 9, 15])):
            slot = _g82_fill(loader, reads.fill, positions)
            assert slot.has_distractor is (tracks == 4)
            expected = torch.zeros_like(slot.distractor_p)
            if tracks == 4:
                expected[0, :, 0, 0] = slot.valid[0] * 0x40
            assert torch.equal(slot.distractor_p, expected)


@pytest.mark.parametrize("permute", [None, True, False])
def test_g82_slot_zero_without_rng(tmp_path, permute):
    # Exercise the dataset defaults that DistributedVOSLoader normally supplies explicitly.
    class Loader:
        _shared_quota_pool = None

        def fill_host_buffers(self, indices, rgb, masks, valid, present, ignore, weights, ids, **options):
            kwargs = {} if permute is None else dict(permute_slot0=permute, rng=None)
            has_ign, has_dist, weights[0], ids[0] = self.dataset.read_multi_object_into(
                0, 3, rgb[0], masks[0], valid[0], present[0], options["obj_valid_buf"][0], ignore[0],
                distractor_out=options["distractor_buf"][0], **kwargs)
            options["has_distractor_out"].append(has_dist)
            return has_ign

    with closing(_g82_loader(tmp_path)) as loader:
        source = Loader()
        source.dataset = loader.dataset
        reads = g._ResolvedReads(source, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        default_rng = g.np.random.default_rng
        random = SimpleNamespace(default_rng=lambda seed=3: default_rng(seed))
        with patch.object(g, "np", g._Overlay(g.np, random=random)):
            slot = _g82_fill(loader, reads.fill)
        first = 0 if permute is False else 2
        assert slot.masks_p[0, 0, 0, 0, 0] == 1 << (2 * first)
        assert slot.distractor_p[0, 0, 1, 0] == first + 1


def test_g82_parallel_scratch_reuse(tmp_path):
    with closing(_g82_loader(tmp_path, workers=2)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), loader.batch_size, restore_native_distractors_k_gt_1=True)
        shard = loader.dataset.shards[0]
        read = shard.read_native_distractor_into
        barrier = g.threading.Barrier(2, timeout=5)
        seen = {}

        def synchronized_read(local, buf):
            got = read(local, buf)
            pair = reads._dist_scratch.buffers[(buf.shape, buf.dtype)]
            assert pair[0] is buf
            seen.setdefault(g.threading.get_ident(), []).append(pair)
            # Both workers have populated their buffers before either consumes one.
            barrier.wait()
            return got

        with patch.object(shard, "read_native_distractor_into", synchronized_read):
            for _ in range(2):
                slot = _g82_fill(loader, reads.fill)
                assert slot.has_distractor
                for i, row in enumerate(slot.distractor_p):
                    first = int(slot.masks_p[i, 0, 0, 0, 0]).bit_length() // 2
                    expected = torch.zeros_like(row)
                    expected[:, 0, 0] = 0x2a
                    expected[:, 1, 0] = 3 * (i // 3) + first + 1
                    expected[:, 1, 1] = torch.arange(1, 17)
                    if i < 3:
                        expected[3] = 0
                    assert torch.equal(row, expected)
        assert len(seen) == 2
        assert len({id(buf) for calls in seen.values() for pair in calls for buf in pair}) == 4
        for calls in seen.values():
            assert len(calls) == loader.batch_size and all(pair is calls[0] for pair in calls)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_g82_slot_zero_draws_once_on_original_generator(tmp_path, custom, strided):
    np = g.np

    class Reverse(np.random.Generator):
        calls = 0

        def permutation(self, n):
            self.calls += 1
            return np.arange(n)[::-1]

    generator = Reverse if custom else np.random.Generator
    rng, ref = generator(np.random.PCG64(1)), generator(np.random.PCG64(1))
    positions = np.arange(0, 16, 2) if strided else None
    # Supply the actual per-row generator while retaining native loader logic.
    generators = iter((ref, rng))
    random = g._Overlay(np.random, default_rng=lambda seed: next(generators))
    with closing(_g82_loader(tmp_path)) as loader, patch.object(g.data, "np", g._Overlay(np, random=random)):
        native = _g82_fill(loader, loader.fill_host_buffers, positions)
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        slot = _g82_fill(loader, reads.fill, positions)
    assert torch.equal(slot.masks_p, native.masks_p)
    first = [1, 4, 16].index(slot.masks_p[0, 0, 0, 0, 0].item())
    assert slot.distractor_p[0, 0, 1, 0] == first + 1
    if custom:
        assert first == 2 and rng.calls == ref.calls == 1
    assert rng.bit_generator.state == ref.bit_generator.state


def test_g82_replay_permutation_is_once_and_copied():
    rng = g.np.random.default_rng(3)
    order = rng.permutation(3)
    replay = g._ReplayPermutationRNG(rng, order)
    with pytest.raises(AssertionError):
        replay.permutation(2)
    first = replay.permutation(3)
    assert g.np.array_equal(first, order) and not g.np.shares_memory(first, order)
    ref = g.np.random.default_rng(3)
    ref.permutation(3)
    assert g.np.array_equal(replay.permutation(5), ref.permutation(5))
    assert replay.random() == ref.random()


@pytest.mark.parametrize("rollout_aug", [False, True])
def test_g82_negative_strided_unknown_void(tmp_path, rollout_aug):
    with closing(_g82_loader(tmp_path)) as loader:
        loader.dataset._unknown_void_local = [frozenset({15})] + [frozenset()] * 5
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, rollout_aug=rollout_aug,
                                 restore_native_distractors_k_gt_1=True)
        slot = _g82_fill(loader, reads.fill, g.np.array([0, 14, -1]))
        assert slot.valid.tolist() == [[1, 1, 0]]
        assert slot.ds_ids.item() == 17 | (1 << 34)
        assert not slot.distractor_p[0, 2].any()


@pytest.mark.parametrize("survivor", [False, True])
def test_g82_long_window_void_sidecar(tmp_path, survivor):
    from dataclasses import replace

    np = g.np
    path = g._fixture(tmp_path, 32, 6, objects=3, native_distractor_sidecar=True)
    native = np.zeros((6, 16, 32, 4), np.uint8)
    native[0, 5, 30, 0] = 0x7f
    native[3, 15, 30, 0] = 0x7f
    if survivor:
        native[0, 6, 30, 0] = 0x40
    native.tofile(tmp_path / "shard_0000" / "distractor_masks.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=True)
    sampler = g.data.LongRecordingWindowSampler(ds, t_out=16)
    entry = next(e for e in sampler.entries if e.track_id == "0")
    assert entry.length == 32
    entry = replace(entry, unknown_void_local=frozenset({5, 31}))
    pos = np.arange(16)
    pos[-1] = -1  # stitched source length differs from the dataset's T
    with closing(g.data.DistributedVOSLoader(ds, 1, multi_obj_k=3, num_threads=1)) as loader, \
            patch.object(sampler, "sample_window", return_value=(entry, pos, {})):
        raw = _g82_fill(loader, loader.fill_host_buffers, sampler=sampler)
        assert raw.has_distractor and raw.distractor_p[0, 5, 30, 0] == 0x7f
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, restore_native_distractors_k_gt_1=True)
        slot = _g82_fill(loader, reads.fill, sampler=sampler)
        assert not slot.valid[0, 5] and not slot.distractor_p[0, 5].any()
        assert slot.has_distractor is survivor
        assert slot.distractor_p.sum() == (0x40 if survivor else 0)
        assert slot.ds_ids.item() >> 32 == (1 << 5) | (1 << 15)


@pytest.mark.parametrize("rollout_aug", [False, True])
def test_g82_stitched_negative_void_matches_positive(tmp_path, rollout_aug):
    from dataclasses import replace

    path = g._fixture(tmp_path, 32, 6, objects=3, native_distractor_sidecar=True)
    native = g.np.zeros((6, 16, 32, 4), g.np.uint8)
    native[3, 15, 30, 0] = 0x7f
    native.tofile(tmp_path / "shard_0000" / "distractor_masks.bin")
    ds = g.data.VOSMemmapDataset(path, load_siblings=True)
    sampler = g.data.LongRecordingWindowSampler(ds, t_out=3)
    entry = next(e for e in sampler.entries if e.track_id == "0")
    assert entry.length == 32 and entry.frame_sources[31] == (3, 15)
    entry = replace(entry, unknown_void_local=frozenset({31}))
    with closing(g.data.DistributedVOSLoader(ds, 1, multi_obj_k=3, num_threads=1)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, rollout_aug=rollout_aug,
                                 restore_native_distractors_k_gt_1=True)
        draws = []
        for end in (31, -1):
            pos = g.np.array([0, 1, end])
            with patch.object(sampler, "sample_window", return_value=(entry, pos, {})):
                slot = _g82_fill(loader, reads.fill, pos, sampler=sampler)
            assert pos[-1] == end
            assert slot.valid.tolist() == [[1, 1, 0]]
            assert not slot.masks_p[0, :, 2].any() and not slot.present[0, :, 2].any()
            assert not slot.distractor_p.any() and not slot.has_distractor
            assert slot.ds_ids.item() >> 32 == 1 << 2
            draws.append(slot)
        _g82_same_draw(*draws)


def test_g82_k1_strict_factory_unchanged():
    loader = SimpleNamespace(batch_size=1, multi_obj_k=1, dataset=SimpleNamespace(t_len=16, height=32, width=32))
    default = {}

    def strict_factory(source, device, **kwargs):
        if not default:
            default.update(kwargs)
        assert kwargs == default
        assert "restore_native_distractors_k_gt_1" not in kwargs
        return SimpleNamespace(is_cuda=False, get_aug_probs=dict, get_long_window_config=dict)

    with patch.object(g, "_verify"):
        g.G67Stage3AsyncPrefetchAugAdapter(loader, "cpu", _factory=strict_factory)
        g.G67Stage3AsyncPrefetchAugAdapter(loader, "cpu", _factory=strict_factory,
                                         restore_native_distractors_k_gt_1=True)


@pytest.mark.parametrize("legacy", [True, False])
def test_g82_rollout_causality_uses_bridge_controller(legacy):
    controller = None if legacy else g.g65._normalize_rollout_controller(dict(kv_policy="fifo", mf_num_mature=2))
    view = g.Stage3View(torch.ones(1, 48), None, torch.ones(1, 48, dtype=torch.bool),
                        supervise_frame_mask=torch.ones(1, 48, dtype=torch.bool))

    def loss(part, mask, *args, **kwargs):
        return mask[part.supervise_frame_mask].sum()

    bridge = SimpleNamespace(student=torch.nn.Linear(1, 1), _rollout_controller=controller,
                             rollout_controller=g.g65._normalize_rollout_controller(controller),
                             gdn2_l5_soft_occ_freeze=True, _chunk_loss=loss)
    with patch.object(g, "wrap_g65_with_async_prefetch_augs") as wrap, \
            patch.object(g.g65, "_Rollout") as rollout, patch.object(g.g65, "_checkpoint_large_blocks"), \
            patch.object(torch.random, "fork_rng"), patch.object(torch, "autocast"):
        wrap.return_value.__enter__.return_value = iter([view])
        rollout.return_value.side_effect = lambda x, prompt: dict(mask_logits=x, occ_logits=x, features=x)
        report = g._rollout_causality(bridge, None, dict(rollout_aug=True, rollout_chunks=3, multi_obj_k=3))
    assert wrap.call_args.kwargs["multi_obj_k"] == 3
    assert rollout.call_count == 12
    for call in rollout.call_args_list:
        assert call.args == (bridge.student, True) and call.kwargs["controller"] is controller
    assert report["rollout_controller"] == bridge.rollout_controller
    assert report["legacy_default_controller"] is legacy
    assert report["47"]["max_abs"]["rgb_grad"] == 0


@pytest.mark.parametrize("mode", ["--bench", "--ddp"])
def test_g82_native_k3_cli(tmp_path, mode):
    args = ["g67", mode, "--rank", "0", "--multi-obj-k", "3", "--restore-native-distractors-k-gt-1"]
    with patch.object(sys, "argv", args), patch.object(g, "_WORK", tmp_path), \
            patch.object(g, "files_sha256", return_value={}), patch.object(g, "_save") as save, \
            patch.object(g, "benchmark" if mode == "--bench" else "_ddp", return_value={"ranks": [{}]}) as run:
        g.main()
    assert run.call_args.kwargs["multi_obj_k"] == 3
    assert run.call_args.kwargs["restore_native_distractors_k_gt_1"] is True
    save.assert_not_called()


def test_g82_stats_snapshot_is_independent_and_serializable():
    counters = torch.tensor([4, 7])
    bridge = SimpleNamespace(stats=dict(kd=counters[0], repair=counters[1], train_replays=2))
    before = g._snapshot_stats(bridge)
    counters.add_(1)
    assert json.loads(json.dumps(before)) == dict(kd=4, repair=7, train_replays=2)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("arm", [*g._ARMS, "ddp"])
def test_g82_native_reaches_warmup_and_measured_loaders(arm, k):
    options = dict(multi_obj_k=k, restore_native_distractors_k_gt_1=True)
    teacher = ProbeTeacher()
    with patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "empty_cache"), \
            patch.object(torch.cuda, "stream"), patch.object(g.g65, "_make") as make, \
            patch.object(g.g65, "_loaded_student"), patch.object(g, "_step_metrics"), \
            patch.object(g, "build_g67_stage3_prefetch_aug_loader") as build:
        bridge = make.return_value.__enter__.return_value
        bridge.trainable, bridge.stats = teacher, {}
        # DDP shares one loader across warmup and measurement. Each sweep
        # replaces its warmup loader with a fresh source for the timed arm.
        stop = RuntimeError("measured loader reached")
        build.side_effect = [stop] if arm == "ddp" else [build.return_value, stop]
        with pytest.raises(RuntimeError, match="measured loader reached"):
            if arm == "ddp":
                g._smoke(teacher, None, 0, **options)
            else:
                g._sweep(teacher, None, 512, 2, arm, 67, 3, **options)
    assert build.call_count == (1 if arm == "ddp" else 2)
    for call in build.call_args_list:
        assert options.items() <= call.kwargs.items()


@pytest.mark.parametrize("k,restore,expected", [(2, False, False), (2, True, True), (3, False, True), (4, True, True)])
def test_g82_ddp_native_sidecar(tmp_path, k, restore, expected):
    with patch.object(g, "_WORK", tmp_path), patch.object(g.g65, "_gpu1", return_value=("cpu", "probe")), \
            patch.object(g.socket, "gethostname", return_value=g.g65._HOSTS[0][0]), patch.object(g.socket, "socket"), \
            patch.object(g.dist, "init_process_group"), patch.object(g.dist, "destroy_process_group"), \
            patch.object(g.g65, "_gather", side_effect=lambda value: [value, value]), \
            patch.object(g.g65.g62, "load_pr2i_frozen_soup_teacher"), patch.object(torch.cuda, "empty_cache"), \
            patch.object(g, "_fixture", side_effect=RuntimeError("fixture reached")) as fixture:
        with pytest.raises(RuntimeError, match="fixture reached"):
            g._ddp(0, 29500, {"student_ckpt": "test"}, multi_obj_k=k, rollout_chunks=4,
                   restore_native_distractors_k_gt_1=restore)
    assert fixture.call_args.kwargs == dict(objects=k, rollout_chunks=4, native_distractor_sidecar=expected)


@pytest.mark.parametrize("k", [1, 3])
def test_g82_native_fingerprint_only_when_tracing(tmp_path, k):
    with closing(_g82_loader(tmp_path, k=k)) as loader:
        reads = g._ResolvedReads(loader, g._ReadAhead(0), 1)
        with patch.object(g, "_non_distractor_row_fingerprint", side_effect=AssertionError("unexpected trace")):
            _g82_fill(loader, reads.fill)
        reads.trace_draws = True
        trace = SimpleNamespace()
        slot = _g82_fill(loader, lambda *args, **kw: reads.fill(*args, host_slot=trace, **kw))

    def crc(buf):
        return zlib.crc32(buf[0].numpy().tobytes())

    assert trace.resolved_draws == [
        (0, k, crc(slot.masks_p), crc(slot.valid), crc(slot.present), crc(slot.ignore_p),
         None if k == 1 else crc(slot.obj_valid), slot.weights.item(), slot.ds_ids.item(), crc(slot.rgb),
         slot.has_ignore, None, None, None, None)]


@pytest.mark.parametrize("rollout_aug", [False, True])
@pytest.mark.parametrize("mismatch", [None, "permutation", "has_ignore", "is_long_window_buf", "orig_ar_buf",
                                      "nan_payload", "long_window_meta_out", "draw_receipt"])
def test_g82_trace_draws_preserves_zero_lookahead_native_bypass(tmp_path, rollout_aug, mismatch):
    np = g.np
    with closing(_g82_loader(tmp_path, chunks=4)) as loader:
        ds = loader.dataset
        assert ds._unknown_void_local is None
        native_fill = type(loader).fill_host_buffers

        def draw(restore):
            reads = g._ResolvedReads(loader, g._ReadAhead(0), 1, rollout_aug=rollout_aug,
                                     restore_native_distractors_k_gt_1=restore)
            reads.trace_draws = True
            trace = SimpleNamespace()

            def traced_fill(*args, **kw):
                # _g82_fill resets the generator before each arm.
                if restore and mismatch == "permutation":
                    loader._stride_rng.integers(2**31 - 1)
                return reads.fill(*args, host_slot=trace, is_long_window_buf=np.empty(1, np.uint8),
                                  orig_ar_buf=np.empty(1, np.float32), long_window_meta_out=[],
                                  draw_receipt=[None], **kw)

            def inject(receiver, *args, **kw):
                has_ignore = native_fill(receiver, *args, **kw)
                # Change only the final output of the on arm. Equal NaNs must pair,
                # while distinct NaN payloads and opposite signed zeros must not.
                bits = kw["orig_ar_buf"].view(np.uint32)
                bits[0] = 0 if mismatch == "orig_ar_buf" else 0x7fc00001
                kw["draw_receipt"][0] = (object(), 1, -1, True, (object(), "domain", 2, 3), 4, None, False)
                if restore:
                    if mismatch == "has_ignore":
                        return not has_ignore
                    if mismatch == "is_long_window_buf":
                        kw["is_long_window_buf"][0] = 1
                    if mismatch == "orig_ar_buf":
                        bits[0] = 0x80000000
                    if mismatch == "nan_payload":
                        bits[0] = 0x7fc00002
                    if mismatch == "long_window_meta_out":
                        kw["long_window_meta_out"][0] = {"query_idx": 63}
                    if mismatch == "draw_receipt":
                        kw["draw_receipt"][0] = None
                return has_ignore

            with patch.object(type(loader), "fill_host_buffers", autospec=True, side_effect=inject) as fill:
                slot = _g82_fill(loader, traced_fill)
            fill.assert_called_once()
            # Only restoration and recording IDs require an overlaid loader.
            receiver = fill.call_args.args[0]
            assert (receiver is loader) == (not restore and not rollout_aug)
            assert (receiver.dataset is ds) == (not restore and not rollout_aug)
            slot.resolved_draws = trace.resolved_draws
            return slot

        off, on = draw(False), draw(True)
    assert off.masks_p[0, :, 0, 0, 0].tolist() == [16, 4, 1]
    assert on.masks_p[0, :, 0, 0, 0].tolist() == ([4, 16, 1] if mismatch == "permutation" else [16, 4, 1])
    assert not off.has_distractor and on.has_distractor
    pair = {arm: dict(seed=70, aug_seed=71, draw_indices=[0], resolved_draws=slot.resolved_draws,
                      ms_per_step=100., recaptures=0, peak_vram_gib=1.)
            for arm, slot in (("off", off), ("on", on))}
    json.dumps(pair, allow_nan=False)
    audit = dict(probe_peak_vram_gib=1., recovery_rate=1., target_overlap_pixels=0,
                 ignore_overlap_pixels=0, invalid_frame_pixels=0, padded_slot_grad_max=0.)
    if mismatch:
        assert off.resolved_draws != on.resolved_draws
        with pytest.raises(RuntimeError, match="unpaired restoration resolved_draws"):
            g._native_overlay_summary({"forward": pair}, audit)
    else:
        assert off.resolved_draws == on.resolved_draws
        assert torch.equal(off.masks_p, on.masks_p) and torch.equal(off.rgb, on.rgb)
        if rollout_aug:
            assert off.resolved_draws[0][:2] == ((2, 1, 0), None)
        assert g._native_overlay_summary({"forward": pair}, audit)["overhead_pct"] == 0.


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("clips", [20, 40, 240])
def test_g82_native_overlay_benchmark_probe_draws(tmp_path, clips, k):
    path = g._fixture(tmp_path, 16, clips, objects=k, rollout_chunks=4 if clips == 20 else 1,
                      native_distractor_sidecar=True, mixed_tracks=True)
    off, raw = g._native_overlay_draw(path, False, multi_obj_k=k)
    on, native = g._native_overlay_draw(path, True, multi_obj_k=k)
    assert off.resolved_draws == on.resolved_draws
    assert [draw[1] for draw in on.resolved_draws] == [k, k]
    full, partial = on.obj_valid.sum(1).tolist()
    assert 0 < partial < full == k
    assert torch.equal(off.masks_p, on.masks_p) and torch.equal(off.obj_valid, on.obj_valid)
    assert torch.equal(raw, native) and torch.equal(off.rgb, on.rgb)
    assert not off.has_distractor and on.has_distractor


@pytest.mark.parametrize("k,chunks", [(2, 1), (3, 1), (4, 1), (3, 4)])
def test_g82_native_overlay_paired_recovery_and_backward(tmp_path, k, chunks):
    path = g._fixture(tmp_path, 64, 20, objects=k, rollout_chunks=chunks,
                      native_distractor_sidecar=True, mixed_tracks=True)
    ds = g.data.VOSMemmapDataset(path, load_siblings=True, eager_open_mmaps=False)
    shard = {2: [2] * 8 + [1] * 2, 3: [3] * 6 + [2] * 4, 4: [4] * 8 + [1] * 2}
    assert ds.sibling_group_sizes().tolist() == shard[k] * 2

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    original = snapshot()
    off, raw = g._native_overlay_draw(path, False, multi_obj_k=k)
    assert snapshot() == original
    on, native = g._native_overlay_draw(path, True, multi_obj_k=k)
    assert snapshot() == original
    assert torch.equal(raw, native)
    assert not off.has_distractor and not off.distractor_p.any() and on.has_distractor
    for field in ("rgb", "masks_p", "obj_valid", "ignore_p", "valid", "present", "ds_ids"):
        assert torch.equal(getattr(off, field), getattr(on, field)), field
    assert (native & on.masks_p[:, 0]).any() and (native & on.ignore_p).any()
    assert native[:, 3].any() and not on.distractor_p[:, 3].any()

    # Run the PR-2K CPU warp on unpacked channels with the same deterministic
    # flip as the Triton audit. No synthetic logits or pre-masked gradients.
    batch = _decode_k3_host_slot(on, 64, True)
    frames, masks, valid, ignore, dist = g.data.gpu_vos_augment(
        on.rgb.permute(0, 1, 4, 2, 3).float() / 255., batch.target_masks_k.float(),
        batch.valid_frame_mask, batch.ignore_pixel_mask.float(), pre_converted=True,
        distractor_bool=batch.distractor_mask.float(), return_distractor=True,
        dtype=torch.float32, rgb_norm=g.g65.g62.RGB_NORM, generator=torch.Generator().manual_seed(82),
        hflip_prob=1., affine_prob=0., temporal_reverse_prob=0., color_jitter_prob=0.)
    batch.frames, batch.target_masks_k, batch.prompt_masks_k = frames, masks, masks[:, 0]
    batch.valid_frame_mask, batch.ignore_pixel_mask, batch.distractor_mask = valid, ignore, dist
    view = g.stage3_view(batch, rollout_chunks=chunks)
    events, logits = [], []

    def before_chunk(module, inputs):
        assert module.forward.recompute
        assert not logits or logits[-1]() is None
        events.append("forward")

    def after_chunk(module, inputs, out):
        mask = out["mask_logits"]
        assert mask.shape == (1, 16, k, 64, 64)
        logits.append(weakref.ref(mask))
        mask.register_hook(lambda grad: events.append("backward"))

    with g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                              checkpoint_large_blocks=chunks > 1, distractor_compete_weight=.15) as bridge, \
            patch.object(g.Stage3View, "forward", autospec=True, side_effect=g.Stage3View.forward) as forward, \
            patch.object(bridge, "_rollout", wraps=bridge._rollout) as rollout, \
            patch.object(g, "wrap_g65_with_async_prefetch_augs") as wrap, ExitStack() as stack:
        raw = g.g65._raw(bridge.student)
        if chunks > 1:
            stack.enter_context(raw.register_forward_pre_hook(before_chunk))
            stack.enter_context(raw.register_forward_hook(after_chunk))
        hooks = tuple(raw._forward_hooks)
        counts = bridge.kd_gate_counts()
        wrap.return_value.__enter__.return_value = iter([view])
        audit = g._native_overlay_audit(bridge, path, chunks, False, multi_obj_k=k)
        assert tuple(raw._forward_hooks) == hooks
        assert all(p.grad is None for p in bridge.trainable.parameters())
        assert bridge.kd_gate_counts() == counts and not bridge._pending_kd_gate_counts.any()
        assert bridge._pending_metrics is None and bridge._pending_veto is None
        if chunks > 1:
            forward.assert_not_called()
            rollout.assert_called_once()
            assert rollout.call_args.kwargs == dict(backward_scale=1.0)
            assert torch.equal(rollout.call_args.args[0].valid_objects, view.valid_objects[1:])
            assert events == ["forward", "backward"] * chunks
            assert logits[-1]() is None and bridge.stats["checkpoint_calls"] == 1
        else:
            rollout.assert_not_called()
            assert forward.call_args.args[0] is view
    assert wrap.call_args.kwargs["multi_obj_k"] == k
    assert audit.pop("active_slot_grad_max") > 0
    # Two primaries, one invalid frame per clip, one 8x8 residual per valid frame.
    pixels = 2 * (16 * chunks - 1) * 8**2
    assert audit == dict(eligible_residual_pixels=pixels, recovered_residual_pixels=pixels, recovery_rate=1.,
                         target_overlap_pixels=0, ignore_overlap_pixels=0, invalid_frame_pixels=0,
                         padded_slot_grad_max=0.)


@pytest.mark.parametrize("k", [2, 3, 4])
@pytest.mark.parametrize("chunks", [1, 4])
def test_g82_native_overlay_benchmark_pairs_one_fixture(tmp_path, k, chunks):
    calls = []
    expected_size, expected_batch = (1024, 1) if chunks > 1 else g._CASES[0]

    def sweep(teacher, path, size, mbs, arm, seed, iters, **options):
        restore = options.pop("restore_native_distractors_k_gt_1")
        assert options["paired"] and arm == "async_aug"
        assert (size, mbs, options["multi_obj_k"], options["rollout_chunks"]) == (
            expected_size, expected_batch, k, chunks)
        calls.append((path, seed, restore, options))
        return dict(seed=seed, aug_seed=seed+1, draw_indices=[1, 4], resolved_draws=[(1, 2, 0), (4, 5, 3)],
                    ms_per_step=105 if restore else 100,
                    recaptures=0, peak_vram_gib=160.)

    audit = dict(eligible_residual_pixels=100, recovered_residual_pixels=95, recovery_rate=.95,
                 target_overlap_pixels=0, ignore_overlap_pixels=0, invalid_frame_pixels=0, padded_slot_grad_max=0.)
    with patch.object(g, "_WORK", tmp_path), patch.object(g.g65, "_sha", return_value="fixture"), \
            patch.object(g.g65, "_gpu1", return_value=("cpu", "probe")), \
            patch.object(g.g65.g62, "load_pr2i_frozen_soup_teacher"), patch.object(g.g65, "_make") as make, \
            patch.object(torch.cuda, "reset_peak_memory_stats"), patch.object(torch.cuda, "max_memory_allocated", return_value=2**30), \
            patch.object(g.g65, "_student_binding", return_value={}), patch.object(g.g65, "_check_student"), \
            patch.object(g, "_fixture", return_value=tmp_path / "fixture") as fixture, \
            patch.object(g, "_sweep", side_effect=sweep), \
            patch.object(g, "_native_overlay_audit", return_value=audit) as probe:
        report = g.benchmark(rollout_chunks=chunks, multi_obj_k=k, restore_native_distractors_k_gt_1=True)
    assert fixture.call_count == 1 and fixture.call_args.args[1:] == (expected_size, 20 * expected_batch)
    assert fixture.call_args.kwargs == dict(rollout_chunks=chunks, objects=k, native_distractor_sidecar=True,
                                            mixed_tracks=True)
    probe.assert_called_once_with(make.return_value.__enter__.return_value, fixture.return_value, chunks, False,
                                  multi_obj_k=k)
    assert (report["size"], report["batch_size"], report["multi_obj_k"], report["rollout_chunks"]) == (
        expected_size, expected_batch, k, chunks)
    assert report["workload"] == f"{expected_size}:{16 * chunks} m{expected_batch} K={k} rc={chunks}"
    assert make.call_args.kwargs["distractor_compete_weight"] == .15
    assert len({row[0] for row in calls}) == 1
    assert [row[2] for row in calls] == [False, True, True, False]
    for left, right in (calls[:2], calls[2:]):
        assert left[1] == right[1] and left[3] == right[3]
    assert report["summary"]["overhead_pct"] == pytest.approx(5.)
    orders = report["orders"]
    with patch.dict(audit, probe_peak_vram_gib=161.), pytest.raises(RuntimeError):
        g._native_overlay_summary(orders, audit)
    for key in ("target_overlap_pixels", "ignore_overlap_pixels", "invalid_frame_pixels",
                "padded_slot_grad_max", "recovery_rate"):
        with patch.dict(audit, {key: .94 if key == "recovery_rate" else 1}), pytest.raises(RuntimeError):
            g._native_overlay_summary(orders, audit)
    for key, value in dict(seed=0, aug_seed=0, draw_indices=[4, 1], resolved_draws=[(2, 1, 0), (4, 5, 3)], recaptures=1,
                           ms_per_step=110, peak_vram_gib=161.).items():
        with patch.dict(orders["forward"]["on"], {key: value}), pytest.raises(RuntimeError):
            g._native_overlay_summary(orders, audit)


@pytest.mark.parametrize("clips,tail_tracks", [(20, 1), (40, 2)])
def test_g82_native_k3_benchmark_fixture_adapter(tmp_path, clips, tail_tracks):
    path = g._fixture(tmp_path, 32, clips, objects=3, native_distractor_sidecar=True)
    meta = json.loads(path.read_text())
    assert meta["num_clips"] == clips == sum(len(s["clips"]) for s in meta["shards"])
    for shard in meta["shards"]:
        folder = tmp_path / shard["path"]
        n = shard["num_clips"]
        assert g.np.fromfile(folder / "distractor_idx.bin", g.np.int32).tolist() == list(range(n))
        assert (folder / "distractor_masks.bin").stat().st_size == n * 16 * 32 * 4

    def host_init(pf, loader, device, **kwargs):
        pf.loader, pf.is_cuda, pf._long_window_dataset = loader, False, None
        pf.get_aug_probs = pf.get_long_window_config = dict

    with patch.object(g, "_verify"), \
            patch.object(g.data.AsyncVOSBatchPrefetcher, "__init__", autospec=True, side_effect=host_init):
        adapter = g.build_g67_stage3_prefetch_aug_loader(
            path, "cuda", batch_size=clips, multi_obj_k=3, restore_native_distractors_k_gt_1=True,
            num_threads=1, shuffle=False, lookahead=0, long_window_prob=0.)
    pf = adapter.prefetcher
    with closing(pf.loader) as loader:
        slot = _g82_fill(loader, pf._reads.fill)
        assert slot.has_distractor and slot.distractor_p.flatten(2).any(-1).all()
        assert slot.obj_valid.sum(1).tolist() == [3] * (clips - 2*tail_tracks) + [tail_tracks] * (2*tail_tracks)
        assert not (slot.distractor_p[:, None] & slot.masks_p).any()
        assert not (slot.distractor_p & slot.ignore_p).any()
        # Decode on CPU in place of PR-2K's CUDA writer, then consume a real Stage3View.
        pf.next_batch = lambda: _decode_k3_host_slot(slot, loader.dataset.width, slot.has_distractor)
        view = next(adapter)
        assert torch.equal(view.valid_objects, slot.obj_valid.bool())
        assert (view.distractor_mask.sum((2, 3, 4)) == 16).all()
        assert not (view.distractor_mask & view.target_masks).any()


@pytest.mark.parametrize("bad", [None, 0, 1, "yes", g.np.bool_(True), torch.tensor(True)])
def test_g84_strict_streaming_flag(bad):
    for factory in (g.G67Stage3AsyncPrefetchAugAdapter, g._GuardedPrefetcher, g.build_g67_stage3_prefetch_aug_loader):
        with pytest.raises(TypeError, match="rc1_streaming_rollout"):
            factory(None, "cpu", rc1_streaming_rollout=bad)
    with pytest.raises(TypeError, match="rc1_streaming_rollout"):
        g.stage3_view(_batch(), rc1_streaming_rollout=bad)
    with pytest.raises(TypeError, match="rc1_streaming_rollout"):
        g._ResolvedReads(None, None, 1, rc1_streaming_rollout=bad)
    with pytest.raises(TypeError, match="rc1_streaming_rollout"):
        g._augment_cpu(None, None, None, rc1_streaming_rollout=bad)


def test_g84_t16_streaming_future_annotation():
    rgb = torch.randint(256, (1, 16, 32, 32, 3), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(1))
    masks = torch.zeros(1, 16, 32, 32)
    masks[:, :, 8:24, 8:24] = 1.
    valid = torch.ones(1, 16, dtype=torch.bool)
    params = inspect.signature(g.data.gpu_vos_augment).parameters
    defaults = {key: value for key, value in g._AUG.items() if key in params}

    def draw(annotation):
        return g._augment_cpu(rgb, annotation, valid, rc1_streaming_rollout=True, rollout_aug=False,
                              rgb_norm=g.g65.g62.RGB_NORM, generator=torch.Generator().manual_seed(11),
                              **defaults)[0]

    changed = masks.clone()
    changed[:, 8] = 0.
    before, after = draw(masks), draw(changed)
    assert not torch.equal(before[1][:, 8], after[1][:, 8])
    # The legacy overlay plan changed RGB at ticks 2 and 3 for this seed.
    assert torch.equal(before[0][:, :8].contiguous().view(torch.uint8),
                       after[0][:, :8].contiguous().view(torch.uint8))


def test_g84_t16_streaming_aug_probs(tmp_path):
    path = g._fixture(tmp_path, 32, 8)
    with g.build_g67_stage3_prefetch_aug_loader(
            path, "cpu", batch_size=1, rc1_streaming_rollout=True, rollout_frames=16,
            long_window_prob=0., n_slots=3) as adapter:
        assert not adapter.rollout_aug
        initial = adapter.get_aug_probs()
        assert all(initial[key] == 0. for key in g._BASE_TRITON)
        adapter.set_aug_probs(scale_jitter_prob=.25,
                              **{key: 1. for key in g._BASE_TRITON if key != "temporal_reverse_prob"})
        updated = adapter.get_aug_probs()
        assert updated["scale_jitter_prob"] == .25
        assert all(updated[key] == 0. for key in g._BASE_TRITON)


@pytest.mark.parametrize("length,mbs", [(16, 1), (16, 2), (24, 1), (32, 1), (48, 1), (64, 1)])
@pytest.mark.parametrize("k", [2, 3])
def test_g84_native_streaming_overlay(tmp_path, length, mbs, k):
    # Keep real host I/O, permutation, void metadata and packed native overlays.
    # Substitute the CUDA-only PR-2K multi-object transfer with a CPU unpack.
    chunks = 1 if length == 24 else length // 16

    def host_init(pf, loader, device, **kwargs):
        assert kwargs["target_t_len"] == length
        assert kwargs["b1_longstride_prob"] == 0. and kwargs["gpu_aug_backend"] == "triton"
        assert not {"rc1_streaming_rollout", "rollout_frames", "restore_native_distractors_k_gt_1"} & kwargs.keys()
        pf.loader, pf.is_cuda, pf._long_window_dataset = loader, False, None
        pf.get_aug_probs = pf.get_long_window_config = dict

    with (closing(_g82_loader(tmp_path, tracks=k, void=True, k=k, chunks=chunks, length=length, batch_size=mbs)) as loader,
          patch.object(g.data.AsyncVOSBatchPrefetcher, "__init__", autospec=True, side_effect=host_init),
          g.g65.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=(1, 2, 3, 4),
                                                rc1_streaming_rollout=True) as bridge):
        adapter = g.wrap_g65_with_async_prefetch_augs(
            bridge, loader, device="cuda", target_hw=32, lookahead=0, rollout_aug=True,
            restore_native_distractors_k_gt_1=True)
        assert adapter.rollout_chunks == chunks and adapter.rollout_frames == length
        pf = adapter.prefetcher
        assert pf._rc1_streaming_rollout and pf._has_recording_ids and pf._reads.restore_native_distractors_k_gt_1
        slot = _g82_fill(loader, pf._reads.fill)
        assert slot.has_distractor and not slot.distractor_p[:, 5].any()
        assert (slot.distractor_p[:, -1, 0, 0] == (0x3a if k == 2 else 0x2a)).all()
        batch = pf._finish_batch(_decode_k3_host_slot(slot, 32, True))
        with patch.object(pf, "next_batch", return_value=batch):
            view = next(adapter)
        assert view.frames.shape == (mbs, length, 3, 32, 32)
        assert bridge._batch_chunks(view.frames) == view.rollout_chunks == chunks
        assert view.unknown_void_frames[:, 5].all() and not view.supervise_frame_mask[:, 5].any()
        assert view.distractor_mask[:, -1].flatten(1).any(1).all() and not view.distractor_mask[:, 5].any()
        assert not (view.distractor_mask & (view.target_masks | view.ignore_pixel_mask)).any()
        parts = view.chunks()
        assert [v.frames.size(1) for v in parts] == [length // chunks] * chunks
        for name in ("frames", "target_masks", "supervise_frame_mask", "unknown_void_frames", "distractor_mask"):
            assert torch.equal(torch.cat([getattr(part, name) for part in parts], 1), getattr(view, name))
        if length == 24:
            with pytest.raises(ValueError, match="expected frames"):
                g.stage3_view(batch)
            with pytest.raises(IndexError):
                view.chunk(1)


@pytest.mark.parametrize("length", [16, 24, 32])
def test_g84_cpu_prefetch(tmp_path, length):
    chunks = 2 if length == 32 else 1
    path = g._fixture(tmp_path, 64, 8, objects=2, rollout_chunks=chunks, rollout_frames=length)
    with g.build_g67_stage3_prefetch_aug_loader(
            path, "cpu", batch_size=2, multi_obj_k=1, rollout_chunks=chunks, rc1_streaming_rollout=True,
            rollout_aug=True, shuffle=False, num_threads=1, n_slots=3, gpu_queue_depth=1,
            long_window_prob=0., dtype=torch.float32) as adapter:
        view = next(adapter)
        assert view.frames.shape == (2, length, 3, 64, 64)
        assert view.rollout_chunks == chunks and len(view.chunks()) == chunks
        assert adapter.prefetcher._has_recording_ids
    assert adapter.teardown == g._TEARDOWN


@pytest.mark.parametrize("length", [16, 24, 32])
@pytest.mark.parametrize("cached", [True, False])
def test_g84_stream_replay_counts(length, cached):
    chunks, steps = (2 if length == 32 else 1), 4
    before = dict(train_captures=1)
    plan = SimpleNamespace(inputs=g.Stage3View(torch.empty(2, length), torch.empty(2, 2), None), chunks=chunks,
                           counts=dict(cached_rollout_steps=int(cached)))
    calls = steps * 2
    stats = dict(train_captures=1, train_replays=steps, rollout_chunks=chunks * steps, stair_fallback=0,
                 prefix_calls=length//8 * calls, stem_calls=((length + 15)//16 if cached else 2*chunks-1) * calls)
    bridge = SimpleNamespace(stats=stats, rollout_chunks=chunks, rc1_streaming_rollout=True, teacher_hflip_tta=True,
                             hard_gt_only=False, _rollout_graph=True, _training_plan=plan)
    result = g._check_replays(bridge, before, steps)
    assert result["graph_replays"] == steps and result["teacher_replays"] == chunks * calls
    assert result["teacher_chunks"] == chunks
    if cached:
        bridge.teacher_rollout_engine, bridge.teacher_mode = "g83a", "fp8_fast"
        with pytest.raises(RuntimeError, match="G83-A"):
            g._check_replays(bridge, before, steps)
        stats["g83a_rollout_steps"] = steps
        g._check_replays(bridge, before, steps)
    for key in ("train_captures", "prefix_calls", "stem_calls"):
        with patch.dict(stats, {key: stats[key] + 1}), pytest.raises(RuntimeError, match="rollout graph"):
            g._check_replays(bridge, before, steps)


@pytest.mark.parametrize("length", [16, 24, 32])
def test_g84_ddp_cli(tmp_path, length):
    chunks = 2 if length == 32 else 1
    args = ["g67", "--ddp", "--rank", "0", "--rollout-chunks", str(chunks), "--g65-rc1-streaming-rollout",
            "--g65-rollout-frames", str(length), "--rollout-aug", "--teacher-rollout-engine", "g83a",
            "--teacher-window-policy", "spread_v2", "--restore-native-distractors-k-gt-1"]
    with (patch.object(sys, "argv", args), patch.object(g, "_WORK", tmp_path),
          patch.object(g, "files_sha256", return_value={}) as sha_fn, patch.object(g, "_save") as save,
          patch.object(g, "_ddp", return_value={"cases": {"case": {"ranks": [{}]}}}) as run):
        g.main()
    save.assert_not_called()
    assert sha_fn.call_args.kwargs["teacher_rollout_engine"] == "g83a"
    options = run.call_args.kwargs.copy()
    assert g._ddp_counts(options) == (g.g65._ddp_warmup_steps(chunks) + 1, g.g65._MIN_ITERS)
    assert g._teacher_mode(options) == "fp8_fast"
    bridge = g._bridge_options(options)
    for settings in (options, bridge):
        assert settings["rc1_streaming_rollout"] and settings["rollout_frames"] == length
        assert settings.get("rollout_chunks", 1) == chunks
    assert bridge["teacher_window_policy"] == "spread_v2" and bridge["teacher_rollout_engine"] == "g83a"
    assert options["rollout_aug"] and options["restore_native_distractors_k_gt_1"]


def test_g84_mixed_length_t16_streaming_causal_aug_and_g83a_hashes():
    # Mixed-length bridge (rollout_chunks=(1, 2), rc1_streaming_rollout=False) always
    # streams in G65; G67 must enforce causal streaming aug on T=16 draws too.
    captured = {}

    class _FakePF:
        is_cuda = False

        def __init__(self, **cfg):
            self.cfg = dict(cfg)
            self._probs = {k: v for k, v in cfg.items() if k.endswith("_prob")}
            self._lw = {"long_window_prob": float(cfg.get("long_window_prob", 0.))}

        def get_aug_probs(self):
            return dict(self._probs)

        def get_long_window_config(self):
            return dict(self._lw)

        def set_aug_probs(self, **kw):
            self._probs.update(kw)

        def set_long_window_config(self, **kw):
            kw.pop("flush_queue", None)
            self._lw.update(kw)

        def flush_gpu_queue(self, **kw):
            pass

        def close(self):
            pass

    def fake_factory(_loader, _device, **cfg):
        captured.update(cfg)
        return _FakePF(**cfg)

    bridge = SimpleNamespace(rollout_chunks=(1, 2), rc1_streaming_rollout=False, rollout_frames=None,
                             student=SimpleNamespace(config=SimpleNamespace(img_size=32)))
    loader = SimpleNamespace(dataset=SimpleNamespace(t_len=16, height=32, width=32),
                             batch_size=1, multi_obj_k=1, rank=0, _worker_cpus=None)
    with patch.object(g, "_verify"):
        adapter = g.G67Stage3AsyncPrefetchAugAdapter(
            loader, "cpu", bridge=bridge, rollout_chunks=1, rollout_aug=False, _factory=fake_factory)
        assert captured.get("rc1_streaming_rollout") is True
        assert adapter.get_aug_probs().get("occ_aug_prob", 0.) == 0.
        adapter.set_aug_probs(occ_aug_prob=0.4)
        assert adapter.get_aug_probs().get("occ_aug_prob", 0.) == 0.

    # Verify exact frame-8 suffix intervention under captured config -> 0.0 delta on frames 0..7!
    gen = torch.Generator().manual_seed(1)
    rgb = torch.randint(0, 256, (1, 16, 32, 32, 3), dtype=torch.uint8, generator=gen)
    masks = torch.zeros(1, 16, 32, 32, dtype=torch.float32)
    masks[:, :, 8:24, 8:24] = 1.
    valid = torch.ones(1, 16, dtype=torch.bool)
    import inspect
    accepted = inspect.signature(g.data.gpu_vos_augment).parameters
    aug_kw = {k: v for k, v in g._AUG.items() if k in accepted}
    base_res = g._augment_cpu(rgb.clone(), masks.clone(), valid.clone(), rollout_aug=False,
                              rc1_streaming_rollout=captured["rc1_streaming_rollout"],
                              generator=torch.Generator().manual_seed(11), **aug_kw)
    mut_masks = masks.clone()
    mut_masks[:, 8] = 0.
    mut_res = g._augment_cpu(rgb.clone(), mut_masks, valid.clone(), rollout_aug=False,
                             rc1_streaming_rollout=captured["rc1_streaming_rollout"],
                             generator=torch.Generator().manual_seed(11), **aug_kw)
    base_rgb = base_res[0][0] if isinstance(base_res[0], tuple) else base_res[0]
    mut_rgb = mut_res[0][0] if isinstance(mut_res[0], tuple) else mut_res[0]
    assert torch.equal(base_rgb[:, :8], mut_rgb[:, :8])

    # Verify G67 files_sha256 propagates teacher_rollout_engine="g83a" digests (g79a + grouped_mm).
    legacy_h = g.files_sha256(teacher_rollout_engine="legacy")
    g83a_h = g.files_sha256(teacher_rollout_engine="g83a")
    assert "g79a" not in legacy_h and "grouped_mm" not in legacy_h
    assert g83a_h["g79a"] == g.g65.files_sha256(teacher_rollout_engine="g83a")["g79a"]
    assert g83a_h["grouped_mm"] == g.g65.files_sha256(teacher_rollout_engine="g83a")["grouped_mm"]
    # Verify identical-rank control passes and rank disagreement on either G83-A
    # provider digest fails _verify_ddp_config with the real 5-tuple gather shape!
    with patch.object(g.g65, "_gather", side_effect=lambda local: [local, local]):
        g.g65._verify_ddp_config(g83a_h, False, {"teacher_rollout_engine": "g83a"}, warmup=3, iters=1)
    for key in ("g79a", "grouped_mm"):
        bad = dict(g83a_h, **{key: "0" * 64})
        with patch.object(g.g65, "_gather", side_effect=lambda local, b=bad: [local, (b, *local[1:])]), \
                pytest.raises(RuntimeError, match="differ"):
            g.g65._verify_ddp_config(g83a_h, False, {"teacher_rollout_engine": "g83a"}, warmup=3, iters=1)
