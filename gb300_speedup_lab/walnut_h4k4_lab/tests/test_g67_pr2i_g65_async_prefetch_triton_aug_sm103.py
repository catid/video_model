"""Integration, graph and input safety tests for G67."""
from contextlib import ExitStack
import gc
import importlib.util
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
    g._WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=g._WORK) as root:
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
    pf = SimpleNamespace(get_target_size=lambda: None, multi_obj_k=k)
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
    g._WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=g._WORK) as root:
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
                raw.valid_frame_mask[:, 7] = False
                raw.target_masks_k[:, 7] = float("nan")
                view = g.stage3_view(raw)
                assert view.context_frame_mask[:, 7].all() and not view.label_valid_mask[:, 7].any()
                assert not view.supervise_frame_mask[:, 7].any() and view.supervise_frame_mask[:, 8:].all()
                assert torch.equal(view.frames[:, 7], raw.frames[:, 7])
                row = view.train_step(b, opt)
                assert row["loss"].isfinite() and not row["step_vetoed"]
                if hard_gt_only:
                    assert row["loss"] == row["q4_loss"] and row["writer_aux"] == 0.
                norms.append(row["grad_norm"].item())
                assert 0 < norms[-1] < 1e3
            assert b.stats["train_captures"] == 1 and b.stats["train_replays"] == 2
            print("OVIS t7", json.dumps(dict(unlabeled_kd_gate=unlabeled_kd_gate, hard_gt_only=hard_gt_only,
                                             grad_norms=norms, engines=dict(b.stats)), allow_nan=False))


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
                        raw.valid_frame_mask[:, 7] = False
                        raw.target_masks_k[:, 7] = float("nan")
                    if i == 3:
                        raw.unknown_void_frames = torch.zeros_like(raw.valid_frame_mask)
                        raw.unknown_void_frames[0, 15] = True
                    view = g.stage3_view(raw)
                    if i == 2:
                        assert view.context_frame_mask[:, 7].all() and not view.label_valid_mask[:, 7].any()
                        assert view.supervise_frame_mask[:, 8:].all()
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
            clean_occ_pan=False, load_siblings=False, eager_open_mmaps=False, lookahead=0, worker_cpus=[2, 3])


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
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1"))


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
def test_rollout_cli(mode, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["g67", mode, "--rank", "0", "--rollout-chunks", "4"])
    with patch.object(g, "files_sha256", return_value={}), \
            patch.object(g, "benchmark" if mode == "--bench" else "_ddp",
                         return_value={"cases": {"512:64": {"ranks": [{}]}}}) as run, \
            patch.object(g, "_validate_rollout"), \
            patch.object(g, "_save") as save:
        g.main()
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
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1"))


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
def test_live_rollout_annotation_smoke(tmp_path):
    device, _ = g.g65._gpu1()
    path = g._fixture(tmp_path, 64, 8, rollout_chunks=3)
    raw = g.g65._load_student(g.g65._student(device, 64), g.g65._S2_STUDENT)
    with g.g65.install_g65_stage3_train_accel(ProbeTeacher().to(device), raw, rollout_chunks=3) as bridge:
        report = g._rollout_causality(bridge, path, dict(rollout_chunks=3))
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
] + [(g, "use_fp8_staircase")])
def test_ddp_rejects_config_drift_before_teacher_load(module, setting):
    hashes = {"student_ckpt": "same"}
    options = dict(absent_mask_kl_weight=.25, distractor_compete_weight=.15, q4_empty_topk_pixels=512)

    expected = {**g.g65._CALIBRATION_DEFAULTS, **options}
    if module is g:
        options.update(use_fp8_staircase=True, rollout_chunks=4 if setting == "iters" else 1)

    def gather(local):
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
        with pytest.raises(RuntimeError, match="objective settings differ"):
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
