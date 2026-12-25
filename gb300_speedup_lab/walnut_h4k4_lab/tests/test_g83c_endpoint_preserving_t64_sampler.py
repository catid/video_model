"""CPU integration checks using PR-2K's file readers, loader and real host worker."""
import builtins
from contextlib import ExitStack, closing
from fractions import Fraction
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_opt.vos import data, self_kd, train_vos as tv
from second_opt.vos.data import AsyncVOSBatchPrefetcher, DistributedVOSLoader
from second_opt.vos.train_vos import _concat_vos_batches, resize_vos_batch_gpu
from gb300_speedup_lab.walnut_h4k4_lab import (
    g79a_ws3_selfkd_teacher_accel_sm103 as teacher,
    g83c_endpoint_preserving_t64_sampler as g,
    run_g83c_train_vos as cli,
)


def test_sources_and_pins():
    hashes = teacher.files_sha256()
    test = Path(__file__)
    for key, path in (("g83c", Path(g.__file__)), ("g83c_runner", Path(cli.__file__)), ("g83c_tests", test)):
        assert hashes[key] == hashlib.sha256(path.read_bytes()).hexdigest()


def _positions(t):
    return np.array([round(Fraction(i * 63, t - 1)) for i in range(t)])


def test_exact_indices():
    assert g.endpoint_indices(64, 24) == (
        0, 3, 5, 8, 11, 14, 16, 19, 22, 25, 27, 30, 33, 36, 38, 41, 44, 47, 49, 52, 55, 58, 60, 63)
    assert g.endpoint_indices(np.int64(64), 32) == (
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63)
    for s in range(2, 129):
        for t in range(2, s + 1):
            idx = g.endpoint_indices(s, t)
            assert idx == tuple(round(Fraction(i * (s - 1), t - 1)) for i in range(t))
            assert idx[0] == 0 and idx[-1] == s - 1 and all(x < y for x, y in zip(idx, idx[1:]))


@pytest.mark.parametrize("s,t", [(1, 1), (0, 2), (4, 5), (64, 0), (-4, -5), (True, 2), (64, np.bool_(1)),
                                 (64., 24), ("64", 32), (64, 24.), (None, 4)])
def test_invalid_lengths(s, t):
    with pytest.raises((TypeError, ValueError)):
        g.endpoint_indices(s, t)


@pytest.fixture
def source(tmp_path):
    # Two exact-window siblings per shard. Only shard 0 has a native sidecar.
    shards = [dict(path="unused", num_clips=0)]
    for si in range(2):
        folder = tmp_path / str(si)
        folder.mkdir()
        clips = []
        rgb = np.zeros((2, 64, 16, 16, 3), np.uint8)
        masks = np.zeros(rgb.shape[:-1], np.uint8)
        ignore = np.zeros((1, 64, 16, 16), np.uint8)
        valid = np.ones((2, 64), np.uint8)
        for local in range(2):
            row = 2 * si + local
            frames = list(range(100, 164))
            unknown = ([111, 163, 5], [2], [100, 116], [63])[row]
            clips.append(dict(clip_id=f"c{si}:tr{local}", track_id=str(local), dataset=f"domain{si}",
                              video=f"movie{si}", frame_indices=frames, unknown_void_frames=unknown,
                              recording_key=f"recording{si}", weight=1 + row / 4, orig_h=16, orig_w=16 + row))
            for t in range(64):
                rgb[local, t, :, :] = [row, t, row * 64 + t]
                masks[local, t, local * 4:local * 4 + 3, 6 + t % 3:10 + t % 3] = 1
                masks[local, t, 8, t % 16] = 1
                ignore[0, t, 5, t % 16] = 1
            masks[local, ([3, 55], [2], [33], [41])[row]] = 0
        ignore[0, 55] = 1
        if si:
            valid[1, 41] = 0
        rgb.tofile(folder / "rgb.bin")
        data.pack_bitmasks(masks).tofile(folder / "masks.bin")
        valid.tofile(folder / "valid.bin")
        masks.any((-2, -1)).astype(np.uint8).tofile(folder / "present.bin")
        np.array([0, -1], np.int32).tofile(folder / "ignore_idx.bin")
        data.pack_bitmasks(ignore).tofile(folder / "ignore_masks.bin")
        if si == 0:
            native = np.zeros_like(ignore)
            native[:, :, 12, 0] = 1
            native |= masks[:1] | ignore
            np.array([0, -1], np.int32).tofile(folder / "distractor_idx.bin")
            data.pack_bitmasks(native).tofile(folder / "distractor_masks.bin")
        shards.append(dict(path=str(si), num_clips=2, clips=clips))
    path = tmp_path / "train.json"
    path.write_text(json.dumps(dict(T=64, H=16, W=16, shards=shards)))
    return data.VOSMemmapDataset(path, load_siblings=True)


def _full_row(source, row, t):
    # Reference via independent, ordinary T64 readers and rational positions.
    idx = _positions(t)
    full = source[row]
    dist = np.empty_like(full["masks_packed"])
    source.read_distractor_into(row, dist)
    arrays = [full[k] for k in ("rgb", "masks_packed", "valid", "present", "ignore_packed")]
    void = np.array([j in source._unknown_void_local[row] for j in range(64)])
    return tuple(a[idx] for a in (*arrays, dist, void))


def _buffers(b, t):
    def buf(*dims, dtype=np.uint8):
        return np.full((b, *dims), 77, dtype)

    return [buf(t, 16, 16, 3), buf(t, 16, 2), buf(t), buf(t), buf(t, 16, 2),
            buf(dtype=np.float32), buf(dtype=np.int64)]


@pytest.mark.parametrize("t", [24, 32])
@pytest.mark.parametrize("threads", [0, 2])
def test_physical_and_direct_reads(source, t, threads):
    assert source._unknown_void_local == [{11, 63}, {2}, {0, 16}, {63}]
    view = g.EndpointT64View(source, t)
    assert view.t_len == view.long_window_t_out == t and len(view) == 4
    assert view.idx == tuple(_positions(t))
    for name in ("sample_weights", "dataset_ids", "orig_aspect_ratios", "clip_ids", "recording_keys",
                 "shards", "shard_ids", "local_ids"):
        assert getattr(view, name) is getattr(source, name)
    for name in ("_frame_indices_list", "_clip_num_frames"):
        assert not hasattr(view, name)
    with pytest.raises(AttributeError):
        view.t_len = 1
    with closing(DistributedVOSLoader(view, 4, num_threads=threads, shuffle=False)) as loader:
        indices = np.array([3, 1, 0, 2])
        buffers = _buffers(4, t)
        dist = np.full_like(buffers[1], 77)
        void = np.ones((4, t), bool)
        aspect = np.empty(4, np.float32)
        flag = []
        has_ignore = g.fill_endpoint_host(loader, indices, *buffers, distractor_buf=dist,
                                          has_distractor_out=flag, orig_ar_buf=aspect, unknown_void_out=void)
        assert has_ignore and flag == [True] and not hasattr(loader, "_stride_rng")
        for dst, row in enumerate(indices):
            expected = _full_row(source, row, t)
            got = [a[dst] for a in (*buffers[:5], dist, void)]
            for actual, ref in zip(got, expected, strict=True):
                np.testing.assert_array_equal(actual, ref)
            assert view.unknown_void_local_for(row) == set(np.flatnonzero(void[dst]))
            np.testing.assert_array_equal(view[row]["rgb"], expected[0])
            assert got[0][-1, 0, 0, 1] == 63
            assert not (dist[dst] & (got[1] | got[4])).any()
        # The native negative row suppresses a nonempty sibling. On unknown
        # targets the *raw* target still clears overlaps in the positive row.
        assert not dist[1].any() and dist[2, -1].sum() == 1 and dist[2, -1, 12, 0] == 1
        assert dist[3].any() and not dist[3, -1].any()
        np.testing.assert_array_equal(buffers[5], source.sample_weights[indices])
        np.testing.assert_array_equal(buffers[6], source.dataset_ids[indices])
        np.testing.assert_array_equal(aspect, source.orig_aspect_ratios[indices])
        g.fill_endpoint_host(loader, indices, *buffers, has_distractor_out=flag)
        assert flag == [False]
    assert source.t_len == 64 and all(sh.t_len == 64 for sh in source.shards)
    assert source.temporal_reverse_prob == .25 and source[0]["rgb"].shape[0] == 64


def test_guards_before_draw(source, monkeypatch):
    for t in (8, 16, 48, 64, 32., True):
        with pytest.raises((TypeError, ValueError)):
            g.EndpointT64View(source, t)
    for name, value in (("t_len", 32), ("width", 15), ("long_window_prob", .1),
                        ("long_window_endpoint_only", True), ("_unknown_void_local", [])):
        with monkeypatch.context() as patch:
            patch.setattr(source, name, value)
            with pytest.raises(ValueError):
                g.EndpointT64View(source, 24)
    view = g.EndpointT64View(source, 24)
    for method in (view.read_multi_object_into, view.read_multi_object_strided_into):
        with pytest.raises(ValueError, match="K=1"):
            method(0, 2)
    for method in (view.read_clip_strided, view.read_distractor_strided_into, view.get_long_window_sampler):
        with pytest.raises(ValueError, match="second temporal"):
            method()
    with pytest.raises(ValueError):
        view.set_chronology_probs(temporal_reverse_prob=.1)
    assert view.set_chronology_probs(anchor_swap_prob=0) == dict(anchor_swap_prob=0., temporal_reverse_prob=0.)
    with closing(DistributedVOSLoader(view, 2, num_threads=0)) as loader:
        buffers = _buffers(2, 24)
        original = loader.fill_host_buffers
        calls = []

        def observe(*args, **kwargs):
            calls.append((args[0], kwargs))
            return original(*args, **kwargs)

        monkeypatch.setattr(loader, "fill_host_buffers", observe)
        indices = loader.next_indices()
        for kwargs in (dict(target_t_len=32), dict(multi_obj_k=3), dict(long_span_stride_prob=np.nan),
                       dict(long_window_prob=.1), dict(long_window_sampler=object()),
                       dict(unknown_void_out=buffers[2].view(bool)), dict(unknown_void_out=buffers[2]),
                       dict(distractor_buf=buffers[0])):
            with pytest.raises(ValueError):
                g.fill_endpoint_host(loader, indices, *buffers, **kwargs)
        assert not calls and (buffers[0] == 77).all()
        g.fill_endpoint_host(loader, indices, *buffers)
        assert len(calls) == 1 and calls[0][0] is indices and calls[0][1]["target_t_len"] == 24


def _prefetch(source, t, *, base=2, **kw):
    loader = DistributedVOSLoader(g.EndpointT64View(source, t), base, shuffle=False, num_threads=2)
    try:
        return g.EndpointPrefetcher(loader, "cpu", n_slots=3, gpu_queue_depth=1, augment=False,
                                    load_distractors=True, dtype=torch.float32, rgb_norm="minus1_1", **kw)
    except BaseException:
        loader.close()
        raise


@pytest.mark.parametrize("t,base", [(24, 1), (32, 2)])
def test_real_async_alignment_and_slot_reuse(source, t, base):
    with _prefetch(source, t, base=base, target_batch_size=4) as pf:
        assert isinstance(pf, g.g67._GuardedPrefetcher)
        assert pf._slot_t_len == t and pf.get_chronology_probs()["temporal_reverse_prob"] == 0
        batch = pf.next_batch()
        assert batch.dataset_ids.tolist() == source.dataset_ids.tolist()
        assert batch.sample_weights.tolist() == source.sample_weights.tolist()
        rgb, masks, valid, _, ignore, dist, void = map(np.stack, zip(*(_full_row(source, i, t) for i in range(4))))
        unpack = lambda a: data.unpack_bitmasks_torch(torch.from_numpy(a), width=16)
        frames, targets, live, ign, distractors = data.gpu_vos_augment(
            torch.from_numpy(rgb), unpack(masks), torch.from_numpy(valid).bool(), unpack(ignore).bool(),
            distractor_bool=unpack(dist).bool(), training=False, return_distractor=True,
            dtype=torch.float32, rgb_norm="minus1_1")
        assert torch.equal(batch.frames, frames)
        assert torch.equal(batch.target_masks, targets)
        assert torch.equal(batch.valid_frame_mask, live)
        assert torch.equal(batch.present_mask, targets.flatten(2).any(-1) & live)
        assert torch.equal(batch.prompt_mask, targets[:, 0])
        assert torch.equal(batch.ignore_pixel_mask, ign)
        assert torch.equal(batch.unknown_void_frames, torch.from_numpy(void))
        assert batch.unknown_void_frames[0, -1] and not batch.target_vanished.any()
        assert torch.equal(batch.distractor_mask, distractors.masked_fill(torch.from_numpy(void)[..., None, None, None], 0))
        saved = {k: v.clone() for k, v in vars(batch).items() if torch.is_tensor(v)}
        pf.set_batch_size(base)
        for _ in range(6):
            pf.next_batch()
        assert not hasattr(pf.loader, "_stride_rng")
    assert not pf._thread.is_alive()
    assert all(torch.equal(getattr(batch, k), v) for k, v in saved.items())


def test_prefetch_disappearance_before_validity_veto(source, monkeypatch):
    native = data.gpu_vos_augment
    calls = []

    def remove_target(*args, **kwargs):
        frames, masks, valid, ignore, dist = native(*args, **kwargs)
        calls.append(kwargs)
        # Simulate a crop that also clears final validity. Real absences
        # and explicitly void frames must not be counted as disappearance.
        valid = valid.clone()
        masks = masks.clone()
        masks[:, 1:3] = 0
        valid[:, 1:3] = False
        return frames, masks, valid, ignore, dist

    monkeypatch.setattr(data, "gpu_vos_augment", remove_target)
    with _prefetch(source, 24) as pf:
        batch = pf.next_batch()
        assert len(calls) == 1 and calls[0]["temporal_reverse_prob"] == 0
        assert not batch.target_vanished[0, 1]  # physical 3 is a real absence
        assert batch.target_vanished[0, 2] and batch.target_vanished[1, 1:3].all()
        assert not batch.valid_frame_mask[:, 1:3].any() and not batch.distractor_mask[batch.target_vanished].any()
        assert not (batch.unknown_void_frames & batch.target_vanished).any()


def test_no_void_schedules_and_preflight(source, monkeypatch):
    monkeypatch.setattr(source, "_unknown_void_local", None)
    view = g.EndpointT64View(source, 32)
    assert view._unknown_void_local is None and not view.unknown_void_local_for(0)
    with closing(DistributedVOSLoader(view, 2)) as loader:
        for opts in (dict(multi_obj_k=2), dict(target_t_len=24), dict(target_batch_size=3), dict(max_batch_size=1),
                     dict(aug_kwargs=dict(temporal_reverse_prob=.1)), dict(temporal_stride_mode="monotonic"),
                     dict(temporal_stride_prob=.1), dict(b1_longstride_prob=np.nan), dict(tiny_zoom_prob=.1),
                     dict(rollout_aug=True), dict(long_window_prob=.1), dict(long_window_endpoint_only=True),
                     dict(long_span_stride_prob=.1), dict(copy_paste_prob=.2)):
            with pytest.raises(ValueError):
                g.EndpointPrefetcher(loader, "cpu", **opts)
        assert loader._cursor == 0
    with _prefetch(source, 32) as pf:
        batch = pf.next_batch()
        assert not batch.unknown_void_frames.any() and batch.unknown_void_frames.dtype == torch.bool
        for name in ("set_aug_probs", "set_chronology_probs", "set_long_window_config"):
            assert inspect.signature(getattr(type(pf), name)) == inspect.signature(getattr(AsyncVOSBatchPrefetcher, name))
        with pytest.raises(ValueError):
            pf.set_aug_probs(None, None, None, .1)
        with pytest.raises(ValueError):
            pf.set_chronology_probs(temporal_reverse_prob=1)
        with pytest.raises(ValueError):
            pf.set_long_window_config(long_window_prob=1)
        pf.set_aug_probs(hflip_prob=.2)
        pf.set_chronology_probs(temporal_reverse_prob=0.)
        assert pf.get_aug_probs()["hflip_prob"] == .2


def test_census_counts_once_per_clip_and_skips_void_absences(source):
    counts = g.vav_return_census(source)
    assert counts["total_clips"] == 4
    assert counts["raw_present"] == dict(t64=4, ep24=3, ep32=4, pre24=2, pre32=2,
                                         ep24_pct=75., ep32_pct=100., pre24_pct=50., pre32_pct=50.)
    assert counts["valid_sanitized"] == dict(t64=2, ep24=2, ep32=1, pre24=1, pre32=1,
                                             ep24_pct=100., ep32_pct=50., pre24_pct=50., pre32_pct=50.)
    assert counts == g.vav_return_census(source.manifest_path)
    filtered = data.VOSMemmapDataset(source.manifest_path, exclude_recording_keys=["recording0"])
    assert g.vav_return_census(filtered)["valid_sanitized"]["t64"] == 1
    with pytest.raises(ValueError, match="physical T64"):
        g.vav_return_census(g.EndpointT64View(source, 24))


def test_cli_off_keeps_native_entry_args_and_rng(monkeypatch):
    argv = ["--run-name", "control", "--t-len", "32", "--no-augment", "--seed", "3"]
    baseline = tv.build_vos_arg_parser().parse_args(argv)
    calls = []

    def native(args):
        calls.append(vars(args))
        return torch.rand(10)

    monkeypatch.setattr(tv, "train_vos", native)
    previous = builtins.__import__
    with g.bind_g83c_train_vos(tv) as run:
        assert run is native
    state = torch.get_rng_state()
    expected = torch.rand(10)
    for extra in ([], ["--g83c-teacher-policy", "off", "--no-g83c-compile-vision"]):
        torch.set_rng_state(state)
        assert torch.equal(cli.main(argv + extra), expected)
        assert calls[-1] == vars(baseline)
    assert builtins.__import__ is previous
    assert tv.DistributedVOSLoader is DistributedVOSLoader and tv.AsyncVOSBatchPrefetcher is AsyncVOSBatchPrefetcher


@pytest.mark.parametrize("args", [
    ["--g83c-endpoint-t", "16"], ["--g83c-endpoint", "24"], ["--g83c-teacher-policy", "typo"],
    ["--g83c-teacher-policy", "resident"], ["--g83c-resident-hw-t", "512:8"],
    ["--g83c-teacher-policy", "resident", "--g83c-resident-hw-t", "640:32"],
    ["--g83c-teacher-policy", "resident", "--g83c-resident-hw-t", "1024:0"],
    ["--g83c-compile-vision"],
])
def test_bad_cli(args):
    with pytest.raises(SystemExit):
        cli.parse_g83c_args(args)


def _probe_train(args):
    # Like train_vos, import WS3 locally and inspect the native signatures.
    from second_opt.vos.self_kd import SelfKDConfig, load_self_kd_teacher
    assert SelfKDConfig is self_kd.SelfKDConfig
    if args.run_name != "sampler":
        handle = load_self_kd_teacher("checkpoint")
        assert handle.accelerated
    if args.run_name == "teacher":
        return args.t_len
    assert inspect.signature(DistributedVOSLoader.__init__) == inspect.signature(data.DistributedVOSLoader.__init__)
    assert inspect.signature(AsyncVOSBatchPrefetcher.__init__) == inspect.signature(data.AsyncVOSBatchPrefetcher.__init__)
    if args.t_len == 8:
        base = data.VOSMemmapDataset(args.train_manifest, eager_open_mmaps=False)
        with closing(DistributedVOSLoader(base, 1, num_threads=0)) as base_loader:
            assert base_loader.dataset is base
        path = args.t16_manifest
    else:
        path = args.train_manifest
    ds = data.VOSMemmapDataset(path, load_siblings=True)
    loader = DistributedVOSLoader(ds, 2, shuffle=False, num_threads=0)
    assert isinstance(loader.dataset, g.EndpointT64View) and ds.t_len == 64
    with AsyncVOSBatchPrefetcher(loader, "cpu", augment=False, n_slots=2, load_distractors=True) as pf:
        assert isinstance(pf, AsyncVOSBatchPrefetcher) and isinstance(pf, g.EndpointPrefetcher)
        batch = pf.next_batch()
        other = pf.next_batch()
        assert batch.unknown_void_frames[0, -1]
        both = _concat_vos_batches([batch, other])
        assert torch.equal(both.unknown_void_frames, torch.cat([batch.unknown_void_frames, other.unknown_void_frames]))
        assert not both.target_vanished.any()
        resized = resize_vos_batch_gpu(both, 8)
        assert torch.equal(resized.unknown_void_frames, both.unknown_void_frames)
        assert not resized.valid_frame_mask[resized.unknown_void_frames].any()
        del other.target_vanished
        with pytest.raises(ValueError, match="mixed"):
            _concat_vos_batches([batch, other])
        return resized.frames.shape


@pytest.mark.parametrize("role", ["sampler", "teacher", "both", "real"])
def test_private_cli_binding(source, role, monkeypatch):
    calls = []
    original = builtins.__import__
    handle = SimpleNamespace(accelerated=False)

    class Lease:
        stats = dict(replays=1, accelerated_eager=0, eager_fallbacks=0)

        def close(self):
            calls.append("close")
            handle.accelerated = False

    def install(h, **options):
        assert h is handle
        calls.append(options)
        h.accelerated = True
        h.lease = Lease()
        return h.lease

    def load(path):
        assert path == "checkpoint"
        return handle

    monkeypatch.setattr(tv, "train_vos", _probe_train)
    monkeypatch.setattr(self_kd, "load_self_kd_teacher", load)
    monkeypatch.setattr(teacher, "install_g83c_teacher", install)
    argv = ["--run-name", role, "--no-augment"]
    if role != "sampler":
        argv += ["--g83c-teacher-policy", "resident", "--g83c-resident-hw-t", "1024:32",
                 "--g83c-compile-vision"]
    if role != "teacher":
        argv += ["--g83c-endpoint-t", "32"]
    if role == "real":
        base = source.manifest_path.with_name("base.json")
        base.write_text(json.dumps(dict(json.loads(source.manifest_path.read_text()), T=8)))
        argv += ["--train-manifest", str(base), "--t-len", "8", "--t16-real-mix-prob", "1",
                 "--t16-manifest", str(source.manifest_path), "--prog-res-stages", "16:8:1,16:32:2"]
    else:
        argv += ["--train-manifest", str(source.manifest_path)]
    result = cli.main(argv)
    assert result == (None if role == "teacher" else (4, 32, 3, 8, 8))
    if role == "sampler":
        assert not calls
    else:
        assert calls == [dict(policy="resident", resident_hw_t=(1024, 32), compile_vision=True), "close"]
    assert not handle.accelerated and self_kd.load_self_kd_teacher is load
    assert builtins.__import__ is original and tv.train_vos is _probe_train
    assert tv.DistributedVOSLoader is DistributedVOSLoader and tv.AsyncVOSBatchPrefetcher is AsyncVOSBatchPrefetcher


@pytest.mark.parametrize("extra", [
    ["--multi-obj-k", "3"], ["--t-len", "8"], ["--long-span-stride-prob", "1"],
    ["--long-window-prob", ".1"], ["--mono-multistride-t16-prob", ".5"],
    ["--temporal-stride-mode", "legacy_v2"], ["--prog-res-stages", "512:24:1,1024:32:1"],
])
def test_reject_mixed_horizons_and_temporal_replacement(source, monkeypatch, extra):
    monkeypatch.setattr(tv, "train_vos", lambda args: pytest.fail("should reject before startup"))
    with pytest.raises(ValueError):
        cli.main(["--run-name", "invalid", "--g83c-endpoint-t", "24",
                  "--train-manifest", str(source.manifest_path), *extra])


def test_failure_releases_private_teacher(monkeypatch):
    handle = SimpleNamespace()

    def run(args):
        from second_opt.vos.self_kd import load_self_kd_teacher

        load_self_kd_teacher()
        raise LookupError("train failure")

    class Lease:
        stats = {}

        def close(self):
            handle.closed = True

    def install(h, **kw):
        assert kw["policy"] == "caller" and kw["compile_vision"] is False
        h.lease = Lease()
        return h.lease

    monkeypatch.setattr(tv, "train_vos", run)
    monkeypatch.setattr(self_kd, "load_self_kd_teacher", lambda: handle)
    monkeypatch.setattr(teacher, "install_g83c_teacher", install)
    with pytest.raises(LookupError, match="train failure"):
        cli.main(["--run-name", "test", "--g83c-teacher-policy", "caller", "--no-g83c-compile-vision"])
    assert handle.closed


def test_fake_gpu_eligibility_precedes_warp_and_event(monkeypatch):
    seen = []
    pf = object.__new__(g.EndpointPrefetcher)
    pf._copy_stream = SimpleNamespace(record_event=lambda: seen.append("ready") or 7)
    batch = SimpleNamespace(target_vanished=torch.ones(1, 4, dtype=torch.bool))

    def parent(self, rgb, masks, valid, *args, **kw):
        seen.append("warp")
        valid.zero_()
        return batch, 3, "rng"

    monkeypatch.setattr(g.g67._GuardedPrefetcher, "_run_gpu_aug_from_tensors", parent)
    rgb = torch.zeros(1, 4, 2, 16, 3)
    ignore = torch.zeros(1, 4, 2, 2, dtype=torch.uint8)
    ignore[:, 1] = 255
    ignore[:, 2, 0, 0] = 255
    valid = torch.tensor([[True, True, True, False]])
    result = pf._run_gpu_aug_from_tensors(rgb, None, valid, ignore, None, None, None,
                                          has_ignore=True, has_distractor=False)
    assert result == (batch, 7, "rng") and seen == ["warp", "ready"]
    assert batch.target_vanished.tolist() == [[True, False, True, False]]
    monkeypatch.setattr(g.g67._GuardedPrefetcher, "_run_gpu_aug_from_tensors",
                        lambda *a, **kw: (None, 3, None))
    assert pf._run_gpu_aug_from_tensors(rgb, None, valid, ignore, None, None, None,
                                        has_ignore=True, has_distractor=False) == (None, 3, None)
    assert seen == ["warp", "ready"]


def test_census_matches_native_event_extractor_and_empty_denominator():
    rng = np.random.default_rng(83)
    n = 100
    valid = rng.random((n, 64)) > .4
    present = rng.random((n, 64)) > .2
    ignore = rng.random((n, 64)) > .25
    void = rng.random((n, 64)) > .2
    shard = SimpleNamespace(read_valid_row=valid.__getitem__, read_present_row=present.__getitem__,
                            read_all_ignore_flags=ignore.__getitem__)

    class Fixture:
        t_len = 64
        _unknown_void_local = [frozenset(np.flatnonzero(row)) for row in void]
        shards = [shard]
        shard_ids = np.zeros(n)
        local_ids = np.arange(n)

        def __len__(self):
            return n

    result = g.vav_return_census(Fixture())
    for name, pos in {"t64": np.arange(64), "ep24": _positions(24), "ep32": _positions(32),
                      "pre24": np.arange(24), "pre32": np.arange(32)}.items():
        expected = sum(bool(data.extract_reapp_and_absent_events(
            valid[i, pos], present[i, pos], unknown_void=void[i, pos], all_ignore=ignore[i, pos])[0])
                       for i in range(n))
        assert result["valid_sanitized"][name] == expected
    present.fill(False)
    counts = g.vav_return_census(Fixture())
    assert counts["valid_sanitized"]["ep32_pct"] is None and counts["raw_present"]["t64"] == 0


def test_cpu_training_aug_fixed_chronology_and_worker_exception(source, monkeypatch):
    ds = g.EndpointT64View(source, 24)
    loader = DistributedVOSLoader(ds, 2, shuffle=False, num_threads=2)
    with g.EndpointPrefetcher(loader, "cpu", training=True, augment=True, n_slots=2, dtype=torch.float32,
                              aug_kwargs=dict(affine_prob=0., hflip_prob=0., color_jitter_prob=0.)) as pf:
        batch = pf.next_batch()
        assert torch.equal(batch.unknown_void_frames[0], torch.from_numpy(_full_row(source, 0, 24)[-1]))
        assert not batch.target_vanished.any()
        assert pf.aug_kwargs["temporal_stride_mode"] == "off"
        assert all(pf.aug_kwargs[name] == 0 for name in g._CHRONOLOGY)

    def fail(*args):
        raise ValueError("injected read error")

    monkeypatch.setattr(source, "read_clip_strided", fail)
    with _prefetch(source, 24) as pf:
        with pytest.raises((RuntimeError, ValueError)) as failure:
            pf.next_batch()
        assert "injected read error" in str(failure.value) + str(failure.value.__cause__)
    assert not pf._thread.is_alive()


def test_resize_reapplies_disappearance_and_supervision_mask(source, monkeypatch):
    def resized(batch, hw):
        result = resize_vos_batch_gpu(batch, hw)
        result.target_masks[:, 2] = 0
        return result

    monkeypatch.setattr(tv, "resize_vos_batch_gpu", resized)
    args = SimpleNamespace(t_len=24, train_manifest=source.manifest_path)
    with ExitStack() as cleanup, _prefetch(source, 24) as pf:
        resize = g._endpoint_bindings(tv, args, 24, cleanup, [])["resize_vos_batch_gpu"]
        batch = pf.next_batch()
        batch.supervise_frame_mask = torch.ones_like(batch.valid_frame_mask)
        output = resize(batch, 8)
        assert output.target_vanished[:, 2].all()
        assert not output.valid_frame_mask[:, 2].any() and not output.supervise_frame_mask[:, 2].any()
        assert not output.distractor_mask[:, 2].any()
        assert batch.valid_frame_mask[:, 2].all() and batch.supervise_frame_mask.all()


def test_independent_views_and_flush(source):
    with _prefetch(source, 24) as short, _prefetch(source, 32) as long:
        first = short.next_batch()
        second = long.next_batch()
        assert first.frames.size(1) == 24 and second.frames.size(1) == 32
        assert torch.equal(first.frames[:, (0, -1)], second.frames[:, (0, -1)])
        short.flush_gpu_queue(flush_host=True, rewind_to_consumed=True)
        a, b = short.next_batch(), long.next_batch()
        assert torch.equal(a.frames[:, (0, -1)], b.frames[:, (0, -1)])
        assert torch.equal(a.unknown_void_frames[:, (0, -1)], b.unknown_void_frames[:, (0, -1)])
        assert a.dataset_ids.tolist() == b.dataset_ids.tolist() == [1, 1]
    assert source.t_len == 64


def test_invalid_domain_or_padding_before_worker(source, monkeypatch):
    with monkeypatch.context() as mp:
        mp.setattr(source, "_clip_num_frames", np.array([63, 64, 64, 64]))
        with pytest.raises(ValueError, match="beyond num_frames"):
            g.EndpointT64View(source, 24)
    view = g.EndpointT64View(source, 24)
    with closing(DistributedVOSLoader(view, 1, num_threads=1)) as loader:
        monkeypatch.setattr(source, "dataset_ids", np.array([0, 1, 2, 2**32]))
        with pytest.raises(ValueError, match="dataset_ids"):
            g.EndpointPrefetcher(loader, "cpu")
        assert loader._cursor == 0


@pytest.mark.parametrize("field", [0, 1, 2, 3, 4, "distractor_buf", "unknown_void_out"])
def test_zero_stride_output_rejected_before_any_write(source, field):
    view = g.EndpointT64View(source, 24)
    with closing(DistributedVOSLoader(view, 1, num_threads=0)) as loader:
        buffers = _buffers(1, 24)
        extra = dict(distractor_buf=np.full_like(buffers[1], 77), unknown_void_out=np.zeros((1, 24), bool))
        dest = buffers if isinstance(field, int) else extra
        buf = dest[field]
        # Every time position aliases frame zero. The view remains writable.
        dest[field] = np.lib.stride_tricks.as_strided(
            buf, shape=buf.shape, strides=(buf.strides[0], 0, *buf.strides[2:]))
        with pytest.raises(ValueError, match="C-contiguous"):
            g.fill_endpoint_host(loader, np.array([0]), *buffers, **extra)
        assert not extra["unknown_void_out"].any()
        assert all(np.all(buf == 77) for buf in (*buffers, extra["distractor_buf"]))
