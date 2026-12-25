"""CPU tests for the G68A wrapper and the pinned live PR-2I evaluator."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from itertools import groupby
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

with pytest.MonkeyPatch.context() as _imports:
    _imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import run_g63b_eval_vos_streaming as runner

ROOT = runner._discover_root(None)
with runner._evaluator(ROOT) as ev:
    assert Path(ev.__file__).resolve().parents[1] == ROOT


def _unexpected(*args, **kwargs):
    pytest.fail("Unexpected CUDA or model access")


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("SECOND_HYENA_OWNED_CUDA_BUILD", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "_lazy_init", _unexpected)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _hooks():
    return (ev.build_arg_parser, ev.load_streaming_model, ev.iter_infer_videos_batched,
            ev.compute_config_hash, ev.infer_video, sys.path[:], sys.dont_write_bytecode)


def test_root_discovery_and_pin(tmp_path, monkeypatch):
    assert runner._discover_root(None) == runner._discover_root(ROOT / "src") == ROOT
    monkeypatch.setattr(sys, "path", [])
    assert runner._discover_root(None) == runner._REPO.parent / "cache/walnut_pr2k_src"
    assert runner._sha(Path(ev.__file__)) == runner._EVAL_SHA256 == "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
    with pytest.raises(ValueError, match="pr2i-root"):
        runner._discover_root(tmp_path)
    path = tmp_path / "results_vos/eval_vos_streaming.py"
    path.parent.mkdir()
    path.write_text("raise AssertionError('wrong evaluator')")
    with pytest.raises(RuntimeError, match="b920b5e"), runner._evaluator(tmp_path):
        pytest.fail("unverified evaluator")


@pytest.mark.parametrize("mode,which,size,alias", [
    ("strict", "ema", 512, "davis"), ("chunk4", "raw", 1024, "lvos"), ("strict", "raw", 512, "sav"),
])
def test_forwarding(monkeypatch, mode, which, size, alias):
    before = _hooks()
    flags = ["--shard", "5/8", "--dataset", alias, "--mode", mode, "--which", which,
             "--ckpt", "model 1.pt", "--out-dir=some dir", "--img-size", str(size),
             "--video-subset-manifest", "sub set.json", "--rgb-norm=minus1_1",
             "--stream-hmm-v4", "--no-device-frame-ring", "--protocol", "official"]

    def main(argv):
        assert argv == flags
        parsed = ev.build_arg_parser().parse_args(argv)
        assert parsed.datasets == {"davis": "davis2017", "lvos": "lvos_v2", "sav": "sav"}[alias]
        assert parsed.img_size == size and parsed.out == Path("some dir")
        assert parsed.shard == "5/8" and parsed.mode == mode and parsed.which == which
        return 17

    monkeypatch.setattr(ev, "main", main)
    assert runner.main(["--pr2i-root", str(ROOT), "--g63b-mode=eager", *flags[:2],
                        "--g63b-require-eligible", "--", *flags[2:]]) == 17
    assert _hooks() == before


def test_parser_and_help(capsys):
    flags = ["--unknown", "ab c", "--datasets=davis2017,lvos_v2", "--out", "x"]
    opts, forwarded = runner._parse_args(["--g63b-require-eligible", "--", *flags])
    assert forwarded == flags and opts.g63b_mode == "cuda_graph" and opts.g63b_require_eligible
    opts, forwarded = runner._parse_args(["--", *flags, "--g63b-mode", "off"])
    assert forwarded == flags and opts.g63b_mode == "off"
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--g63b-mode=oops"])
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in ("--g63b-ckpt-list", "--g63b-frame-cache-gb", "--shard", "--g63b-mode", "--g63b-require-eligible", "--out-dir", "--certify-out-json",
                 "--eval-resolution", "--which model", "--g63b-kv-policy", "--g63b-mf-delayed-rel",
                 "--g63b-qm-vis-gate", "--g63b-ic2-dyn-decay", "--g63b-zero-copy-kv", "--g63b-area-rescue",
                 "--g63b-anchor-warp-min-dice", "--g63b-share-video-stem", "--g63b-balance-shards"):
        assert flag in help_text


@pytest.mark.parametrize("size", [512, 1024])
def test_walnut_aliases(size):
    with runner._evaluator(ROOT):
        parser = ev.build_arg_parser()
        native = parser.parse_args(["--which", "raw", "--img-size", str(size)])
        assert parser.parse_args(["--which=model", "--eval-resolution", str(size)]) == native
        assert parser.parse_args(["--which", "model", f"--eval-resolution={size}"]) == native
        assert parser.parse_args(["--img-size", "640"]).img_size == 640
        assert parser.parse_args([]).which == "ema"
        with pytest.raises(SystemExit):
            parser.parse_args(["--eval-resolution", "640"])


@pytest.mark.parametrize("flag", ["--merge-shards", "--merge-only"])
def test_gpu_free_merge(tmp_path, monkeypatch, flag):
    for rank in range(2):
        shard = dict(config=dict(config_hash=ev.compute_config_hash({})), shard_idx=rank,
                     num_shards=2, object_records=[], total_forwards=0)
        (tmp_path / f"shard_{rank}_of_2.objects.json").write_text(json.dumps(shard))
    monkeypatch.setattr(ev, "load_streaming_model", _unexpected)
    monkeypatch.setattr(runner, "_provider", _unexpected)
    monkeypatch.setattr(torch.cuda, "is_available", _unexpected)
    expected = ev.merge_shard_outputs(tmp_path)
    (tmp_path / "summary.json").unlink()
    stats = tmp_path / "stats.json"
    runner.main(["--g63b-require-eligible", "--g63b-stats-json", str(stats), "--", flag, str(tmp_path)])
    assert json.loads((tmp_path / "summary.json").read_text()) == expected
    result = json.loads(stats.read_text())
    assert result["success"] and result["streams"] == result["models_loaded"] == result["steps"] == 0


class Student(torch.nn.Module):
    def __init__(self, iou=True):
        super().__init__()
        self.config = SimpleNamespace(preset_name="student", causal_temporal=True, dustbin_ref_tokens=256)
        self.qm_refiner = SimpleNamespace(active_loop_k=2)
        self.iou = iou
        self.eval()

    def forward(self, frames, prompt, return_aux=False):
        # Distinct per-frame logits expose stale inputs and borrowed-buffer aliases.
        mask = 2 * prompt[:, None] - 1 + frames[:, :, :1] * 1.2
        occ = frames[:, :, 1, 0, 0, None]
        out = dict(mask_logits=mask, occ_logits=occ, qm_coarse_logits=mask[..., ::4, ::4])
        if self.iou:
            out["mem_quality"] = dict(pred_iou=occ.sigmoid())
        return out


class FakeStream:
    """A single mutable output and prompt, with a graph-like fixed address contract."""

    def __init__(self, model, *, cuda_graph, dtype, k_mem, allow_live_repo, **controller):
        assert allow_live_repo is True and k_mem == 16 and dtype is torch.float32
        self.controller = controller
        self.gdn2_gluon_calls = self.gdn2_wave6_calls = 0
        self.model = model
        self.graph = cuda_graph
        self.dustbin = dict(scale_norm_dustbin=True, dustbin_ref_tokens=model.config.dustbin_ref_tokens)
        self.u1_rope_policy = runner._provider()._effective_u1_rope_policy(model)
        self._graphs = []
        self._stem_graph = object() if controller.get("share_video_stem") else None
        self.stem_cache_hits = self.stem_cache_misses = self.stem_replays = 0
        self.cache = None
        self.replays = self.steps = self.closed = 0
        self.prompts = []
        self.buffer = {}
        self.prompt = None
        self._engine = SimpleNamespace(
            _materialize_prompt_kv=lambda: None,
            _snapshot_mutable_state=lambda: [], _anchor_ptr_sig=lambda: (self.prompt.data_ptr(),),
            _prompt_area_t=None, phi0_in=None, m0_2ch_in=None, phi0_mid=None, m0_2ch_mid=None,
            dec_state=SimpleNamespace(), kv_banks={0: SimpleNamespace(n_valid=0)})

    @property
    def graph_active(self):
        return bool(self._graphs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def swap_weights_inplace(self, state_dict):
        assert self.cache is None
        self.model.load_state_dict(state_dict, strict=True)
        self.step_idx = 0

    @contextmanager
    def video_stem_scope(self, capacity):
        assert self.cache is None and capacity == runner._BLOCK + 1
        self.cache = {}
        try:
            yield
        finally:
            self.cache = None

    def _stage(self, frame, frame_idx):
        if self._stem_graph is None:
            return
        if self.cache is not None and frame_idx in self.cache:
            assert torch.equal(frame, self.cache[frame_idx])
            self.stem_cache_hits += 1
        else:
            self.stem_cache_misses += 1
            self.stem_replays += int(self.graph)
            if self.cache is not None:
                self.cache[frame_idx] = frame.clone()

    def reset(self, frame, prompt, *, frame_idx=None):
        self._stage(frame, frame_idx)
        assert frame.shape[:2] == (1, 3) and prompt.shape[:2] == (1, 1)
        self.prompts.append((frame.clone(), prompt.clone()))
        if self.prompt is None:
            self.prompt = torch.empty_like(prompt)
            self._engine.phi0_in = self.prompt
        self.prompt.copy_(prompt)
        self.step_idx = 1
        self._engine.kv_banks[0].n_valid = 0
        if self.graph and not self._graphs:
            self._graphs = [object() for _ in range(15)]
        return self._out(frame)

    def _out(self, frame):
        result = self.model(frame[:, None], self.prompt)
        if self.model.iou:
            result["pred_iou"] = result.pop("mem_quality")["pred_iou"]
        for k, v in result.items():
            if k not in self.buffer:
                self.buffer[k] = torch.empty_like(v)
            self.buffer[k].copy_(v)
        return self.buffer

    @property
    def fifo_step(self):
        return torch.arange(self.step_idx - 14, self.step_idx)[None]

    def step(self, frame, *, frame_idx=None):
        self._stage(frame, frame_idx)
        bank = self._engine.kv_banks[0]
        assert bank.n_valid == min(14, self.step_idx - 1)
        bank.n_valid = min(14, self.step_idx)
        self.step_idx += 1
        self.steps += 1
        self.replays += int(self.graph)
        return self._out(frame)

    def close(self):
        self.closed += 1
        self._graphs.clear()


@pytest.fixture
def fake(monkeypatch):
    model, streams = Student(), []

    def build(*args, **kwargs):
        streams.append(FakeStream(*args, **kwargs))
        return streams[-1]

    def load(path, *, which="ema", **kwargs):
        return model, dict(which=which, ckpt_rgb_norm="minus1_1", ckpt_sha256="sha")

    provider = runner._provider()
    monkeypatch.setattr(provider, "_PRESET", "student")
    monkeypatch.setattr(provider, "build_pr2i_128m_o1_cudagraph_streamer", build)
    monkeypatch.setattr(ev, "load_streaming_model", load)
    return model, streams


def _video(n=35, obj_starts=(0, 3, 15, 16), name="v", dataset="lvos_v2"):
    mask = np.zeros((12, 23), dtype=bool)
    mask[2:10, 4:14] = True
    objs = tuple(ev.ObjectInferencePrompt(2 * i + 1, start, np.roll(mask, 4*i, axis=1))
                 for i, start in enumerate(obj_starts))
    return ev.VideoInferenceInput(
        dataset, name, f"{dataset}:{name}", tuple(Path(name) / f"{i}.jpg" for i in range(n)),
        tuple(str(i) for i in range(n)), mask.shape, tuple(range(n)), 6., objs, dataset != "sav")


def _image(path):
    return np.random.default_rng(int(path.stem) + 10 * len(path.parent.name)).integers(
        0, 256, size=(12, 23, 3), dtype=np.uint8)


@pytest.fixture
def pixels(monkeypatch):
    monkeypatch.setattr(ev, "load_rgb_image_u8", _image)


def _factory(model, size=16, **opts):
    cfg = ev.SlidingWindowConfig(img_size=size, window_size=16, mem_policy="recent_fifo", **opts)
    return lambda: ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")


def _assert_masks(actual, expected):
    for view in ("indep_masks_packed", "merged_masks_packed", "hmm_indep_masks_packed",
                 "hmm_merged_masks_packed"):
        a, b = getattr(actual, view), getattr(expected, view)
        if b is None:
            assert a is None
            continue
        assert a.keys() == b.keys()
        for oid in b:
            assert a[oid].keys() == b[oid].keys()
            for t in b[oid]:
                np.testing.assert_array_equal(a[oid][t], b[oid][t])


@pytest.mark.parametrize("mode", ["strict", "chunk4"])
@pytest.mark.parametrize("norm,iou", [("imagenet", True), ("minus1_1", False), ("none", True)])
def test_multiobject_delayed_entries_and_reuse(fake, pixels, mode, norm, iou):
    model, streams = fake
    model.iou = iou
    a = _video(obj_starts=(0, 3, 15, 16, 34))
    b = _video(12, (4, 7), "second", "sav")
    factory = _factory(model, rgb_norm=norm, quality_source="pred_iou", occ_logit_offset=-0.3)
    kwargs = dict(mode=mode, img_size=16, stream_hmm_v4=True, stream_logodds_merge=True,
                  stream_inter_area=True, resize_policy="anisotropic_area", io_workers=1)
    expected = [ev.infer_video(x, factory, **kwargs) for x in (a, b)]
    report = runner._report(ROOT, "cuda_graph")
    with runner._hooks(ev, "cuda_graph", True, report):
        ev.load_streaming_model("ema.pt")
        results = list(ev.iter_infer_videos_batched([a, b], factory, **kwargs))
        repeat = ev.infer_video(a, factory, **kwargs)
    stream, = streams
    assert stream.closed == 1 and len(stream.prompts) == 12
    assert report["eligible"] and report["streams"] == report["captures"] == 1
    assert report["videos"] == 3 and report["graphs"] == 15
    assert report["steps"] == report["replays"] == 2 * (34 + 31 + 19 + 18) + 7 + 4
    assert repeat.frame_meta == results[0][1].frame_meta
    _assert_masks(repeat, results[0][1])
    for idx, res in results:
        _assert_masks(res, expected[idx])
        assert res.object_prompts == expected[idx].object_prompts
        for oid, meta in res.frame_meta.items():
            p = res.object_prompts[oid]
            assert list(meta) == list(range(p + 1, len(res.frame_stems)))
            for t, row in meta.items():
                assert row.window_len == min(16, t - p + 1)
                assert row.mem_indices == list(range(max(t - 14, p + 1), t))
                assert (row.pred_iou is not None) == iou
                native = expected[idx].frame_meta[oid][t]
                for key in ("occ_prob", "q_score", "pred_iou", "hmm_v3b_p"):
                    assert getattr(row, key) == getattr(native, key)
    for (frame, mask), obj in zip(stream.prompts[:5], a.objects, strict=True):
        raw = ev.resize_rgb_u8_to_square(_image(a.frame_paths[obj.prompt_frame_idx]), 16,
                                         use_inter_area=True, resize_policy="anisotropic_area")
        ref = raw.float().mul_(1 / 255)
        if norm != "none":
            ad = factory()
            ref.sub_(ad._im_mean[0, 0]).mul_(ad._im_inv_std[0, 0])
        assert torch.equal(frame[0], ref)
        assert torch.equal(mask[0], ev.resize_mask_bool_to_square(obj.prompt_mask, 16))


def test_long_sparse_track_with_multiple_geometries(fake, pixels, monkeypatch):
    model, streams = fake
    report = runner._report(ROOT, "eager")
    preload = ev.preload_video_frames_u8
    lengths = []

    def bounded(paths, *args, **kwargs):
        lengths.append(len(paths))
        return preload(paths, *args, **kwargs)

    monkeypatch.setattr(ev, "preload_video_frames_u8", bounded)
    video = replace(_video(2003, (2,)), eval_frame_indices=(2, 7, 2002))
    with runner._hooks(ev, "eager", True, report):
        ev.load_streaming_model("raw.pt", which="raw")
        result = ev.infer_video(video, _factory(model), img_size=16, io_workers=1)
        for size in (32, 16):
            ev.infer_video(_video(5, (0,)), _factory(model, size), img_size=size, io_workers=1)
    assert max(lengths) <= runner._BLOCK and sum(lengths) == 2013
    assert report["streams"] == 2 and report["steps"] == 2008
    assert report["captures"] == report["replays"] == 0
    assert [s.closed for s in streams] == [1, 1]
    assert set(result.frame_meta[1]) == {7, 2002}
    assert result.frame_meta[1][2002].mem_indices == list(range(1988, 2002))


def test_iou_extraction():
    mask = torch.zeros(1, 1, 1, 16, 16)
    out = dict(mask_logits=mask, occ_logits=torch.ones(1, 1, 1), qm_coarse_logits=mask[..., ::4, ::4])
    assert runner._extract(out)[2] is None
    assert runner._extract(out)[3] is out["qm_coarse_logits"]
    out["mem_quality"] = {"pred_iou": torch.tensor([[0.25]])}
    assert runner._extract(out)[2].item() == 0.25
    out["pred_iou"] = torch.tensor([[[0.5]]])
    assert runner._extract(out)[2].item() == 0.5
    with pytest.raises(ValueError, match="K=1"):
        runner._extract(dict(out, mask_logits=mask.expand(1, 1, 2, 16, 16)))


@pytest.mark.parametrize("phase", ["reset", "step", "commit", "close", "recapture"])
def test_cleanup_on_failure(fake, pixels, tmp_path, monkeypatch, phase):
    model, streams = fake
    stats = tmp_path / "nested/rank.json"

    def main(argv):
        ev.load_streaming_model("student.pt")
        ev.infer_video(_video(6, (0, 2)), _factory(model), img_size=16, io_workers=1)

    def fail(*args, **kwargs):
        raise RuntimeError(phase)

    monkeypatch.setattr(ev, "main", main)
    if phase == "commit":
        monkeypatch.setattr(ev._StreamingVideoRunner, "commit_step_outputs", fail)
    elif phase == "close":
        close = FakeStream.close

        def bad_close(self):
            close(self)
            fail()

        monkeypatch.setattr(FakeStream, "close", bad_close)
    elif phase == "recapture":
        reset = FakeStream.reset

        def recapture(self, *args):
            self._graphs.clear()
            return reset(self, *args)

        monkeypatch.setattr(FakeStream, "reset", recapture)
    else:
        monkeypatch.setattr(FakeStream, phase, fail)
    before = _hooks()
    with pytest.raises(RuntimeError, match=phase):
        runner.main(["--g63b-require-eligible", "--g63b-stats-json", str(stats)])
    assert _hooks() == before
    assert len(streams) == streams[0].closed == 1
    assert not json.loads(stats.read_text())["success"]


@pytest.mark.parametrize("mode", ["off", "eager", "cuda_graph"])
def test_require_eligible_rejects_bad_checkpoint(fake, monkeypatch, mode):
    student, streams = fake
    student.config.causal_temporal = False
    monkeypatch.setattr(ev, "main", lambda args: ev.load_streaming_model("incompatible.pt"))
    before = _hooks()
    with pytest.raises(RuntimeError, match="ineligible|off"):
        runner.main(["--g63b-mode", mode, "--g63b-require-eligible"])
    assert _hooks() == before and not streams


def test_strict_loader_error_propagates(monkeypatch):
    # A failed EMA load must never be retried as raw.
    calls = []

    def load(path, **kwargs):
        calls.append(kwargs["which"])
        raise KeyError("no EMA")

    monkeypatch.setattr(ev, "load_streaming_model", load)
    monkeypatch.setattr(ev, "main", lambda args: ev.load_streaming_model("raw.pt", which="ema"))
    before = _hooks()
    with pytest.raises(KeyError, match="no EMA"):
        runner.main(["--g63b-require-eligible"])
    assert calls == ["ema"] and _hooks() == before


def test_provider_rejection_and_optional_fallback(fake, pixels, monkeypatch, tmp_path):
    model, streams = fake
    path = tmp_path / "side.json"

    def reject(*args, **kwargs):
        raise ValueError("not a clean 128M export")

    def main(argv):
        ev.load_streaming_model("wrong.pt")
        return ev.infer_video(_video(4, (0,)), _factory(model), img_size=16, io_workers=1)

    monkeypatch.setattr(ev, "main", main)
    monkeypatch.setattr(runner, "_build_stream", reject)
    with pytest.raises(RuntimeError, match="clean 128M"):
        runner.main(["--g63b-require-eligible"])
    result = runner.main(["--g63b-stats-json", str(path)])
    report = json.loads(path.read_text())
    assert not streams and len(result.frame_meta[1]) == 3
    assert report["success"] and not report["eligible"] and "clean 128M" in report["fallback"]
    assert runner.main(["--g63b-mode", "off"]).frame_meta == result.frame_meta


@pytest.mark.parametrize("option", ["tta", "replay", "diagnostics"])
def test_incompatible_options_fail_closed(fake, pixels, option):
    model, streams = fake
    factory = _factory(model, tta="hflip" if option == "tta" else "none",
                       diag_occ_components=option == "diagnostics")
    with pytest.raises(RuntimeError, match="sliding-window"), runner._hooks(
            ev, "eager", True, runner._report(ROOT, "eager")):
        ev.load_streaming_model("ckpt.pt")
        ev.infer_video(_video(4, (0,)), factory, img_size=16,
                       replay_mem_map={} if option == "replay" else None)
    assert streams == []


def test_direct_dispatch_checks_adapter_memory(fake, pixels):
    model, streams = fake
    cfg = ev.SlidingWindowConfig(img_size=16, window_size=8, mem_policy="recent_fifo")
    with pytest.raises(RuntimeError, match="--window 16 --mem-policy recent_fifo"), runner._hooks(
            ev, "eager", True, runner._report(ROOT, "eager")):
        ev.load_streaming_model("ckpt.pt")
        ev.infer_video(_video(4, (0,)), lambda: ev.SlidingWindowStreamingAdapter(model, cfg), img_size=16)
    assert not streams


def test_atomic_stats_cleanup(tmp_path, monkeypatch):
    stats = tmp_path / "rank.json"
    stats.write_text('{"old": true}')
    before = _hooks()
    monkeypatch.setattr(ev, "main", lambda argv: None)
    real_replace = runner.os.replace
    calls = []

    def check(src, dst):
        assert src != dst and src.parent == dst.parent and dst == stats
        assert json.loads(dst.read_text()) == {"old": True}
        assert json.loads(src.read_text())["success"]
        calls.append(src)
        if len(calls) == 1:
            raise OSError("disk failure")
        real_replace(src, dst)

    monkeypatch.setattr(runner.os, "replace", check)
    with pytest.raises(OSError, match="disk failure"):
        runner.main(["--g63b-stats-json", str(stats)])
    assert list(tmp_path.iterdir()) == [stats] and _hooks() == before
    runner.main(["--g63b-stats-json", str(stats)])
    assert len(calls) == 2 and json.loads(stats.read_text())["version"] == "v3"
    assert list(tmp_path.iterdir()) == [stats]


@pytest.mark.parametrize("name", ["summary.json", "per_frame.jsonl", "shard_1_of_2.objects.json"])
def test_protect_official_outputs(name, tmp_path):
    with pytest.raises(ValueError, match="separate"):
        runner.main(["--g63b-stats-json", str(tmp_path / name)])


@pytest.mark.parametrize("sidecar", ["--g63b-stats-json", "--certify-out-json"])
@pytest.mark.parametrize("flag", ["--ckpt", "--val-manifest", "--val-blocklist",
                                  "--video-subset-manifest", "--replay-mem-jsonl"])
def test_protect_inputs(tmp_path, monkeypatch, sidecar, flag):
    monkeypatch.setattr(ev, "main", _unexpected)
    monkeypatch.setattr(runner, "certify_runner", _unexpected)
    source = tmp_path / ("student.pt" if flag == "--ckpt" else "input.json")
    original = b"\x80\x04checkpoint" if flag == "--ckpt" else b'{"keep": 1}\n'
    source.write_bytes(original)
    link = tmp_path / "link.json"
    link.symlink_to(source)
    hardlink = tmp_path / "hardlink.json"
    hardlink.hardlink_to(source)
    extra = [] if flag == "--ckpt" else ["--ckpt", "model.pt"]
    for dest in (source, link, hardlink):
        with pytest.raises(ValueError, match="separate"):
            runner.main([sidecar, str(dest), "--", *extra, f"{flag}={source}", "--out", str(tmp_path)])
        assert source.read_bytes() == dest.read_bytes() == original
        assert link.is_symlink()


@pytest.mark.parametrize("bad", [["--unknown-option"], ["--img-size", "oops"], ["--which", "bad"],
                                 ["--g63b-mode=bad"], ["--help"], ["--ckpt"]])
def test_bad_cli_never_writes_sidecars(tmp_path, bad):
    ckpt, val = tmp_path / "student.pt", tmp_path / "val.json"
    ckpt.write_bytes(b"\x00checkpoint")
    val.write_bytes(b'{"shards": []}\n')
    stats, cert = tmp_path / "stats.json", tmp_path / "cert.json"
    for dest in (ckpt, val, stats):
        with pytest.raises(SystemExit):
            runner.main(["--g63b-stats-json", str(dest), "--certify-out-json", str(cert),
                         "--ckpt", str(ckpt), "--val-manifest", str(val), *bad])
        assert ckpt.read_bytes() == b"\x00checkpoint"
        assert val.read_bytes() == b'{"shards": []}\n'
        assert not stats.exists() and not cert.exists()


def test_missing_native_arguments_and_invalid_shard_skip_stats(tmp_path):
    stats = tmp_path / "stats.json"
    with pytest.raises(SystemExit):
        runner.main(["--g63b-stats-json", str(stats), "--ckpt", "student.pt"])
    with pytest.raises(ValueError, match="shard"):
        runner.main(["--g63b-stats-json", str(stats), "--shard", "2/2"])
    assert not stats.exists()


@pytest.mark.parametrize("filename,payload", [("weights.pt", b"{}"), ("bad.json", b"\xffbinary")])
def test_protect_existing_artifacts(tmp_path, filename, payload):
    artifact = tmp_path / filename
    artifact.write_bytes(payload)
    stats = tmp_path / "stats.json"
    for args in (["--g63b-stats-json", str(artifact)],
                 ["--g63b-stats-json", str(stats), "--certify-out-json", str(artifact)]):
        with pytest.raises(ValueError, match="non-JSON"):
            runner.main([*args, "--ckpt", "student.pt"])
        assert artifact.read_bytes() == payload and not stats.exists()


@pytest.mark.parametrize("flags,name", [
    ([], "summary.json"), (["--protocol", "both"], "internal/per_frame.jsonl"),
    (["--shard", "1/2"], "shard_1_of_2.objects.json"), (["--shard", "0/2"], "per_frame.shard_0_of_2.jsonl"),
    (["--merge-shards", "."], "summary.json"),
])
def test_native_output_cannot_overwrite_input(tmp_path, monkeypatch, flags, name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ev, "main", _unexpected)
    ckpt = tmp_path / "student.pt"
    ckpt.write_bytes(b"keep")
    output = tmp_path / name
    output.parent.mkdir(exist_ok=True)
    output.symlink_to(ckpt)
    with pytest.raises(ValueError, match="separate"):
        runner.main(["--g63b-stats-json", "stats.json", "--ckpt", str(ckpt), "--out-dir", ".", *flags])
    assert ckpt.read_bytes() == b"keep" and not Path("stats.json").exists()


@pytest.fixture
def davis(tmp_path):
    return _davis_split(tmp_path, [("first", 1, 6), ("second", 2, 6)])


def _davis_split(tmp_path, videos):
    """Small real PR-2I validation split, including a locked subset and native PNG labels."""
    data = tmp_path / "davis2017/DAVIS"
    split = data / "ImageSets/2017/val.txt"
    split.parent.mkdir(parents=True)
    split.write_text("".join(f"{name}\n" for name, _, _ in videos))
    entries = []
    for name, count, frames in videos:
        jpeg = data / "JPEGImages/Full-Resolution" / name
        png = data / "Annotations/Full-Resolution" / name
        for directory in (jpeg, png):
            directory.mkdir(parents=True)
        labels = np.zeros((12, 23), np.uint8)
        labels[1:10, 2:9] = 1
        if count == 2:
            labels[4:8, 12:18] = 3
        for t in range(frames):
            Image.fromarray(_image(jpeg / f"{t}.jpg")).save(jpeg / f"{t:05d}.jpg")
            Image.fromarray(np.roll(labels, t, axis=1)).save(png / f"{t:05d}.png")
        entries.append(dict(recording_key=f"davis2017:{name}", n_objects=count, n_scored_frames=(frames - 1) * count))
    (tmp_path / "meta.json").write_text(json.dumps(dict(clips=[dict(dataset="davis2017", **e) for e in entries])))
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(shards=[dict(path=".")])))
    val.with_suffix(".sha256").write_text(runner._sha(val))
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(dict(videos=entries, source_val_manifest_sha256=runner._sha(val),
                                      canonical_subset_sha256=ev.compute_subset_manifest_sha256(entries))))
    return ["--ckpt", "student.pt", "--which", "raw", "--datasets", "davis2017", "--data-root", str(tmp_path),
            "--val-manifest", str(val), "--video-subset-manifest", str(subset), "--stream-hmm-v4",
            "--window", "16", "--mem-policy", "recent_fifo", "--device", "cpu",
            "--score-workers", "1", "--img-size", "16"]


@pytest.mark.parametrize("mode", ["eager", "cuda_graph"])
@pytest.mark.parametrize("window,policy", [(8, "recent_fifo"), (16, "quality"), (8, "quality")])
def test_window_and_memory_eligibility(fake, davis, tmp_path, mode, window, policy):
    _, streams = fake
    stats = tmp_path / "stats.json"
    args = ["--g63b-mode", mode, "--g63b-stats-json", str(stats), *davis,
            "--window", str(window), "--mem-policy", policy, "--shard", "0/2", "--out", str(tmp_path)]
    message = "G63B O(1) requires --window 16 --mem-policy recent_fifo"
    with pytest.raises(RuntimeError) as exc:
        runner.main(["--g63b-require-eligible", *args])
    assert message in str(exc.value)
    shard = tmp_path / "shard_0_of_2.objects.json"
    assert not shard.exists() and not (tmp_path / "per_frame.shard_0_of_2.jsonl").exists()
    runner.main(args)
    report = json.loads(stats.read_text())
    assert report["success"] and not report["eligible"] and report["fallback"] == message
    assert not streams
    cfg = json.loads(shard.read_text())["config"]
    assert cfg["streaming_engine"] == "sliding_window"
    assert cfg["window_size"] == window and cfg["mem_policy"] == policy
    assert cfg.pop("config_hash") == ev.compute_config_hash(cfg)


def test_stream_build_fallback_merges_with_off(fake, davis, tmp_path, monkeypatch):
    def reject(ad, graph, controller):
        raise ValueError("unsupported stream")

    monkeypatch.setattr(runner, "_build_stream", reject)
    for rank, mode in enumerate(("off", "cuda_graph")):
        runner.main(["--g63b-mode", mode, *davis, "--shard", f"{rank}/2", "--out", str(tmp_path)])
    cfg = ev.merge_shard_outputs(tmp_path)["config"]
    assert cfg["cohort_verified"] and cfg["streaming_engine"] == "sliding_window"


@pytest.mark.parametrize("mode", ["eager", "cuda_graph"])
def test_native_merge_rejects_mixed_engines(fake, davis, tmp_path, mode):
    def run(rank, engine):
        runner.main(["--g63b-mode", engine, *davis, "--shard", f"{rank}/2", "--out", str(tmp_path)])
        cfg = json.loads((tmp_path / f"shard_{rank}_of_2.objects.json").read_text())["config"]
        assert cfg.pop("config_hash") == ev.compute_config_hash(cfg)
        return cfg

    native = run(0, "off")
    stateful = run(1, mode)
    assert native.pop("streaming_engine") == "sliding_window"
    assert stateful.pop("streaming_engine") == "g63b_o1_stateful"
    meta = stateful.pop("accelerator")
    assert meta["name"] == "G63B" and meta["revision"] == meta["runner_revision"] == "v3"
    assert meta["controller"]["kv_policy"] == "fifo"
    assert meta["dustbin"] == dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)
    assert meta["source_sha256"]["g68a"] == runner._sha(runner._MODULE)
    assert native == stateful
    with pytest.raises(ValueError, match="Config hash mismatch"):
        ev.main(["--merge-shards", str(tmp_path)])
    with pytest.raises(ValueError, match="Config hash mismatch"):
        runner.main(["--merge-shards", str(tmp_path)])
    assert not (tmp_path / "summary.json").exists()
    fake[0].config.dustbin_ref_tokens = 4096
    run(0, mode)
    with pytest.raises(ValueError, match="Config hash mismatch"):
        ev.main(["--merge-shards", str(tmp_path)])
    fake[0].config.dustbin_ref_tokens = 256
    run(0, "cuda_graph" if mode == "eager" else "eager")
    ev.main(["--merge-shards", str(tmp_path)])
    cfg = json.loads((tmp_path / "summary.json").read_text())["config"]
    assert cfg["cohort_verified"] and cfg["streaming_engine"] == "g63b_o1_stateful"


def test_real_sharding_scoring_and_parity(fake, davis, tmp_path):
    _, streams = fake
    arms = {}
    before = _hooks()
    for mode in ("eager", "cuda_graph", "off"):
        out = tmp_path / mode
        for rank in range(2):
            stats = out / f"rank{rank}.json"
            flags = ["--g63b-require-eligible"] if mode != "off" else []
            runner.main(["--g63b-mode", mode, *flags, "--g63b-stats-json", str(stats), "--",
                         *davis, "--shard", f"{rank}/2", "--out-dir", str(out)])
            report = json.loads(stats.read_text())
            assert report["success"] and report["which"] == "raw"
            if mode != "off":
                assert report["eligible"] and report["rgb_norm"] == "minus1_1"
                assert report["videos"] == report["streams"] == 1
                assert report["steps"] == 5 * report["resets"]
        runner.main(["--merge-shards", str(out)])
        rows = [json.loads(line) for line in (out / "per_frame.jsonl").read_text().splitlines()]
        summary = json.loads((out / "summary.json").read_text())
        assert len(rows) == 15 and summary["schema_version"] == 1
        assert all({"j", "f", "jf", "jf_merged", "q_score", "hmm_v3b_p"} <= row.keys() for row in rows)
        cfg = summary["config"]
        assert cfg["cohort_verified"] and cfg["merged_from_shards"] == 2
        assert cfg.pop("streaming_engine") == ("sliding_window" if mode == "off" else "g63b_o1_stateful")
        if mode != "off":
            assert cfg.pop("accelerator") == report["accelerator"]
        del cfg["config_hash"]
        ds = summary["datasets"]["davis2017"]
        for view in ("merged", "independent", "hmm_v3b_independent", "hmm_v3b_merged"):
            assert ds[view]["n_scored_frames"] == 15 and 0 <= ds[view]["J_and_F"] <= 1
        for key in ("max_shard_wall_s", "total_shard_wall_s"):
            del cfg[key]
        arms[mode] = rows, summary
    assert _hooks() == before and len(streams) == 4 and all(s.closed == 1 for s in streams)
    assert arms["cuda_graph"] == arms["eager"] == arms["off"]


@pytest.mark.parametrize("backend", ["pytorch", "triton"])
def test_certification_applies_arch1_to_both_gates(monkeypatch, backend):
    args = runner._cert_args(ev, ["--ckpt", "student.pt", "--override-arch1", "on"])
    g = runner._provider()
    model = g._student("cpu", 64, dustbin_ref_tokens=256).eval()
    assert g._dustbin_policy(model) == dict(scale_norm_dustbin=False, dustbin_ref_tokens=256)

    def load(path, **kwargs):
        assert kwargs["hyena_backend"] == backend
        return model, {}

    monkeypatch.setattr(ev, "load_streaming_model", load)
    student, _ = runner._cert_student(ev, args, "cpu", backend)
    assert g._dustbin_policy(student) == dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)


def test_certification_calculation_and_parity_failure():
    row = dict(metrics={"J": 0.6}, per_frame_sha256="a", cohort={"n_videos": 2},
               max_shard_wall_s=3., total_shard_wall_s=4.)
    arms = {"eager": dict(row, max_shard_wall_s=6.), "cuda_graph": row,
            "off": dict(row, max_shard_wall_s=12., per_frame_sha256="b")}
    speed, projection = runner._compare_arms(arms)
    assert speed == {"off": 4., "eager": 2.}
    assert projection["wall_s"]["cuda_graph"] == 4 * 325 / 16
    arms["eager"]["per_frame_sha256"] = "changed"
    with pytest.raises(RuntimeError, match="parity"):
        runner._compare_arms(arms)


@pytest.mark.parametrize("bad", [["--window", "8"], ["--mem-policy", "quality"]])
def test_certification_rejects_incompatible_memory(tmp_path, bad):
    stats, cert = tmp_path / "stats.json", tmp_path / "cert.json"
    with pytest.raises(ValueError, match="--window 16 --mem-policy recent_fifo"):
        runner.main(["--ckpt", "student.pt", "--certify-out-json", str(cert),
                     "--g63b-stats-json", str(stats), *bad])
    assert not stats.exists() and not cert.exists()


@pytest.mark.parametrize("features", ["legacy", "share_only", "balance_only", "both",
                                      "native_drift", "metric_drift", "different_recurrences",
                                      "graph_hash_drift", "graph_metric_drift"])
def test_certification_cli(fake, davis, monkeypatch, tmp_path, features):
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as cert

    monkeypatch.setattr(runner, "_CERT_ROOT", tmp_path)
    monkeypatch.setattr(cert, "_environment", lambda: (torch.device("cpu"), {"gpu": "simulated"}))
    monkeypatch.setattr(cert, "files_sha256", lambda *a: dict(module="m", tests="t", checkpoint="sha"))
    def stream_case(*args, **kwargs):
        assert kwargs["controller"]["protect_recent"] == 2
        return {"frames": 64, "replays": 64}

    monkeypatch.setattr(cert, "_stream_case", stream_case)
    monkeypatch.setattr(runner._provider(), "_VERSION", "v3", raising=False)
    benchmark = runner._benchmark_arm
    scratch = set()
    balance = features not in ("legacy", "share_only")
    share = features not in ("legacy", "balance_only")

    def checked_arm(ev, root, argv, folder, mode, checkpoint_sha, controller, overrides, **opts):
        parent = folder.parent.resolve()
        assert parent.is_relative_to("/home") and parent.is_dir()
        scratch.add(parent)
        if folder.name == "off_balanced":
            assert balance and mode == "off" and opts == {"balance_shards": True}
        else:
            assert folder.name == mode
            assert bool(opts.get("balance_shards")) == (balance and mode == "cuda_graph")
            assert bool(opts.get("share_video_stem")) == (share and mode == "cuda_graph")
        assert not controller.get("share_video_stem")
        arm = benchmark(ev, root, argv, folder, mode, checkpoint_sha, controller, overrides, **opts)
        if folder.name == "off_balanced":
            if features == "native_drift":
                arm["per_frame_sha256"] = "mismatch"
            if features == "metric_drift":
                arm["metrics"] = {}
        if features == "different_recurrences" and mode == "off":
            # Both native arms agree with each other but differ from both G28 arms.
            arm.update(metrics={"J_and_F": 0.5}, per_frame_sha256="sliding-window")
        if mode == "cuda_graph":
            if features == "graph_hash_drift":
                arm["per_frame_sha256"] = "mismatch"
            if features == "graph_metric_drift":
                arm["metrics"] = {}
        return arm

    monkeypatch.setattr(runner, "_benchmark_arm", checked_arm)
    davis[davis.index("--device") + 1] = "auto"
    davis[davis.index("--which") + 1] = "model"
    dest, stats = tmp_path / "cert.json", tmp_path / "stats.json"
    flags = ["--g63b-balance-shards"] if balance else []
    if share:
        flags.append("--g63b-share-video-stem")
    command = ["--certify-out-json", str(dest), "--g63b-stats-json", str(stats), "--g63b-kv-policy", "spread",
               "--g63b-protect-recent", "2", *flags, "--", *davis]
    if features.endswith("_drift"):
        message = "G63B graph/eager" if features.startswith("graph_") else "Native balanced"
        with pytest.raises(RuntimeError, match=message + " parity failed"):
            runner.main(command)
    else:
        runner.main(command)
    assert len(scratch) == 1 and not scratch.pop().exists()
    result = json.loads(dest.read_text())
    assert json.loads(stats.read_text())["success"] == result["passed"]
    assert "native_parity" not in result
    gate = result["parity_gate_1"]
    assert gate["passed"] == (not features.startswith("graph_"))
    assert gate["identical_metrics"] == (features != "graph_metric_drift")
    assert gate["identical_per_frame"] == (features != "graph_hash_drift")
    arms = result["davis_2_shard"]
    assert ("off_balanced" in arms) == balance
    if balance:
        assert result["native_balanced_parity"] == dict(identical_metrics=features != "metric_drift",
                                                       identical_per_frame=features != "native_drift")
        assert all(r["mode"] == "off" and r["balance_inactive"] is None for r in arms["off_balanced"]["ranks"])
    else:
        assert "native_balanced_parity" not in result
    if flags:
        assert result["sliding_window_vs_o1"] == dict(
            identical_metrics=features not in ("different_recurrences", "graph_metric_drift"),
            identical_per_frame=features not in ("different_recurrences", "graph_hash_drift"))
    else:
        assert "sliding_window_vs_o1" not in result
    if features.endswith("_drift"):
        assert not result["passed"]
        return
    if share:
        assert sum(r["stem_cache_hits"] for r in arms["cuda_graph"]["ranks"]) == 6
    assert result["passed"] and result["stale_sections"] == [] and result["version"] == "v3"
    assert result["which"] == "raw"
    assert result["files_sha256"]["tests"] == runner._sha(Path(__file__))
    assert result["parity_gate_2"]["frames"] == 6
    assert result["parity_gate_2"]["controller"] == fake[1][0].controller
    assert result["parity_gate_2"]["controller"]["kv_policy"] == "spread"
    assert result["parity_gate_2"]["controller"]["protect_recent"] == 2
    assert result["accelerator"]["controller"]["protect_recent"] == 2
    assert result["parity_gate_2"]["max_abs"]["qm_coarse_logits"] == 0
    assert result["projection_8x_b300_325v"]["gpus"] == 8
    assert all(len(row["ranks"]) == 2 for row in result["davis_2_shard"].values())


def test_real_g63b_cpu_interleaved_vs_isolated(pixels, monkeypatch):
    """Check the actual G28 state buffers, including distinct eager prefix lengths."""
    g = runner._provider()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(68)
        student = g._student("cpu", 64).eval().requires_grad_(False)
    monkeypatch.setattr(ev, "load_streaming_model", lambda *a, **kw: (student, {}))
    monkeypatch.setattr(runner, "_BLOCK", 3)
    before = tuple(student._load_state_dict_post_hooks)
    factory = _factory(student, 64, dtype="float32", rgb_norm="minus1_1")
    video = _video(5, (0, 1))
    report = runner._report(ROOT, "eager")
    with runner._hooks(ev, "eager", True, report):
        ev.load_streaming_model("in-memory")
        together = ev.infer_video(video, factory, img_size=64, stream_hmm_v4=True, io_workers=1)
        for obj in video.objects:
            alone = ev.infer_video(replace(video, objects=(obj,)), factory,
                                   img_size=64, stream_hmm_v4=True, io_workers=1)
            oid = obj.object_id
            assert together.frame_meta[oid] == alone.frame_meta[oid]
            for view in ("indep_masks_packed", "hmm_indep_masks_packed"):
                for t, expected in getattr(alone, view)[oid].items():
                    np.testing.assert_array_equal(getattr(together, view)[oid][t], expected)
    assert tuple(student._load_state_dict_post_hooks) == before
    assert report["steps"] == 14 and report["streams"] == 1 and report["resets"] == 4


def test_infer_video_512_mid_video_failure_cleans_corr_pool(monkeypatch):
    import threading
    g = runner._provider()
    student = g._student("cpu", 64).eval().requires_grad_(False)
    monkeypatch.setattr(ev, "load_streaming_model", lambda *a, **kw: (student, {}))
    monkeypatch.setattr(runner, "_BLOCK", 2)
    factory = _factory(student, 512, dtype="float32", rgb_norm="minus1_1")
    video = _video(4, (0,))
    report = runner._report(ROOT, "eager")
    orig_preload = ev.preload_video_frames_u8
    calls = {"n": 0}
    seen = {}

    def _preload_then_boom(paths, img_size, **kwargs):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("mid-video failure")
        return [torch.zeros((3, img_size, img_size), dtype=torch.uint8) for _ in paths]

    orig_cls = ev._StreamingVideoRunner

    def _wrapped_runner(*args, **kwargs):
        r = orig_cls(*args, **kwargs)
        seen["runner"] = r
        return r

    with runner._hooks(ev, "eager", True, report):
        ev.load_streaming_model("in-memory")
        monkeypatch.setattr(ev, "_StreamingVideoRunner", _wrapped_runner)
        monkeypatch.setattr(ev, "preload_video_frames_u8", _preload_then_boom)
        with pytest.raises(RuntimeError, match="mid-video failure"):
            ev.infer_video(video, factory, img_size=512, stream_hmm_v4=True, io_workers=1)
    r = seen["runner"]
    assert r._corr_pool is None
    assert len(r._corr_frame_cache) == 0
    assert len(r._pair_corr_cache) == 0
    assert not any(t.name.startswith("vos-corr") for t in threading.enumerate())


def test_controller_flags_frozen_model_and_retained_history(fake, pixels, monkeypatch):
    model, streams = fake
    model.weight = torch.nn.Parameter(torch.ones(1))
    opts, rest = runner._parse_args([
        "--g63b-kv-policy", "transformed_age_qual", "--g63b-qm-prompt-alpha", "0.0625",
        "--g63b-protect-recent", "2",
        "--g63b-qm-vis-gate", "--g63b-ic2-dyn-decay", "0.94", "--g63b-ic2-slot-aligned",
        "--g63b-mf-delayed-rel", "--g63b-zero-copy-kv", "--g63b-pool-kv"])
    assert not rest
    policy = runner._controller(opts)
    assert policy["quality_mode"] == "occ_fg_conf" and policy["min_commit_qual"] == .12
    report = runner._report(ROOT, "eager", policy)
    monkeypatch.setattr(FakeStream, "fifo_step", property(
        lambda self: torch.tensor([[-1] * 13 + [1]])))
    with runner._hooks(ev, "eager", True, report):
        ev.load_streaming_model("student.pt")
        result = ev.infer_video(_video(26, (4,)), _factory(model), img_size=16, io_workers=1)
    assert not model.weight.requires_grad and streams[0].controller == policy
    assert result.frame_meta[1][25].mem_indices == [5]
    assert policy["protect_recent"] == report["accelerator"]["controller"]["protect_recent"] == 2
    assert report["accelerator"]["controller"]["mf_num_mature"] == 4
    assert report["accelerator"]["controller"]["asym_kv_mode"] == "pool_t_gt_0"


def test_policy_is_bound_to_shard_hash(fake, davis, tmp_path):
    for i, policy in enumerate(("spread", "transformed_age_qual")):
        runner.main(["--g63b-kv-policy", policy, *davis, "--shard", f"{i}/2", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="Config hash mismatch"):
        ev.merge_shard_outputs(tmp_path)


def test_causal_gate_rejects_full_controller_drift(pixels):
    g = runner._provider()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(68)
        student = g._student("cpu", 64).eval().requires_grad_(False)
    video = _video(5, (0,))
    fifo = runner._causal_gate(ev, student, video, "minus1_1")
    assert fifo["passed"] and fifo["controller"]["kv_policy"] == "fifo"
    with pytest.raises(RuntimeError, match="causal prefix parity failed.*transformed_age_qual"):
        runner._causal_gate(ev, student, video, "minus1_1", g.FULL_CONTROLLER)


@pytest.mark.parametrize("mode", ["eager", "cuda_graph"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("gluon,wave", [(0, 0), (6, 0), (8, 1)])
def test_benchmark_rejects_one_bad_dispatch_rank(monkeypatch, tmp_path, mode, rank, gluon, wave):
    def run(ev, argv, mode, required, stats):
        bad = argv[argv.index("--shard") + 1] == f"{rank}/2"
        stats.update(ckpt_sha256="sha", streams=1, resets=1, steps=3, dtype="torch.bfloat16",
                     gdn2_gluon_calls=gluon if bad else 8, gdn2_wave6_calls=wave if bad else 0)

    monkeypatch.setattr(runner, "_run", run)
    with pytest.raises(RuntimeError, match=f"GDN2 dispatch failure in {mode} rank {rank}"):
        runner._benchmark_arm(None, ROOT, [], tmp_path, mode, "sha")


@pytest.mark.parametrize("pool", [False, True])
def test_cold_eager_prompt_parking_preserves_both_tracks(pool):
    g = runner._provider()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        model = g._student("cpu", 64).eval()
    # Exercise real pooling on this small grid despite the production size threshold.
    for block in model.blocks:
        if hasattr(block.mixer, "asym_kv_min_hw"):
            block.mixer.asym_kv_min_hw = 2
    frames, masks = g._video(64, 3, torch.float32, 2, torch.device("cpu"), 71)

    def stream():
        return g.build_pr2i_128m_o1_cudagraph_streamer(model, cuda_graph=False, pool_kv=pool)

    with stream() as reference, stream() as shared:
        expected, parked = [], []
        for obj in range(2):
            prompt = masks[:, obj:obj+1]
            reference.reset(frames[obj], prompt)
            expected.append([{k: v.clone() for k, v in reference.step(frame).items()} for frame in frames[2:]])
            shared.reset(frames[obj], prompt)
            if obj == 0:
                assert all(b.t0_k is not None for b in shared._engine.kv_banks.values())
            parked.append(runner._TrackState(shared))
            for bank in shared._engine.kv_banks.values():
                assert bank.t0_k is bank.t0_v is None
                assert bank.L == (4 if pool else 16)
                assert bank.buf_k is not None and bank.buf_v is not None and bank.n_valid == 0
        for t, frame in enumerate(frames[2:]):
            for obj, state in enumerate(parked):
                state.restore(shared)
                out = shared.step(frame)
                for k in g._LOGITS:
                    assert g._bitwise(out[k], expected[obj][t][k])
                state.save(shared)


def test_protect_recent_cli_limits_and_shard_hash(fake, davis, tmp_path):
    assert runner._controller(runner._parse_args([])[0])["protect_recent"] == 0
    for value in ("-1", "14", "True", "2.0"):
        with pytest.raises(SystemExit):
            runner._parse_args(["--g63b-protect-recent", value])
    for i, value in enumerate(("0", "2")):
        runner.main(["--g63b-kv-policy", "transformed_age_qual", "--g63b-protect-recent", value,
                     *davis, "--shard", f"{i}/2", "--out", str(tmp_path)])
    with pytest.raises(ValueError, match="Config hash mismatch"):
        ev.merge_shard_outputs(tmp_path)


@torch.no_grad()
def test_real_s2_g65_wrapped_checkpoint_preserves_mf_policy(tmp_path, monkeypatch):
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as train
    from gb300_speedup_lab.walnut_h4k4_lab import run_g63b_certify_128m_ckpt as cert
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g62_pr2i_stage3_realsoup_repin_sm103 import ProbeTeacher

    if not train._S2_STUDENT.is_file():
        pytest.skip("requires real S2 student checkpoint")
    g = runner._provider()
    monkeypatch.setattr(g, "_WORK", tmp_path)
    device = torch.device("cpu")
    raw = train._load_student(train._student(device, 64), train._S2_STUDENT)
    mf = raw.mid_corr_block.mf_bank
    mf.scale_norm_dustbin, mf.dustbin_ref_tokens = True, 256
    policy = dict(scale_norm_dustbin=False, dustbin_ref_tokens=1024, overrides={
        "mid_corr_block.mf_bank": dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)})
    assert g._effective_dustbin_policy(raw) == policy
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=7)
    with train.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge:
        clean = bridge.export_clean_student()
    expected = clean(frames, prompt, return_aux=False)["mask_logits"]

    def check(model):
        assert g._effective_dustbin_policy(model) == policy
        logits = model(frames, prompt, return_aux=False)["mask_logits"]
        assert (logits - expected).abs().max().item() == 0.

    check(raw.eval())
    exported = g._certify_export(raw, clean, frames, prompt)
    assert exported["dustbin"] == policy and exported["bitwise_max_abs"] == 0.
    path = tmp_path / "wrapped.pt"
    state = clean.state_dict()
    assert state._metadata[""]["g65_dustbin"] == policy
    payload = dict(model_config=clean.config.to_dict(), model_state_dict=state,
                   g3_qm_cfg=clean.qm_refiner.cfg.to_dict())
    torch.save(payload, path)
    ckpt = cert._Checkpoint.load(path, cert._sha(path), "auto")
    assert ckpt.key == "model_state_dict" and ckpt.which == "raw"
    student = cert._build_student(g, ckpt, None)
    student.load_state_dict(ckpt.state, strict=True)
    reference, _, native = cert._load_eval(ev, ckpt, student, device)
    assert native
    for model in (student, reference):
        cert._check_weights(g, model, ckpt.state)
        check(model)
        model.mid_corr_block.mf_bank.dustbin_ref_tokens = 1024
        with pytest.raises(RuntimeError, match="serialized dustbin"):
            cert._check_weights(g, model, ckpt.state)
    args = runner._cert_args(ev, ["--ckpt", str(path), "--which", "raw"])
    check(runner._cert_student(ev, args, "cpu", "pytorch")[0])
    for mode in ("off", "eager"):
        with runner._hooks(ev, mode, False, runner._report(ROOT, mode)):
            loaded, _ = ev.load_streaming_model(path, which="raw", hyena_backend="pytorch")
            check(loaded)
            with pytest.raises(RuntimeError, match="serialized dustbin"):
                ev.apply_model_arch_overrides(loaded, override_arch1="off")
    state._metadata[""]["g65_dustbin"] = dict(policy, dustbin_ref_tokens=512)
    torch.save(payload, path)
    broken = cert._Checkpoint.load(path, cert._sha(path), "raw")
    with pytest.raises(ValueError, match="model_config conflicts"):
        cert._build_student(g, broken, None)
    with pytest.raises(ValueError, match="model_config conflicts"):
        runner._cert_student(ev, args, "cpu", "pytorch")


def test_cli_policy_integer_bounds():
    grid, tokens = "--g63b-u1-ref-hw", "--g63b-dustbin-ref-tokens"
    limit = 1 << 24
    opts, _ = runner._parse_args([grid, str(limit), tokens, str(limit)])
    assert opts.g63b_u1_ref_hw == (limit, limit) and opts.g63b_dustbin_ref_tokens == limit
    for oversized in (limit + 1, 10**400):
        for flag, value in ((grid, str(oversized)), (grid, f"32,{oversized}"), (tokens, str(oversized))):
            with pytest.raises(SystemExit) as exc:
                runner._parse_args([flag, value])
            assert exc.value.code == 2


def test_u1_cli_and_invalid_policy_flags():
    opts, _ = runner._parse_args([])
    assert opts.g63b_u1_ref_hw is opts.g63b_dustbin_ref_tokens is None
    grid, tokens = "--g63b-u1-ref-hw", "--g63b-dustbin-ref-tokens"
    opts, forwarded = runner._parse_args([grid, "64", tokens, "4096", "--", "--img-size", "512"])
    assert opts.g63b_u1_ref_hw == (64, 64) and opts.g63b_dustbin_ref_tokens == 4096
    assert forwarded == ["--img-size", "512"]
    for bad in ("", "0", "-2", "1.0", "a", "1_024", "+2", " 8"):
        for flag in (grid, tokens):
            with pytest.raises(SystemExit):
                runner._parse_args([flag, bad])
    for bad in ("1,0", "64,", "2,3,4", ",32", "64, 8"):
        with pytest.raises(SystemExit):
            runner._parse_args([grid, bad])
    with pytest.raises(SystemExit):
        runner._parse_args([grid, "64", grid, "32"])
    with pytest.raises(ValueError, match="conflicts"):
        runner.main([tokens, "4096", "--override-arch1", "off"])


@torch.no_grad()
def test_u1_native_checkpoint_and_cli_provenance(tmp_path, monkeypatch, pixels):
    g = runner._provider()
    model = g._student("cpu", 64).eval()
    state = model.state_dict()
    native = g._effective_u1_rope_policy(model)
    path, stats = tmp_path / "model.pt", tmp_path / "stats.json"
    payload = dict(model_config=model.config.to_dict(), model_preset=g._PRESET, model_state_dict=state,
                   g3_qm_cfg=model.qm_refiner.cfg.to_dict())
    torch.save(payload, path)
    args = runner._cert_args(ev, ["--ckpt", str(path), "--which", "raw"])
    legacy, meta = runner._cert_student(ev, args, "cpu", "pytorch")
    assert "g65_u1_rope" not in meta and g._u1_rope_policy(legacy) == native
    del legacy
    policy = dict(g._u1_rope_settings(True, (64, 64)), overrides={"blocks.5.mixer": native})
    state._metadata[""]["g65_u1_rope"] = policy
    payload["dustbin_policy"] = g._dustbin_policy(model)
    torch.save(payload, path)
    del model, state, payload
    loaded, meta = runner._cert_student(ev, args, "cpu", "pytorch")
    assert g._u1_rope_policy(loaded) == meta["g65_u1_rope"] == policy
    del loaded

    def main(argv):
        student, _ = ev.load_streaming_model(path, which="raw", device="cpu", hyena_backend="pytorch")
        ev.apply_model_arch_overrides(student)
        ev.infer_video(_video(3, (0,)), _factory(student, 64, dtype="float32"), img_size=64, io_workers=1)

    monkeypatch.setattr(ev, "main", main)
    for flags, rope, dustbin in (
            ([], policy, g._dustbin_settings(False, 1024)),
            (["--g63b-u1-ref-hw", "32,48", "--g63b-dustbin-ref-tokens", "4096"],
             g._u1_rope_settings(True, (32, 48)), g._dustbin_settings(True, 4096))):
        runner.main(["--g63b-mode", "eager", "--g63b-stats-json", str(stats), *flags])
        report = json.loads(stats.read_text())
        assert report["eligible"] and report["steps"] == 2
        assert report["u1_rope_policy"] == report["accelerator"]["u1_rope_policy"] == rope
        assert report["dustbin_policy"] == report["accelerator"]["dustbin_policy"] == dustbin


@pytest.mark.parametrize("flags", [["--ckpt=x"], ["--out", "dir"], ["--out-dir=x"], ["--merge-only=x"],
                                   ["--merge-shards", "dir"], ["--self-test"], ["--certify-out-json", "x"]])
def test_list_conflicts(flags):
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--g63b-ckpt-list", "unused", "--", *flags])


@pytest.mark.parametrize("value", ["-1", "inf", "nan"])
def test_list_cache_budget(value):
    with pytest.raises(SystemExit, match="2"):
        runner._parse_args(["--g63b-frame-cache-gb", value])


def test_list_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "main", _unexpected)
    spec = tmp_path / "spec.json"
    stats = tmp_path / "stats.json"
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"private")
    first = dict(out=str(tmp_path / "first"), ckpt=str(ckpt))
    second = dict(first, out=str(tmp_path / "second"))
    args = ["--g63b-ckpt-list", str(spec), "--g63b-stats-json", str(stats)]
    opts, rest = runner._parse_args(args)
    assert not rest and opts.g63b_frame_cache_gb == 32 and opts.g63b_ckpt_list == spec
    spec.write_text("[")
    with pytest.raises(json.JSONDecodeError):
        runner.main(args)
    for bad in ([], {}, {"checkpoints": [first], "extra": 1}, [1], [{}], [dict(first, name=1)],
                [dict(first, which="bad")], [dict(first, ckpt=" ")], [dict(first, typo=True)],
                [dict(first, out_dir="other")], [first, dict(first, out=first["out"] + "/.")],
                [first, dict(second, stats_json=str(spec))], [first, dict(second, stats_json=str(stats))],
                [first, dict(second, stats_json=str(ckpt))]):
        spec.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            runner.main(args)
    spec.write_text(json.dumps([first, dict(second, ckpt=str(tmp_path / "missing"))]))
    with pytest.raises(FileNotFoundError):
        runner.main(args)
    path = Path(second["out"]) / "per_frame.jsonl"
    path.parent.mkdir()
    path.write_text("preserve me")
    spec.write_text(json.dumps([first, second]))
    with pytest.raises(ValueError, match="non-JSON"):
        runner.main(args)
    assert not stats.exists() and not Path(first["out"]).exists()
    assert path.read_text() == "preserve me"


@pytest.mark.parametrize("protocol,folder", [("official", ""), ("both", "official"), ("both", "internal")])
def test_list_reserves_png_trees_and_json_sidecars(tmp_path, monkeypatch, protocol, folder):
    monkeypatch.setattr(ev, "main", _unexpected)
    spec = tmp_path / "spec.json"
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"private")
    first = dict(out=str(tmp_path / "first"), ckpt=str(ckpt))
    second = dict(first, out=str(tmp_path / "second"))
    png = Path(first["out"]) / folder / "preds_png"
    png.mkdir(parents=True)
    flags = ["--g63b-ckpt-list", str(spec), "--save-png", "--protocol", protocol]
    for destination in (png / "video/stats.json", tmp_path / "wrong.png"):
        spec.write_text(json.dumps([dict(second, stats_json=str(destination)), first]))
        with pytest.raises(ValueError, match="parent or child|[.]json suffix"):
            runner.main(flags)
        spec.write_text(json.dumps([first, second]))
        with pytest.raises(ValueError, match="parent or child|[.]json suffix"):
            runner.main([*flags, "--g63b-stats-json", str(destination)])
        assert not destination.exists()
    spec.write_text(json.dumps([first, dict(second, out=str(png / "nested"))]))
    with pytest.raises(ValueError, match="parent or child"):
        runner.main(flags)
    assert not list(png.iterdir())
    link = png / "stats.json"
    link.symlink_to(tmp_path / "external.json")
    spec.write_text(json.dumps([dict(second, stats_json=str(link)), first]))
    with pytest.raises(ValueError, match="parent or child"):
        runner.main(flags)
    assert link.is_symlink()


@pytest.mark.parametrize("writer", ["entry", "global", "native"])
def test_list_protects_shard_metadata(tmp_path, monkeypatch, writer):
    monkeypatch.setattr(ev, "main", _unexpected)
    root = tmp_path / "cache"
    meta = root / "shard/meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text('{"clips":[]}')
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(cache_root=str(root), shards=[dict(path="shard")])))
    spec, ckpt, out = tmp_path / "spec.json", tmp_path / "student.pt", tmp_path / "out"
    ckpt.touch()
    job = dict(ckpt=str(ckpt), out=str(out))
    args = ["--g63b-ckpt-list", str(spec), "--val-manifest", str(val)]
    if writer == "native":
        out.mkdir()
        (out / "summary.json").hardlink_to(meta)
    elif writer == "entry":
        job["stats_json"] = str(meta)
    else:
        args += ["--g63b-stats-json", str(meta)]
    spec.write_text(json.dumps([job]))
    with pytest.raises(ValueError, match="separate paths"):
        runner.main(args)
    assert meta.read_text() == '{"clips":[]}'


def test_list_cache_rechecks_firewall_inputs(tmp_path, monkeypatch):
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(shards=[dict(path=".")])))
    meta = tmp_path / "meta.json"
    meta.write_text('{"clips":[{"dataset":"sav","recording_key":"sav:a"}]}')
    split = tmp_path / "sav/sav_test/sav_test.txt"
    split.parent.mkdir(parents=True)
    # Even a filesystem reporting identical stat fields must invalidate on content.
    monkeypatch.setattr(runner, "_file_identity", lambda path: str(path))
    with runner.ExitStack() as stack:
        runner._cache_discovery(stack, ev)

        def firewall():
            return ev.discover_val_videos([], data_root=tmp_path, val_manifest_path=val,
                                          val_blocklist_path=None)[1]

        initial = firewall()
        assert firewall() is initial
        meta.write_text(meta.read_text().replace("sav:a", "sav:b"))
        assert firewall().allowed_recording_keys == {"sav:b"}
        split.write_text("a")
        assert firewall().test_recording_keys == {"sav:a"}
        split.write_text("b")
        with pytest.raises(RuntimeError, match="Eval firewall violation"):
            firewall()
        split.unlink()
        assert not firewall().test_recording_keys
        for lock in (val.with_suffix(".sha256"), Path(f"{val}.sha256")):
            lock.write_text("0" * 64)
            with pytest.raises(RuntimeError, match="Manifest SHA-256 mismatch"):
                firewall()
            lock.write_text(runner._sha(val))
            locked = firewall()
            lock.unlink()
            assert firewall() is not locked
        meta.unlink()
        with pytest.raises(FileNotFoundError):
            firewall()


def test_list_cache_rechecks_dataset_controls_and_prompt(tmp_path, davis):
    root = tmp_path / "davis2017/DAVIS"
    with runner.ExitStack() as stack:
        runner._cache_discovery(stack, ev)

        def discover():
            return ev.discover_val_videos(["davis2017"], data_root=tmp_path,
                                          val_manifest_path=tmp_path / "val.json", val_blocklist_path=None)[0]

        assert len(discover()) == 2
        (root / "ImageSets/2017/val.txt").write_text("first\n")
        assert len(discover()) == 1
        prompt = root / "Annotations/Full-Resolution/first/00000.png"
        Image.fromarray(np.full((12, 23), 5, np.uint8)).save(prompt)
        assert discover()[0].object_ids == (5,)
        (root / "JPEGImages/Full-Resolution/first/00001.jpg").unlink()
        with pytest.raises(RuntimeError, match="jpeg count"):
            discover()


def test_list_cache_rechecks_lvos_and_sav_discovery(tmp_path):
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(shards=[dict(path=str(tmp_path))])))
    clips = [dict(dataset=ds, recording_key=f"{ds}:v") for ds in ("lvos_v2", "sav")]
    (tmp_path / "meta.json").write_text(json.dumps(dict(clips=clips)))
    lvos, sav = tmp_path / "lvos_v2/valid/valid", tmp_path / "sav/sav_val"
    for images in (lvos / "JPEGImages/v", sav / "JPEGImages_24fps/v"):
        images.mkdir(parents=True)
        Image.new("RGB", (16, 16)).save(images / "000.jpg")
    ann = sav / "Annotations_6fps/v/1"
    ann.mkdir(parents=True)
    Image.new("L", (16, 16), 1).save(ann / "000.png")
    split, metadata = sav / "sav_val.txt", lvos / "meta.json"
    split.write_text("v\n")
    metadata.write_text('{"videos":{"v":{"objects":{"1":{"frame_range":{"start":"000"}}}}}}')
    with runner.ExitStack() as stack:
        runner._cache_discovery(stack, ev)

        def discover():
            return ev.discover_val_videos(["lvos_v2", "sav"], data_root=tmp_path,
                                          val_manifest_path=val, val_blocklist_path=None)[0]

        tasks = discover()
        assert len(tasks) == 2 and discover()[0] is tasks[0]
        metadata.write_text('{"videos":{}}')
        assert [t.dataset for t in discover()] == ["sav"]
        split.write_text("")
        assert discover() == []


def test_list_cache_invalidates_changed_files(tmp_path, monkeypatch):
    frame, val, block, subset = (tmp_path / name for name in ("frame", "val", "block", "subset"))
    for path in (frame, val, block, subset):
        path.write_text("1")

    def decode(paths, size, **kwargs):
        return [torch.tensor(int(path.read_text())) for path in paths]

    def discover(datasets, **kwargs):
        return [val.read_text() + block.read_text()], object()

    def select(tasks, manifest_path, firewall):
        return tasks, dict(version=manifest_path.read_text())

    monkeypatch.setattr(ev, "preload_video_frames_u8", decode)
    monkeypatch.setattr(ev, "discover_val_videos", discover)
    monkeypatch.setattr(ev, "apply_video_subset_manifest", select)
    stats = {}
    with runner.ExitStack() as stack:
        runner._cache_frames(stack, ev, 128, stats)
        runner._cache_discovery(stack, ev)
        read = ev.preload_video_frames_u8
        assert read([frame], 1)[0] == read([frame], 1)[0] == 1
        frame.write_text("22")
        assert read([frame], 1)[0] == 22
        replacement = tmp_path / "new"
        replacement.write_text("33")
        stamp = frame.stat().st_mtime_ns
        runner.os.utime(replacement, ns=(stamp, stamp))
        replacement.replace(frame)
        assert read([frame], 1)[0] == 33
        before = runner._file_identity(frame)
        frame.write_text("44")
        runner.os.utime(frame, ns=(stamp, stamp))
        assert runner._file_identity(frame)[:-1] == before[:-1]
        assert read([frame], 1)[0] == 44
        assert stats["hits"] == 1 and stats["misses"] == 4

        def versions():
            tasks, firewall = ev.discover_val_videos(["davis"], val_manifest_path=val, val_blocklist_path=block)
            return ev.apply_video_subset_manifest(tasks, subset, firewall=firewall)

        assert versions() == (["11"], {"version": "1"})
        val.write_text("22")
        assert versions() == (["221"], {"version": "1"})
        block.write_text("33")
        assert versions() == (["2233"], {"version": "1"})
        subset.write_text("44")
        assert versions() == (["2233"], {"version": "44"})
        monkeypatch.setattr(runner, "_file_identity", lambda path: str(path))
        assert versions() == (["2233"], {"version": "44"})
        for path, value, expected in ((val, "55", "5533"), (block, "66", "5566"), (subset, "77", "5566")):
            stamp = path.stat().st_mtime_ns
            path.write_text(value)
            runner.os.utime(path, ns=(stamp, stamp))
            assert versions() == ([expected], {"version": subset.read_text()})


def test_list_frame_cache_lru_mutation_and_disable(monkeypatch):
    calls = []

    def decode(paths, size, **kwargs):
        calls.append(paths)
        return [torch.ones(3, size, size, dtype=torch.uint8) for _ in paths]

    monkeypatch.setattr(ev, "preload_video_frames_u8", decode)
    stats = {}
    with runner.ExitStack() as stack:
        runner._cache_frames(stack, ev, 24, stats)
        read = ev.preload_video_frames_u8
        read(["a"], 2)[0].zero_()
        read(["b"], 2)
        read([Path("a")], 2, max_workers=1)[0].zero_()
        read(["c"], 2)
        assert read(["a"], 2)[0].min() == 1
        read(["b"], 2)
        read(["b"], 3)
        read(["b"], 3)
        assert stats == dict(budget_bytes=24, hits=2, misses=6, evictions=2, peak_bytes=24)
        read(["b"], 2, use_inter_area=True)
        read(["b"], 2, resize_policy="anisotropic_area")
        assert stats["misses"] == 8
    with runner.ExitStack() as stack:
        runner._cache_frames(stack, ev, 0, stats)
        assert ev.preload_video_frames_u8 is decode
    assert len(calls) == 8


@pytest.fixture
def list_students(tmp_path, monkeypatch):
    # Keep the real evaluator, state selection, metadata, strict loading and metrics.
    from second_opt.vos import models

    class Tiny(Student):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.ones(()))
            self.config.img_size = 16
            self.config.t_len = 16

        def forward(self, frames, prompt, return_aux=False):
            return super().forward(frames * self.gain, prompt, return_aux)

    streams = []

    def build(*args, **kwargs):
        streams.append(FakeStream(*args, **kwargs))
        return streams[-1]

    monkeypatch.setattr(models, "build_vos_model", lambda *a, **kw: Tiny())
    monkeypatch.setattr(runner._provider(), "_PRESET", "student")
    monkeypatch.setattr(runner._provider(), "build_pr2i_128m_o1_cudagraph_streamer", build)
    entries = []
    for i in range(3):
        path = tmp_path / f"student{i}.pt"
        torch.save(dict(model_config=dict(preset_name="student"), step=i, best_ema_decay=0.9+i/100,
                        training_config=dict(rgb_norm=" minus1_1 ", router_rev=f"r{i}"),
                        model_state_dict=dict(gain=torch.tensor(i + 0.2)),
                        ema_state_dict=dict(gain=torch.tensor(i + 0.7))), path)
        entries.append(dict(ckpt=str(path), out_dir=str(tmp_path / f"list{i}"), name=f"test{i}",
                            stats_json=str(tmp_path / f"stats{i}.json")))
    entries[1]["which"] = "ema"
    entries[2]["which"] = "model"
    return entries, streams


@pytest.mark.parametrize("prefix", ["qm_refiner", "alf"])
def test_list_rebuilds_for_inferred_modules(tmp_path, davis, list_students, monkeypatch, prefix):
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups import alf_slim_h4k4, query_mask_k2_sm103

    def mount(model, **kwargs):
        module = torch.nn.Module()
        module.active_loop_k = 2
        module.register_buffer("scale", torch.ones(()))
        setattr(model, prefix, module)

    entries, streams = list_students
    if prefix == "qm_refiner":
        build = models.build_vos_model

        def without_qm(*args, **kwargs):
            model = build(*args, **kwargs)
            del model.qm_refiner
            return model

        monkeypatch.setattr(models, "build_vos_model", without_qm)
        monkeypatch.setattr(query_mask_k2_sm103, "patch_walnut_h4k4_query_mask_k2", mount)
        with_module = (entries[0], entries[2])
    else:
        monkeypatch.setattr(alf_slim_h4k4, "patch_walnut_h4k4_alf_slim", mount)
        with_module = (entries[1],)
    for entry in with_module:
        payload = torch.load(entry["ckpt"], weights_only=True)
        for key in ("model_state_dict", "ema_state_dict"):
            payload[key][prefix + ".scale"] = torch.ones(())
        torch.save(payload, entry["ckpt"])
    spec, stats = tmp_path / "spec.json", tmp_path / "all.json"
    spec.write_text(json.dumps(entries))
    runner.main(["--g63b-ckpt-list", str(spec), "--g63b-stats-json", str(stats), *davis[2:]])
    report = json.loads(stats.read_text())
    # Missing QM and the native ALF wrapper both use the sliding-window fallback.
    assert report["success"] and report["stream_rebuilds"] == 1 and report["weight_swaps"] == 0
    assert report["entries"][1]["rebuilt"]
    assert [row["eligible"] for row in report["entries"]] == [True, False, True]
    assert len(streams) == 2 and all(stream.closed == 1 for stream in streams)


def _without_times(path):
    def clean(data):
        return {k: v for k, v in data.items() if not k.endswith("wall_s")}
    return json.loads(path.read_text(), object_hook=clean)


@pytest.mark.parametrize("case", ["normal", "sharded", "rebuild"])
def test_list_native_parity(tmp_path, davis, list_students, case, monkeypatch):
    entries, streams = list_students
    if case == "rebuild":
        for entry in entries[1:]:
            path = entry["ckpt"]
            payload = torch.load(path, weights_only=True)
            torch.save(dict(payload, rgb_norm="imagenet"), path)
    spec, stats = tmp_path / "spec.json", tmp_path / "all.json"
    spec.write_text(json.dumps({"checkpoints": entries} if case == "normal" else entries))
    forwarded = davis[2:] + ["--g63b-require-eligible"]
    num = 2 if case == "sharded" else 1
    for rank in range(num):
        flags = [*forwarded, "--shard", f"{rank}/{num}"]
        with runner.patch.object(ev, "discover_val_videos", wraps=ev.discover_val_videos) as discover, \
                runner.patch.object(ev, "apply_video_subset_manifest", wraps=ev.apply_video_subset_manifest) as subset:
            runner.main(["--g63b-ckpt-list", str(spec), "--g63b-stats-json", str(stats), *flags])
            assert discover.call_count == subset.call_count == 1
        result = json.loads(stats.read_text())
        assert result["eligible"] and result["success"] and result["mode"] == "ckpt_list"
        rebuild = int(case == "rebuild")
        assert result["captures"] == result["streams"] == 1 + rebuild
        assert result["weight_swaps"] == 2 - rebuild and result["stream_rebuilds"] == rebuild
        assert result["frame_cache_hits"] == 4 // num and result["frame_cache_misses"] == 2 // num
        assert result["replays"] == result["steps"] > 0
        for i, entry in enumerate(entries):
            record = result["entries"][i]
            assert record == json.loads(Path(entry["stats_json"]).read_text())
            assert record["swapped"] == (i > rebuild) and record["rebuilt"] == (i == 1 and bool(rebuild))
            assert record["replays"] == record["steps"] == 5 * record["resets"] > 0
            assert record["videos"] == 2 // num and record["success"] and record["eligible"]
            assert record["ckpt_sha256"] == runner._sha(Path(entry["ckpt"]))
            out, cold = Path(entry["out_dir"]), tmp_path / f"cold{i}"
            runner.main([*flags, "--ckpt", entry["ckpt"], "--out", str(cold),
                         "--which", entry.get("which", "raw")])
            if num > 1:
                name = f"shard_{rank}_of_{num}.objects.json"
                assert _without_times(out / name) == _without_times(cold / name)
                name = f"per_frame.shard_{rank}_of_{num}.jsonl"
                assert runner._sha(out / name) == runner._sha(cold / name)
    hashes = set()
    for i, entry in enumerate(entries):
        out, cold = Path(entry["out_dir"]), tmp_path / f"cold{i}"
        if num > 1:
            for folder in (out, cold):
                ev.merge_shard_outputs(folder)
        summary = _without_times(out / "summary.json")
        assert summary == _without_times(cold / "summary.json")
        assert summary["config"]["config_hash"] and summary["config"]["ckpt_sha256"] == runner._sha(Path(entry["ckpt"]))
        assert runner._sha(out / "per_frame.jsonl") == runner._sha(cold / "per_frame.jsonl")
        hashes.add(runner._sha(out / "per_frame.jsonl"))
    assert len(hashes) == 3 and all(s.closed == 1 for s in streams)


def test_list_invalid_sibling_closes_session(tmp_path, davis, list_students):
    entries, streams = list_students
    path = entries[1]["ckpt"]
    payload = torch.load(path, weights_only=True)
    payload["model_state_dict"]["gain"].fill_(float("nan"))
    torch.save(payload, path)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="nonfinite"):
        runner.main(["--g63b-ckpt-list", str(spec), *davis[2:]])
    assert len(streams) == 1 and streams[0].closed == 1
    assert not Path(entries[2]["out_dir"]).exists()


@pytest.mark.parametrize("mode", ["off", "eager"])
def test_list_without_frame_cache(tmp_path, davis, list_students, mode):
    entries, streams = list_students
    spec, stats = tmp_path / "spec.json", tmp_path / "stats.json"
    spec.write_text(json.dumps(entries))
    runner.main(["--g63b-mode", mode, "--g63b-frame-cache-gb", "0", "--g63b-ckpt-list", str(spec),
                 "--g63b-stats-json", str(stats), *davis[2:]])
    report = json.loads(stats.read_text())
    assert report["success"] and report["eligible"] == (mode == "eager")
    assert report["frame_cache_peak_bytes"] == report["frame_cache_hits"] == report["captures"] == 0
    assert report["weight_swaps"] == (2 if mode == "eager" else 0)
    assert len(streams) == int(mode == "eager") and all(s.closed == 1 for s in streams)


@pytest.mark.parametrize("share", [False, True])
@torch.no_grad()
def test_list_real_eager_ablation_and_override_parity(tmp_path, davis, share):
    g = runner._provider()
    model = g._student("cpu", 64).eval()
    g._restore_ablations(model, dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True))
    raw, ema = model.state_dict(), model.state_dict()
    ema["qm_refiner.delta_gates"] = torch.full_like(raw["qm_refiner.delta_gates"], 0.1)
    ema["qm_refiner.out_gate"] = torch.full_like(raw["qm_refiner.out_gate"], 0.1)
    ema["qm_refiner.absent_null_sink"] = torch.randn_like(raw["qm_refiner.absent_null_sink"])
    if share:
        stem = next(key for key, tensor in raw.items() if key.startswith("stem.s2_in.") and tensor.ndim == 4)
        ema[stem] = -raw[stem]
    ema._metadata[""]["g65_u1_rope"] = g._u1_rope_settings(True, (8, 8))
    ema._metadata[""]["g65_dustbin"] = g._dustbin_settings(False, 1024)
    path = tmp_path / "dual.pt"
    torch.save(dict(model_config=model.config.to_dict(), g3_qm_cfg=model.qm_refiner.cfg.to_dict(),
                    model_state_dict=raw, ema_state_dict=ema), path)
    del model, raw, ema
    spec, stats = tmp_path / "list.json", tmp_path / "report.json"
    spec.write_text(json.dumps([dict(ckpt=str(path), which=key, out=str(tmp_path / key)) for key in ("raw", "ema")]))
    flags = [*davis[4:], "--img-size", "64", "--max-videos", "0" if share else "1", "--hyena-backend", "pytorch",
             "--g63b-require-eligible", "--g63b-mode", "eager", "--g63b-u1-ref-hw", "16",
             "--g63b-dustbin-ref-tokens", "256", "--override-arch2", "on"]
    extra = ["--g63b-share-video-stem"] if share else []
    runner.main([*flags, *extra, "--g63b-ckpt-list", str(spec), "--g63b-stats-json", str(stats)])
    report = json.loads(stats.read_text())
    if share:
        assert report["stem_cache_hits"] == 12 and report["stem_cache_misses"] == 24
    assert report["weight_swaps"] == 1 and report["stream_rebuilds"] == 0
    assert report["entries"][1]["swapped"] and report["entries"][1]["which"] == "ema"
    runner.main([*flags, "--ckpt", str(path), "--out", str(tmp_path / "cold")])
    assert _without_times(tmp_path / "ema/summary.json") == _without_times(tmp_path / "cold/summary.json")
    assert runner._sha(tmp_path / "ema/per_frame.jsonl") == runner._sha(tmp_path / "cold/per_frame.jsonl")


def _task(dataset, video, frames, objects, queries=None):
    work = (frames - 1) * objects if queries is None else queries
    return ev.VideoTask(dataset, str(video), f"{dataset}:{video}", frames, frames, objects,
                        tuple(range(1, objects + 1)), max(1, work), _unexpected, work)


@pytest.mark.parametrize("source", ["heavy_tail", "val_videos"])
def test_balanced_325_video_plan_and_object_partition(source):
    if source == "heavy_tail":
        tasks = [_task(("davis2017", "sav", "lvos_v2")[i % 3], i,
                       1618 if i < 24 and i % 3 == 2 else 40 + (i * 137) % 347, 1 + i * 17 % 6)
                 for i in range(325)]
    else:
        frozen = Path("/home/catid/gb300_vos_backup")
        manifest = frozen / "manifests/val_videos.json"
        if not manifest.is_file():
            pytest.skip("frozen val_videos proxy unavailable")
        assert runner._sha(manifest) == manifest.with_suffix(".sha256").read_text().split()[0]
        grouped = {}
        for shard in json.loads(manifest.read_text())["shards"]:
            meta = frozen / "vos_cache" / shard["path"] / "meta.json"
            for clip in json.loads(meta.read_text())["clips"]:
                ds, indices = clip["dataset"], clip["frame_indices"]
                div = 4 if ds == "sav" else 1
                grouped.setdefault((ds, clip["video"]), []).append((indices[0] // div, indices[-1] // div))
        tasks = []
        for (ds, video), spans in grouped.items():
            f = max(end for _, end in spans) + 1
            tasks.append(_task(ds, video, f, len(spans), sum(f - 1 - start for start, _ in spans)))
        assert sum(t.n_frames for t in tasks) == 84172
    bins, plan = runner._plan_balanced_shards(ev, tasks, 8)
    _, again = runner._plan_balanced_shards(ev, tasks[::-1], 8)
    assert runner._digest(plan) == runner._digest(again)
    flat = [t for bucket in bins for t in bucket]
    assert len(flat) == 325 and sorted(map(id, flat)) == sorted(map(id, tasks))
    keys = [(t.recording_key, oid) for t in flat for oid in t.object_ids]
    assert len(set(keys)) == len(keys) == plan["cohort"]["n_objects"]
    assert len(bins) == plan["nonempty"] == 8
    for loads in zip(*plan["loads"]):
        assert max(loads) * 8 <= 1.05 * sum(loads)
    assert [row[0] for row in plan["loads"]] == [sum(t.n_frames*t.n_objects for t in b) for b in bins]


def test_balanced_plan_rejects_duplicates_and_per_rank_caps(tmp_path):
    t = _task("sav", 0, 10, 2)
    for duplicate in (t, replace(t, video_id="other"), replace(t, recording_key="other")):
        with pytest.raises(ValueError, match="duplicate"):
            runner._balance_tasks([t, duplicate], 3)
    with pytest.raises(ValueError, match="descriptor"):
        runner._balance_tasks([replace(t, object_ids=(1, 1))], 2)
    assert runner._balance_tasks([], 3) == [[], [], []]
    assert runner._plan_balanced_shards(ev, [t], 3)[1]["nonempty"] == 1
    with pytest.raises(ValueError, match="max-videos 0"):
        runner.main(["--g63b-balance-shards", "--ckpt", "test.pt", "--out", str(tmp_path),
                     "--shard", "1/2", "--max-videos", "1"])
    assert not (tmp_path / ".g63b").exists()


def test_balanced_tta_fallback_preserves_native_completion_order(fake, tmp_path):
    args = _davis_split(tmp_path, [("A", 1, 10), ("B", 1, 9), ("C", 1, 4)])
    native, balanced = tmp_path / "native", tmp_path / "balanced"
    for rank in range(2):
        flags = [*args, "--shard", f"{rank}/2", "--video-batch", "2", "--tta", "hflip"]
        ev.main([*flags, "--out", str(native)])
        runner.main(["--g63b-mode", "eager", "--g63b-balance-shards", *flags, "--out", str(balanced)])
    ev.main(["--merge-shards", str(native)])
    runner.main(["--g63b-balance-shards", "--merge-shards", str(balanced)])

    def record_order(folder):
        with (folder / "per_frame.jsonl").open() as rows:
            return [name for name, _ in groupby(json.loads(row)["video_id"] for row in rows)]

    assert record_order(balanced) == record_order(native) == ["A", "C", "B"]
    assert runner._sha(balanced / "per_frame.jsonl") == runner._sha(native / "per_frame.jsonl")
    assert not fake[1]
    for rank in range(2):
        assert json.loads(runner._plan_path(balanced, rank, 2).read_text())["plan"]["keep_native"]


@pytest.mark.parametrize("option", [
    ["--window", "8"], ["--mem-policy", "quality"], ["--diag-occ-components"], ["--replay-mem-jsonl"],
])
def test_balanced_cli_fallback_uses_native_rolling_plan(fake, davis, tmp_path, option):
    if option == ["--replay-mem-jsonl"]:
        ev.main([*davis, "--out", str(tmp_path)])
        option = [*option, str(tmp_path / "per_frame.jsonl")]
    stats = tmp_path / "stats.json"
    command = ["--g63b-balance-shards", *davis, *option, "--shard", "0/2", "--video-batch", "2"]
    for mode in ("off", "eager"):
        runner.main([*command, "--g63b-mode", mode, "--g63b-stats-json", str(stats), "--out", str(tmp_path / mode)])
        report = json.loads(stats.read_text())
        assert report["balance_inactive"] == "native_video_batches" and not report["eligible"]
        assert bool(report["fallback"]) == (mode == "eager")
    assert not fake[1]
    assert runner._sha(runner._physical(tmp_path / "off", 0, 2)[1]) == runner._sha(
        runner._physical(tmp_path / "eager", 0, 2)[1])


@pytest.mark.parametrize("flag", [
    "--stream-logodds-merge", "--stream-spread-v2", "--stream-spread-protect-last", "--stream-native-640",
])
def test_legacy_stream_flags_remain_eligible_under_fifo_no_tta(fake, davis, tmp_path, flag):
    stats = tmp_path / "stats.json"
    runner.main(["--g63b-mode", "eager", "--g63b-require-eligible",
                 "--g63b-stats-json", str(stats), *davis, flag, "--out", str(tmp_path / "out")])
    report = json.loads(stats.read_text())
    assert report["eligible"] and not report["fallback"] and report["steps"] > 0


@pytest.mark.parametrize("failure", ["checkpoint", "stream"])
def test_balanced_late_native_fallback_rejects_rolling_batch(fake, davis, tmp_path, monkeypatch, failure):
    if failure == "checkpoint":
        fake[0].config.preset_name = "other"
    else:
        def reject(*args):
            raise ValueError("unsupported stream")

        monkeypatch.setattr(runner, "_build_stream", reject)
    out = tmp_path / "balanced"
    flags = ["--g63b-mode", "eager", "--g63b-balance-shards", *davis, "--shard", "0/2", "--out", str(out)]
    with pytest.raises(RuntimeError, match="late native fallback with --video-batch > 1 requires --g63b-mode off"):
        runner.main([*flags, "--video-batch", "2"])
    assert json.loads(runner._plan_path(out, 0, 2).read_text()) == {"pending": True}
    assert not runner._physical(out, 0, 2)[0].exists()
    runner.main([*flags, "--video-batch", "1"])
    assert json.loads(runner._physical(out, 0, 2)[0].read_text())["config"]["streaming_engine"] == "sliding_window"


def test_balanced_merge_reorders_physical_shards_and_rejects_corruption(fake, davis, tmp_path, monkeypatch):
    # Make the native estimate prefer the smaller video to force a different
    # rank order. The pinned evaluator still owns all loading and scoring.
    native = ev.discover_val_videos

    def discover(*args, **kwargs):
        tasks, firewall = native(*args, **kwargs)
        return [replace(t, estimated_work=20 if t.video_id == "first" else 10) for t in tasks], firewall

    monkeypatch.setattr(ev, "discover_val_videos", discover)
    original = ev.partition_tasks_lpt, ev.aggregate_streaming_metrics
    base, out = tmp_path / "base", tmp_path / "balanced"
    hashes = set()
    for rank in range(2):
        args = [*davis, "--shard", f"{rank}/2", "--video-batch", "1"]
        stats = tmp_path / f"rank{rank}.json"
        runner.main([*args, "--out", str(base), "--g63b-mode", "off"])
        runner.main([*args, "--out", str(out), "--g63b-balance-shards", "--g63b-share-video-stem",
                     "--g63b-stats-json", str(stats)])
        report = json.loads(stats.read_text())
        hashes.add(report["plan_sha256"])
        assert report["balance_shards"] and report["nonempty_ranks"] == 2
        assert report["shard_load"] == (12, 6)[rank]
        assert report["shard_videos"] == [["davis2017", ("second", "first")[rank]]]
    assert len(hashes) == 1
    ref = ev.merge_shard_outputs(base)
    assert ev.merge_shard_outputs(out)["config"]["cohort_verified"]
    expected = (base / "per_frame.jsonl").read_bytes()
    assert (out / "per_frame.jsonl").read_bytes() != expected
    monkeypatch.setattr(runner, "_provider", _unexpected)
    command = ["--g63b-balance-shards", "--merge-shards", str(out)]
    runner.main(command)
    summary = (out / "summary.json").read_bytes()
    for key in ("datasets", "macro"):
        assert json.loads(summary)[key] == ref[key]
    assert (out / "per_frame.jsonl").read_bytes() == expected
    for path in (runner._plan_path(out, 1, 2), *runner._physical(out, 0, 2)):
        data = path.read_bytes()
        path.write_bytes(data + b"\n" if path.suffix == ".jsonl" else b"{}")
        with pytest.raises(ValueError):
            runner.main(command)
        path.write_bytes(data)
        assert (out / "summary.json").read_bytes() == summary
        assert (out / "per_frame.jsonl").read_bytes() == expected
        assert not list(out.glob(".g63b-merge-*"))
    assert (ev.partition_tasks_lpt, ev.aggregate_streaming_metrics) == original


def test_balanced_multi_checkpoint_stem_reuse(tmp_path, davis, list_students):
    entries, streams = list_students
    spec = tmp_path / "checkpoints.json"
    spec.write_text(json.dumps(entries))
    hashes = set()
    for rank in range(2):
        args = [*davis[2:], "--shard", f"{rank}/2", "--g63b-require-eligible"]
        stats = tmp_path / "sweep.json"
        runner.main([*args, "--g63b-ckpt-list", str(spec), "--g63b-stats-json", str(stats),
                     "--g63b-balance-shards", "--g63b-share-video-stem"])
        sweep = json.loads(stats.read_text())
        assert sweep["share_video_stem"] and sweep["balance_shards"]
        assert sweep["weight_swaps"] == 2 and sweep["stream_rebuilds"] == 0
        assert sweep["captures"] == 1 and sweep["graphs"] == 16
        assert sweep["replays"] == sweep["steps"] and sweep["stem_cache_misses"] == 18
        assert sweep["stem_cache_hits"] == (18 if rank == 0 else 0)
        hashes.add(sweep["plan_sha256"])
        for i, (row, entry) in enumerate(zip(sweep["entries"], entries, strict=True)):
            assert row["plan_sha256"] == sweep["plan_sha256"]
            assert row["captures"] == int(i == 0) and row["stem_cache_misses"] == 6
            runner.main([*args, "--ckpt", entry["ckpt"], "--which", entry.get("which", "raw"),
                         "--out", str(tmp_path / f"single{i}")])
    assert len(hashes) == 1 and all(s.closed == 1 and s.cache is None for s in streams)
    for i, entry in enumerate(entries):
        out, single = Path(entry["out_dir"]), tmp_path / f"single{i}"
        runner.main(["--g63b-balance-shards", "--merge-shards", str(out)])
        runner.main(["--merge-shards", str(single)])
        assert runner._sha(out / "per_frame.jsonl") == runner._sha(single / "per_frame.jsonl")
        assert _without_times(out / "summary.json") == _without_times(single / "summary.json")


@pytest.mark.parametrize("mode", ["strict", "chunk4"])
def test_real_shared_stem_delayed_and_boundary_prompts(pixels, monkeypatch, mode):
    g = runner._provider()
    student = g._student("cpu", 64).eval().requires_grad_(False)
    monkeypatch.setattr(ev, "load_streaming_model", lambda *a, **kw: (student, {}))
    monkeypatch.setattr(runner, "_BLOCK", 3)
    factory = _factory(student, 64, dtype="float32", rgb_norm="minus1_1")
    videos = [_video(7, (0, 2, 6)), _video(5, (0, 0), "other")]
    policy = dict(g.FULL_CONTROLLER, area_rescue=True, anchor_warp_min_dice=.01)
    results = []
    for share in (False, True):
        report = runner._report(ROOT, "eager", policy, share_video_stem=share)
        with runner._hooks(ev, "eager", True, report):
            ev.load_streaming_model("in-memory")
            results.append([ev.infer_video(video, factory, mode=mode, img_size=64,
                                           stream_hmm_v4=True, io_workers=1) for video in videos])
    for a, b in zip(*results, strict=True):
        _assert_masks(a, b)
        assert a.frame_meta == b.frame_meta
    assert report["stem_cache_misses"] == 12
    assert report["stem_cache_hits"] == 11


def test_track_state_parks_rescue_buffers_and_anchor_dice():
    g = runner._provider()
    model = g._student("cpu", 64).eval()
    frames, masks = g._video(64, 2, torch.float32, 2, "cpu", 42)
    with g.PR2ICUDAGraph128MStreamer(model, **g.FULL_CONTROLLER, area_rescue=True,
                                    anchor_warp_min_dice=.1) as stream:
        states = []
        for obj in range(2):
            stream.reset(frames[obj], masks[:, obj:obj+1])
            engine = stream._engine
            buffers = (engine._rescue_streak, engine._rescue_prev_area, engine._last_anchor_dice)
            for t in buffers:
                assert not t.any()
                t.fill_(obj + 1)
            states.append(runner._TrackState(stream))
        for i in (0, 1, 0):
            states[i].restore(stream)
            assert all((t == i + 1).all() for t in buffers)
            states[i].save(stream)


def test_new_controller_and_streaming_flags():
    opts, rest = runner._parse_args(["--g63b-kv-policy", "transformed_age_qual", "--g63b-area-rescue",
                                     "--g63b-anchor-warp-min-dice=.33", "--g63b-share-video-stem",
                                     "--g63b-balance-shards", "--shard", "1/8"])
    assert rest == ["--shard", "1/8"] and opts.g63b_share_video_stem and opts.g63b_balance_shards
    policy = runner._controller(opts)
    assert policy["area_rescue"] and policy["anchor_warp_min_dice"] == .33
    defaults = runner._parse_args([])[0]
    assert not any((defaults.g63b_area_rescue, defaults.g63b_anchor_warp_min_dice,
                    defaults.g63b_share_video_stem, defaults.g63b_balance_shards))
    for bad in ("-0.1", "inf", "nan", "1.1"):
        with pytest.raises(SystemExit):
            runner._parse_args(["--g63b-anchor-warp-min-dice", bad])


def test_shared_stem_error_drops_video_slots_and_restores_hooks(fake, pixels, monkeypatch):
    model, streams = fake
    before = _hooks()
    original = FakeStream.step

    def fail(self, frame, **kwargs):
        original(self, frame, **kwargs)
        assert self.cache
        raise RuntimeError("failed after first query")

    monkeypatch.setattr(FakeStream, "step", fail)
    report = runner._report(ROOT, "cuda_graph", share_video_stem=True)
    with pytest.raises(RuntimeError, match="first query"), runner._hooks(ev, "cuda_graph", True, report):
        ev.load_streaming_model("fake")
        ev.infer_video(_video(4, (0, 0)), _factory(model), img_size=16, io_workers=1)
    stream, = streams
    assert stream.cache is None and stream.closed == 1 and _hooks() == before
