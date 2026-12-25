"""G66A CLI tests and guarded Soup7 integration with the native DAVIS evaluator."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


_MODULE = Path(__file__).resolve().parents[1] / "run_g63a_eval_vos_streaming.py"
_CACHE = _MODULE.parents[3] / "cache"
_SOUP = _CACHE / "soup7_b1_b5_a1b4k_b7a.pt"
_VIDEO = Path("/home/catid/video_data")
_FROZEN = Path("/home/catid/gb300_vos_backup")
_CLIPS = ("car-shadow", "motocross-jump")

# Exercise the script's standalone import without preloading the lab or G63A.
_spec = importlib.util.spec_from_file_location("run_g63a_eval_vos_streaming", _MODULE)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

# Pytest imports the enclosing lab package before module fixtures run. Its
# __init__ imports second_opt even when the CLI itself is loaded by filename.
if importlib.util.find_spec("second_opt") is None:
    _root = runner._discover_root(None)
    with pytest.MonkeyPatch.context() as _paths:
        _paths.syspath_prepend(str(_root / "src"))
        import second_opt


@pytest.fixture(scope="module")
def ev():
    # Collection can leave second_opt loaded after its temporary sys.path
    # entry is gone. Use that checkout and isolate the evaluator namespace.
    import second_opt

    root = runner._discover_root(Path(second_opt.__file__).resolve().parents[1])
    with pytest.MonkeyPatch.context() as paths:
        paths.syspath_prepend(str(runner._REPO))
        paths.syspath_prepend(str(root))
        paths.syspath_prepend(str(root / "src"))
        paths.delitem(sys.modules, "results_vos.eval_vos_streaming", raising=False)
        paths.delitem(sys.modules, "results_vos", raising=False)
        from results_vos import eval_vos_streaming
        assert Path(eval_vos_streaming.__file__).resolve().parents[1] == root
        yield eval_vos_streaming


def test_root_discovery_and_explicit_precedence(ev, tmp_path, monkeypatch):
    root = Path(ev.__file__).resolve().parents[1]
    assert runner._discover_root(root / "src") == root
    assert runner._discover_root(None) == root
    with pytest.raises(ValueError, match="pr2i-root"):
        runner._discover_root(tmp_path)
    monkeypatch.setattr(sys, "path", [])
    assert runner._DEFAULT_ROOT == _CACHE / "walnut_pr2k_src"
    # A detached worktree may have only the PYTHONPATH checkout. Exercise
    # default-only discovery against that same pinned checkout in isolation.
    if not runner._DEFAULT_ROOT.is_dir():
        monkeypatch.setattr(runner, "_DEFAULT_ROOT", root)
    assert runner._discover_root(None) == runner._DEFAULT_ROOT
    assert _sha(Path(ev.__file__)) == runner._EVAL_SHA256 == "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"


def test_wrong_evaluator_is_rejected_before_execution(tmp_path):
    path = tmp_path / "results_vos/eval_vos_streaming.py"
    path.parent.mkdir()
    path.write_text("raise AssertionError('must never execute')")
    with pytest.raises(RuntimeError, match="b920b5e"), runner._evaluator(tmp_path):
        pytest.fail("unverified evaluator")


@pytest.mark.parametrize("mode", ["strict", "chunk4"])
def test_main_forwards_verbatim_and_out_alias(ev, monkeypatch, mode):
    argv = ["--shard", "5/8", "--window=24", "--tta", "hflip_ms1152", "--video-subset-manifest",
            "sub set.json", "--mode", mode, "--ckpt", "soup.pt", "--out-dir=some dir", "--no-rgb-stem-cache"]
    before = ev.build_arg_parser, ev.load_streaming_model, sys.path[:], sys.dont_write_bytecode

    def check(received):
        assert received == argv
        parsed = ev.build_arg_parser().parse_args(received)
        assert parsed.out == Path("some dir") and parsed.mode == mode
        return 17

    monkeypatch.setattr(ev, "main", check)
    assert runner.main(["--pr2i-root", str(Path(ev.__file__).parents[1]),
                        *argv[:2], "--g63a-mode=bf16_hyena", *argv[2:]]) == 17
    assert (ev.build_arg_parser, ev.load_streaming_model, sys.path, sys.dont_write_bytecode) == before


def test_unknown_flags_help_and_invalid_mode(ev, capsys):
    argv = ["--g63a-m", "foo", "--future-option", "a b", "--", "--g63a-mode", "off"]
    opts, tail = runner._parse_args(argv)
    assert tail == argv[:4] + argv[5:] and opts.g63a_mode == "bf16_exact"
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert all(s in help_text for s in ("--shard", "--out-dir", "--g63a-mode", "--g63a-require-eligible",
                                        "--g63a-max-graphs", "--g63a-no-graphs", "--g63a-tta-graphs"))
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--g63a-mode", "fp16"])
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--g63a-max-graphs", "-1"])


def _unexpected(*args, **kwargs):
    pytest.fail("unexpected model, accelerator or GPU setup")


def test_real_merge_only_no_gpu(ev, monkeypatch, tmp_path):
    monkeypatch.setattr(ev.torch.cuda, "is_available", _unexpected)
    monkeypatch.setattr(ev.torch.cuda, "_lazy_init", _unexpected)
    monkeypatch.setattr(ev, "load_streaming_model", _unexpected)
    monkeypatch.setattr(runner, "_install", _unexpected)
    for rank in range(2):
        shard = dict(config=dict(config_hash=ev.compute_config_hash({})), shard_idx=rank,
                     num_shards=2, object_records=[], total_forwards=0)
        (tmp_path / f"shard_{rank}_of_2.objects.json").write_text(json.dumps(shard))
    ev.merge_shard_outputs(tmp_path)
    expected = (tmp_path / "summary.json").read_bytes()
    (tmp_path / "summary.json").unlink()
    stats = tmp_path / "merge.stats.json"
    runner.main(["--merge-shards", str(tmp_path), "--g63a-require-eligible", "--g63a-stats-json", str(stats)])
    assert (tmp_path / "summary.json").read_bytes() == expected
    report = json.loads(stats.read_text())
    assert report["success"] and report["models_loaded"] == report["replays"] == 0 and report["leases"] == []
    assert report["by_resolution"] == {} and report["tta_graphs"] is False


@pytest.mark.parametrize("name", ["summary.json", "shard_0_of_2.objects.json", "per_frame.shard_1_of_2.jsonl"])
def test_sidecar_cannot_replace_official_output(ev, tmp_path, name):
    with pytest.raises(ValueError, match="separate"):
        runner.main(["--g63a-stats-json", str(tmp_path / name), "--merge-shards", str(tmp_path)])


class Lease:
    def __init__(self, eligible=True, **counts):
        self.state = SimpleNamespace(eligible=lambda: eligible)
        self.counts = counts
        self.closed = False

    def close(self):
        assert not self.closed
        self.closed = True

    def stats(self):
        return dict(self.counts, retained_graphs=int(not self.closed))


@pytest.fixture
def loader(ev, monkeypatch):
    output = object(), {"which": "ema"}

    def native(path, *, which):
        assert (path, which) == ("soup.pt", "ema")
        return output

    def evaluate(argv):
        model, meta = ev.load_streaming_model("soup.pt", which="ema")
        assert model is output[0] and meta["which"] == "ema"

    monkeypatch.setattr(ev, "load_streaming_model", native)
    monkeypatch.setattr(ev, "main", evaluate)
    yield output[0]
    assert ev.load_streaming_model is native


@pytest.mark.parametrize("mode", [None, "off", "bf16_exact", "bf16_hyena", "fp8_fast"])
def test_install_mode_and_stats(ev, loader, monkeypatch, tmp_path, mode):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    calls = []
    lease = Lease(captures=2, replays=7)

    def install(model, **kwargs):
        calls.append((model, kwargs))
        return lease

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    path = tmp_path / "stats" / "rank.json"
    flags = ["--g63a-mode", mode] if mode else []
    runner.main([*flags, "--g63a-stats-json", str(path)])
    report = json.loads(path.read_text())
    assert report["mode"] == (mode or "bf16_exact") and report["models_loaded"] == 1
    assert report["success"] and report["version"] == "v4"
    if mode == "off":
        assert calls == report["leases"] == []
    else:
        assert calls == [(loader, dict(mode=mode or "bf16_exact", allow_live_repo=True,
                                       max_graphs=4, max_graph_batch=2, max_graph_vram_gib=48.0,
                                       allow_cuda_graphs="auto", window=8,
                                       enable_g1_streaming=True, enable_triton_objbank=False,
                                       enable_objbank_suffix="auto"))]
        assert lease.closed and report["leases"] == [lease.stats()]
        assert (report["captures"], report["replays"]) == (2, 7)


@pytest.mark.parametrize("args,window", [([], 8), (["--window", "16"], 16), (["--window=16"], 16)])
def test_auto_window_matches_evaluator(ev, loader, monkeypatch, args, window):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    def install(model, **kwargs):
        assert model is loader and kwargs["allow_cuda_graphs"] == "auto"
        assert kwargs["window"] == window
        return Lease()

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    opts, forwarded = runner._parse_args(["--", *args])
    assert forwarded == args and opts.window == ev.build_arg_parser().parse_args(args).window
    runner.main(args)


@pytest.mark.parametrize("flags,forwarded,limit,policy", [
    ([], ["--mode", "strict", "--tta=hflip_ms1152"], 4, False),
    ([], ["--tta", "hflip"], 4, False),
    ([], ["--mode=strict", "--tta", "none"], 4, "auto"),
    ([], ["--mode=chunk4", "--tta=hflip_ms1152"], 4, "auto"),
    (["--g63a-max-graphs=2"], ["--mode=strict", "--tta=hflip"], 2, "auto"),
    (["--g63a-max-graphs", "0"], ["--mode=chunk4"], 0, False),
    (["--g63a-max-graphs", "2", "--g63a-no-graphs"], ["--tta=hflip"], 2, False),
    (["--g63a-no-graphs"], [], 4, False),
])
def test_graph_policy_and_separator(ev, loader, monkeypatch, tmp_path, flags, forwarded, limit, policy):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    def install(model, **kwargs):
        assert model is loader and kwargs["max_graphs"] == limit
        assert kwargs["allow_cuda_graphs"] == policy
        return Lease(eager_fallback_calls=5, graph_cap_hits=2, g26_qkv=20)

    evaluate = ev.main

    def check(argv):
        assert argv == forwarded
        evaluate(argv)

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    monkeypatch.setattr(ev, "main", check)
    stats = tmp_path / "stats.json"
    runner.main([*flags, "--g63a-require-eligible", "--g63a-stats-json", str(stats), "--", *forwarded])
    report = _read(stats)
    assert report["eligible"] and report["success"] and report["captures"] == report["replays"] == 0
    assert report["eager_fallback_calls"] == 5 and report["graph_cap_hits"] == 2
    assert report["allow_cuda_graphs"] == policy and report["max_graphs"] == limit


@pytest.mark.parametrize("counts", [{}, {"captures": 1}, {"replays": 2}, {"eager_fallback_calls": 1}])
def test_require_eligible_checks_each_model(ev, loader, monkeypatch, tmp_path, counts):
    leases = [Lease(captures=1, replays=3), Lease(**counts)]
    pending = iter(leases)
    monkeypatch.setattr(runner, "_install", lambda *_: next(pending))
    evaluate = ev.main
    monkeypatch.setattr(ev, "main", lambda args: (evaluate(args), evaluate(args)))
    stats = tmp_path / "failed.json"
    with pytest.raises(RuntimeError, match="ineligible"):
        runner.main(["--g63a-require-eligible", "--g63a-stats-json", str(stats)])
    assert all(lease.closed for lease in leases)
    assert not json.loads(stats.read_text())["success"]


def test_off_cannot_satisfy_required_acceleration(ev, loader):
    with pytest.raises(RuntimeError, match="off"):
        runner.main(["--g63a-mode=off", "--g63a-require-eligible"])


def test_ineligible_model_is_released_before_inference(ev, loader, monkeypatch):
    lease = Lease(eligible=False)
    monkeypatch.setattr(runner, "_install", lambda *_: lease)
    with pytest.raises(RuntimeError, match="ineligible model"):
        runner.main(["--g63a-require-eligible"])
    assert lease.closed


@pytest.mark.parametrize("failure", ["install", "evaluate", "close"])
def test_teardown_even_on_exception(ev, loader, monkeypatch, failure):
    leases = []
    evaluate = ev.main

    def fail():
        raise LookupError(failure)

    def install(*args):
        if leases and failure == "install":
            fail()
        lease = Lease()
        if leases and failure == "close":
            lease.close = fail
        leases.append(lease)
        return lease

    def twice(argv):
        evaluate(argv)
        evaluate(argv)
        if failure == "evaluate":
            fail()

    monkeypatch.setattr(runner, "_install", install)
    monkeypatch.setattr(ev, "main", twice)
    before = ev.build_arg_parser, ev.load_streaming_model, sys.path[:]
    with pytest.raises(LookupError, match=failure):
        runner.main(["--g63a-require-eligible"])
    assert (ev.build_arg_parser, ev.load_streaming_model, sys.path) == before
    assert all(lease.closed for lease in (leases[:-1] if failure == "close" else leases))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepare_davis(ev, work):
    """Rebuild native palette PNGs from the full-resolution validation RLEs."""
    import numpy as np
    from PIL import Image
    from pycocotools import mask

    source = _FROZEN / "manifests/val_videos.json"
    assert _sha(source) == source.with_suffix(".sha256").read_text().split()[0]
    # The backup has the original 16 metadata shards under a relocated cache root.
    manifest = json.loads(source.read_text())
    manifest["cache_root"] = str(_FROZEN / "vos_cache")
    local = work / "val_videos.json"
    local.write_text(json.dumps(manifest, indent=2))
    local.with_suffix(".sha256").write_text(_sha(local))
    davis = work / "davis2017/DAVIS"
    split = davis / "ImageSets/2017/val.txt"
    split.parent.mkdir(parents=True)
    split.write_text("".join(name + "\n" for name in _CLIPS))
    jpeg = davis / "JPEGImages/Full-Resolution"
    jpeg.mkdir(parents=True)
    entries = []
    with (_VIDEO / "unified/davis2017/val.jsonl").open() as handle:
        for clip in map(json.loads, handle):
            name = clip["video"]
            if name not in _CLIPS:
                continue
            assert clip["dataset"] == "davis2017" and clip["split"] == "val"
            frames = _VIDEO / clip["media"]["dir"]
            assert sorted(int(p.stem) for p in frames.glob("*.jpg")) == list(range(clip["frames"]))
            (jpeg / name).symlink_to(frames, target_is_directory=True)
            ann = davis / "Annotations/Full-Resolution" / name
            ann.mkdir(parents=True)
            for i in range(clip["frames"]):
                labels = np.zeros((clip["height"], clip["width"]), dtype=np.uint8)
                for track in clip["tracks"]:
                    counts = track["masks"][track["frames"].index(i)]
                    pixels = mask.decode(dict(size=list(labels.shape), counts=counts)).astype(bool)
                    assert not labels[pixels].any()
                    labels[pixels] = track["id"]
                Image.fromarray(labels).save(ann / f"{i:05d}.png")
            n = len(clip["tracks"])
            entries.append(dict(recording_key=f"davis2017:{name}", n_objects=n,
                                n_scored_frames=n * (clip["frames"] - 1)))
    assert len(entries) == len(_CLIPS)
    subset = dict(videos=entries, source_val_manifest_sha256=_sha(local),
                  canonical_subset_sha256=ev.compute_subset_manifest_sha256(entries))
    (work / "subset.json").write_text(json.dumps(subset, indent=2))


@pytest.fixture(scope="module")
def davis(ev, tmp_path_factory):
    work = tmp_path_factory.mktemp("davis")
    _prepare_davis(ev, work)
    return work


def _tasks(ev, davis):
    tasks, firewall = ev.discover_val_videos(
        ["davis2017"], data_root=davis, val_manifest_path=davis / "val_videos.json")
    assert len(firewall.allowed_recording_keys) == 325
    tasks, meta = ev.apply_video_subset_manifest(tasks, davis / "subset.json", firewall)
    assert (meta["n_videos"], meta["n_objects"], meta["n_scored_frames"]) == (2, 3, 117)
    return tasks


def test_frozen_validation_shards(ev, davis):
    tasks = _tasks(ev, davis)
    shards = [ev.partition_tasks_lpt(tasks, rank, 2) for rank in range(2)]
    assert [len(shard) for shard in shards] == [1, 1]
    assert {shard[0].video_id for shard in shards} == set(_CLIPS)
    for task, in shards:
        video, gt = task.build_inputs()
        assert len(video.frame_paths) == 40 and video.orig_hw == (1080, 1920)
        assert all(o.prompt_mask.any() for o in video.objects) and gt.read_count == 0


@pytest.fixture(scope="module")
def gpu(ev):
    if not ev.torch.cuda.is_available():
        pytest.skip("Requires guarded GB300 GPU1")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and ev.torch.cuda.device_count() == 1
    assert ev.torch.cuda.get_device_capability() == (10, 3)
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g
    g.verify_pr2i_hashes(allow_live_repo=True)
    assert _sha(_SOUP) == g._SOUP
    return g


def test_auto_captures_full_runner_windows(ev, gpu):
    model, _ = ev.load_streaming_model(_SOUP, which="ema", device="cuda", hyena_backend="triton")
    for args, window in (([], 8), (["--window", "16"], 16)):
        opts, _ = runner._parse_args(args)
        _, run = gpu._window(ev, model, window, 768, 1, False, attached=True)
        with runner._install(model, opts) as lease:
            run()
            run(1)
            stats = lease.stats()
            assert stats["allow_cuda_graphs"] == "auto"
            assert stats["prefix_skips"] == stats["eager_fallback_calls"] == 0
            assert stats["captures"] == stats["graph_hits"] == 1


@pytest.mark.parametrize("belady", [False, True])
def test_real_sharded_infer_video_parity(ev, davis, gpu, tmp_path, belady):
    """Strict, single-query inference on both real shards, down to packed masks."""
    import numpy as np

    tasks = _tasks(ev, davis)
    flags = ["--g63a-belady-stem", "--mem-policy=spread", "--stream-spread-v2"] if belady else []
    opts, _ = runner._parse_args(["--g63a-require-eligible", "--window=24", *flags])
    report = dict(models_loaded=0)
    native = ev.load_streaming_model

    def run():
        model, meta = ev.load_streaming_model(_SOUP, which="ema", device="cuda", hyena_backend="triton")
        assert meta["ckpt_sha256"] == gpu._SOUP and meta["ckpt_rgb_norm"] == "minus1_1"
        cfg = ev.SlidingWindowConfig(window_size=24, img_size=768, rgb_norm=meta["ckpt_rgb_norm"],
                                     mem_policy="spread" if belady else "quality", stream_spread_v2=belady)
        results = []
        with ev.eval_eager_guard(model):
            for rank in range(2):
                task, = ev.partition_tasks_lpt(tasks, rank, 2)
                video, gt = task.build_inputs()
                result = ev.infer_video(video, lambda: ev.SlidingWindowStreamingAdapter(model, cfg, device="cuda"),
                                        mode="strict", img_size=cfg.img_size)
                assert gt.read_count == 0 and result.n_forwards == 39 * task.n_objects
                results.append(result)
        return results

    reference = run()
    with runner._hook_loader(ev, opts, report):
        candidate = run()
    assert ev.load_streaming_model is native
    assert report["captures"] == 2 and report["graph_hits"] == 32
    assert report["replays"] == 34 and report["eager_fallback_calls"] == 44
    assert report["leases"][0]["prefix_skips"] == 44 and report["graph_cap_hits"] == 0
    assert report["leases"][0]["retained_graphs"] == 0
    report["videos"] = {}
    for left, right in zip(reference, candidate, strict=True):
        assert left.frame_meta == right.frame_meta
        lengths = [meta.window_len for track in left.frame_meta.values() for meta in track.values()]
        assert max(lengths) == 24
        video = report["videos"][left.video_id] = dict(forwards=left.n_forwards, full_windows=lengths.count(24))
        for key in ("indep_masks_packed", "merged_masks_packed"):
            digest = hashlib.sha256()
            expected, actual = getattr(left, key), getattr(right, key)
            assert expected.keys() == actual.keys() == left.frame_meta.keys()
            for oid, masks in sorted(expected.items()):
                assert masks.keys() == actual[oid].keys() == set(range(1, 40))
                for i, data in sorted(masks.items()):
                    np.testing.assert_array_equal(data, actual[oid][i])
                    digest.update(data.tobytes())
            video[key + "_sha256"] = digest.hexdigest()
    (tmp_path / "strict.json").write_text(json.dumps(report, indent=2))


def _read(path):
    return json.loads(path.read_text())


def _pipeline(ev, davis, mode, work):
    """Time each fresh process through exit, including imports and graph setup."""
    out = work / mode
    calls = []
    for step in ("0", "1", "merge"):
        cmd = [sys.executable, "-B"]
        if mode == "vanilla":
            cmd += [ev.__file__]
        else:
            stats = work / f"{mode}-{step}.json"
            cmd += [str(_MODULE), "--pr2i-root", str(Path(ev.__file__).parents[1]),
                    "--g63a-mode", mode, "--g63a-stats-json", str(stats), "--g63a-require-eligible"]
        if step == "merge":
            cmd += ["--merge-shards", str(out)]
        else:
            cmd += ["--ckpt", str(_SOUP), "--which", "ema", "--datasets", "davis2017",
                    "--mode", "chunk4", "--window", "24", "--img-size", "1024", "--tta", "hflip_ms1152",
                    "--tta-fusion", "hellinger", "--hyena-backend", "triton", "--data-root", str(davis),
                    "--val-manifest", str(davis / "val_videos.json"),
                    "--video-subset-manifest", str(davis / "subset.json"),
                    "--shard", f"{step}/2", "--out", str(out)]
        log = work / f"{mode}-{step}.log"
        with log.open("w") as stream:
            start = time.perf_counter()
            process = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - start
        assert process.returncode == 0, log.read_text()
        calls.append(dict(argv=cmd, wall_s=elapsed, returncode=process.returncode))
        if mode == "vanilla":
            continue
        report = _read(stats)
        assert report["success"] and report["mode"] == mode
        if step == "merge":
            assert report["models_loaded"] == 0 and report["leases"] == []
            continue
        lease, = report["leases"]
        assert lease["retained_graphs"] == lease["retained_views"] == 0
        assert lease["replays"] > lease["captures"] > 0 and lease["graph_hits"] > 0
        if mode in ("bf16_hyena", "fp8_fast"):
            assert lease["g29_fft"] > 0 and lease["g28c_fft"] > 0
        if mode == "fp8_fast":
            assert lease["fp8_sdpa"] == 4 * (lease["replays"] + lease["eager_fallback_calls"])
    (work / f"{mode}-timing.json").write_text(json.dumps(calls, indent=2))
    return out


def test_real_sharded_cli(ev, davis, gpu, tmp_path):
    """Four complete CLI runs with two populated shards and a real merge each."""
    ev.torch.cuda.empty_cache()
    vanilla = _pipeline(ev, davis, "vanilla", tmp_path)
    reference = _read(vanilla / "summary.json")
    assert reference["config"]["expected_cohort"]["n_scored_frames"] == 117
    assert reference["config"]["ckpt_sha256"] == gpu._SOUP
    for mode in ("bf16_exact", "bf16_hyena", "fp8_fast"):
        out = _pipeline(ev, davis, mode, tmp_path)
        assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in vanilla.iterdir())
        summary = _read(out / "summary.json")
        assert summary.keys() == reference.keys()
        assert summary["config"].keys() == reference["config"].keys() | {"accelerator"}
        opts, _ = runner._parse_args(["--g63a-mode", mode])
        assert summary["config"]["accelerator"] == runner._provenance(opts)
        assert summary["config"]["config_hash"] != reference["config"]["config_hash"]
        assert summary["config"]["cohort_verified"] and summary["config"]["merged_from_shards"] == 2
        if mode == "bf16_exact":
            for rank in range(2):
                name = f"shard_{rank}_of_2.objects.json"
                assert _read(out / name)["object_records"] == _read(vanilla / name)["object_records"]
            assert (out / "per_frame.jsonl").read_bytes() == (vanilla / "per_frame.jsonl").read_bytes()
            assert summary["datasets"] == reference["datasets"] and summary["macro"] == reference["macro"]


def test_run_g63a_v3_graph_policy_flags():
    opts, _ = runner._parse_args(["--g63a-mode", "fp8_fast"])
    assert opts.g63a_max_graphs == 4
    assert opts.g63a_max_graph_batch == 2
    assert opts.g63a_max_graph_vram_gib == 48.0
    assert opts.allow_cuda_graphs == "auto"

    opts_off, _ = runner._parse_args(["--g63a-max-graph-batch", "0"])
    assert opts_off.allow_cuda_graphs is False

    opts_vram_off, _ = runner._parse_args(["--g63a-max-graph-vram-gib", "0"])
    assert opts_vram_off.allow_cuda_graphs is False

    for bad_argv in (
        ["--g63a-max-graph-batch", "-1"],
        ["--g63a-max-graph-vram-gib", "-1"],
        ["--g63a-max-graph-vram-gib", "nan"],
        ["--g63a-max-graph-vram-gib", "inf"],
    ):
        with pytest.raises(SystemExit):
            runner._parse_args(bad_argv)


def test_v4_g71c_flags_and_config_hash(ev, monkeypatch, tmp_path):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as ext

    assert runner._VERSION == "v4"
    installs = []
    model = object()
    native = {"which": "ema"}
    monkeypatch.setattr(ev, "load_streaming_model", lambda: (model, native))

    def install(target, **kwargs):
        assert target is model
        installs.append(kwargs)
        return Lease()

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    configs = []
    for flags in ([], ["--no-g63a-g1-streaming"], ["--g63a-triton-objbank"],
                  ["--g63a-mode=bf16_hyena"], ["--g63a-mode=fp8_fast"], ["--g63a-belady-stem"]):
        opts, tail = runner._parse_args([*flags, "--img-size", "1024"])
        assert tail == ["--img-size", "1024"]
        report = dict(models_loaded=0)
        with runner._hook_loader(ev, opts, report):
            _, meta = ev.load_streaming_model()
        assert native == {"which": "ema"}
        identity = meta["accelerator"]
        assert identity == report["accelerator"]
        assert (identity["name"], identity["revision"]) == ("G63A", "v5.3")
        assert identity["precision_mode"] == opts.g63a_mode
        assert identity["enable_belady_stem"] == opts.g63a_belady_stem
        assert identity["belady_parity_oracle"] is None
        contract = identity["stem_cache_parity_contract"]
        if opts.g63a_mode == "bf16_exact":
            assert contract["bitwise_oracle"] == "untouched native PR-2K LRU64"
            assert contract["capacities"] == [64] and contract["max_ulp"] == 0.0
            assert contract["stem_miss_batching"] == "native"
            assert contract["vs_native_lru64"] == dict(cpu_fp32_atol=0., gb300_bf16_measured_max_abs=0.)
        else:
            assert contract is None
        assert identity["enable_spatial_spectra"] == (opts.g63a_mode == "bf16_exact")
        assert identity["upstream_tree_sha256"] == "b287200ee57a688a43e53c6f096d4f96b1e885e186a3fbd01694b05c7a05bd03"
        assert identity["source_sha256"] == _sha(g._MODULE)
        assert identity["g71c_sha256"] == _sha(Path(ext.__file__))
        assert identity["runner_sha256"] == _sha(_MODULE)
        assert identity["enable_g1_streaming"] == installs[-1]["enable_g1_streaming"] == opts.g63a_g1_streaming
        assert identity["enable_triton_objbank"] == installs[-1]["enable_triton_objbank"] == opts.g63a_triton_objbank
        assert identity["enable_ic2_causal_guard"] is True
        configs.append(dict(meta, config_hash=ev.compute_config_hash(meta)))
    assert len({row["config_hash"] for row in configs}) == len(configs)
    for rank in (0, 1):
        shard = dict(config=configs[rank], shard_idx=rank, num_shards=2, object_records=[], total_forwards=0)
        (tmp_path / f"shard_{rank}_of_2.objects.json").write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="Config hash mismatch"):
        ev.merge_shard_outputs(tmp_path)


@pytest.mark.parametrize("flags,active", [
    ([], False), (["--g63a-belady-stem"], True),
    (["--g63a-belady-stem-cache"], True),
    (["--g63a-belady-stem-cache", "--no-g63a-belady-stem-cache"], False),
    (["--g63a-belady-stem", "--no-g63a-belady-stem"], False),
    (["--g63a-belady-stem", "--g63a-mode=off"], False),
])
def test_belady_runner_scope_and_causality(ev, flags, active):
    import torch

    cls = ev._StreamingVideoRunner
    ensure = cls._ensure_video_caches_for_adapter
    opts, rest = runner._parse_args([*flags, "--mem-policy", "spread", "--stream-spread-v2"])
    assert rest == ["--mem-policy", "spread", "--stream-spread-v2"]

    model = SimpleNamespace(encode_rgb_stem_2d=lambda frames: frames)
    native = model.encode_rgb_stem_2d

    def create(policy="spread"):
        video = SimpleNamespace(_use_device_frame_ring=False, _use_rgb_stem_cache=True,
                                _stem_cache=None, _stem_cache_capacity=18, _pinned_prompt_indices=(0, 12),
                                n_frames=100, chunk_n=4, replay_mem_map=None)
        cfg = ev.SlidingWindowConfig(window_size=16, mem_policy=policy,
                                     stream_spread_v2=True, stem_cache_capacity=18)
        ad = SimpleNamespace(cfg=cfg, model=model, _supports_cached_rgb_stem=True)
        cls._ensure_video_caches_for_adapter(video, ad)
        cache = video._stem_cache
        cls._ensure_video_caches_for_adapter(video, ad)
        assert cache is video._stem_cache
        return cache

    with runner._hook_loader(ev, opts, {}):
        assert type(create("quality")) is ev._VideoRGBStemCache
        assert model.encode_rgb_stem_2d is native
        assert hasattr(create(), "slabs") == active
        assert (model.encode_rgb_stem_2d is not native) == active
        if active:
            def prefix(frames):
                cache = create()
                outputs = []
                for now in range(40):
                    for view in ("original", "flip"):
                        row = frames[now] if view == "original" else frames[now].flip(0)
                        cache.put_triplet(view, now, row, row[:2], row[:1], protected={now})
                        cache.put_f2(view, now, row)
                        assert cache.has_f2(view, now)
                        assert max(cache._entries[view]) == now
                        assert all(cache.has_frame(view, i) for i in cache.pinned if i <= now)
                        outputs.append(torch.cat(cache.get_triplet(view, now)))
                    cache.clear_step_f2()
                    assert not cache.has_f2("flip", now)
                cache.clear()
                assert not cache.slabs and not cache._entries
                return torch.stack(outputs)

            frames = torch.randn(100, 7)
            other = frames.clone()
            other[40:].normal_(std=100)
            assert torch.equal(prefix(frames), prefix(other))
    assert cls._ensure_video_caches_for_adapter is ensure
    assert model.encode_rgb_stem_2d is native


def test_belady_effective_provenance(ev):
    flags = ["--g63a-belady-stem-cache", "--mem-policy", "spread", "--stream-spread-v2"]

    def identity(*extra):
        opts, rest = runner._parse_args([*flags, *extra])
        assert rest == [*flags[1:], *extra]
        return runner._provenance(opts)

    enabled = identity()
    disabled = identity("--no-rgb-stem-cache")
    assert enabled["enable_belady_stem"] and disabled["enable_belady_stem"]
    assert enabled["use_rgb_stem_cache"] and enabled["belady_stem_active"]
    contract = enabled["stem_cache_parity_contract"]
    assert enabled["belady_parity_oracle"] == contract["bitwise_oracle"] == "untouched native PR-2K cap=inf"
    assert contract["capacities"] == [64, 128, "inf"] and contract["max_ulp"] == 0.0
    assert contract["stem_miss_batching"] == "per frame"
    assert contract["vs_native_lru64"] == dict(cpu_fp32_atol=5e-6, gb300_bf16_measured_max_abs=0.0166015625)
    assert disabled["belady_parity_oracle"] is disabled["stem_cache_parity_contract"] is None
    fast, forwarded = runner._parse_args([*flags, "--g63a-mode=fp8_fast"])
    assert forwarded == flags[1:]
    assert runner._provenance(fast)["stem_cache_parity_contract"] is None
    assert not disabled["use_rgb_stem_cache"] and not disabled["belady_stem_active"]
    assert ev.compute_config_hash(enabled) != ev.compute_config_hash(disabled)
    assert not identity("--replay-mem-jsonl", "replay.jsonl")["belady_stem_active"]
    assert not identity("--mem-policy=quality")["belady_stem_active"]


@pytest.mark.parametrize("mode,flags,option,enabled", [
    ("bf16_exact", [], "auto", False),
    ("bf16_hyena", [], "auto", True),
    ("fp8_fast", [], "auto", True),
    ("bf16_exact", ["--g63a-objbank-suffix"], True, True),
    ("fp8_fast", ["--no-g63a-objbank-suffix"], False, False),
    ("fp8_fast", ["--no-g63a-g1-streaming"], "auto", False),
])
def test_objbank_suffix_cli_and_report(ev, loader, monkeypatch, tmp_path, mode, flags, option, enabled):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    def install(model, **kwargs):
        assert model is loader
        assert kwargs["enable_triton_objbank"] is True
        assert kwargs["enable_objbank_suffix"] == option
        assert kwargs["enable_g1_streaming"] == ("--no-g63a-g1-streaming" not in flags)
        return Lease(enable_objbank_suffix=enabled, objbank_suffix_calls=3 if enabled else 0)

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    path = tmp_path / "stats.json"
    args = ["--g63a-mode", mode, "--g63a-triton-objbank", *flags, "--g63a-stats-json", str(path), "--window", "24"]
    opts, tail = runner._parse_args(args)
    assert opts.g63a_objbank_suffix is (None if option == "auto" else option)
    assert tail == ["--window", "24"]
    runner.main(args)
    report = _read(path)
    assert report["accelerator"] == runner._provenance(opts)
    assert report["objbank_suffix_calls"] == (3 if enabled else 0)
    assert report["accelerator"]["enable_objbank_suffix"] is enabled
    assert report["leases"][0]["enable_objbank_suffix"] is report["enable_objbank_suffix"] is enabled


@pytest.mark.parametrize("flags,tta,limit,gib,policy", [
    ([], "hflip_ms640", 4, 48., False),
    (["--g63a-tta-graphs"], "none", 4, 48., "auto"),
    (["--g63a-tta-graphs"], "hflip_ms640", 8, 128., "auto"),
    (["--g63a-tta-graphs", "--g63a-max-graphs=3"], "hflip", 3, 128., "auto"),
    (["--g63a-tta-graphs", "--g63a-max-graph-vram-gib=48"], "ms640", 8, 48., "auto"),
    (["--g63a-tta-graphs", "--g63a-max-graphs=6", "--g63a-max-graph-vram-gib=72.5"],
     "hflip_ms640", 6, 72.5, "auto"),
    (["--g63a-tta-graphs", "--g63a-no-graphs"], "hflip_ms640", 8, 128., False),
    (["--g63a-tta-graphs", "--g63a-max-graphs", "0"], "hflip_ms640", 0, 128., False),
    (["--g63a-tta-graphs", "--g63a-max-graph-batch", "0"], "hflip_ms640", 8, 128., False),
    (["--g63a-tta-graphs", "--g63a-max-graph-vram-gib", "0"], "hflip_ms640", 8, 0., False),
])
def test_strict_tta_graph_options(flags, tta, limit, gib, policy):
    forwarded = ["--mode", "strict", "--tta", tta]
    opts, rest = runner._parse_args([*flags, "--", *forwarded])
    assert rest == forwarded
    assert opts.g63a_tta_graphs == ("--g63a-tta-graphs" in flags)
    assert (opts.g63a_max_graphs, opts.g63a_max_graph_vram_gib, opts.allow_cuda_graphs) == (limit, gib, policy)


@pytest.mark.parametrize("shared", [True, False])
def test_report_counts_each_accelerator_state_once(ev, monkeypatch, shared):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    first = SimpleNamespace(stem=object())
    second = first if shared else SimpleNamespace(stem=object())
    models = iter((first, second))
    leases = []

    def install(model, opts):
        if not hasattr(model, "state"):
            model.state = g._RGBWindows(model)
            model.state._record(ev.torch.empty(64, 64), captures=1, replays=3, graph_hits=2)
        lease = g._Lease(model.state)
        leases.append(lease)
        return lease

    monkeypatch.setattr(ev, "load_streaming_model", lambda: (next(models), {}))
    monkeypatch.setattr(runner, "_install", install)
    opts, _ = runner._parse_args([])
    report = dict(models_loaded=0)
    with runner._hook_loader(ev, opts, report):
        assert ev.load_streaming_model()[0] is first
        assert ev.load_streaming_model()[0] is second
    assert report["models_loaded"] == 2
    assert all(lease.closed and lease.state is None for lease in leases)
    assert report["leases"] == [lease.stats() for lease in leases]
    count = 1 if shared else 2
    for key, value in dict(captures=1, replays=3, graph_hits=2).items():
        assert report[key] == report["by_resolution"]["64"][key] == count * value


def test_tta_graph_report_aggregates_closed_leases(ev, loader, monkeypatch, tmp_path):
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    leases = [
        Lease(captures=2, replays=8, by_resolution={
            "1024": dict(captures=1, replays=4, graph_hits=3, g29_fft=16),
            "1152": dict(captures=1, replays=4, graph_hits=3, g28c_fft=16)}),
        Lease(captures=1, replays=2, by_resolution={
            "1152": dict(captures=1, replays=2, graph_hits=1, g28c_fft=8)}),
    ]
    pending = iter(leases)

    def install(model, **kw):
        assert model is loader and kw["allow_cuda_graphs"] == "auto"
        assert (kw["max_graphs"], kw["max_graph_vram_gib"]) == (8, 128.)
        return next(pending)

    evaluate = ev.main
    args = ["--mode", "chunk4", "--tta", "hflip_ms640", "--ms-img-size", "1152",
            "--tta-fusion", "hellinger", "--ms640-weight", "0.65"]

    def twice(argv):
        assert argv == args
        evaluate(argv)
        evaluate(argv)

    monkeypatch.setattr(g, "install_pr2i_w24_streaming_eval_accel", install)
    monkeypatch.setattr(ev, "main", twice)
    stats = tmp_path / "tta.json"
    runner.main(["--g63a-tta-graphs", "--g63a-stats-json", str(stats), "--", *args])
    report = _read(stats)
    assert report["tta_graphs"] is True and report["success"]
    assert report["max_graphs"] == 8 and report["max_graph_vram_gib"] == 128.
    assert report["captures"] == 3 and report["replays"] == 10
    assert all(lease.closed for lease in leases)
    assert report["leases"] == [lease.stats() for lease in leases]
    assert report["by_resolution"] == {
        "1024": dict(captures=1, replays=4, graph_hits=3, g29_fft=16),
        "1152": dict(captures=2, replays=6, graph_hits=4, g28c_fft=24)}


@pytest.fixture
def list_davis(ev, tmp_path):
    """Synthetic PR-2K validation split, including a locked subset and native PNG labels."""
    import numpy as np
    from PIL import Image

    data = tmp_path / "davis2017/DAVIS"
    split = data / "ImageSets/2017/val.txt"
    split.parent.mkdir(parents=True)
    split.write_text("first\nsecond\n")
    entries = []
    for name, count in (("first", 1), ("second", 2)):
        jpeg = data / "JPEGImages/Full-Resolution" / name
        png = data / "Annotations/Full-Resolution" / name
        for directory in (jpeg, png):
            directory.mkdir(parents=True)
        labels = np.zeros((12, 23), np.uint8)
        labels[1:10, 2:9] = 1
        if count == 2:
            labels[4:8, 12:18] = 3
        for t in range(6):
            image = np.random.default_rng(t).integers(0, 256, (12, 23, 3), dtype=np.uint8)
            Image.fromarray(image).save(jpeg / f"{t:05d}.jpg")
            Image.fromarray(np.roll(labels, t, axis=1)).save(png / f"{t:05d}.png")
        entries.append(dict(recording_key=f"davis2017:{name}", n_objects=count, n_scored_frames=5*count))
    (tmp_path / "meta.json").write_text(json.dumps(dict(clips=[dict(dataset="davis2017", **e) for e in entries])))
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(shards=[dict(path=".")])))
    val.with_suffix(".sha256").write_text(runner._sha(val))
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(dict(videos=entries, source_val_manifest_sha256=runner._sha(val),
                                      canonical_subset_sha256=ev.compute_subset_manifest_sha256(entries))))
    return ["--which", "raw", "--datasets", "davis2017", "--data-root", str(tmp_path),
            "--val-manifest", str(val), "--video-subset-manifest", str(subset), "--stream-hmm-v4",
            "--window", "16", "--mem-policy", "recent_fifo", "--device", "cpu",
            "--score-workers", "1", "--img-size", "16"]


@pytest.mark.parametrize("flags", [["--ckpt=x"], ["--out", "dir"], ["--out-dir=x"], ["--merge-only=x"],
                                   ["--merge-shards", "dir"], ["--self-test"]])
def test_list_conflicts(flags):
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--g63a-ckpt-list", "unused", "--", *flags])


@pytest.mark.parametrize("value", ["-1", "inf", "nan"])
def test_list_cache_budget(value):
    with pytest.raises(SystemExit, match="2"):
        runner._parse_args(["--g63a-frame-cache-gb", value])


def test_list_preflight(ev, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "main", _unexpected)
    spec = tmp_path / "spec.json"
    stats = tmp_path / "stats.json"
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"private")
    first = dict(out=str(tmp_path / "first"), ckpt=str(ckpt))
    second = dict(first, out=str(tmp_path / "second"))
    args = ["--g63a-ckpt-list", str(spec), "--g63a-stats-json", str(stats)]
    opts, rest = runner._parse_args(args)
    assert not rest and opts.g63a_frame_cache_gb == 32 and opts.g63a_ckpt_list == spec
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
def test_list_reserves_png_trees_and_json_sidecars(ev, tmp_path, monkeypatch, protocol, folder):
    monkeypatch.setattr(ev, "main", _unexpected)
    spec = tmp_path / "spec.json"
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"private")
    first = dict(out=str(tmp_path / "first"), ckpt=str(ckpt))
    second = dict(first, out=str(tmp_path / "second"))
    png = Path(first["out"]) / folder / "preds_png"
    png.mkdir(parents=True)
    flags = ["--g63a-ckpt-list", str(spec), "--save-png", "--protocol", protocol]
    for destination in (png / "video/stats.json", tmp_path / "wrong.png"):
        spec.write_text(json.dumps([dict(second, stats_json=str(destination)), first]))
        with pytest.raises(ValueError, match="parent or child|[.]json suffix"):
            runner.main(flags)
        spec.write_text(json.dumps([first, second]))
        with pytest.raises(ValueError, match="parent or child|[.]json suffix"):
            runner.main([*flags, "--g63a-stats-json", str(destination)])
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
def test_list_protects_shard_metadata(ev, tmp_path, monkeypatch, writer):
    monkeypatch.setattr(ev, "main", _unexpected)
    root = tmp_path / "cache"
    meta = root / "shard/meta.json"
    meta.parent.mkdir(parents=True)
    meta.write_text('{"clips":[]}')
    val = tmp_path / "val.json"
    val.write_text(json.dumps(dict(cache_root=str(root), shards=[dict(path="shard")])))
    spec, ckpt, out = tmp_path / "spec.json", tmp_path / "teacher.pt", tmp_path / "out"
    ckpt.touch()
    job = dict(ckpt=str(ckpt), out=str(out))
    args = ["--g63a-ckpt-list", str(spec), "--val-manifest", str(val)]
    if writer == "native":
        out.mkdir()
        (out / "summary.json").hardlink_to(meta)
    elif writer == "entry":
        job["stats_json"] = str(meta)
    else:
        args += ["--g63a-stats-json", str(meta)]
    spec.write_text(json.dumps([job]))
    with pytest.raises(ValueError, match="separate paths"):
        runner.main(args)
    assert meta.read_text() == '{"clips":[]}'


def test_list_cache_rechecks_firewall_inputs(ev, tmp_path, monkeypatch):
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


def test_list_cache_rechecks_dataset_controls_and_prompt(ev, tmp_path, list_davis):
    import numpy as np
    from PIL import Image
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


def test_list_cache_rechecks_lvos_and_sav_discovery(ev, tmp_path):
    from PIL import Image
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


def test_list_cache_invalidates_changed_files(ev, tmp_path, monkeypatch):
    frame, val, block, subset = (tmp_path / name for name in ("frame", "val", "block", "subset"))
    for path in (frame, val, block, subset):
        path.write_text("1")

    def decode(paths, size, **kwargs):
        import torch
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


def test_list_frame_cache_lru_mutation_and_disable(ev, monkeypatch):
    calls = []

    def decode(paths, size, **kwargs):
        import torch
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


def test_list_frame_cache_pair_keys_and_isolation(ev, tmp_path, monkeypatch):
    from PIL import Image
    from unittest.mock import Mock

    path = tmp_path / "frame.png"
    Image.new("RGB", (7, 6), (11, 22, 33)).save(path)
    load = Mock(wraps=ev.load_rgb_image_u8)
    monkeypatch.setattr(ev, "load_rgb_image_u8", load)
    original = ev.preload_video_frames_u8_pair
    stats = {}
    with runner.ExitStack() as stack:
        runner._cache_frames(stack, ev, 8 << 20, stats)
        pair = ev.preload_video_frames_u8_pair
        for kwargs in ({}, dict(native_hi_size=640, max_workers=1), {}):
            result = pair(frame_paths=[path], img_size=3, **kwargs)
            assert isinstance(result, tuple) and len(result) == 2
            for frames, size in zip(result, (3, 640), strict=True):
                assert isinstance(frames, list) and len(frames) == 1
                assert frames[0].shape == (3, size, size)
                assert frames[0][:, 0, 0].tolist() == [11, 22, 33]
                frames[0].zero_()
                frames.clear()
        assert load.call_count == 1 and stats["hits"] == 2
        pair([path], 4)
        pair([path], 3, 5)
        pair([path], 5, 3)
        pair([path], 3, 5, resize_policy="anisotropic_area")
        pair([path], 3, 5, use_inter_area=True)
        pair([path], 3, native_hi_size=5, max_workers=2)
        assert stats["misses"] == load.call_count == 6 and stats["hits"] == 3
        Image.new("RGB", (10, 10), "white").save(path)
        lo, hi = pair([path], 3, 5)
        assert lo[0].min() == hi[0].min() == 255
        assert stats["misses"] == load.call_count == 7
    assert ev.preload_video_frames_u8_pair is original


def test_list_frame_cache_pair_shares_single_lru(ev, tmp_path):
    from PIL import Image

    paths = [tmp_path / f"{i}.png" for i in range(2)]
    for path in paths:
        Image.new("RGB", (4, 4), "white").save(path)
    single, pair = ev.preload_video_frames_u8, ev.preload_video_frames_u8_pair
    stats = {}
    with runner.ExitStack() as stack:
        # One 12-byte single and one 15-byte pair fit exactly.
        runner._cache_frames(stack, ev, 27, stats)
        read, both = ev.preload_video_frames_u8, ev.preload_video_frames_u8_pair
        both(paths[:1], 2, 1)
        read(paths[:1], 2)
        both(paths[:1], 2, 1)
        read(paths[1:], 2)  # Evicts the older single.
        both(paths[:1], 2, 1)
        read(paths[:1], 2)
        read(paths[1:], 2)  # Evicts the pair.
        both(paths[:1], 2, 1)
        assert stats == dict(budget_bytes=27, hits=2, misses=6, evictions=4, peak_bytes=27)
        for _ in range(2):
            both(paths, 2, 1)  # 30 bytes, bypass the LRU.
        both(paths[:1], 2, 1)
        assert stats == dict(budget_bytes=27, hits=3, misses=8, evictions=4, peak_bytes=27)
    with runner.ExitStack() as stack:
        runner._cache_frames(stack, ev, 0, stats)
        assert ev.preload_video_frames_u8 is single and ev.preload_video_frames_u8_pair is pair


@pytest.mark.parametrize("case", ["swap", "rebuild", "off", "sharded", "dtype", "fp8", "failure", "strict",
                                  "strict_rebuild", "architecture"])
def test_list_native_output_parity(ev, tmp_path, list_davis, monkeypatch, case):
    import torch
    from second_opt.vos import models
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

    leases = []
    strict = case in ("strict", "strict_rebuild")
    sharded = strict or case == "sharded"

    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Identity()
            self.gain = torch.nn.Parameter(torch.zeros(()))
            self.register_buffer("axis", torch.ones(()), persistent=False)
            self.config = SimpleNamespace(preset_name="teacher", img_size=16, t_len=8)
            self.state = None

        def forward(self, frames, prompt, return_aux=False):
            if self.state is not None:
                hit = int(self.state.counters["captures"] > 0)
                if strict:
                    # Simulate resident replay on CPU, using actual admission
                    # and freeze across three native main and swap transactions.
                    if frames.size(1) == self.state.window:
                        if hit:
                            assert "resident" in self.state.graphs
                        elif self.state._can_capture({"rgb": frames}):
                            self.state.graphs["resident"] = SimpleNamespace(refresh=g._RefreshPlan())
                            self.state.graph_signature = ()
                        replay = int("resident" in self.state.graphs)
                        self.state._trace("640", captures=replay-hit, replays=replay)
                        self.state._record(frames, captures=replay-hit, replays=replay, graph_hits=hit,
                                           eager_fallback_calls=1-replay, g26_qkv=4*(1-replay))
                        if self.state.admission_frozen:
                            assert self.state._strict_refusal({"rgb": frames}) == "frozen"
                else:
                    self.state._record(frames, captures=1-hit, replays=1, graph_hits=hit)
            return dict(mask_logits=frames[:, :, :1] + self.gain * self.axis,
                        occ_logits=frames[:, :, 1, 0, 0, None])

    def install(model, opts):
        features = {} if case == "architecture" else opts.features
        model.state = g._RGBWindows(model, window=opts.window, **features)
        model.state._signature = lambda device: ()
        model.state.eligible = lambda: True
        leases.append(g._Lease(model.state))
        return leases[-1]

    monkeypatch.setattr(models, "build_vos_model", lambda *a, **kw: Teacher())
    monkeypatch.setattr(runner, "_install", install)
    jobs = []
    for i, which in enumerate(("raw", "ema", "model")):
        ckpt = tmp_path / f"teacher{i}.pt"
        norm = "imagenet" if case in ("rebuild", "strict_rebuild") and i else " minus1_1 "
        dtype = torch.float16 if case == "dtype" and i else torch.float32
        gain = float("nan") if i == 1 and case == "failure" else i - .9
        torch.save(dict(model_config=dict(preset_name="teacher"), step=i, best_ema_decay=.91+i/100,
                        training_config=dict(rgb_norm=norm, router_rev=f"r{i}"), meta={"tf32_mode": "FP32_STRICT"},
                        model_state_dict=dict(gain=torch.tensor(i-1, dtype=dtype)),
                        ema_state_dict=dict(gain=torch.tensor(gain, dtype=dtype))), ckpt)
        jobs.append(dict(ckpt=str(ckpt), which=which, name=f"teacher{i}", out_dir=str(tmp_path / f"out{i}"),
                         stats_json=str(tmp_path / f"stats{i}.json")))
    spec, stats = tmp_path / "list.json", tmp_path / "report.json"
    spec.write_text(json.dumps({"checkpoints": jobs}))
    flags = [*list_davis, "--override-arch1", "on"]
    if sharded:
        flags += ["--shard", "0/2"]
    if strict:
        flags += ["--g63a-strict-graphs", "--g63a-share-video-stem", "--g63a-balance-shards",
                  "--img-size=640", "--window=4", "--video-batch=1"]
    if case == "architecture":
        flags += ["--g63a-share-video-stem", "--img-size=640"]
    if case == "fp8":
        flags += ["--g63a-mode", "fp8_fast", "--tta", "hflip", "--g63a-tta-graphs"]
    if case == "off":
        flags += ["--g63a-mode", "off", "--g63a-frame-cache-gb", "0"]
    else:
        flags += ["--g63a-require-eligible"]
    command = [*flags, "--g63a-ckpt-list", str(spec), "--g63a-stats-json", str(stats)]
    if case == "failure":
        with pytest.raises(ValueError, match="nonfinite"):
            runner.main(command)
        report = json.loads(stats.read_text())
        assert not report["success"] and report["weight_swaps"] == 0
        assert len(leases) == 1 and leases[0].closed
        assert not Path(jobs[2]["out_dir"]).exists()
        return
    with runner.patch.object(ev, "discover_val_videos", wraps=ev.discover_val_videos) as discover:
        runner.main(command)
        assert discover.call_count == 1
    report = json.loads(stats.read_text())
    rebuilds = {"off": 2, "rebuild": 1, "strict_rebuild": 1, "dtype": 1}.get(case, 0)
    assert report["success"] and report["mode"] == "ckpt_list"
    assert report["eligible"] == (case != "off")
    assert report["weight_swaps"] == 2 - rebuilds and report["stream_rebuilds"] == rebuilds
    assert report["models_loaded"] == 1 + rebuilds
    if case != "off":
        assert len(leases) == 1 + rebuilds
        assert report["captures"] == (1 if strict else len(leases))
        assert report["replays"] == report["graph_hits"] + report["captures"]
        assert report["frame_cache_hits"] == 2 * report["frame_cache_misses"] > 0
    else:
        assert not leases and report["frame_cache_hits"] == 0
    assert all(lease.closed for lease in leases)
    if strict:
        assert report["by_shape"]["640"]["captures"] == 1
        assert report["by_shape"]["640"]["replays"] == report["replays"]
        assert [row["by_shape"]["640"]["captures"] for row in report["entries"]] == [1, 0, 0]
        assert all(row["leases"][0]["admission_frozen"] for row in report["entries"])
        assert len({row["plan_sha256"] for row in report["entries"]}) == 1
    if case == "strict_rebuild":
        assert report["entries"][1]["rebuilt"]
        assert all(row["eager_fallback_calls"] > 0 for row in report["entries"][1:])
    if case == "architecture":
        assert all(row["strict_inactive"] == "architecture" for row in report["entries"])
        assert [row["captures"] for row in report["entries"]] == [1, 0, 0]
        assert len({row["replays"] for row in report["entries"]}) == 1
        assert report["replays"] == leases[0].stats()["replays"]
    hashes = set()
    for i, job in enumerate(jobs):
        entry = report["entries"][i]
        assert entry == json.loads(Path(job["stats_json"]).read_text())
        assert entry["swapped"] == (i > rebuilds)
        assert entry["rebuilt"] == (0 < i <= rebuilds)
        assert entry["captures"] == int(case != "off" and i <= (0 if strict else rebuilds))
        assert entry["models_loaded"] == int(i <= rebuilds)
        assert entry["graph_invalidations"] == 0
        assert entry["replays"] == entry["graph_hits"] + entry["captures"]
        assert entry["ckpt_sha256"] == _sha(Path(job["ckpt"]))
        cold = tmp_path / f"cold{i}"
        runner.main([*flags, "--ckpt", job["ckpt"], "--which", job["which"], "--out", str(cold)])
        out = Path(job["out_dir"])
        name = "shard_0_of_2.objects.json" if sharded else "summary.json"
        left, right = [json.loads((path / name).read_text()) for path in (out, cold)]
        for summary in (left, right):
            summary["config"].pop("wall_s", None)
        assert left["config"] == right["config"]
        assert left["config"]["config_hash"] and left["config"]["ckpt_sha256"] == entry["ckpt_sha256"]
        if not sharded:
            assert left["datasets"] == right["datasets"]
        name = "per_frame.shard_0_of_2.jsonl" if sharded else "per_frame.jsonl"
        assert _sha(out / name) == _sha(cold / name)
        hashes.add(_sha(out / name))
    assert len(hashes) == 3


@pytest.mark.parametrize("control", ["val.sha256", "val.json.sha256", "sav/sav_test/sav_test.txt",
                                     "block.json", "subset.json", "replay.jsonl"])
def test_list_input_aliases_before_writes(ev, tmp_path, monkeypatch, control):
    monkeypatch.setattr(ev, "main", _unexpected)
    ckpt, spec, stats = tmp_path / "teacher.pt", tmp_path / "jobs.json", tmp_path / "stats.json"
    ckpt.touch()
    val = tmp_path / "val.json"
    val.write_text('{"shards":[]}')
    source = tmp_path / control
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("{}")
    out = tmp_path / "second"
    out.mkdir()
    (out / "summary.json").hardlink_to(source)
    first = tmp_path / "first"
    spec.write_text(json.dumps([dict(ckpt=str(ckpt), out=str(directory)) for directory in (first, out)]))
    with pytest.raises(ValueError, match="separate paths"):
        runner.main(["--g63a-ckpt-list", str(spec), "--g63a-stats-json", str(stats), "--data-root", str(tmp_path),
                     "--val-manifest", str(val), "--val-blocklist", str(tmp_path / "block.json"),
                     "--video-subset-manifest", str(tmp_path / "subset.json"),
                     "--replay-mem-jsonl", str(tmp_path / "replay.jsonl")])
    assert not first.exists() and not stats.exists() and source.read_text() == "{}"


def test_list_png_links_cannot_redirect_native_writes(ev, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "main", _unexpected)
    ckpt, spec = tmp_path / "teacher.pt", tmp_path / "jobs.json"
    ckpt.write_bytes(b"keep")
    out = tmp_path / "out"
    png = out / "preds_png" / "davis2017" / "first"
    png.mkdir(parents=True)
    spec.write_text(json.dumps([dict(ckpt=str(ckpt), out=str(out))]))
    for link in ("hardlink_to", "symlink_to"):
        frame = png / "00000.png"
        getattr(frame, link)(ckpt)
        with pytest.raises(ValueError, match="Linked PNG"):
            runner.main(["--g63a-ckpt-list", str(spec), "--save-png"])
        frame.unlink()
    assert ckpt.read_bytes() == b"keep"


@pytest.mark.parametrize("flags,sides,policy", [
    (["--img-size=640"], (640,), "auto"),
    (["--img-size=1024", "--tta=hflip_ms1152", "--stream-native-640"], (1024, 1152), False),
    (["--img-size=1024", "--tta=hflip_ms640", "--ms-img-size=640", "--g63a-tta-graphs"], (1024, 640), "auto"),
    (["--img-size=1024", "--tta=hflip_ms640", "--g63a-tta-graphs", "--g63a-max-graph-batch=0"],
     (1024, 1152), False),
    (["--img-size=768", "--g63a-no-graphs"], (768,), False),
    (["--no-rgb-stem-cache"], (), "auto"),
    (["--img-size=640", "--no-query-only-last-n"], (), "auto"),
    (["--img-size=640", "--mode=chunk4"], (), "auto"),
    (["--img-size=640", "--g63a-mode=off"], (), "auto"),
    (["--img-size=640", "--g63a-mode=bf16_hyena"], (), "auto"),
])
def test_g83_strict_options(ev, flags, sides, policy):
    opts, argv = runner._parse_args(["--g63a-strict-graphs", "--g63a-share-video-stem", *flags,
                                     "--", "--window", "24", "--no-device-frame-ring"])
    args = ev.build_arg_parser().parse_args(argv)
    report = {}
    runner._configure_features(ev, opts, args, report)
    assert opts.allow_cuda_graphs == policy and opts.window == 24
    assert not report["geometry"]["ring"]
    if sides:
        assert opts.features == dict(strict_graphs=True, share_video_stem=True, strict_sides=sides)
        assert report["geometry"]["sides"] == list(sides)
    else:
        assert report["strict_inactive"] and opts.features == {}
    assert runner._parse_args(["--", "--g63a-strict-graphs"])[1] == ["--g63a-strict-graphs"]
    assert runner._parse_args(["--g63a-strict-graphs"])[0].g63a_max_graph_vram_gib == 80.0
    assert runner._parse_args(["--g63a-strict-graphs", "--g63a-tta-graphs", "--tta", "hflip_ms640"])[0].g63a_max_graph_vram_gib == 144.0
    assert runner._parse_args(["--g63a-strict-graphs", "--g63a-max-graph-vram-gib", "64"])[0].g63a_max_graph_vram_gib == 64.0
    with pytest.raises(SystemExit):
        runner._parse_args(["--g63a-belady-stem", "--g63a-share-video-stem"])


def _g83_task(ev, i, f=120, o=2, u=None, dataset="davis2017", scored=None):
    work = (f - 1) * o if u is None else u
    return ev.VideoTask(dataset, str(i), f"{dataset}:{i}", f, f, o, tuple(range(1, o * 2, 2)),
                        max(1, work), _unexpected, work if scored is None else scored)


@pytest.mark.parametrize("n", [1, 2, 8, 11, 19])
def test_g83_balance_determinism_and_coverage(ev, n):
    tasks = [_g83_task(ev, i) for i in range(12)] + [_g83_task(ev, 0, f=1, dataset="sav")]
    options = dict(window=24, max_batch_objs=2, video_batch=1, views=4)
    bins, plan = runner._make_plan(ev, ev.partition_tasks_lpt, tasks, n, options)
    assert len(bins) == n and plan["nonempty"] == min(n, len(tasks))
    assert sorted(id(t) for bucket in bins for t in bucket) == sorted(map(id, tasks))
    if n > 1:
        _, second = runner._make_plan(ev, ev.partition_tasks_lpt, tasks[::-1], n, options)
        assert runner._digest(plan) == runner._digest(second)
        assert list(map(runner._video, bins[0])) == sorted(map(runner._video, bins[0]))
    else:
        assert bins == [tasks]
    assert runner._balance_tasks([], n, window=24, max_batch_objs=2, views=4) == [[] for _ in range(n)]
    _, mixed = runner._make_plan(ev, ev.partition_tasks_lpt, tasks, n, dict(options, video_batch=4))
    assert mixed["balance_inactive"] == "mixed_video_batches"
    assert mixed["buckets"] == [[list(runner._video(t)) for t in ev.partition_tasks_lpt(tasks, i, n)]
                                  for i in range(n)]


def test_g83_invalid_descriptors_and_caps(ev, tmp_path):
    from dataclasses import replace

    t = _g83_task(ev, 1)
    for invalid in (dict(object_ids=(3, 3)), dict(n_objects=0), dict(estimated_work=0),
                    dict(expected_scored_object_frames=-1), dict(n_frames=0)):
        with pytest.raises(ValueError):
            runner._cost_vector(replace(t, **invalid), 8, 2, 4)
    for dupe in (t, replace(t, video_id="other"), replace(t, recording_key="other")):
        with pytest.raises(ValueError):
            runner._balance_tasks([t, dupe], 2, window=8, max_batch_objs=2, views=1)
    for cap in ("1", "-1"):
        with pytest.raises(ValueError, match="max-videos 0"):
            runner.main(["--g63a-balance-shards", "--max-videos", cap, "--shard", "0/2",
                         "--ckpt", "no-load", "--out", str(tmp_path)])
    assert not (tmp_path / ".g63a").exists()


@pytest.mark.parametrize("views", [1, 4])
@pytest.mark.parametrize("source", ["synthetic", "val_videos"])
def test_g83_load_proxies(ev, views, source):
    if source == "synthetic":
        tasks = [_g83_task(ev, i, 1618 if i < 5 else 50 + i * 139 % 320, 1 + i * 13 % 6)
                 for i in range(250)]
    else:
        val = _FROZEN / "manifests/val_videos.json"
        if not val.is_file():
            pytest.skip("frozen val_videos proxy unavailable")
        assert _sha(val) == val.with_suffix(".sha256").read_text().split()[0]
        grouped = {}
        for shard in _read(val)["shards"]:
            for clip in _read(_FROZEN / "vos_cache" / shard["path"] / "meta.json")["clips"]:
                ds = clip["dataset"]
                div = 4 if ds == "sav" else 1
                indices = clip["frame_indices"]
                grouped.setdefault((ds, clip["video"]), []).append((indices[0] // div, indices[-1] // div))
        tasks = []
        for (ds, video), spans in grouped.items():
            f = max(end for _, end in spans) + 1
            tasks.append(_g83_task(ev, video, f, len(spans), sum(f - 1 - start for start, _ in spans), ds))
        assert len(tasks) == 325 and sum(t.n_frames for t in tasks) == 84172

    options = dict(window=24, max_batch_objs=2, views=views)
    _, plan = runner._make_plan(ev, ev.partition_tasks_lpt, tasks, 8, dict(options, video_batch=1))
    for column in zip(*plan["loads"]):
        assert max(column) * 8 / sum(column) <= 1.12
    scalar = runner._balance_tasks(tasks, 8, rounds=0, **options)
    assert list(map(len, scalar)) == list(map(len, plan["buckets"]))


def test_g83_balanced_native_cli_and_failures(ev, monkeypatch, tmp_path, list_davis):
    import torch

    class Teacher(torch.nn.Module):
        def forward(self, frames, prompt, return_aux=False):
            return dict(mask_logits=frames[:, :, :1], occ_logits=frames[:, :, 1, 0, 0, None])

    def load(*args, **kwargs):
        return Teacher().eval(), dict(ckpt_sha256="a" * 64)

    monkeypatch.setattr(ev, "load_streaming_model", load)
    monkeypatch.setattr(torch.cuda, "is_available", _unexpected)
    opts = ["--g63a-mode", "off", "--g63a-balance-shards"]
    out, ref = tmp_path / "out", tmp_path / "ref"
    original = ev.partition_tasks_lpt
    for rank in range(3):
        args = [*list_davis, "--shard", f"{rank}/3", "--ckpt", "fake.pt", "--video-batch", "1"]
        ev.main([*args, "--out", str(ref)])
        runner.main([*opts, *args, "--out-dir", str(out)])
        assert ev.partition_tasks_lpt is original
    expected = ev.merge_shard_outputs(ref)
    assert ev.merge_shard_outputs(out)["macro"] == expected["macro"]
    monkeypatch.setattr(ev, "load_streaming_model", _unexpected)
    monkeypatch.setattr(runner, "_install", _unexpected)
    command = ["--g63a-balance-shards", "--merge-shards", str(out)]
    aggregate = ev.aggregate_streaming_metrics
    runner.main(command)
    assert ev.aggregate_streaming_metrics is aggregate
    summary = _read(out / "summary.json")
    for k in ("datasets", "macro"):
        assert summary[k] == expected[k]
    assert (out / "per_frame.jsonl").read_bytes() == (ref / "per_frame.jsonl").read_bytes()
    paths = [runner._plan_path(out, i, 3) for i in range(3)]
    assert len({_read(p)["plan_sha256"] for p in paths}) == 1
    summary_bytes = (out / "summary.json").read_bytes()
    for path in (*paths[:1], *runner._physical(out, 0, 3)):
        data = path.read_bytes()
        path.unlink()
        with pytest.raises((ValueError, FileNotFoundError)):
            runner.main(command)
        if path.suffix == ".jsonl":
            path.write_bytes(data + data.splitlines(keepends=True)[0])
        else:
            bad = json.loads(data)
            bad["plan_sha256" if "plan" in bad else "shard_idx"] = 7
            path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            runner.main(command)
        path.write_bytes(data)
        assert (out / "summary.json").read_bytes() == summary_bytes
        assert not list(out.glob(".g63a-merge-*"))
    # Even a recomputed binding cannot authorize nonmonotonic/duplicate frame keys.
    obj, rows = runner._physical(out, 0, 3)
    lines = rows.read_bytes().splitlines(keepends=True)
    lines[1] = lines[0]
    rows.write_bytes(b"".join(lines))
    binding = runner._binding(out, _read(paths[0])["plan"], 0, _read(paths[0])["schedules"])
    runner._write_stats(paths[0], dict(binding, binding_sha256=runner._digest(binding)))
    with pytest.raises(ValueError, match="duplicate"):
        runner.main(command)


def test_g83_plan_preflight_links_and_later_inputs(ev, tmp_path):
    ckpt = tmp_path / "checkpoint"
    ckpt.write_text("{}")
    out = tmp_path / "out"
    path = runner._plan_path(out, 0, 2)
    path.parent.mkdir(parents=True)
    args = ["--g63a-balance-shards", "--shard", "0/2"]
    for link in (path.symlink_to, path.hardlink_to):
        link(ckpt)
        with pytest.raises(ValueError, match="linked"):
            runner.main([*args, "--ckpt", str(ckpt), "--out", str(out)])
        path.unlink()
    path.write_text("{}")
    spec = tmp_path / "jobs.json"
    spec.write_text(json.dumps([dict(ckpt=str(ckpt), out=str(out)),
                                dict(ckpt=str(path), out=str(tmp_path / "next"))]))
    with pytest.raises(ValueError, match="separate"):
        runner.main([*args, "--g63a-ckpt-list", str(spec)])
    assert path.read_text() == "{}"


def test_g83_legacy_order_rolling_eleven_ranks(ev, tmp_path, monkeypatch):
    # Distinct simultaneous finishes, variable-length refills and lexical
    # rank 10 before 2. OLS amplifies reduction order differences.
    n = 11
    tasks = [_g83_task(ev, i, 10 + (i * 17) % 83, 1 + i % 5,
                       dataset="sav", scored=1 + i % 5) for i in range(61)]
    opts = dict(window=24, max_batch_objs=1, views=4, video_batch=3)
    bins, plan = runner._make_plan(ev, ev.partition_tasks_lpt, tasks, n, opts)
    native = [ev.partition_tasks_lpt(tasks, i, n) for i in range(n)]
    assert bins != native
    cfg = dict(ckpt_sha256="c" * 64, img_size=1024, tta="hflip_ms640", protocol="official")
    cfg["config_hash"] = ev.compute_config_hash(cfg)
    out, ref = tmp_path / "balanced", tmp_path / "reference"

    def objects(t):
        for oid in t.object_ids:
            score = (int(t.video_id) + oid) / 83.
            track = dict(n_scored=1, J=score, F=score**2, reapp_j_sum=score, reapp_n=1,
                         reapp5_j_sum=0, reapp5_n=0, absent_fp_sum=0, absent_n=0, flicker_sum=0,
                         flicker_gt_sum=0, flicker_n=0, ols_stats=[1, t.n_frames, score, 0, 0],
                         frame_buckets={k: [0, 0, 0] for k, *_ in ev.FRAME_BUCKETS},
                         time_buckets={k: [0, 0, 0] for k, *_ in ev.TIME_BUCKETS_SEC})
            yield dict(dataset=t.dataset, video_id=t.video_id, object_id=oid, independent=track, merged=track,
                       recording_key=t.recording_key, prompt_frame_idx=t.n_frames - 2)

    def completed(bucket):
        pending, active = list(bucket), []
        while pending or active:
            while pending and len(active) < 3:
                active.append((pending.pop(0), 0))
            for t, tick in active:
                if tick + 1 == t.n_frames:
                    yield t
            active = [(t, tick + 1) for t, tick in active if tick + 1 < t.n_frames]

    for root, partition in ((out, bins), (ref, native)):
        root.mkdir()
        for i, bucket in enumerate(partition):
            obj, rows = runner._physical(root, i, n)
            records = [r for t in bucket for r in objects(t)]
            obj.write_text(json.dumps(dict(cfg, config=cfg, shard_idx=i, num_shards=n, wall_s=i * .125,
                                           total_forwards=1, object_records=records, expected_cohort=plan["cohort"])))
            rows.write_text("".join(json.dumps(dict(dataset=t.dataset, video_id=t.video_id, object_id=oid,
                                                    frame_idx=t.n_frames - 1, value=-0.0)) + "\n"
                                    for t in completed(bucket) for oid in t.object_ids))
            if root == out:
                schedules = {t.recording_key: dict(eval_frame_indices=list(range(t.n_frames)),
                                                   object_prompts={str(k): t.n_frames - 2 for k in t.object_ids})
                             for t in bucket}
                binding = runner._binding(root, plan, i, schedules)
                runner._write_stats(runner._plan_path(root, i, n), dict(binding, binding_sha256=runner._digest(binding)))
    ev.merge_shard_outputs(ref)
    ev.merge_shard_outputs(out)
    assert (out / "per_frame.jsonl").read_bytes() != (ref / "per_frame.jsonl").read_bytes()
    runner.main(["--g63a-balance-shards", "--merge-only", str(out)])
    for name in ("summary.json", "per_frame.jsonl"):
        assert (out / name).read_bytes() == (ref / name).read_bytes()

    before = b'{"previous":true}\n'
    (out / "per_frame.jsonl").write_bytes(before)
    replace = Path.replace

    def fail(src, dest):
        if dest == out / "summary.json":
            raise OSError("injected publication failure")
        return replace(src, dest)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="publication failure"):
        runner._merge_balanced(ev, out)
    assert (out / "per_frame.jsonl").read_bytes() == before
    assert not list(out.glob(".g63a-merge-*"))


def test_g83_hash_seed_and_discovery_order():
    program = """
import importlib.util, sys
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location('runner', sys.argv[1])
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
tasks = [SimpleNamespace(dataset='sav', video_id=v, recording_key='sav:'+v, n_frames=60, n_objects=2,
                         object_ids=(1, 42), estimated_work=100, expected_scored_object_frames=40)
         for v in {str(i) for i in range(90)}]
bins = r._balance_tasks(tasks, 11, window=24, max_batch_objs=2, views=4)
print(r._digest([[r._video(t) for t in bucket] for bucket in bins]))
"""
    digests = [subprocess.check_output([sys.executable, "-B", "-c", program, str(_MODULE)],
                                       env=dict(os.environ, PYTHONHASHSEED=seed)) for seed in ("1", "830", "7")]
    assert len(set(digests)) == 1


@pytest.mark.parametrize("strict,tta,policy,gib", [
    (True, "none", [], 80.),
    (True, "none", ["--g63a-max-graphs=8"], 80.),
    (True, "none", ["--g63a-tta-graphs"], 80.),
    (True, "hflip_ms1152", [], 80.),
    (True, "hflip_ms1152", ["--g63a-tta-graphs"], 144.),
    (True, "hflip_ms1152", ["--g63a-max-graphs=8"], 144.),
    (True, "hflip_ms640", ["--g63a-max-graphs=4"], 144.),
    (False, "none", [], 48.),
    (False, "hflip_ms1152", ["--g63a-max-graphs=8"], 48.),
    (False, "hflip_ms1152", ["--g63a-tta-graphs"], 128.),
])
@pytest.mark.parametrize("override", [None, 0., 61.5])
def test_g83_effective_graph_budget(strict, tta, policy, gib, override):
    flags = ["--g63a-strict-graphs"] if strict else []
    if override is not None:
        flags += ["--g63a-max-graph-vram-gib", str(override)]
    opts, _ = runner._parse_args([*flags, *policy, "--", "--mode=strict", "--tta", tta])
    assert opts.g63a_max_graph_vram_gib == (gib if override is None else override)


@pytest.mark.parametrize("indices,bad", [([0, 1, 2], [0, 2]), ([0, 2, 4], [1, 4])])
def test_g83_balanced_scored_membership_and_recording_key(tmp_path, indices, bad):
    path = tmp_path / "rows.jsonl"
    key = dict(dataset="sav", video_id="a", object_id=3)
    record = dict(key, recording_key="sav:a", prompt_frame_idx=0, independent=dict(n_scored=2))
    videos = {("sav", "a"): dict(recording_key="sav:a", n_frames=indices[-1]+1, n_eval_frames=len(indices),
                                 object_ids=[3])}
    schedules = {"sav:a": dict(eval_frame_indices=indices, object_prompts={"3": 0})}
    runner._attach_schedules(videos, [["sav", "a"]], schedules)

    def write(frames):
        path.write_text("".join(json.dumps(dict(key, frame_idx=i)) + "\n" for i in frames))

    write(bad)
    with pytest.raises(ValueError, match="per-frame"):
        runner._check_rows(path, [record], videos)
    write(indices[1:])
    assert runner._check_rows(path, [record], videos)
    for change in (dict(recording_key="sav:b"), dict(prompt_frame_idx=1)):
        with pytest.raises(ValueError):
            runner._check_rows(path, [dict(record, **change)], videos)
