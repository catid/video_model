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
    assert runner._discover_root(None) == _CACHE / "walnut_pr2k_src"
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
