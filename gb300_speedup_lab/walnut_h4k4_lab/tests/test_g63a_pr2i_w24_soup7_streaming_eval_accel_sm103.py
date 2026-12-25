"""Release and end-to-end checks for the G63A streaming accelerator."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import weakref

import pytest
import torch

with pytest.MonkeyPatch.context() as _paths:
    _repo = Path(__file__).resolve().parents[3]
    _paths.syspath_prepend(str(_repo))
    if importlib.util.find_spec("second_opt") is None:
        _paths.syspath_prepend(str(_repo.parent / "cache/walnut_pr2k_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def upstream():
    with pytest.MonkeyPatch.context() as paths:
        if importlib.util.find_spec("second_opt") is None:
            paths.syspath_prepend(str(g._SRC))
        paths.syspath_prepend(str(g._source().parent))
        g.verify_pr2i_hashes()
        from results_vos import eval_vos_streaming as ev
        from second_opt.vos import models

        g.verify_pr2i_hashes()
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            yield ev, models
        finally:
            torch.set_num_threads(threads)


def tiny(models, mode="none", *, pattern="AAAA", causal=False):
    config = models.VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=24, d_model=64, n_layers=len(pattern),
        layer_pattern=tuple(pattern), causal_temporal=causal, d_ff=128, head_dim=32, dec_dim=64, stem_c2=16,
        stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1, corr_mid_requery=True,
        objbank_mode=mode, objbank_dim=16, objbank_num_parts=2, hyena_backend="pytorch",
        use_iter_corr_2pass=True, mfbank_causal_best=True, use_s4_occ_iou_head=True,
        vis_pre_head=True)
    return models.CorrHyena4DV3(config).eval()


def test_source_identity_and_live_policy(upstream, monkeypatch):
    ev, models = upstream
    src = g._source()
    assert g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    actual = g.verify_pr2i_hashes(allow_live_repo=True)
    assert g._TREE == "b287200ee57a688a43e53c6f096d4f96b1e885e186a3fbd01694b05c7a05bd03"
    assert actual["eval_vos_streaming"] == "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c"
    assert actual["second_opt.vos.models"] == "2b6c6e1c5b0dcc1c9b0b5d8ff082158a0c1e78cef88904b4db8ec1036bb485e9"
    assert len(actual) == 103
    for file in (src / "second_opt").rglob("*"):
        if file.suffix in (".py", ".cu"):
            path = file.relative_to(src)
            key = ".".join(path.with_suffix("").parts) if file.suffix == ".py" else path.as_posix()
            assert actual[key] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert actual["eval_vos_streaming"] == hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()
    with pytest.raises(TypeError, match="bool"):
        g.verify_pr2i_hashes(allow_live_repo=1)
    monkeypatch.setattr(g, "_SRC", src.parent / "unrelated")
    with pytest.raises(RuntimeError, match="disabled"):
        g.verify_pr2i_hashes(allow_live_repo=False)
    monkeypatch.setattr(models, "__file__", str(src / "second_opt/vos/metrics.py"))
    with pytest.raises(RuntimeError, match="mixed"):
        g.verify_pr2i_hashes()


@pytest.mark.parametrize("file", ["models.py", "eval_vos_streaming.py", "hyena_nd.py", "expert_ops.py"])
def test_pin_before_patching(upstream, monkeypatch, file):
    _, models = upstream
    model = tiny(models)
    sha = g._sha
    monkeypatch.setattr(g, "_sha", lambda p: "0" * 64 if p.name == file else sha(p))
    with pytest.raises(RuntimeError, match="SHA-256"):
        g.install_pr2i_w24_streaming_eval_accel(model)


@pytest.mark.parametrize("mode", ["pos_bank", "writer_aux_only"])
def test_banked_fails_closed(upstream, mode):
    ev, models = upstream
    model = tiny(models, mode)
    ad = ev.SlidingWindowStreamingAdapter(model, ev.SlidingWindowConfig(window_size=24, img_size=64))
    before = [vars(m).copy() for m in model.modules()]
    for target in (model, ad):
        with pytest.raises(ValueError, match="bank"):
            g.install_pr2i_w24_streaming_eval_accel(target)
    for m, original in zip(model.modules(), before, strict=True):
        assert original.keys() == vars(m).keys()
        assert all(v is vars(m)[k] for k, v in original.items())
    assert not ad._pending_objbank and not ad._objbank_by_view


@pytest.mark.parametrize("w,n,tta", [(24, 8, "none"), (24, 12, "hflip_ms640"), (16, 8, "none")])
@pytest.mark.parametrize("mode", g._MODES)
def test_cpu_adapter_and_teardown(upstream, w, n, tta, mode):
    ev, models = upstream
    model = tiny(models)
    cfg = ev.SlidingWindowConfig(img_size=64, ms_img_size=80, tta=tta, tta_fusion="hellinger",
                                 dtype="float32", window_size=w)
    ad = ev.SlidingWindowStreamingAdapter(model, cfg)
    assert ad._supports_query_only_last_n
    frames = torch.randint(256, (w, 3, 64, 64), dtype=torch.uint8)
    prompt = torch.zeros(1, 64, 64)
    prompt[:, 4:28, 6:25] = 1

    def run():
        return ad._forward_windows_tta_batch([list(frames)], [prompt], adapters=[ad],
                                             n_new=n, slice_to_n_new=True)
    ref = run()
    assert ref[0].shape == (1, n, 64, 64)
    keys = list(model.state_dict())
    with g.install_pr2i_w24_streaming_eval_accel(ad, mode=mode) as lease:
        assert list(model.state_dict()) == keys
        assert all(v["exact"] for v in g._parity(ref, run()).values())
    lease.restore()
    lease.uninstall()
    lease.close()
    assert all(v["exact"] for v in g._parity(ref, run()).values())


def test_numerical_guard():
    ref = (torch.ones(1, 1), torch.ones(1, 1), None)
    for value in (float("nan"), 1.02, 1.000001):
        with pytest.raises(AssertionError):
            g._parity(ref, (ref[0], torch.full_like(ref[1], value), None))
    with pytest.raises(AssertionError):
        g._parity(ref, (ref[0], ref[1], ref[1]))


@pytest.mark.parametrize("device,size", [("cpu", 64), ("cuda", 768)])
def test_causal_haahhaa_delegates(upstream, device, size):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GB300 integration")
    _, models = upstream
    model = tiny(models, pattern="HAAHHAA", causal=True).to(device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        x = torch.rand(1, 4, 3, size, size, device=device)
        mask = torch.rand(1, 1, size, size, device=device)
        ref = model(x, mask, query_only_last_n=1)
        with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
            assert not lease.state.eligible()
            torch.testing.assert_close(model(x, mask, query_only_last_n=1), ref, rtol=0, atol=0)
            assert not lease.stats().get("captures")


def test_mode_selection_and_conflicts(upstream):
    _, models = upstream
    model = tiny(models)
    for invalid in (None, "fp8", "bf16", 1, []):
        with pytest.raises(ValueError, match="mode"):
            g.install_pr2i_w24_streaming_eval_accel(model, mode=invalid)
    for mode, conflict in (("bf16_exact", "fp8_fast"), ("fp8_fast", "bf16_hyena"), ("bf16_hyena", "bf16_exact")):
        with g.install_pr2i_w24_streaming_eval_accel(model, mode=mode) as lease:
            with pytest.raises(ValueError, match="conflicting"):
                g.install_pr2i_w24_streaming_eval_accel(model, mode=conflict)
            assert lease.stats()["mode"] == mode
            assert lease.stats()["retained_graphs"] == 0
            with g.install_pr2i_w24_streaming_eval_accel(model, mode=mode) as other:
                assert other.state is lease.state
        assert all("forward" not in vars(mod) for mod in model.modules())


@pytest.mark.parametrize("key,bad", [
    ("max_graphs", -1), ("max_graphs", True), ("max_graphs", 1.5),
    ("max_graph_vram_gib", -1.), ("max_graph_vram_gib", float("inf")),
    ("max_graph_vram_gib", float("nan")), ("allow_cuda_graphs", "on"), ("allow_cuda_graphs", 1),
    ("window", 0), ("window", 25), ("window", True), ("window", 8.0),
])
def test_invalid_graph_policy(upstream, key, bad):
    with pytest.raises(ValueError, match=key):
        g.install_pr2i_w24_streaming_eval_accel(**{key: bad})


def test_graph_admission_limits_on_cpu(upstream):
    ev, models = upstream
    model = tiny(models)
    ad = ev.SlidingWindowStreamingAdapter(model, ev.SlidingWindowConfig(window_size=16))
    inputs = {"rgb": torch.empty(1, 16, 3, 8, 8)}
    with g.install_pr2i_w24_streaming_eval_accel(model, window=8) as lease:
        assert lease.state._can_capture({"rgb": inputs["rgb"][:, :8]})
        assert not lease.state._can_capture({"rgb": inputs["rgb"][:, :7]})
        with pytest.raises(ValueError, match="conflicting graph"):
            g.install_pr2i_w24_streaming_eval_accel(model, window=16)
    with g.install_pr2i_w24_streaming_eval_accel(ad, max_graph_vram_gib=1) as lease:
        state = lease.state
        assert state._can_capture(inputs)
        assert not state._can_capture({"rgb": inputs["rgb"][:, :15]})
        state.graph_bytes = 2**30 - 1
        assert not state._can_capture(inputs)
        assert lease.stats()["graph_cap_hits"] == lease.stats()["prefix_skips"] == 1
        with pytest.raises(ValueError, match="conflicting graph"):
            g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=False)
    for policy in (dict(allow_cuda_graphs=False), dict(max_graphs=0), dict(max_graph_vram_gib=0)):
        with g.install_pr2i_w24_streaming_eval_accel(ad, **policy) as lease:
            assert not lease.state._can_capture(inputs)
            assert lease.stats()["captures"] == lease.stats()["eager_fallback_calls"] == 0


def test_mask_iou_and_fp8_measurements():
    left = torch.tensor([0.0001, 0.0001, -1.0, -1.0])
    right = torch.tensor([0.0001, -0.0001, -1.0, -1.0])
    a, b = (left, None, None), (right, None, None)
    with pytest.raises(AssertionError, match="BF16"):
        g._parity(a, b)
    metrics = g._parity(a, b, "fp8_fast")["mask_logits"]
    assert metrics["iou"] == .5 and metrics["cosine"] > .99995
    assert metrics["union"] == 2 and metrics["intersection"] == 1
    empty = (torch.full_like(left, -1), None, None)
    assert g._parity(empty, empty)["mask_logits"]["iou"] == 1
    with pytest.raises(AssertionError, match="nonfinite"):
        g._parity(a, (right * float("nan"), None, None), "fp8_fast")


def test_hygiene_clean_tracked_checkout(monkeypatch, tmp_path):
    import subprocess

    # Isolate all roots inspected by _hygiene, including the source
    # checkout, which can be shared with unrelated Python processes.
    repo = tmp_path / "repo"
    src = tmp_path / "src"
    repo.mkdir()
    src.mkdir()
    monkeypatch.setattr(g, "_source", lambda: src)

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                                        *args], cwd=repo, text=True)

    module = repo / g._MODULE.name
    tests = repo / "tests" / ("test_" + module.name)
    tests.parent.mkdir()
    module.write_text(g._MODULE.read_text())
    tests.write_text(Path(__file__).read_text())
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "fixture")
    assert len(git("ls-files").splitlines()) == 2
    monkeypatch.setattr(g, "_MODULE", module)
    monkeypatch.setattr(g, "_REPO", repo)
    monkeypatch.setattr(g, "_WORK", tmp_path / "work")
    assert not g._hygiene()["git_diff"]
    tests.write_text("import unexpected_package")
    with pytest.raises(RuntimeError, match="diff="):
        g._hygiene()
    git("add", ".")
    git("commit", "-qm", "bad import")
    with pytest.raises(RuntimeError, match="unexpected_package"):
        g._hygiene()
    git("checkout", "-q", "HEAD~1")
    for root in (repo, src):
        stale = root / "stale.pyc"
        stale.touch()
        try:
            with pytest.raises(RuntimeError, match="stale.pyc"):
                g._hygiene()
        finally:
            stale.unlink()


def test_release_report_if_present(upstream):
    assert g._VERSION == "v5"
    if not g.BENCH_JSON.is_file():
        return
    raw = g.BENCH_JSON.read_bytes()
    report = json.loads(raw)
    assert report["stale_sections"] == []
    assert report["commit"] == g._COMMIT and report["allow_live_repo"] is True
    hashes = g.files_sha256()
    assert hashes["g71c"] == g._sha(g._MODULE.parent / "g71c_teacher_g1_objbank_ic2_sm103.py")
    if report["version"] == "v4":
        # Pin the entire pre-PR-2K report and check all unchanged inputs.
        assert hashlib.sha256(raw).hexdigest() == "8565f4f4901dd3c1464ac0994e54a47cd4ada5795687098759b3800f3462aa08"
        archived = report["files_sha256"]
        assert archived.keys() == hashes.keys() - {"g71c", "runner", "runner_tests"}
        # G79 changed the shared provider after this archived v4 run.
        assert hashes["g29"] == "37de1330953230b91106a544e6dcda15fb2b1737638cca0a60d0f8f100b8c54f"
        assert {k for k in archived if archived[k] != hashes[k]} == {
            "g29",
            "module", "tests", "eval_vos_streaming", "second_opt.vos.attention_3d", "second_opt.vos.data",
            "second_opt.vos.ema_clip", "second_opt.vos.self_kd", "second_opt.vos.train_vos",
            "second_opt.vos.vos_aug_triton", "second_opt.vos.models", "second_opt.vos.object_bank_v1",
            "second_opt.vos.graft_harness", "second_opt.vos.loss_kernels_q4",
        }
    else:
        assert report["version"] == g._VERSION
        assert g._MODULE.stat().st_mtime_ns < Path(__file__).stat().st_mtime_ns < g.BENCH_JSON.stat().st_mtime_ns
        assert report["files_sha256"] == hashes
    assert report["warmup"] == 4 and report["iters"] == 8 and report["graph_breaks"] == 0
    assert report["model_keys"] == 366 and report["checkpoint_meta"]["which"] == "ema"
    assert report["files_sha256"]["soup7"] == report["checkpoint_meta"]["ckpt_sha256"] == g._SOUP
    assert report["cross_window_leak"] == report["cross_object_leak"] == 0
    assert report["gpu_index"] == 1 and "GB300" in report["gpu"]
    assert report["default_mode"] == "bf16_exact" and report["native_use_fp8_sdpa"] is True
    assert report["native_frozen_teacher_fp8_eval"] is False
    assert report["graph_cache_capacity"] == (16 if report["version"] == "v4" else g._GRAPH_CAP)
    assert set(report["modes"]) == {"bf16_exact", "bf16_hyena", "fp8_fast"}
    assert not report["new_triton_kernels"] and not report["new_gluon_kernels"]
    assert not any(report["hygiene"][key] for key in ("git_diff", "pyc", "proprietary_imports"))
    assert report["profile"].keys() == {g._name(*case) for case in g._CASES[:-1]}
    for profile in report["profile"].values():
        assert profile["repeats"] == 3
        assert profile["inclusive_ms"]["adapter"] > profile["inclusive_ms"]["stem.forward"] > 0
        assert sum(k.endswith("._run_sdpa") for k in profile["self_ms"]) == 4
    assert set(report["ablation"]) == {g._name(*c) for c in g._CASES if c[0] == 24 and c[2] == 8}
    for name, ablation in report["ablation"].items():
        assert {"bare", "layout_visibility", "graph", "g26", "fp8_sdpa", "fp8_mlp"} <= ablation.keys()
        assert ablation["g26"]["parity"]["mask_logits"]["exact"]
        assert ablation["fp8_mlp"]["dispatch"]["scaled_mm"] > 0
        if "768" not in name:
            assert ablation["hyena"]["dispatch"]["g29_fft"] > 0
    tables = report["bench"], report["bench_with_video_caches"]
    assert {g._name(24, 1024, n, tta) for n in (4, 8, 12) for tta in (False, True)} <= tables[1].keys()
    for mode in g._MODES:
        assert report["modes"][mode] == g._rollup(tables, mode)
        assert report["modes"][mode]["davis"]["mask_logits"]["empty_unions"] == 0
    for attached, table in zip((False, True), tables, strict=True):
        assert set(table) == {g._name(*case) for case in g._CASES}
        for case in g._CASES:
            w, size, n, tta = case
            row = table[g._name(*case)]
            assert row["video_caches"] is attached
            assert row["slice_to_n_new"] and (row["window"], row["img_size"], row["n_new"]) == (w, size, n)
            views = 4 if tta else 1
            assert row["views"] == views and row["ms_img_size"] == (1152 if tta else 0)
            if tta:
                assert row["tta"] == "hflip_ms1152" and row["tta_fusion"] == "hellinger"
            variants = ("bare", "bf16_exact", "bf16_hyena", "fp8_fast")
            assert row["cold_to_rolling"]["bare"] == row["cold_to_rolling"]["bf16_exact"]
            if attached:
                assert row["cold_to_repeat"]["bare"] == row["cold_to_repeat"]["bf16_exact"]
                assert {"repeat_original", "repeat_other_object"} <= row["forward"]["bf16_exact"]["parity"].keys()
            for order, arms in (("forward", variants), ("reverse", variants[::-1])):
                assert tuple(row[order]) == arms
                for arm in arms:
                    result = row[order][arm]
                    times = result["step_ms"]
                    assert len(times) == 8 and min(times) > 0 and result["warmup_ms"] > 0
                    assert statistics.median(times) == result["median_ms"]
                    unique = w + 11 * n
                    if attached:
                        assert result["native_stem_misses"] == unique * views
                        assert result["native_ring_misses"] == unique
                    if arm == "bare":
                        continue
                    stats = result["warmup_and_timed_frames"]
                    assert stats["mode"] == arm and stats["captures"] == (2 if tta else 1)
                    assert stats["replays"] == 12 * views and stats["g26_qkv"] == 48 * views
                    assert stats["graph_hits"] == stats["replays"] - stats["captures"]
                    assert stats["encoded"] == (0 if attached else unique * views)
                    assert stats["padded"] == (0 if attached else max(0, 5 - n) * 11 * views)
                    assert stats["reused"] == (0 if attached else (w - n) * 11 * views)
                    assert stats["layout_calls"] > 0 and stats["visibility_calls"] > 0
                    assert stats.get("fp8_sdpa", 0) == (48 * views if arm == "fp8_fast" else 0)
                    if arm in ("bf16_hyena", "fp8_fast") and size == 1024:
                        assert stats["g29_fft"] == (96 if tta else 48)
                        if tta:
                            assert stats["g28c_fft"] == 96
                    else:
                        assert "g29_fft" not in stats and "g28c_fft" not in stats
                    assert len(result["timed_parity"]) == 8
                    for check in [*result["parity"].values(), *result["timed_parity"]]:
                        assert check.keys() == {"mask_logits", "occ_logits", "pred_iou"}
                        if arm == "bf16_exact":
                            assert check["mask_logits"]["iou"] >= .9999
                            assert all(r["exact"] and r["cosine"] >= .99995 for r in check.values())
            medians = {arm: statistics.fmean(row[o][arm]["median_ms"] for o in ("forward", "reverse"))
                       for arm in variants}
            assert row["summary"]["mean_median_ms"] == medians
            for mode in g._MODES:
                assert row["summary"][mode]["speedup"] == medians["bare"] / medians[mode]
                isolation = row["reverse"][mode]["isolation"]
                assert set(isolation) == {"original", "next_window", "after_window", "other_object", "after_object"}
                assert all(m["max_abs"] == 0 for check in isolation.values() for m in check.values())


def test_reentrant_leases_restore_even_on_exception(upstream, monkeypatch):
    ev, models = upstream
    model = tiny(models)
    ad = ev.SlidingWindowStreamingAdapter(model, ev.SlidingWindowConfig())
    before = {m: m.forward for m in model.modules()}
    first = g.install_pr2i_w24_streaming_eval_accel(model)
    installed = model.stem.forward
    assert installed != before[model.stem]
    with pytest.raises(ArithmeticError):
        with g.install_pr2i_w24_streaming_eval_accel(adapter=ad) as second:
            first.restore()
            assert model.stem.forward is installed
            raise ArithmeticError
    assert second.closed
    with pytest.raises(RuntimeError, match="closed"):
        first.__enter__()
    assert all(m.forward == fn and "forward" not in vars(m) for m, fn in before.items())
    monkeypatch.setattr(model.stem, "forward", before[model.stem])
    with pytest.raises(RuntimeError, match="overridden"):
        g.install_pr2i_w24_streaming_eval_accel(model)
    with pytest.raises(TypeError):
        g.install_pr2i_w24_streaming_eval_accel(torch.nn.Linear(3, 3))


def test_concurrent_install_close_and_stats(upstream):
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    from threading import Barrier

    model = tiny(upstream[1])

    def together(barrier, fn, *args):
        barrier.wait(timeout=10)
        return fn(*args)

    with ThreadPoolExecutor(4) as pool:
        start = Barrier(2)
        installs = [pool.submit(together, start, g.install_pr2i_w24_streaming_eval_accel, model)
                    for _ in range(2)]
        first, second = (f.result(timeout=15) for f in installs)
        with second, first:
            state = first.state
            assert state is second.state and state.refs == 2
            wrappers = list(state.slots)
            assert wrappers
            # Hold dispatch halfway through one replay. Neither close nor
            # stats may publish the global count without its resolution row.
            start = Barrier(5)
            with state.lock:
                row = state.by_resolution["64"]
                state.counters["replays"] += 1
                calls = [pool.submit(together, start, fn)
                         for fn in (first.close, first.close, first.stats, second.stats)]
                start.wait(timeout=10)
                done, _ = wait(calls, timeout=0.1, return_when=FIRST_COMPLETED)
                assert not done
                row["replays"] += 1
            _, _, a, b = (f.result(timeout=10) for f in calls)
            assert first.closed and first.state is None
            assert not second.closed and second.state is state and state.refs == 1
            assert all(module.forward is wrapper for module, wrapper in wrappers)
            for snapshot in (a, b, first.stats(), second.stats()):
                assert snapshot["replays"] == snapshot["by_resolution"]["64"]["replays"] == 1
                snapshot["by_resolution"]["64"].clear()
            state._record(torch.empty(64, 64), replays=1)
            assert first.stats()["by_resolution"]["64"]["replays"] == 1
            assert second.stats()["by_resolution"]["64"]["replays"] == 2
        assert state.refs == 0 and all("forward" not in vars(module) for module, _ in wrappers)


def test_native_child_hook_stats_during_close(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import Event

    model = tiny(upstream[1])
    model.child = torch.nn.Identity().eval()
    monkeypatch.setattr(type(model), "forward", lambda mod, frames, prompt: mod.child(frames))
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    frames = torch.empty(1, 1, 3, 768, 768, device="meta")
    prompt = torch.empty(1, 1, 768, 768, device="meta")
    in_hook, closing, sampled = Event(), Event(), Event()

    def hook(mod, args, output):
        in_hook.set()
        assert closing.wait(5)
        assert second.stats()["replays"] == 0
        sampled.set()

    def forward():
        with torch.inference_mode():
            return model(frames, prompt)

    def close():
        assert in_hook.wait(5)
        # Keep the install lock through sampling even if close finishes immediately.
        with g._INSTALL_LOCK:
            first.close()
            assert sampled.wait(5), "hook stats waited for the install lock"

    class WatchdogLock:
        def __enter__(self):
            # The hook is paused, so the next state lock request is from close.
            if in_hook.is_set() and not closing.is_set():
                self.available = lock.acquire(blocking=False)
                closing.set()
                if self.available:
                    return
            # Break a regressed cycle so executor shutdown cannot hang pytest.
            assert lock.acquire(timeout=5), "close and child hook deadlocked"

        def __exit__(self, *exc):
            lock.release()

    with (g.install_pr2i_w24_streaming_eval_accel(model) as first,
          g.install_pr2i_w24_streaming_eval_accel(model) as second,
          model.child.register_forward_hook(hook)):
        state = first.state
        assert state is second.state
        monkeypatch.setattr(state, "eligible", lambda: True)
        lock = state.lock
        monkeypatch.setattr(state, "lock", WatchdogLock())
        with ThreadPoolExecutor(2) as pool:
            dispatch = pool.submit(forward)
            teardown = pool.submit(close)
            teardown.result(timeout=5)
            assert dispatch.result(timeout=5) is frames
        assert state.lock.available, "native child hook held the model lock"
        assert first.closed and not second.closed and state.refs == 1


@pytest.mark.parametrize("target", ["model", "stem", "during_eager", "graph_stem", "capture", "replay"])
@pytest.mark.parametrize("pre", [False, True], ids=["forward", "pre"])
@pytest.mark.parametrize("same_lease", [True, False], ids=["same", "cross"])
def test_global_hook_concurrent_close(upstream, monkeypatch, target, pre, same_lease):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import Event
    from types import SimpleNamespace

    model = tiny(upstream[1])
    module = model.stem if target == "stem" else model
    module.child = torch.nn.Identity().eval()
    monkeypatch.setattr(type(module), "forward", lambda mod, frames, prompt: mod.child(frames))
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    frames = torch.empty(1, 1, 3, 768, 768)
    prompt = torch.empty(1, 1, 768, 768)
    in_hook, closing, reentering = Event(), Event(), Event()

    def hook(mod, *args):
        if mod is module.child:
            in_hook.set()
            assert closing.wait(5)
            reentering.set()
            (first if same_lease else second).close()

    def close():
        assert in_hook.wait(5)
        first.close()

    class WatchdogLock:
        def __enter__(self):
            if in_hook.is_set() and not closing.is_set():
                # close owns both lifecycle locks and is about to take state.lock.
                closing.set()
                assert reentering.wait(5)
            # Break a regression before executor shutdown can hang the suite.
            assert lock.acquire(timeout=5), "global hook and close deadlocked"

        def __exit__(self, *exc):
            lock.release()

    class ExecutionLock:
        def __enter__(self):
            assert execution.acquire(timeout=5), "close waited for execution"

        def __exit__(self, *exc):
            execution.release()

    def forward():
        with torch.inference_mode():
            return module(frames, prompt)

    register = (torch.nn.modules.module.register_module_forward_pre_hook if pre
                else torch.nn.modules.module.register_module_forward_hook)
    graph = target in ("graph_stem", "capture", "replay")
    opts = dict(allow_cuda_graphs=graph, enable_g1_streaming=False)
    with (g.install_pr2i_w24_streaming_eval_accel(model, **opts) as first,
          g.install_pr2i_w24_streaming_eval_accel(model, **opts) as second):
        state = first.state
        lock, execution = state.lock, state._dispatch_lock
        monkeypatch.setattr(state, "lock", WatchdogLock())
        monkeypatch.setattr(state, "_dispatch_lock", ExecutionLock())
        monkeypatch.setattr(state, "eligible", lambda: True)
        monkeypatch.setattr(state, "_signature", lambda device: "sig")
        monkeypatch.setattr(state, "_encode", lambda *a: pytest.fail("stem accelerated with global hook"))
        # Exercise registration after eligibility too. _engines is entered
        # immediately before the accelerated eager forward.
        late = target == "during_eager"
        monkeypatch.setattr(g, "_engines", lambda *a, **kw: register(hook) if late else nullcontext())
        handle = None if late or graph else register(hook)
        if graph:
            # _signature runs only after the global/child hook check succeeded.
            def signature(device):
                nonlocal handle
                handle = register(hook)
                return "sig"

            def stem(mod, x, pm):
                return (module.child(x) if target == "graph_stem" else x), pm

            def capture(inputs, *args):
                if target == "capture":
                    module.child(inputs["rgb"])
                return SimpleNamespace(calls={}, replay=replay)

            def replay(inputs):
                x = inputs["rgb"]
                return module.child(x) if target == "replay" else x

            monkeypatch.setattr(state, "_signature", signature)
            monkeypatch.setattr(type(model.stem), "forward", stem)
            monkeypatch.setattr(state, "_capture", capture)
        try:
            with ThreadPoolExecutor(2) as pool:
                dispatch = pool.submit(forward)
                teardown = pool.submit(close)
                teardown.result(timeout=5)
                assert dispatch.result(timeout=5) is frames
        finally:
            if handle is not None:
                handle.remove()
        assert first.closed and second.closed == (not same_lease)
        assert state.refs == int(same_lease)
        assert state.counters["replays"] == int(graph)
        assert not state._inflight_calls and not state._cleanup_pending
        assert len(state.graphs) == int(graph and same_lease)
        for lease in (first, second):
            stats = lease.stats()
            assert stats["captures"] == stats["encoded"] == 0
            assert stats["replays"] == int(graph and not lease.closed)
            assert stats["eager_fallback_calls"] == int(late)
            assert stats["by_resolution"].get("768", {}).get("eager_fallback_calls", 0) == int(late)


@pytest.mark.parametrize("concurrent", [False, True], ids=["reentrant", "other_thread"])
@pytest.mark.parametrize("where", ["decoder", "before_output_hook"])
@torch.inference_mode()
def test_native_diagnostics_survive_close(upstream, concurrent, where):
    from concurrent.futures import ThreadPoolExecutor

    model = tiny(upstream[1])
    mid = model.mid_corr_block
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.rand(1, 1, 64, 64)

    def run():
        return model(frames, prompt, query_only_last_n=2, return_occ_diag=True)

    ref = run()
    assert {"pre_occ_logit", "pre_occ_logits"} <= ref.keys()
    original_call = model._call_impl

    def close(*args):
        pending = mid._pre_occ_last
        assert pending is not None
        if concurrent:
            pool.submit(lease.close).result(timeout=5)
        else:
            lease.close()
        assert lease.closed and state.refs == 0
        assert mid._pre_occ_last is pending

    with ThreadPoolExecutor(1) as pool, g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        state = lease.state
        handle = (model.decoder.register_forward_pre_hook(close) if where == "decoder"
                  else model.register_forward_hook(close, prepend=True))
        with handle:
            out = run()
        assert lease.closed and model._call_impl == original_call
        assert state._inflight_calls == 0 and not state._cleanup_pending
        assert mid._pre_occ_last is None
        assert out.keys() == ref.keys()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("direct", [True, False], ids=["forward", "module"])
@pytest.mark.parametrize("where", ["after_output_hook", "before_output_hook", "decoder", "graph_hit"])
@torch.inference_mode()
def test_native_diagnostics_after_final_close(upstream, monkeypatch, direct, where):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import Event
    from types import SimpleNamespace

    model = tiny(upstream[1])
    mid = model.mid_corr_block
    original = model._call_impl
    original_mid = type(mid)
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.rand(1, 1, 64, 64)
    paused, resume = Event(), Event()

    @torch.inference_mode()
    def second():
        run = model.forward if direct else model
        return run(frames, prompt, query_only_last_n=2, return_occ_diag=True)

    def first():
        if where == "graph_hit":
            return model(rgb, pm, query_only_last_n=2, return_occ_diag=True)
        return model(-frames, prompt, query_only_last_n=2, return_occ_diag=True)

    if where == "graph_hit":
        rgb = torch.randn(1, 2, 3, 768, 768)
        pm = torch.rand(1, 1, 768, 768)
    expected = first()
    ref = second()
    # Direct forward bypasses PR-2K's hook that publishes the plural key.
    assert "pre_occ_logit" in ref and ("pre_occ_logits" in ref) == (not direct)
    mid._pre_occ_last = None
    future = pending = None

    def pause(*args):
        nonlocal pending
        pending = mid._pre_occ_last
        paused.set()
        assert resume.wait(10)

    def close_then_start(*args):
        nonlocal future
        handle.remove()
        lease.close()
        with model.decoder.register_forward_pre_hook(pause):
            future = pool.submit(second)
            assert paused.wait(10) and pending is not None

    with (ThreadPoolExecutor(1) as pool,
          g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=True) as lease):
        state = lease.state
        if where == "graph_hit":
            # Populate the cache first, then pause between plan lookup and replay.
            monkeypatch.setattr(g, "_cuda_eval", lambda x: x is rgb)
            monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
            monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 1)
            monkeypatch.setattr(state, "eligible", lambda: True)
            monkeypatch.setattr(state, "_signature", lambda device: ())
            plan = SimpleNamespace(calls={}, replay=lambda inputs: dict(expected))
            monkeypatch.setattr(state, "_capture", lambda *args: plan)
            mid._pre_occ_last = torch.full((1,), float("nan"))
            result = model.forward(rgb, pm, query_only_last_n=2, return_occ_diag=True)
            _assert_identical_tree({k: v for k, v in expected.items() if k != "pre_occ_logits"}, result)
            assert mid._pre_occ_last is expected["pre_occ_logits"]

            def signature(device):
                nonlocal handle
                handle = model.stem.register_forward_pre_hook(close_then_start)
                return ()

            monkeypatch.setattr(state, "_signature", signature)
            handle = nullcontext()
        elif where == "decoder":
            handle = model.decoder.register_forward_pre_hook(close_then_start)
        else:
            handle = model.register_forward_hook(close_then_start, prepend=where == "before_output_hook")
        try:
            with handle:
                retiring = first()
            assert lease.closed and not state._cleanup_pending
            if where == "graph_hit":
                assert state.counters["graph_hits"] == 1
            assert retiring["pre_occ_logits"] is not pending
            _assert_identical_tree(expected, retiring)
            assert mid._pre_occ_last is pending
        finally:
            resume.set()
        out = future.result(timeout=10)
    _assert_identical_tree(ref, out)
    assert mid._pre_occ_last is None and model._call_impl == original
    assert type(mid) is original_mid
    assert "forward" not in vars(model) and "forward" not in vars(model.stem)


@pytest.mark.parametrize("direct", [True, False], ids=["forward", "module"])
@torch.inference_mode()
def test_nested_diagnostics_keep_parent_suffix(upstream, direct):
    model = tiny(upstream[1])
    mid = model.mid_corr_block
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.rand(1, 1, 64, 64)

    def inner():
        run = model.forward if direct else model
        return run(-frames, prompt, query_only_last_n=3, return_occ_diag=True)

    def outer():
        return model(frames, prompt, query_only_last_n=2, return_occ_diag=True)

    expected_inner = inner()
    expected_outer = outer()

    def reenter(*args):
        handle.remove()
        pending = mid._pre_occ_last
        assert pending.shape[1] == 2
        _assert_identical_tree(expected_inner, inner())
        assert mid._pre_occ_last is pending

    with g.install_pr2i_w24_streaming_eval_accel(model):
        _assert_identical_tree(expected_inner, inner())
        if direct:
            assert mid._pre_occ_last.shape[1] == 3
        with model.register_forward_hook(reenter, prepend=True) as handle:
            _assert_identical_tree(expected_outer, outer())
        assert mid._pre_occ_last is None


@torch.inference_mode()
def test_deferred_cleanup_only_clears_owned_diagnostics(upstream):
    model = tiny(upstream[1])
    mid = model.mid_corr_block
    later = torch.ones(1)

    def replace(*args):
        lease.close()
        mid._pre_occ_last = later

    with (g.install_pr2i_w24_streaming_eval_accel(model) as lease,
          model.register_forward_hook(replace)):
        model(torch.randn(1, 4, 3, 64, 64), torch.rand(1, 1, 64, 64), return_occ_diag=True)
    assert mid._pre_occ_last is later


@torch.inference_mode()
def test_decoder_reinstall_preserves_output_diagnostics(upstream):
    model = tiny(upstream[1])
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.rand(1, 1, 64, 64)
    original = model._call_impl

    def run():
        return model(frames, prompt, query_only_last_n=2, return_occ_diag=True)

    ref = run()

    def replace(*args):
        pending = model.mid_corr_block._pre_occ_last
        assert pending is not None
        lease.close()
        with g.install_pr2i_w24_streaming_eval_accel(model) as replacement:
            assert replacement.state is not state
        assert replacement.closed and model.mid_corr_block._pre_occ_last is pending
        assert state._lifetime.pending_diag_clear

    with (g.install_pr2i_w24_streaming_eval_accel(model) as lease,
          model.decoder.register_forward_pre_hook(replace)):
        state = lease.state
        out = run()
        assert lease.closed and model._call_impl == original
        assert {"pre_occ_logit", "pre_occ_logits"} <= out.keys()
        _assert_identical_tree(ref, out)
        assert model.mid_corr_block._pre_occ_last is None
        assert not state._lifetime.inflight and not state._lifetime.pending_diag_clear
        assert all("forward" not in vars(m) for m in model.modules())


def _cpu_eager_dispatch(monkeypatch, state):
    # Exercise the production admission and eager paths, then run the pinned
    # model on a small CPU crop in place of the full-resolution CUDA kernels.
    from contextlib import nullcontext

    run = state.run_model

    def cropped(frames, prompt, counts, **kwargs):
        return run(frames[..., :64, :64].contiguous(), prompt[..., :64, :64].contiguous(), counts, **kwargs)

    monkeypatch.setattr(g, "_cuda_eval", lambda frames: frames.size(-1) == 768)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(g, "_engines", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(state, "eligible", lambda: True)
    monkeypatch.setattr(state, "_signature", lambda device: ())
    monkeypatch.setattr(state, "run_model", cropped)


@torch.inference_mode()
def test_direct_forward_eager_concurrent_final_close(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    model = tiny(upstream[1])
    frames = torch.randn(2, 3, 3, 768, 768)
    pm = torch.rand(2, 1, 768, 768)
    mid = model.mid_corr_block
    decode = model.decoder.forward

    def close_then_decode(*args, **kwargs):
        pending = mid._pre_occ_last
        assert pending is not None
        pool.submit(lease.close).result(timeout=5)
        assert lease.closed and mid._pre_occ_last is pending
        assert state._lifetime.pending_diag_clear
        return decode(*args, **kwargs)

    def run():
        return model.forward(frames, pm, query_only_last_n=1, return_occ_diag=True)

    with (ThreadPoolExecutor(1) as pool,
          g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=False,
                                                   enable_g1_streaming=False) as lease):
        state = lease.state
        _cpu_eager_dispatch(monkeypatch, state)
        ref = run()
        assert "pre_occ_logit" in ref
        mid._pre_occ_last = None
        monkeypatch.setattr(model.decoder, "forward", close_then_decode)
        out = run()
        assert lease.closed and state.counters["eager_fallback_calls"] == 2
        assert mid._pre_occ_last is None and not state._inflight_calls
        _assert_identical_tree(ref, out)


@pytest.mark.parametrize("replacement", ["none", "close_immediately", "keep_open"])
@torch.inference_mode()
def test_compic2_suffix_concurrent_close_before_decode(upstream, monkeypatch, replacement):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    model = tiny(upstream[1], "decoder_compic2")
    model.decoder.iter_corr.ic2_causal_proto = True
    modules = (model.decoder.iter_corr, model.decoder.objbank_dec)
    original = [m.forward for m in modules]
    original_call = model._call_impl
    frames = torch.randn(1, 3, 3, 768, 768)
    pm = torch.rand(1, 1, 768, 768)
    opts = dict(enable_triton_objbank=True, enable_objbank_suffix=True, allow_cuda_graphs=False)
    decode = model.decoder.forward

    def close_then_decode(*args, **kwargs):
        pool.submit(lease.close).result(timeout=5)
        assert lease.closed
        if replacement != "none":
            new = stack.enter_context(g.install_pr2i_w24_streaming_eval_accel(model, **opts))
            if replacement == "close_immediately":
                new.close()
        assert all(m.forward is fn for m, fn in zip(modules, patched))
        return decode(*args, **kwargs)

    def run():
        out = model(frames, pm, query_only_last_n=1, return_occ_diag=True,
                    update_objbank_state=True, objbank_update_last_n=1)
        out["objbank_next_state"] = vars(out["objbank_next_state"])
        return out

    with (ThreadPoolExecutor(1) as pool, ExitStack() as stack,
          g.install_pr2i_w24_streaming_eval_accel(model, **opts) as lease):
        state = lease.state
        patched = [m.forward for m in modules]
        assert all(fn != old for fn, old in zip(patched, original))
        _cpu_eager_dispatch(monkeypatch, state)
        ref = run()
        assert ref["objbank_aux"]["dec"]["writer_tok"].shape[:2] == (1, 1)
        monkeypatch.setattr(model.decoder, "forward", close_then_decode)
        out = run()
        assert lease.closed and state.counters["objbank_suffix_calls"] == 2
        _assert_identical_tree(ref, out)
        assert not state._inflight_calls and not state._cleanup_pending
        assert model.mid_corr_block._pre_occ_last is None
        if replacement == "keep_open":
            assert all(m.forward is fn for m, fn in zip(modules, patched))
        else:
            assert [m.forward for m in modules] == original
    assert [m.forward for m in modules] == original and model._call_impl == original_call
    assert "forward" not in vars(model.stem) and "forward" not in vars(model)


@pytest.mark.parametrize("direct", [True, False], ids=["forward", "module"])
@torch.inference_mode()
def test_native_close_cleans_diagnostics_on_failure(upstream, direct):
    model = tiny(upstream[1])

    def fail(*args):
        lease.close()
        assert model.mid_corr_block._pre_occ_last is not None
        raise RuntimeError("decoder failed")

    with (g.install_pr2i_w24_streaming_eval_accel(model) as lease,
          model.decoder.register_forward_pre_hook(fail),
          pytest.raises(RuntimeError, match="decoder failed")):
        run = model.forward if direct else model
        run(torch.randn(1, 4, 3, 64, 64), torch.rand(1, 1, 64, 64), return_occ_diag=True)
    assert model.mid_corr_block._pre_occ_last is None


def test_reset_error_leaves_no_forward_patches(upstream, monkeypatch):
    _, models = upstream
    model = tiny(models)
    lease = g.install_pr2i_w24_streaming_eval_accel(model)

    def fail():
        assert all("forward" not in vars(m) for m in model.modules())
        raise RuntimeError("sync failed")

    monkeypatch.setattr(lease.state, "_reset_graphs", fail)
    with pytest.raises(RuntimeError, match="sync failed"):
        lease.close()
    assert lease.closed
    lease.close()


def test_failed_install_restores_earlier_patches(upstream, monkeypatch):
    _, models = upstream
    model = tiny(models)
    original = g._RGBWindows.patch_block

    def fail(self, block):
        original(self, block)
        raise ArithmeticError

    monkeypatch.setattr(g._RGBWindows, "patch_block", fail)
    with pytest.raises(ArithmeticError):
        g.install_pr2i_w24_streaming_eval_accel(model)
    assert all("forward" not in vars(m) for m in model.modules())


def test_compiled_stem_and_training_delegate(upstream):
    _, models = upstream
    model = tiny(models)
    x = torch.randn(1, 3, 3, 64, 64)
    pm = torch.ones(1, 1, 64, 64)
    with torch.no_grad():
        ref = model.stem(x, pm)
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        compiled = torch.compile(model.stem, backend="eager", fullgraph=True)
        with torch.no_grad():
            for a, b in zip(ref, compiled(x, pm), strict=True):
                assert torch.equal(a, b)
        model.train()
        sum(y.sum() for y in model.stem(x.requires_grad_(), pm)).backward()
        assert torch.isfinite(x.grad).all()
        assert lease.stats()["retained_views"] == 0


def test_compiled_full_model_fullgraph(upstream):
    _, models = upstream
    model = tiny(models).eval()
    x = torch.randn(1, 2, 3, 64, 64)
    pm = torch.ones(1, 1, 64, 64)
    with torch.no_grad():
        ref = model(x, pm)
    with g.install_pr2i_w24_streaming_eval_accel(model):
        torch._dynamo.reset()
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        with torch.no_grad():
            got = compiled(x, pm)
        assert set(got) == set(ref)
        for k in ("mask_logits", "occ_logits"):
            assert torch.equal(got[k], ref[k])


def test_reorder_and_collision_do_not_alias(upstream):
    _, models = upstream
    model = tiny(models)
    x = torch.randn(1, 24, 3, 64, 64)
    pm = torch.rand(1, 1, 64, 64)
    # Directly exercise the content matcher on CPU, independent of the
    # accelerator's device guard. Only the sampled pixels will be identical.
    with torch.inference_mode():
        state = g._RGBWindows(model)
        a = state._encode(x, pm, {})
        a[0].fill_(float("nan"))
        a[1].zero_()
        for frames in (x.flip(1), x):
            for ref, value in zip(model.stem(frames, pm), state._encode(frames, pm, {}), strict=True):
                assert torch.equal(ref, value)
        assert state.reused_frames == 48
        x[:, 2, :, 1:, 1:] *= -1
        for ref, value in zip(model.stem(x, pm), state._encode(x, pm, {}), strict=True):
            assert torch.equal(ref, value)
        assert state.reused_frames == 48 and state.encoded_frames == 48
        for _ in range(5):
            state._encode(torch.randn_like(x), pm, {})
        assert len(state.views) == 4


@pytest.fixture(scope="module")
def soup(upstream):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3)):
        pytest.skip("Requires one visible SM103 GPU")
    ev, model, meta = g._load()
    assert meta["which"] == "ema" and meta["ckpt_sha256"] == g._SOUP
    return ev, model


def _video(ev, batch, length):
    from pycocotools import mask

    clip, paths = g._clip_paths()
    paths = tuple(paths[:length])
    hw = clip["height"], clip["width"]
    objects = []
    for track in clip["tracks"][:batch]:
        rle = dict(size=list(hw), counts=track["masks"][track["frames"].index(0)])
        objects.append(ev.ObjectInferencePrompt(int(track["id"]), 0, mask.decode(rle).astype(bool)))
    return ev.VideoInferenceInput(
        dataset=clip["dataset"], video_id=clip["video"], recording_key=clip["video"],
        frame_paths=paths, frame_stems=tuple(p.stem for p in paths), orig_hw=hw,
        eval_frame_indices=tuple(range(length)), fps=clip["fps"], objects=tuple(objects),
        allow_multi_object_merge=True)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mode", ["strict", "chunk4"])
def test_real_infer_video(soup, batch, mode):
    """Exercise the real group scheduler through startup, W24 reuse and the tail."""
    import numpy as np

    ev, model = soup
    length = 26 if mode == "strict" else 30
    suffixes = [1] * 25 if mode == "strict" else [3, 4, 4, 4, 4, 4, 4, 2]
    video = _video(ev, batch, length)
    cfg = ev.SlidingWindowConfig(window_size=24, img_size=768, rgb_norm="minus1_1")

    def run():
        calls = []

        def observe(mod, args, kwargs, out):
            assert "cached_rgb_stem" in kwargs and args[0].size(0) == batch
            calls.append((kwargs["query_only_last_n"], {k: v.cpu() for k, v in out.items()}))

        with model.register_forward_hook(observe, with_kwargs=True):
            result = ev.infer_video(
                video, lambda: ev.SlidingWindowStreamingAdapter(model, cfg, device="cuda"),
                mode=mode, img_size=cfg.img_size, max_batch_objs=batch,
                use_device_frame_ring=True, use_rgb_stem_cache=True)
        assert [n for n, _ in calls] == suffixes
        assert result.n_forwards == len(calls) * batch
        return result, calls

    ref, bare = run()
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        result, fast = run()
        stats = lease.stats()
        print(mode, batch, stats)
        assert stats["graph_hits"] > 0 and stats["replays"] + stats["prefix_skips"] == len(suffixes)
        assert stats["prefix_skips"] == stats["eager_fallback_calls"] == (22 if mode == "strict" else 5)
        assert stats["g26_qkv"] == 4 * len(suffixes)
        assert stats["retained_graphs"] == min(stats["captures"], g._GRAPH_CAP)
    assert ref.frame_meta == result.frame_meta
    for (_, expected), (_, actual) in zip(bare, fast, strict=True):
        assert actual.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for field in ("indep_masks_packed", "merged_masks_packed"):
        a, b = getattr(ref, field), getattr(result, field)
        assert a.keys() == b.keys() and len(a) == batch
        for oid in a:
            assert a[oid].keys() == b[oid].keys() == set(range(1, length))
            for i in a[oid]:
                np.testing.assert_array_equal(a[oid][i], b[oid][i])


@pytest.mark.parametrize("guard", ["stock", "block_causal", "mixer_causal", "frozen_teacher", "asym_kv_min_hw"])
def test_soup_config_guards(soup, monkeypatch, guard):
    ev, model = soup
    attention = [b for b in model.blocks if b.kind == "A"]
    assert all(b.mixer.use_fp8_sdpa and not getattr(b.mixer, "_frozen_teacher_fp8_eval", False)
               for b in attention)
    state = g._RGBWindows(model)
    assert state.eligible()
    if guard == "block_causal":
        for block in attention:
            monkeypatch.setattr(block, "causal_temporal", True)
    elif guard == "mixer_causal":
        monkeypatch.setattr(model.blocks[0].mixer, "causal_temporal", True)
    elif guard == "frozen_teacher":
        device = next(model.parameters()).device
        signature = state._signature(device)
        monkeypatch.setattr(attention[-1].mixer, "_frozen_teacher_fp8_eval", True, raising=False)
        assert not state.eligible()
        assert state._signature(device) != signature
    elif guard == "asym_kv_min_hw":
        for block in attention:
            monkeypatch.setattr(block.mixer, guard, 64)
    # A short causal clip bounds PR-2K's explicit quadratic attention masks.
    window = 4 if "causal" in guard else 24
    ad, run = g._window(ev, model, window, 768, 3, False, attached=True)
    ref = run()
    ad, run = g._window(ev, model, window, 768, 3, False, attached=True)
    with g.install_pr2i_w24_streaming_eval_accel(ad) as lease:
        eligible = guard in ("stock", "asym_kv_min_hw")
        assert lease.state.eligible() is eligible
        assert all(v["max_abs"] == 0.0 for v in g._parity(ref, run()).values())
        stats = lease.stats()
        assert stats["mode"] == "bf16_exact"
        assert stats.get("replays", 0) == int(eligible)
        assert stats.get("g26_qkv", 0) == (4 if guard == "stock" else 0)


def test_batched_missing_s2_and_full_suffix(soup):
    _, model = soup
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand((2, 24, 3, 768, 768), device="cuda")
        pm = torch.rand((2, 1, 768, 768), device="cuda")
        cached = model.encode_rgb_stem_2d(x, include_f2=False)
        assert "f2_rgb" not in cached

        def run(n):
            return model(x, pm, cached_rgb_stem=cached, query_only_last_n=n)

        suffixes = range(1, x.size(1) + 1)
        refs = [run(n) for n in suffixes]
        with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
            for n, ref in zip(suffixes, refs, strict=True):
                out = run(n)
                assert ref["mask_logits"].shape[:2] == (2, n)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)
            assert lease.stats()["g26_qkv"] == 4 * len(refs)
            assert lease.stats()["retained_graphs"] == g._GRAPH_CAP
            assert lease.stats()["captures"] == g._GRAPH_CAP
            assert lease.stats()["graph_cap_hits"] == lease.stats()["eager_fallback_calls"] == len(refs) - g._GRAPH_CAP
            assert "f2_rgb" not in cached


@pytest.mark.parametrize("policy", [False, "auto"])
def test_eager_stream_change_before_capture(soup, policy):
    _, model = soup
    with g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=policy) as lease, \
            torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = lease.state
        x = torch.rand(1, 24, 3, 768, 768, device="cuda")
        mask = torch.rand(1, 1, 768, 768, device="cuda")
        model(x[:, :4], mask, query_only_last_n=1)
        filters = state.eager_filters[768]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            model(x[:, :4], mask, query_only_last_n=1)
        torch.cuda.current_stream().wait_stream(stream)
        assert state.eager_filters[768] is not filters
        assert state.capture_stream is state.graph_signature is None
        assert lease.stats()["graph_invalidations"] == 0
        assert lease.stats()["prefix_skips"] == (2 if policy == "auto" else 0)
        for _ in range(2):
            model(x, mask, query_only_last_n=1)
        stats = lease.stats()
        assert stats["graph_invalidations"] == 0
        assert stats["captures"] == stats["graph_hits"] == int(policy == "auto")
        assert stats["eager_fallback_calls"] == (2 if policy == "auto" else 4)


def test_graph_cap_never_evicts_or_recaptures(soup):
    _, model = soup
    assert g._GRAPH_CAP == 4
    with g.install_pr2i_w24_streaming_eval_accel(model, max_graphs=2, allow_cuda_graphs=True) as lease, \
            torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand(1, 4, 3, 768, 768, device="cuda")
        pm = torch.rand(1, 1, 768, 768, device="cuda")
        refs = {}
        for n in (1, 2, 1, 3, 1, 3, 2, 3):
            out = model(x, pm, query_only_last_n=n)
            if n in refs:
                torch.testing.assert_close(out, refs[n], rtol=0, atol=0)
            else:
                refs[n] = {k: v.clone() for k, v in out.items()}
            if len(refs) == 2:
                plans = list(lease.state.graphs.values())
                storage = lease.stats()["peak_graph_vram_gib"]
            if len(refs) == 3:
                assert list(lease.state.graphs.values()) == plans
                assert lease.stats()["peak_graph_vram_gib"] == storage > 0
        stats = lease.stats()
        assert stats["captures"] == 2 and stats["graph_hits"] == 3
        assert stats["graph_cap_hits"] == stats["eager_fallback_calls"] == 3
        assert stats["g26_qkv"] == 32 and [k[0].n for k in lease.state.graphs] == [1, 2]


def test_measured_pool_budget_stops_new_captures_but_keeps_hits(soup):
    _, model = soup
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand(1, 4, 3, 768, 768, device="cuda")
        pm = torch.rand(1, 1, 768, 768, device="cuda")
        refs = [model(x, pm, query_only_last_n=n) for n in (1, 2)]

        # 1. Hard overshoot guard: budget=0.05 GiB fits the raw input tensors,
        # but the measured pool exceeds budget -> capture resets cleanly, latches
        # vram_cap_tripped, and falls back eagerly with bitwise-exact outputs.
        tiny_budget = 0.05
        assert x.nbytes + pm.nbytes < tiny_budget * 2**30
        with g.install_pr2i_w24_streaming_eval_accel(
                model, allow_cuda_graphs=True, max_graph_vram_gib=tiny_budget) as lease:
            for n in (1, 2, 2, 1):
                torch.testing.assert_close(model(x, pm, query_only_last_n=n), refs[n-1], rtol=0, atol=0)
                assert len(lease.state.graphs) == 0
            stats = lease.stats()
            assert lease.state is not None and lease.state.vram_cap_tripped is True
            assert stats["current_graph_vram_gib"] == 0.0 and stats["captures"] == 0
            assert stats["graph_cap_hits"] == 1 and stats["eager_fallback_calls"] == 4

        # 2. Tight budget fitting exactly 1 graph: n=1 stays retained and hits on
        # replay, while n=2 is stopped before capture by the VRAM projection.
        with g.install_pr2i_w24_streaming_eval_accel(
                model, allow_cuda_graphs=True, max_graphs=1, max_graph_vram_gib=32.0) as probe:
            model(x, pm, query_only_last_n=1)
            one_graph_gib = probe.stats()["current_graph_vram_gib"]
        tight_budget = one_graph_gib + 0.005
        with g.install_pr2i_w24_streaming_eval_accel(
                model, allow_cuda_graphs=True, max_graph_vram_gib=tight_budget) as lease:
            for n in (1, 2, 2, 1):
                torch.testing.assert_close(model(x, pm, query_only_last_n=n), refs[n-1], rtol=0, atol=0)
                assert len(lease.state.graphs) == 1
            stats = lease.stats()
            assert 0.0 < stats["current_graph_vram_gib"] <= tight_budget
            assert stats["captures"] == stats["graph_hits"] == 1
            assert stats["graph_cap_hits"] == stats["eager_fallback_calls"] == 2


@pytest.mark.parametrize("mode", g._MODES)
def test_eager_routes_without_a_graph_pool(soup, mode, monkeypatch):
    ev, model = soup
    ad, run = g._window(ev, model, 24, 1024, 1, True, attached=True, davis=True)
    bare = run()
    ad, run = g._window(ev, model, 24, 1024, 1, True, attached=True, davis=True)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: pytest.fail("created a graph pool"))
    with g.install_pr2i_w24_streaming_eval_accel(ad, mode=mode, allow_cuda_graphs=False) as lease:
        actual = run()
        g._parity(bare, actual, mode)
        stats = lease.stats()
        assert stats["captures"] == stats["replays"] == stats["graph_cap_hits"] == 0
        assert stats["eager_fallback_calls"] == 4 and stats["g26_qkv"] == 16
        assert stats.get("exact_fft72", 0) == (8 if mode == "bf16_exact" else 0)
        assert stats.get("fp8_sdpa", 0) == (16 if mode == "fp8_fast" else 0)
        for key in ("g29_fft", "g28c_fft"):
            assert stats.get(key, 0) == (0 if mode == "bf16_exact" else 8)
    assert all("_run_sdpa" not in vars(b.mixer) and "_run_norm1_qkv_pending" not in vars(b)
               for b in model.blocks)


@pytest.mark.parametrize("batch,length", [(1, 3), (1, 24), (2, 7)])
def test_exact_eager_fft_matches_native_and_reduces_peak(soup, batch, length):
    from second_opt.vos import hyena_nd

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.randn(batch, 2048, length, 72, 72, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 256, 143, 143, device="cuda")
        skip = torch.randn(2048, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        ref = hyena_nd._hyena640_fftconv2d_fwd_op(x, k, skip, 71, 71)
        native = torch.cuda.max_memory_allocated() - start
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        out = g._exact_fft72(hyena_nd, x, k, skip, 71, 71)
        assert torch.cuda.max_memory_allocated() - start < native
        assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


@torch.inference_mode()
def test_exact_stem_preserves_native_batches(soup):
    _, model = soup
    gen = torch.Generator(device="cuda").manual_seed(72)
    frames = torch.randn(6, 1, 3, 768, 768, device="cuda", generator=gen)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        native = model.encode_rgb_stem_2d
        for include_f2 in (False, True):
            ref = native(frames, include_f2=include_f2)
            with g.install_pr2i_w24_streaming_eval_accel(model):
                assert "encode_rgb_stem_2d" not in vars(model)
                out = model.encode_rgb_stem_2d(frames, include_f2=include_f2)
                torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_small_stem_misses(soup):
    _, model = soup
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand((1, 24, 3, 768, 768), device="cuda")
        mask = torch.rand((1, 1, 768, 768), device="cuda")
        with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
            model.stem(x, mask)
            for n in (1, 2, 3, 4, 5, 7, 23):
                x[:, -n:].uniform_()
                expected = type(model.stem).forward(model.stem, x, mask)
                before = lease.stats()["reused"]
                torch.testing.assert_close(model.stem(x, mask), expected, rtol=0, atol=0)
                assert lease.stats()["reused"] - before == 24 - n


def test_real_soup_gpu1(soup, request):
    from torch._dynamo.utils import counters, graph_break_reasons
    from second_opt.vos import hyena_nd

    ev, model = soup
    g29 = g._providers().g29
    original = (hyena_nd.nvsubq_eval_fftconv2d_btchw, hyena_nd._hyena640_fftconv2d_fwd_op)
    for attached in (True, False):
        ad, run = g._window(ev, model, 24, 1024, 8, False, attached=attached, davis=True)
        bare = run()
        ad, run = g._window(ev, model, 24, 1024, 8, False, attached=attached, davis=True)
        existing = set(g29._EVAL_KF_TC_SIDE)
        with g.install_pr2i_w24_streaming_eval_accel(ad, mode="fp8_fast") as fast:
            first = run()
            # With video caches, revisiting this window drops f2_rgb from
            # the payload. Supplying it again must reuse the original plan.
            first_plan, = fast.state.graphs.values()
            private = set(g29._EVAL_KF_TC_SIDE) - existing
            assert len(private) == 4
            spectra = [weakref.ref(g29._EVAL_KF_TC_SIDE[k][j]) for k in private for j in (4, 5)]
            preserved = tuple(x.clone() for x in first)
            other = run(other=True)
            assert not torch.equal(other[0], first[0])
            run(1)
            assert all(torch.equal(a, b) for a, b in zip(preserved, run(), strict=True))
            assert all(torch.equal(a, b) for a, b in zip(preserved, first, strict=True))
            diff = g._parity(bare, first, "fp8_fast")
            assert diff["mask_logits"]["union"] > 0 and not diff["mask_logits"]["exact"]
            assert fast.stats()["fp8_sdpa"] == fast.stats()["g29_fft"] == fast.stats()["g26_qkv"] == 16
            assert fast.stats()["captures"] == 1
            assert list(fast.state.graphs.values()) == [first_plan]
            del first_plan
            assert original == (hyena_nd.nvsubq_eval_fftconv2d_btchw, hyena_nd._hyena640_fftconv2d_fwd_op)
        assert fast.stats()["retained_graphs"] == 0
        assert not private.intersection(g29._EVAL_KF_TC_SIDE)
        assert all(ref() is None for ref in spectra)
        assert all("_run_sdpa" not in vars(block.mixer) and "_run_norm1_qkv_pending" not in vars(block)
                   for block in model.blocks)
        assert all(m["exact"] for m in g._parity(bare, run()).values())

    # Capture and replay must both publish the hook's pre_occ_logits,
    # including when the input changes without a storage or geometry change.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand((1, 24, 3, 768, 768), device="cuda")
        pm = torch.zeros(1, 1, 768, 768, device="cuda")
        pm[:, :, 100:400, 100:400] = 1
        refs = [model(x, mask, query_only_last_n=8) for mask in (pm, pm.flip(-1))]
        with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
            for ref in refs:
                model.mid_corr_block._pre_occ_last = torch.full((1,), float("nan"), device="cuda")
                result = model(x, pm, query_only_last_n=8)
                assert result.keys() == ref.keys() and "pre_occ_logits" in result
                assert model.mid_corr_block._pre_occ_last is None
                assert all(torch.equal(ref[k], result[k]) for k in result)
                pm.copy_(pm.flip(-1))
            assert lease.stats()["captures"] == 1
            model(x, pm, query_only_last_n=12)
            assert lease.stats()["captures"] == 2
            model.blocks[0].mixer.wq.weight.add_(0)
            model(x, pm, query_only_last_n=8)
            assert lease.stats()["captures"] == 2 and lease.stats()["retained_graphs"] == 0
            assert lease.stats()["graph_invalidations"] == lease.stats()["eager_fallback_calls"] == 1

    ad, run = g._window(ev, model, 24, 768, 8, False)
    expected = [run(), run(1), run(other=True)]
    counters.clear()
    graph_break_reasons.clear()
    with g.install_pr2i_w24_streaming_eval_accel(model, adapter=ad) as lease:
        for ref, out in zip(expected, (run(), run(1), run(other=True)), strict=True):
            assert all(v["exact"] for v in g._parity(ref, out).values())
        assert lease.stats()["reused"] == 32 and lease.stats()["layout_calls"] > 0
        assert lease.stats()["mode"] == "bf16_exact"
        assert lease.stats()["visibility_calls"] > 0 and lease.stats()["g26_qkv"] == 12
        assert lease.stats()["captures"] == 1 and lease.stats()["replays"] == 3
        head = model.mid_corr_block.vis_pre_head
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = torch.randn(1, 24, 4, 4, 2048, device="cuda")
            mask = torch.rand(1, 1, 64, 64, device="cuda")
            for frame, value in ((7, float("nan")), (16, float("inf")),
                                 (22, torch.finfo(torch.float32).max), (0, float("-inf"))):
                features[:, frame, 2, 2, 5] = value
                expected_vis = type(head).forward(head, features, mask)
                assert expected_vis[:, frame].isnan().all()
                torch.testing.assert_close(head(features, mask), expected_vis, equal_nan=True, atol=0, rtol=0)
        # Neither the quick sample nor a tensor version alone proves identity.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.randn(1, 24, 3, 768, 768, device="cuda")
            pm = torch.rand(1, 1, 768, 768, device="cuda")
            model.stem(x, pm)
            x[:, 3, :, 5:10, 5:10] = 0
            model.stem(x, pm)
            assert lease.stats()["reused"] == 32
            model.stem(x, pm)
            assert lease.stats()["reused"] == 56
            weight = model.stem.s2_in.conv.weight.data
            saved = weight.clone()
            request.addfinalizer(lambda: weight.copy_(saved))
            weight.zero_()
            changed = model.stem(x, pm)
            assert lease.stats()["reused"] == 56
    assert lease.stats()["retained_views"] == 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for a, b in zip(changed, model.stem(x, pm), strict=True):
            assert torch.equal(a, b)
    assert not graph_break_reasons and not sum(counters["graph_break"].values())


def test_g63a_v5_1_defaults_and_validation(upstream):
    _, models = upstream
    assert g._VERSION == "v5"
    assert g._REVISION == "v5.3"
    import inspect
    sig = inspect.signature(g.install_pr2i_w24_streaming_eval_accel)
    assert sig.parameters["max_graphs"].default == 4
    assert sig.parameters["max_graph_vram_gib"].default is g._AUTO_VRAM
    assert sig.parameters["max_graph_batch"].default == 2

    model = tiny(models)
    for bad in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="max_graph_batch"):
            g.install_pr2i_w24_streaming_eval_accel(model, max_graph_batch=bad)
    with g.install_pr2i_w24_streaming_eval_accel(model, max_graph_batch=2) as lease:
        stats = lease.stats()
        for key in ("max_graph_batch", "current_graph_vram_gib", "peak_graph_vram_gib",
                    "batch_cap_skips", "graph_oom_fallbacks", "graph_pressure_evictions"):
            assert key in stats
        assert stats["max_graph_batch"] == 2
        with pytest.raises(ValueError, match="conflicting graph policy"):
            g.install_pr2i_w24_streaming_eval_accel(model, max_graph_batch=1)


def test_g63a_v5_1_batch_cap_and_projection(upstream):
    _, models = upstream
    model = tiny(models)
    state = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=32.0, max_graph_batch=2, window=24)

    def _inp(b, t=24, nbytes_elems=1024):
        return dict(rgb=torch.empty((b, t, 1, 1, nbytes_elems), dtype=torch.float32))

    # B > max_graph_batch skips capture and increments batch_cap_skips.
    assert state._can_capture(_inp(3)) is False
    assert state.counters["batch_cap_skips"] == 1
    assert state._can_capture(_inp(2)) is True

    # Shared-pool projection: once a B=1 graph occupies 22 GiB, a second B=1 graph
    # reuses the shared pool (+1.25 * in_bytes) and fits under 32 GiB, whereas
    # bumping to B=2 projects 2x pool growth (44 GiB > 32 GiB) and blocks cleanly.
    state.graphs["k1"] = object()
    state.max_captured_batch = 1
    state.graph_bytes = int(22.0 * 2**30)
    assert state._can_capture(_inp(1)) is True
    assert state._can_capture(_inp(2)) is False
    assert state.counters["graph_cap_hits"] == 1

    # max_graph_batch == 0 disables capture cleanly.
    state0 = g._RGBWindows(model, max_graph_batch=0, window=24)
    assert state0._can_capture(_inp(1)) is False
    assert state0.counters["batch_cap_skips"] == 1


def test_g63a_v5_1_overshoot_oom_and_pressure_recovery(upstream, monkeypatch):
    _, models = upstream
    model = tiny(models)
    state = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=1.0, max_graph_batch=2, window=24)
    state.refs = 1
    dummy_in = dict(rgb=torch.zeros((1, 24, 3, 4, 4)), prompt=torch.zeros((1, 1, 4, 4)))

    # Stub CUDA helpers so we can test post-capture overshoot and OOM deterministically on CPU.
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: ("pool", 1))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    alloc_vals = iter([0, int(0.5 * 2**30)])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: next(alloc_vals))
    monkeypatch.setattr(
        torch.cuda, "memory_snapshot",
        lambda mempool_id=None, include_traces=False: [dict(total_size=int(2.0 * 2**30), allocated_size=int(0.2 * 2**30))],
    )

    class _FakeReplay:
        def __init__(self, st, inputs, n, attached):
            self.calls = {}

    monkeypatch.setattr(g, "_Replay", _FakeReplay)
    model.mid_corr_block._pre_occ_last = torch.zeros(1)
    # 1. Post-capture overshoot: 2.0 GiB > 1.0 GiB records peak, resets graphs, clears _pre_occ_last, returns None.
    assert state._capture(dummy_in, 4, True, "sig") is None
    assert state.vram_cap_tripped is True
    assert state.counters["graph_cap_hits"] == 1
    assert state.graph_bytes == 0 and len(state.graphs) == 0
    assert state.peak_graph_bytes >= int(2.0 * 2**30)
    assert model.mid_corr_block._pre_occ_last is None

    # 2. _capture() OOM recovery: failed _Replay object MUST be dead before torch.cuda.empty_cache().
    state2 = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=32.0, max_graph_batch=2, window=24)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    replay_ref = [None]
    alive_at_empty = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: alive_at_empty.append(replay_ref[0]() is not None if replay_ref[0] else False))

    class _OomReplay:
        def __init__(self, *args, **kwargs):
            replay_ref[0] = weakref.ref(self)
            state2.capturing = True
            raise torch.cuda.OutOfMemoryError("synthetic capture OOM")

    monkeypatch.setattr(g, "_Replay", _OomReplay)
    assert state2._capture(dummy_in, 4, True, "sig") is None
    assert state2.capturing is False and state2.vram_cap_tripped is True
    assert state2.counters["graph_oom_fallbacks"] == 1 and len(state2.graphs) == 0
    assert alive_at_empty == [False], f"failed _Replay still alive at empty_cache: {alive_at_empty}"

    # 3. _eager() reactive OOM recovery: failed activation MUST be dead before empty_cache() and retry.
    state3 = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=32.0, max_graph_batch=2, window=24)
    state3.graphs["g1"] = object()
    state3.views.append(object())
    state3.eager_signature = "sig-eager"
    attempts = [0]
    act_ref = [None]
    act_alive_at_retry = []
    act_alive_at_empty = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: act_alive_at_empty.append(act_ref[0]() is not None if act_ref[0] else False))
    from contextlib import nullcontext
    monkeypatch.setattr(g, "_engines", lambda *a, **kw: nullcontext())
    orig_fwd = type(model).forward

    class _Sentinel:
        pass

    def _flaky_fwd(mod, frames, prompt, **kw):
        attempts[0] += 1
        if attempts[0] == 1:
            local_act = _Sentinel()
            act_ref[0] = weakref.ref(local_act)
            raise torch.cuda.OutOfMemoryError("synthetic eager OOM")
        act_alive_at_retry.append(act_ref[0]() is not None)
        return {"ok": frames.shape[0]}

    monkeypatch.setattr(type(model), "forward", _flaky_fwd)
    res = state3._eager(torch.zeros((1, 24, 3, 64, 64)), torch.zeros((1, 1, 64, 64)), {})
    assert res == {"ok": 1} and attempts[0] == 2
    assert state3.counters["graph_oom_fallbacks"] == 1
    assert state3.vram_cap_tripped is True and state3.eager_signature == "sig-eager"
    assert len(state3.graphs) == 0 and len(state3.views) == 0
    assert act_alive_at_empty == [False] and act_alive_at_retry == [False]

    # 4. _eager() proactive high-batch pressure check using eager_avail = free_b + default_idle vs scaled need_b.
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(type(model), "forward", lambda mod, frames, prompt, **kw: {"ok": frames.shape[0]})
    state4 = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=48.0, max_graph_batch=2, window=24)
    state4.graphs["g1"] = object()
    state4.graph_pool = ("pool", 2)
    state4.eager_signature = "sig-pressure"
    # Simulate B=2 graph pool (45G total, 43G idle) + default allocator (20G free + 175G default_idle => eager_avail=195G).
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (int(20 * 2**30), int(256 * 2**30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: int(236 * 2**30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: int(18 * 2**30))
    monkeypatch.setattr(
        torch.cuda, "memory_snapshot",
        lambda mempool_id=None, include_traces=False: [dict(total_size=int(45 * 2**30), allocated_size=int(2 * 2**30))],
    )

    class _FakeCudaTensor:
        is_cuda = True
        device = "cuda:0"
        def __init__(self, b, t=24, sz=1024):
            self.shape = (b, t, 3, sz, sz)
        def size(self, dim):
            return self.shape[dim]

    # B=4 needs 112 GiB <= 195 GiB eager_avail -> keeps B<=2 graphs alive!
    assert state4._eager(_FakeCudaTensor(4), None, {}) == {"ok": 4}
    assert state4.counters["graph_pressure_evictions"] == 0 and len(state4.graphs) == 1
    # B=8 needs 224 GiB > 195 GiB eager_avail -> proactively evicts graphs BEFORE B=8 Window 1!
    assert state4._eager(_FakeCudaTensor(8), None, {}) == {"ok": 8}
    assert state4.counters["graph_pressure_evictions"] == 1
    assert state4.vram_cap_tripped is True and state4.eager_signature == "sig-pressure"
    assert len(state4.graphs) == 0

    # 5. Unattached failed capture drops inputs["s2"]/["s4"] before _eager(), and replay OOM does not commit counters.
    monkeypatch.setattr(type(model), "forward", orig_fwd)
    state5 = g._RGBWindows(model, max_graphs=4, max_graph_vram_gib=48.0, max_graph_batch=2, window=24)
    state5.refs = 1
    state5.patch_model()
    monkeypatch.setattr(g, "_cuda_eval", lambda x: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    monkeypatch.setattr(state5, "eligible", lambda: True)
    monkeypatch.setattr(state5, "_signature", lambda d: "sig5")
    s2_ref = [None]
    s4_ref = [None]
    stem_alive_in_eager = []

    class _TagTensor(torch.Tensor):
        pass

    def _fake_stem(frames, prompt):
        s2 = torch.zeros((1, 1)).as_subclass(_TagTensor)
        s4 = torch.zeros((1, 1)).as_subclass(_TagTensor)
        s2_ref[0], s4_ref[0] = weakref.ref(s2), weakref.ref(s4)
        return s2, s4

    monkeypatch.setattr(model.stem, "forward", _fake_stem)
    monkeypatch.setattr(state5, "_capture", lambda *a, **kw: None)
    def _check_eager(frames, prompt, kw):
        stem_alive_in_eager.append((s2_ref[0]() is not None, s4_ref[0]() is not None))
        return {"eager": True}
    monkeypatch.setattr(state5, "_eager", _check_eager)
    x_in = torch.zeros((1, 24, 3, 768, 768))
    p_in = torch.zeros((1, 1, 768, 768))
    with torch.inference_mode():
        assert model(x_in, p_in, query_only_last_n=4) == {"eager": True}
    assert stem_alive_in_eager == [(False, False)], f"s2/s4 survived into _eager: {stem_alive_in_eager}"

    # Replay OOM must not commit replays/graph_hits/plan.calls and must fall back cleanly to _eager().
    class _OomPlan:
        calls = {"g26_qkv": 4}
        def replay(self, inputs):
            raise torch.cuda.OutOfMemoryError("synthetic replay OOM")

    monkeypatch.setattr(state5, "_capture", lambda *a, **kw: _OomPlan())
    monkeypatch.setattr(state5, "_eager", lambda frames, prompt, kw: {"recovered": True})
    with torch.inference_mode():
        assert model(x_in, p_in, query_only_last_n=4) == {"recovered": True}
    assert state5.counters["replays"] == 0 and state5.counters["graph_hits"] == 0
    assert state5.counters["g26_qkv"] == 0 and state5.counters["graph_oom_fallbacks"] == 1
    assert len(state5.graphs) == 0

    # Unattached mod.stem OOM after a cache hit must drop local `plan` before empty_cache() and _eager().
    hit_key = (g._Call(4, False, False, None), False, tuple((k, t.shape, t.stride(), t.dtype)
                               for k, t in sorted(dict(rgb=x_in, prompt=p_in).items())))
    class _CachedPlan:
        calls = {}
    cached_plan = _CachedPlan()
    plan_ref = weakref.ref(cached_plan)
    state5.graphs[hit_key] = cached_plan
    del cached_plan
    plan_alive_at_empty = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: plan_alive_at_empty.append(plan_ref() is not None))
    monkeypatch.setattr(model.stem, "forward", lambda frames, prompt: (_ for _ in ()).throw(
        torch.cuda.OutOfMemoryError("synthetic stem OOM")))
    monkeypatch.setattr(state5, "_eager", lambda frames, prompt, kw: {"stem_recovered": plan_ref() is None})
    with torch.inference_mode():
        assert model(x_in, p_in, query_only_last_n=4) == {"stem_recovered": True}
    assert plan_alive_at_empty == [False] and len(state5.graphs) == 0
    assert state5.counters["graph_oom_fallbacks"] == 2
    state5.restore()


def test_g63a_v5_1_eligibility_checked_under_lock(upstream, monkeypatch):
    _, models = upstream
    model = tiny(models)
    state = g._RGBWindows(model, window=24)
    state.refs = 1
    from contextlib import nullcontext
    import threading
    monkeypatch.setattr(g, "_cuda_eval", lambda x: True)
    monkeypatch.setattr(torch.cuda, "device", lambda d: nullcontext())
    events = []
    monkeypatch.setattr(type(model), "forward", lambda mod, *a, **kw: (events.append("native"), {"ok": True})[1])
    state.patch_model()
    monkeypatch.setattr(state, "eligible", lambda: (events.append("eligible"), False)[1])

    state.lock.acquire()
    done = threading.Event()
    def _worker():
        with torch.inference_mode():
            model(torch.zeros((1, 24, 3, 768, 768)), torch.zeros((1, 1, 768, 768)), query_only_last_n=4)
        done.set()
    t = threading.Thread(target=_worker)
    t.start()
    assert not done.wait(0.05), "worker bypassed state.lock before eligible()"
    assert events == []
    state.lock.release()
    t.join(timeout=5)
    assert done.is_set() and events == ["eligible", "native"]
    state.restore()


def test_g63a_v5_1_views_capped_for_large_batch(upstream):
    _, models = upstream
    model = tiny(models)
    state = g._RGBWindows(model, window=4)
    # b=2 is retained in self.views, whereas b=3 skips view retention.
    f2 = torch.rand((2, 4, 3, 64, 64))
    p2 = torch.zeros((2, 1, 64, 64))
    with torch.inference_mode():
        state._encode(f2, p2, {})
    assert len(state.views) == 1
    state.clear()
    f3 = torch.rand((3, 4, 3, 64, 64))
    p3 = torch.zeros((3, 1, 64, 64))
    with torch.inference_mode():
        state._encode(f3, p3, {})
    assert len(state.views) == 0


def test_g71c_policy_and_bank_teardown(upstream):
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as ext
    from second_opt.vos import object_bank_v1 as bank

    _, models = upstream
    model = tiny(models, "pos_bank")
    original = bank.update_object_bank_post_chunk
    with g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True) as lease:
        assert bank.update_object_bank_post_chunk is ext.update_object_bank_post_chunk
        assert lease.stats()["enable_triton_objbank"] and lease.stats()["enable_g1_streaming"]
        with pytest.raises(ValueError, match="G71-C"):
            g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True, enable_g1_streaming=False)
    assert bank.update_object_bank_post_chunk is original
    with pytest.raises(TypeError, match="bool"):
        g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=1)


def test_g71c_carry_suppression_cache_key(upstream, monkeypatch):
    """Simulate a graph that freezes the writer decision at capture time."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from second_opt.vos import object_bank_v1 as bank
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    _, models = upstream
    model = tiny(models, "pos_bank")
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def capture(*args):
        write = not bank.is_checkpoint_or_aux_replay_active()
        return SimpleNamespace(calls={}, replay=lambda inputs: write)

    frames = torch.empty(1, 4, 3, 768, 768, device="meta")
    prompt = torch.empty(1, 1, 768, 768, device="meta")
    with g.install_pr2i_w24_streaming_eval_accel(model, window=4, enable_triton_objbank=True) as lease:
        monkeypatch.setattr(lease.state, "eligible", lambda: True)
        monkeypatch.setattr(lease.state, "_signature", lambda device: ())
        monkeypatch.setattr(lease.state, "_capture", capture)

        def run():
            return model(frames, prompt, update_objbank_state=True, cached_rgb_stem={})

        with torch.inference_mode():
            assert run()
            with suppress_carry_staging_guard():
                assert not run()
                assert not run()
            assert run()
        assert lease.stats()["retained_graphs"] == lease.stats()["graph_hits"] == 2


@pytest.mark.parametrize("suppress_first", [False, True])
def test_g71c_soup_bank_graph(soup, monkeypatch, suppress_first):
    """Exercise actual Soup7 with an initialized midpoint branch and changing carry."""
    from second_opt.vos import object_bank_v1 as bank
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    _, model = soup
    mode = "pos_provisional_drm"
    branch = bank.build_mid_object_bank(model.config.d_model, mode=mode, objbank_v11_gates=True)
    # nn.Module moves the plain None attribute into _modules on assignment.
    # Restore both mappings between capture orders on the shared Soup7 model.
    monkeypatch.delitem(vars(model.mid_corr_block), "objbank_mid")
    monkeypatch.setitem(model.mid_corr_block._modules, "objbank_mid", branch.cuda().eval())
    monkeypatch.setattr(model.mid_corr_block, "objbank_mode", mode)
    monkeypatch.setattr(model.config, "objbank_mode", mode)
    monkeypatch.setattr(model.config, "objbank_v11_gates", True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        frames = torch.rand(1, 4, 3, 768, 768, device="cuda")
        pm = torch.zeros(1, 1, 768, 768, device="cuda")
        pm[..., 100:300, 200:400] = 1.
        cache = model.encode_rgb_stem_2d(frames, include_f2=False)
        state = bank.make_empty_object_bank_state(1, mode=mode, device="cuda")
        kw = dict(query_only_last_n=1, update_objbank_state=True, objbank_state=state,
                  cached_rgb_stem=cache, return_occ_diag=True)
        bare = model(frames, pm, **kw)
        with g.install_pr2i_w24_streaming_eval_accel(model, window=4, enable_triton_objbank=True) as lease:
            def suppressed_step():
                with suppress_carry_staging_guard():
                    out = model(frames, pm, **kw)
                return out["objbank_next_state"].global_frame_step.item()

            if suppress_first:
                assert suppressed_step() == 0
            first = model(frames, pm, **kw)
            state.global_frame_step.fill_(50)
            assert suppressed_step() == 50
            second = model(frames, pm, **kw)
            assert suppressed_step() == 50
            stats = lease.stats()
            assert stats["captures"] == stats["retained_graphs"] == 2
            assert stats["graph_hits"] == 2 + suppress_first
            assert stats["g1_streaming"] == 4 + suppress_first
            assert first["objbank_next_state"].global_frame_step.item() == 1
            assert second["objbank_next_state"].global_frame_step.item() == 51
            for key in ("mask_logits", "occ_logits", "pred_iou", "base_occ_logit", "in_anchor_dust"):
                torch.testing.assert_close(first[key], bare[key], rtol=0, atol=0)
            for key, value in vars(bare["objbank_next_state"]).items():
                current = getattr(first["objbank_next_state"], key)
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(current, value, rtol=0, atol=0,
                                               msg=lambda diff: f"{key} {diff}")
                else:
                    assert current == value


def test_g71c_soup_g1_w24(soup):
    """Paired wall measurements on the actual strict DAVIS streaming path."""
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as ext

    ev, model = soup
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        frames = g._davis(1024)[0][:24].cuda().unsqueeze(0).float() / 127.5 - 1.
        prompt = g._davis(1024)[1][0].cuda().unsqueeze(0)
        cache = model.encode_rgb_stem_2d(frames, include_f2=False)
        kw = dict(cached_rgb_stem=cache, query_only_last_n=1, return_occ_diag=True)
        ref = model(frames, prompt, **kw)
        with ext.install_g71c_g1_streaming(model):
            out = model(frames, prompt, **kw)
            assert "in_anchor_dust" in out and "base_occ_logit" in out
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            print("W24 G1 exact including diagnostics", sorted(out))
    del cache, kw, frames, ref, out
    times = {key: [] for key in ("bare", "off", "on")}
    # Exercise the same ten previously unseen query frames in each arm.
    for arm in ("bare", "off", "on", "on", "off", "bare"):
        ad, run = g._window(ev, model, 24, 1024, 1, False, steps=11, attached=True, davis=True)
        if arm == "bare":
            outputs, row = g._measure(run, 3, 8)
            if not times[arm]:
                reference = outputs
        else:
            with g.install_pr2i_w24_streaming_eval_accel(ad, enable_g1_streaming=arm == "on") as lease:
                outputs, row = g._measure(run, 3, 8)
                assert lease.stats()["replays"] == 11
                assert lease.stats().get("g1_streaming", 0) == (11 if arm == "on" else 0)
        for expected, actual in zip(reference, outputs, strict=True):
            g._parity(expected, actual)
        times[arm].extend(row["step_ms"])
    ms = {k: statistics.median(v) for k, v in times.items()}
    print("W24 1024 DAVIS strict exact, median ms", ms,
          "G1 speedup", ms["off"] / ms["on"], "total", ms["bare"] / ms["on"])


def _simulate_stem(ev, n, capacity, window=24):
    class Cache(g._BeladyStem, ev._VideoRGBStemCache):
        pass

    uses = g._spread_uses(ev._evenly_spread_indices, n, [0], window, 1)
    new = Cache(uses=uses, capacity=capacity, pinned_indices=[0])
    lru = ev._VideoRGBStemCache(capacity=capacity, pinned_indices=[0])
    data = torch.randn(n, 11, generator=torch.Generator().manual_seed(72))
    retained = []

    def storage(cache):
        # Deduplicate allocations, counting even dead rows retained by a slice.
        return sum({x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
                    for row in cache._entries["a"].values() for x in row}.values())

    def read(cache, ids):
        cache.clear_step_f2()
        missing = [i for i in ids if not cache.has_frame("a", i)]
        # No encode may consume a future image, even if its index is scheduled.
        assert max(missing) <= now
        encoded = [x.contiguous() for x in data[missing].split((3, 4, 4), 1)]
        for row, i in enumerate(missing):
            cache.put_triplet("a", i, *(x[row] for x in encoded), protected=set(ids))
        return torch.stack([torch.cat(cache.get_triplet("a", i)) for i in ids])

    for now in range(1, n):
        hist = ev._evenly_spread_indices(now - 1, window - 2, spread_v2=True)
        ids = [0, *(i + 1 for i in hist), now]
        expected = read(lru, ids)
        actual = read(new, ids)
        assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))
        assert torch.equal(actual, data[ids])
        assert max(new._entries["a"]) == now and len(new._entries["a"]) <= capacity
        if now >= capacity * 2 and now % 20 == 0:
            assert storage(new) == capacity * data[0].nbytes
            retained.append((storage(lru), storage(new)))
    return lru.misses, new.misses, retained


@pytest.mark.parametrize("capacity", [64, 128])
def test_spread_v2_misses_and_storage(upstream, capacity):
    ev, _ = upstream
    totals = [_simulate_stem(ev, n, capacity) for n in (200, 400, 600, 800, 1000)]
    old = sum(x for x, _, _ in totals)
    new = sum(y for _, y, _ in totals)
    retained = [pair for _, _, samples in totals for pair in samples]
    before, after = map(sum, zip(*retained))
    print("spread-v2 W24", capacity, [(x, y) for x, y, _ in totals], "miss saving", 1-new/old,
          "retained bytes/sample", before/len(retained), after/len(retained), "saving", 1-after/before)
    # At 1000 frames both capacities reach the audit target. Shorter clips
    # can exceed it, so enforce a floor on aggregate savings.
    assert 1-new/old >= .30
    last_old, last_new, _ = totals[-1]
    assert .30 <= 1 - last_new / last_old <= .45
    assert 1-after/before >= .49


@pytest.mark.parametrize("side", [64, 72])
@torch.inference_mode()
def test_spatial_hyena_across_lengths(soup, side):
    _, model = soup
    mx = model.blocks[0].mixer
    size = 16 * side
    from second_opt.vos import hyena_nd

    original = mx._eval_filter_cache
    native_fft = hyena_nd._hyena640_fftconv2d_fwd_op
    timings = []
    with g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=False) as lease, \
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        state = lease.state
        spatial = state.spatial_filters
        counts = state.counters
        for t in (4, 8, 16, 24):
            x = torch.randn(1, t, side, side, mx.d_in, device="cuda", dtype=torch.bfloat16)

            def cold():
                # Disable the native joint cache and restore its unpatched FFT.
                with g.patch.object(mx, "_eval_filter_cache_enabled", False), \
                        g.patch.object(hyena_nd, "_hyena640_fftconv2d_fwd_op", native_fft):
                    return mx(x)

            ref = cold()
            prior_hits = counts["spatial_hits"]
            with g._engines(model, size, state.stages, [], counts, eager_cache={}, spatial=spatial):
                out = mx(x)
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
                assert counts["spatial_builds"] == 1
                assert counts["spatial_hits"] - prior_hits == int(t != 4)
                assert len(spatial) == (1 if side == 64 else 2)
                assert all(key[2:4] == (2*side, 2*side) for key in spatial)
                # Paired full mixer times, including temporal synthesis on both arms.
                samples = [[], []]
                for i in range(6):
                    for arm in (i % 2, 1 - i % 2):
                        mx._eval_filter_cache.clear()
                        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        if arm:
                            mx(x)
                        else:
                            cold()
                        stop.record()
                        stop.synchronize()
                        samples[arm].append(start.elapsed_time(stop))
                timings.append(tuple(statistics.median(v) for v in samples))
            assert mx._eval_filter_cache is original
        a, b = map(sum, zip(*timings))
        print("HyenaND", size, "cold / spatial ms", timings, "speedup", a/b)
    assert not spatial and mx._eval_filter_cache is original


@torch.inference_mode()
def test_spatial_invalidation_on_weight_mutation(soup):
    _, model = soup
    mx = model.blocks[0].mixer
    weight = mx.kernel_gen.out_linear.weight
    with g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=False) as lease, \
            torch.autocast("cuda", dtype=torch.bfloat16):
        spatial = lease.state.spatial_filters
        x = torch.randn(1, 5, 3, 1024, 1024, device="cuda")
        pm = torch.ones(1, 1, 1024, 1024, device="cuda")
        model(x[:, :4], pm, query_only_last_n=1)
        key, = (k for k in spatial if k[:2] == g._spatial_signature(mx))
        filt = spatial[key][0]
        model(x, pm, query_only_last_n=1)
        assert spatial[key][0] is filt
        assert lease.stats()["spatial_hits"] == 4
        # Increment the version without perturbing the shared Soup7 checkpoint.
        weight.add_(0.)
        model(x, pm, query_only_last_n=1)
        assert key not in spatial
        new_key, = (k for k in spatial if k[:2] == g._spatial_signature(mx))
        assert spatial[new_key][0] is not filt
        assert lease.stats()["spatial_builds"] == 8
    assert not spatial


@torch.inference_mode()
def test_spread_real_stem_eviction_and_future_isolation(upstream):
    ev, models = upstream
    model = tiny(models)
    frames = torch.randn(64, 1, 3, 64, 64)
    altered = frames.clone()
    altered[48:].normal_(std=100)

    class Cache(g._BeladyStem, ev._VideoRGBStemCache):
        pass

    def run(cache, video, ids):
        cache.clear_step_f2()
        missing = [i for i in ids if not cache.has_frame("rgb", i)]
        enc = model.encode_rgb_stem_2d(video[missing], include_f2=False)
        for i, fi in enumerate(missing):
            cache.put_triplet("rgb", fi, *(enc[k][i, 0] for k in ("f4_rgb", "x_rgb", "phi_in_n")),
                              protected=set(ids))
        return [torch.stack(rows) for rows in zip(*(cache.get_triplet("rgb", fi) for fi in ids))]

    opts = dict(capacity=18, pinned_indices=[0])
    uses = g._spread_uses(ev._evenly_spread_indices, 64, [0], 12, 1)
    lru = ev._VideoRGBStemCache(**opts)
    cache, changed = (Cache(uses=uses, **opts) for _ in range(2))
    for now in range(1, 48):
        ids = [0, *(i + 1 for i in ev._evenly_spread_indices(now - 1, 10, spread_v2=True)), now]
        ref = run(lru, frames, ids)
        actual = run(cache, frames, ids)
        other = run(changed, altered, ids)
        for a, b, c in zip(ref, actual, other, strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
            assert torch.equal(b.view(torch.int32), c.view(torch.int32))
    assert cache.misses == changed.misses < lru.misses


@torch.no_grad()
def test_spatial_hyena_shared_readout(upstream):
    from second_opt.vos.hyena_nd import HyenaND3D

    torch.manual_seed(42)
    a, b = (HyenaND3D(64, film_mode="none", backend="pytorch",
                      spatial_temporal_mode="2d_plus_1d_bidir").eval() for _ in range(2))
    b.kernel_gen.out_linear.weight = a.kernel_gen.out_linear.weight
    x = torch.randn(1, 4, 64, 64, 64)
    spatial, counts = {}, Counter()
    for mx in (a, b):
        cache = g._SpatialFilters(mx, spatial, counts)
        with g.patch.object(mx, "_eval_filter_cache_enabled", False):
            ref = mx(x)
        with g.patch.object(mx, "_eval_filter_cache", cache):
            assert torch.equal(mx(x).view(torch.int32), ref.view(torch.int32))
    assert counts == {"spatial_builds": 2}
    with g.patch.object(b, "_eval_filter_cache", cache):
        for builds, tensor in enumerate((b.mask.std_param, b.kernel_gen.coord_h,
                                         b.kernel_gen.pos_linear.weight, b.shortcut), start=3):
            tensor.add_(.01)
            with g.patch.object(b, "_eval_filter_cache_enabled", False):
                ref = b(x)
            assert torch.equal(b(x).view(torch.int32), ref.view(torch.int32))
            assert counts["spatial_builds"] == builds


def test_belady_same_step_second_object(upstream):
    ev, _ = upstream

    class Cache(g._BeladyStem, ev._VideoRGBStemCache):
        pass

    prompts = [0, 5]
    uses = g._spread_uses(ev._evenly_spread_indices, 400, prompts, 24, 1)
    cache = Cache(uses=uses, capacity=64, pinned_indices=prompts)
    data = torch.arange(400)
    for now in range(1, 400):
        cache.clear_step_f2()
        for prompt in prompts:
            if now <= prompt:
                continue
            history = ev._evenly_spread_indices(now - prompt - 1, 22, spread_v2=True)
            ids = [prompt, *(prompt + 1 + i for i in history), now]
            if now == 74:
                assert (15 in ids) == (prompt == 5)
                assert cache.has_frame("rgb", 15)
            if now == 91 and prompt == 5:
                assert 25 not in ids and 46 not in ids
                assert {25, 46} <= cache.slots["rgb"].keys()
                assert cache._next("rgb", 25, now) == 96
                assert cache._next("rgb", 46, now) == 94
            for fi in ids:
                if not cache.has_frame("rgb", fi):
                    cache.put_triplet("rgb", fi, data[fi], data[fi], data[fi], protected=set(ids))
            assert [int(cache.get_triplet("rgb", fi)[0]) for fi in ids] == ids
            assert len(cache.slots["rgb"]) <= 64
        if now == 91:
            assert cache.has_frame("rgb", 46) and not cache.has_frame("rgb", 25)


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("cuda", "bfloat16")])
@torch.inference_mode()
def test_spread_v2_1000_frame_bitwise_logits(upstream, device, dtype):
    ev, models = upstream
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("GB300 required")
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (10, 3)

    torch.manual_seed(42)
    model = tiny(models).to(device)
    frames = torch.randint(256, (1000, 3, 32, 32), dtype=torch.uint8)
    prompt = torch.zeros(1, 32, 32)
    prompt[:, 8:24, 8:24] = 1
    cfg = ev.SlidingWindowConfig(window_size=24, img_size=32, dtype=dtype, tta="none",
                                 mem_policy="spread", stream_spread_v2=True)

    def run(capacity, *, accelerated=False, belady=False):
        ad = ev.SlidingWindowStreamingAdapter(model, cfg, device=device)
        assert ad._use_amp == (device == "cuda")
        video = g.SimpleNamespace(_use_device_frame_ring=False, _use_rgb_stem_cache=True,
                                  _stem_cache=None, _stem_cache_capacity=capacity, _pinned_prompt_indices=(0,),
                                  n_frames=len(frames), chunk_n=1, replay_mem_map=None)
        scope = g.install_pr2i_w24_streaming_eval_accel(model, mode="bf16_exact") if accelerated else g.nullcontext()
        results = []
        with scope, g.belady_stem_cache(ev) if belady else g.nullcontext():
            assert "encode_rgb_stem_2d" not in vars(model)
            ev._StreamingVideoRunner._ensure_video_caches_for_adapter(video, ad)
            cache = video._stem_cache
            assert isinstance(cache, g._BeladyStem) == belady
            assert cache.capacity == capacity
            if not accelerated:
                assert type(cache) is ev._VideoRGBStemCache
            assert ("encode_rgb_stem_2d" in vars(model)) == belady
            ad.attach_video_caches(stem_cache=cache)

            # Frame zero supplies the prompt. Every arm starts cold with
            # [0, 1] and emits the same 999 query frames.
            for now in range(1, len(frames)):
                history = ev._evenly_spread_indices(now - 1, 22, spread_v2=True)
                ids = [0, *(i + 1 for i in history), now]
                if now == 77:
                    view = next(iter(cache._entries.values()))
                    expected = [12, 17, 22, 77] if capacity == 64 and not belady else [77]
                    assert [i for i in ids if i not in view] == expected
                cache.clear_step_f2()
                results.append(ad._forward_windows_tta_batch(
                    [[frames[i] for i in ids]], [prompt], adapters=[ad], n_new=1, slice_to_n_new=True,
                    window_frame_ids_batch=[ids]))
        assert "encode_rgb_stem_2d" not in vars(model)
        # Compare all mask, occlusion and IoU predictions with one row per query.
        outputs = [torch.stack(column).flatten(1) for column in zip(*results, strict=True)]
        return torch.cat(outputs, dim=1), cache.misses

    def exact(actual, oracle):
        assert actual.dtype == oracle.dtype == torch.float32
        assert torch.isfinite(actual).all()
        assert torch.equal(actual.view(torch.int32), oracle.view(torch.int32))

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Both native oracles run before any accelerator lease or monkeypatch.
        # PR-2K takes integer capacities. One slot per frame prevents eviction.
        native, misses = run(64)
        unlimited, unique = run(len(frames))
        assert unique == len(frames)
        default, count = run(64, accelerated=True)
        assert count == misses == 11559
        exact(default, native)
        print(dtype, "1000 frames, bf16_exact vs native LRU64", count, "misses, 0.0 ULP")
        for cap, expected in ((64, 8062), (128, 5312), (len(frames), unique)):
            actual, count = run(cap, accelerated=True, belady=True)
            assert count == expected
            exact(actual, unlimited)
            delta = (actual - native).abs()
            peak = delta.max().item()
            print(dtype, "Belady", cap, count, "misses, 0.0 ULP vs native cap=inf",
                  "max abs vs native LRU64", peak, "frame 77", delta[76].max().item())
            if device == "cpu":
                assert 0 < delta[76].max().item() <= peak <= 5e-6
            else:
                assert peak == 0.0166015625
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("mode,option,enabled", [
    ("bf16_exact", "auto", False), ("bf16_hyena", "auto", True), ("fp8_fast", "auto", True),
    ("bf16_exact", True, True), ("fp8_fast", False, False),
])
def test_objbank_suffix_policy(upstream, mode, option, enabled, monkeypatch):
    from types import SimpleNamespace
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    _, models = upstream
    model = tiny(models, "decoder_compic2")
    model.decoder.iter_corr.ic2_causal_proto = True
    originals = {m: vars(m).get("forward") for m in model.modules()}
    kwargs = dict(mode=mode, enable_triton_objbank=True, enable_objbank_suffix=option)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=1))
    x = torch.randn(2, 6, 3, 64, 64)
    pm = torch.ones(2, 1, 64, 64)
    with g.install_pr2i_w24_streaming_eval_accel(model, **kwargs) as lease, torch.inference_mode():
        assert lease.stats()["enable_objbank_suffix"] is enabled
        assert lease.state._ready(x)
        with g.install_pr2i_w24_streaming_eval_accel(model, **dict(kwargs, enable_objbank_suffix=enabled)) as nested:
            assert nested.state is lease.state
        with pytest.raises(ValueError, match="conflicting G71-C"):
            g.install_pr2i_w24_streaming_eval_accel(model, **dict(kwargs, enable_objbank_suffix=not enabled))
        cache = model.encode_rgb_stem_2d(x, include_f2=False)
        call = dict(query_only_last_n=4, cached_rgb_stem=cache, update_objbank_state=True, return_occ_diag=True)
        out = lease.state.run_model(x, pm, lease.state.counters, **call)
        assert lease.stats()["objbank_suffix_calls"] == int(enabled)
        assert out["objbank_aux"]["dec"]["writer_tok"].shape[:2] == (2, 4 if enabled else 6)
        state = out["objbank_next_state"]
        assert (state.global_frame_step == 4).all()
        with suppress_carry_staging_guard():
            held = lease.state.run_model(x, pm, lease.state.counters, objbank_state=state, **call)
        assert lease.stats()["objbank_suffix_calls"] == 2 * int(enabled)
        assert (held["objbank_next_state"].global_frame_step == 4).all()
    assert lease.stats()["enable_objbank_suffix"] is enabled
    for mod, orig in originals.items():
        assert vars(mod).get("forward") is orig


@pytest.mark.parametrize("value", [0, 1, None, "on", [], object()])
def test_objbank_suffix_validation(value):
    install = g.install_pr2i_w24_streaming_eval_accel
    with pytest.raises((TypeError, ValueError), match="enable_objbank_suffix"):
        install(enable_objbank_suffix=value)


@pytest.mark.parametrize("triton,g1", [(False, True), (True, False)])
def test_objbank_suffix_requires_writer_and_g1(triton, g1):
    with pytest.raises(ValueError, match="enable_objbank_suffix requires enable_triton_objbank=True "
                                         "and enable_g1_streaming=True"):
        g.install_pr2i_w24_streaming_eval_accel(enable_objbank_suffix=True, enable_triton_objbank=triton,
                                                enable_g1_streaming=g1)


@pytest.mark.parametrize("mode", ["decoder_compic2", "pos_drm_presence"])
def test_objbank_suffix_cache_key(upstream, monkeypatch, mode):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from second_opt.vos import object_bank_v1 as bank

    _, models = upstream
    model = tiny(models, mode)
    model.decoder.iter_corr.ic2_causal_proto = True
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    x = torch.empty(2, 24, 3, 1024, 1024, device="meta")
    pm = torch.empty(2, 1, 1024, 1024, device="meta")
    stem_calls = []

    def encode(frames):
        stem_calls.append(frames.shape)
        return frames.flatten(0, 1)

    def capture(*args):
        return SimpleNamespace(calls={}, replay=lambda inputs: "f2_rgb" in inputs)

    monkeypatch.setattr(model.stem, "encode_s2_only", encode)
    with g.install_pr2i_w24_streaming_eval_accel(model, mode="fp8_fast", max_graphs=5, enable_triton_objbank=True) as lease:
        monkeypatch.setattr(lease.state, "eligible", lambda: True)
        monkeypatch.setattr(lease.state, "_signature", lambda device: ())
        monkeypatch.setattr(lease.state, "_capture", capture)
        cached = {}
        kw = dict(query_only_last_n=4, update_objbank_state=True, cached_rgb_stem=cached,
                  objbank_state=bank.make_empty_object_bank_state(2, mode=mode, device="meta"))
        with torch.inference_mode():
            assert model(x, pm, **kw)
            assert cached == {}
            assert model(x, pm, **dict(kw, cached_rgb_stem=dict(f2_rgb=x[:, -4:].contiguous())))
            assert lease.stats()["graph_hits"] == 1
            assert not model(x, pm, objbank_update_last_n=2, **kw)
            assert model(x, pm, objbank_update_last_n=4, **kw)
            assert model(x, pm, objbank_update_last_n=2, **dict(kw, update_objbank_state=False))
        assert stem_calls == [(2, 4, 3, 1024, 1024)] * 3
        with torch.inference_mode():
            model.decoder.iter_corr.ic2_causal_proto = False
            if mode == "decoder_compic2":
                assert not model(x, pm, **kw)
                assert len(stem_calls) == 3
            else:
                assert model(x, pm, **kw)
                assert len(stem_calls) == 4
            assert lease.stats()["graph_hits"] == 1


def _emulate_capture(model, monkeypatch, state=None):
    from contextlib import nullcontext
    from types import SimpleNamespace

    if state is None:
        state = g._RGBWindows(model)
    state.stages.clear()
    state.capture_stream = SimpleNamespace(wait_stream=lambda _: None, synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch, "autocast", lambda *args, **kw: nullcontext())
    monkeypatch.setattr(g, "_engines", lambda *args, **kw: nullcontext())
    return state


@pytest.mark.parametrize("entry", ["reentrant", "other_thread", "stem"])
@pytest.mark.parametrize("capture", [False, True], ids=["warmup", "capture"])
@torch.inference_mode()
def test_replacement_stem_during_capture(upstream, monkeypatch, entry, capture):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack, nullcontext
    from types import SimpleNamespace

    model = tiny(upstream[1])
    frames = torch.randn(1, 1, 3, 768, 768)
    other = torch.randn_like(frames)
    prompt = torch.rand(1, 1, 768, 768)
    zeros = torch.zeros(1, 1)
    original_call = model.stem._call_impl
    stems = []
    static_outputs = []
    nested = False

    def observe_stem(mod, args, out):
        if args[0] is not frames and args[0] is not other and not nested:
            static_outputs.append(out)

    @torch.inference_mode()
    def run_other():
        with model.stem.register_forward_hook(lambda mod, args, out: stems.append(out)):
            return model(other, prompt)["mask_logits"]

    if entry == "stem":
        native = model.stem(frames, prompt)
        masked = model.stem(frames, prompt, valid_objects=zeros)
        assert not torch.equal(native[1], masked[1])
    else:
        ref = run_other()
    opts = dict(allow_cuda_graphs=True, enable_g1_streaming=False)

    def replace(mod, args):
        nonlocal nested
        if state.capturing != capture or (entry == "stem" and args[0] is frames):
            return
        handle.remove()
        lease.close()
        replacement = stack.enter_context(g.install_pr2i_w24_streaming_eval_accel(model, **opts))
        assert replacement.state is not state
        if entry == "stem":
            nested = True
            try:
                out = model.stem(*args, valid_objects=zeros)
                torch.testing.assert_close(out, masked, rtol=0, atol=0)
                # Even an identical argument list belongs to a different call.
                same = model.stem(*args, valid_objects=None)
                torch.testing.assert_close(same, native, rtol=0, atol=0)
                stems.append(same)
                direct = model.stem.forward(*args, valid_objects=None)
                torch.testing.assert_close(direct, native, rtol=0, atol=0)
                stems.append(direct)
            finally:
                nested = False
            return
        out = pool.submit(run_other).result(timeout=20) if entry == "other_thread" else run_other()
        assert len(stems) == 2
        torch.testing.assert_close(stems[1], stems[0], rtol=0, atol=0)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)

    with (ThreadPoolExecutor(1) as pool, ExitStack() as stack,
          g.install_pr2i_w24_streaming_eval_accel(model, **opts) as lease):
        state = _emulate_capture(model, monkeypatch, lease.state)
        monkeypatch.setattr(g, "_cuda_eval", lambda x: x is frames)
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
        monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 1)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(replay=lambda: None))
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **kwargs: [])
        monkeypatch.setattr(state, "eligible", lambda: True)
        state.graph_signature = ()

        def signature(device):
            nonlocal handle
            # Register after dispatch checks for child hooks.
            target = model.stem if entry == "stem" else model.decoder
            handle = stack.enter_context(target.register_forward_pre_hook(replace))
            stack.enter_context(model.stem.register_forward_hook(observe_stem))
            return ()

        handle = None
        monkeypatch.setattr(state, "_signature", signature)
        model(frames, prompt)
        assert lease.closed and state.counters["captures"] == state.counters["replays"] == 1
        # Warmup and capture must both use A's exact static feature tensors.
        assert len(static_outputs) == 2
        assert all(a is b for a, b in zip(*static_outputs, strict=True))
        if entry == "stem":
            assert all(stem[1] is not static_outputs[0][1] for stem in stems)
            torch.testing.assert_close(static_outputs[0], native, rtol=0, atol=0)
    assert model.stem._call_impl == original_call
    assert "forward" not in vars(model.stem) and "forward" not in vars(model)


@torch.inference_mode()
def test_replay_pins_runtime_tables_across_eager_guards(upstream, monkeypatch):
    ev, models = upstream
    model = tiny(models)
    for block in model.blocks:
        block.mixer.asym_kv_pool = True
        block.mixer.asym_kv_min_hw = 1
    state = _emulate_capture(model, monkeypatch)
    state.graph_device = torch.device("cpu")
    rgb = torch.randn(1, 4, 3, 64, 64)
    inputs = dict(rgb=rgb, prompt=torch.ones(1, 1, 64, 64), **model.encode_rgb_stem_2d(rgb, include_f2=False))
    call = g._Call(1, False, False, None)

    def table_refs():
        return [weakref.ref(t) for m in model.modules()
                for name in ("_rope_tables", "_asym_rope_tables", "_coord_cache", "_grid_cache")
                for t in g._leaves(getattr(m, name, None))]

    with g._Lease(state) as lease:
        with ev.eval_eager_guard(model):
            state.graphs["test"] = g._Replay(state, inputs, call, True)
            refs = table_refs()
            assert len(refs) == 18
        gc.collect()
        assert not table_refs()
        assert all(ref() is not None for ref in refs)
        with ev.eval_eager_guard(model):
            churn = [torch.empty_like(ref()).zero_() for ref in refs]
            cold = g._Replay(state, inputs, call, True)
            torch.testing.assert_close(state.graphs["test"].outputs, cold.outputs, rtol=0, atol=0)
            assert len(churn) == len(table_refs())
        del cold
        gc.collect()
        assert all(ref() is not None for ref in refs)
        with g.patch.object(torch.cuda, "synchronize", side_effect=RuntimeError("sync failed")):
            with pytest.raises(RuntimeError, match="sync failed"):
                state._reset_graphs()
        assert "test" in state.graphs and all(ref() is not None for ref in refs)
        with g.patch.object(torch.cuda, "synchronize") as sync:
            lease.close()
            sync.assert_called_once_with(torch.device("cpu"))
        gc.collect()
        assert all(ref() is None for ref in refs)


def test_replay_pins_nested_global_and_instance_caches(upstream, monkeypatch):
    from second_opt.vos import corr_kernels

    class Tables(dict):
        pass

    model = tiny(upstream[1])
    state = _emulate_capture(model, monkeypatch)
    model.stem._grid_cache = Tables()
    monkeypatch.setattr(corr_kernels, "_COORD_CACHE", Tables())
    refs = []

    def run(*args, **kwargs):
        grid, coords = torch.ones(2)
        model.stem._grid_cache["grid"] = Tables(pair=([grid, grid],))
        corr_kernels._COORD_CACHE["coords"] = Tables(coords=[coords])
        refs.extend((weakref.ref(grid), weakref.ref(coords)))
        return {}

    monkeypatch.setattr(state, "run_model", run)
    inputs = dict(rgb=torch.zeros(1, 1, 3, 64, 64), prompt=torch.zeros(1, 1, 64, 64))
    with upstream[0].eval_eager_guard(model):
        state.graphs["test"] = g._Replay(state, inputs, g._Call(1, False, False, None), True)
    assert not corr_kernels._COORD_CACHE and not model.stem._grid_cache
    ids = [id(t) for t in state.graphs["test"].pins]
    assert len(refs) == 4 and all(ref() is not None and ids.count(id(ref())) == 1 for ref in refs)
    state._reset_graphs()
    assert all(ref() is None for ref in refs)


def _wave10_refs(table):
    # Pack and unpack kernels in _w10_launch_toeplitz_fwd_from_khat.
    return [weakref.ref(table[k]) for k in ("Wr_re", "Wr_im", "IWr_re", "IWr_im")]


def _churn_wave10(get_tables, device):
    for crop in range(66):
        get_tables(8, 1, 80, crop, device)


@pytest.mark.parametrize("evict_before_capture", [False, True])
def test_replay_pins_wave10_tables(upstream, monkeypatch, evict_before_capture):
    from second_opt.vos import hyena_nd as hyena

    state = _emulate_capture(tiny(upstream[1]), monkeypatch)
    device = torch.device("cpu")
    monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", {})
    original = hyena._w10_get_1d_dft_tables
    refs = []

    def run(*args, **kw):
        table = hyena._w10_get_1d_dft_tables(48, 1, 96, 47, device)
        if state.capturing:
            assert all(a() is b() for a, b in zip(refs, _wave10_refs(table), strict=True))
        else:
            refs.extend(_wave10_refs(table))
            if evict_before_capture:
                _churn_wave10(original, device)
        return {}

    monkeypatch.setattr(state, "run_model", run)
    inputs = dict(rgb=torch.zeros(1, 1, 3, 768, 768), prompt=torch.zeros(1, 1, 768, 768))
    state.graphs["test"] = g._Replay(state, inputs, g._Call(1, False, False, None), True)
    assert hyena._w10_get_1d_dft_tables is original
    _churn_wave10(original, device)
    assert not any(key[0] == 48 for key in hyena._W10_DFT1D_TABLE_CACHE)
    assert len(refs) == 4 and all(ref() is not None for ref in refs)
    state._reset_graphs()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("other_thread", [False, True])
def test_teacher_exits_before_student_table_hooks(upstream, monkeypatch, other_thread):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as student
    from second_opt.vos import hyena_nd as hyena

    state = _emulate_capture(tiny(upstream[1]), monkeypatch)
    monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", {})
    originals = {name: getattr(hyena, name) for name in student._HYENA_TABLE_CACHES}
    refs = []
    pair = student._GraphPlans()
    device = torch.device("cpu")
    with ThreadPoolExecutor(1) as pool, ExitStack() as stack:
        def enter_student():
            stack.enter_context(student._record_hyena_tables(pair))
            hyena._w10_get_1d_dft_tables(8, 1, 16, 7, device)

        def run(*args, **kw):
            table = hyena._w10_get_1d_dft_tables(48, 1, 96, 47, device)
            if state.capturing:
                if other_thread:
                    pool.submit(enter_student).result()
                else:
                    enter_student()
            else:
                refs.extend(_wave10_refs(table))
            return {}

        monkeypatch.setattr(state, "run_model", run)
        inputs = dict(rgb=torch.zeros(1, 1, 3, 768, 768), prompt=torch.zeros(1, 1, 768, 768))
        state.graphs["test"] = g._Replay(state, inputs, g._Call(1, False, False, None), True)
        hyena._W10_DFT1D_TABLE_CACHE.clear()
        assert len(refs) == 4 and all(r() is not None for r in refs)
        state._reset_graphs()
        assert all(r() is None for r in refs)
    assert len(pair.hyena_tables) == 1
    assert all(getattr(hyena, name) is getter for name, getter in originals.items())


@pytest.mark.parametrize("failure", [None, "warmup", "capture"])
def test_replay_restores_teacher_diagnostics(upstream, monkeypatch, failure):
    from contextlib import nullcontext

    model = tiny(upstream[1])
    mid = model.mid_corr_block
    old = model._last_mid_tap = torch.ones(1)
    prior = mid._pre_occ_last = torch.ones(1)
    if hasattr(mid, "_last_mid_delta_x"):
        del mid._last_mid_delta_x
    state = _emulate_capture(model, monkeypatch)

    def run(*args, **kw):
        phase = "capture" if state.capturing else "warmup"
        model._last_mid_tap = torch.zeros(1)
        mid._last_mid_delta_x = torch.zeros(1)
        mid._pre_occ_last = torch.zeros(1)
        if phase == failure:
            raise RuntimeError(phase)
        return {}

    monkeypatch.setattr(state, "run_model", run)
    inputs = dict(rgb=torch.zeros(1, 4, 3, 64, 64), prompt=torch.zeros(1, 1, 64, 64))
    with pytest.raises(RuntimeError, match=failure) if failure else nullcontext():
        state.graphs["test"] = g._Replay(state, inputs, g._Call(1, False, False, None), True)
    assert not state.capturing
    assert model._last_mid_tap is old and mid._pre_occ_last is prior
    assert not hasattr(mid, "_last_mid_delta_x")
    state._reset_graphs()
    assert model._last_mid_tap is mid._pre_occ_last is None


def test_extension_failure_still_restores_every_forward(upstream):
    _, models = upstream
    model = tiny(models, "decoder_compic2")
    original = {m: vars(m).get("forward") for m in model.modules()}
    opts = dict(enable_triton_objbank=True, enable_objbank_suffix=True)
    lease = g.install_pr2i_w24_streaming_eval_accel(model, **opts)
    state = lease.state
    assert len(state.slots) > 2
    state.views.append(object())
    state.graphs["test"] = object()
    mid = model.mid_corr_block
    model._last_mid_tap = mid._last_mid_delta_x = mid._pre_occ_last = torch.ones(1)

    def fail():
        raise RuntimeError("extension teardown failed")

    state.extensions.callback(fail)
    with pytest.raises(RuntimeError, match="extension teardown failed"):
        lease.close()
    assert lease.closed and not state.slots and not state.graphs and not state.views
    assert model._last_mid_tap is mid._last_mid_delta_x is mid._pre_occ_last is None
    for module, before in original.items():
        assert vars(module).get("forward") is before
    with g.install_pr2i_w24_streaming_eval_accel(model, **opts):
        pass


def test_batched_objbank_init_reserves_steady_state_graph(upstream, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from second_opt.vos import object_bank_v1 as bank

    _, models = upstream
    model = tiny(models, "pos_bank")
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    x = torch.empty(2, 24, 3, 1024, 1024, device="meta")
    pm = torch.empty(2, 1, 1024, 1024, device="meta")
    carry = bank.make_empty_object_bank_state(2, mode="pos_bank", device="meta")
    kw = dict(query_only_last_n=4, update_objbank_state=True, cached_rgb_stem={})
    with g.install_pr2i_w24_streaming_eval_accel(
            model, max_graphs=1, enable_triton_objbank=True) as lease, torch.inference_mode():
        state = lease.state
        monkeypatch.setattr(state, "eligible", lambda: True)
        monkeypatch.setattr(state, "_signature", lambda device: ())
        monkeypatch.setattr(g, "_engines", lambda *args, **kw: nullcontext())
        monkeypatch.setattr(state, "run_model", lambda *args, **kw: "eager")

        def capture(inputs, *args):
            assert "bank.global_frame_step" in inputs
            state.graph_bytes = int(45.37 * 2**30)
            state.counters["captures"] += 1
            return SimpleNamespace(calls={}, replay=lambda inputs: "steady")

        monkeypatch.setattr(state, "_capture", capture)
        assert model(x, pm, **kw) == "eager"
        assert not state.graphs and not state.graph_bytes
        for _ in range(3):
            assert model(x, pm, objbank_state=carry, **kw) == "steady"
        stats = lease.stats()
        assert stats["objbank_init_skips"] == stats["eager_fallback_calls"] == 1
        assert stats["captures"] == stats["retained_graphs"] == 1
        assert stats["graph_cap_hits"] == 0 and stats["graph_hits"] == 2
    for opts in (dict(allow_cuda_graphs=True), dict(max_graph_vram_gib=None)):
        with g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True, **opts) as lease:
            assert lease.state._can_capture(dict(rgb=x), update=True)


def test_auto_suffix_disabled_without_g1(upstream):
    _, models = upstream
    model = tiny(models, "pos_drm_presence")
    with g.install_pr2i_w24_streaming_eval_accel(
            model, mode="fp8_fast", enable_g1_streaming=False, enable_triton_objbank=True) as lease:
        assert not lease.stats()["enable_objbank_suffix"]
        assert lease.stats()["objbank_suffix_calls"] == 0


def _soup_suffix_teacher(soup, monkeypatch, mode):
    from second_opt.vos import object_bank_v1 as bank

    _, model = soup
    mid, decoder, cfg = model.mid_corr_block, model.decoder, model.config
    # Install only the missing ObjectBank branches on the shared Soup7 EMA.
    # Keep parameters outside inference_mode for graph signature tracking.
    branch = bank.build_mid_object_bank(cfg.d_model, mode=mode, objbank_v11_gates=True)
    head = bank.build_decoder_object_bank(d_model=cfg.d_model, dec_dim=cfg.dec_dim,
                                          d4=max(64, cfg.dec_dim // 2), mode=mode)
    if branch is not None:
        monkeypatch.delitem(vars(mid), "objbank_mid")
        monkeypatch.setitem(mid._modules, "objbank_mid", branch.cuda().eval())
    monkeypatch.delitem(vars(decoder), "objbank_dec")
    monkeypatch.setitem(decoder._modules, "objbank_dec", head.cuda().eval())
    for target in (mid, decoder, cfg):
        monkeypatch.setattr(target, "objbank_mode", mode)
    monkeypatch.setattr(cfg, "objbank_v11_gates", True)
    monkeypatch.setattr(decoder.iter_corr, "ic2_causal_proto", True)
    return model


def _assert_identical_tree(expected, actual):
    ref, spec = torch.utils._pytree.tree_flatten(expected)
    got, got_spec = torch.utils._pytree.tree_flatten(actual)
    assert spec == got_spec
    for a, b in zip(ref, got, strict=True):
        if torch.is_tensor(a):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                               b.contiguous().reshape(-1).view(torch.uint8))
        else:
            assert a == b


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
def test_soup_suffix_wave10_cache_churn(soup, monkeypatch, mode):
    from second_opt.vos import hyena_nd as hyena

    model = _soup_suffix_teacher(soup, monkeypatch, mode)
    opts = dict(enable_triton_objbank=True, enable_objbank_suffix=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand(2, 24, 3, 768, 768, device="cuda")
        pm = torch.zeros(2, 1, 768, 768, device="cuda")
        pm[:, :, 100:300, 200:400] = 1
        kw = dict(query_only_last_n=4, update_objbank_state=True, return_occ_diag=True,
                  cached_rgb_stem=model.encode_rgb_stem_2d(x, include_f2=False))
        with g.install_pr2i_w24_streaming_eval_accel(model, allow_cuda_graphs=False, **opts):
            kw["objbank_state"] = model(x, pm, **kw)["objbank_next_state"]
            expected = model(x, pm.flip(-1), **kw)

        cache = {}
        monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", cache)
        with g.install_pr2i_w24_streaming_eval_accel(model, **opts) as lease:
            model(x, pm, **kw)
            assert lease.stats()["captures"] == 1
            key, = (k for k in cache if k[:2] == (48, 1))
            refs = _wave10_refs(cache[key])
            _churn_wave10(hyena._w10_get_1d_dft_tables, x.device)
            assert key not in cache and all(ref() is not None for ref in refs)
            actual = model(x, pm.flip(-1), **kw)
            assert lease.stats()["graph_hits"] == 1 and lease.stats()["objbank_suffix_calls"] == 2
            for out in (expected, actual):
                out["objbank_next_state"] = vars(out["objbank_next_state"])
            _assert_identical_tree(expected, actual)
            lease.state._reset_graphs()
            assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
def test_g71c_soup_suffix_graph(soup, monkeypatch, mode):
    """Batched W24 initialization, changing carry and two real graph signatures."""
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    model = _soup_suffix_teacher(soup, monkeypatch, mode)
    mid = model.mid_corr_block

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.rand(2, 24, 3, 768, 768, device="cuda")
        pm = torch.zeros(2, 1, 768, 768, device="cuda")
        pm[0, :, 100:300, 200:400] = 1
        pm[1, :, 200:500, 100:300] = 1
        kw = dict(query_only_last_n=4, update_objbank_state=True, return_occ_diag=True,
                  cached_rgb_stem=model.encode_rgb_stem_2d(x, include_f2=False))
        with g.install_pr2i_w24_streaming_eval_accel(
                model, enable_triton_objbank=True, enable_objbank_suffix=True) as lease:
            state = model(x, pm, **kw)["objbank_next_state"]
            assert lease.stats()["captures"] == 0
            assert lease.stats()["objbank_init_skips"] == 1
            assert (state.global_frame_step == 4).all()
            # The initialization call published eager diagnostics. Capture
            # must restore these pointers before the next signature is built.
            tap, delta = model._last_mid_tap, mid._last_mid_delta_x
            first = model(x, pm, objbank_state=state, **kw)
            carry = first["objbank_next_state"]
            saved = {k: first[k].clone() for k in ("mask_logits", "occ_logits", "pre_occ_logits", "pre_occ_logit")}
            aux_key = "presence_hidden" if mode == "pos_drm_presence" else "writer_tok"
            aux = first["objbank_aux"]["dec"][aux_key]
            assert aux.shape[:2] == (2, 4)
            saved_aux = aux.clone()
            with suppress_carry_staging_guard():
                held = model(x, pm, objbank_state=carry, **kw)
            assert (held["objbank_next_state"].global_frame_step == 8).all()
            assert model._last_mid_tap is tap and mid._last_mid_delta_x is delta
            assert mid._pre_occ_last is None

            pm.zero_()
            pm[:, :, 300:500, 400:600] = 1
            prior_debug = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                second = model(x, pm, objbank_state=carry, **kw)
                with suppress_carry_staging_guard():
                    frozen = model(x, pm, objbank_state=second["objbank_next_state"], **kw)
            finally:
                torch.cuda.set_sync_debug_mode(prior_debug)
            assert (carry.global_frame_step == 8).all()
            assert (second["objbank_next_state"].global_frame_step == 12).all()
            assert (frozen["objbank_next_state"].global_frame_step == 12).all()
            assert (held["objbank_next_state"].global_frame_step == 8).all()
            for key, value in saved.items():
                assert first[key].data_ptr() != second[key].data_ptr()
                torch.testing.assert_close(first[key], value, rtol=0, atol=0)
            torch.testing.assert_close(aux, saved_aux, rtol=0, atol=0)
            assert not torch.equal(first["mask_logits"], second["mask_logits"])
            stats = lease.stats()
            assert stats["captures"] == stats["retained_graphs"] == stats["graph_hits"] == 2
            assert stats["replays"] == 4 and stats["objbank_suffix_calls"] == 5
            assert stats["graph_cap_hits"] == 0 and stats["eager_fallback_calls"] == 1
            assert 0 < stats["peak_graph_vram_gib"] <= stats["max_graph_vram_gib"]
            pool = lease.state.graph_pool
        assert lease.stats()["retained_graphs"] == 0
        assert model._last_mid_tap is mid._last_mid_delta_x is mid._pre_occ_last is None
        segments = torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
        assert sum(segment["allocated_size"] for segment in segments) == 0


@torch.inference_mode()
def test_suffix_s2_fallback_encodes_once(upstream, monkeypatch):
    """Run the actual pinned pre-trunk and decoder behind CPU dispatch stubs."""
    from contextlib import nullcontext

    _, models = upstream
    model = tiny(models, "decoder_compic2")
    x = torch.randn(1, 3, 3, 768, 768)
    prompt = torch.ones(1, 1, 768, 768)
    cache = model.encode_rgb_stem_2d(x, include_f2=False)
    lengths = []
    encode = model.stem.encode_s2_only

    def record(frames):
        lengths.append(frames.size(1))
        return encode(frames)

    monkeypatch.setattr(model.stem, "encode_s2_only", record)
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(g, "_engines", lambda *args, **kw: nullcontext())
    with g.install_pr2i_w24_streaming_eval_accel(
            model, enable_triton_objbank=True, enable_objbank_suffix=True, allow_cuda_graphs=False) as lease:
        monkeypatch.setattr(lease.state, "eligible", lambda: True)
        monkeypatch.setattr(lease.state, "_signature", lambda device: ())
        for causal, available, expected in ((False, True, 3), (True, False, 3), (True, True, 1)):
            model.decoder.iter_corr.ic2_causal_proto = causal
            monkeypatch.setattr(model, "_g1_a_to_h_enabled", available, raising=False)
            lengths.clear()
            out = model(x, prompt, query_only_last_n=1, cached_rgb_stem=cache)
            assert lengths == [expected]
            assert out["objbank_aux"]["dec"]["writer_tok"].size(1) == expected
            assert "f2_rgb" not in cache
            assert lease.stats()["objbank_suffix_calls"] == int(expected == 1)


def test_unattached_sync_debug_bypasses_host_comparisons(upstream, monkeypatch):
    _, models = upstream
    model = tiny(models, "pos_bank")
    x = torch.empty(1, 4, 3, 768, 768, device="meta")
    pm = torch.empty(1, 1, 768, 768, device="meta")
    monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 2)
    monkeypatch.setattr(type(model.stem), "forward", lambda *args: "uncached")
    with g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True) as lease:
        monkeypatch.setattr(lease.state, "_ready", lambda frames: pytest.fail("host weight comparison"))
        assert model.stem(x, pm) == "uncached"


def test_resolution_dispatch_and_closed_snapshots(upstream, monkeypatch):
    """Exercise real admission, capture accounting, cache hits and eager dispatch on meta inputs."""
    from contextlib import nullcontext
    from second_opt.vos import object_bank_v1 as bank

    model = tiny(upstream[1], "decoder_compic2")
    model.decoder.iter_corr.ic2_causal_proto = True
    monkeypatch.setattr(g, "_cuda_eval", lambda x: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **kwargs: [])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(g, "_engines", lambda *args, **kwargs: nullcontext())

    def kernels(rgb):
        fft = "g29_fft" if rgb.size(-1) == 1024 else "g28c_fft"
        return {fft: 4, "fp8_sdpa": 4, "g26_qkv": 4, "objbank_suffix_calls": 1, "g1_streaming": 1}

    class Plan:
        def __init__(self, state, inputs, call, attached):
            self.calls = kernels(inputs["rgb"])
            self.causal = call.ic2_causal_proto
            assert attached and "f2_rgb" in inputs

        def replay(self, inputs):
            return self.causal

    def eager(frames, prompt, counts, **kw):
        for name, value in kernels(frames).items():
            counts[name] += value
        return "eager"

    monkeypatch.setattr(g, "_Replay", Plan)
    with g.install_pr2i_w24_streaming_eval_accel(
            model, enable_triton_objbank=True, mode="fp8_fast", max_graphs=8,
            max_graph_vram_gib=128.) as lease, torch.inference_mode():
        state = lease.state
        monkeypatch.setattr(state, "eligible", lambda: True)
        monkeypatch.setattr(state, "_signature", lambda device: ())
        monkeypatch.setattr(state, "run_model", eager)
        assert lease.stats()["by_resolution"] == {}
        carry = bank.make_empty_object_bank_state(2, mode="decoder_compic2", device="meta")
        for side in (1024, 1152):
            x = torch.empty(2, 24, 3, side, side, device="meta")
            pm = torch.empty(2, 1, side, side, device="meta")
            kw = dict(query_only_last_n=4, update_objbank_state=True, objbank_state=carry)
            # Stub the s2 computation while retaining the suffix graph signature.
            monkeypatch.setattr(model.stem, "encode_s2_only", lambda frames: frames.flatten(0, 1))
            assert model(x, pm, cached_rgb_stem={}, **kw)
            assert model(x, pm, cached_rgb_stem={}, **kw)
            for _ in range(2):
                assert model(x[:, :8], pm, cached_rgb_stem={}, **kw) == "eager"
        stats = lease.stats()
        assert stats["g1_streaming"] == 8
        for size in ("1024", "1152"):
            assert stats["by_resolution"][size] == dict(
                captures=1, replays=2, graph_hits=1, eager_fallback_calls=2, objbank_suffix_calls=4,
                g29_fft=16 if size == "1024" else 0, g28c_fft=16 if size == "1152" else 0,
                fp8_sdpa=16, g26_qkv=16)
        state._record(torch.empty(1, 1, 3, 32, 48), eager_fallback_calls=1)
        assert "32x48" not in stats["by_resolution"]
        stats["by_resolution"]["1024"].clear()
        snapshot = lease.stats()["by_resolution"]
        assert snapshot["32x48"]["eager_fallback_calls"] == 1
        assert snapshot["1024"]["captures"] == 1
    final = lease.stats()
    assert final["retained_graphs"] == 0
    assert json.loads(json.dumps(final, allow_nan=False))["by_resolution"] == snapshot
    for key in snapshot["1024"]:
        assert final[key] == sum(row[key] for row in snapshot.values())
    final["by_resolution"]["1152"].clear()
    assert lease.stats()["by_resolution"] == snapshot


def test_full_bank_graph_normalizes_unused_s2_and_keys_causal_policy(upstream, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    model = tiny(upstream[1], "decoder_compic2")
    monkeypatch.setattr(g, "_cuda_eval", lambda x: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def capture(inputs, call, attached, signature):
        frozen = call.ic2_causal_proto, "f2_rgb" in inputs
        return SimpleNamespace(calls={}, replay=lambda inputs: frozen)

    with g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True) as lease, torch.inference_mode():
        monkeypatch.setattr(lease.state, "eligible", lambda: True)
        monkeypatch.setattr(lease.state, "_signature", lambda device: ())
        monkeypatch.setattr(lease.state, "_capture", capture)
        x = torch.empty(1, 24, 3, 1152, 1152, device="meta")
        pm = torch.empty(1, 1, 1152, 1152, device="meta")
        cached = {"f2_rgb": x[:, -4:]}
        model.decoder.iter_corr.ic2_causal_proto = True
        assert model(x, pm, query_only_last_n=4, cached_rgb_stem=cached) == (True, False)
        assert "f2_rgb" in cached
        assert model(x, pm, query_only_last_n=4, cached_rgb_stem={}) == (True, False)
        model.decoder.iter_corr.ic2_causal_proto = False
        assert model(x, pm, query_only_last_n=4, cached_rgb_stem={}) == (False, False)
        assert model(x, pm, query_only_last_n=4, cached_rgb_stem={"f2_rgb": x}) == (False, True)
        assert lease.stats()["graph_hits"] == 1 and lease.stats()["retained_graphs"] == 3


def _check_view_carry(ev, model, variant, batch, n, tta):
    """Use PR-2K's actual per-view gather, bank writer, state slicing and fusion."""
    from second_opt.vos import object_bank_v1 as bank
    from second_opt.vos.graft_harness import clone_detached_tree

    size = 1024 if tta else 1152
    views = ("512", "512_hflip", "640", "640_hflip") if tta else ("512",)
    cfg = ev.SlidingWindowConfig(window_size=24, img_size=size, ms_img_size=1152,
                                 rgb_norm="minus1_1", tta="hflip_ms640" if tta else "none",
                                 tta_fusion="hellinger", ms640_weight=.65, diag_occ_components=True)
    frames, prompts = g._davis(size)
    window = list(frames[:24].cuda())
    tracks = [ev.SlidingWindowStreamingAdapter(model, cfg, device="cuda") for _ in range(batch)]
    cache = ev._VideoRGBStemCache(pinned_indices=[0])
    banked = variant != "stock"
    for row, ad in enumerate(tracks):
        ad.attach_video_caches(stem_cache=cache)
        assert ad._objbank_persistent == banked
        if banked:
            for i, view in enumerate(views):
                state = bank.make_empty_object_bank_state(1, mode=variant, device="cuda")
                state.global_frame_step.fill_(100 * (i + 1) + row)
                ad._objbank_by_view[view] = state

    def run():
        for ad in tracks:
            ad._pending_objbank.clear()
        diag = {}
        out = tracks[0]._forward_windows_tta_batch(
            [window] * batch, prompts[:batch], adapters=tracks, n_new=n, slice_to_n_new=True,
            window_frame_ids_batch=[list(range(24))] * batch, diag_out=diag)
        assert out[0].shape == (batch, n, size, size) and torch.isfinite(out[0]).all()
        assert "occ_logit_final" in diag
        for ad in tracks:
            assert set(ad._pending_objbank) == (set(views) if banked else set())
            for view, carry in ad._pending_objbank.items():
                assert torch.equal(carry.global_frame_step, ad._objbank_by_view[view].global_frame_step + n)
        return out, diag

    # Seed realistic writer features, then repeat the same step with the
    # same step-local f2 so stem miss batching cannot affect the comparison.
    run()
    for ad in tracks:
        ad._objbank_by_view.update(ad._pending_objbank)
    ref = run()
    saved = [clone_detached_tree(ad._pending_objbank) for ad in tracks]
    if banked and tta:
        # Change only the first track of the first view. Its flip shares
        # the same graph, while the high-resolution views use another.
        tracks[0]._objbank_by_view[views[0]].global_frame_step.add_(1000)
    actual = run()
    if not (banked and tta):
        _assert_identical_tree(ref, actual)
    for row, ad in enumerate(tracks):
        for view, carry in ad._pending_objbank.items():
            before = saved[row][view]
            if tta and row == 0 and view == views[0]:
                assert torch.equal(carry.global_frame_step, before.global_frame_step + 1000)
                continue
            _assert_identical_tree(vars(before), vars(carry))


@pytest.mark.parametrize("variant", ["stock", "pos_drm_presence", "decoder_compic2"])
@pytest.mark.parametrize("mode", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("tta", [False, True], ids=["1152", "1024-1152-four-view"])
def test_soup_1152_graph_residency_and_view_carry(soup, monkeypatch, variant, mode, tta):
    ev, model = soup
    banked = variant != "stock"
    if banked:
        model = _soup_suffix_teacher(soup, monkeypatch, variant)
    with g.install_pr2i_w24_streaming_eval_accel(
            model, mode=mode, max_graphs=8, max_graph_batch=2, max_graph_vram_gib=128.,
            enable_triton_objbank=banked) as lease, torch.inference_mode():
        for batch in (1, 2):
            for n in (1, 4):
                _check_view_carry(ev, model, variant, batch, n, tta)
        stats = lease.stats()
        assert stats["retained_graphs"] == stats["captures"] == (8 if tta else 4)
        assert stats["graph_invalidations"] == stats["graph_pressure_evictions"] == 0
        assert stats["graph_cap_hits"] == stats["graph_oom_fallbacks"] == stats["eager_fallback_calls"] == 0
        assert 0 < stats["peak_graph_vram_gib"] <= 128.
        assert set(stats["by_resolution"]) == ({"1024", "1152"} if tta else {"1152"})
        replays = 4 * 3 * (2 if tta else 1)
        fast = mode == "fp8_fast"
        for size, row in stats["by_resolution"].items():
            assert row == dict(
                captures=4, replays=replays, graph_hits=replays - 4, eager_fallback_calls=0,
                objbank_suffix_calls=replays if fast and banked else 0,
                g29_fft=4 * replays if fast and size == "1024" else 0,
                g28c_fft=4 * replays if fast and size == "1152" else 0,
                fp8_sdpa=4 * replays if fast else 0, g26_qkv=4 * replays)
        assert stats.get("exact_fft72", 0) == (0 if fast else 4 * replays)
    assert lease.stats()["retained_graphs"] == 0
    assert lease.stats()["by_resolution"] == stats["by_resolution"]


@pytest.mark.parametrize("variant", ["pos_drm_presence", "decoder_compic2"])
@torch.inference_mode()
def test_full_bank_decoder_ignores_suffix_only_s2(upstream, variant):
    """Prove the graph input normalization against G1 and the pinned full decoder."""
    model = tiny(upstream[1], variant)
    model.decoder.iter_corr.ic2_causal_proto = True
    frames = torch.randn(2, 6, 3, 64, 64)
    pm = torch.ones(2, 1, 64, 64)
    cache = model.encode_rgb_stem_2d(frames, include_f2=False)
    kw = dict(query_only_last_n=4, update_objbank_state=True, objbank_update_last_n=4,
              return_aux=False, return_occ_diag=True)
    with g.install_pr2i_w24_streaming_eval_accel(model, enable_triton_objbank=True) as lease:
        def run(payload):
            out = lease.state.run_model(frames, pm, Counter(), cached_rgb_stem=payload, **kw)
            out["objbank_next_state"] = vars(out["objbank_next_state"])
            return out

        ref = run(cache)
        assert "objbank_aux" in ref and "mask_logits" in ref
        unused = torch.full((2, 4, 16, 32, 32), float("nan"))
        _assert_identical_tree(ref, run(dict(cache, f2_rgb=unused)))


def _swap_model():
    model = torch.nn.Module()
    model.stem = torch.nn.Linear(4, 2, bias=False).half()
    model.register_buffer("gain", torch.tensor(1.))
    model.register_buffer("empty", torch.empty(0))
    return model.eval()


def _weights(model):
    return {name: t.detach().clone() for name, t in (*model.named_parameters(), *model.named_buffers())}


@pytest.mark.parametrize("bad", ["mapping", "missing", "extra", "shape", "dtype", "nan", "inf", "overflow",
                                 "meta", "inference", "zero", "sparse", "alias", "dlpack", "numpy"])
def test_swap_validation(upstream, bad):
    model = _swap_model()
    before = _weights(model)
    new = _weights(model)
    new["gain"].add_(1)
    key = "stem.weight"
    w = new[key]
    if bad == "mapping":
        new = list(new.items())
    elif bad == "missing":
        del new["empty"]
    elif bad == "extra":
        new["extra"] = w
    elif bad == "inference":
        with torch.inference_mode():
            new[key] = w.clone()
    elif bad in ("nan", "inf", "overflow"):
        new[key] = w.float().fill_(1e10 if bad == "overflow" else float(bad))
    else:
        new[key] = {"shape": w.t, "dtype": w.long, "sparse": w.to_sparse, "meta": lambda: w.to("meta"),
                    "zero": lambda: torch._efficientzerotensor(w.shape), "alias": model.stem.weight.detach,
                    "dlpack": lambda: torch.from_dlpack(model.stem.weight.detach()),
                    "numpy": lambda: torch.from_numpy(model.stem.weight.detach().numpy())}[bad]()
    with g._Lease(g._RGBWindows(model)) as lease:
        with pytest.raises((TypeError, ValueError)):
            lease.swap_weights_inplace(new)
        assert all(torch.equal(before[k], v) for k, v in _weights(model).items())


@pytest.mark.parametrize("kind", ["dlpack", "numpy"])
def test_swap_live_intervals_and_ties(upstream, kind):
    a, b = _swap_model(), _swap_model()
    storage = torch.arange(18, dtype=torch.float16)
    a.stem.weight = torch.nn.Parameter(storage[2:10].view(2, 4))
    a.tied = a.stem.weight
    view = storage[9:17]
    alias = torch.from_dlpack(view) if kind == "dlpack" else torch.from_numpy(view.numpy())
    b.stem.weight = torch.nn.Parameter(alias.view(2, 4))
    new = _weights(a)
    new["tied"].add_(1)
    with g._Lease(g._RGBWindows(a)) as lease:
        with g._Lease(g._RGBWindows(b)):
            with pytest.raises(RuntimeError, match="live"):
                lease.swap_weights_inplace(new)
        with pytest.raises(ValueError, match="tied"):
            lease.swap_weights_inplace({**new, "stem.weight": new["tied"] + 1})
        lease.swap_weights_inplace(new)
        assert torch.equal(a.tied, new["tied"]) and a.tied is a.stem.weight
        assert not g._intervals_overlap(g._weight_intervals([storage[:9]]), g._weight_intervals([view]))


def test_swap_rejects_retiring_shared_storage_through_sync(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    a, b = _swap_model(), _swap_model()
    b.stem.weight = a.stem.weight
    before = a.stem.weight.detach().clone()
    new = _weights(b)
    new["stem.weight"].add_(1)
    state = g._RGBWindows(a)
    state.graphs[1] = object()
    state.graph_device = torch.device("cpu")
    started, finish, syncing, release = (Event() for _ in range(4))

    def call():
        with state._lifetime.call(state), state._dispatch_lock:
            started.set()
            assert finish.wait(10)
            assert torch.equal(a.stem.weight, before)

    def sync(device):
        assert 1 in state.graphs
        syncing.set()
        assert release.wait(10)

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    with g._Lease(state) as first, g._Lease(g._RGBWindows(b)) as second, ThreadPoolExecutor(1) as pool:
        task = pool.submit(call)
        try:
            assert started.wait(10)
            first.close()
            assert state._cleanup_pending and state in g._LIVE_STATES
            with pytest.raises(RuntimeError, match="live"):
                second.swap_weights_inplace(new)
            finish.set()
            assert syncing.wait(10)
            with pytest.raises(RuntimeError, match="live"):
                second.swap_weights_inplace(new)
        finally:
            finish.set()
            release.set()
        task.result(timeout=10)
        assert state not in g._LIVE_STATES and not state.graphs
        second.swap_weights_inplace(new)
        assert torch.equal(a.stem.weight, new["stem.weight"])


def _expert_model():
    from second_opt.vos.gmoe.layers import RoutedExperts

    model = _swap_model()
    model.experts = RoutedExperts(2, 8, 16).eval()
    with torch.no_grad():
        model.experts.w1.fill_(1)
        model.experts.w2.fill_(2)
        model.experts.refresh_bf16_shadows_from_weights()
    return model


def test_swap_rejects_shadow_alias_in_both_directions(upstream):
    a, b = _expert_model(), _swap_model()
    b.stem.weight = torch.nn.Parameter(a.experts._w2_bf16_shadow.flatten()[1:9].view(2, 4))
    with g._Lease(g._RGBWindows(a)) as first, g._Lease(g._RGBWindows(b)) as second:
        for lease, model in ((first, a), (second, b)):
            with pytest.raises(RuntimeError, match="live"):
                lease.swap_weights_inplace(_weights(model))


@pytest.mark.parametrize("invalid", ["loaded", "version", "missing_w1", "missing_w2", "dtype"])
def test_swap_rollback_preserves_invalid_shadows(upstream, monkeypatch, invalid):
    model = _expert_model()
    m = model.experts
    if invalid == "version":
        with torch.no_grad():
            m.w1.fill_(5)
    else:
        m.load_state_dict(dict(w1=torch.full_like(m.w1, 5), w2=m.w2.detach().clone()))
        if invalid == "missing_w1":
            m._w1_bf16_shadow = None
        elif invalid == "missing_w2":
            m._w2_bf16_shadow = None
        elif invalid == "dtype":
            m._w1_bf16_shadow = m._w1_bf16_shadow.half()
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    a1, a2 = m.w1._gmoe_bf16_shadow, m.w2._gmoe_bf16_shadow
    new = _weights(model)
    new["experts.w1"].fill_(15)
    copy = torch.Tensor.copy_

    def fail(t, *args, **kwargs):
        result = copy(t, *args, **kwargs)
        if t is m.w1:
            raise RuntimeError("partial expert copy")
        return result

    with g._Lease(g._RGBWindows(model)) as lease:
        with g.patch.object(torch.Tensor, "copy_", fail), pytest.raises(RuntimeError, match="partial expert"):
            lease.swap_weights_inplace(new)
        assert torch.all(m.w1 == 5) and torch.all(a1 == 1)
        assert m._w1_bf16_shadow is s1 and m._w2_bf16_shadow is s2
        assert m.w1._gmoe_bf16_shadow is a1 and m.w2._gmoe_bf16_shadow is a2
        assert not m._bf16_shadow_valid
        assert m._get_valid_bf16_shadows(m.w1.device, torch.bfloat16) == (None, None)
        lease.swap_weights_inplace(new)
        assert torch.all(m.w1 == 15) and not m._bf16_shadow_valid
        assert m._w1_bf16_shadow is s1 and m._w2_bf16_shadow is s2


@pytest.mark.parametrize("restore_error", [None, "shadow_retry", "shadow", "weight"])
def test_swap_rollback_reallocated_shadows_and_copy_errors(upstream, monkeypatch, restore_error):
    from unittest.mock import Mock

    model = _expert_model()
    m = model.experts
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    del m.w2._gmoe_bf16_shadow
    before = _weights(model)
    new = {k: v + 14 for k, v in before.items()}
    refresh = m.refresh_bf16_shadows_from_weights

    def reallocate():
        m._w1_bf16_shadow = None
        refresh()
        assert m._w1_bf16_shadow is not s1 and torch.all(m._w1_bf16_shadow == 15)

    monkeypatch.setattr(m, "refresh_bf16_shadows_from_weights", reallocate)
    monkeypatch.setattr(g, "_refresh_graphs", Mock(side_effect=RuntimeError("late failure")))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "autocast", lambda *args, **kwargs: g.nullcontext())
    copy = torch.ops.aten.copy_.default
    target = {"shadow": s2, "shadow_retry": s2, "weight": model.gain}.get(restore_error)
    seen = [0]

    def restore(dst, old):
        if dst is target:
            seen[0] += 1
            if restore_error != "shadow_retry" or seen[0] == 1:
                raise RuntimeError("restore failed")
        return copy(dst, old)

    monkeypatch.setattr(torch.ops.aten.copy_, "default", restore)
    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.graph_device = torch.device("cpu")
        state.capture_stream = Mock()
        state.graphs[1] = g.SimpleNamespace(refresh=g._RefreshPlan())
        state._signature = lambda device: tuple(p._version for p in model.parameters())
        state.graph_signature = state._signature(None)
        with pytest.raises(RuntimeError, match="late failure") as caught:
            lease.swap_weights_inplace(new)
        if restore_error in ("shadow", "weight"):
            assert str(caught.value.__cause__) == "restore failed"
            assert seen[0] == 2
            assert not state.graphs and state.graph_signature is None
            assert state._corrupt_weights and lease.stats()["graph_invalidations"] == 1
        else:
            assert caught.value.__cause__ is None
            if restore_error == "shadow_retry":
                assert seen[0] == 2
            assert state.graphs and state.graph_signature == state._signature(None)
            assert not state._corrupt_weights and lease.stats()["graph_invalidations"] == 0
            assert all(torch.equal(before[k], v) for k, v in _weights(model).items())
        assert m._w1_bf16_shadow is m.w1._gmoe_bf16_shadow is s1
        assert m._w2_bf16_shadow is s2 and not hasattr(m.w2, "_gmoe_bf16_shadow")
        assert torch.all(s1 == 1)
        a, b = m._get_valid_bf16_shadows(m.w1.device, torch.bfloat16)
        if restore_error == "shadow":
            assert torch.all(s2 == 16)
            assert a is b is None
        else:
            assert torch.all(s2 == 2)
            assert a is s1 and b is s2


def test_swap_guards_and_stem_reset(upstream):
    ev, models = upstream
    model = tiny(models)
    state_dict = _weights(model)
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        state = lease.state
        for part in (model, model.stem):
            part.train()
            with pytest.raises(RuntimeError, match="eval"):
                lease.swap_weights_inplace(state_dict)
            model.eval()
            with part.register_forward_hook(lambda *args: None), pytest.raises(RuntimeError, match="hooks"):
                lease.swap_weights_inplace(state_dict)
        with state._lifetime.call(state), pytest.raises(RuntimeError, match="inflight"):
            lease.swap_weights_inplace(state_dict)
        with g.belady_stem_cache(ev):
            video = g.SimpleNamespace(_use_device_frame_ring=False, _use_rgb_stem_cache=True,
                                      _stem_cache=None, _stem_cache_capacity=64, _pinned_prompt_indices=(0,),
                                      n_frames=30, chunk_n=1, replay_mem_map=None)
            cfg = ev.SlidingWindowConfig(window_size=24, img_size=64, mem_policy="spread", stream_spread_v2=True)
            ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
            ev._StreamingVideoRunner._ensure_video_caches_for_adapter(video, ad)
            cache = video._stem_cache
            val = torch.ones(2)
            cache.put_triplet("rgb", 0, val, val, val)
            assert cache.has_frame("rgb", 0)
            state.views.append(object())
            state.signature = state.weights = state.eager_signature = object()
            state.eager_filters[1] = state.spatial_filters[1] = object()
            lease.swap_weights_inplace(state_dict)
            assert not cache.has_frame("rgb", 0) and not cache.slabs
        assert not state.views and not state.eager_filters and not state.spatial_filters
        assert state.signature is state.weights is state.eager_signature is None
    with pytest.raises(RuntimeError, match="closed"):
        lease.swap_weights_inplace(state_dict)
    with pytest.raises(RuntimeError, match="retired"):
        state.swap_weights_inplace(state_dict)


def test_swap_overlap_and_partial_copy_rollback(upstream, monkeypatch):
    model = _swap_model()
    model.register_buffer("overlap", torch.zeros(1).expand(3))
    with g._Lease(g._RGBWindows(model)) as lease:
        with pytest.raises(RuntimeError, match="overlap"):
            lease.swap_weights_inplace(_weights(model))
        del model.overlap
        before = _weights(model)
        new = {k: v + 1 for k, v in before.items()}
        copy = torch.Tensor.copy_

        def fail(t, *args, **kwargs):
            result = copy(t, *args, **kwargs)
            if t is model.gain:
                raise RuntimeError("partial copy")
            return result

        monkeypatch.setattr(torch.Tensor, "copy_", fail)
        with pytest.raises(RuntimeError, match="partial"):
            lease.swap_weights_inplace(new)
        assert not lease.state._swap_intervals
        assert all(torch.equal(before[k], v) for k, v in _weights(model).items())


@torch.no_grad()
def test_swap_refresh_shared_filters_and_rollback(upstream, monkeypatch):
    from second_opt.vos.hyena_nd import HyenaND3D
    import threading

    from second_opt.vos.gmoe.layers import RoutedExperts

    model = _swap_model()
    model.experts = RoutedExperts(2, 8, 16).eval()
    model.experts.refresh_bf16_shadows_from_weights()
    shadow = model.experts._w1_bf16_shadow
    mx = model.mx = HyenaND3D(64, film_mode="none", backend="pytorch",
                              spatial_temporal_mode="2d_plus_1d_bidir").eval()
    plans = [g._RefreshPlan(), g._RefreshPlan()]
    spatial = {}
    for plan in plans:
        cache = g._SpatialFilters(mx, spatial, Counter(), plan)
        with g.patch.object(mx, "_eval_filter_cache", cache):
            mx(torch.randn(1, 4, 8, 8, 64))
        assert plan.filters[0][1][:4] == ("2d1d", 4, 8, 8)
    hw = plans[0].filters[0][2][0]
    assert hw is plans[1].filters[0][2][0]
    calls = Counter()

    def khat(k, n):
        calls["g28c"] += 1
        return k + n, k - n

    def tc(k, h, w, n):
        calls["g29"] += 1
        return k + h, k.sum(0)

    kf = torch.zeros(1)
    side = {id(kf): object()}
    provider = g.SimpleNamespace(g28c=g.SimpleNamespace(compute_khat=khat),
                                 g29=g.SimpleNamespace(build_kf_hat_general=tc, _LOCK=threading.Lock(),
                                                       _EVAL_KF_TC_SIDE=side),
                                 cudnn_fp8_sdpa_probe=None)
    monkeypatch.setattr(g, "_providers", lambda: provider)
    with torch.inference_mode():
        g._scaled_linear(model.stem, [], Counter(), plans[0])
        spectrum = torch.fft.rfft2(hw.float(), s=(144, 144))
        packed = khat(hw, 144)
        pair = tc(hw, 7, 7, 128)
    calls.clear()
    for plan in plans:
        plan.exact[hw] = spectrum
        plan.g28c.append((hw, 144, packed))
        plan.g29.append((kf, hw, 7, 7, 128, pair))
    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.graphs = {i: g.SimpleNamespace(refresh=p) for i, p in enumerate(plans)}
        new = _weights(model)
        new["stem.weight"].mul_(2)
        new["experts.w1"].mul_(2)
        new["mx.kernel_gen.out_linear.weight"].mul_(2)
        tensors = [shadow, *model.parameters(), *model.buffers(),
                   *(t for p in plans for tree in p.destinations() for t in g._leaves(tree))]
        ptrs = [t.data_ptr() for t in tensors]
        before = [t.clone() for t in tensors]
        with g.patch.object(provider.g29, "build_kf_hat_general", side_effect=RuntimeError("late failure")):
            with pytest.raises(RuntimeError, match="late failure"):
                lease.swap_weights_inplace(new)
        assert all(torch.equal(t.float(), old.float()) if t.dtype == torch.float8_e4m3fn else torch.equal(t, old)
                   for t, old in zip(tensors, before, strict=True))
        calls.clear()
        old_hw = hw.clone()
        lease.swap_weights_inplace(new)
        assert calls == {"g28c": 1, "g29": 1} and not side
        assert model.experts._w1_bf16_shadow is shadow
        assert torch.equal(shadow, new["experts.w1"].bfloat16())
        assert not torch.equal(old_hw, hw)
        assert torch.equal(spectrum, torch.fft.rfft2(hw.float(), s=(144, 144)))
        assert torch.equal(packed[0], hw + 144) and torch.equal(packed[1], hw - 144)
        assert torch.equal(pair[0], hw + 7) and torch.equal(pair[1], hw.sum(0))
        assert all(torch.equal(a.float(), b.float()) for a, b in
                   zip(plans[0].linear[0][1], g._pack_linear(model.stem), strict=True))
        assert ptrs == [t.data_ptr() for t in tensors]


@pytest.mark.parametrize("mode", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("size,tta", [(1024, False), (1152, False), (1024, True), (768, False)])
def test_soup_swap_matches_cold_graphs(soup, mode, size, tta):
    ev, model = soup
    g29 = g._providers().g29
    existing = set(g29._EVAL_KF_TC_SIDE)
    original = _weights(model)
    new = dict(original)
    for name, tensor in original.items():
        if name.endswith(("kernel_gen.out_linear.weight", "temporal_kernel.out_linear.weight", "experts.w1")):
            new[name] = tensor * 0.875
    assert any(new[k] is not v for k, v in original.items())
    runs = [g._window(ev, model, 8, size, n, tta)[1] for n in ((1, 4) if tta else (1,))]
    install = g.install_pr2i_w24_streaming_eval_accel
    try:
        with install(model, mode=mode, window=8, max_graph_vram_gib=128.) as lease:
            for run in runs:
                run()
            before = lease.stats()
            assert before["captures"] == (4 if tta else 1)
            lease.swap_weights_inplace(new)
            actual = [run() for run in runs]
            assert lease.stats()["captures"] == before["captures"]
            assert lease.stats()["graph_invalidations"] == 0
            assert set(g29._EVAL_KF_TC_SIDE) <= existing
        with install(model, mode=mode, window=8, max_graph_vram_gib=128.) as cold:
            for run, result in zip(runs, actual, strict=True):
                ref = run()
                g._parity(ref, result)
                for a, b in zip(ref, result, strict=True):
                    if a is not None:
                        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
            assert cold.stats()["captures"] == before["captures"]
    finally:
        with torch.no_grad():
            for name, dst in (*model.named_parameters(), *model.named_buffers()):
                dst.copy_(original[name])
            for module in model.modules():
                if hasattr(module, "refresh_bf16_shadows_from_weights"):
                    module.refresh_bf16_shadows_from_weights()
    assert set(g29._EVAL_KF_TC_SIDE) <= existing


@torch.no_grad()
def test_swap_nvsubq_raw_bundle_and_stream_signature(upstream, monkeypatch):
    from second_opt.vos.hyena_nd import HyenaND3D
    from unittest.mock import Mock

    model = _swap_model()
    mx = model.mx = HyenaND3D(64, film_mode="none", backend="pytorch",
                              spatial_temporal_mode="2d_plus_1d_bidir").eval()
    key = ("2d1d", 4, 8, 8, False, False, True, 16, "cpu", None, torch.float32)
    value = g._build_filter(mx, key, (None, None, ("nvsubq_kf",)))
    hw, temporal, (_, _, (kf, shortcut, *_)) = value
    assert shortcut.data_ptr() == mx.shortcut.data_ptr()
    plan = g._RefreshPlan()
    plan.filters.append((mx, key, value))
    plan.record_g29(kf, hw.clone(), temporal.clone())
    assert plan.g29.pop()[:5] == (kf, hw, 7, 7, 16)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: g.nullcontext())
    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.capture_stream = Mock()
        state.graph_device = torch.device("cpu")
        state._signature = lambda dev: tuple(p._version for p in model.parameters())
        state.graph_signature = state._signature(None)
        state.graphs[1] = g.SimpleNamespace(refresh=plan)
        new = _weights(model)
        new["mx.kernel_gen.out_linear.weight"].zero_()
        new["mx.shortcut"].add_(1)
        old = kf.clone()
        prior_version = mx.shortcut._version
        lease.swap_weights_inplace(new)
        assert state.capture_stream.synchronize.call_count == 2
        assert state.graph_signature == state._signature(None)
        assert mx.shortcut._version == prior_version + 1
        assert not torch.equal(kf, old)
        assert all(torch.equal(a, b) for a, b in zip(g._leaves(value),
                                                     g._leaves(g._build_filter(mx, key, value)), strict=True))


@pytest.mark.parametrize("reason", ["invalidate_bf16", "invalidate_eval_cache"])
def test_swap_refreshes_invalidated_shadows_with_resident_graphs(upstream, monkeypatch, reason):
    from unittest.mock import Mock

    model = _expert_model()
    m = model.experts
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    p1, p2 = s1.data_ptr(), s2.data_ptr()
    before = _weights(model)
    new = {k: v + 14 for k, v in before.items()}
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: g.nullcontext())

    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.graph_device = torch.device("cpu")
        state.capture_stream = Mock()
        state.graphs[1] = g.SimpleNamespace(refresh=g._RefreshPlan())
        state._signature = lambda dev: tuple(p._version for p in model.parameters())
        state.graph_signature = state._signature(None)

        if reason == "invalidate_bf16":
            m.invalidate_bf16_shadows()
        else:
            m.invalidate_eval_filter_cache()

        assert not m._bf16_shadow_valid
        assert m._get_valid_bf16_shadows(m.w1.device, torch.bfloat16) == (None, None)

        # Failed swap (reallocation OR in-place set_() storage swap) rolls back cleanly, restoring
        # exact original storage address, original values, and invalid flag.
        real_refresh = m.refresh_bf16_shadows_from_weights

        def reallocate():
            m._w1_bf16_shadow = None
            real_refresh()

        def swap_storage():
            s1.set_(torch.empty_like(s1))
            real_refresh()

        for fault in (reallocate, swap_storage):
            with g.patch.object(m, "refresh_bf16_shadows_from_weights", fault):
                with pytest.raises(RuntimeError, match="shadow storage changed"):
                    lease.swap_weights_inplace(new)
            assert all(torch.equal(before[k], v) for k, v in _weights(model).items())
            assert m._w1_bf16_shadow is s1 and m._w2_bf16_shadow is s2
            assert s1.data_ptr() == p1 and s2.data_ptr() == p2
            assert torch.all(s1 == 1) and torch.all(s2 == 2)
            assert not m._bf16_shadow_valid and not state._corrupt_weights

        # Successful swap refreshes resident captured shadow storage in place with zero invalidations.
        lease.swap_weights_inplace(new)
        assert lease.stats()["graph_invalidations"] == 0
        assert state.graph_signature == state._signature(None)
        assert m._w1_bf16_shadow is s1 and m._w2_bf16_shadow is s2
        assert s1.data_ptr() == p1 and s2.data_ptr() == p2
        assert torch.all(m.w1 == 15) and torch.all(m.w2 == 16)
        assert torch.all(s1 == 15) and torch.all(s2 == 16)
        assert m._get_valid_bf16_shadows(m.w1.device, torch.bfloat16) == (s1, s2)


@pytest.mark.parametrize("with_graphs", [True, False])
def test_incomplete_rollback_blocks_replay_until_recovery_swap(upstream, monkeypatch, with_graphs):
    from unittest.mock import Mock

    model = _expert_model()
    m = model.experts
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    before = _weights(model)
    new = {k: v + 14 for k, v in before.items()}
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: g.nullcontext())

    copy = torch.ops.aten.copy_.default
    target = s2 if with_graphs else model.gain

    def fail_before_copy(dst, old):
        if dst is target:
            raise RuntimeError("hard restore failure")
        return copy(dst, old)

    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        if with_graphs:
            state.graph_device = torch.device("cpu")
            state.capture_stream = Mock()
            state.graphs[1] = g.SimpleNamespace(refresh=g._RefreshPlan())
            state._signature = lambda dev: tuple(p._version for p in model.parameters())
            state.graph_signature = state._signature(None)
            fault_ctx = g.patch.object(g, "_refresh_graphs", Mock(side_effect=RuntimeError("late failure")))
        else:
            fault_ctx = g.patch.object(m, "refresh_bf16_shadows_from_weights",
                                       Mock(side_effect=RuntimeError("late failure")))

        with (fault_ctx,
              g.patch.object(torch.ops.aten.copy_, "default", fail_before_copy),
              pytest.raises(RuntimeError, match="late failure") as caught):
            lease.swap_weights_inplace(new)
        assert str(caught.value.__cause__) == "hard restore failure"
        assert state._corrupt_weights
        assert not state.graphs and state.graph_signature is None
        assert lease.stats()["graph_invalidations"] == (1 if with_graphs else 0)
        with pytest.raises(RuntimeError, match="corrupted"):
            state.forward(torch.empty(1), torch.empty(1))

        # A clean subsequent swap overwrites all parameters and clears the corruption flag.
        lease.swap_weights_inplace(new)
        assert not state._corrupt_weights
        assert all(torch.equal(new[k], v) for k, v in _weights(model).items())


@pytest.mark.parametrize("fault", ["stream_enter", "keyboard_interrupt", "resize_relocate"])
def test_swap_rollback_interrupt_stream_and_resize_invalidate_graphs(upstream, monkeypatch, fault):
    from unittest.mock import Mock

    model = _expert_model()
    m = model.experts
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    p1 = s1.data_ptr()
    before = _weights(model)
    new = {k: v + 14 for k, v in before.items()}
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: g.nullcontext())

    stream_calls = [0]

    def guarded_stream(s):
        stream_calls[0] += 1
        if fault == "stream_enter" and stream_calls[0] == 3:
            raise RuntimeError("stream enter failed during rollback")
        return g.nullcontext()

    monkeypatch.setattr(torch.cuda, "stream", guarded_stream)

    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.graph_device = torch.device("cpu")
        state.capture_stream = Mock()
        state.graphs[1] = g.SimpleNamespace(refresh=g._RefreshPlan())
        state.graphs[2] = g.SimpleNamespace(refresh=g._RefreshPlan())
        state._signature = lambda dev: tuple(p._version for p in model.parameters())
        state.graph_signature = state._signature(None)

        if fault == "stream_enter":
            with (g.patch.object(g, "_refresh_graphs", Mock(side_effect=RuntimeError("late failure"))),
                  pytest.raises(RuntimeError, match="stream enter failed")):
                lease.swap_weights_inplace(new)
        elif fault == "keyboard_interrupt":
            copy = torch.ops.aten.copy_.default

            def interrupt_copy(dst, old):
                if dst is s2:
                    raise KeyboardInterrupt("user interrupt")
                return copy(dst, old)

            with (g.patch.object(g, "_refresh_graphs", Mock(side_effect=RuntimeError("late failure"))),
                  g.patch.object(torch.ops.aten.copy_, "default", interrupt_copy),
                  pytest.raises(KeyboardInterrupt, match="user interrupt")):
                lease.swap_weights_inplace(new)
        else:
            orig_shape = tuple(s1.shape)

            def relocate_via_resize():
                # Grow significantly so CPU allocator relocates the backing buffer, then shrink back.
                s1.resize_((1 << 18,))
                s1.resize_(orig_shape)
                assert s1.data_ptr() != p1
                s1.copy_(m.w1.data)
                s2.copy_(m.w2.data)
                m.mark_bf16_shadows_valid()

            with (g.patch.object(m, "refresh_bf16_shadows_from_weights", relocate_via_resize),
                  pytest.raises(RuntimeError, match="shadow storage changed") as caught):
                lease.swap_weights_inplace(new)
            assert "relocated" in str(caught.value.__cause__)

        assert state._corrupt_weights
        assert not state.graphs and state.graph_signature is None
        assert lease.stats()["graph_invalidations"] == 1

    # Corruption persists across lease close and reinstall until a clean recovery swap succeeds.
    with g._Lease(g._RGBWindows(model)) as reopened:
        assert reopened.state._corrupt_weights
        with pytest.raises(RuntimeError, match="corrupted"):
            reopened.state.forward(torch.empty(1), torch.empty(1))
        # Recovery failure during _clear_weight_caches keeps corruption quarantined.
        with (g.patch.object(reopened.state, "_clear_weight_caches", Mock(side_effect=RuntimeError("drain fail"))),
              pytest.raises(RuntimeError, match="drain fail")):
            reopened.swap_weights_inplace(new)
        assert reopened.state._corrupt_weights
        # Clean recovery swap clears the quarantine.
        reopened.swap_weights_inplace(new)
        assert not reopened.state._corrupt_weights
        assert all(torch.equal(new[k], v) for k, v in _weights(model).items())


def test_corrupt_quarantine_persists_across_install_reinstall_on_real_model(upstream, monkeypatch):
    from unittest.mock import Mock

    _, models = upstream
    model = tiny(models).eval()
    before = _weights(model)
    new = {k: (v + 1 if v.is_floating_point() else v.clone()) for k, v in before.items()}
    target = next(p for p in model.parameters() if p.is_floating_point() and p.numel())
    copy = torch.ops.aten.copy_.default

    def fail_before_copy(dst, old):
        if dst is target:
            raise RuntimeError("hard weight restore fail")
        return copy(dst, old)

    with g.install_pr2i_w24_streaming_eval_accel(model) as first:
        with (g.patch.object(first.state, "_clear_weight_caches", Mock(side_effect=RuntimeError("late fail"))),
              g.patch.object(torch.ops.aten.copy_, "default", fail_before_copy),
              pytest.raises(RuntimeError, match="late fail")):
            first.swap_weights_inplace(new)
        assert first.state._corrupt_weights

    # Reinstalling a fresh lease on the same model must still block model(...) (eager & compiled) until clean recovery swap.
    frames = torch.randn(1, 2, 3, 64, 64)
    pm = torch.ones(1, 1, 64, 64)
    with g.install_pr2i_w24_streaming_eval_accel(model) as second:
        assert second.state._corrupt_weights
        with pytest.raises(RuntimeError, match="corrupted"):
            model(frames, pm)
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        with pytest.raises(RuntimeError, match="corrupted"):
            compiled(frames, pm)
        second.swap_weights_inplace(before)
        assert not second.state._corrupt_weights
        out = model(frames, pm)
        assert "mask_logits" in out
        out_c = compiled(frames, pm)
        assert "mask_logits" in out_c
        # Even a previously compiled fullgraph=True model is invalidated and blocked if corruption strikes later.
        with (g.patch.object(second.state, "_clear_weight_caches", Mock(side_effect=RuntimeError("late fail 2"))),
              g.patch.object(torch.ops.aten.copy_, "default", fail_before_copy),
              pytest.raises(RuntimeError, match="late fail 2")):
            second.swap_weights_inplace(new)
        with pytest.raises(RuntimeError, match="corrupted"):
            compiled(frames, pm)
        second.swap_weights_inplace(before)
        assert "mask_logits" in compiled(frames, pm)


def test_swap_concurrent_lease_close_no_lock_inversion(upstream):
    """Run 2-thread swap + lease.close() deadlock test in a subprocess with an enforceable timeout."""
    import os
    import subprocess
    import sys

    code = """
import threading
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 as g

model = torch.nn.Module()
model.stem = torch.nn.Linear(4, 2, bias=False).half()
model.register_buffer("gain", torch.tensor(1.))
model.eval()
before = {n: t.detach().clone() for n, t in (*model.named_parameters(), *model.named_buffers())}
new = {k: v + 1 for k, v in before.items()}
state = g._RGBWindows(model)
entered_clear, close_holds_install = threading.Event(), threading.Event()
real_clear = state._clear_weight_caches

def slow_clear():
    entered_clear.set()
    assert close_holds_install.wait(5)
    real_clear()

state._clear_weight_caches = slow_clear
errors = []
with g._Lease(state) as l1, g._Lease(state) as l2:
    def do_swap():
        try:
            l1.swap_weights_inplace(new)
        except BaseException as exc:
            errors.append(exc)

    def do_close():
        try:
            assert entered_clear.wait(5)
            with g._INSTALL_LOCK:
                close_holds_install.set()
                l2.close()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=do_swap, daemon=True)
    t2 = threading.Thread(target=do_close, daemon=True)
    t1.start()
    t2.start()
    t1.join(5)
    t2.join(5)
    assert not t1.is_alive() and not t2.is_alive(), "deadlock detected"
    assert not errors, errors
    assert all(torch.equal(new[k], v) for k, v in (*model.named_parameters(), *model.named_buffers()))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-c", code], env=env, timeout=15, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_corrupt_recovery_interrupt_cannot_clear_quarantine(upstream, monkeypatch):
    """Write-ahead quarantine is active before first copy and stays set across any interrupt."""
    from unittest.mock import Mock

    model = _swap_model()
    before = _weights(model)
    new = {k: v + 2 for k, v in before.items()}
    state = g._RGBWindows(model)
    flag = g._corrupt_flag(model)
    assert flag is state._lifetime._corrupt

    # Verify WAL quarantine is already True before the very first weight copy runs.
    seen_wal = []
    real_copy = torch.Tensor.copy_

    def check_wal(t, *args, **kwargs):
        if t is model.stem.weight:
            seen_wal.append(flag.corrupt)
        return real_copy(t, *args, **kwargs)

    with g._Lease(state) as lease:
        with g.patch.object(torch.Tensor, "copy_", check_wal):
            lease.swap_weights_inplace(new)
        assert seen_wal == [True] and not flag.corrupt

        # Interrupt inside _signature during rollback keeps quarantine True and drops graphs.
        state.graph_device = torch.device("cpu")
        state.capture_stream = Mock()
        state.graphs[1] = g.SimpleNamespace(refresh=g._RefreshPlan())
        sig_calls = [0]

        def interrupt_sig(dev):
            sig_calls[0] += 1
            if sig_calls[0] == 2:
                raise KeyboardInterrupt("sigint in signature")
            return tuple(p._version for p in model.parameters())

        state._signature = interrupt_sig
        state.graph_signature = tuple(p._version for p in model.parameters())
        monkeypatch.setattr(torch.cuda, "stream", lambda s: g.nullcontext())
        monkeypatch.setattr(torch.cuda, "synchronize", Mock())
        monkeypatch.setattr(torch, "autocast", lambda *a, **kw: g.nullcontext())
        with (g.patch.object(g, "_refresh_graphs", Mock(side_effect=RuntimeError("late fail"))),
              pytest.raises(KeyboardInterrupt, match="sigint in signature")):
            lease.swap_weights_inplace(before)
        assert state._corrupt_weights and state._lifetime.corrupt_weights
        assert not state.graphs and state.graph_signature is None

        # Interrupting a recovery swap inside try: must never release quarantine.
        with (g.patch.object(state, "_clear_weight_caches", Mock(side_effect=KeyboardInterrupt("sigint"))),
              pytest.raises(KeyboardInterrupt, match="sigint")):
            lease.swap_weights_inplace(new)
        assert state._corrupt_weights and state._lifetime.corrupt_weights
        # Clean recovery swap clears the single shared flag in else:.
        lease.swap_weights_inplace(new)
        assert not state._corrupt_weights and not state._lifetime.corrupt_weights


def test_corrupt_flag_handles_non_weakref_unhashable_and_gc(upstream):
    import gc
    from types import SimpleNamespace

    # Non-weakrefable stub (like test_run_g63a_eval_vos_streaming's SimpleNamespace) works & shares flag.
    stub = SimpleNamespace(stem=object())
    s1 = g._RGBWindows(stub)
    s2 = g._RGBWindows(stub)
    assert s1._lifetime._corrupt is s2._lifetime._corrupt

    # Unhashable nn.Module subclass works without invoking __hash__/__eq__ or mutating vars(model), and GCs cleanly.
    class UnhashableModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = torch.nn.Linear(2, 2, bias=False)

        def __eq__(self, other):
            raise AssertionError("__eq__ must not be called")

        __hash__ = None

    m = UnhashableModule().eval()
    mid = id(m)
    before_keys = set(vars(m))
    f1 = g._corrupt_flag(m)
    assert g._corrupt_flag(m) is f1
    assert set(vars(m)) == before_keys
    assert mid in g._CORRUPT_FLAGS
    del f1, m
    gc.collect()
    assert mid not in g._CORRUPT_FLAGS


@pytest.mark.parametrize("bad", ["missing_w1", "missing_w2", "dtype", "noncontig", "overlap", "plan_overlap"])
def test_swap_rejects_corrupted_captured_shadows_before_mutation(upstream, monkeypatch, bad):
    from unittest.mock import Mock

    model = _expert_model()
    m = model.experts
    plan = g._RefreshPlan()
    if bad == "plan_overlap":
        plan.exact[torch.zeros(1)] = m._w1_bf16_shadow.view(-1)[:4]
    else:
        m.invalidate_bf16_shadows()
    if bad == "missing_w1":
        m._w1_bf16_shadow = None
    elif bad == "missing_w2":
        m._w2_bf16_shadow = None
    elif bad == "dtype":
        m._w1_bf16_shadow = m._w1_bf16_shadow.half()
    elif bad == "noncontig":
        m._w1_bf16_shadow = m._w1_bf16_shadow.transpose(-1, -2).contiguous().transpose(-1, -2)
        assert not m._w1_bf16_shadow.is_contiguous()
    elif bad == "overlap":
        flat = torch.zeros(max(m.w1.numel(), m.w2.numel()), dtype=torch.bfloat16)
        m._w1_bf16_shadow = flat[:m.w1.numel()].view_as(m.w1)
        m._w2_bf16_shadow = flat[:m.w2.numel()].view_as(m.w2)
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    before = _weights(model)
    new = {k: v + 14 for k, v in before.items()}
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())

    with g._Lease(g._RGBWindows(model)) as lease:
        state = lease.state
        state.graph_device = torch.device("cpu")
        state.capture_stream = Mock()
        state.graphs[1] = g.SimpleNamespace(refresh=plan)
        state._signature = lambda dev: tuple(p._version for p in model.parameters())
        state.graph_signature = state._signature(None)
        with pytest.raises(RuntimeError, match="shadow"):
            lease.swap_weights_inplace(new)
        assert all(torch.equal(before[k], v) for k, v in _weights(model).items())
        assert m._w1_bf16_shadow is s1 and m._w2_bf16_shadow is s2
        assert m._bf16_shadow_valid == (bad == "plan_overlap")


def test_signature_and_pins_track_expert_shadows(upstream, monkeypatch):
    model = _expert_model()
    model.blocks = torch.nn.ModuleList()
    m = model.experts
    s1, s2 = m._w1_bf16_shadow, m._w2_bf16_shadow
    pins = []
    g._pin_runtime_caches(model, pins)
    assert any(t is s1 for t in pins) and any(t is s2 for t in pins)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: g.SimpleNamespace(cuda_stream=1))
    state = g._RGBWindows(model)
    sig0 = state._signature(torch.device("cpu"))
    m.invalidate_bf16_shadows()
    assert state._signature(torch.device("cpu")) == sig0
    m._w1_bf16_shadow = None
    assert state._signature(torch.device("cpu")) != sig0
    m._w1_bf16_shadow = s1
    assert state._signature(torch.device("cpu")) == sig0
    m._w1_bf16_shadow = s1.half()
    assert state._signature(torch.device("cpu")) != sig0


def _strict_cpu_graphs(monkeypatch, state):
    from contextlib import nullcontext
    from types import SimpleNamespace

    class Plan(g._Replay):
        def __init__(self, owner, inputs, call, attached):
            assert attached and call.n == 1
            self._capture_inputs(inputs)
            self.refresh = g._RefreshPlan()
            self.pins = []
            self.calls = {"g26_qkv": 4}
            self.outputs = {}
            self.graph = SimpleNamespace(replay=self.compute)

        def compute(self):
            x = self.inputs
            self.outputs["mask_logits"] = (x["f4_rgb"][:, -1:] + x["prompt"][:, None, :, :1, :1]
                                           + x["rgb"][:, -1:, :1, :1, :1])

    monkeypatch.setattr(g, "_Replay", Plan)
    monkeypatch.setattr(g, "_cuda_eval", lambda x: True)
    monkeypatch.setattr(g, "_engines", lambda *a, **k: nullcontext())
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda **kw: [])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(state, "eligible", lambda: True)
    monkeypatch.setattr(state, "_signature", lambda device: ("stock",))
    monkeypatch.setattr(state, "run_model", lambda *a, **kw: "eager")


@pytest.mark.parametrize("w", [8, 16, 24])
def test_g83_strict_dispatch_and_freeze(upstream, monkeypatch, w):
    model = tiny(upstream[1])
    with g.install_pr2i_w24_streaming_eval_accel(
            model, strict_graphs=True, window=w, allow_cuda_graphs=True, max_graph_batch=3,
            strict_sides=(1024, 1152), max_graphs=6, max_graph_vram_gib=128.) as lease, torch.inference_mode():
        state = lease.state
        _strict_cpu_graphs(monkeypatch, state)

        def run(side=1024, b=1, t=w, n=1, transpose=False):
            x = torch.empty((b, t, 3, side, side), device="meta")
            mask = torch.empty(b, 1, side, side, device="meta")
            stem = {k: torch.empty(b, t, 1, 1, 1, device="meta") for k in g._TRIPLET}
            stem["f2_rgb"] = torch.empty(b, n, 1, 1, 1, device="meta")
            return model(x.transpose(-1, -2) if transpose else x, mask,
                         query_only_last_n=n, cached_rgb_stem=stem)

        for t in range(2, w):
            assert run(t=t) == "eager"
        assert run(n=4) == "eager"
        assert not state.graphs
        for b in (1, 2, 3):
            for s in (1024, 1152):
                assert run(s, b)["mask_logits"].shape == (b, 1, 1, 1, 1)
                assert run(s, b)
        assert run(b=8) == run(b=8, t=2) == "eager"
        before = lease.stats()
        assert before["captures"] == before["graph_hits"] == 6
        assert before["by_shape"][f"1024/8/{w}/1"]["eager_batch_cap"] == 1
        assert before["by_shape"]["1024/8/2/1"]["prefix"] == 1
        assert before["prefix_skips"] == w - 2 and not before["vram_cap_tripped"]
        assert not before.get("g29_fft") and not before.get("fp8_sdpa") and not before.get("g28c_fft")
        lease.freeze_admission()
        assert run(transpose=True) == "eager" and run()
        after = lease.stats()
        assert before["resident_keys"] == after["resident_keys"]
        assert after["by_shape"][f"1024/1/{w}/1"]["eager_frozen"] == 1
        assert after["captures"] == 6 and after["graph_hits"] == 7
        monkeypatch.setattr(state, "_signature", lambda device: ("changed",))
        assert run() == "eager"
        assert lease.stats()["graph_invalidations"] == 1 and not state.graphs
    assert lease.stats()["retained_graphs"] == 0


def test_g83_policy_exclusions_and_reservations(upstream, monkeypatch):
    model = tiny(upstream[1])
    for opts in (dict(strict_graphs=1), dict(share_video_stem="no"), dict(strict_sides=(512,)),
                 dict(strict_sides=(640, 640)), dict(strict_graphs=True, enable_g1_streaming=True,
                                                     enable_triton_objbank=True, enable_objbank_suffix=True)):
        with pytest.raises((TypeError, ValueError)):
            g.install_pr2i_w24_streaming_eval_accel(model, **opts)
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        assert "by_shape" not in lease.stats() and "strict_graphs" not in lease.stats()
        with pytest.raises(ValueError, match="conflicting"):
            g.install_pr2i_w24_streaming_eval_accel(model, strict_graphs=True)

    def inputs(b):
        return dict(rgb=torch.empty(b, 24, 3, 1024, 1024, device="meta"))

    with g.install_pr2i_w24_streaming_eval_accel(model, strict_graphs=True, strict_sides=(1024, 1152),
                                                 max_graph_batch=8, max_graphs=4) as lease:
        s = lease.state
        assert s._strict_refusal(inputs(4)) == "reserved_slots"
        assert s._can_capture(inputs(2))
        s.max_graph_vram_gib = .01
        assert s._strict_refusal(inputs(1)) == "vram_budget"
        assert not s.vram_cap_tripped
        s.allow_cuda_graphs = False
        assert not s._can_capture(inputs(1))
    with g.install_pr2i_w24_streaming_eval_accel(model, strict_graphs=True, mode="fp8_fast") as lease:
        assert not lease.state.strict_graphs


def test_g83_640_private_refresh(upstream, monkeypatch):
    from types import SimpleNamespace

    mx = object()
    model = SimpleNamespace(config=SimpleNamespace(patch_size=16), blocks=[SimpleNamespace(kind="H", mixer=mx)])
    plan = g._RefreshPlan()
    key = ("2d1d", 24, 40, 40, False, True, True, 64)
    value = (torch.ones(2), torch.ones(2), None)
    for spec in (None, ("nvsubq_kf", 64, (torch.ones(1),)), ("toep_w10", 64, torch.ones(1), torch.ones(1))):
        plan.filters = [(mx, key, (*value[:2], spec))]
        g._validate_640_filters(plan, model, 24)
    plan.filters = [(mx, key, (*value[:2], ("unknown",)))]
    with pytest.raises(RuntimeError, match="spectrum"):
        g._validate_640_filters(plan, model, 24)
    plan.filters = [(mx, key, value)]
    monkeypatch.setattr(g, "_build_filter", lambda *args: (torch.zeros(2), torch.zeros(2), None))
    ptr = value[0].data_ptr()
    g._refresh_graphs([plan])
    assert value[0].data_ptr() == ptr and not value[0].any()
    plan.exact[torch.ones(1)] = torch.ones(1)
    with pytest.raises(RuntimeError, match="640"):
        g._validate_640_filters(plan, model, 24)


def test_g83_640_stage_poison_and_restore(upstream, monkeypatch):
    ev, models = upstream
    model = tiny(models)
    klass = ev.SlidingWindowStreamingAdapter
    native = klass._run_model_batch
    seen = []

    def encode(x, *, include_f2):
        seen.append((x[:, 0, 0, 0, 0].tolist(), include_f2))
        return {k: x[:, :, :1, :1, :1].clone() + i for i, k in enumerate((*g._TRIPLET, "f2_rgb"))}

    monkeypatch.setattr(model, "encode_rgb_stem_2d", encode)
    cfg = ev.SlidingWindowConfig(img_size=640, window_size=2)
    adapters = [klass(model, cfg) for _ in range(2)]
    cache = ev._VideoRGBStemCache(pinned_indices=(0,))
    for ad in adapters:
        ad.attach_video_caches(stem_cache=cache)
    frames = torch.zeros(2, 2, 3, 640, 640)
    prompt = torch.zeros(2, 1, 640, 640)
    prompt[1].fill_(1)
    with g.install_pr2i_w24_streaming_eval_accel(
            model, strict_graphs=True, share_video_stem=True, window=2, strict_sides=(640,)) as lease:
        state = lease.state
        _strict_cpu_graphs(monkeypatch, state)

        def run(i):
            frames[:, 1].fill_(i)
            return adapters[0]._run_model_batch(frames, prompt, adapters=adapters, slice_to_n_new=True,
                                                window_frame_ids_batch=[[0, i], [0, i]])

        with pytest.raises(RuntimeError, match="test failure"), g.video_stem_scope(ev, state), torch.inference_mode():
            ml, ol, piou = run(1)
            assert ml.flatten().tolist() == [2., 3.] and ol.eq(6).all() and piou is None
            graph, = state.graphs.values()
            for data in graph.inputs.values():
                data.fill_(float("nan"))
            ml.fill_(-10)
            cache.clear_step_f2()
            result = run(2)[0]
            assert result.flatten().tolist() == [4., 5.]
            assert all(x.isfinite().all() for x in graph.inputs.values())
            assert all(graph.inputs[k].is_contiguous() for k in g._TRIPLET)
            assert ml.eq(-10).all() and cache.get_triplet("512", 0)[0].eq(0).all()
            assert seen == [([0., 1.], True), ([2.], True)]
            assert lease.stats()["direct_graph_stages"] == 1
            assert lease.stats()["stem_row_assembly_reuses"] == 2
            assert not state._lifetime.local.borrowing and state._lifetime.local.ticket is None
            with pytest.raises(RuntimeError, match="active video"):
                lease.swap_weights_inplace({})
            replay = graph.graph.replay
            monkeypatch.setattr(graph.graph, "replay", lambda: (_ for _ in ()).throw(ValueError("failed")))
            with pytest.raises(ValueError, match="failed"):
                run(3)
            assert state._lifetime.local.ticket is None and not state._lifetime.local.borrowing
            monkeypatch.setattr(graph.graph, "replay", replay)
            assert run(4)[0].flatten().tolist() == [8., 9.]
            assert result.flatten().tolist() == [4., 5.]
            raise RuntimeError("test failure")
        assert cache.has_frame("512", 4) and cache.has_f2("512", 4)
        assert not g._VIDEO_DISPATCHERS
        assert klass._run_model_batch is native


def test_g83_shared_native_multiview_parity(upstream, monkeypatch):
    ev, models = upstream
    torch.manual_seed(83)
    model = tiny(models)
    cfg = ev.SlidingWindowConfig(img_size=64, ms_img_size=80, window_size=4, tta="hflip_ms640",
                                 tta_fusion="hellinger", stream_native_640=True, dtype="float32")
    rgb, hi = [torch.randint(256, (2, 4, 3, s, s), dtype=torch.uint8) for s in (64, 80)]
    masks, masks_hi = [list(torch.rand(3, 1, s, s)) for s in (64, 80)]
    ids = [[0, 1, 2, 3]] * 3

    def run():
        ads = [ev.SlidingWindowStreamingAdapter(model, cfg) for _ in ids]
        caches = [ev._VideoRGBStemCache() for _ in range(2)]
        for i, ad in enumerate(ads):
            ad.attach_video_caches(stem_cache=caches[i // 2])
        out = ads[0]._forward_windows_tta_batch(
            [list(rgb[i]) for i in (0, 0, 1)], masks, adapters=ads, n_new=1, slice_to_n_new=True,
            windows_640_u8=[list(hi[i]) for i in (0, 0, 1)], prompts_640_f32=masks_hi,
            window_frame_ids_batch=ids)
        assert set(caches[0]._entries) == {"512", "512_hflip", "640", "640_hflip"}
        return out, [(c.hits, c.misses, {k: list(v) for k, v in c._lru.items()}) for c in caches]

    ref, lru = run()
    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        state = lease.state
        monkeypatch.setattr(g, "_STRICT_SIDES", (640, 64, 80))
        monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
        monkeypatch.setattr(state, "eligible", lambda: True)
        monkeypatch.setattr(state, "_signature", lambda device: ())
        with g.video_stem_scope(ev, state):
            got, actual_lru = run()
        assert actual_lru == lru and lease.stats()["stem_row_assembly_reuses"] == 4
        assert all(torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
                   if x is not None else y is None for x, y in zip(ref, got))


def test_g83_shared_overflow_and_missing_f2(upstream):
    ev, models = upstream
    model = tiny(models)
    cache = ev._VideoRGBStemCache(capacity=64, pinned_indices=(0, 1))
    ids = [tuple(range(i, i + 24)) for i in (0, 22, 44)]
    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True) as lease, torch.inference_mode():
        rgb = torch.zeros(3, 24, 3, 32, 32)
        rows = g._shared_stem_rows(lease.state, rgb, "512", [cache] * 3, ids)
        assert len(cache._entries["512"]) == 68 and cache.misses == 68 and cache.hits == 72
        assert "f2_rgb" in rows and lease.stats()["stem_row_assembly_reuses"] == 0
        cache.clear_step_f2()
        rows = g._shared_stem_rows(lease.state, rgb[:1], "512", [cache], [tuple(range(23)) + (68,)])
        assert len(cache._entries["512"]) == 64 and 23 not in cache._entries["512"]
        cache.clear_step_f2()
        assert "f2_rgb" not in g._shared_stem_rows(lease.state, rgb[:1], "512", [cache], [tuple(range(23)) + (68,)])


def test_g83_overflow_pressure_and_real_oom(upstream, monkeypatch):
    from contextlib import nullcontext

    class Frames:
        is_cuda = True
        device = "cuda:0"

        def size(self, dim):
            return (8, 24, 3, 1152, 1152)[dim]

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(g, "_engines", lambda *a, **kw: nullcontext())
    with g.install_pr2i_w24_streaming_eval_accel(tiny(upstream[1]), strict_graphs=True) as lease:
        s = lease.state
        s.graphs["resident"] = object()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100 << 30, 256 << 30))
        s._prepare_eager(Frames())
        assert s.graphs and not s.vram_cap_tripped
        calls = []

        def oom_once(*args, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("real allocation failure")
            return "retry"

        monkeypatch.setattr(s, "run_model", oom_once)
        assert s._eager(Frames(), None, {}) == "retry"
        assert not s.graphs and s.vram_cap_tripped and s.counters["graph_oom_fallbacks"] == 1
    with g.install_pr2i_w24_streaming_eval_accel(tiny(upstream[1]), strict_graphs=True) as lease:
        s = lease.state
        s.graphs["resident"] = object()
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 256 << 30))
        s._prepare_eager(Frames())
        assert not s.graphs and s.vram_cap_tripped and s.counters["graph_pressure_evictions"] == 1


def test_g83_640_exclusions_and_swap(upstream, monkeypatch):
    model = tiny(upstream[1])
    monkeypatch.setattr(type(model), "forward", lambda *a, **kw: "native")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: g.nullcontext())
    with g.install_pr2i_w24_streaming_eval_accel(model, strict_graphs=True, window=8) as lease:
        state = lease.state
        _strict_cpu_graphs(monkeypatch, state)
        before = _weights(model)
        changed = {k: v + .125 if v.is_floating_point() else v.clone() for k, v in before.items()}
        frames = torch.empty((1, 8, 3, 640, 640), device="meta")
        pm = torch.empty((1, 1, 640, 640), device="meta")
        cached = {k: torch.empty(1, 8, 1, 1, 1, device="meta") for k in g._TRIPLET}
        cached["f2_rgb"] = torch.empty(1, 1, 1, 1, 1, device="meta")

        def run(**kwargs):
            with torch.inference_mode():
                return model(frames, pm, **kwargs)

        assert run() == run(query_only_last_n=1) == run(cached_rgb_stem=cached, query_only_last_n=4) == "native"
        assert run(query_only_last_n=True, cached_rgb_stem=cached) == "native"
        with model.register_forward_pre_hook(lambda *a: None):
            assert run(query_only_last_n=1, cached_rgb_stem=cached) == "native"
        assert run(query_only_last_n=1, cached_rgb_stem=cached)
        graph, = state.graphs.values()
        lease.freeze_admission()
        for weights in (changed, before):
            lease.swap_weights_inplace(weights)
            assert run(query_only_last_n=1, cached_rgb_stem=cached)
            assert list(state.graphs.values()) == [graph]
        stats = lease.stats()
        assert stats["captures"] == 1 and stats["graph_hits"] == 2 and not stats["graph_invalidations"]
        assert stats["activation_generation"] == 2


@pytest.mark.parametrize("tta", ["none", "hflip_ms640"])
def test_g83_strict_history_parity(upstream, monkeypatch, tta):
    from types import SimpleNamespace

    ev, models = upstream
    torch.manual_seed(831)
    model = tiny(models)
    cfg = ev.SlidingWindowConfig(img_size=32, ms_img_size=48, window_size=4, tta=tta,
                                 tta_fusion="hellinger", stream_native_640=True, dtype="float32")
    rgb, hi = [torch.randint(256, (7, 3, side, side), dtype=torch.uint8) for side in (32, 48)]
    masks, masks_hi = [torch.rand(2, 1, side, side) for side in (32, 48)]

    def trajectory():
        video = SimpleNamespace(_stem_cache=None, _use_rgb_stem_cache=True, _use_device_frame_ring=False,
                                _stem_cache_capacity=64, _pinned_prompt_indices={0})
        ads = [ev.SlidingWindowStreamingAdapter(model, cfg) for _ in range(2)]
        for i, ad in enumerate(ads):
            ev._StreamingVideoRunner._ensure_video_caches_for_adapter(video, ad)
            ad.attach_video_caches(stem_cache=video._stem_cache)
            ad.reset(rgb[0], masks[i], frame_p_640_u8=hi[0], prompt_mask_p_640_f32=masks_hi[i])
        result = []
        for f in range(1, len(rgb)):
            rows = ads[0].step_chunk_group([(a, [rgb[f]], [f], [hi[f]]) for a in ads])
            for a, (ml, ol, infos) in zip(ads, rows):
                hist = a._history[-1]
                result.append((ml.contiguous().numpy().tobytes(), ol.contiguous().numpy().tobytes(),
                               json.dumps(infos, sort_keys=True), hist.frame_idx, hist.fed_pos,
                               hist.q_score.hex(), hist.occ_prob.hex(), hist.pred_area_in))
            video._stem_cache.clear_step_f2()
        return result, video._stem_cache.hits, video._stem_cache.misses

    expected = trajectory()
    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        monkeypatch.setattr(g, "_STRICT_SIDES", (640, 32, 48))
        monkeypatch.setattr(g, "_cuda_eval", lambda frames: True)
        monkeypatch.setattr(lease.state, "eligible", lambda: True)
        monkeypatch.setattr(lease.state, "_signature", lambda device: ())
        with g.video_stem_scope(ev, lease.state):
            assert trajectory() == expected
        assert lease.stats()["stem_row_assembly_reuses"] >= (3 if tta == "none" else 12)
        assert not g._VIDEO_DISPATCHERS


def test_g83_certifies_runner_and_tests():
    hashes = g.files_sha256()
    runner = g._MODULE.with_name("run_g63a_eval_vos_streaming.py")
    for key, path in (("runner", runner), ("runner_tests", Path(__file__).with_name("test_" + runner.name))):
        assert hashes[key] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("strict,count,limit,expected", [
    (False, 4, g._AUTO_VRAM, 48.), (False, 8, g._AUTO_VRAM, 48.), (False, 8, 72., 72.),
    (True, 4, g._AUTO_VRAM, 80.), (True, 5, g._AUTO_VRAM, 144.), (True, 8, g._AUTO_VRAM, 144.),
    (False, 4, None, None), (True, 4, None, None), (True, 8, None, None),
    (True, 8, 0., 0.), (True, 4, 64., 64.), (True, 8, 48., 48.),
])
def test_g83_direct_graph_budget(upstream, strict, count, limit, expected):
    model = tiny(upstream[1])
    kwargs = dict(strict_graphs=strict, max_graphs=count)
    if limit is not g._AUTO_VRAM:
        kwargs["max_graph_vram_gib"] = limit
    assert g._RGBWindows(model, **kwargs).max_graph_vram_gib == expected
    with g.install_pr2i_w24_streaming_eval_accel(model, **kwargs) as lease:
        assert lease.stats()["max_graph_vram_gib"] == expected
        with g.install_pr2i_w24_streaming_eval_accel(model, **dict(kwargs, max_graph_vram_gib=expected)) as other:
            assert other.state is lease.state


@pytest.mark.parametrize("stage", [True, False])
@pytest.mark.parametrize("mutation", ["clone", "negative_view", "offset", "neg_flag"])
def test_g83_stale_graph_inputs_retire_before_any_write(upstream, monkeypatch, stage, mutation):
    model = tiny(upstream[1])
    with g.install_pr2i_w24_streaming_eval_accel(
            model, strict_graphs=True, window=2, strict_sides=(640,)) as lease, torch.inference_mode():
        state = lease.state
        _strict_cpu_graphs(monkeypatch, state)
        x = torch.zeros(1, 2, 3, 640, 640)
        prompt = torch.zeros(1, 1, 640, 640)
        stem = {k: torch.zeros(1, 2, 1, 1, 1) for k in g._TRIPLET}
        stem["f2_rgb"] = torch.zeros(1, 1, 1, 1, 1)
        rows = {k: [(0, tuple(t[0]))] for k, t in stem.items()}
        kwargs = dict(query_only_last_n=1, cached_rgb_stem=stem)
        assert model(x, prompt, **kwargs)["mask_logits"].eq(0).all()
        plan, = state.graphs.values()
        assert g._stage_candidate(state, x, prompt, rows).plan is plan
        original = plan.inputs["f4_rgb"]
        if mutation == "clone":
            plan.inputs["f4_rgb"] = original.clone()
        elif mutation == "negative_view":
            plan.inputs["f4_rgb"] = original._neg_view()
        elif mutation == "offset":
            original.set_(torch.ones(3).untyped_storage(), 1, original.shape, original.stride())
        else:
            torch._C._set_neg(original, True)
        plan.graph.replay = lambda: pytest.fail("stale graph replay")
        x.fill_(1.)
        if stage:
            assert g._stage_candidate(state, x, prompt, rows) is None
        else:
            assert model(x, prompt, **kwargs) == "eager"
        assert not state.graphs and not state.graph_ledger and not state.graph_bytes
        assert lease.stats()["graph_invalidations"] == 1
        assert plan.inputs["rgb"].eq(0).all()


def test_g83_video_stem_scopes_exit_out_of_order(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from types import SimpleNamespace

    ev, models = upstream
    cls, runner = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
    native, ensure = cls._run_model_batch, runner._ensure_video_caches_for_adapter
    entered_a, entered_b, exited_a = (threading.Event() for _ in range(3))
    history = []
    models_ab = [tiny(models), tiny(models)]
    monkeypatch.setattr(g, "_video_run", lambda ev, state, *a: state)

    def exercise(i):
        with g.install_pr2i_w24_streaming_eval_accel(models_ab[i], share_video_stem=True) as lease:
            if i:
                assert entered_a.wait(10)
            with g.video_stem_scope(ev, lease.state):
                history.append(("enter", i))
                ad = SimpleNamespace(model=models_ab[i])
                assert cls._run_model_batch(ad, None, None) is lease.state
                if i == 0:
                    entered_a.set()
                    assert entered_b.wait(10)
                else:
                    entered_b.set()
                    assert exited_a.wait(10)
                    assert cls._run_model_batch(ad, None, None) is lease.state
                    assert runner._ensure_video_caches_for_adapter is not ensure
            history.append(("exit", i))
            if i == 0:
                exited_a.set()
            return weakref.ref(lease.state)

    with ThreadPoolExecutor(max_workers=2) as pool:
        refs = list(pool.map(exercise, range(2)))
    assert history == [("enter", 0), ("enter", 1), ("exit", 0), ("exit", 1)]
    assert cls._run_model_batch is native and runner._ensure_video_caches_for_adapter is ensure
    gc.collect()
    assert not g._VIDEO_DISPATCHERS and all(ref() is None for ref in refs)


def _g83_cpu_video(ev, model, prompts=(0,), **config):
    cfg = ev.SlidingWindowConfig(window_size=4, img_size=32, dtype="float32", **config)
    paths = tuple(Path(f"{i}.png") for i in range(4))
    mask = torch.ones(32, 32, dtype=torch.bool).numpy()
    video = ev.VideoInferenceInput(
        dataset="test", video_id="test", recording_key="test", frame_paths=paths,
        frame_stems=tuple(p.stem for p in paths), orig_hw=mask.shape, eval_frame_indices=(),
        fps=30., objects=tuple(ev.ObjectInferencePrompt(i + 1, i, mask) for i in prompts),
        allow_multi_object_merge=False)
    return video, lambda: ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")


def _g83_cpu_frames(paths, *args, **kwargs):
    return [torch.zeros(3, 32, 32, dtype=torch.uint8) for _ in paths]


def _g83_cpu_runner(ev, model, **config):
    video, factory = _g83_cpu_video(ev, model, (0, 1), **config)
    return ev._StreamingVideoRunner(video, factory, img_size=32, use_device_frame_ring=False,
                                    preloaded_frames=(_g83_cpu_frames(video.frame_paths), None))


def _g83_cpu_batch(ad):
    return ad._run_model_batch(torch.zeros(1, 3, 3, 32, 32), torch.ones(1, 1, 32, 32),
                               adapters=[ad], slice_to_n_new=True, window_frame_ids_batch=[[0, 1, 2]])


def _g83_step(runner, frame):
    ad = runner.adapters[1]
    (logits, _, _), = ad.step_chunk_group([(ad, [runner.all_frames_u8[frame]], [frame])])
    runner._stem_cache.clear_step_f2()
    return logits


def _g83_cache_snapshot(cache):
    # Preserve identities and order without touching the LRU via get_triplet.
    return (cache.hits, cache.misses,
            tuple((i, id(row)) for i, row in cache._entries["512"].items()),
            tuple(cache._lru["512"]),
            tuple((i, id(row)) for i, row in cache._step_f2["512"].items()))


def _g83_hflip_runner(ev, model, *, frames=None):
    runner = _g83_cpu_runner(ev, model, mem_policy="spread", stream_spread_v2=True,
                             tta="hflip", tta_fusion="hellinger")
    if frames is not None:
        runner.all_frames_u8 = list(frames)
    runner.prepare_next_step()
    return runner


class _G83Encoder:
    __slots__ = ()
    training = False

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class _G83Namespace(_G83Encoder, g.SimpleNamespace):
    pass


@dataclass(slots=True)
class _G83Slots(_G83Encoder):
    forward: object
    encode_rgb_stem_2d: object
    training: bool = False


class _G83Indirect(_G83Encoder):
    def __init__(self, native):
        self._inner = native

    @property
    def forward(self):
        return self._inner.forward

    def encode_rgb_stem_2d(self, *args, **kwargs):
        return self._inner.encode_rgb_stem_2d(*args, **kwargs)


class _G83SlottedInner(_G83Indirect):
    __slots__ = ("_inner",)


class _G83ShadowedDict(_G83Indirect):
    @property
    def __dict__(self):
        return {}  # The inherited _inner still lives in the real instance dictionary.


class _G83DictState(_G83Encoder):
    def __init__(self, native):
        self._state = {"model": native}

    @property
    def forward(self):
        return self._state["model"].forward

    def encode_rgb_stem_2d(self, *args, **kwargs):
        return self._state["model"].encode_rgb_stem_2d(*args, **kwargs)


class _G83ModelEncoder(_G83Encoder):
    @property
    def forward(self):
        return self.model.forward

    def encode_rgb_stem_2d(self, *args, **kwargs):
        return self.model.encode_rgb_stem_2d(*args, **kwargs)


def _g83_class_model(native, *, inherited=False):
    class Base(_G83ModelEncoder):
        model = native

    class Sub(Base):
        pass

    return Sub() if inherited else Base()


def _g83_class_state(native):
    class Encoder(_G83ModelEncoder):
        _state = {"m": native}

        @property
        def model(self):
            return self._state["m"]

    return Encoder()


def _g83_dict_closure(native):
    state = {"model": native}

    class Encoder(_G83Encoder):
        @property
        def forward(self):
            return state["model"].forward

        def encode_rgb_stem_2d(self, *args, **kwargs):
            return state["model"].encode_rgb_stem_2d(*args, **kwargs)

    return Encoder()


def _g83_shadowed_descriptor(native):
    class GuardMeta(type):
        def __getattribute__(cls, name):
            pytest.fail(f"invoked descriptor metaclass lookup for {name}")

        def __eq__(cls, other):
            pytest.fail("invoked descriptor metaclass equality")

    class Descriptor(metaclass=GuardMeta):
        def __get__(self, instance, owner):
            pytest.fail("bound a shadowed non-data descriptor")

    class Encoder(_G83Encoder):
        forward = Descriptor()

    encoder = Encoder()
    encoder.forward = native.forward
    encoder.encode_rgb_stem_2d = native.encode_rgb_stem_2d
    return encoder


def _g83_foreign_slot(native):
    class Context:
        __slots__ = ("teacher",)

    encoder = _G83Indirect(native)
    encoder.module = Context.teacher  # Stored for use on a separate Context instance.
    return encoder


def _g83_closure(native):
    from inspect import signature

    def forward(*args, **kwargs):
        return native.forward(*args, **kwargs)

    # PR-2K checks the signature. Avoid @wraps, which would expose the owner via __wrapped__.
    forward.__signature__ = signature(native.forward)
    return _G83Namespace(forward=forward, encode_rgb_stem_2d=lambda *a, **kw: native.encode_rgb_stem_2d(*a, **kw))


def _g83_super(native):
    class Base(_G83ModelEncoder):
        model = native

    class Sub(Base):
        model = None

        @property
        def forward(self):
            return super().model.forward

        def encode_rgb_stem_2d(self, *args, **kwargs):
            return super().model.encode_rgb_stem_2d(*args, **kwargs)

    return Sub()


def _g83_wrapped(native):
    class Encoder(_G83ModelEncoder):
        __wrapped__ = native

        @property
        def model(self):
            return self.__wrapped__

    return Encoder()


def _g83_module(native, *, dummy=False):
    class Encoder(torch.nn.Module):
        model = native

        @property
        def forward(self):
            return self.model.forward

        def encode_rgb_stem_2d(self, *args, **kwargs):
            return self.model.encode_rgb_stem_2d(*args, **kwargs)

    encoder = Encoder().eval()
    if dummy:
        encoder.dummy = torch.nn.Parameter(torch.zeros(1))
    return encoder


def _g83_property(native):
    class Encoder(_G83ModelEncoder):
        @property
        def model(self):
            return self.__dict__["model"]

    encoder = Encoder()
    encoder.__dict__["model"] = native
    return encoder


def _g83_hidden_default(native):
    class Encoder(_G83ModelEncoder):
        model = None

        @property
        def __dict__(self):
            return {}

    encoder = Encoder()
    encoder.model = native
    return encoder


@pytest.fixture(params=[
    pytest.param(lambda m: m, id="direct"),
    pytest.param(lambda m: _G83Namespace(forward=m.forward, encode_rgb_stem_2d=m.encode_rgb_stem_2d), id="namespace"),
    pytest.param(lambda m: _G83Slots(m.forward, m.encode_rgb_stem_2d), id="slots"),
    pytest.param(_G83Indirect, id="dict-inner"),
    pytest.param(_G83SlottedInner, id="slot-inner"),
    pytest.param(_g83_closure, id="closure"),
    pytest.param(_G83DictState, id="dict-state"),
    pytest.param(_g83_dict_closure, id="dict-closure"),
    pytest.param(_g83_class_model, id="class-model"),
    pytest.param(lambda m: _g83_class_model(m, inherited=True), id="inherited-model"),
    pytest.param(_g83_class_state, id="class-state"),
    pytest.param(_G83ShadowedDict, id="shadowed-dict"),
    pytest.param(_g83_shadowed_descriptor, id="shadowed-descriptor"),
    pytest.param(_g83_foreign_slot, id="foreign-slot"),
    pytest.param(_g83_super, id="super"),
    pytest.param(_g83_wrapped, id="class-wrapped"),
    pytest.param(_g83_module, id="module"),
    pytest.param(lambda m: _g83_module(m, dummy=True), id="module-parameter"),
    pytest.param(_g83_property, id="property-model"),
    pytest.param(_g83_hidden_default, id="hidden-dict-default"),
])
def g83_encoder(request):
    return request.param


@pytest.mark.parametrize("guard_adapter", [False, True], ids=["encoder", "adapter"])
def test_g83_dispatch_and_swap_skip_model_lookup(upstream, monkeypatch, guard_adapter):
    ev, models = upstream

    class GuardMeta(type):
        def __getattribute__(cls, name):
            pytest.fail(f"invoked metaclass lookup for {name}")

        def __eq__(cls, other):
            pytest.fail("compared a foreign class")

    class RaisingDescriptor:
        def __get__(self, instance, owner):
            pytest.fail("invoked a descriptor")

    class Encoder(metaclass=GuardMeta):
        __slots__ = ()
        __module__ = "second_opt.vos.models"
        forward = encode_rgb_stem_2d = __dict__ = RaisingDescriptor()

        def __getattribute__(self, name):
            pytest.fail(f"invoked __getattribute__ for {name}")

        def __getattr__(self, name):
            pytest.fail(f"invoked __getattr__ for {name}")

    # Stub the native evaluator so only the dispatcher and swap can touch the
    # adapter. A Belady-only registration needs no model lookup for routing.
    ad = Encoder() if guard_adapter else g.SimpleNamespace(model=Encoder())
    video = g.SimpleNamespace(_stem_cache=None)
    cls = ev.SlidingWindowStreamingAdapter
    runner = ev._StreamingVideoRunner
    weights = _weights(tiny(models))
    calls = []

    def native(*args):
        token, = g._ACTIVE_DISPATCH_CALLS
        assert type(token) is object
        with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
            lease.swap_weights_inplace(weights)
        calls.append(args)

    monkeypatch.setattr(runner, "_ensure_video_caches_for_adapter", native)
    monkeypatch.setattr(cls, "_run_model_batch", native)
    monkeypatch.setattr(cls, "_forward_windows_tta_batch", native)
    with g.install_pr2i_w24_streaming_eval_accel(tiny(models)) as lease, g.belady_stem_cache(ev):
        runner._ensure_video_caches_for_adapter(video, ad)
        cls._run_model_batch(ad, None, None)
        cls._forward_windows_tta_batch(ad, [], [])
        assert calls == [(video, ad), (ad, None, None), (ad, [], [])]
        assert not g._ACTIVE_DISPATCH_CALLS
        lease.swap_weights_inplace(weights)
        assert lease.state.generation == 1


def _g83_swap_target(models, model, alias):
    if not alias:
        return model
    other = tiny(models)
    other.load_state_dict(model.state_dict(), assign=True)
    assert other.stem.s2_in.conv.weight.data_ptr() == model.stem.s2_in.conv.weight.data_ptr()
    return other


@pytest.mark.parametrize("alias", [False, True], ids=["same-model", "shared-storage"])
def test_g83_belady_swap_matches_cold_checkpoint(upstream, alias, g83_encoder):
    ev, models = upstream
    torch.manual_seed(837)
    model, cold = tiny(models), tiny(models)
    target = _g83_swap_target(models, model, alias)
    w2 = _weights(cold)
    with g.belady_stem_cache(ev):
        runner = _g83_hflip_runner(ev, g83_encoder(model))
        control = _g83_hflip_runner(ev, cold)
        # Record the warm-cache result before any swap can clear the reference.
        warm = _g83_hflip_runner(ev, cold)
        first = _g83_step(control, 1)
        assert torch.equal(_g83_step(warm, 1), first)
        assert not torch.equal(_g83_step(runner, 1), first)
        expected = _g83_step(warm, 2)
        caches = runner._stem_cache, control._stem_cache
        for cache in caches:
            assert isinstance(cache, g._BeladyStem) and cache in g._BELADY_CACHES
            assert set(cache.slabs) == {"512", "512_hflip"}
        snapshots = [_g83_cache_snapshot(cache) for cache in caches]
        slabs = [cache.slabs.copy() for cache in caches]
        with g.install_pr2i_w24_streaming_eval_accel(target) as lease:
            with pytest.raises(ValueError, match="keys differ"):
                lease.swap_weights_inplace({})
            for cache, snapshot, saved in zip(caches, snapshots, slabs, strict=True):
                assert _g83_cache_snapshot(cache) == snapshot
                assert all(cache.slabs[k] is rows for k, rows in saved.items())
            lease.swap_weights_inplace(w2)
            for cache in caches:
                assert not cache.slabs and not cache._entries
            assert expected.numel() == 1024
            assert torch.equal(_g83_step(control, 2), expected)
            assert torch.equal(_g83_step(runner, 2), expected)


@pytest.mark.parametrize("alias", [False, True], ids=["same-model", "shared-storage"])
def test_g83_swap_after_final_close_between_hflip_views(upstream, monkeypatch, alias):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ev, models = upstream
    torch.manual_seed(837)
    model, cold = tiny(models), tiny(models)
    target = _g83_swap_target(models, model, alias)
    w2 = _weights(cold)
    expected = _g83_step(_g83_hflip_runner(ev, model), 1)
    after = _g83_step(_g83_hflip_runner(ev, cold), 1)
    assert not torch.equal(expected, after)
    paused, resume = threading.Event(), threading.Event()
    install = g.install_pr2i_w24_streaming_eval_accel

    def evaluate():
        with g.video_stem_scope(ev, state):
            runner = _g83_hflip_runner(ev, model)
            ad = runner.adapters[1]
            run = ad._run_model_batch

            def view(*args, **opts):
                if opts["view_key"] == "512_hflip":
                    paused.set()
                    assert resume.wait(10)
                return run(*args, **opts)

            monkeypatch.setattr(ad, "_run_model_batch", view)
            return _g83_step(runner, 1)

    with install(model, strict_graphs=True, share_video_stem=True, window=4) as first, ThreadPoolExecutor(1) as pool:
        state = first.state
        pending = pool.submit(evaluate)
        assert paused.wait(10) and not state._inflight_calls
        first.close()
        assert state not in g._LIVE_STATES
        with install(target) as replacement:
            try:
                with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                    replacement.swap_weights_inplace(w2)
            finally:
                resume.set()
            actual = pending.result(timeout=10)
            assert actual.numel() == 1024 and torch.equal(actual, expected)
            replacement.swap_weights_inplace(w2)
            assert torch.equal(_g83_step(_g83_hflip_runner(ev, model), 1), after)


@pytest.mark.parametrize("alias", [False, True], ids=["same-model", "shared-storage"])
def test_g83_retired_video_dispatch_during_swap_copy(upstream, monkeypatch, alias, g83_encoder):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ev, models = upstream
    model, unrelated, cold = tiny(models), tiny(models), tiny(models)
    target = _g83_swap_target(models, model, alias)
    w2 = _weights(cold)
    with g.install_pr2i_w24_streaming_eval_accel(model) as first:
        old = first.state
    caller = g83_encoder(model)
    videos = [_g83_cpu_runner(ev, m, tta="hflip") for m in (caller, target, unrelated, g83_encoder(unrelated))]
    for video in videos:
        video.prepare_next_step()
        assert video._stem_cache.misses == 0
    copied, resume = threading.Event(), threading.Event()
    copy = torch.Tensor.copy_

    def pause(dst, *args, **kwargs):
        result = copy(dst, *args, **kwargs)
        if dst is target.stem.s2_in.conv.weight:
            copied.set()
            assert resume.wait(10)
        return result

    monkeypatch.setattr(torch.Tensor, "copy_", pause)
    with (g.install_pr2i_w24_streaming_eval_accel(target) as lease, ThreadPoolExecutor(1) as pool,
          g.belady_stem_cache(ev)):
        after = _g83_step(_g83_hflip_runner(ev, cold), 1)
        swapping = pool.submit(lease.swap_weights_inplace, w2)
        try:
            assert copied.wait(10) and lease.state._swap_intervals and lease.state._corrupt_weights
            with pytest.raises(RuntimeError, match="cannot enter video scope during weight swap"):
                with g.video_stem_scope(ev, old):
                    pytest.fail("admitted a retired scope mid-copy")
            for video in videos:
                ad = video.adapters[1]
                with pytest.raises(RuntimeError, match="cannot run video evaluation during weight swap"):
                    _g83_cpu_runner(ev, ad.model).prepare_next_step()
                with pytest.raises(RuntimeError, match="cannot run video evaluation during weight swap"):
                    _g83_cpu_batch(ad)
                # TTA itself must reject entry before the inner batch can run.
                with monkeypatch.context() as guard:
                    guard.setattr(ad, "_run_model_batch", lambda *a, **kw: pytest.fail("TTA entered a view"))
                    with pytest.raises(RuntimeError, match="cannot run video evaluation during weight swap"):
                        _g83_step(video, 1)
                assert video._stem_cache.misses == 0
            assert not g._ACTIVE_DISPATCH_CALLS
        finally:
            resume.set()
        swapping.result(timeout=10)
        assert not lease.state._swap_intervals
        actual = _g83_step(_g83_hflip_runner(ev, caller), 1)
        assert actual.numel() == 1024 and torch.equal(actual, after)


def _g83_swap_at_lookup(cache, view, swap, evaluate, *, hit_frame=None):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    has_frame = cache.has_frame
    attempted = False

    def lookup(view_key, frame):
        nonlocal attempted
        present = has_frame(view_key, frame)
        if view_key == view and not attempted:
            if hit_frame is not None:
                assert present and frame == hit_frame
            attempted = True
            # Keep evaluation on the Belady thread until the other thread finishes its swap attempt.
            pool.submit(swap).result(timeout=10)
        return present

    with ThreadPoolExecutor(1) as pool, patch.object(cache, "has_frame", lookup):
        result = evaluate()
    assert attempted
    return result


def _g83_swap_between_views(runner, swap):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch

    ad = runner.adapters[1]
    run = ad._run_model_batch
    views = []

    def view(*args, **opts):
        result = run(*args, **opts)
        views.append(opts["view_key"])
        if opts["view_key"] == "512":
            # The inner batch reservation has ended, but TTA still needs the flipped view.
            pool.submit(swap).result(timeout=10)
        return result

    with ThreadPoolExecutor(1) as pool, patch.object(ad, "_run_model_batch", view):
        result = _g83_step(runner, 1)
    assert views == ["512", "512_hflip"]
    return result


@pytest.mark.parametrize("alias", [False, True], ids=["same-model", "shared-storage"])
@pytest.mark.parametrize("installed", [True, False], ids=["before-dispatch", "during-dispatch"])
@pytest.mark.parametrize("between_views", [False, True], ids=["second-view", "between-views"])
def test_g83_belady_dispatch_excludes_replacement_swap(upstream, alias, installed, between_views, g83_encoder):
    from contextlib import ExitStack

    ev, models = upstream
    torch.manual_seed(837)
    model, cold = tiny(models), tiny(models)
    target = _g83_swap_target(models, model, alias)
    w1, w2 = _weights(model), _weights(cold)
    expected = _g83_step(_g83_hflip_runner(ev, model), 1)
    control = _g83_hflip_runner(ev, cold)
    assert not torch.equal(expected, _g83_step(control, 1))
    after = _g83_step(control, 2)
    install = g.install_pr2i_w24_streaming_eval_accel
    first = install(model)
    first.close()

    with ExitStack() as leases, g.belady_stem_cache(ev):
        replacement = leases.enter_context(install(target)) if installed else None
        runner = _g83_hflip_runner(ev, g83_encoder(model))
        cache = runner._stem_cache
        assert isinstance(cache, g._BeladyStem)

        def rejected():
            nonlocal replacement
            if replacement is None:
                replacement = leases.enter_context(install(target))
            # The first view has already published its W1 triplets.
            assert cache.slabs
            snapshot = _g83_cache_snapshot(cache)
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                replacement.swap_weights_inplace(w2)
            assert replacement.state.generation == 0 and not replacement.state._swap_intervals
            assert all(torch.equal(w1[k], v) for k, v in _weights(target).items())
            assert cache.slabs and _g83_cache_snapshot(cache) == snapshot

        if between_views:
            actual = _g83_swap_between_views(runner, rejected)
        else:
            actual = _g83_swap_at_lookup(cache, "512_hflip", rejected, lambda: _g83_step(runner, 1))
        assert not g._ACTIVE_DISPATCH_CALLS
        assert actual.numel() == 1024 and torch.equal(actual, expected)
        replacement.swap_weights_inplace(w2)
        assert not cache.slabs and not cache._entries
        actual = _g83_step(runner, 2)
        assert actual.numel() == 1024 and torch.equal(actual, after)


@pytest.mark.parametrize("installed", [True, False], ids=["before-dispatch", "during-dispatch"])
def test_g83_unrelated_belady_dispatch_excludes_swap(upstream, installed, g83_encoder):
    from contextlib import ExitStack

    ev, models = upstream
    torch.manual_seed(837)
    unrelated, target, w2 = tiny(models), tiny(models), _weights(tiny(models))
    encoder = g83_encoder(unrelated)
    with ExitStack() as leases, g.belady_stem_cache(ev):
        def install():
            return leases.enter_context(g.install_pr2i_w24_streaming_eval_accel(target))

        lease = install() if installed else None
        control = _g83_hflip_runner(ev, unrelated)
        expected = _g83_step(control, 1)
        after = _g83_step(control, 2)
        runner = _g83_hflip_runner(ev, encoder)
        cache = runner._stem_cache

        def swap():
            nonlocal lease
            if lease is None:
                lease = install()
            slabs = cache.slabs.copy()
            snapshot = _g83_cache_snapshot(cache)
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                lease.swap_weights_inplace(w2)
            assert lease.state.generation == 0 and not lease.state._swap_intervals
            assert slabs and all(cache.slabs[k] is rows for k, rows in slabs.items())
            assert _g83_cache_snapshot(cache) == snapshot

        actual = _g83_swap_between_views(runner, swap)
        assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert set(cache.slabs) == {"512", "512_hflip"}
        lease.swap_weights_inplace(w2)
        assert not cache.slabs and not cache._entries
        assert not control._stem_cache.slabs and not control._stem_cache._entries
        actual = _g83_step(runner, 2)
        assert actual.numel() == 1024 and torch.equal(actual, after)


def test_g83_rebound_assign_belady_excludes_swap(upstream):
    ev, models = upstream
    torch.manual_seed(837)
    a = tiny(models)
    b = _g83_swap_target(models, a, alias=True)
    w2 = _weights(tiny(models))
    with g.install_pr2i_w24_streaming_eval_accel(b) as lease_b, g.belady_stem_cache(ev):
        runner = _g83_hflip_runner(ev, a)
        cache = runner._stem_cache
        assert cache in g._BELADY_CACHES
        assert g._intervals_overlap(g._model_intervals(a), g._model_intervals(b))
        first = _g83_step(runner, 1)
        assert cache.has_frame("512", 0)

        # Keep identical values so the cached frame is valid, but rebind every
        # parameter to storage disjoint from the original swap target.
        disjoint_weights = {k: v.clone() for k, v in a.state_dict().items()}
        a.load_state_dict(disjoint_weights, assign=True)
        assert not g._intervals_overlap(g._model_intervals(a), g._model_intervals(b))
        control = _g83_hflip_runner(ev, a)
        assert torch.equal(_g83_step(control, 1), first)
        expected = _g83_step(control, 2)

        def rejected():
            # has_frame already returned a hit. Clearing here would make
            # get_triplet fail on the pinned prompt.
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                lease_b.swap_weights_inplace(w2)
            assert lease_b.state.generation == 0 and cache.slabs

        actual = _g83_swap_at_lookup(cache, "512", rejected, lambda: _g83_step(runner, 2), hit_frame=0)
        assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert not g._ACTIVE_DISPATCH_CALLS
        lease_b.swap_weights_inplace(w2)
        assert lease_b.state.generation == 1 and not cache.slabs and not cache._entries
        assert all(torch.equal(w2[k], v) for k, v in _weights(b).items())


def test_g83_class_method_delegation_excludes_swap(upstream, monkeypatch):
    ev, models = upstream
    torch.manual_seed(837)
    a, b = tiny(models), tiny(models)
    assert not g._intervals_overlap(g._model_intervals(a), g._model_intervals(b))
    w2 = _weights(tiny(models))
    stem_type = type(a.stem)
    encode = stem_type.encode_rgb_2d

    def delegate(stem, frames):
        return encode(b.stem if stem is a.stem else stem, frames)

    monkeypatch.setattr(stem_type, "encode_rgb_2d", delegate)
    # Nonzero, asymmetric frames make both the delegated weights and HFlip observable.
    frames = torch.randint(256, (4, 3, 32, 32), dtype=torch.uint8)
    with g.install_pr2i_w24_streaming_eval_accel(b) as lease_b, g.belady_stem_cache(ev):
        control = _g83_hflip_runner(ev, a, frames=frames)
        expected = _g83_step(control, 1)
        before = _g83_step(control, 2)
        runner = _g83_hflip_runner(ev, a, frames=frames)
        cache = runner._stem_cache

        def rejected():
            assert set(cache.slabs) == {"512"}
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                lease_b.swap_weights_inplace(w2)
            assert lease_b.state.generation == 0

        actual = _g83_swap_between_views(runner, rejected)
        assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert set(cache.slabs) == {"512", "512_hflip"}
        lease_b.swap_weights_inplace(w2)
        assert not cache.slabs and not cache._entries
        cold = _g83_hflip_runner(ev, a, frames=frames)
        assert not torch.equal(_g83_step(cold, 1), expected)
        after = _g83_step(cold, 2)
        assert not torch.equal(after, before)
        actual = _g83_step(runner, 2)
        assert actual.numel() == 1024 and torch.equal(actual, after)


def test_g83_create_cache_excludes_swap(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    model, target = tiny(models), tiny(models)
    w2 = _weights(tiny(models))
    ensure = ev._StreamingVideoRunner._ensure_video_caches_for_adapter
    spread = g._spread_uses
    attempts = []

    def rejected(stage):
        with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
            lease.swap_weights_inplace(w2)
        attempts.append(stage)

    def pause(video, ad):
        ensure(video, ad)
        assert type(video._stem_cache) is ev._VideoRGBStemCache
        pool.submit(rejected, "before upgrade").result(timeout=10)

    def schedule(*args):
        pool.submit(rejected, "during upgrade").result(timeout=10)
        return spread(*args)

    monkeypatch.setattr(ev._StreamingVideoRunner, "_ensure_video_caches_for_adapter", pause)
    monkeypatch.setattr(g, "_spread_uses", schedule)
    with (g.install_pr2i_w24_streaming_eval_accel(target) as lease, ThreadPoolExecutor(1) as pool,
          g.belady_stem_cache(ev)):
        runner = _g83_hflip_runner(ev, model)
        assert attempts == ["before upgrade", "during upgrade"]
        assert lease.state.generation == 0 and not g._ACTIVE_DISPATCH_CALLS
        cache = runner._stem_cache
        assert isinstance(cache, g._BeladyStem) and cache in g._BELADY_CACHES
        lease.swap_weights_inplace(w2)
        assert lease.state.generation == 1 and cache in lease.state.belady_caches


@pytest.mark.parametrize("change", ["assign", "forward"])
def test_g83_belady_late_alias_and_monkeypatch_cleared_on_swap(upstream, change):
    ev, models = upstream
    model, unrelated, cold = tiny(models), tiny(models), tiny(models)
    with g.belady_stem_cache(ev):
        runner = _g83_hflip_runner(ev, unrelated)
        cache = runner._stem_cache
        assert cache in g._BELADY_CACHES
        assert not g._intervals_overlap(g._model_intervals(unrelated), g._model_intervals(model))
        _g83_step(runner, 1)
        assert cache.slabs
        if change == "assign":
            unrelated.load_state_dict(model.state_dict(), assign=True)
            assert g._intervals_overlap(g._model_intervals(unrelated), g._model_intervals(model))
        else:
            unrelated.forward = model.forward
        with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
            lease.swap_weights_inplace(_weights(cold))
        assert not cache.slabs and not cache._entries


def test_g83_belady_non_module_dispatch(upstream, monkeypatch, g83_encoder):
    ev, models = upstream
    model = tiny(models)
    encoder = g83_encoder(model)

    def evaluate():
        runner = _g83_hflip_runner(ev, encoder)
        assert isinstance(runner._stem_cache, g._BeladyStem)
        assert _g83_cpu_batch(runner.adapters[1])[0].numel() == 1024
        return _g83_step(runner, 1)

    with g.belady_stem_cache(ev):
        expected = evaluate()
        with g.install_pr2i_w24_streaming_eval_accel(tiny(models)) as lease:
            swap = lease.state._swap_locked

            def during_swap(*args):
                assert lease.state._swap_intervals
                with pytest.raises(RuntimeError, match="cannot run video evaluation during weight swap"):
                    evaluate()
                return swap(*args)

            monkeypatch.setattr(lease.state, "_swap_locked", during_swap)
            lease.swap_weights_inplace(_weights(tiny(models)))
            assert lease.state.generation == 1
            assert torch.equal(evaluate(), expected)
    assert not g._ACTIVE_DISPATCH_CALLS


@pytest.mark.parametrize("belady", [False, True], ids=["video", "belady"])
def test_g83_dispatch_skips_model_intervals_without_swap(upstream, g83_encoder, belady):
    from unittest.mock import patch

    ev, models = upstream
    model = tiny(models)
    with (g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease,
          g.belady_stem_cache(ev) if belady else g.video_stem_scope(ev, lease.state)):
        with patch.object(g, "_model_intervals", wraps=g._model_intervals) as intervals:
            for target in (g83_encoder(model), g83_encoder(tiny(models))):
                runner = _g83_hflip_runner(ev, target)
                assert isinstance(runner._stem_cache, g._BeladyStem) is belady
                assert _g83_cpu_batch(runner.adapters[1])[0].numel() == 1024
                assert _g83_step(runner, 1).numel() == 1024
            intervals.assert_not_called()
    assert not g._ACTIVE_DISPATCH_CALLS


def test_g83_unrelated_native_dispatch_excludes_swap(upstream):
    ev, models = upstream
    model, unrelated = tiny(models), tiny(models)
    w2 = _weights(tiny(models))
    runner = _g83_cpu_runner(ev, unrelated)
    runner.prepare_next_step()
    ad, cache = runner.adapters[1], runner._stem_cache
    expected = _g83_cpu_batch(ad)[0]
    misses = cache.misses
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease, g.belady_stem_cache(ev):
        def rejected():
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                lease.swap_weights_inplace(w2)

        actual = _g83_swap_at_lookup(cache, "512", rejected, lambda: _g83_cpu_batch(ad)[0])
        assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert not g._ACTIVE_DISPATCH_CALLS
        lease.swap_weights_inplace(w2)
        assert lease.state.generation == 1
        assert type(cache) is ev._VideoRGBStemCache and cache.misses == misses
        assert torch.equal(_g83_cpu_batch(ad)[0], expected) and cache.misses == misses


@pytest.mark.parametrize("worker", [False, True], ids=["same-thread", "unregistered-thread"])
@pytest.mark.parametrize("batched", [False, True], ids=["step-chunk-group", "iter-infer-videos-batched"])
def test_g83_unrelated_native_lru(upstream, monkeypatch, batched, worker):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    torch.manual_seed(837)
    model, other = tiny(models), tiny(models)
    cls = ev.SlidingWindowStreamingAdapter
    step = cls.step_chunk_group
    monkeypatch.setattr(ev, "preload_video_frames_u8", _g83_cpu_frames)
    outputs = []

    def observe(items):
        result = step(items)
        cache = items[0][0]._stem_cache
        outputs.append((result[0][0].clone(), cache.misses, cache.hits, tuple(cache._lru["512"])))
        return result

    monkeypatch.setattr(cls, "step_chunk_group", staticmethod(observe))

    def run():
        outputs.clear()
        if batched:
            video, factory = _g83_cpu_video(ev, model)
            (_, result), = ev.iter_infer_videos_batched(
                [video], factory, img_size=32, use_device_frame_ring=False, async_preload=False)
            assert result.n_forwards == 3
        else:
            runner = _g83_cpu_runner(ev, model)
            runner.prepare_next_step()
            for frame in range(1, 4):
                _g83_step(runner, frame)
        assert len(outputs) == 3
        return outputs.copy()

    with ThreadPoolExecutor(1) as pool:
        def evaluate():
            return pool.submit(run).result(timeout=10) if worker else run()

        expected = evaluate()
        with (g.install_pr2i_w24_streaming_eval_accel(other, share_video_stem=True) as lease,
              g.video_stem_scope(ev, lease.state)):
            actual = evaluate()
            assert lease.stats()["stem_rows"] == 0
        assert [row[1] for row in actual] == [2, 3, 4]
        for (row, *lru), (ref, *control) in zip(actual, expected, strict=True):
            assert lru == control
            assert row.numel() == 1024 and torch.equal(row, ref)


def test_g83_video_dispatch_selects_latest_live_match(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    cls = ev.SlidingWindowStreamingAdapter
    tta = cls._forward_windows_tta_batch
    model = tiny(models)
    ad = g.SimpleNamespace(model=model)

    def native(adapter, frames, prompt, **opts):
        assert (adapter, frames, prompt, opts) == (ad, "frames", "prompt", {"adapters": None})
        return "native"

    def run():
        return cls._run_model_batch(ad, "frames", "prompt", adapters=None)

    monkeypatch.setattr(cls, "_run_model_batch", native)
    monkeypatch.setattr(g, "_video_run", lambda ev, state, *args: state)
    with (g._Lease(g._RGBWindows(model)) as first, g._Lease(g._RGBWindows(model)) as second,
          ThreadPoolExecutor(1) as pool, g.belady_stem_cache(ev)):
        assert run() == "native"
        with g.video_stem_scope(ev, first.state):
            assert run() is first.state
            with g.video_stem_scope(ev, second.state):
                assert cls._forward_windows_tta_batch is not tta
                assert run() is second.state
                assert pool.submit(run).result(timeout=10) == "native"
                second.close()
                assert run() is first.state
            first.close()
            assert run() == "native"
    assert cls._forward_windows_tta_batch is tta
    assert cls._run_model_batch is native and not g._VIDEO_DISPATCHERS


@pytest.mark.parametrize("shared", [False, True], ids=["native", "shared"])
def test_g83_nested_video_scopes_exclude_swap(upstream, monkeypatch, shared):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    model = tiny(models)
    before = _weights(model)
    weights = _weights(model)
    weights["stem.s2_in.conv.weight"].neg_()
    runner = _g83_cpu_runner(ev, model)
    monkeypatch.setattr(g, "_shared_eligible", lambda *args: shared)

    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        state = lease.state

        def rejected():
            with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                lease.swap_weights_inplace(weights)
            assert not state._swap_intervals and state.generation == 0

        with g.video_stem_scope(ev, state):
            rejected()  # No runner or cache has been initialized yet.
            runner.prepare_next_step()
            expected = _g83_cpu_batch(runner.adapters[1])[0]
            cache = runner._stem_cache
            snapshot = _g83_cache_snapshot(cache)
            with g.video_stem_scope(ev, state):
                assert len(g._VIDEO_DISPATCHERS[ev].registrations) == 2
                rejected()
            assert len(g._VIDEO_DISPATCHERS[ev].registrations) == 1
            with ThreadPoolExecutor(1) as pool:
                pool.submit(rejected).result(timeout=10)
            assert all(torch.equal(before[k], v) for k, v in _weights(model).items())
            assert _g83_cache_snapshot(cache) == snapshot
            actual = _g83_cpu_batch(runner.adapters[1])[0]
            assert cache.misses == 3 and lease.stats()["stem_rows"] == 2 * int(shared)
            assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert not g._VIDEO_DISPATCHERS
        lease.swap_weights_inplace(weights)
        assert state.generation == 1


def test_g83_video_scope_rejected_during_swap(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    ev, models = upstream
    model = tiny(models)
    cls, runner = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
    native, ensure = cls._run_model_batch, runner._ensure_video_caches_for_adapter
    reserved, resume = threading.Event(), threading.Event()
    swap_pairs = g._swap_pairs

    def pause(model, weights):
        reserved.set()
        assert resume.wait(10)
        return swap_pairs(model, weights)

    monkeypatch.setattr(g, "_swap_pairs", pause)
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease, ThreadPoolExecutor(1) as pool:
        state = lease.state
        swapping = pool.submit(lease.swap_weights_inplace, _weights(model))
        try:
            assert reserved.wait(10) and state._swap_intervals
            with pytest.raises(RuntimeError, match="cannot enter video scope during weight swap"):
                with g.video_stem_scope(ev, state):
                    pytest.fail("entered a video scope during a swap")
            assert not g._VIDEO_DISPATCHERS
            assert cls._run_model_batch is native and runner._ensure_video_caches_for_adapter is ensure
        finally:
            resume.set()
        swapping.result(timeout=10)
        assert not state._swap_intervals
        with g.video_stem_scope(ev, state):
            assert len(g._VIDEO_DISPATCHERS[ev].registrations) == 1


@pytest.mark.parametrize("shared", [False, True], ids=["native", "shared"])
def test_g83_fresh_runner_matches_cold_checkpoint(upstream, monkeypatch, shared):
    ev, models = upstream
    torch.manual_seed(837)
    model, cold = tiny(models), tiny(models)
    control = _g83_cpu_runner(ev, cold)
    control.prepare_next_step()
    expected = [_g83_step(control, i) for i in (1, 2)]
    monkeypatch.setattr(g, "_shared_eligible", lambda *args: shared)

    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        with g.video_stem_scope(ev, lease.state):
            old = _g83_cpu_runner(ev, model)
            old.prepare_next_step()
            cache = old._stem_cache
            monkeypatch.setattr(cache, "clear", lambda: pytest.fail("cleared a caller-owned cache"))
            assert not torch.equal(_g83_step(old, 1), expected[0])
            snapshot = _g83_cache_snapshot(cache)
        lease.swap_weights_inplace(_weights(cold))
        with g.video_stem_scope(ev, lease.state):
            fresh = _g83_cpu_runner(ev, model)
            fresh.prepare_next_step()
            assert fresh._stem_cache is not cache
            for i, ref in enumerate(expected, 1):
                actual = _g83_step(fresh, i)
                assert actual.numel() == 1024 and torch.equal(actual, ref)
            assert fresh._stem_cache.misses == 3 and lease.stats()["stem_rows"] == 3 * int(shared)
    assert old._stem_cache is cache and _g83_cache_snapshot(cache) == snapshot


@pytest.mark.parametrize("bad", ["missing", "extra", "shape", "dtype", "alias"])
@pytest.mark.parametrize("shared", [False, True], ids=["native", "shared"])
def test_g83_invalid_checkpoint_preserves_video_hits(upstream, monkeypatch, bad, shared):
    ev, models = upstream
    model = tiny(models)
    before, weights = _weights(model), _weights(model)
    key = "stem.s2_in.conv.weight"
    if bad == "missing":
        del weights[key]
    elif bad == "extra":
        weights["extra"] = weights[key]
    elif bad == "shape":
        weights[key] = weights[key].flatten()
    elif bad == "dtype":
        weights[key] = weights[key].long()
    else:
        weights[key] = model.stem.s2_in.conv.weight.detach()

    monkeypatch.setattr(g, "_shared_eligible", lambda *args: shared)
    runner = _g83_cpu_runner(ev, model)
    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        with g.video_stem_scope(ev, lease.state):
            runner.prepare_next_step()
            expected = _g83_cpu_batch(runner.adapters[1])[0]
            cache = runner._stem_cache
            snapshot = _g83_cache_snapshot(cache)
        versions = [t._version for t in model.parameters()]
        stats = lease.stats()
        with pytest.raises(ValueError, match="keys differ|shape or dtype|source aliases"):
            lease.swap_weights_inplace(weights)
        assert not lease.state._swap_intervals and lease.stats() == stats
        assert [t._version for t in model.parameters()] == versions
        assert all(torch.equal(before[k], v) for k, v in _weights(model).items())
        assert _g83_cache_snapshot(cache) == snapshot
        with g.video_stem_scope(ev, lease.state):
            actual = _g83_cpu_batch(runner.adapters[1])[0]
            assert cache.misses == 3 and lease.stats()["stem_rows"] == 2 * int(shared)
            assert actual.numel() == 1024 and torch.equal(actual, expected)


@pytest.mark.parametrize("worker", [False, True], ids=["same-thread", "other-thread"])
@pytest.mark.parametrize("path", ["early", "native", "shared"])
@pytest.mark.parametrize("retain", [False, True], ids=["final", "another-lease"])
def test_g83_close_during_video_hit(upstream, monkeypatch, worker, path, retain):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    model = tiny(models)
    cls, runner = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
    native, ensure = cls._run_model_batch, runner._ensure_video_caches_for_adapter
    video = _g83_cpu_runner(ev, model)
    video.prepare_next_step()
    ad, cache = video.adapters[1], video._stem_cache
    expected = _g83_cpu_batch(ad)[0]
    get = cache.get_triplet
    monkeypatch.setattr(g, "_shared_eligible", lambda *args: path == "shared")

    def read(view, frame):
        if not lease.closed:
            # The evaluator has checked for hits but has not gathered its first row.
            assert state._inflight_calls == 1
            if worker:
                pool.submit(lease.close).result(timeout=10)
            else:
                lease.close()
            assert state._cleanup_pending == (not retain)
            assert state._inflight_calls == 1 and state in g._LIVE_STATES
        return get(view, frame)

    monkeypatch.setattr(cache, "get_triplet", read)
    install = g.install_pr2i_w24_streaming_eval_accel
    with (ThreadPoolExecutor(1) as pool, install(model, share_video_stem=True, window=4) as lease,
          install(model, share_video_stem=True, window=4) as other):
        state = lease.state
        if not retain:
            other.close()
        with g.video_stem_scope(ev, state):
            if path == "early":
                monkeypatch.setattr(state._lifetime.local, "in_view", True, raising=False)
            actual = _g83_cpu_batch(ad)[0]
            assert lease.closed and not state._inflight_calls and not state._cleanup_pending
            assert (state in g._LIVE_STATES) == retain
            assert state.counters["stem_rows"] == int(path == "shared")
            assert actual.numel() == 1024 and torch.equal(actual, expected)
            snapshot = _g83_cache_snapshot(cache)
    assert cls._run_model_batch is native and runner._ensure_video_caches_for_adapter is ensure
    assert not g._VIDEO_DISPATCHERS
    assert cache.misses == 3 and _g83_cache_snapshot(cache) == snapshot


@pytest.mark.parametrize("belady_first", [False, True])
def test_g83_mixed_stem_scopes_exit_out_of_order(upstream, belady_first):
    from contextlib import ExitStack

    ev, models = upstream
    cls, runner = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
    native, ensure = cls._run_model_batch, runner._ensure_video_caches_for_adapter
    model = tiny(models)
    cfg = ev.SlidingWindowConfig(window_size=24, img_size=64, mem_policy="spread", stream_spread_v2=True)
    ad = cls(model, cfg, device="cpu")

    def new_cache():
        video = g.SimpleNamespace(_use_device_frame_ring=False, _use_rgb_stem_cache=True,
                                  _stem_cache=None, _stem_cache_capacity=64, _pinned_prompt_indices=(0,),
                                  n_frames=30, chunk_n=1, replay_mem_map=None)
        runner._ensure_video_caches_for_adapter(video, ad)
        return video._stem_cache

    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True) as lease:
        scopes = [g.video_stem_scope(ev, lease.state), g.belady_stem_cache(ev)]
        if belady_first:
            scopes.reverse()
        with ExitStack() as first, ExitStack() as second:
            first.enter_context(scopes[0])
            shared = runner._ensure_video_caches_for_adapter
            assert shared is not ensure
            second.enter_context(scopes[1])
            assert runner._ensure_video_caches_for_adapter is shared
            assert isinstance(new_cache(), g._BeladyStem)
            first.close()
            assert runner._ensure_video_caches_for_adapter is shared
            cache = new_cache()
            if belady_first:
                assert type(cache) is ev._VideoRGBStemCache
            else:
                assert isinstance(cache, g._BeladyStem)
        assert cls._run_model_batch is native and runner._ensure_video_caches_for_adapter is ensure
        assert not g._VIDEO_DISPATCHERS and "encode_rgb_stem_2d" not in vars(model)


def test_g83_same_model_belady_preserves_video_stem_bits(upstream, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    ev, models = upstream
    model = tiny(models)
    native = model.encode_rgb_stem_2d
    cfg = ev.SlidingWindowConfig(window_size=24, img_size=32, dtype="float32",
                                 mem_policy="spread", stream_spread_v2=True)
    frames = torch.randn(1, 4, 3, 32, 32)
    prompt = torch.ones(1, 1, 32, 32)
    batches = []
    stem = model.stem.encode_rgb_2d

    def observe(x):
        batches.append(x.size(0))
        return stem(x)

    monkeypatch.setattr(model.stem, "encode_rgb_2d", observe)

    def run(belady):
        ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
        video = g.SimpleNamespace(_use_device_frame_ring=False, _use_rgb_stem_cache=True,
                                  _stem_cache=None, _stem_cache_capacity=64, _pinned_prompt_indices=(0,),
                                  n_frames=78, chunk_n=1, replay_mem_map=None)
        ev._StreamingVideoRunner._ensure_video_caches_for_adapter(video, ad)
        assert isinstance(video._stem_cache, g._BeladyStem) == belady
        ad.attach_video_caches(stem_cache=video._stem_cache)
        batches.clear()
        # Four simultaneous native LRU64 misses at frame 77.
        out = ad._run_model_batch(frames, prompt, adapters=[ad], slice_to_n_new=True,
                                  window_frame_ids_batch=[[12, 17, 22, 77]])
        # PR-2K expands each individual CPU miss to a stride-zero pair.
        assert batches == ([2] * 4 if belady else [4])
        return out

    def exact():
        with g.video_stem_scope(ev, lease.state):
            return run(False)

    def second_belady():
        with g.belady_stem_cache(ev):
            run(True)

    with g.install_pr2i_w24_streaming_eval_accel(model, mode="bf16_exact", share_video_stem=True) as lease:
        with ThreadPoolExecutor(max_workers=1) as pool:
            reference = pool.submit(exact).result()
            with g.belady_stem_cache(ev):
                run(True)
                actual = pool.submit(exact).result()
                for expected, got in zip(reference, actual, strict=True):
                    assert torch.equal(expected.view(torch.int32), got.view(torch.int32))
                pool.submit(second_belady).result()
                run(True)
            assert model.encode_rgb_stem_2d == native and "encode_rgb_stem_2d" not in vars(model)
    assert not g._BELADY_ENCODERS and not g._VIDEO_DISPATCHERS


def test_g83_interrupted_reservations_never_leak_barrier(upstream, monkeypatch):
    from contextlib import ExitStack

    ev, models = upstream
    model, other = tiny(models), tiny(models)
    w2 = _weights(tiny(models))
    runner = _g83_hflip_runner(ev, model)

    # 1. Interrupt during ExitStack.callback inside _VideoDispatcher.reserve_call.
    orig_callback = ExitStack.callback
    triggered = False

    def interrupt_dispatch_cb(self, callback, *args, **kwargs):
        nonlocal triggered
        if not triggered and getattr(callback, "__name__", "") == "release_call":
            triggered = True
            raise KeyboardInterrupt("simulated dispatch interrupt")
        return orig_callback(self, callback, *args, **kwargs)

    with g.belady_stem_cache(ev), g.install_pr2i_w24_streaming_eval_accel(other) as lease:
        monkeypatch.setattr(ExitStack, "callback", interrupt_dispatch_cb)
        with pytest.raises(KeyboardInterrupt, match="simulated dispatch interrupt"):
            _g83_step(runner, 1)
        monkeypatch.setattr(ExitStack, "callback", orig_callback)
        assert not g._ACTIVE_DISPATCH_CALLS
        lease.swap_weights_inplace(w2)
        assert lease.state.generation == 1

    # 2. Interrupt right after _reserve_swap publishes _swap_intervals (on return).
    with g.install_pr2i_w24_streaming_eval_accel(model) as lease:
        orig_reserve = lease.state._reserve_swap

        def interrupt_after_reserve(swap_guard=None):
            orig_reserve(swap_guard)
            assert lease.state._swap_intervals
            raise KeyboardInterrupt("simulated swap reserve interrupt")

        monkeypatch.setattr(lease.state, "_reserve_swap", interrupt_after_reserve)
        with pytest.raises(KeyboardInterrupt, match="simulated swap reserve interrupt"):
            lease.swap_weights_inplace(w2)
        monkeypatch.setattr(lease.state, "_reserve_swap", orig_reserve)
        assert not lease.state._swap_intervals
        lease.swap_weights_inplace(w2)
        assert lease.state.generation == 1
    assert not g._ACTIVE_DISPATCH_CALLS and not g._VIDEO_DISPATCHERS


def test_g83_same_model_video_scope_swap_reports_active_video_eval(upstream):
    ev, models = upstream
    torch.manual_seed(837)
    model, cold = tiny(models), tiny(models)
    w2 = _weights(cold)
    expected = _g83_step(_g83_hflip_runner(ev, model), 1)
    with g.install_pr2i_w24_streaming_eval_accel(model, share_video_stem=True, window=4) as lease:
        with g.video_stem_scope(ev, lease.state):
            runner = _g83_hflip_runner(ev, model)
            cache = runner._stem_cache

            def rejected():
                assert g._ACTIVE_DISPATCH_CALLS and lease.state._inflight_calls
                with pytest.raises(RuntimeError, match="cannot swap during active video evaluation"):
                    lease.swap_weights_inplace(w2)
                assert lease.state.generation == 0 and not lease.state._swap_intervals

            actual = _g83_swap_at_lookup(cache, "512_hflip", rejected, lambda: _g83_step(runner, 1))
            assert actual.numel() == 1024 and torch.equal(actual, expected)
        assert not g._ACTIVE_DISPATCH_CALLS and not g._VIDEO_DISPATCHERS
        lease.swap_weights_inplace(w2)
        assert lease.state.generation == 1


def test_g83_failed_dispatcher_install_rolls_back_under_lock(upstream, monkeypatch):
    import threading

    ev, models = upstream
    cls, runner_cls = ev.SlidingWindowStreamingAdapter, ev._StreamingVideoRunner
    orig_run, orig_tta, orig_ensure = (
        cls._run_model_batch, cls._forward_windows_tta_batch, runner_cls._ensure_video_caches_for_adapter
    )
    orig_install = g._VideoDispatcher.install
    peer_entered, peer_release = threading.Event(), threading.Event()
    peer_errors = []

    def peer_worker():
        try:
            with g.belady_stem_cache(ev):
                peer_entered.set()
                assert peer_release.wait(10)
                assert ev in g._VIDEO_DISPATCHERS
                assert cls._run_model_batch is not orig_run
                assert cls._forward_windows_tta_batch is not orig_tta
                assert runner_cls._ensure_video_caches_for_adapter is not orig_ensure
        except BaseException as exc:
            peer_errors.append(exc)

    peer = threading.Thread(target=peer_worker, daemon=True)
    failed_once = [False]

    def fail_after_install(self):
        orig_install(self)
        if not failed_once[0]:
            failed_once[0] = True
            peer.start()
            raise RuntimeError("simulated install failure")

    monkeypatch.setattr(g._VideoDispatcher, "install", fail_after_install)
    with pytest.raises(RuntimeError, match="simulated install failure"):
        with g.belady_stem_cache(ev):
            pytest.fail("should not enter scope")
    assert peer_entered.wait(5)
    assert cls._run_model_batch is not orig_run
    assert cls._forward_windows_tta_batch is not orig_tta
    assert runner_cls._ensure_video_caches_for_adapter is not orig_ensure
    peer_release.set()
    peer.join(5)
    assert not peer_errors, peer_errors
    assert not g._VIDEO_DISPATCHERS and not g._ACTIVE_DISPATCH_CALLS
    assert cls._run_model_batch is orig_run
    assert cls._forward_windows_tta_batch is orig_tta
    assert runner_cls._ensure_video_caches_for_adapter is orig_ensure
