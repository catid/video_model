"""Astra 6.2 Sweep 2 (#936) CPU Regression Tests for `gen9_lossv2_hexa_ab_runner.py`.

Verifies all 5 `#936` runner reliability & safety fixes on CPU with zero GPU usage:
  1. `[P0]` `run_gen9_lossv2_iso_time(..., tmp_dir=...)` creates and deletes ONLY a unique child dir,
     NEVER recursively deleting a caller-owned `tmp_dir` (e.g. `/tmp` or an existing parent dir).
  2. `[P1]` `verify_fixed_fp8_sdpa_bwd_gpu` requires `math.isfinite` on every forward/backward stat
     and rejects all-`NaN` `dQ`/`dK`/`dV` gradients instead of silently passing.
  3. `[P1]` `_assert_single_rank_launch` explicitly rejects `WORLD_SIZE > 1` launches instead of
     silently running 8 identical rank-0 copies.
  4. `[P1]` Failed Arm 13 / S18 build immediately unwinds module-global S18 monkeypatches on failure.
  5. `[P2]` `_extract_focus_metrics` and `build_comparison_vs_anchor` preserve valid absent
     `reappear_J=None` without raising `TypeError: float(None)`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch


def _import_runner() -> Any:
    import gb300_frontier_archs.transfer_ablations.gen9_lossv2_hexa_ab_runner as runner

    return runner


def test_astra_936_p0_tmp_dir_never_deletes_caller_parent(tmp_path: Path) -> None:
    """#936 [P0]: Caller-owned `tmp_dir` and its existing files MUST survive early failure."""
    runner = _import_runner()
    caller_dir = tmp_path / "caller_owned_tmp"
    caller_dir.mkdir(parents=True)
    sentinel = caller_dir / "precious_user_file.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")

    rmtree_targets: list[Path] = []
    real_rmtree = shutil.rmtree

    def _spy_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        rmtree_targets.append(Path(path))
        real_rmtree(path, *args, **kwargs)

    with (
        mock.patch.object(runner, "_run_gen9_lossv2_iso_time_inner", side_effect=RuntimeError("injected-early-fail")),
        mock.patch.object(runner.shutil, "rmtree", side_effect=_spy_rmtree),
    ):
        with pytest.raises(RuntimeError, match="injected-early-fail"):
            runner.run_gen9_lossv2_iso_time("arm13", steps=1, tmp_dir=caller_dir)

    assert caller_dir.exists(), "Caller-owned tmp_dir was deleted!"
    assert sentinel.exists() and sentinel.read_text(encoding="utf-8") == "do-not-delete"
    assert len(rmtree_targets) == 1
    assert rmtree_targets[0] != caller_dir
    assert rmtree_targets[0].parent == caller_dir
    assert not rmtree_targets[0].exists()


def test_astra_936_p1_fp8_bwd_gate_rejects_nan_grads() -> None:
    """#936 [P1]: Arm 13 FP8 backward gate MUST fail when `cudnn_fp8_sdpa` returns NaN gradients."""
    runner = _import_runner()

    def _nan_fp8_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (q + k + v) * float("nan")

    fake_audit = {"both_fixed": True}
    with (
        mock.patch.object(runner, "audit_fixed_fp8_sdpa_bwd_sources", return_value=fake_audit),
        mock.patch("gb300_speedup_lab.fp8_trunk.cudnn_fp8_sdpa_probe.cudnn_fp8_sdpa", side_effect=_nan_fp8_sdpa),
    ):
        with pytest.raises(RuntimeError, match="gate FAILED"):
            runner.verify_fixed_fp8_sdpa_bwd_gpu(torch.device("cpu"))


def test_astra_936_p1_rejects_distributed_world_size_gt_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """#936 [P1]: Runner explicitly rejects `WORLD_SIZE > 1` instead of duplicating rank-0 runs."""
    runner = _import_runner()
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("RANK", "7")

    with pytest.raises(RuntimeError, match="single-rank"):
        runner._assert_single_rank_launch("unit-test")

    with pytest.raises(RuntimeError, match="single-rank"):
        runner.build_gen9_lossv2_stack("arm13", total_steps=10, device="cpu")

    with pytest.raises(RuntimeError, match="single-rank"):
        runner.run_gen9_lossv2_iso_time("arm13", steps=1)


def test_astra_936_p1_failed_build_unwinds_global_s18_patches() -> None:
    """#936 [P1]: Failure during Gluon install after S18 install must unwind global S18 hooks."""
    runner = _import_runner()
    unpatch_calls: list[dict[str, Any]] = []

    class _FakeS18Rep:
        patched_hyena_q3_pre_fft = 1
        eligible_hyena_modules = 4
        patched_anchor_bwd_warp = 1
        patched_anchor_cv = 2

    def _fake_patch_s18(raw_model: Any, **kwargs: Any) -> Any:
        return _FakeS18Rep()

    def _fake_unpatch_s18(raw_model: Any, **kwargs: Any) -> None:
        unpatch_calls.append({"model": raw_model, "kwargs": kwargs})

    # Verify build_gen9_lossv2_stack unwinds S18 when a downstream stage fails
    spec = runner.GEN9_LOSSV2_SPECS[runner.resolve_gen9_lossv2_arm_name("arm13")]
    assert spec.use_s18_pure_lossless is True

    dummy_model = torch.nn.Linear(2, 2)
    with (
        mock.patch.object(runner, "_apply_gen9_trunk_and_s14_patches", return_value={}),
        mock.patch.object(runner, "_reinstall_g9a6_s16_q8_decoder_forward", side_effect=RuntimeError("boom-post-s18")),
        mock.patch.object(runner, "unpatch_s18_corr_loss_640_fast", side_effect=_fake_unpatch_s18),
        mock.patch("second_opt.vos.models.build_vos_model", return_value=dummy_model),
        mock.patch.object(runner, "_patch_g9a6_complete_pillar", return_value={}),
        mock.patch.object(runner, "_audit_g9a6_phase1_normuon_zero_leaks", return_value={}),
    ):
        with pytest.raises(RuntimeError, match="boom-post-s18"):
            runner.build_gen9_lossv2_stack("arm13", total_steps=10, device="cpu", compile_regions=False)

    assert len(unpatch_calls) == 1
    assert unpatch_calls[0]["model"] is dummy_model
    assert unpatch_calls[0]["kwargs"].get("restore_module_hooks") is True


def test_astra_936_p2_absent_reappear_j_none_preserved(tmp_path: Path) -> None:
    """#936 [P2]: Valid absent `reappear_J=None` must not crash `_extract_focus_metrics` or comparison."""
    runner = _import_runner()
    res = {
        "arm": "arm13",
        "t16_eval": {
            "live": {
                "raw_JF": 0.45,
                "occ50_JF": 0.46,
                "hmm_bayes_best_JF": 0.48,
                "occ_acc": 0.90,
                "hmm_bayes_best_reappear_J": None,
                "raw_temporal_drift": 0.01,
            }
        },
        "t16_tta_eval": {
            "ema_0.030": {
                "raw_JF": 0.46,
                "occ50_JF": 0.47,
                "hmm_bayes_best_JF": 0.49,
                "occ_acc": 0.91,
                "hmm_bayes_best_reappear_J": None,
                "raw_temporal_drift": 0.01,
            }
        },
        "eval_v35_t16": {
            "primary": {
                "arms": {
                    "arm1_baseline_t16_tta_hmm": {"jf": 0.44},
                    "arm2_t16_e2a_b42_b43": {"jf": 0.46, "reappear_J": None},
                    "arm3_t8win_e2a_b42_b43": {"jf": 0.47, "reappear_J": None},
                }
            }
        },
    }
    focus = runner._extract_focus_metrics(res)
    assert focus["t16_live_std"]["reappear_J"] is None
    assert focus["t16_tta"]["reappear_J"] is None
    assert focus["eval_v35_t16"]["arm2_reappear_J"] is None
    assert focus["eval_v35_t16"]["arm3_reappear_J"] is None

    anchor_path = tmp_path / "anchor.json"
    anchor_path.write_text(json.dumps(res), encoding="utf-8")
    cmp = runner.build_comparison_vs_anchor(res, anchor_path)
    assert cmp is not None
