"""CPU-only unit & end-to-end tests for `scripts/run_vos_study.py` and `scripts/plot_vos_results.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import plot_vos_results as pvr  # noqa: E402
import run_vos_study as rvs  # noqa: E402
from second_opt.vos.data import compute_file_sha256  # noqa: E402


def _make_fake_manifests(tmp_path: Path) -> tuple[Path, Path]:
    mdir = tmp_path / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    tm = mdir / "train_manifest_v0.json"
    vm = mdir / "val_videos.json"
    tm.write_text(json.dumps({"version": "v0", "split": "train", "num_clips": 21391, "T": 8, "H": 512, "W": 512, "shards": []}))
    vm.write_text(json.dumps({"version": "val_frozen_v0", "split": "val", "num_clips": 598, "T": 8, "H": 512, "W": 512, "shards": []}))
    vsha = compute_file_sha256(vm)
    vm.with_suffix(".sha256").write_text(f"{vsha}  val_videos.json\n")
    latest = mdir / "latest_train_manifest.json"
    latest.symlink_to(tm.name)
    return latest, vm


def _make_synthetic_summary(
    run_dir: Path,
    *,
    run_name: str,
    model_preset: str,
    model_family: str,
    optimizer: str,
    ema_jf: float,
    raw_jf: float,
    step_ms: float = 120.0,
    wall_s: float = 595.0,
    train_sha: str = "aaa111",
    val_sha: str = "bbb222",
    dataset_version: str = "v0",
    inflate_sum_ratio: bool = False,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Realistic proportional step breakdown (sum_ratio ~ 0.99 when clean, ~1.28 when double-counted)
    scale = float(step_ms) / 120.0
    data_ms = round(1.2 * scale, 2)
    fwd_ms = round(42.0 * scale, 2)
    bwd_ms = round((55.0 if not inflate_sum_ratio else 90.0) * scale, 2)
    opt_stats = round(3.0 * scale, 2)
    opt_decomp = round(7.5 * scale, 2)
    opt_apply = round(4.2 * scale, 2)
    opt_sync = round(3.1 * scale, 2)
    opt_aux = round(2.0 * scale, 2)
    opt_total = round(opt_stats + opt_decomp + opt_apply + opt_sync + opt_aux, 2)
    ema_ms = round(1.5 * scale, 2)
    summary = {
        "run_name": run_name,
        "task": "sVOS",
        "model_preset": model_preset,
        "model_family": model_family,
        "optimizer": optimizer,
        "compile": False,
        "dataset": {
            "dataset_version": dataset_version,
            "train_manifest_sha256": train_sha,
            "val_manifest_sha256": val_sha,
            "train_clips": 21391,
            "val_clips": 598,
            "clip_shape": [8, 512, 512],
        },
        "model_params": {
            "total": 395_000_000,
            "matrix_2d": 365_000_000,
            "matrix_share_pct": 92.4,
        },
        "training_config": {
            "steps": 4800,
            "completed_steps": 4800,
            "micro_batch_size": 4,
            "grad_accum": 1,
            "clips_per_step": 32,
            "frames_per_step": 256,
            "total_clips_seen": 4800 * 32,
            "total_frames_seen": 4800 * 256,
            "lr": 1.5e-2,
            "aux_lr": 1.0e-3,
        },
        "results": {
            "final_train_loss": 0.42,
            "train_wall_clock_s": wall_s,
            "completed_steps": 4800,
            "peak_vram_allocated_gb": 48.2,
            "loss_spike_count": 0,
            "final_val_jf": raw_jf,
            "final_val_j": raw_jf - 0.02,
            "final_val_f": raw_jf + 0.02,
            "final_ema_val_jf": ema_jf,
            "final_ema_val_j": ema_jf - 0.015,
            "final_ema_val_f": ema_jf + 0.015,
            "best_ema_decay": 0.99,
            "final_val_raw": {
                "J": raw_jf - 0.02,
                "F": raw_jf + 0.02,
                "J_and_F": raw_jf,
                "DAVIS17": raw_jf + 0.05,
                "SA-V": raw_jf - 0.01,
                "LVOS_v2": raw_jf - 0.04,
                "occ_acc": 0.91,
                "occ_f1": 0.89,
            },
            "final_val_ema": {
                "J": ema_jf - 0.015,
                "F": ema_jf + 0.015,
                "J_and_F": ema_jf,
                "DAVIS17": ema_jf + 0.05,
                "SA-V": ema_jf - 0.01,
                "LVOS_v2": ema_jf - 0.04,
                "occ_acc": 0.93,
                "occ_f1": 0.91,
            },
            "val_history": [
                {"step": 1200, "wall_clock_s": 150.0, "val_jf": raw_jf - 0.14, "ema_val_jf": ema_jf - 0.13},
                {"step": 2400, "wall_clock_s": 300.0, "val_jf": raw_jf - 0.07, "ema_val_jf": ema_jf - 0.06},
                {"step": 3600, "wall_clock_s": 450.0, "val_jf": raw_jf - 0.03, "ema_val_jf": ema_jf - 0.02},
                {"step": 4800, "wall_clock_s": wall_s, "val_jf": raw_jf, "ema_val_jf": ema_jf},
            ],
        },
        "timing_summary": {
            "data_ms": {"mean": data_ms},
            "fwd_ms": {"mean": fwd_ms},
            "bwd_allreduce_ms": {"mean": bwd_ms},
            "opt_total_ms": {"mean": opt_total},
            "opt_stats_ms": {"mean": opt_stats},
            "opt_decomp_ms": {"mean": opt_decomp},
            "opt_apply_ms": {"mean": opt_apply},
            "opt_sync_ms": {"mean": opt_sync},
            "opt_aux_ms": {"mean": opt_aux},
            "t_ema_ms": {"mean": ema_ms},
            "step_total_ms": {"mean": step_ms},
            # Intentionally inflated arithmetic clips_per_sec to test harmonic recalculation!
            "clips_per_sec": {"mean": 999.0},
            "frames_per_sec": {"mean": 7992.0},
        },
    }
    sp = run_dir / "summary.json"
    sp.write_text(json.dumps(summary, indent=2))
    return sp


# ---------------------------------------------------------------------------
# 1. Step Calibration & Harmonic Throughput / Hook Accounting Math
# ---------------------------------------------------------------------------


def test_step_calibration_math_strict_budget() -> None:
    # 600.0s budget, 120.0ms steady step, 10.0s warmup overhead, 1.015 margin:
    # eff_step = 0.1218s, avail = 590.0s -> floor(590 / 0.1218) = 4844 steps
    steps = rvs.compute_calibrated_steps(600.0, 120.0, 10.0, safety_margin=1.015)
    assert steps == 4844
    # Projected steady + warmup stays strictly <= 600.0s even with +1.5% drift!
    assert 10.0 + steps * 0.120 * 1.015 <= 600.0

    # Short 120s screen
    s120 = rvs.compute_calibrated_steps(120.0, 100.0, 5.0, safety_margin=1.0)
    assert s120 == 1150

    with pytest.raises(ValueError):
        rvs.compute_calibrated_steps(0.0, 100.0)
    with pytest.raises(ValueError):
        rvs.compute_calibrated_steps(600.0, -5.0)


def test_harmonic_throughput_and_sum_ratio_audit(tmp_path: Path) -> None:
    sp_ok = _make_synthetic_summary(
        tmp_path / "full_pyra_hhaa_normuon",
        run_name="full_pyra_hhaa_normuon",
        model_preset="pyra_hhaa",
        model_family="PyraHyena-UNETR",
        optimizer="normuon",
        ema_jf=0.725,
        raw_jf=0.712,
        step_ms=120.0,
    )
    m = rvs.extract_run_metrics(json.loads(sp_ok.read_text()))
    # Must compute exact harmonic 32 / 0.120 = 266.667 clips/s, NOT the inflated 999.0 arithmetic mean!
    assert m["harmonic_clips_per_s"] == pytest.approx(32.0 / 0.120, abs=0.05)
    assert m["harmonic_frames_per_s"] == pytest.approx(256.0 / 0.120, abs=0.2)
    assert m["sum_ratio"] <= 1.05
    assert m["sum_ratio_ok"] is True

    # Double-counted breakdown must flag sum_ratio_ok=False
    sp_bad = _make_synthetic_summary(
        tmp_path / "full_bad_ratio",
        run_name="full_bad_ratio",
        model_preset="pyra_hhaa",
        model_family="PyraHyena-UNETR",
        optimizer="kfac_fast",
        ema_jf=0.65,
        raw_jf=0.64,
        step_ms=120.0,
        inflate_sum_ratio=True,
    )
    m_bad = rvs.extract_run_metrics(json.loads(sp_bad.read_text()))
    assert m_bad["sum_ratio"] > 1.05
    assert m_bad["sum_ratio_ok"] is False


# ---------------------------------------------------------------------------
# 2. Manifest Pinning, Resume Validation & All-Phase CLI --dry-run
# ---------------------------------------------------------------------------


def test_manifest_pinning_and_resume_validation(tmp_path: Path) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    pinned = rvs.resolve_pinned_manifests(latest_train, val_m, verify_val_sha=True)
    # Symlink resolves to concrete `train_manifest_v0.json`
    assert pinned["train_manifest"].endswith("train_manifest_v0.json")
    assert pinned["dataset_version"] == "v0"

    run_dir = tmp_path / "results_vos" / "full_pyra_hhaa_normuon"
    _make_synthetic_summary(
        run_dir,
        run_name="full_pyra_hhaa_normuon",
        model_preset="pyra_hhaa",
        model_family="PyraHyena-UNETR",
        optimizer="normuon",
        ema_jf=0.72,
        raw_jf=0.71,
        train_sha=pinned["train_manifest_sha256"],
        val_sha=pinned["val_manifest_sha256"],
    )
    ok, _ = rvs.is_valid_completed_run(
        run_dir,
        expected_train_sha=pinned["train_manifest_sha256"],
        expected_val_sha=pinned["val_manifest_sha256"],
    )
    assert ok is True

    # Different train_manifest_v1 SHA MUST invalidate resume so new dataset version retrains!
    ok_mismatch, _ = rvs.is_valid_completed_run(
        run_dir,
        expected_train_sha="different_v1_sha",
        expected_val_sha=pinned["val_manifest_sha256"],
    )
    assert ok_mismatch is False

    # Tampered val_videos.json MUST abort before launching any run!
    val_m.write_text(val_m.read_text() + " ")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        rvs.resolve_pinned_manifests(latest_train, val_m, verify_val_sha=True)


@pytest.mark.parametrize("phase", ["bench_shapes", "gen1_arch", "gen2_tune", "gen2_full"])
def test_run_vos_study_dry_run_all_standard_phases(tmp_path: Path, phase: str) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    res = rvs.main(
        [
            "--phase",
            phase,
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa,iso_bal_1408_3to1",
            "--optimizers",
            "adamw,normuon,okls_fast",
            "--budget-seconds",
            "600.0",
            "--dry-run",
        ]
    )
    assert res["dry_run"] is True
    assert len(res["runs"]) >= 2
    for run in res["runs"]:
        cmd = run["cmd"]
        assert "second_opt.vos.train_vos" in cmd
        assert "--train-manifest" in cmd
        assert "--val-manifest" in cmd
        assert "--verify-val-sha256" in cmd
        assert "--dataset-weights" in cmd
        assert cmd[cmd.index("--dataset-weights") + 1] == "natural"
        # Verify 1:1 CLI flag alignment with live `second_opt.vos.train_vos::build_vos_arg_parser()`
        from second_opt.vos.train_vos import build_vos_arg_parser

        tv_idx = cmd.index("second_opt.vos.train_vos")
        parsed = build_vos_arg_parser().parse_args(cmd[tv_idx + 1 :])
        assert parsed.run_name == run["run_name"]
        assert parsed.model_preset == run["model_preset"]
        assert parsed.optimizer == run["optimizer"]
        assert parsed.dataset_weights == "natural"


def test_presets_and_optimizers_match_live_registry() -> None:
    import second_opt.optimizers  # noqa: F401
    from second_opt.train import OPTIMIZER_REGISTRY
    from second_opt.vos.models import VOS_PRESETS

    gen4_names = {item["preset"] for item in rvs.GEN4_ARCH_PRESETS}
    gen5_names = {item["preset"] for item in rvs.GEN5_ARCH_PRESETS}
    gen6_names = {item["preset"] for item in rvs.GEN6_ARCH_PRESETS}
    gen7_names = {item["preset"] for item in rvs.GEN7_ARCH_PRESETS}
    gen8_names = {item["preset"] for item in rvs.GEN8_ARCH_PRESETS}
    gen10b_names = {item["preset"] for item in rvs.GEN10B_ARCH_PRESETS}
    pending_names = gen4_names | gen5_names | gen6_names | gen7_names | gen8_names | gen10b_names
    for item in rvs.ALL_OFFICIAL_PRESETS:
        preset = item["preset"]
        if preset in VOS_PRESETS:
            assert VOS_PRESETS[preset]["family"] == item["family"]
        else:
            # During parallel build sprints, pending Gen presets may temporarily await models.py landing
            assert preset in pending_names, f"Non-Gen4/5/6/7/8/10B preset {preset!r} missing from VOS_PRESETS"
    live_official = {k for k in VOS_PRESETS if not k.startswith("debug_")}
    script_official = {item["preset"] for item in rvs.ALL_OFFICIAL_PRESETS}
    assert live_official <= script_official, f"Live VOS_PRESETS missing from run_vos_study: {live_official - script_official}"
    assert (script_official - live_official) <= pending_names
    assert len(rvs.GEN1_ARCH_PRESETS) == 14
    assert len(rvs.GEN1B_COMPOSE_PRESETS) == 9
    assert len(rvs.GEN3_ARCH_PRESETS) == 22
    assert len(rvs.GEN4_ARCH_PRESETS) == 8
    assert len(rvs.GEN5_ARCH_PRESETS) == 6
    assert len(rvs.GEN6_ARCH_PRESETS) == 17
    assert len(rvs.GEN7_ARCH_PRESETS) == 7
    assert len(rvs.GEN8_ARCH_PRESETS) == 7
    assert len(rvs.GEN10B_ARCH_PRESETS) == 5
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    assert len(script_official) == 111

    assert len(rvs.ALL_OPTIMIZERS) == 7
    assert len(rvs.GEN3_OPTIMIZERS) == 6
    assert len(rvs.GEN4_OPTIMIZERS) == 3
    assert len(rvs.GEN6_OPTIMIZERS) == 3
    assert len(rvs.ALL_SUPPORTED_OPTIMIZERS) == 19
    pending_opts = set(rvs.GEN4_OPTIMIZERS) | set(rvs.GEN6_OPTIMIZERS)
    for opt in rvs.ALL_SUPPORTED_OPTIMIZERS:
        if opt not in OPTIMIZER_REGISTRY:
            # During parallel Gen 6 build sprints, only GEN6_OPTIMIZERS may temporarily await @opt-explore landing
            assert opt in pending_opts, f"Optimizer {opt!r} missing from OPTIMIZER_REGISTRY"
        assert len(rvs.DEFAULT_TUNE_LR_GRIDS[opt]) == 3
        assert opt in rvs.DEFAULT_BASE_LRS
        assert opt in rvs.DEFAULT_BASE_WDS
        assert opt in rvs.DEFAULT_OPT_KWARGS
        assert opt in rvs.SECONDARY_KNOB_SWEEPS


def test_gen2_tune_secondary_knobs_and_bench_metrics(tmp_path: Path) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    res = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa",
            "--optimizers",
            "adamw,muon,normuon,okls_fast,okls_cans,shampoo_fast,kfac_fast",
            "--include-secondary-knobs",
            "--dry-run",
        ]
    )
    run_names = [r["run_name"] for r in res["runs"]]
    # Zero lr_tag / run_name collisions across all 7 optimizers x (3 LR + secondary knobs)
    assert len(run_names) == len(set(run_names))
    rn_set = set(run_names)
    assert "tune_pyra_hhaa_adamw_wd005" in rn_set
    assert "tune_pyra_hhaa_adamw_b2_098" in rn_set
    assert "tune_pyra_hhaa_muon_caut" in rn_set
    assert "tune_pyra_hhaa_muon_wd005" in rn_set
    assert "tune_pyra_hhaa_muon_aux1p5x" in rn_set
    assert "tune_pyra_hhaa_normuon_caut" in rn_set
    assert "tune_pyra_hhaa_normuon_wd005" in rn_set
    assert "tune_pyra_hhaa_normuon_aux1p5x" in rn_set
    assert "tune_pyra_hhaa_okls_fast_q6" in rn_set
    assert "tune_pyra_hhaa_okls_fast_caut" in rn_set
    assert "tune_pyra_hhaa_okls_fast_aux0p67x" in rn_set
    assert "tune_pyra_hhaa_okls_cans_wd0015" in rn_set
    assert "tune_pyra_hhaa_shampoo_fast_aux1p5x" in rn_set
    assert "tune_pyra_hhaa_kfac_fast_reld1p5" in rn_set
    assert "tune_pyra_hhaa_kfac_fast_reld015" in rn_set
    assert "tune_pyra_hhaa_kfac_fast_aux1p5x" in rn_set

    # Verify every single emitted command parses 1:1 with live train_vos arg parser + #282/#285 Wave 2-4 defaults
    from second_opt.vos.train_vos import build_vos_arg_parser

    parser = build_vos_arg_parser()
    for r in res["runs"]:
        cmd = r["cmd"]
        parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
        assert parsed.ema_decays == rvs.DEFAULT_EMA_DECAYS_SCREEN
        if r["run_name"] == "tune_pyra_hhaa_adamw_b2_098":
            assert parsed.beta2 == pytest.approx(0.98)
            assert parsed.weight_decay == pytest.approx(0.10)
        if r["run_name"] == "tune_pyra_hhaa_okls_fast_aux0p67x":
            assert parsed.aux_lr == pytest.approx(6.0e-4)
        if r["optimizer"] in ("okls_fast", "okls_cans") and "_wd" not in r["run_name"]:
            assert parsed.weight_decay == pytest.approx(0.0303)
        if r["optimizer"] in ("muon", "normuon") and "_wd" not in r["run_name"]:
            assert parsed.weight_decay == pytest.approx(0.02)
        if r["optimizer"] == "kfac_fast":
            assert parsed.weight_decay == pytest.approx(0.01)
            okw = json.loads(parsed.optimizer_kwargs)
            assert okw["damping_mode"] == "relative"
            assert okw["kl_clip_schedule"] == "cosine"
            assert okw["refresh_freq"] == 25
            assert okw["subblock_size"] == 1024
            assert okw["kl_clip"] == pytest.approx(0.03)
            if "_lr" in r["run_name"]:
                assert parsed.lr in (7.5e-5, 1.5e-4, 3.0e-4)
                assert okw["rel_damping"] == pytest.approx(0.5)
        if r["optimizer"] == "shampoo_fast" and "_lr" in r["run_name"]:
            assert parsed.lr in (7.5e-5, 1.5e-4, 3.0e-4)
            okw = json.loads(parsed.optimizer_kwargs)
            assert okw["refresh_freq"] == 25
    # Dry-run should not create stray output dirs
    assert not out_dir.exists()

    # Verify micro_batch_size extraction for bench_shapes best-config selection
    sp_bs8 = _make_synthetic_summary(
        tmp_path / "bench_pyra_hhaa_bs8_c0",
        run_name="bench_pyra_hhaa_bs8_c0",
        model_preset="pyra_hhaa",
        model_family="pyra_unetr",
        optimizer="normuon",
        ema_jf=0.0,
        raw_jf=0.0,
        step_ms=190.0,
    )
    data = json.loads(sp_bs8.read_text())
    data["training_config"]["micro_batch_size"] = 8
    data["training_config"]["clips_per_step"] = 64
    data["training_config"]["frames_per_step"] = 512
    sp_bs8.write_text(json.dumps(data))
    m8 = rvs.extract_run_metrics(json.loads(sp_bs8.read_text()))
    assert m8["micro_batch_size"] == 8
    assert m8["harmonic_clips_per_s"] == pytest.approx(64.0 / 0.190, abs=0.05)


def test_bench_shapes_b300_sweep_oom_handling_and_film_mode(tmp_path: Path) -> None:
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    res = rvs.main(
        [
            "--phase",
            "bench_shapes",
            "--output-dir",
            str(tmp_path / "results_vos"),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa",
            "--bench-bs-grid",
            "4,8,12,16",
            "--bench-compile-grid",
            "0,1",
            "--bench-film-modes",
            "auto,none",
            "--bench-matched-effective-mbs",
            "16",
            "--budget-seconds",
            "600.0",
            "--dry-run",
        ]
    )
    names = {r["run_name"] for r in res["runs"]}
    # Verify mbs=4,8,12,16 (c0 & c1), matched effective batch (bs4_ga4, bs8_ga2), and film_mode=none
    assert "bench_pyra_hhaa_bs4_c0" in names
    assert "bench_pyra_hhaa_bs12_c0" in names
    assert "bench_pyra_hhaa_bs16_c1" in names
    assert "bench_pyra_hhaa_bs4_ga4_c0" in names
    assert "bench_pyra_hhaa_bs8_ga2_c0" in names
    assert "bench_pyra_hhaa_bs12_c0_fnone" in names
    # Verify every emitted bench command parses cleanly with live train_vos arg parser
    parser = build_vos_arg_parser()
    for r in res["runs"]:
        cmd = r["cmd"]
        assert "--calibrate-steps-for-budget" in cmd
        parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
        assert parsed.micro_batch_size == r["micro_batch_size"]
        assert parsed.grad_accum == r["grad_accum"]
        assert parsed.film_mode == r["film_mode"]

    # Verify OOM skipping & 600s projected-clips selection + propagation into gen1_arch
    fake_runs = [
        {
            "status": "ok",
            "run_name": "bench_pyra_hhaa_bs8_c1",
            "model_preset": "pyra_hhaa",
            "micro_batch_size": 8,
            "grad_accum": 1,
            "compile": True,
            "film_mode": "auto",
            "projected_budget_clips": 44_000,
            "harmonic_clips_per_s": 82.0,
            "step_total_ms": 780.0,
            "warmup_overhead_s": 38.0,
            "peak_vram_gb": 140.0,
        },
        {
            "status": "ok",
            "run_name": "bench_pyra_hhaa_bs12_c0_fnone",
            "model_preset": "pyra_hhaa",
            "micro_batch_size": 12,
            "grad_accum": 1,
            "compile": False,
            "film_mode": "none",
            "projected_budget_clips": 48_500,
            "harmonic_clips_per_s": 81.5,
            "step_total_ms": 1178.0,
            "warmup_overhead_s": 6.5,
            "peak_vram_gb": 212.0,
        },
        {
            "status": "oom",
            "run_name": "bench_pyra_hhaa_bs16_c0",
            "model_preset": "pyra_hhaa",
            "micro_batch_size": 16,
            "grad_accum": 1,
            "compile": False,
            "film_mode": "auto",
            "projected_budget_clips": 0,
            "harmonic_clips_per_s": 0.0,
            "step_total_ms": 0.0,
            "peak_vram_gb": 0.0,
        },
    ]
    prof = rvs.summarize_bench_shapes(fake_runs, pinned={"dataset_version": "v0"}, budget_seconds=600.0)
    assert len(prof["oom_configs"]) == 1
    assert prof["oom_configs"][0]["micro_batch_size"] == 16
    best = prof["best_by_preset"]["pyra_hhaa"]
    assert best["micro_batch_size"] == 12
    assert best["compile"] is False
    assert best["film_mode"] == "none"

    g1_specs = rvs.build_gen1_arch_specs(["pyra_hhaa"], shape_profiles=prof["best_by_preset"])
    assert g1_specs[0].micro_batch_size == 12
    assert g1_specs[0].compile_model is False
    assert g1_specs[0].film_mode == "none"


def test_extra_val_manifest_auto_attach_and_disable(tmp_path: Path) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    cval = val_m.parent / "custom_val_videos.json"
    cval.write_text(json.dumps({"version": "custom_val_v1", "split": "val", "num_clips": 100, "T": 8, "H": 512, "W": 512, "shards": []}))

    # Auto-attaches sibling custom_val_videos.json on gen2_full
    res_auto = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(tmp_path / "results_vos"),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa",
            "--optimizers",
            "normuon",
            "--dry-run",
        ]
    )
    cmd_auto = res_auto["runs"][0]["cmd"]
    assert "--extra-val-manifest" in cmd_auto
    assert cmd_auto[cmd_auto.index("--extra-val-manifest") + 1] == str(cval.resolve())
    assert cmd_auto[cmd_auto.index("--dataset-weights") + 1] == "natural"

    # Explicit `--extra-val-manifest none` disables it cleanly
    res_none = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(tmp_path / "results_vos"),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--extra-val-manifest",
            "none",
            "--shapes",
            "pyra_hhaa",
            "--optimizers",
            "normuon",
            "--dry-run",
        ]
    )
    assert "--extra-val-manifest" not in res_none["runs"][0]["cmd"]


def test_run_vos_study_dry_run_custom_and_filter(tmp_path: Path) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    spec_path = tmp_path / "gen3_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen3",
                "budget_seconds": 600.0,
                "runs": [
                    {
                        "run_name": "gen3_pyra_wsd",
                        "model_preset": "pyra_hhaa",
                        "optimizer": "normuon",
                        "lr": 0.015,
                        "aux_lr": 0.001,
                        "lr_schedule": "wsd",
                        "extra_args": ["--boundary-weight", "1.0"],
                    },
                    {
                        "run_name": "gen3_stream_okls",
                        "model_preset": "stream_mem",
                        "optimizer": "okls_fast",
                        "lr": 0.04,
                        "aux_lr": 0.001,
                    },
                ],
            }
        )
    )
    res = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(tmp_path / "results_vos"),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--filter",
            "wsd",
            "--dry-run",
        ]
    )
    assert len(res["runs"]) == 1
    assert res["runs"][0]["run_name"] == "gen3_pyra_wsd"
    assert "--wsd-decay-type" in res["runs"][0]["cmd"]
    assert "--boundary-weight" in res["runs"][0]["cmd"]


# ---------------------------------------------------------------------------
# 3. End-to-End Leaderboard Markdown + 4 300-DPI PNG Generation
# ---------------------------------------------------------------------------


def test_plot_vos_results_end_to_end(tmp_path: Path) -> None:
    res_dir = tmp_path / "results_vos"
    specs = [
        ("gen1_pyra_hhaa_normuon", "pyra_hhaa", "pyra_unetr", "normuon", 0.612, 0.598, 105.0, 119.0, "v0"),
        ("gen1_iso_bal_1408_3to1_normuon", "iso_bal_1408_3to1", "iso_fpn", "normuon", 0.594, 0.581, 115.0, 119.5, "v0"),
        ("gen1_stream_mem_normuon", "stream_mem", "stream_mem", "normuon", 0.601, 0.588, 128.0, 119.8, "v0"),
        ("full_pyra_hhaa_normuon", "pyra_hhaa", "pyra_unetr", "normuon", 0.742, 0.728, 106.0, 596.2, "v0"),
        ("full_pyra_hhaa_okls_fast", "pyra_hhaa", "pyra_unetr", "okls_fast", 0.738, 0.724, 113.0, 597.8, "v0"),
        ("full_pyra_hhaa_adamw", "pyra_hhaa", "pyra_unetr", "adamw", 0.691, 0.679, 101.0, 598.1, "v0"),
        ("full_iso_bal_1408_3to1_normuon", "iso_bal_1408_3to1", "iso_fpn", "normuon", 0.726, 0.713, 116.0, 596.9, "v0"),
        ("full_iso_bal_1408_3to1_okls_fast", "iso_bal_1408_3to1", "iso_fpn", "okls_fast", 0.731, 0.717, 122.0, 597.1, "v1"),
    ]
    for rn, pr, fam, opt, ejf, rjf, sms, ws, ds_ver in specs:
        sp = _make_synthetic_summary(
            res_dir / rn,
            run_name=rn,
            model_preset=pr,
            model_family=fam,
            optimizer=opt,
            ema_jf=ejf,
            raw_jf=rjf,
            step_ms=sms,
            wall_s=ws,
            dataset_version=ds_ver,
        )
        if rn.startswith("full_"):
            d = json.loads(sp.read_text())
            d["results"]["extra_val_ema_jf"] = round(ejf - 0.03, 4)
            d["results"]["extra_val_raw_jf"] = round(rjf - 0.03, 4)
            sp.write_text(json.dumps(d))

    out = pvr.generate_all_outputs(res_dir, budget_s=600.0)
    assert out["num_runs"] == len(specs)

    md_path = Path(out["leaderboard_md"])
    assert md_path.is_file()
    md = md_path.read_text()
    assert "full_pyra_hhaa_normuon" in md
    assert "74.20%" in md
    assert "Custom EMA J&F" in md
    assert "71.20%" in md
    assert "PASS (0 violations)" in md
    # Check grouping by phase & dataset_version and sorting (74.20% before 73.80%)
    assert "## Phase `gen2_full` — Dataset `v0`" in md
    assert "## Phase `gen2_full` — Dataset `v1`" in md
    assert md.index("full_pyra_hhaa_normuon") < md.index("full_pyra_hhaa_okls_fast")

    expected_figs = {
        "vos_gen1_pareto.png",
        "vos_gen2_shape_opt_heatmap.png",
        "vos_jf_vs_wallclock.png",
        "vos_breakdown_and_timing.png",
    }
    created_names = {Path(p).name for p in out["figures"]}
    assert created_names == expected_figs
    for p in out["figures"]:
        fp = Path(p)
        assert fp.is_file()
        assert fp.stat().st_size > 20_000  # non-trivial crisp 300-DPI PNG
        assert fp.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_force_mbs_no_compile_preset_overrides_extra_variants_and_ema_097(tmp_path: Path) -> None:
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Seed peak-throughput shape_perf_profiles.json with mbs=12, compile=True to ensure overrides win cleanly!
    (out_dir / "shape_perf_profiles.json").write_text(
        json.dumps(
            {
                "best_by_preset": {
                    "pyra_hhaa": {"micro_batch_size": 12, "grad_accum": 1, "compile": True, "film_mode": "auto"},
                    "iso_bal_1408_3to1": {"micro_batch_size": 12, "grad_accum": 1, "compile": True, "film_mode": "auto"},
                    "stream_mem": {"micro_batch_size": 12, "grad_accum": 1, "compile": True, "film_mode": "auto"},
                    "hyena_eomt": {"micro_batch_size": 12, "grad_accum": 1, "compile": True, "film_mode": "auto"},
                }
            }
        )
    )

    res = rvs.main(
        [
            "--phase",
            "gen1_arch",
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa,iso_bal_1408_3to1,stream_mem,hyena_eomt",
            "--force-mbs",
            "4",
            "--force-no-compile",
            "--preset-mbs-overrides",
            "stream_mem=8,hyena_eomt=8",
            "--extra-gen1-variants",
            "iso_bal_1408_3to1:film=none,pyra_hhaa:film=none",
            "--dry-run",
        ]
    )
    assert res["overrides"]["force_mbs"] == 4
    assert res["overrides"]["force_no_compile"] is True
    assert res["overrides"]["preset_mbs_overrides"] == {"stream_mem": 8, "hyena_eomt": 8}
    assert len(res["runs"]) == 6

    by_name = {r["run_name"]: r for r in res["runs"]}
    assert by_name["gen1_pyra_hhaa_normuon"]["micro_batch_size"] == 4
    assert by_name["gen1_iso_bal_1408_3to1_normuon"]["micro_batch_size"] == 4
    assert by_name["gen1_stream_mem_normuon"]["micro_batch_size"] == 8
    assert by_name["gen1_hyena_eomt_normuon"]["micro_batch_size"] == 8
    assert by_name["gen1_iso_bal_1408_3to1_fnone_normuon"]["film_mode"] == "none"
    assert by_name["gen1_iso_bal_1408_3to1_fnone_normuon"]["micro_batch_size"] == 4
    assert by_name["gen1_pyra_hhaa_fnone_normuon"]["film_mode"] == "none"
    assert by_name["gen1_pyra_hhaa_fnone_normuon"]["micro_batch_size"] == 4

    parser = build_vos_arg_parser()
    for r in res["runs"]:
        assert r["compile"] is False
        cmd = r["cmd"]
        assert "--no-compile" in cmd
        assert "--ema-decays" in cmd
        assert cmd[cmd.index("--ema-decays") + 1] == "0.97,0.985,0.99,0.995"
        parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
        assert parsed.micro_batch_size == r["micro_batch_size"]
        assert parsed.compile is False
        assert parsed.ema_decays == "0.97,0.985,0.99,0.995"
        if r["run_name"].endswith("_fnone_normuon"):
            assert parsed.film_mode == "none"

    # Verify overrides also propagate cleanly into gen2_full
    res_full = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa,stream_mem",
            "--optimizers",
            "normuon",
            "--force-mbs",
            "4",
            "--force-no-compile",
            "--preset-mbs-overrides",
            "stream_mem=8",
            "--dry-run",
        ]
    )
    f_by_name = {r["run_name"]: r for r in res_full["runs"]}
    assert f_by_name["full_pyra_hhaa_normuon"]["micro_batch_size"] == 4
    assert f_by_name["full_pyra_hhaa_normuon"]["compile"] is False
    assert f_by_name["full_stream_mem_normuon"]["micro_batch_size"] == 8
    assert f_by_name["full_stream_mem_normuon"]["compile"] is False


def test_plot_vos_results_gen1_max_raw_ema_and_gen2_ema_ranking(tmp_path: Path) -> None:
    res_dir = tmp_path / "results_vos"
    # In gen1_arch: fnone has higher Raw (63.50%) than baseline's EMA (62.00%), so max(Raw, EMA) MUST rank fnone #1!
    sp_g1_base = _make_synthetic_summary(
        res_dir / "gen1_pyra_hhaa_normuon",
        run_name="gen1_pyra_hhaa_normuon",
        model_preset="pyra_hhaa",
        model_family="pyra_unetr",
        optimizer="normuon",
        ema_jf=0.620,
        raw_jf=0.605,
        step_ms=110.0,
        wall_s=119.0,
        dataset_version="v3",
    )
    sp_g1_fnone = _make_synthetic_summary(
        res_dir / "gen1_pyra_hhaa_fnone_normuon",
        run_name="gen1_pyra_hhaa_fnone_normuon",
        model_preset="pyra_hhaa",
        model_family="pyra_unetr",
        optimizer="normuon",
        ema_jf=0.610,
        raw_jf=0.635,
        step_ms=104.0,
        wall_s=119.2,
        dataset_version="v3",
    )
    d_fnone = json.loads(sp_g1_fnone.read_text())
    d_fnone["film_mode"] = "none"
    sp_g1_fnone.write_text(json.dumps(d_fnone))
    assert sp_g1_base.is_file()

    # In gen2_full: okls_fast has higher Raw (74.50%) than normuon (72.80%),
    # but normuon has higher EMA (74.20% vs 73.80%) so gen2_full MUST rank normuon #1!
    for rn, opt, ejf, rjf, cjf in (
        ("full_pyra_hhaa_normuon", "normuon", 0.742, 0.728, 0.712),
        ("full_pyra_hhaa_okls_fast", "okls_fast", 0.738, 0.745, 0.705),
    ):
        sp = _make_synthetic_summary(
            res_dir / rn,
            run_name=rn,
            model_preset="pyra_hhaa",
            model_family="pyra_unetr",
            optimizer=opt,
            ema_jf=ejf,
            raw_jf=rjf,
            step_ms=112.0,
            wall_s=596.0,
            dataset_version="v3",
        )
        d = json.loads(sp.read_text())
        d["results"]["extra_val_ema_jf"] = cjf
        d["results"]["extra_val_raw_jf"] = round(cjf - 0.01, 4)
        sp.write_text(json.dumps(d))

    out = pvr.generate_all_outputs(res_dir, budget_s=600.0)
    md = Path(out["leaderboard_md"]).read_text()

    assert "sorted by `max(Raw, EMA) J&F`" in md
    assert "**Max(R,E)**" in md
    assert "sorted by `EMA J&F`" in md
    assert "63.50%" in md and "61.00%" in md
    assert "74.20%" in md and "72.80%" in md and "71.20%" in md
    # Check gen1_arch ranking order (fnone beats base via max(Raw, EMA))
    g1_section = md.split("## Phase `gen1_arch`")[1].split("## Step Timing")[0]
    assert g1_section.index("gen1_pyra_hhaa_fnone_normuon") < g1_section.index("gen1_pyra_hhaa_normuon")
    # Check gen2_full ranking order (normuon beats okls_fast via EMA J&F)
    g2_section = md.split("## Phase `gen2_full`")[1].split("## Phase `gen1_arch`")[0]
    assert g2_section.index("full_pyra_hhaa_normuon") < g2_section.index("full_pyra_hhaa_okls_fast")
    assert len(out["figures"]) == 4


def test_gen2_tune_aux_lr_spike_disqualification_winning_lr_and_full_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    cval = val_m.parent / "custom_val_videos.json"
    cval.write_text(json.dumps({"version": "custom_val_v1", "split": "val", "num_clips": 100, "T": 8, "H": 512, "W": 512, "shards": []}))
    out_dir = tmp_path / "results_vos"

    # Track every spec launched during two-stage gen2_tune
    executed: list[rvs.VOSRunSpec] = []

    def _fake_execute_run(self: rvs.VOSStudyRunner, spec: rvs.VOSRunSpec, **kwargs: object) -> dict[str, object]:
        executed.append(spec)
        spikes = 0
        score = 0.50
        if spec.optimizer == "adamw":
            # Highest score on lr=3e-4 -> shape_aux_lr clamps to 9e-4 floor (within [9e-4, 1.6e-3])
            if abs(spec.lr - 3.0e-4) < 1e-9:
                score = 0.62
                if spec.beta2 == pytest.approx(0.98):
                    score = 0.635  # b2_098 wins at winning LR!
        elif spec.optimizer == "normuon":
            # lr=4e-3 has HIGHER J&F (0.70) BUT 2 loss spikes -> MUST be disqualified in favor of lr=1e-3 (0.64)!
            if abs(spec.lr - 4.0e-3) < 1e-9:
                score, spikes = 0.70, 2
            elif abs(spec.lr - 1.0e-3) < 1e-9:
                score = 0.64
                if spec.aux_lr_custom:
                    score = 0.665  # aux1p5x wins at winning LR 1e-3!
        elif spec.optimizer == "kfac_fast":
            if abs(spec.lr - 3.0e-4) < 1e-9:
                score = 0.61
        return {
            "status": "ok",
            "run_name": spec.run_name,
            "phase": spec.phase,
            "model_preset": spec.model_preset,
            "optimizer": spec.optimizer,
            "lr": spec.lr,
            "aux_lr": spec.aux_lr,
            "aux_lr_custom": spec.aux_lr_custom,
            "weight_decay": spec.weight_decay,
            "beta2": spec.beta2,
            "optimizer_kwargs": dict(spec.optimizer_kwargs),
            "loss_spike_count": spikes,
            "raw_jf": score,
            "ema_jf": score - 0.005,
            "best_jf": score - 0.005,
            "max_jf": score,
        }

    monkeypatch.setattr(rvs.VOSStudyRunner, "execute_run", _fake_execute_run)
    tune_out = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_ws_2048_1to1_fnone",
            "--optimizers",
            "normuon,adamw,kfac_fast",
            "--include-secondary-knobs",
        ]
    )
    # 1. AdamW ran FIRST and set aux_lr_by_shape = 9e-4 (clamped floor!)
    assert executed[0].optimizer == "adamw"
    assert tune_out["aux_lr_by_shape"]["iso_ws_2048_1to1_fnone"] == pytest.approx(9.0e-4)
    # 2. Spiky normuon lr=4e-3 was disqualified -> secondary knobs ran at winning lr=1e-3 with aux_lr=9e-4!
    normuon_caut = next(s for s in executed if s.run_name.endswith("_normuon_caut"))
    assert normuon_caut.lr == pytest.approx(1.0e-3)
    assert normuon_caut.aux_lr == pytest.approx(9.0e-4)
    normuon_aux = next(s for s in executed if s.run_name.endswith("_normuon_aux1p5x"))
    assert normuon_aux.lr == pytest.approx(1.0e-3)
    assert normuon_aux.aux_lr == pytest.approx(9.0e-4 * 1.5)
    assert normuon_aux.aux_lr_custom is True
    # 3. K-FAC secondary knobs ran at winning lr=3e-4 with wd=0.01 and aux_lr=9e-4
    kfac_reld = next(s for s in executed if s.run_name.endswith("_kfac_fast_reld1p5"))
    assert kfac_reld.lr == pytest.approx(3.0e-4)
    assert kfac_reld.weight_decay == pytest.approx(0.01)
    assert kfac_reld.aux_lr == pytest.approx(9.0e-4)
    assert kfac_reld.optimizer_kwargs["rel_damping"] == pytest.approx(1.5)
    assert kfac_reld.optimizer_kwargs["subblock_size"] == 1024

    # 4. Now verify gen2_full consumes tuned_hparams.json cleanly with 600s EMA decays + custom_val!
    monkeypatch.undo()
    # Intentionally inject stale non-custom aux_lr=0.001 into kfac_fast entry to confirm aux_lr_by_shape wins!
    th_path = out_dir / "tuned_hparams.json"
    th = json.loads(th_path.read_text())
    th["best_by_shape_and_optimizer"]["iso_ws_2048_1to1_fnone::kfac_fast"]["aux_lr"] = 0.001
    th["best_by_shape_and_optimizer"]["iso_ws_2048_1to1_fnone::kfac_fast"]["aux_lr_custom"] = False
    th_path.write_text(json.dumps(th))

    full_out = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_ws_2048_1to1_fnone",
            "--optimizers",
            "adamw,normuon,kfac_fast,okls_fast,shampoo_fast",
            "--force-mbs",
            "4",
            "--force-no-compile",
            "--dry-run",
        ]
    )
    parser = build_vos_arg_parser()
    by_opt = {r["optimizer"]: parser.parse_args(r["cmd"][r["cmd"].index("second_opt.vos.train_vos") + 1 :]) for r in full_out["runs"]}
    for opt_name, parsed in by_opt.items():
        assert parsed.ema_decays == "0.98,0.99,0.995,0.997", f"Wrong gen2_full ema_decays on {opt_name}"
        assert parsed.extra_val_manifest == str(cval.resolve())
        assert parsed.micro_batch_size == 4
        assert parsed.compile is False
    # AdamW winning b2_098 carried into gen2_full
    assert by_opt["adamw"].lr == pytest.approx(3.0e-4)
    assert by_opt["adamw"].beta2 == pytest.approx(0.98)
    assert by_opt["adamw"].weight_decay == pytest.approx(0.10)
    # NorMuon winning custom aux_lr_mult=1.5 preserved
    assert by_opt["normuon"].lr == pytest.approx(1.0e-3)
    assert by_opt["normuon"].aux_lr == pytest.approx(1.35e-3)
    # K-FAC uses shape aux_lr_by_shape (9e-4), NOT stale 0.001, and keeps wd=0.01
    assert by_opt["kfac_fast"].lr == pytest.approx(3.0e-4)
    assert by_opt["kfac_fast"].aux_lr == pytest.approx(9.0e-4)
    assert by_opt["kfac_fast"].weight_decay == pytest.approx(0.01)
    # Untuned OKLS & Shampoo inherit base WD / LR + shape aux_lr
    assert by_opt["okls_fast"].weight_decay == pytest.approx(0.0303)
    assert by_opt["okls_fast"].aux_lr == pytest.approx(9.0e-4)
    assert by_opt["shampoo_fast"].lr == pytest.approx(1.5e-4)
    assert by_opt["shampoo_fast"].aux_lr == pytest.approx(9.0e-4)

    # Verify clamp_shape_aux_lr bounds ([9e-4, 1.6e-3] floor prevents trunk-limited AdamW from starving VOS decoder!)
    assert rvs.clamp_shape_aux_lr(4.0e-4) == pytest.approx(9.0e-4)
    assert rvs.clamp_shape_aux_lr(8.0e-4) == pytest.approx(9.0e-4)
    assert rvs.clamp_shape_aux_lr(1.2e-3) == pytest.approx(1.2e-3)
    assert rvs.clamp_shape_aux_lr(2.4e-3) == pytest.approx(1.6e-3)


def test_sequential_wave_merging_for_gen2_tune_and_gen2_full_plus_cli_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    seen_specs: list[rvs.VOSRunSpec] = []

    def _fake_exec(self: rvs.VOSStudyRunner, spec: rvs.VOSRunSpec, **kwargs: object) -> dict[str, object]:
        seen_specs.append(spec)
        base = 0.72 if spec.model_preset == "iso_ws_2048_1to3_fnone" else 0.68
        if spec.optimizer == "adamw" and abs(spec.lr - 3.0e-4) < 1e-9:
            base += 0.03
        elif spec.optimizer == "normuon" and abs(spec.lr - 2.0e-3) < 1e-9:
            base += 0.05
        elif spec.optimizer == "okls_fast" and abs(spec.lr - 3.5e-2) < 1e-9:
            base += 0.06
        return {
            "status": "ok",
            "run_name": spec.run_name,
            "phase": spec.phase,
            "model_preset": spec.model_preset,
            "optimizer": spec.optimizer,
            "lr": spec.lr,
            "aux_lr": spec.aux_lr,
            "aux_lr_custom": spec.aux_lr_custom,
            "weight_decay": spec.weight_decay,
            "beta2": spec.beta2,
            "optimizer_kwargs": dict(spec.optimizer_kwargs),
            "loss_spike_count": 0,
            "raw_jf": base,
            "ema_jf": base + 0.005,
            "best_jf": base + 0.005,
            "max_jf": base + 0.005,
        }

    monkeypatch.setattr(rvs.VOSStudyRunner, "execute_run", _fake_exec)

    # Wave 1: iso_ws_2048_1to3_fnone using --train-manifest alias & --budget-seconds 90.0 on gen2_tune!
    w1_tune = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_ws_2048_1to3_fnone",
            "--optimizers",
            "adamw,normuon",
            "--budget-seconds",
            "90.0",
        ]
    )
    assert w1_tune["tune_budget_seconds"] == pytest.approx(90.0)
    assert all(s.budget_seconds == pytest.approx(90.0) for s in seen_specs)
    w1_full = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_ws_2048_1to3_fnone",
            "--optimizers",
            "adamw,normuon",
            "--budget-seconds",
            "600.0",
        ]
    )
    assert len(w1_full["ranked_runs"]) == 2

    # Wave 2: pyra_hhaa into the SAME output-dir MUST MERGE (never overwrite Wave 1!)
    w2_tune = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa",
            "--optimizers",
            "adamw,normuon",
            "--budget-seconds",
            "90.0",
        ]
    )
    assert set(w2_tune["aux_lr_by_shape"].keys()) == {"iso_ws_2048_1to3_fnone", "pyra_hhaa"}
    assert set(w2_tune["best_by_shape_and_optimizer"].keys()) == {
        "iso_ws_2048_1to3_fnone::adamw",
        "iso_ws_2048_1to3_fnone::normuon",
        "pyra_hhaa::adamw",
        "pyra_hhaa::normuon",
    }
    assert len(w2_tune["runs"]) == 12  # 6 from Wave 1 + 6 from Wave 2, zero loss!

    w2_full = rvs.main(
        [
            "--phase",
            "gen2_full",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "pyra_hhaa",
            "--optimizers",
            "adamw,normuon",
            "--budget-seconds",
            "600.0",
        ]
    )
    full_names = [r["run_name"] for r in w2_full["ranked_runs"]]
    assert set(full_names) == {
        "full_iso_ws_2048_1to3_fnone_adamw",
        "full_iso_ws_2048_1to3_fnone_normuon",
        "full_pyra_hhaa_adamw",
        "full_pyra_hhaa_normuon",
    }
    # Sorted descending by best_jf across merged waves
    jfs = [r["best_jf"] for r in w2_full["ranked_runs"]]
    assert jfs == sorted(jfs, reverse=True)

    # Wave 1 single-optimizer add-on (okls_fast ONLY) MUST inherit Wave 1's existing aux_lr_by_shape (9e-4)!
    seen_specs.clear()
    w1_addon = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_ws_2048_1to3_fnone",
            "--optimizers",
            "okls_fast",
            "--budget-seconds",
            "90.0",
        ]
    )
    assert all(s.aux_lr == pytest.approx(9.0e-4) for s in seen_specs)
    assert "iso_ws_2048_1to3_fnone::okls_fast" in w1_addon["best_by_shape_and_optimizer"]
    assert "pyra_hhaa::normuon" in w1_addon["best_by_shape_and_optimizer"]
    assert len(w1_addon["runs"]) == 15  # 12 prior + 3 okls_fast, zero overwrites!


def test_warmup_overhead_cap_prevents_cold_jit_step_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Pure cap math: eager capped at 12.0s, compile capped at 45.0s, normal warmups untouched
    assert rvs.cap_warmup_overhead_s(5.5, compile_model=False) == pytest.approx(5.5)
    assert rvs.cap_warmup_overhead_s(58.4, compile_model=False) == pytest.approx(12.0)
    assert rvs.cap_warmup_overhead_s(28.0, compile_model=True) == pytest.approx(28.0)
    assert rvs.cap_warmup_overhead_s(75.0, compile_model=True) == pytest.approx(45.0)
    assert rvs.cap_warmup_overhead_s(-3.0, compile_model=False) == pytest.approx(0.0)

    latest_train, val_m = _make_fake_manifests(tmp_path)
    pinned = rvs.resolve_pinned_manifests(latest_train, val_m, verify_val_sha=True)
    out_dir = tmp_path / "results_vos"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Legacy inflated calibration_cache.json entry (60.0s cold Triton JIT spike on eager run!)
    spec_eager = rvs.VOSRunSpec(
        run_name="tune_iso_shampoo_lr0p0007",
        phase="gen2_tune",
        model_preset="iso_mid_1792_l12_1to3_fnone",
        optimizer="shampoo_fast",
        lr=7.0e-4,
        compile_model=False,
        budget_seconds=90.0,
    )
    key = rvs._calib_cache_key(spec_eager, 8)
    (out_dir / "calibration_cache.json").write_text(
        json.dumps({key: {"steady_step_ms": 240.0, "warmup_overhead_s": 60.0}})
    )
    runner = rvs.VOSStudyRunner(
        output_dir=out_dir,
        pinned=pinned,
        nproc=8,
        master_port=29540,
        resume=False,
        dry_run=False,
        filter_pat=None,
        safety_margin=1.015,
        torchrun_bin=rvs.DEFAULT_TORCHRUN,
    )
    steps, info = runner.ensure_calibrated_steps(spec_eager)
    # Without cap: floor((90-60)/(0.24*1.015)) = 123 starved steps.
    # With 12.0s cap: floor((90-12)/(0.24*1.015)) = 320 full steps!
    assert info["raw_warmup_s"] == pytest.approx(60.0)
    assert info["effective_warmup_s"] == pytest.approx(12.0)
    assert steps == rvs.compute_calibrated_steps(90.0, 240.0, 12.0, safety_margin=1.015)
    assert steps == 320
    out_txt = capsys.readouterr().out
    assert "raw_warmup_s=60.00s effective_warmup_s=12.00s" in out_txt

    # 3. Fresh probe path with --compile (raw=70.0s -> capped at 45.0s)
    spec_comp = rvs.VOSRunSpec(
        run_name="full_iso_shampoo_c1",
        phase="gen2_full",
        model_preset="iso_mid_1792_l12_1to3_fnone",
        optimizer="shampoo_fast",
        lr=7.0e-4,
        compile_model=True,
        budget_seconds=600.0,
    )

    def _fake_probe(cmd: list[str], *, log_path: Path, env: dict[str, str]) -> int:
        rn = cmd[cmd.index("--run-name") + 1]
        rdir = out_dir / rn
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "results": {
                        "iso_time_calibration": {"steady_step_ms": 200.0, "warmup_overhead_s": 70.0},
                        "peak_vram_allocated_gb": 52.0,
                    },
                    "timing_summary": {"step_total_ms": {"mean": 200.0}},
                }
            )
        )
        return 0

    monkeypatch.setattr(rvs, "_run_subprocess_guarded", _fake_probe)
    steps_c, info_c = runner.ensure_calibrated_steps(spec_comp)
    assert info_c["raw_warmup_s"] == pytest.approx(70.0)
    assert info_c["effective_warmup_s"] == pytest.approx(45.0)
    assert steps_c == rvs.compute_calibrated_steps(600.0, 200.0, 45.0, safety_margin=1.015)
    saved = json.loads((out_dir / "calibration_cache.json").read_text())
    ck = rvs._calib_cache_key(spec_comp, 8)
    assert saved[ck]["raw_warmup_s"] == pytest.approx(70.0)
    assert saved[ck]["effective_warmup_s"] == pytest.approx(45.0)
    assert saved[ck]["warmup_overhead_s"] == pytest.approx(45.0)


def test_gen3_optimizers_custom_spec_flags_and_occ_gated_leaderboard(tmp_path: Path) -> None:
    """Verify #319: 6 Gen 3 optimizers, Gen 3 train_vos CLI flags in custom spec, & Occ-Gated EMA J&F leaderboard."""
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    parser = build_vos_arg_parser()

    # 1. Verify all 6 new #314 optimizers emit valid gen2_tune + gen2_full commands with exact #319 defaults
    res_tune = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "delta_g16_v15_1792_1to1_2d1d",
            "--optimizers",
            ",".join(rvs.GEN3_OPTIMIZERS),
            "--include-secondary-knobs",
            "--dry-run",
        ]
    )
    by_opt_lr = {}
    for r in res_tune["runs"]:
        cmd = r["cmd"]
        parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
        if "_lr" in r["run_name"] and r["optimizer"] not in by_opt_lr:
            by_opt_lr[r["optimizer"]] = parsed

    assert set(by_opt_lr.keys()) == set(rvs.GEN3_OPTIMIZERS)
    okw_norokls = json.loads(by_opt_lr["nor_okls"].optimizer_kwargs)
    assert okw_norokls["max_precond_dim"] == 1792
    assert okw_norokls["q_poles"] == 6
    assert okw_norokls["refresh_freq"] == 25
    assert okw_norokls["cautious_wd"] is True
    assert by_opt_lr["nor_okls"].weight_decay == pytest.approx(0.0303)

    okw_nm2 = json.loads(by_opt_lr["normuon_v2"].optimizer_kwargs)
    assert okw_nm2["adamc_wd"] is True
    assert okw_nm2["cautious_wd"] is True
    assert okw_nm2["scale_mode"] == "mup_okls"
    assert by_opt_lr["normuon_v2"].weight_decay == pytest.approx(0.20)

    okw_skf = json.loads(by_opt_lr["sqrt_kfac"].optimizer_kwargs)
    assert okw_skf["power"] == pytest.approx(-0.5)
    assert okw_skf["exact_cov_tracking"] is True
    assert okw_skf["subblock_size"] == 1024
    assert okw_skf["refresh_freq"] == 25
    assert okw_skf["cautious_wd"] is True
    assert by_opt_lr["sqrt_kfac"].weight_decay == pytest.approx(0.01)

    # 2. Verify --phase custom --spec-file cleanly forwards ALL Gen 3 train_vos flags (defaults + per-run)
    spec_path = tmp_path / "gen3_full_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen3",
                "budget_seconds": 600.0,
                "defaults": {
                    "channels_last_2d": True,
                    "compile_conv_heads": True,
                    "ema_mode": "power",
                    "ema_power_sigmas": "0.015,0.025,0.045",
                    "zclip": True,
                    "zclip_zmax": 2.5,
                    "loss_version": "v2",
                    "loss_kwargs": {"lovasz_weight": 1.0, "tversky_weight": 0.75},
                    "aux_loss_weight": 0.35,
                    "aux_loss_min_weight": 0.10,
                    "occ_gate_thresh": 0.35,
                    "occ_aug_prob": 0.35,
                    "copy_paste_prob": 0.35,
                    "tiny_zoom_prob": 0.20,
                    "anchor_swap_prob": 0.15,
                    "temporal_stride_prob": 0.15,
                    "prompt_jitter_prob": 0.25,
                    "prompt_jitter_radius": 3,
                    "lr_schedule": "wsd",
                    "wsd_decay_frac": 0.22,
                    "min_lr_ratio": 0.02,
                    "inherit_default_opt_kwargs": True,
                },
                "runs": [
                    {
                        "run_name": "gen3_delta_g16_v15_norokls",
                        "model_preset": "delta_g16_v15_1792_1to1_2d1d",
                        "optimizer": "nor_okls",
                        "lr": 0.030,
                        "aux_lr": 0.0009,
                        "drop_path": 0.10,
                        "bucket_cap_mb": 32,
                    },
                    {
                        "run_name": "gen3_iso_2d1d_progres_norsqrtkfac",
                        "model_preset": "iso_mid_1792_l12_1to3_2d1d_s4convup_fnone",
                        "optimizer": "nor_sqrt_kfac",
                        "lr": 0.0015,
                        "aux_lr": 0.0009,
                        "drop_path": 0.05,
                        "prog_res_frac": 0.40,
                        "prog_res_size": 256,
                    },
                ],
            }
        )
    )
    res_g3 = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    assert len(res_g3["runs"]) == 2
    p_delta = parser.parse_args(res_g3["runs"][0]["cmd"][res_g3["runs"][0]["cmd"].index("second_opt.vos.train_vos") + 1 :])
    assert p_delta.channels_last_conv is True
    assert p_delta.compile_regions is True
    assert p_delta.ema_mode == "power"
    assert p_delta.ema_power_sigmas == "0.015,0.025,0.045"
    assert p_delta.zclip is True
    assert p_delta.zclip_zmax == pytest.approx(2.5)
    assert p_delta.loss_version == "v2"
    assert json.loads(p_delta.loss_kwargs)["lovasz_weight"] == pytest.approx(1.0)
    assert p_delta.aux_loss_weight == pytest.approx(0.35)
    assert p_delta.aux_loss_min_weight == pytest.approx(0.10)
    assert p_delta.occ_gate_threshold == pytest.approx(0.35)
    assert p_delta.occ_aug_prob == pytest.approx(0.35)
    assert p_delta.copy_paste_prob == pytest.approx(0.35)
    assert p_delta.tiny_zoom_prob == pytest.approx(0.20)
    assert p_delta.anchor_swap_prob == pytest.approx(0.15)
    assert p_delta.temporal_stride_prob == pytest.approx(0.15)
    assert p_delta.prompt_jitter_prob == pytest.approx(0.25)
    assert p_delta.prompt_jitter_radius == 3
    assert p_delta.drop_path == pytest.approx(0.10)
    assert p_delta.bucket_cap_mb == 32
    assert p_delta.min_lr_ratio == pytest.approx(0.02)
    assert json.loads(p_delta.optimizer_kwargs)["max_precond_dim"] == 1792

    p_iso = parser.parse_args(res_g3["runs"][1]["cmd"][res_g3["runs"][1]["cmd"].index("second_opt.vos.train_vos") + 1 :])
    assert p_iso.prog_res_frac == pytest.approx(0.40)
    assert p_iso.prog_res_size == 256
    assert p_iso.drop_path == pytest.approx(0.05)

    # 3. Verify plot_vos_results displays Occ-Gated EMA J&F alongside Ungated EMA J&F & Custom EMA J&F!
    res_plot_dir = tmp_path / "results_gen3_plot"
    for rn, pr, fam, opt, ejf, ogjf, rjf, cjf in (
        ("gen3_delta_g16_v15_norokls", "delta_g16_v15_1792_1to1_2d1d", "delta_grid", "nor_okls", 0.562, 0.614, 0.551, 0.805),
        ("gen3_iso_2d1d_norsqrtkfac", "iso_mid_1792_l12_1to3_2d1d_s4convup_fnone", "iso_fpn", "nor_sqrt_kfac", 0.548, 0.592, 0.539, 0.791),
    ):
        sp = _make_synthetic_summary(
            res_plot_dir / rn,
            run_name=rn,
            model_preset=pr,
            model_family=fam,
            optimizer=opt,
            ema_jf=ejf,
            raw_jf=rjf,
            step_ms=104.0,
            wall_s=595.0,
            dataset_version="v4",
        )
        d = json.loads(sp.read_text())
        d["results"]["final_ema_occ_gated_jf"] = ogjf
        d["results"]["final_val_occ_gated_jf"] = round(ogjf - 0.01, 4)
        d["results"]["final_val_ema"]["occ_gated_jf"] = ogjf
        d["results"]["extra_val_ema_jf"] = cjf
        sp.write_text(json.dumps(d))
        m_ext = rvs.extract_run_metrics(d)
        assert m_ext["occ_gated_ema_jf"] == pytest.approx(ogjf)

    out_plot = pvr.generate_all_outputs(res_plot_dir, budget_s=600.0)
    md = Path(out_plot["leaderboard_md"]).read_text()
    assert "**Occ-Gated EMA J&F:** **`61.40%`**" in md
    assert "**Occ-Gated EMA J&F**" in md
    assert "Custom EMA J&F" in md
    assert "56.20%" in md and "61.40%" in md and "80.50%" in md
    assert "NorOKLS" in md and "NorSqrtKFAC" in md
    assert len(out_plot["figures"]) == 4


def test_gen4_presets_and_cli_flag_forwarding(tmp_path: Path) -> None:
    """Verify #362: all 7 Gen 4 presets + Gen 4 FP8/R4 CLI flags, calib cache keys, & custom spec forwarding."""
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.train_vos import build_vos_arg_parser

    expected_gen4 = {
        "hymba_1792_l12_cla2_tnope": "hymba_parallel",
        "hymba_ws_2048_l8_cla2_tnope": "hymba_parallel",
        "dualscale_64h512_16a1792_l12": "dual_scale",
        "dualscale_64h512_16a2048_l8": "dual_scale",
        "corr4d_1792_l12_1to3_2d1d": "corr_4d",
        "corr4d_1792_l12_1to1_2d1d": "corr_4d",
        "delta_v2_g16_1792_l12_1to3": "delta_grid_v2",
        "delta_v2_g16_2048_l8_1to3": "delta_grid_v2",
    }
    actual_gen4 = {p["preset"]: p["family"] for p in rvs.GEN4_ARCH_PRESETS}
    assert actual_gen4 == expected_gen4

    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    spec_path = tmp_path / "gen4_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen4",
                "budget_seconds": 600.0,
                "defaults": {
                    "channels_last_2d": True,
                    "dataset_weights": "v4_balanced_hard",
                    "ema_mode": "power",
                    "ema_power_sigmas": "0.020,0.045,0.075",
                    "loss_version": "v2",
                    "occ_aug_prob": 0.35,
                    "copy_paste_prob": 0.35,
                    "tiny_zoom_prob": 0.20,
                    "anchor_swap_prob": 0.15,
                    "temporal_stride_prob": 0.15,
                    "prompt_jitter_prob": 0.25,
                    "prompt_jitter_radius": 3,
                    "aug_cooldown_frac": 0.25,
                    "occ_cooldown_floor": 0.15,
                    "empty_logit_cooldown_floor": 0.10,
                    "ohem_anneal_start": 0.35,
                    "ohem_anneal_end": 0.15,
                    "lovasz_weight": 0.45,
                },
                "runs": [
                    {
                        "run_name": "gen4_hymba_fp8_mxfp8",
                        "model_preset": "hymba_1792_l12_cla2_tnope",
                        "optimizer": "normuon",
                        "lr": 1.2e-3,
                        "fp8_linear": True,
                        "fp8_recipe": "mxfp8",
                        "prog_res_frac": 0.45,
                    },
                    {
                        "run_name": "gen4_dualscale_fp8_rowwise_occ0",
                        "model_preset": "dualscale_64h512_16a1792_l12",
                        "optimizer": "normuon_v2",
                        "lr": 1.8e-3,
                        "fp8_linear": True,
                        "fp8_recipe": "rowwise",
                        "occ_cooldown_floor": 0.0,
                        "prog_res_frac": 0.45,
                        "prog_res_size": 384,
                    },
                    {
                        "run_name": "gen4_corr4d_bf16",
                        "model_preset": "corr4d_1792_l12_1to3_2d1d",
                        "optimizer": "normuon",
                        "lr": 1.2e-3,
                    },
                    {
                        "run_name": "gen4_delta_v2_bf16",
                        "model_preset": "delta_v2_g16_2048_l8_1to3",
                        "optimizer": "normuon",
                        "lr": 1.2e-3,
                    },
                ],
            }
        )
    )
    res = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    assert len(res["runs"]) == 4

    def _flag_val(cmd: list[str], flag: str) -> str:
        idx = cmd.index(flag)
        return cmd[idx + 1]

    cmd0 = res["runs"][0]["cmd"]
    assert "--fp8-linear" in cmd0
    assert _flag_val(cmd0, "--fp8-recipe") == "mxfp8"
    assert _flag_val(cmd0, "--dataset-weights") == "v4_balanced_hard"
    assert _flag_val(cmd0, "--ema-power-sigmas") == "0.020,0.045,0.075"
    assert _flag_val(cmd0, "--aug-cooldown-frac") == "0.25"
    assert _flag_val(cmd0, "--occ-cooldown-floor") == "0.15"
    assert _flag_val(cmd0, "--empty-logit-cooldown-floor") == "0.1"
    assert _flag_val(cmd0, "--prog-res-frac") == "0.45"
    assert _flag_val(cmd0, "--prog-res-size") == "384"
    assert _flag_val(cmd0, "--ohem-anneal-start") == "0.35"
    assert _flag_val(cmd0, "--ohem-anneal-end") == "0.15"
    assert _flag_val(cmd0, "--lovasz-weight") == "0.45"

    cmd1 = res["runs"][1]["cmd"]
    assert "--fp8-linear" in cmd1
    assert _flag_val(cmd1, "--fp8-recipe") == "rowwise"
    assert _flag_val(cmd1, "--occ-cooldown-floor") == "0"

    cmd2 = res["runs"][2]["cmd"]
    assert "--fp8-linear" not in cmd2
    assert "--fp8-recipe" not in cmd2
    assert "--prog-res-size" not in cmd2

    # Verify _calib_cache_key distinguishes BF16 vs FP8 rowwise vs FP8 mxfp8 without perturbing BF16 legacy keys!
    s_bf16 = rvs.VOSRunSpec(run_name="a", phase="gen4", model_preset="iso_mid_1792_l12_1to3_2d1d_fnone", optimizer="normuon", lr=1.2e-3)
    s_rw = rvs.VOSRunSpec(run_name="b", phase="gen4", model_preset="iso_mid_1792_l12_1to3_2d1d_fnone", optimizer="normuon", lr=1.2e-3, fp8_linear=True, fp8_recipe="rowwise")
    s_mx = rvs.VOSRunSpec(run_name="c", phase="gen4", model_preset="iso_mid_1792_l12_1to3_2d1d_fnone", optimizer="normuon", lr=1.2e-3, fp8_linear=True, fp8_recipe="mxfp8")
    k_bf16 = rvs._calib_cache_key(s_bf16, 8)
    k_rw = rvs._calib_cache_key(s_rw, 8)
    k_mx = rvs._calib_cache_key(s_mx, 8)
    assert len({k_bf16, k_rw, k_mx}) == 3

    # Once train_vos.py & models.py land all Gen 4 flags/presets, verify exact 1:1 parser round-trip!
    parser = build_vos_arg_parser()
    live_opts = {opt for act in parser._actions for opt in act.option_strings}
    if "--fp8-linear" in live_opts and all(p in VOS_PRESETS for p in expected_gen4):
        for r in res["runs"]:
            cmd = r["cmd"]
            parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
            assert parsed.model_preset == r["model_preset"]
            assert parsed.dataset_weights == "v4_balanced_hard"


def test_gen4_optimizers_custom_wave_merge_and_headline_600s_custom_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #368: Gen 4 optimizers + shorthand kwargs, custom multi-wave summary merge, & 600s custom Overall Leader."""
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_vos"
    parser = build_vos_arg_parser()

    # 1. All 3 Gen 4 optimizers emit valid gen2_tune commands with exact #365 defaults
    res_tune = rvs.main(
        [
            "--phase",
            "gen2_tune",
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--shapes",
            "iso_mid_1792_l12_1to3_2d1d_fnone",
            "--optimizers",
            ",".join(rvs.GEN4_OPTIMIZERS),
            "--include-secondary-knobs",
            "--dry-run",
        ]
    )
    by_opt_lr = {}
    for r in res_tune["runs"]:
        cmd = r["cmd"]
        parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
        if "_lr" in r["run_name"] and r["optimizer"] not in by_opt_lr:
            by_opt_lr[r["optimizer"]] = parsed
    assert set(by_opt_lr.keys()) == set(rvs.GEN4_OPTIMIZERS)
    assert by_opt_lr["normuon_v25"].weight_decay == pytest.approx(0.06)
    assert json.loads(by_opt_lr["normuon_v25"].optimizer_kwargs)["mup_gamma"] == pytest.approx(0.5)
    assert json.loads(by_opt_lr["normuon_v25"].optimizer_kwargs)["aux_opt_mode"] == "cautious_adamw"
    assert by_opt_lr["hyb_norokls_normuon_v2"].weight_decay == pytest.approx(0.02)
    hyb2_kw = json.loads(by_opt_lr["hyb_norokls_normuon_v2"].optimizer_kwargs)
    assert hyb2_kw["q_poles"] == 4 and hyb2_kw["mlp_wd"] == pytest.approx(0.06) and hyb2_kw["mlp_lr"] == pytest.approx(1.35e-3)
    assert by_opt_lr["psgd_kron"].weight_decay == pytest.approx(0.06)
    psgd_kw = json.loads(by_opt_lr["psgd_kron"].optimizer_kwargs)
    assert psgd_kw["max_size_triangular"] == 2048 and psgd_kw["precond_lr"] == pytest.approx(0.20)

    # 2. Custom spec shorthand keys fold cleanly into --optimizer-kwargs AND multi-wave custom runs MERGE cleanly!
    w1_spec = tmp_path / "gen4_wave1.json"
    w1_spec.write_text(
        json.dumps(
            {
                "generation": "gen4c_full",
                "budget_seconds": 600.0,
                "runs": [
                    {
                        "run_name": "gen4c_1_normuon_v25",
                        "model_preset": "iso_mid_1792_l12_1to3_2d1d_fnone",
                        "optimizer": "normuon_v25",
                        "lr": 1.35e-3,
                        "mup_gamma": 0.5,
                        "ns_mode": "polar_express",
                        "conv_normuon": True,
                        "aux_cautious": True,
                    }
                ],
            }
        )
    )
    w2_spec = tmp_path / "gen4_wave2.json"
    w2_spec.write_text(
        json.dumps(
            {
                "generation": "gen4c_full",
                "budget_seconds": 600.0,
                "runs": [
                    {
                        "run_name": "gen4c_2_hyb_v2",
                        "model_preset": "iso_mid_1792_l12_1to3_2d1d_fnone",
                        "optimizer": "hyb_norokls_normuon_v2",
                        "lr": 2.8e-2,
                        "mlp_lr": 1.35e-3,
                        "mlp_wd": 0.06,
                        "q_poles": 4,
                    }
                ],
            }
        )
    )
    # Dry-run shorthand kwarg folding verification
    dry_w1 = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(w1_spec),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    p_w1 = parser.parse_args(dry_w1["runs"][0]["cmd"][dry_w1["runs"][0]["cmd"].index("second_opt.vos.train_vos") + 1 :])
    w1_kw = json.loads(p_w1.optimizer_kwargs)
    assert w1_kw == {
        "mup_gamma": 0.5,
        "ns_mode": "polar_express",
        "aux_conv_normuon": True,
        "aux_opt_mode": "cautious_adamw",
    }

    # Multi-wave execution merges Wave 1 + Wave 2 into gen4c_full_summary.json without clobbering Wave 1!
    def _fake_exec(self: rvs.VOSStudyRunner, spec: rvs.VOSRunSpec, **kwargs: object) -> dict[str, object]:
        jf = 0.512 if spec.optimizer == "normuon_v25" else 0.525
        return {
            "status": "ok",
            "run_name": spec.run_name,
            "phase": spec.phase,
            "model_preset": spec.model_preset,
            "optimizer": spec.optimizer,
            "best_jf": jf,
            "ema_jf": jf,
            "raw_jf": jf - 0.003,
        }

    monkeypatch.setattr(rvs.VOSStudyRunner, "execute_run", _fake_exec)
    rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(w1_spec),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
        ]
    )
    merged = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(w2_spec),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
        ]
    )
    names = [r["run_name"] for r in merged["ranked_runs"]]
    assert names == ["gen4c_2_hyb_v2", "gen4c_1_normuon_v25"]
    assert len(merged["spec_files"]) == 2
    saved_disk = json.loads((out_dir / "gen4c_full_summary.json").read_text())
    assert [r["run_name"] for r in saved_disk["ranked_runs"]] == names

    # 3. Verify plot_vos_results Headline Summary selects a 600s `phase="custom"` run (like gen3c_6_g3_0_normuon)
    #    over a lower-scoring `phase="gen2_full"` run, while ignoring short 120s custom screens!
    monkeypatch.undo()
    lb_dir = tmp_path / "results_lb_custom"
    _make_synthetic_summary(
        lb_dir / "full_wave1_okls",
        run_name="full_wave1_okls",
        model_preset="iso_mid_1792_l12_1to3_fnone",
        model_family="iso_fpn",
        optimizer="okls_fast",
        ema_jf=0.4366,
        raw_jf=0.4320,
        wall_s=590.0,
        dataset_version="v4",
    )
    sp_gen3c = _make_synthetic_summary(
        lb_dir / "gen3c_6_g3_0_normuon",
        run_name="gen3c_6_g3_0_normuon",
        model_preset="iso_mid_1792_l12_1to3_2d1d_fnone",
        model_family="iso_fpn",
        optimizer="normuon",
        ema_jf=0.4858,
        raw_jf=0.4833,
        wall_s=595.0,
        dataset_version="v4",
    )
    d3c = json.loads(sp_gen3c.read_text())
    d3c["results"]["final_ema_occ_gated_jf"] = 0.4863
    d3c["results"]["final_val_ema"]["occ_gated_jf"] = 0.4863
    sp_gen3c.write_text(json.dumps(d3c))
    # Short 120s custom screen with artificially higher score must NOT hijack 600s Overall Leader!
    _make_synthetic_summary(
        lb_dir / "custom_short_screen",
        run_name="custom_short_screen",
        model_preset="hymba_1792_l12_cla2_tnope",
        model_family="hymba_parallel",
        optimizer="normuon_v25",
        ema_jf=0.5500,
        raw_jf=0.5500,
        wall_s=118.0,
        dataset_version="v4",
    )
    out_lb = pvr.generate_all_outputs(lb_dir, budget_s=600.0)
    md = Path(out_lb["leaderboard_md"]).read_text()
    assert "**Overall Leader:** `gen3c_6_g3_0_normuon`" in md
    assert "**EMA Macro J&F:** **`48.58%`**" in md
    assert "**Occ-Gated EMA J&F:** **`48.63%`**" in md
    assert len(out_lb["figures"]) == 4


def test_prog_res_two_stage_blended_calibration_and_cache_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #386: prog_res calibration probes Stage-1 (12 steps) + Stage-2 (25 steps), blends ms & deducts 2.5s switch."""
    latest_train, val_m = _make_fake_manifests(tmp_path)
    pinned = rvs.resolve_pinned_manifests(latest_train, val_m, verify_val_sha=True)
    out_dir = tmp_path / "results_vos"
    out_dir.mkdir(parents=True, exist_ok=True)

    probed_cmds: list[list[str]] = []

    def _fake_probe(cmd: list[str], *, log_path: Path, env: dict[str, str]) -> int:
        probed_cmds.append(list(cmd))
        rn = cmd[cmd.index("--run-name") + 1]
        is_s1 = "--prog-res-frac" in cmd and float(cmd[cmd.index("--prog-res-frac") + 1]) >= 0.99
        rdir = out_dir / rn
        rdir.mkdir(parents=True, exist_ok=True)
        # Stage 1 (384^2) = 140 ms/st; Stage 2 (512^2) = 200 ms/st; warmup = 6.0s
        ms = 140.0 if is_s1 else 200.0
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "results": {
                        "iso_time_calibration": {"steady_step_ms": ms, "warmup_overhead_s": 6.0},
                        "peak_vram_allocated_gb": 48.0,
                    },
                    "timing_summary": {"step_total_ms": {"mean": ms}},
                }
            )
        )
        return 0

    monkeypatch.setattr(rvs, "_run_subprocess_guarded", _fake_probe)
    runner = rvs.VOSStudyRunner(
        output_dir=out_dir,
        pinned=pinned,
        nproc=8,
        master_port=29540,
        resume=False,
        dry_run=False,
        filter_pat=None,
        safety_margin=1.015,
        torchrun_bin=rvs.DEFAULT_TORCHRUN,
    )

    spec_prog = rvs.VOSRunSpec(
        run_name="g4b_0_ctrl_r4star_g3_0",
        phase="gen4b",
        model_preset="iso_mid_1792_l12_1to3_2d1d_fnone",
        optimizer="normuon_v25",
        lr=1.35e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        fp8_bf16_cooldown_frac=0.10,
        prog_res_frac=0.45,
        prog_res_size=384,
        budget_seconds=120.0,
    )
    steps_prog, info_prog = runner.ensure_calibrated_steps(spec_prog)

    # 1. Fired exactly 2 probes: Stage-2 (25 steps, no prog-res) + Stage-1 (12 steps, prog-res-frac=1.0, warmup-timing-steps=4)
    assert len(probed_cmds) == 2
    c_s2, c_s1 = probed_cmds[0], probed_cmds[1]
    assert c_s2[c_s2.index("--steps") + 1] == str(rvs.CALIB_PROBE_STEPS)
    assert "--prog-res-frac" not in c_s2
    assert c_s1[c_s1.index("--steps") + 1] == str(rvs.CALIB_STAGE1_PROBE_STEPS)
    assert c_s1[c_s1.index("--prog-res-frac") + 1] == "1"
    assert c_s1[c_s1.index("--prog-res-size") + 1] == "384"
    assert c_s1[c_s1.index("--warmup-timing-steps") + 1] == str(rvs.CALIB_STAGE1_WARMUP_TIMING_STEPS)
    # Probes must disable mid-probe FP8->BF16 switch!
    assert float(c_s2[c_s2.index("--fp8-bf16-cooldown-frac") + 1]) == pytest.approx(0.0)
    assert float(c_s1[c_s1.index("--fp8-bf16-cooldown-frac") + 1]) == pytest.approx(0.0)

    # 2. Exact blended step math: 0.45*140 + 0.55*200 = 173.0 ms, warmup = 6.0 + 2.5 = 8.5s
    expected_blended = 0.45 * 140.0 + 0.55 * 200.0
    expected_steps = rvs.compute_calibrated_steps(120.0, expected_blended, 6.0 + 2.5, safety_margin=1.015)
    assert info_prog["stage1_step_ms"] == pytest.approx(140.0)
    assert info_prog["stage2_step_ms"] == pytest.approx(200.0)
    assert info_prog["blended_step_ms"] == pytest.approx(expected_blended)
    assert info_prog["switch_overhead_s"] == pytest.approx(2.5)
    assert steps_prog == expected_steps
    # Must strictly utilize ~95-98% of budget and be substantially higher than 512^2-only steps!
    steps_s2_only = rvs.compute_calibrated_steps(120.0, 200.0, 6.0, safety_margin=1.015)
    assert steps_prog > steps_s2_only + 50

    # 3. Reusing same shape with prog_res_frac=0.0 hits cached Stage-2 entry (0 extra probes!)
    spec_noprog = rvs.VOSRunSpec(
        run_name="g4b_0b_r4star_g3_0_noprog",
        phase="gen4b",
        model_preset="iso_mid_1792_l12_1to3_2d1d_fnone",
        optimizer="normuon_v25",
        lr=1.35e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        fp8_bf16_cooldown_frac=0.10,
        prog_res_frac=0.0,
        budget_seconds=120.0,
    )
    steps_np, info_np = runner.ensure_calibrated_steps(spec_noprog)
    assert len(probed_cmds) == 2  # Zero extra probes!
    assert info_np["source"] == "cache"
    assert steps_np == steps_s2_only

    # 4. Second prog_res call (even at 600s budget!) hits BOTH Stage-1 and Stage-2 cache (0 extra probes!)
    spec_prog_600 = rvs.VOSRunSpec(
        run_name="g4c_600s",
        phase="gen4c",
        model_preset="iso_mid_1792_l12_1to3_2d1d_fnone",
        optimizer="normuon_v25",
        lr=1.35e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        fp8_bf16_cooldown_frac=0.10,
        prog_res_frac=0.45,
        prog_res_size=384,
        budget_seconds=600.0,
    )
    steps_600, info_600 = runner.ensure_calibrated_steps(spec_prog_600)
    assert len(probed_cmds) == 2
    assert info_600["source"] == "cache"
    assert steps_600 == rvs.compute_calibrated_steps(600.0, expected_blended, 8.5, safety_margin=1.015)


def test_gen5_presets_r5_flags_plotting_and_cold_jit_budget_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #430: 6 Gen 5 presets, all 9 R5 CLI flags, Gen 5 plot families, and full-budget cold-JIT warmup cap."""
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.train_vos import build_vos_arg_parser

    expected_gen5 = {
        "corr4d_v2_1792_l12_1to3": "corr_4d_v2",
        "corr4d_v2_2048_l8_1to3": "corr_4d_v2",
        "corr4d_v2_2048_l8_1to1": "corr_4d_v2",
        "corr4d_v2_2048_l8_1to3_mhc2": "corr_4d_v2",
        "corrhymba_2048_l8_cla2": "corr_hymba_4d",
        "corrdelta_v3_2048_l8_1to3": "corr_delta_v3",
    }
    assert {p["preset"]: p["family"] for p in rvs.GEN5_ARCH_PRESETS} == expected_gen5
    for fam in ("corr_4d_v2", "corr_hymba_4d", "corr_delta_v3"):
        assert fam in pvr.FAMILY_MARKERS
        assert fam in pvr.FAMILY_LABELS

    # 1. Verify all 9 R5 CLI flags forward cleanly from custom JSON spec
    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_gen5"
    spec_path = tmp_path / "gen5_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen5b",
                "budget_seconds": 600.0,
                "defaults": {
                    "loss_version": "v2",
                    "dataset_weights": "v4_balanced_hard",
                    "occ_aug_prob": 0.40,
                    "occ_aug_v2": True,
                    "occ_max_frames": 4,
                    "copy_paste_prob": 0.20,
                    "hard_distractor_prob": 0.25,
                    "boundary_tversky_weight": 0.25,
                    "corr_aux_weight": 0.15,
                    "corr_aux_weight_end": 0.05,
                    "frame_photo_drift_prob": 0.40,
                    "frame_blur_prob": 0.15,
                    "occ_gate_sweep": "0.35,0.45,0.50,0.55,0.65",
                    "fp8_linear": True,
                    "fp8_recipe": "mxfp8",
                    "fp8_bf16_cooldown_frac": 0.10,
                    "prog_res_frac": 0.40,
                    "prog_res_size": 384,
                },
                "runs": [
                    {
                        "run_name": "gen5_corr4d_v2_2048",
                        "model_preset": "corr4d_v2_2048_l8_1to3",
                        "optimizer": "normuon_v25",
                        "lr": 1.2e-3,
                    },
                    {
                        "run_name": "gen5_corrhymba_2048",
                        "model_preset": "corrhymba_2048_l8_cla2",
                        "optimizer": "normuon_v25",
                        "lr": 1.2e-3,
                    },
                    {
                        "run_name": "gen5_corrdelta_v3_2048",
                        "model_preset": "corrdelta_v3_2048_l8_1to3",
                        "optimizer": "normuon_v25",
                        "lr": 1.2e-3,
                    },
                ],
            }
        )
    )
    res = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--train-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    assert len(res["runs"]) == 3

    def _flag_val(cmd: list[str], flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    cmd0 = res["runs"][0]["cmd"]
    assert "--occ-aug-v2" in cmd0
    assert _flag_val(cmd0, "--occ-max-frames") == "4"
    assert _flag_val(cmd0, "--hard-distractor-prob") == "0.25"
    assert _flag_val(cmd0, "--boundary-tversky-weight") == "0.25"
    assert _flag_val(cmd0, "--corr-aux-weight") == "0.15"
    assert _flag_val(cmd0, "--corr-aux-weight-end") == "0.05"
    assert _flag_val(cmd0, "--frame-photo-drift-prob") == "0.4"
    assert _flag_val(cmd0, "--frame-blur-prob") == "0.15"
    assert _flag_val(cmd0, "--occ-gate-sweep") == "0.35,0.45,0.50,0.55,0.65"

    # Once train_vos.py & models.py land all Gen 5 flags/presets, verify exact 1:1 parser round-trip!
    parser = build_vos_arg_parser()
    live_opts = {opt for act in parser._actions for opt in act.option_strings}
    if "--occ-aug-v2" in live_opts and all(p in VOS_PRESETS for p in expected_gen5):
        for r in res["runs"]:
            parsed = parser.parse_args(r["cmd"][r["cmd"].index("second_opt.vos.train_vos") + 1 :])
            assert parsed.model_preset == r["model_preset"]
            assert parsed.occ_aug_v2 is True

    # 2. Verify full-budget (600s) cold-JIT+CG warmup cap deducts measured 28s/50s JIT cleanly while capping at 70s (12s on short screens)!
    assert rvs.MAX_EAGER_WARMUP_OVERHEAD_FULL_S == pytest.approx(70.0)
    assert rvs.cap_warmup_overhead_s(28.0, compile_model=False, budget_seconds=120.0) == pytest.approx(12.0)
    assert rvs.cap_warmup_overhead_s(28.0, compile_model=False, budget_seconds=600.0) == pytest.approx(28.0)
    assert rvs.cap_warmup_overhead_s(50.0, compile_model=False, budget_seconds=600.0) == pytest.approx(50.0)
    assert rvs.cap_warmup_overhead_s(90.0, compile_model=False, budget_seconds=600.0) == pytest.approx(
        rvs.MAX_EAGER_WARMUP_OVERHEAD_FULL_S
    )

    pinned = rvs.resolve_pinned_manifests(latest_train, val_m, verify_val_sha=True)
    cold_dir = tmp_path / "cold_calib"
    cold_dir.mkdir(parents=True, exist_ok=True)

    def _fake_cold_probe(cmd: list[str], *, log_path: Path, env: dict[str, str]) -> int:
        rn = cmd[cmd.index("--run-name") + 1]
        is_s1 = "--prog-res-frac" in cmd and float(cmd[cmd.index("--prog-res-frac") + 1]) >= 0.99
        rdir = cold_dir / rn
        rdir.mkdir(parents=True, exist_ok=True)
        ms = 138.0 if is_s1 else 198.0
        # Simulate real 8-GPU B300 cold Step-1 JIT (~28s)
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "results": {
                        "iso_time_calibration": {"steady_step_ms": ms, "warmup_overhead_s": 28.0},
                        "peak_vram_allocated_gb": 57.0,
                    },
                    "timing_summary": {"step_total_ms": {"mean": ms}},
                }
            )
        )
        return 0

    monkeypatch.setattr(rvs, "_run_subprocess_guarded", _fake_cold_probe)
    runner = rvs.VOSStudyRunner(
        output_dir=cold_dir,
        pinned=pinned,
        nproc=8,
        master_port=29540,
        resume=False,
        dry_run=False,
        filter_pat=None,
        safety_margin=1.015,
        torchrun_bin=rvs.DEFAULT_TORCHRUN,
    )
    sp_600 = rvs.VOSRunSpec(
        run_name="gen5_cold_600s",
        phase="gen5c",
        model_preset="corr4d_v2_2048_l8_1to3",
        optimizer="normuon_v25",
        lr=1.2e-3,
        prog_res_frac=0.40,
        prog_res_size=384,
        budget_seconds=600.0,
    )
    steps_cold, info_cold = runner.ensure_calibrated_steps(sp_600)
    blended_cold = 0.40 * 138.0 + 0.60 * 198.0
    # Deducts full 28.0s cold JIT + 2.5s switch + 3.0s cold transition cushion = 33.5s -> strictly <= 600.0s wall!
    assert info_cold["warmup_overhead_s"] == pytest.approx(28.0 + 2.5 + rvs.COLD_JIT_PROG_RES_EXTRA_OVERHEAD_S)
    assert steps_cold == rvs.compute_calibrated_steps(600.0, blended_cold, info_cold["warmup_overhead_s"], safety_margin=1.015)
    assert 28.0 + 5.5 + steps_cold * (blended_cold / 1000.0) * 1.015 <= 600.0

    # 3. Plot leaderboard renders all 3 new Gen 5 families cleanly
    monkeypatch.undo()
    lb_dir = tmp_path / "results_gen5_lb"
    for rn, pr, fam, jf in [
        ("gen5_1_corr4d_v2", "corr4d_v2_2048_l8_1to3", "corr_4d_v2", 0.6120),
        ("gen5_2_corrhymba", "corrhymba_2048_l8_cla2", "corr_hymba_4d", 0.5980),
        ("gen5_3_corrdelta_v3", "corrdelta_v3_2048_l8_1to3", "corr_delta_v3", 0.5840),
    ]:
        _make_synthetic_summary(
            lb_dir / rn,
            run_name=rn,
            model_preset=pr,
            model_family=fam,
            optimizer="normuon_v25",
            ema_jf=jf,
            raw_jf=jf - 0.004,
            wall_s=588.0,
            dataset_version="v4",
        )
    out_lb = pvr.generate_all_outputs(lb_dir, budget_s=600.0)
    assert len(out_lb["figures"]) == 4
    md = Path(out_lb["leaderboard_md"]).read_text()
    assert "**Overall Leader:** `gen5_1_corr4d_v2`" in md
    assert "corr4d_v2_2048_l8_1to3" in md
    assert "corrhymba_2048_l8_cla2" in md
    assert "corrdelta_v3_2048_l8_1to3" in md

    # 4. Verify #463 streamlined _calib_cache_key & model_overrides forwarding
    s_base = rvs.VOSRunSpec(
        run_name="base",
        phase="gen5b",
        model_preset="corr4d_v2_2048_l8_1to3",
        optimizer="normuon_v25",
        lr=1.2e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
    )
    s_r5_light = rvs.VOSRunSpec(
        run_name="light",
        phase="gen5b",
        model_preset="corr4d_v2_2048_l8_1to3",
        optimizer="normuon_v25",
        lr=1.2e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        occ_aug_v2=True,
        occ_max_frames=4,
        hard_distractor_prob=0.25,
        boundary_tversky_weight=0.25,
        frame_photo_drift_prob=0.40,
        frame_blur_prob=0.15,
        occ_gate_sweep="0.50,0.60,0.65,0.70,0.75,0.80",
    )
    s_corraux = rvs.VOSRunSpec(
        run_name="corraux",
        phase="gen5b",
        model_preset="corr4d_v2_2048_l8_1to3",
        optimizer="normuon_v25",
        lr=1.2e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        corr_aux_weight=0.10,
    )
    s_nos8 = rvs.VOSRunSpec(
        run_name="nos8",
        phase="gen5b",
        model_preset="corr4d_v2_2048_l8_1to3",
        optimizer="normuon_v25",
        lr=1.2e-3,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        model_kwargs={"use_s8_anchor_corr": False, "use_s8_aux": False},
    )
    k_base = rvs._calib_cache_key(s_base, 8)
    assert rvs._calib_cache_key(s_r5_light, 8) == k_base  # <0.2ms flags reuse calibration cache!
    assert rvs._calib_cache_key(s_corraux, 8) != k_base  # corr_aux_weight > 0 gets own probe!
    assert rvs._calib_cache_key(s_nos8, 8) != k_base  # model_overrides gets own probe!

    # Verify `model_overrides` alias in custom JSON spec maps cleanly to `--model-kwargs`
    mo_spec = tmp_path / "mo_spec.json"
    mo_spec.write_text(
        json.dumps(
            {
                "generation": "gen5b_mo",
                "budget_seconds": 120.0,
                "runs": [
                    {
                        "run_name": "g5b_9_nos8",
                        "model_preset": "corr4d_v2_2048_l8_1to3",
                        "optimizer": "normuon_v25",
                        "lr": 1.2e-3,
                        "model_overrides": {"use_s8_anchor_corr": False, "use_s8_aux": False},
                    }
                ],
            }
        )
    )
    _, mo_specs = rvs.load_custom_spec_file(mo_spec, default_budget_s=120.0)
    assert mo_specs[0].model_kwargs == {"use_s8_anchor_corr": False, "use_s8_aux": False}
    mo_cmd = rvs.build_torchrun_command(
        mo_specs[0],
        output_dir=tmp_path / "mo_out",
        train_manifest=str(latest_train.resolve()),
        val_manifest=str(val_m.resolve()),
    )
    parsed_mo = parser.parse_args(mo_cmd[mo_cmd.index("second_opt.vos.train_vos") + 1 :])
    assert json.loads(parsed_mo.model_kwargs) == {"use_s8_anchor_corr": False, "use_s8_aux": False}


def test_gen6_presets_optimizers_r6_flags_calib_cache_and_plotting(tmp_path: Path) -> None:
    """Verify #497: 4 Gen 6 presets, 3 Gen 6 optimizers, all 17 Gen 6 CLI flags, calib cache & plotting."""
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.train_vos import build_vos_arg_parser

    expected_gen6_presets = {
        "corr4d_v3_2048_l8_1to3": "corr_4d_v3",
        "corr4d_v3_2048_l8_roi": "corr_4d_v3",
        "corrgdn2_v2_2048_l8": "corr_4d_v2",
        "corrgdn2_v3_2048_l8": "corr_gdn2_v3",
        "corrdelta_v4_2048_l8_1to3": "corr_delta_v4",
        "corrgdn2_3to1_v2_2048_l8": "corr_4d_v2",
        "corrgdn2_3to1_asym_v2_2048_l8": "corr_4d_v2",
        "corrgdn2_3to1_mfbank_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_mfbank_gn_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_gn_2048_l8": "corr_4d_v2",
        "corrgdn2_m3_3to1_v2_2048_l8": "corr_4d_v2",
        "corrgdn2_m3_3to1_mfbank_gn_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_mfbank_2tap_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_mfbank_gn_2048_l8": "corr_gdn2_v3",
        "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_mfbank_2tap_2048_l8": "corr_gdn2_v3",
        "corrgdn2_m3_3to1_asym_2tap_2048_l8": "corr_4d_v2",
    }
    assert {p["preset"]: p["family"] for p in rvs.GEN6_ARCH_PRESETS} == expected_gen6_presets
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    expected_gen6_opts = ("hyb_norokls_normuon_v3", "hyb_norokls_v3_1s", "normuon_v3")
    assert rvs.GEN6_OPTIMIZERS == expected_gen6_opts
    for opt in expected_gen6_opts:
        assert opt in rvs.ALL_SUPPORTED_OPTIMIZERS
        assert opt in rvs.DEFAULT_OPT_KWARGS
        assert opt in rvs.DEFAULT_BASE_WDS
        assert opt in rvs.DEFAULT_BASE_LRS
        assert opt in rvs.DEFAULT_TUNE_LR_GRIDS
        assert opt in rvs.SECONDARY_KNOB_SWEEPS
        assert opt in pvr.OPT_COLORS and opt in pvr.OPT_LABELS
    for fam in ("corr_4d_v3", "corr_gdn2_v3", "corr_delta_v4"):
        assert fam in pvr.FAMILY_MARKERS and fam in pvr.FAMILY_LABELS

    # 1. Verify all 17 Gen 6 CLI flags forward cleanly from custom JSON spec
    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_gen6"
    spec_path = tmp_path / "gen6_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen6a",
                "budget_seconds": 600.0,
                "defaults": {
                    "loss_version": "v2",
                    "dataset_weights": "v4_balanced_hard",
                    "lr_schedule": "wsd",
                    "wsd_decay_type": "linear",
                    "wsd_decay_frac": 0.25,
                    "min_lr_ratio": 0.0,
                    "occ_joint_gamma_sweep": "0.5,0.75,1.0,1.25,1.5",
                    "occ_focal_gamma": 1.5,
                    "occ_pos_weight": 0.50,
                    "joint_empty_weight": 0.15,
                    "empty_max_logit_weight": 0.30,
                    "occ_detach_trunk": True,
                    "prompt_part_drop_prob": 0.20,
                    "tiny_zoom_in_prob": 0.20,
                    "aniso_ar_prob": 0.50,
                    "temporal_stride_v2": True,
                    "pointrend_weight": 0.25,
                    "eval_viterbi": True,
                    "eval_sam2long": True,
                    "ema_prox_gamma": 0.003,
                    "fp8_linear": True,
                    "fp8_recipe": "mxfp8",
                    "fp8_bf16_cooldown_frac": 0.10,
                },
                "runs": [
                    {
                        "run_name": "gen6_v3_hybv3",
                        "model_preset": "corr4d_v3_2048_l8_1to3",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.030,
                    },
                    {
                        "run_name": "gen6_v3_roi_1s",
                        "model_preset": "corr4d_v3_2048_l8_roi",
                        "optimizer": "hyb_norokls_v3_1s",
                        "lr": 0.030,
                    },
                    {
                        "run_name": "gen6_gdn2_nv3",
                        "model_preset": "corrgdn2_v3_2048_l8",
                        "optimizer": "normuon_v3",
                        "lr": 0.00145,
                    },
                    {
                        "run_name": "gen6_delta4_hybv3",
                        "model_preset": "corrdelta_v4_2048_l8_1to3",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.030,
                    },
                ],
            }
        )
    )
    res = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    assert len(res["runs"]) == 4

    def _fv(cmd: list[str], flag: str) -> str:
        return cmd[cmd.index(flag) + 1]

    cmd0 = res["runs"][0]["cmd"]
    assert _fv(cmd0, "--occ-joint-gamma-sweep") == "0.5,0.75,1.0,1.25,1.5"
    assert _fv(cmd0, "--occ-focal-gamma") == "1.5"
    assert _fv(cmd0, "--occ-pos-weight") == "0.5"
    assert _fv(cmd0, "--joint-empty-weight") == "0.15"
    assert _fv(cmd0, "--empty-max-logit-weight") == "0.3"
    assert "--occ-detach-trunk" in cmd0
    assert _fv(cmd0, "--prompt-part-drop-prob") == "0.2"
    assert _fv(cmd0, "--tiny-zoom-in-prob") == "0.2"
    assert _fv(cmd0, "--aniso-ar-prob") == "0.5"
    assert "--temporal-stride-v2" in cmd0
    assert _fv(cmd0, "--pointrend-weight") == "0.25"
    assert "--eval-viterbi" in cmd0
    assert "--eval-sam2long" in cmd0
    assert _fv(cmd0, "--wsd-decay-type") == "linear"
    assert _fv(cmd0, "--wsd-decay-frac") == "0.25"
    assert _fv(cmd0, "--min-lr-ratio") == "0"
    assert _fv(cmd0, "--ema-prox-gamma") == "0.003"

    # Once train_vos.py & models.py land all Gen 6 flags/presets, verify exact 1:1 parser round-trip!
    parser = build_vos_arg_parser()
    live_opts = {opt for act in parser._actions for opt in act.option_strings}
    if "--occ-joint-gamma-sweep" in live_opts and all(p in VOS_PRESETS for p in expected_gen6_presets):
        for r in res["runs"]:
            parsed = parser.parse_args(r["cmd"][r["cmd"].index("second_opt.vos.train_vos") + 1 :])
            assert parsed.model_preset == r["model_preset"]

    # 2. Zero-cost Gen 6 flags MUST NOT fragment _calib_cache_key!
    s_base = rvs.VOSRunSpec(
        run_name="g6_base",
        phase="gen6a",
        model_preset="corr4d_v3_2048_l8_1to3",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.030,
        fp8_linear=True,
        fp8_recipe="mxfp8",
    )
    s_r6 = rvs.VOSRunSpec(
        run_name="g6_full_r6",
        phase="gen6a",
        model_preset="corr4d_v3_2048_l8_1to3",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.030,
        fp8_linear=True,
        fp8_recipe="mxfp8",
        wsd_decay_type="linear",
        wsd_decay_frac=0.25,
        min_lr_ratio=0.0,
        occ_joint_gamma_sweep="0.5,0.75,1.0,1.25,1.5",
        occ_focal_gamma=1.5,
        occ_pos_weight=0.50,
        joint_empty_weight=0.15,
        empty_max_logit_weight=0.30,
        occ_detach_trunk=True,
        prompt_part_drop_prob=0.20,
        tiny_zoom_in_prob=0.20,
        aniso_ar_prob=0.50,
        temporal_stride_v2=True,
        pointrend_weight=0.25,
        eval_viterbi=True,
        eval_sam2long=True,
        ema_prox_gamma=0.003,
    )
    assert rvs._calib_cache_key(s_r6, 8) == rvs._calib_cache_key(s_base, 8)

    # 3. Plot leaderboard renders all 8 Gen 6 presets & 3 Gen 6 optimizers cleanly
    lb_dir = tmp_path / "results_gen6_lb"
    for rn, pr, fam, opt, jf in [
        ("gen6_1_v3", "corr4d_v3_2048_l8_1to3", "corr_4d_v3", "hyb_norokls_normuon_v3", 0.5620),
        ("gen6_2_roi", "corr4d_v3_2048_l8_roi", "corr_4d_v3", "hyb_norokls_v3_1s", 0.5580),
        ("gen6_3_gdn2v2", "corrgdn2_v2_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5560),
        ("gen6_4_gdn2", "corrgdn2_v3_2048_l8", "corr_gdn2_v3", "normuon_v3", 0.5510),
        ("gen6_5_delta4", "corrdelta_v4_2048_l8_1to3", "corr_delta_v4", "hyb_norokls_normuon_v3", 0.5470),
        ("gen6_6_3to1_v2", "corrgdn2_3to1_v2_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5600),
        ("gen6_7_3to1_asym", "corrgdn2_3to1_asym_v2_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5590),
        ("gen6_8_3to1_mfbank", "corrgdn2_3to1_mfbank_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5550),
        ("gen6_9_mfbank_gn", "corrgdn2_3to1_mfbank_gn_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5610),
        ("gen6_10_asym_gn", "corrgdn2_3to1_asym_gn_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5570),
        ("gen6_11_m3_v2", "corrgdn2_m3_3to1_v2_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5605),
        ("gen6_12_m3_mfbank", "corrgdn2_m3_3to1_mfbank_gn_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5615),
        ("gen6_13_2tap", "corrgdn2_3to1_mfbank_2tap_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5595),
        ("gen6_14_asym_mfb", "corrgdn2_3to1_asym_mfbank_gn_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5618),
        ("gen6_15_m3_asym_mfb", "corrgdn2_m3_3to1_asym_mfbank_gn_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5619),
        ("gen6_16_asym_mfb_2t", "corrgdn2_3to1_asym_mfbank_2tap_2048_l8", "corr_gdn2_v3", "hyb_norokls_normuon_v3", 0.5617),
        ("gen6_17_m3_asym_2t", "corrgdn2_m3_3to1_asym_2tap_2048_l8", "corr_4d_v2", "hyb_norokls_normuon_v3", 0.5616),
    ]:
        _make_synthetic_summary(
            lb_dir / rn,
            run_name=rn,
            model_preset=pr,
            model_family=fam,
            optimizer=opt,
            ema_jf=jf,
            raw_jf=jf - 0.003,
            wall_s=588.0,
            dataset_version="v4",
        )
    out_lb = pvr.generate_all_outputs(lb_dir, budget_s=600.0)
    assert len(out_lb["figures"]) == 4
    md = Path(out_lb["leaderboard_md"]).read_text()
    assert "**Overall Leader:** `gen6_1_v3`" in md
    for pr in expected_gen6_presets:
        assert pr in md


def test_v6b_lvos_balanced_weights_and_prefetcher_defaults() -> None:
    """Verify #651/#643/#653: v6b_lvos_balanced KKT shares, prefetcher defaults, entry_steps=6, schur_min_block=256."""
    import inspect
    import math
    from second_opt.vos.data import (
        AsyncVOSBatchPrefetcher,
        compute_v6_natocc_balanced_weights,
        compute_v6b_lvos_balanced_weights,
    )
    from second_opt.vos.train_vos import (
        SelfCalibratingStepBudget,
        build_vos_arg_parser,
        resolve_dataset_sampling_weights,
    )

    # 1. Exact KKT properties on synthetic v6b counts AND real train_manifest_v6b_lvos.json (when present)
    base_v6_counts = {
        "animaltrack": 17, "aot": 21, "argoverse_hd": 122, "bdd100k_mot": 4562, "bop_industrial": 150,
        "burst": 2065, "dancetrack": 260, "davis2017": 257, "droid": 236, "fred": 18,
        "imageomics_4k_drones": 52, "lvos_v2": 572, "lvvis": 7874, "mosev2": 6505, "nps_drones": 9,
        "objectron": 693, "openvid_hd": 1423, "personpath22": 375, "photoreal_flight_24": 18,
        "photoreal_tabletop_24": 36, "physicalai_manip": 162, "pvsg": 945, "sav": 25074,
        "smartspaces": 247, "songdo_traffic": 8, "sportsmot": 104, "synth_prototype_100": 262,
        "trackingnet": 4002, "trackingnet_b2": 997, "ua_detrac": 76, "uavdt": 316, "uco3d": 1490,
        "vidor": 8031, "xsvid_v2": 911, "youtube_ugc_4k": 95,
    }
    w_v6 = compute_v6_natocc_balanced_weights(base_v6_counts)
    assert math.isclose(sum(w_v6.values()), 1.0, abs_tol=1e-9)
    assert math.isclose(w_v6["sav"], 0.28, abs_tol=1e-9)
    assert math.isclose(w_v6["lvos_v2"], 5.0 * 572 / 100_000.0, abs_tol=1e-9)

    v6b_counts = dict(base_v6_counts)
    v6b_counts["lvos_v2"] = 3012
    w_v6b = compute_v6b_lvos_balanced_weights(v6b_counts)
    assert math.isclose(sum(w_v6b.values()), 1.0, abs_tol=1e-9)
    assert math.isclose(w_v6b["lvos_v2"], 0.070, abs_tol=1e-9)
    assert math.isclose(w_v6b["sav"], 0.275, abs_tol=1e-9)
    # All small hard custom domains stay bit-exact at their 6.5x cap
    for k_hard in ("aot", "fred", "animaltrack", "imageomics_4k_drones", "ua_detrac", "youtube_ugc_4k"):
        assert math.isclose(w_v6b[k_hard], w_v6[k_hard], abs_tol=1e-9), f"{k_hard} drifted!"
    # Resolver routes cleanly
    w_res = resolve_dataset_sampling_weights("v6b_lvos_balanced", dataset_counts=v6b_counts)
    assert isinstance(w_res, dict) and math.isclose(w_res["lvos_v2"], 0.070, abs_tol=1e-9)
    assert resolve_dataset_sampling_weights("v6b_lvos_balanced", dataset_counts=None) == "v6b_lvos_balanced"

    real_v6b = Path("/home/catid/second/data/manifests/train_manifest_v6b_lvos.json")
    if real_v6b.is_file():
        m_v6b = json.loads(real_v6b.read_text())
        real_counts = m_v6b.get("dataset_counts") or {}
        if real_counts:
            w_real = compute_v6b_lvos_balanced_weights(real_counts)
            assert math.isclose(sum(w_real.values()), 1.0, abs_tol=1e-9)
            assert math.isclose(w_real["lvos_v2"], 0.070, abs_tol=1e-9)
            other28 = 1.0 - sum(w_real[k] for k in ("sav", "mosev2", "lvvis", "lvos_v2", "burst", "davis2017", "pvsg"))
            assert 0.45 <= other28 <= 0.49

    # 2. #643 prefetcher & self-calib entry_steps + live schur_min_block=256 fix
    pf_sig = inspect.signature(AsyncVOSBatchPrefetcher.__init__).parameters
    assert pf_sig["n_slots"].default == 12
    assert pf_sig["gpu_queue_depth"].default == 3
    assert SelfCalibratingStepBudget().entry_steps_per_stage == 6
    parser = build_vos_arg_parser()
    assert parser.get_default("prefetch_slots") == 12
    train_src = Path("/home/catid/second/src/second_opt/vos/train_vos.py").read_text()
    assert "schur_min_block=256" in train_src
    assert "schur_min_block=512" not in train_src


def test_overlap_trunk_opt_and_roi_zoom_cli_and_best_swa_frac(tmp_path: Path) -> None:
    """Verify #651 CLI flags, calib-key isolation, and best_swa_frac reporting fix."""
    import math
    from second_opt.vos.train_vos import build_vos_arg_parser

    latest_train, val_m = _make_fake_manifests(tmp_path)
    out_dir = tmp_path / "results_g6e_full"
    spec_path = tmp_path / "g6e_full_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen6e_full",
                "budget_seconds": 600.0,
                "defaults": {
                    "dataset_weights": "v6b_lvos_balanced",
                    "overlap_trunk_opt": True,
                    "eval_sam2long": True,
                    "eval_sam2long_best_only": True,
                    "eval_roi_zoom": True,
                    "roi_zoom_mode": "causal_chunked",
                    "roi_zoom_area_thresh": 0.005,
                },
                "runs": [
                    {
                        "run_name": "g6e_full_smoke",
                        "model_preset": "corrgdn2_v2_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.030,
                    },
                ],
            }
        )
    )
    res = rvs.main(
        [
            "--phase",
            "custom",
            "--spec-file",
            str(spec_path),
            "--output-dir",
            str(out_dir),
            "--dataset-manifest",
            str(latest_train),
            "--val-manifest",
            str(val_m),
            "--dry-run",
        ]
    )
    cmd = res["runs"][0]["cmd"]
    assert "--overlap-trunk-opt" in cmd
    assert "--eval-roi-zoom" in cmd
    assert "--roi-zoom-mode" in cmd and cmd[cmd.index("--roi-zoom-mode") + 1] == "causal_chunked"
    assert "--roi-zoom-area-thresh" in cmd and cmd[cmd.index("--roi-zoom-area-thresh") + 1] == "0.005"

    parser = build_vos_arg_parser()
    parsed = parser.parse_args(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
    assert parsed.overlap_trunk_opt is True
    assert parsed.eval_roi_zoom is True
    assert parsed.roi_zoom_mode == "causal_chunked"
    assert math.isclose(parsed.roi_zoom_area_thresh, 0.005, abs_tol=1e-9)
    # Alias --stem-opt-overlap also works
    parsed_alias = parser.parse_args(["--run-name", "x", "--stem-opt-overlap"])
    assert parsed_alias.overlap_trunk_opt is True

    # Calib cache key: eval_roi_zoom MUST NOT fragment key; overlap_trunk_opt MUST change key!
    s_base = rvs.VOSRunSpec(
        run_name="b", phase="g6e", model_preset="corrgdn2_v2_2048_l8", optimizer="hyb_norokls_normuon_v3", lr=0.03
    )
    s_rz = rvs.VOSRunSpec(
        run_name="rz",
        phase="g6e",
        model_preset="corrgdn2_v2_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.03,
        eval_roi_zoom=True,
        roi_zoom_mode="causal_chunked",
        roi_zoom_area_thresh=0.005,
    )
    s_ovl = rvs.VOSRunSpec(
        run_name="ovl",
        phase="g6e",
        model_preset="corrgdn2_v2_2048_l8",
        optimizer="hyb_norokls_normuon_v3",
        lr=0.03,
        overlap_trunk_opt=True,
    )
    assert rvs._calib_cache_key(s_rz, 8) == rvs._calib_cache_key(s_base, 8)
    assert rvs._calib_cache_key(s_ovl, 8) != rvs._calib_cache_key(s_base, 8)

    # best_swa_frac reporting fix: both explicit and legacy best_swa_key fallback!
    for key_s, exp_f in [("swa_85", 0.85), ("swa_90", 0.90), ("swa_95", 0.95)]:
        legacy_sum = {
            "run_name": "leg",
            "results": {"best_swa_jf": 0.461, "best_swa_key": key_s},
            "training_config": {"clips_per_step": 32, "frames_per_step": 256},
            "timing_summary": {"step_total_ms": {"mean": 150.0}},
        }
        m_leg = rvs.extract_run_metrics(legacy_sum)
        assert m_leg["best_swa_key"] == key_s
        assert m_leg["best_swa_frac"] == exp_f
    explicit_sum = {
        "run_name": "exp",
        "results": {
            "best_swa_jf": 0.471,
            "best_swa_key": "swa_95",
            "best_swa_frac": 0.95,
            "final_val_ema": {"J_and_F": 0.472, "roi_zoom_jf": 0.476, "roi_zoom_hmm_bayes_jf": 0.480},
        },
        "training_config": {"clips_per_step": 32, "frames_per_step": 256},
        "timing_summary": {"step_total_ms": {"mean": 150.0}},
    }
    m_exp = rvs.extract_run_metrics(explicit_sum)
    assert m_exp["best_swa_frac"] == 0.95
    assert m_exp["roi_zoom_jf"] == 0.476
    assert m_exp["roi_zoom_hmm_bayes_jf"] == 0.480


def test_eval_roi_zoom_causality_guard_and_zero_baseline_mutation() -> None:
    """Verify #644 ROI-Zoom: strict causality (0.0 diff on t<=3 when t>=4 perturbed), edge prompts, ROI-Guard, and zero baseline drift."""
    import contextlib
    import torch
    import torch.nn as nn
    from second_opt.distributed import DistContext
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.train_vos import _eval_roi_zoom_batch, evaluate_vos_validation

    class _CausalStubModel(nn.Module):
        """Deterministic per-frame stub: predicts foreground where red channel > 0.5."""

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            # Strictly frame-local (no temporal mixing) -> guarantees clean causality check
            B, T, _, H, W = frames.shape
            red = frames[:, :, 0:1]
            mask_logits = (red - 0.5) * 12.0
            occ_logits = torch.full((B, T, 1), 3.0, device=frames.device, dtype=frames.dtype)
            return {"mask_logits": mask_logits, "occ_logits": occ_logits}

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    for dev in devices:
        model = _CausalStubModel().to(dev).eval()
        B, T, H, W = 4, 8, 128, 128
        frames = torch.zeros((B, T, 3, H, W), device=dev, dtype=torch.float32)
        prompt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)

        # Clip 0: 0px empty prompt -> must bypass untouched
        # Clip 1: 1px ultra-tiny prompt at corner (0, 0)
        prompt[1, 0, 0, 0] = 1.0
        frames[1, :, 0, 0:4, 0:4] = 1.0
        # Clip 2: 6px tiny prompt near interior (60..62, 60..63), moving slightly on t>=1
        prompt[2, 0, 60:62, 60:63] = 1.0
        for t in range(T):
            frames[2, t, 0, 60 + t : 63 + t, 60 + t : 64 + t] = 1.0
        # Clip 3: all-1 prompt (100% area) -> must bypass untouched
        prompt[3, 0, :, :] = 1.0
        frames[3, :, 0, :, :] = 1.0

        base_logits = torch.full((B, T, 1, H, W), -4.0, device=dev, dtype=torch.float32)
        base_occ = torch.full((B, T, 1), 2.0, device=dev, dtype=torch.float32)

        # 1. Strict Causality Check: perturb frames[:, 4:] & base_logits[:, 4:] drastically -> 0.0 diff on t<=3 AND boxes!
        out_a, occ_a, dbg_a = _eval_roi_zoom_batch(
            model,
            frames,
            prompt,
            base_logits,
            base_occ,
            contextlib.nullcontext,
            mode="causal_chunked",
            area_thresh=0.005,
            crop_size_tiny=64,
            crop_size_ultra=48,
            return_occ=True,
            return_debug=True,
        )
        frames_pert = frames.clone()
        frames_pert[:, 4:] = 1.0 - frames_pert[:, 4:]
        base_pert = base_logits.clone()
        base_pert[:, 4:] = 5.0
        out_b, occ_b, dbg_b = _eval_roi_zoom_batch(
            model,
            frames_pert,
            prompt,
            base_pert,
            base_occ,
            contextlib.nullcontext,
            mode="causal_chunked",
            area_thresh=0.005,
            crop_size_tiny=64,
            crop_size_ultra=48,
            return_occ=True,
            return_debug=True,
        )
        assert dbg_a["chunk1_boxes"] == dbg_b["chunk1_boxes"]
        assert dbg_a["chunk2_boxes"] == dbg_b["chunk2_boxes"]
        assert set(dbg_a["chunk1_boxes"].keys()) == {1, 2}  # 0px and all-1 bypassed!
        assert torch.max(torch.abs(out_a[:, :4] - out_b[:, :4])).item() == 0.0
        assert occ_a is not None and occ_b is not None
        assert torch.max(torch.abs(occ_a[:, :4] - occ_b[:, :4])).item() == 0.0
        # Bypassed clips (0 and 3) are bit-exact equal to base_logits!
        assert torch.equal(out_a[0], base_logits[0])
        assert torch.equal(out_a[3], base_logits[3])
        # Original base_logits was NEVER mutated in place!
        assert torch.all(base_logits == -4.0)

        # 2. ROI-Guard Rejection Checks:
        # (a) Out-of-box Pass-1 jump: Pass-1 confidently predicts object far away at (100:110, 100:110)
        base_jump = base_logits.clone()
        base_jump[2, 1, 0, 100:110, 100:110] = 6.0
        # (b) False-occlusion guard: Pass-1 sees object inside box (base_occ>=0.65, inside>=4), ROI predicts empty
        frames_empty_t2 = frames.clone()
        frames_empty_t2[2, 2] = 0.0
        base_jump[2, 2, 0, 60:64, 60:64] = 6.0
        # (c) Border-touch >35% guard: ROI predicts only on the top interior crop border of clip 2 at t=3
        y0_2, y1_2, x0_2, x1_2 = dbg_a["chunk1_boxes"][2]
        frames_empty_t2[2, 3] = 0.0
        frames_empty_t2[2, 3, 0, y0_2 : y0_2 + 2, x0_2 + 4 : x0_2 + 24] = 1.0

        out_g, _, dbg_g = _eval_roi_zoom_batch(
            model,
            frames_empty_t2,
            prompt,
            base_jump,
            base_occ,
            contextlib.nullcontext,
            mode="causal_chunked",
            area_thresh=0.005,
            crop_size_tiny=64,
            crop_size_ultra=48,
            return_occ=True,
            return_debug=True,
        )
        assert 1 not in dbg_g["accepted"][2]  # out-of-box jump rejected
        assert 2 not in dbg_g["accepted"][2]  # false-occlusion rejected
        assert 3 not in dbg_g["accepted"][2]  # >35% interior border-touch rejected
        assert torch.equal(out_g[2, 1], base_jump[2, 1])
        assert torch.equal(out_g[2, 2], base_jump[2, 2])
        assert torch.equal(out_g[2, 3], base_jump[2, 3])

        # 3. Zero Baseline Mutation inside full evaluate_vos_validation (both CPU & GPU packed paths!)
        targets = (frames[:, :, 0:1] > 0.5).to(torch.float32)
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=targets,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=(targets.sum(dim=(2, 3, 4)) > 0.5),
            ignore_pixel_mask=None,
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=None,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, device=dev, is_distributed=False)
        crit = VOSLoss()
        res_off = evaluate_vos_validation(
            model, [batch], crit, ctx, None, dataset_names=["lvos_v2"], eval_hmm_bayes=True, eval_roi_zoom=False  # type: ignore[arg-type]
        )
        res_on = evaluate_vos_validation(
            model, [batch], crit, ctx, None, dataset_names=["lvos_v2"], eval_hmm_bayes=True, eval_roi_zoom=True  # type: ignore[arg-type]
        )
        assert res_on["J_and_F"] == res_off["J_and_F"]
        assert res_on["J"] == res_off["J"]
        assert res_on["F"] == res_off["F"]
        assert res_on["val_loss"] == res_off["val_loss"]
        assert res_on["hmm_bayes_best_jf"] == res_off["hmm_bayes_best_jf"]
        assert "roi_zoom_jf" not in res_off
        assert "roi_zoom_jf" in res_on and "roi_zoom_hmm_bayes_jf" in res_on
        assert res_on["roi_zoom_mode"] == "causal_chunked"


def test_gen7_f1_f5_sprint_t16_cli_self_calib_and_screen_blueprint(tmp_path: Path) -> None:
    """Verify Gen 7 (#676): F1 NUMA pinning, F5 SelfCalib (hw,T,sprint)+C3, 5 presets, CLI flags & Gen 7A blueprint."""
    import re
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.train_vos import (
        SelfCalibratingStepBudget,
        _parse_cpulist,
        _select_numa_cpus_for_rank,
        build_vos_arg_parser,
        parse_prog_res_horizon_stages,
    )

    # 1. Exact 7 Gen 7/7B presets registered cleanly (76 -> 81 -> 83 total)
    expected_gen7 = {
        "corrgdn2_sprint_3to1_mfbank_2tap_2048_l8": "corr_gdn2_v3",
        "corrgdn2_sprint_2h2g4a_mfbank_2tap_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_mfbank_2tap_ic2_2048_l8": "corr_gdn2_v3",
        "corrgdn2_sprint_3to1_mfbank_2tap_ic2_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8": "corr_gdn2_v3",
        "corrgdn2_3to1_asym_mfbank_ps4x_ic2_2048_l8": "corr_gdn2_v3",
        "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8": "corr_gdn2_v3",
    }
    assert {p["preset"]: p["family"] for p in rvs.GEN7_ARCH_PRESETS} == expected_gen7
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111

    # 2. F1: NUMA cpulist parsing, disjoint rank CPU partitioning, and _make_ddp_env thread hygiene
    assert _parse_cpulist("0-3,8,10-11") == [0, 1, 2, 3, 8, 10, 11]
    assert _parse_cpulist("") == []
    gpu_cpulists = {
        0: list(range(0, 32)) + list(range(128, 160)),
        1: list(range(0, 32)) + list(range(128, 160)),
        2: list(range(32, 64)) + list(range(160, 192)),
        3: list(range(32, 64)) + list(range(160, 192)),
        4: list(range(64, 96)) + list(range(192, 224)),
        5: list(range(64, 96)) + list(range(192, 224)),
        6: list(range(96, 128)) + list(range(224, 256)),
        7: list(range(96, 128)) + list(range(224, 256)),
    }
    rank_sets = []
    for r in range(8):
        cpus = _select_numa_cpus_for_rank(
            r, 8, allowed_cpus=set(range(256)), gpu_cpulists=gpu_cpulists
        )
        assert len(cpus) == 32
        assert set(cpus) <= set(gpu_cpulists[r])
        rank_sets.append(set(cpus))
    # All 8 ranks receive strictly disjoint CPU slices covering all 256 logical CPUs!
    for i in range(8):
        for j in range(i + 1, 8):
            assert rank_sets[i].isdisjoint(rank_sets[j])
    assert len(set().union(*rank_sets)) == 256

    ddp_env = rvs._make_ddp_env()
    assert ddp_env["OMP_NUM_THREADS"] == "4"
    assert ddp_env["TORCH_INDUCTOR_COMPILE_THREADS"] == "4"

    # 3. F5 + Stage-4 T=16 + SPRINT: parse_prog_res_horizon_stages & SelfCalibratingStepBudget
    st_legacy = parse_prog_res_horizon_stages("256:0.15,384:0.35,512:0.50", 0.0, 384, 512, default_t_len=8)
    assert st_legacy == [(256, 8, 0.15), (384, 8, 0.50), (512, 8, 1.0)]
    st_t16 = parse_prog_res_horizon_stages(
        "256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20", 0.0, 384, 512, default_t_len=8
    )
    assert st_t16 == [(256, 8, 0.15), (384, 8, 0.40), (512, 8, 0.80), (512, 16, 1.0)]

    sc = SelfCalibratingStepBudget(
        target_budget_s=120.0,
        stages=st_t16,
        sprint_dense_cooldown_frac=0.20,
        is_sprint=True,
    )
    assert sc._res_prior_ratio(256, 384) == pytest.approx(1.16)
    assert sc._res_prior_ratio(384, 512) == pytest.approx(1.58)
    assert sc._res_prior_ratio(256, 512) == pytest.approx(1.84)

    # F5 tightened outlier filter: 1400ms cold JIT spike must NOT pollute steady_ms_for_key (~80ms)!
    for i in range(12):
        ms = 1400.0 if i in (0, 1, 7) else 80.0
        sc.record_step(i + 1, 256, ms, target_t=8, sprint_active=True)
    med_s1 = sc.steady_ms_for_key(256, 8, sprint_active=True, default_ms=150.0, window=15)
    assert med_s1 == pytest.approx(80.0, abs=1.0)
    est_tot, ends_c1 = sc.update_check1(step=12, elapsed_wall_s=2.0, ms_s1=med_s1)
    assert est_tot > 400 and len(ends_c1) == 4
    assert ends_c1[0] < ends_c1[1] < ends_c1[2] < ends_c1[3] == est_tot

    # Check 2 on stage 2 (512:8) and Check 3 on stage 3 (512:16) both produce valid monotonic total_steps!
    for j in range(10):
        sc.record_step(ends_c1[1] + 1 + j, 512, 125.0, target_t=8, sprint_active=True)
    tot_c2 = sc.update_check2(step=ends_c1[1] + 20, elapsed_wall_s=50.0, ms_final=125.0, stage_idx=2)
    assert tot_c2 > ends_c1[1] + 20
    assert sc.stage_end_steps is not None and len(sc.stage_end_steps) == 4
    for j in range(8):
        sc.record_step(sc.stage_end_steps[2] + 1 + j, 512, 310.0, target_t=16, sprint_active=False)
    tot_c3 = sc.update_check3(step=sc.stage_end_steps[2] + 10, elapsed_wall_s=95.0, ms_t16=310.0)
    assert tot_c3 > sc.stage_end_steps[2] + 10

    # 4. Gen 7 CLI flag forwarding, aliases (--unc-weight / --unc-loss-weight, --t16-manifest / --t16-real-manifest) & calib cache
    latest_train, val_m = _make_fake_manifests(tmp_path)
    t16_man = tmp_path / "train_manifest_v7_t16_real.json"
    t16_man.write_text(latest_train.read_text())
    spec_path = tmp_path / "gen7_custom_test.json"
    spec_path.write_text(
        json.dumps(
            {
                "generation": "gen7_test",
                "budget_seconds": 120.0,
                "defaults": {
                    "fp8_linear": True,
                    "fp8_recipe": "mxfp8",
                    "unc_loss_weight": 0.15,
                    "pass1_aux_weight": 0.25,
                    "fp8_sdpa": True,
                    "sprint_dense_cooldown_frac": 0.20,
                    "sprint_keep_ratio": 0.50,
                    "prog_res_stages": "256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20",
                    "t16_manifest": str(t16_man),
                    "t16_real_mix_prob": 0.70,
                    "synthetic_t16_mode": "gen7_safe",
                    "t16_occ_aug_prob": 0.0,
                },
                "runs": [
                    {
                        "run_name": "g7_test_base",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                    },
                    {
                        "run_name": "g7_test_no_fp8_sdpa",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                        "fp8_sdpa": False,
                    },
                    {
                        "run_name": "g7_test_diff_unc",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_2tap_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                        "unc_weight": 0.0,
                        "pass1_aux_weight": 0.0,
                    },
                ],
            }
        )
    )
    _, g7_specs = rvs.load_custom_spec_file(spec_path, default_budget_s=120.0)
    assert len(g7_specs) == 3
    cmd0 = rvs.build_torchrun_command(
        g7_specs[0],
        output_dir=tmp_path / "g7_out",
        train_manifest=str(latest_train.resolve()),
        val_manifest=str(val_m.resolve()),
    )
    parser = build_vos_arg_parser()
    parsed0 = parser.parse_args(cmd0[cmd0.index("second_opt.vos.train_vos") + 1 :])
    assert parsed0.unc_weight == pytest.approx(0.15)
    assert parsed0.pass1_aux_weight == pytest.approx(0.25)
    assert parsed0.fp8_sdpa is True
    assert parsed0.sprint_dense_cooldown_frac == pytest.approx(0.20)
    assert parsed0.sprint_keep_ratio == pytest.approx(0.50)
    assert str(parsed0.t16_manifest) == str(t16_man)
    assert parsed0.t16_real_mix_prob == pytest.approx(0.70)
    assert parsed0.synthetic_t16_mode == "gen7_safe"
    assert parsed0.t16_occ_aug_prob == pytest.approx(0.0)

    # Verify alias flags parse cleanly directly
    p_alias = parser.parse_args(["--run-name", "alias_test", "--unc-loss-weight", "0.22", "--t16-real-manifest", str(t16_man)])
    assert p_alias.unc_weight == pytest.approx(0.22)
    assert str(p_alias.t16_manifest) == str(t16_man)

    # Calib cache key: fp8_sdpa invalidates cache; loss weights unc_weight/pass1_aux_weight do NOT!
    k0 = rvs._calib_cache_key(g7_specs[0], 8)
    k_no_sdpa = rvs._calib_cache_key(g7_specs[1], 8)
    k_diff_unc = rvs._calib_cache_key(g7_specs[2], 8)
    assert k0 != k_no_sdpa
    assert k0 == k_diff_unc

    # 5. Validate `#697` / `#700` Step-90% OKLS flush rule + F1b/F6 + Gen 7B CLI flags, weights & plotting!
    import inspect
    import second_opt.vos.train_vos as _tv_mod
    from second_opt.vos.data import compute_v6b_lvos_balanced_weights

    tv_src = inspect.getsource(_tv_mod.train_vos)
    assert "progress <= 0.91 and rem_steps >= 200" in tv_src
    assert "progress <= 0.85" in tv_src
    assert "_pin_main_thread_single_core" in tv_src
    assert "pending_max = 50 if (time_budget_s >= 100.0 or self_calib_budget_s >= 100.0) else 10" in tv_src or "pending_max = 20 if (time_budget_s >= 100.0 or self_calib_budget_s >= 100.0) else 10" in tv_src

    # Verify --help renders cleanly without percent-formatting crash (train_vos.py:2951 fix!)
    help_text = parser.format_help()
    assert "--nvfp4-mlp" in help_text and "--t16-t8-interleave-prob" in help_text

    # Gen 7B CLI flags round-trip & calib cache key invalidation
    g7b_spec_path = tmp_path / "gen7b_custom_test.json"
    g7b_spec_path.write_text(
        json.dumps(
            {
                "generation": "gen7b_full",
                "budget_seconds": 600.0,
                "defaults": {
                    "fp8_linear": True,
                    "fp8_recipe": "mxfp8",
                    "fused_gn_gelu": True,
                    "nvfp4_mlp": True,
                    "nvfp4_min_m": 10000,
                    "nvfp4_skip_last_n": 1,
                    "fp8_sdpa": True,
                    "fp8_sdpa_allow_asym_t8": True,
                    "fp8_cd_flush_okls": "auto",
                    "t16_manifest": str(t16_man),
                    "t16_real_mix_prob": 0.70,
                    "t16_t8_interleave_prob": 0.50,
                },
                "runs": [
                    {
                        "run_name": "g7b_base",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                    },
                    {
                        "run_name": "g7b_no_nvfp4",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                        "nvfp4_mlp": False,
                    },
                    {
                        "run_name": "g7b_diff_interleave",
                        "model_preset": "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                        "t16_t8_interleave_prob": 0.0,
                        "fp8_cd_flush_okls": "never",
                    },
                ],
            }
        )
    )
    _, g7b_specs = rvs.load_custom_spec_file(g7b_spec_path, default_budget_s=600.0)
    cmd_7b = rvs.build_torchrun_command(
        g7b_specs[0],
        output_dir=tmp_path / "g7b_out",
        train_manifest=str(latest_train.resolve()),
        val_manifest=str(val_m.resolve()),
    )
    p7b = parser.parse_args(cmd_7b[cmd_7b.index("second_opt.vos.train_vos") + 1 :])
    assert p7b.fused_gn_gelu is True
    assert p7b.nvfp4_mlp is True
    assert p7b.nvfp4_min_m == 10000
    assert p7b.nvfp4_skip_last_n == 1
    assert p7b.fp8_sdpa is True
    assert p7b.fp8_sdpa_allow_asym_t8 is True
    assert p7b.fp8_cd_flush_okls == "auto"
    assert p7b.t16_t8_interleave_prob == pytest.approx(0.50)
    # Calib cache key: nvfp4_mlp invalidates; t16_t8_interleave_prob & fp8_cd_flush_okls do NOT!
    assert rvs._calib_cache_key(g7b_specs[0], 8) != rvs._calib_cache_key(g7b_specs[1], 8)
    assert rvs._calib_cache_key(g7b_specs[0], 8) == rvs._calib_cache_key(g7b_specs[2], 8)

    # Verify v6b_lvos_balanced preserves domain caps on smaller 12k-clip v7_t16_real manifest!
    t16_real_man = REPO_ROOT / "data" / "manifests" / "train_manifest_v7_t16_real.json"
    if t16_real_man.is_file():
        c16 = json.loads(t16_real_man.read_text())["dataset_counts"]
        w16 = compute_v6b_lvos_balanced_weights(c16)
        assert w16["sav"] == pytest.approx(0.275, abs=1e-6)
        assert w16["lvos_v2"] <= 0.070 + 1e-6
        assert w16["mosev2"] <= 0.075 + 1e-6
        assert w16["davis2017"] <= 0.006 + 1e-6

    # Verify plot_vos_results._is_full_budget_record recognizes gen6 / gen7 / _full!
    for ph in ("gen6", "gen7", "gen6e_full", "gen7b_full"):
        rec = pvr.VOSRunRecord(
            run_name=f"r_{ph}",
            phase=ph,
            dataset_version="v6b",
            model_preset="corrgdn2_3to1_asym_mfbank_ps4x_2048_l8",
            model_family="corr_gdn2_v3",
            optimizer="hyb_norokls_normuon_v3",
            film_mode="auto",
            params_m=395.5,
            train_wall_s=600.0,
            completed_steps=5000,
            total_clips_seen=160000,
            step_ms=116.5,
            harmonic_clips_s=274.7,
            harmonic_frames_s=2197.0,
            peak_vram_gb=33.4,
            loss_spikes=0,
            raw_jf=0.58,
            ema_jf=0.59,
            occ_gated_raw_jf=None,
            occ_gated_ema_jf=None,
            best_jf=0.59,
            max_jf=0.59,
            best_j=0.56,
            best_f=0.62,
            davis17_jf=0.70,
            sav_jf=0.52,
            lvos_v2_jf=0.55,
            occ_f1=0.90,
            occ_acc=0.90,
            best_ema_decay=0.105,
            custom_val_raw_jf=0.79,
            custom_val_ema_jf=0.80,
            timing_ms={},
            sum_ratio=1.0,
            val_history=[],
            train_sha=None,
            val_sha=None,
        )
        assert pvr._is_full_budget_record(rec) is True

    # 6. Validate @arch-critic's embedded 10 x 120s Gen 7A screen blueprint in docs/gen7a_screen_matrix.md!
    bp_doc = REPO_ROOT / "docs" / "gen7a_screen_matrix.md"
    if bp_doc.is_file():
        m = re.search(r"```json\s*(\{.*?\})\s*```", bp_doc.read_text(), flags=re.S)
        assert m is not None
        bp_json = tmp_path / "gen7a_blueprint.json"
        bp_json.write_text(m.group(1))
        gen_name, bp_specs = rvs.load_custom_spec_file(bp_json, default_budget_s=120.0)
        assert gen_name == "gen7a_screen"
        assert len(bp_specs) == 10
        for sp in bp_specs:
            cmd = rvs.build_torchrun_command(
                sp,
                output_dir=tmp_path / "bp_out",
                train_manifest=str(latest_train.resolve()),
                val_manifest=str(val_m.resolve()),
            )
            cli_tail = cmd[cmd.index("second_opt.vos.train_vos") + 1 :]
            # If a Gen 7 preset is still awaiting Lane 2 models.py landing, swap preset temporarily to test all other flags!
            if sp.model_preset not in VOS_PRESETS:
                idx_p = cli_tail.index("--model-preset") + 1
                cli_tail = list(cli_tail)
                cli_tail[idx_p] = "corrgdn2_3to1_asym_mfbank_2tap_2048_l8"
            p_bp = parser.parse_args(cli_tail)
            assert p_bp.run_name == sp.run_name

    # 7. Validate @arch-critic's embedded 8 x 600s Gen 7B Mega-Showdown blueprint in docs/gen7b_600s_matrix_plan.md!
    bp7b_doc = REPO_ROOT / "docs" / "gen7b_600s_matrix_plan.md"
    if bp7b_doc.is_file():
        m7b = re.search(r"```json\s*(\{.*?\})\s*```", bp7b_doc.read_text(), flags=re.S)
        assert m7b is not None
        bp7b_json = tmp_path / "gen7b_blueprint.json"
        bp7b_json.write_text(m7b.group(1))
        gen7b_name, bp7b_specs = rvs.load_custom_spec_file(bp7b_json, default_budget_s=600.0)
        assert gen7b_name == "gen7b_full"
        assert len(bp7b_specs) == 8
        for sp in bp7b_specs:
            cmd = rvs.build_torchrun_command(
                sp,
                output_dir=tmp_path / "bp7b_out",
                train_manifest=str(latest_train.resolve()),
                val_manifest=str(val_m.resolve()),
            )
            cli_tail = cmd[cmd.index("second_opt.vos.train_vos") + 1 :]
            if sp.model_preset not in VOS_PRESETS:
                idx_p = cli_tail.index("--model-preset") + 1
                cli_tail = list(cli_tail)
                cli_tail[idx_p] = "corrgdn2_3to1_asym_mfbank_ps4x_2048_l8"
            p_bp = parser.parse_args(cli_tail)
            assert p_bp.run_name == sp.run_name


def test_gen8_composed_s2l_rz_causality_c1_cache_c3_interleave_regional_fixes_and_screen_matrix(
    tmp_path: Path,
) -> None:
    """Verify Gen 8 (#722/#724/#731/#732/#733): Composed S2L+RZ-v2+HMM, c1_cache, C3 interleave fix, regional fixes & Gen 8A blueprint."""
    import contextlib
    import math
    import re
    import torch
    import torch.nn as nn
    from second_opt.distributed import DistContext
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.regional_compile import (
        REGIONAL_COMPILE_MODULE_ATTRS,
        patch_channels_last_1x1,
    )
    from second_opt.vos.train_vos import (
        SelfCalibratingStepBudget,
        _eval_roi_zoom_batch,
        build_vos_arg_parser,
        evaluate_vos_validation,
        parse_prog_res_horizon_stages,
        resolve_dataset_sampling_weights,
    )

    # 1. All 7 Gen 8/8B presets registered (83 -> 90) & present in live VOS_PRESETS
    expected_gen8 = {
        "corrgdn2_2h2g4a_asym_mfbank_ps4x_ic2_2048_l8": "corr_gdn2_v3",
        "corrgdn2_2h2g4a_asym_ptrbank_ps4x_2048_l8": "corr_gdn2_v3",
        "corrgdn2_2h0g6a_asym_mfbank_ps4x_2048_l8": "corr_gdn2_v3",
        "corryaad_2h2y4a_asym_mfbank_ps4x_2048_l8": "corr_gdn2_v3",
        "corrgdn2_l12_1536_asym_mfbank_ps4x_2048": "corr_gdn2_v3",
        "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8": "corr_gdn2_v3",
        "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8": "corr_gdn2_v3",
    }
    assert {p["preset"]: p["family"] for p in rvs.GEN8_ARCH_PRESETS} == expected_gen8
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    for pname, pfam in expected_gen8.items():
        if pname == "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8" and pname not in VOS_PRESETS:
            continue  # Temporarily allowed only while Lane 2 lands Preset #90 in models.py
        assert pname in VOS_PRESETS and VOS_PRESETS[pname]["family"] == pfam

    # 2. Gen 8 Systems Fixes: REGIONAL_COMPILE_MODULE_ATTRS & patch_channels_last_1x1 skipping PS4x.weight_net[0].conv
    assert "anchor_cv_in" in REGIONAL_COMPILE_MODULE_ATTRS
    assert "adj_corr_in" in REGIONAL_COMPILE_MODULE_ATTRS

    from second_opt.vos.models import SobelS4PixelShuffle4x as _RealPS4x

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = nn.Module()
            self.decoder.ps4x = _RealPS4x(64, 64)
            self.decoder.other_1x1 = nn.Conv2d(8, 8, kernel_size=1)

    dm = _DummyModel()
    dm.decoder.ps4x.weight_net[0].conv.weight.data = dm.decoder.ps4x.weight_net[0].conv.weight.data.contiguous()
    dm.decoder.other_1x1.weight.data = dm.decoder.other_1x1.weight.data.contiguous()
    n_patched = patch_channels_last_1x1(dm)
    # Real SobelS4PixelShuffle4x.weight_net[0].conv MUST stay contiguous (skipped -> 0 reducer.cpp:337 warnings!),
    # while other_1x1 and all other convs in ps4x get patched!
    assert n_patched >= 2
    assert dm.decoder.ps4x.weight_net[0].conv.weight.is_contiguous(memory_format=torch.contiguous_format)
    assert dm.decoder.other_1x1.weight.is_contiguous(memory_format=torch.channels_last)
    assert dm.decoder.ps4x.weight_net[1].conv.weight.is_contiguous(memory_format=torch.channels_last)

    # 3. #732 [self-calib C3] T=8/T=16 interleave formula (p_inter * ms_t8 + (1-p_inter) * ms_t16)
    st_t16 = parse_prog_res_horizon_stages("256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20", 0.0, 384, 512)
    sc_pure = SelfCalibratingStepBudget(
        target_budget_s=598.0, stages=st_t16, fp8_cooldown_frac=0.10, is_asym_kv=True, t16_t8_interleave_prob=0.0
    )
    sc_inter = SelfCalibratingStepBudget(
        target_budget_s=598.0, stages=st_t16, fp8_cooldown_frac=0.10, is_asym_kv=True, t16_t8_interleave_prob=0.50
    )
    # Prior ratio blends 50/50 -> 0.5*1.0 + 0.5*1.74 = 1.37 vs 1.74 pure
    assert sc_pure._stage_prior_ratio((512, 8), (512, 16)) == pytest.approx(1.74)
    assert sc_inter._stage_prior_ratio((512, 8), (512, 16)) == pytest.approx(1.37)
    # C3 with 120s remaining, ms_t16=204ms, ms_t8=120ms -> blended 162ms gives ~+150 more steps than pure 204ms!
    tot_pure = sc_pure.update_check3(step=3800, elapsed_wall_s=478.0, ms_t16=204.0)
    tot_inter = sc_inter.update_check3(step=3800, elapsed_wall_s=478.0, ms_t16=204.0, ms_t8=120.0)
    assert tot_inter - tot_pure >= 130
    # Verify exact analytical value: rem=120s, eff_base=162ms, cd_share=0.5, eff_s=0.162*(0.5+0.5*1.045)=0.165645s -> 724 steps!
    assert tot_inter == 3800 + int(math.floor(120.0 / (0.162 * (0.5 + 0.5 * 1.045))))

    # 4. Training-Free Composed SAM2Long-v2 + 3-Tier ROI-Zoom-v2 + Knee-HMM: causality, 3-tiers, c1_cache, Chunk-2 fallback & zero mutation!
    class _CountingStubModel(nn.Module):
        def __init__(self, occ_val: float = 3.0) -> None:
            super().__init__()
            self.occ_val = float(occ_val)
            self.call_shapes: list[tuple[int, int]] = []

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            B, T, _, H, W = frames.shape
            self.call_shapes.append((B, T))
            red = frames[:, :, 0:1]
            mask_logits = (red - 0.5) * 12.0
            occ_logits = torch.full((B, T, 1), self.occ_val, device=frames.device, dtype=frames.dtype)
            return {"mask_logits": mask_logits, "occ_logits": occ_logits}

    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))

    for dev in devs:
        H, W = 512, 512
        B, T = 4, 8
        frames = torch.zeros((B, T, 3, H, W), device=dev, dtype=torch.float32)
        prompt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
        # Clip 0: 100 px (0.038% < 0.20%) -> Tier 1 (crop=192) & < 256 px S2L guard!
        prompt[0, 0, 200:210, 200:210] = 1.0
        frames[0, :, 0, 200:210, 200:210] = 1.0
        # Clip 1: 900 px (0.343% in [0.20%, 0.50%)) -> Tier 2 (crop=256)
        prompt[1, 0, 200:230, 200:230] = 1.0
        frames[1, :, 0, 200:230, 200:230] = 1.0
        # Clip 2: 1936 px (0.739% in [0.50%, 1.00%)) -> Tier 3a (crop=320)
        prompt[2, 0, 200:244, 200:244] = 1.0
        frames[2, :, 0, 200:244, 200:244] = 1.0
        # Clip 3: 3136 px (1.196% in [1.00%, 1.50%)) -> Tier 3b (crop=352)
        prompt[3, 0, 200:256, 200:256] = 1.0
        frames[3, :, 0, 200:256, 200:256] = 1.0

        base_logits = torch.full((B, T, 1, H, W), -4.0, device=dev, dtype=torch.float32)
        base_occ = torch.full((B, T, 1), 2.5, device=dev, dtype=torch.float32)
        m_stub = _CountingStubModel(occ_val=3.0).to(dev).eval()

        # (a) 3-Tier box sizes & c1_cache sharing (2nd call has 4/4 cache hits -> ZERO Chunk-1 forward calls!)
        shared_c1: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
        out_v2, occ_v2, dbg1 = _eval_roi_zoom_batch(
            m_stub, frames, prompt, base_logits, base_occ, contextlib.nullcontext,
            area_thresh=0.015, ultra_area_thresh=0.0020, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            c1_cache=shared_c1, return_occ=True, return_debug=True,
        )
        assert (dbg1["chunk1_boxes"][0][1] - dbg1["chunk1_boxes"][0][0]) == 192
        assert (dbg1["chunk1_boxes"][1][1] - dbg1["chunk1_boxes"][1][0]) == 256
        assert (dbg1["chunk1_boxes"][2][1] - dbg1["chunk1_boxes"][2][0]) == 320
        assert (dbg1["chunk1_boxes"][3][1] - dbg1["chunk1_boxes"][3][0]) == 352
        assert dbg1["c1_cache_hits"] == 0 and len(shared_c1) == 4
        m_stub.call_shapes.clear()

        # Re-run with same c1_cache and perturbed t>=4 -> 4/4 Chunk-1 cache hits (only Chunk-2 T=5 runs!) & 0.0 diff on t<=3!
        frames_p = frames.clone()
        frames_p[:, 4:] = 1.0 - frames_p[:, 4:]
        out_v2b, _, dbg2 = _eval_roi_zoom_batch(
            m_stub, frames_p, prompt, base_logits, base_occ, contextlib.nullcontext,
            area_thresh=0.015, ultra_area_thresh=0.0020, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            c1_cache=shared_c1, return_occ=True, return_debug=True,
        )
        assert dbg2["c1_cache_hits"] == 4
        assert all(t_c == 5 for _, t_c in m_stub.call_shapes)  # ONLY Chunk-2 (1+4=5 frames) ran; 0 Chunk-1 calls!
        assert dbg1["chunk1_boxes"] == dbg2["chunk1_boxes"]
        assert dbg1["chunk2_boxes"] == dbg2["chunk2_boxes"]
        assert torch.max(torch.abs(out_v2[:, :4] - out_v2b[:, :4])).item() == 0.0

        # (b) Chunk-2 occlusion fallback: when Chunk 1 is occluded (occ_p < 0.70), anchor_t=0 & box2 expands 1.25x!
        m_occ = _CountingStubModel(occ_val=-2.0).to(dev).eval()
        low_occ = torch.full((B, T, 1), -2.0, device=dev, dtype=torch.float32)
        _, _, dbg_occ = _eval_roi_zoom_batch(
            m_occ, frames[:2], prompt[:2], base_logits[:2], low_occ[:2], contextlib.nullcontext,
            area_thresh=0.005, ultra_area_thresh=0.0020, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            return_occ=True, return_debug=True,
        )
        assert dbg_occ["c2_anchor_t"][0] == 0 and dbg_occ["c2_anchor_t"][1] == 0
        c1_s0 = dbg_occ["chunk1_boxes"][0][1] - dbg_occ["chunk1_boxes"][0][0]
        c2_s0 = dbg_occ["chunk2_boxes"][0][1] - dbg_occ["chunk2_boxes"][0][0]
        assert c2_s0 == int(math.ceil((1.25 * c1_s0) / 16.0) * 16)  # 192 * 1.25 = 240!

        # (c) Full evaluate_vos_validation: zero mutation to legacy keys + separate composed_s2l_rz* keys!
        targets = (frames[:, :, 0:1] > 0.5).to(torch.float32)
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=targets,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=(targets.sum(dim=(2, 3, 4)) > 0.5),
            ignore_pixel_mask=None,
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=None,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, device=dev, is_distributed=False)
        crit = VOSLoss()
        res_leg = evaluate_vos_validation(
            m_stub, [batch], crit, ctx, None, dataset_names=["lvos_v2"],
            eval_hmm_bayes=True, eval_sam2long=True, eval_roi_zoom=True, eval_composed_s2l_rz=False,  # type: ignore[arg-type]
        )
        res_comp = evaluate_vos_validation(
            m_stub, [batch], crit, ctx, None, dataset_names=["lvos_v2"],
            eval_hmm_bayes=True, eval_sam2long=True, eval_roi_zoom=True, eval_composed_s2l_rz=True,  # type: ignore[arg-type]
            composed_rz_area_thresh=0.010, composed_s2l_min_area=256.0,
        )
        for k_eq in ("J_and_F", "J", "F", "val_loss", "sam2long_jf", "sam2long_hmm_bayes_jf", "roi_zoom_jf", "roi_zoom_hmm_bayes_jf"):
            assert res_comp[k_eq] == res_leg[k_eq], f"Composed eval mutated legacy key {k_eq}!"
        assert "composed_s2l_rz_jf" not in res_leg
        assert "composed_s2l_rz_jf" in res_comp and "composed_s2l_rz_hmm_bayes_jf" in res_comp
        assert res_comp["composed_s2l_rz_area_thresh"] == pytest.approx(0.010)
        assert res_comp["composed_s2l_rz_s2l_min_area"] == pytest.approx(256.0)

    # 5. CLI flags, --help, --temporal-stride-prob 0.0, --bucket-cap-mb 32, extract_run_metrics, and v8_clean_balanced
    parser = build_vos_arg_parser()
    htxt = parser.format_help()
    for flag in ("--eval-composed-s2l-rz", "--distractor-loss-weight", "--composed-s2l-min-area", "--bucket-cap-mb"):
        assert flag in htxt

    assert resolve_dataset_sampling_weights("v8_clean_balanced", dataset_counts=None) == "v8_clean_balanced"
    notel_spec = tmp_path / "notel_spec.json"
    notel_spec.write_text(
        json.dumps(
            {
                "generation": "gen8a",
                "budget_seconds": 120.0,
                "defaults": {
                    "temporal_stride_prob": 0.25,
                    "temporal_stride_v2": True,
                    "bucket_cap_mb": 32,
                    "eval_composed_s2l_rz": True,
                },
                "runs": [
                    {
                        "run_name": "notel",
                        "model_preset": "corrgdn2_2h2g4a_asym_mfbank_ps4x_2048_l8",
                        "optimizer": "hyb_norokls_normuon_v3",
                        "lr": 0.03,
                        "temporal_stride_prob": 0.0,
                        "distractor_loss_weight": 0.20,
                    }
                ],
            }
        )
    )
    _, nt_specs = rvs.load_custom_spec_file(notel_spec, default_budget_s=120.0)
    s_notel = nt_specs[0]
    assert s_notel.temporal_stride_prob == 0.0 and s_notel.temporal_stride_v2 is False
    latest_train, val_m = _make_fake_manifests(tmp_path)
    cmd_nt = rvs.build_torchrun_command(
        s_notel, output_dir=tmp_path / "nt_out", train_manifest=str(latest_train), val_manifest=str(val_m)
    )
    assert "--temporal-stride-v2" not in cmd_nt
    assert "--temporal-stride-prob" not in cmd_nt
    assert "--bucket-cap-mb" in cmd_nt and cmd_nt[cmd_nt.index("--bucket-cap-mb") + 1] == "32"
    assert "--distractor-loss-weight" in cmd_nt and cmd_nt[cmd_nt.index("--distractor-loss-weight") + 1] == "0.2"
    assert "--eval-composed-s2l-rz" in cmd_nt
    p_nt = parser.parse_args(cmd_nt[cmd_nt.index("second_opt.vos.train_vos") + 1 :])
    assert p_nt.temporal_stride_prob == 0.0 and p_nt.temporal_stride_v2 is False
    assert p_nt.bucket_cap_mb == 32 and p_nt.distractor_loss_weight == pytest.approx(0.20)
    assert p_nt.eval_composed_s2l_rz is True

    m_ext = rvs.extract_run_metrics(
        {
            "run_name": "g8_ext",
            "results": {
                "final_val_ema": {
                    "J_and_F": 0.58,
                    "composed_s2l_rz_jf": 0.594,
                    "composed_s2l_rz_hmm_bayes_jf": 0.598,
                }
            },
            "training_config": {"clips_per_step": 32, "frames_per_step": 256},
            "timing_summary": {"step_total_ms": {"mean": 105.0}},
        }
    )
    assert m_ext["composed_s2l_rz_jf"] == pytest.approx(0.594)
    assert m_ext["composed_s2l_rz_hmm_bayes_jf"] == pytest.approx(0.598)

    # 6. Validate @arch-critic's embedded 10 x 120.0 s Gen 8A blueprint in docs/gen8a_screen_matrix.md!
    bp8a_doc = REPO_ROOT / "docs" / "gen8a_screen_matrix.md"
    if bp8a_doc.is_file():
        m8a = re.search(r"```json\s*(\{.*?\})\s*```", bp8a_doc.read_text(), flags=re.S)
        assert m8a is not None
        bp8a_json = tmp_path / "gen8a_blueprint.json"
        bp8a_json.write_text(m8a.group(1))
        gen8a_name, bp8a_specs = rvs.load_custom_spec_file(bp8a_json, default_budget_s=120.0)
        assert gen8a_name == "gen8a_screen"
        assert len(bp8a_specs) == 10
        by_name = {sp.run_name: sp for sp in bp8a_specs}
        assert by_name["g8a_1_no_teleport_stride"].temporal_stride_prob == 0.0
        assert by_name["g8a_2_ldist_020"].distractor_loss_weight == pytest.approx(0.20)
        assert by_name["g8a_9_chimera_v8_clean"].dataset_weights == "v8_clean_balanced"
        for sp in bp8a_specs:
            assert sp.eval_composed_s2l_rz is True
            assert sp.bucket_cap_mb == 32
            assert sp.model_preset in VOS_PRESETS
            cmd = rvs.build_torchrun_command(
                sp,
                output_dir=tmp_path / "bp8a_out",
                train_manifest=str(latest_train.resolve()),
                val_manifest=str(val_m.resolve()),
            )
            cli_tail = cmd[cmd.index("second_opt.vos.train_vos") + 1 :]
            p_bp = parser.parse_args(cli_tail)
            assert p_bp.run_name == sp.run_name
            assert p_bp.eval_composed_s2l_rz is True
            if sp.run_name in ("g8a_1_no_teleport_stride", "g8a_9_chimera_v8_clean"):
                assert p_bp.temporal_stride_prob == 0.0 and p_bp.temporal_stride_v2 is False


def test_gen8b_eval_tta_hflip_nvfp4_qkv_m24_and_600s_blueprint(tmp_path: Path) -> None:
    """Verify #763 §3 Tests #1-#3 (--eval-tta-hflip), --nvfp4-qkv, M24/TTA extraction, Preset #90 & Gen 8B 600s blueprint."""
    import contextlib
    import math
    import re
    import torch
    import torch.nn as nn
    from second_opt.distributed import DistContext
    from second_opt.vos.data import VOSBatch
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.models import VOS_PRESETS
    from second_opt.vos.train_vos import (
        _combine_binary_hflip_tta,
        _eval_model_forward_tta,
        _eval_roi_zoom_batch,
        build_vos_arg_parser,
        evaluate_vos_validation,
    )

    # 1. Spec §3 Test #2a: Exact probability-mean log-odds math & outlier immunity (z1=+4.0, z2=-6.0)
    z1_o = torch.tensor([[[[[4.0]]]]], dtype=torch.float32)
    z2_o = torch.tensor([[[[[-6.0]]]]], dtype=torch.float32)
    z_comb = _combine_binary_hflip_tta(z1_o, z2_o, spatial_unflip=True)
    p_comb = float(torch.sigmoid(z_comb).item())
    p_exp = 0.5 * (float(torch.sigmoid(torch.tensor(4.0)).item()) + float(torch.sigmoid(torch.tensor(-6.0)).item()))
    assert p_comb == pytest.approx(p_exp, abs=1e-5)
    assert p_comb > 0.48  # Naive logit mean gives sigmoid(-1.0) = 0.2689 -> false target drop!

    # 2. Flip-symmetric vs asymmetric stub models for Spec §3 Tests #1, #2, #3
    class _SymStubModel(nn.Module):
        """Strictly flip-equivariant per-frame model (counts every forward call)."""

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            self.calls += 1
            B, T, _, H, W = frames.shape
            red = frames[:, :, 0:1]
            mask_logits = (red - 0.5) * 10.0
            occ_logits = torch.full((B, T, 1), 2.5, device=frames.device, dtype=frames.dtype)
            return {"mask_logits": mask_logits, "occ_logits": occ_logits}

    class _AsymStubModel(nn.Module):
        """Asymmetric model with a right-half glitch (z=-6) so H-Flip TTA rescues it without mutating baseline."""

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, frames: torch.Tensor, prompt: torch.Tensor, return_aux: bool = False) -> dict[str, torch.Tensor]:
            self.calls += 1
            B, T, _, H, W = frames.shape
            red = frames[:, :, 0:1]
            mask_logits = (red - 0.5) * 8.0  # FG -> +4.0, BG -> -4.0
            # Inject an asymmetric spatial glitch strictly on the right quarter x >= 3*W//4!
            mask_logits = mask_logits.clone()
            mask_logits[:, :, :, :, (3 * W) // 4 :] = -6.0
            occ_logits = torch.full((B, T, 1), 2.5, device=frames.device, dtype=frames.dtype)
            return {"mask_logits": mask_logits, "occ_logits": occ_logits}

    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))

    for dev in devs:
        B, T, H, W = 2, 8, 128, 128
        frames = torch.zeros((B, T, 3, H, W), device=dev, dtype=torch.float32)
        prompt = torch.zeros((B, 1, H, W), device=dev, dtype=torch.float32)
        # Clip 0: small target on right quarter (hit by _AsymStubModel's glitch, rescued when flipped to left quarter!)
        prompt[0, 0, 56:64, 100:108] = 1.0  # 64 px (<0.5% -> triggers ROI-Zoom!)
        frames[0, :, 0, 56:64, 100:108] = 1.0
        # Clip 1: medium target on left half
        prompt[1, 0, 40:72, 16:48] = 1.0
        frames[1, :, 0, 40:72, 16:48] = 1.0
        targets = (frames[:, :, 0:1] > 0.5).to(torch.float32)

        # (a) Flip-equivariance check on _SymStubModel
        m_sym = _SymStubModel().to(dev).eval()
        z_tta, o_tta, z_orig, o_orig = _eval_model_forward_tta(
            m_sym, frames, prompt, contextlib.nullcontext, tta_hflip=True
        )
        assert m_sym.calls == 2
        assert torch.allclose(z_tta, z_orig, atol=1e-4)
        assert o_tta is not None and o_orig is not None and torch.allclose(o_tta, o_orig, atol=1e-4)

        # (b) Spec §3 Test #1 & #2: evaluate_vos_validation disabled parity, 0 extra forwards, unmutated val_loss & legacy keys
        batch = VOSBatch(
            frames=frames,
            prompt_mask=prompt,
            target_masks=targets,
            valid_frame_mask=torch.ones((B, T), device=dev, dtype=torch.bool),
            present_mask=(targets.sum(dim=(2, 3, 4)) > 0.5),
            ignore_pixel_mask=None,
            sample_weights=torch.ones((B,), device=dev, dtype=torch.float32),
            dataset_ids=torch.zeros((B,), device=dev, dtype=torch.int64),
            is_pad=None,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, device=dev, is_distributed=False)
        crit = VOSLoss()

        m_off = _AsymStubModel().to(dev).eval()
        res_off = evaluate_vos_validation(
            m_off, [batch], crit, ctx, None, dataset_names=["lvos_v2"],
            eval_hmm_bayes=True, eval_composed_s2l_rz=True, eval_tta_hflip=False,  # type: ignore[arg-type]
        )
        assert "tta_hflip_jf" not in res_off
        calls_off = m_off.calls

        for tta_mode in ("base", "full"):
            m_on = _AsymStubModel().to(dev).eval()
            res_on = evaluate_vos_validation(
                m_on, [batch], crit, ctx, None, dataset_names=["lvos_v2"],
                eval_hmm_bayes=True, eval_composed_s2l_rz=True,  # type: ignore[arg-type]
                eval_tta_hflip=True, eval_tta_hflip_mode=tta_mode,
            )
            assert m_on.calls > calls_off
            # 0.0 ULP zero-mutation guarantee on val_loss and ALL legacy keys!
            for k_leg in ("J_and_F", "J", "F", "val_loss", "hmm_bayes_best_jf", "composed_s2l_rz_jf", "composed_s2l_rz_hmm_bayes_jf"):
                assert res_on[k_leg] == res_off[k_leg], f"eval_tta_hflip ({tta_mode}) mutated legacy key {k_leg}!"
            assert res_on["tta_hflip_mode"] == tta_mode
            for k_tta in (
                "tta_hflip_jf",
                "tta_hflip",
                "tta_hflip_hmm_bayes_jf",
                "tta_hflip_hmm_bayes_best_gamma",
                "tta_hflip_composed_s2l_rz_jf",
                "tta_hflip_composed_s2l_rz_hmm_bayes_jf",
                "tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma",
            ):
                assert k_tta in res_on, f"Missing {k_tta} for mode={tta_mode}"

        # (c) Spec §3 Test #3: Composed ROI-Zoom + H-Flip TTA strict causality & c1_cache key isolation!
        base_l = torch.full((B, T, 1, H, W), -4.0, device=dev, dtype=torch.float32)
        base_o = torch.full((B, T, 1), 2.5, device=dev, dtype=torch.float32)
        shared_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
        m_iso = _AsymStubModel().to(dev).eval()
        out_notta, _, dbg_notta = _eval_roi_zoom_batch(
            m_iso, frames, prompt, base_l, base_o, contextlib.nullcontext,
            area_thresh=0.01, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            c1_cache=shared_cache, tta_hflip=False, return_occ=True, return_debug=True,
        )
        out_tta_a, _, dbg_tta_a = _eval_roi_zoom_batch(
            m_iso, frames, prompt, base_l, base_o, contextlib.nullcontext,
            area_thresh=0.01, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            c1_cache=shared_cache, tta_hflip=True, return_occ=True, return_debug=True,
        )
        # Key isolation: non-TTA stored (b, box1) and TTA stored (b, box1, "tta_hflip") — 0 cache hits across them!
        assert dbg_notta["c1_cache_hits"] == 0 and dbg_tta_a["c1_cache_hits"] == 0
        assert any(isinstance(k, tuple) and len(k) == 2 for k in shared_cache)
        assert any(isinstance(k, tuple) and len(k) == 3 and k[2] == "tta_hflip" for k in shared_cache)
        assert not torch.equal(out_notta[0], out_tta_a[0])

        # Perturbing frames[:, 4:] produces 0.0 diff on t<=3 AND bit-identical Chunk-1/2 boxes under tta_hflip=True!
        frames_pert = frames.clone()
        frames_pert[:, 4:] = 1.0 - frames_pert[:, 4:]
        out_tta_b, _, dbg_tta_b = _eval_roi_zoom_batch(
            m_iso, frames_pert, prompt, base_l, base_o, contextlib.nullcontext,
            area_thresh=0.01, use_v2_tiers=True, use_v2_chunk2_anchor=True,
            c1_cache=shared_cache, tta_hflip=True, return_occ=True, return_debug=True,
        )
        assert dbg_tta_b["c1_cache_hits"] >= 1
        assert dbg_tta_a["chunk1_boxes"] == dbg_tta_b["chunk1_boxes"]
        assert dbg_tta_a["chunk2_boxes"] == dbg_tta_b["chunk2_boxes"]
        assert torch.max(torch.abs(out_tta_a[:, :4] - out_tta_b[:, :4])).item() == 0.0

    # 3. CLI flags, --help, calib cache isolation, M24/TTA extract_run_metrics, and docs/gen8b_600s_matrix_plan.md!
    parser = build_vos_arg_parser()
    htxt = parser.format_help()
    for flag in (
        "--scale-jitter-prob",
        "--scale-jitter-range",
        "--zoom-out-mean-pad",
        "--compile-gpu-aug",
        "--eval-tta-hflip",
        "--eval-tta-hflip-best-only",
        "--eval-tta-hflip-mode",
        "--nvfp4-qkv",
        "--nvfp4-qkv-min-m",
        "--nvfp4-qkv-skip-first-n",
        "--nvfp4-qkv-skip-last-n",
        "--crossblock-l2",
    ):
        assert flag in htxt, f"Missing CLI flag {flag} in train_vos --help"

    # M24 multi-clip macro J&F + TTA extraction in extract_run_metrics
    m_g8b = rvs.extract_run_metrics(
        {
            "run_name": "g8b_metrics_test",
            "results": {
                "final_val_ema": {
                    "J_and_F": 0.6010,
                    "composed_s2l_rz_hmm_bayes_jf": 0.6210,
                    "tta_hflip_jf": 0.6060,
                    "tta_hflip_hmm_bayes_jf": 0.6140,
                    "tta_hflip_composed_s2l_rz_jf": 0.6240,
                    "tta_hflip_composed_s2l_rz_hmm_bayes_jf": 0.6295,
                },
                "extra_val_ema_jf": 0.8000,
                "extra_val_ema": {
                    "J_and_F": 0.8000,
                    "composed_s2l_rz_hmm_bayes_jf": 0.8250,
                    "tta_hflip_jf": 0.8060,
                    "tta_hflip_composed_s2l_rz_hmm_bayes_jf": 0.8310,
                    "per_dataset": {
                        "davis2017": {"JF": 0.80, "n_clips": 30},
                        "mosev2": {"JF": 0.60, "n_clips": 50},
                        "fred": {"JF": 0.20, "n_clips": 1},  # 1-clip domain excluded from M24!
                        "aot": {"JF": 0.99, "n_clips": 1},   # 1-clip domain excluded from M24!
                    },
                },
            },
            "training_config": {"clips_per_step": 32, "frames_per_step": 256},
            "timing_summary": {"step_total_ms": {"mean": 102.5}},
        }
    )
    # Multi-clip domains = {davis2017: 0.80, mosev2: 0.60} -> mean = 0.70 (excluding 1-clip fred & aot!)
    assert m_g8b["extra_val_ema_m24_jf"] == pytest.approx(0.70, abs=1e-6)
    assert m_g8b["tta_hflip_jf"] == pytest.approx(0.6060)
    assert m_g8b["tta_hflip_hmm_bayes_jf"] == pytest.approx(0.6140)
    assert m_g8b["tta_hflip_composed_s2l_rz_jf"] == pytest.approx(0.6240)
    assert m_g8b["tta_hflip_composed_s2l_rz_hmm_bayes_jf"] == pytest.approx(0.6295)
    assert m_g8b["extra_val_ema_composed_s2l_rz_hmm_bayes_jf"] == pytest.approx(0.8250)
    assert m_g8b["extra_val_ema_tta_hflip_jf"] == pytest.approx(0.8060)
    assert m_g8b["extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf"] == pytest.approx(0.8310)

    # Validate @arch-critic's embedded 8 x 600.0 s Gen 8B blueprint in docs/gen8b_600s_matrix_plan.md!
    latest_train, val_m = _make_fake_manifests(tmp_path)
    bp8b_doc = REPO_ROOT / "docs" / "gen8b_600s_matrix_plan.md"
    if bp8b_doc.is_file():
        m8b = re.search(r"```json\s*(\{.*?\})\s*```", bp8b_doc.read_text(), flags=re.S)
        assert m8b is not None
        bp8b_json = tmp_path / "gen8b_blueprint.json"
        bp8b_json.write_text(m8b.group(1))
        gen8b_name, bp8b_specs = rvs.load_custom_spec_file(bp8b_json, default_budget_s=600.0)
        assert gen8b_name == "gen8b_full"
        assert len(bp8b_specs) == 8
        by_name = {sp.run_name: sp for sp in bp8b_specs}
        s1 = by_name["g8b_1_ult3_ps4x_s14_flagship"]
        s2 = by_name["g8b_2_ult3_ps4x_q1_off_ab"]
        s3 = by_name["g8b_3_ult3_ps4x_sj0_ab"]
        s6 = by_name["g8b_6_ult3_2tap_ic2_flagship"]
        s7 = by_name["g8b_7_ult3_ps4x_v8_clean_ab"]
        assert s1.nvfp4_qkv is True and s2.nvfp4_qkv is False
        assert s1.scale_jitter_prob == pytest.approx(0.25) and s3.scale_jitter_prob == pytest.approx(0.0)
        assert s1.zoom_out_mean_pad is True
        assert s1.eval_tta_hflip is True and s1.eval_tta_hflip_best_only is True and s1.eval_tta_hflip_mode == "full"
        assert s6.model_preset == "corrgdn2_2h2g4a_asym_mfbank_2tap_ic2_2048_l8"
        assert s7.dataset_weights == "v8_clean_balanced"
        # Calib cache key: nvfp4_qkv invalidates cache (s1 != s2); scale_jitter & eval_tta_hflip do NOT (s1 == s3)!
        assert rvs._calib_cache_key(s1, 8) != rvs._calib_cache_key(s2, 8)
        assert rvs._calib_cache_key(s1, 8) == rvs._calib_cache_key(s3, 8)

        for sp in bp8b_specs:
            cmd = rvs.build_torchrun_command(
                sp,
                output_dir=tmp_path / "bp8b_out",
                train_manifest=str(latest_train.resolve()),
                val_manifest=str(val_m.resolve()),
            )
            cli_tail = list(cmd[cmd.index("second_opt.vos.train_vos") + 1 :])
            if sp.model_preset not in VOS_PRESETS:
                idx_p = cli_tail.index("--model-preset") + 1
                cli_tail[idx_p] = "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
            p_bp = parser.parse_args(cli_tail)
            assert p_bp.run_name == sp.run_name
            assert p_bp.eval_tta_hflip is True
            assert p_bp.eval_tta_hflip_best_only is True
            assert p_bp.eval_tta_hflip_mode == "full"
            assert p_bp.nvfp4_qkv is sp.nvfp4_qkv
            assert p_bp.scale_jitter_prob == pytest.approx(sp.scale_jitter_prob)
            assert p_bp.zoom_out_mean_pad is bool(sp.zoom_out_mean_pad)


def test_gen10b_carbon_p3_2_metrics_and_supply_chain_ddp_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `#1036` Item 5: Gen 10B SlimB K=3 preset registration, CARBON P3-2 metrics, & Supply-Chain Sec 6.5 env."""
    # 1. SlimB K=3 preset wired into GEN10B_ARCH_PRESETS with requested tag & unique tags across ALL_OFFICIAL_PRESETS
    k3_preset = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_mo_idbank_k3_2048_l8"
    g10b_by_preset = {e["preset"]: e for e in rvs.GEN10B_ARCH_PRESETS}
    assert k3_preset in g10b_by_preset
    assert g10b_by_preset[k3_preset]["tag"] == "slimb_hprefp8_mo_idbank_k3"
    assert len(rvs.GEN10B_ARCH_PRESETS) == 5
    assert len(rvs.ALL_OFFICIAL_PRESETS) == 111
    all_tags = [e["tag"] for e in rvs.ALL_OFFICIAL_PRESETS]
    assert len(all_tags) == len(set(all_tags))

    # 2. [CARBON P3-2]: extract_run_metrics exposes final_ema_eval_v3_*, final_ema_ms640_*, shadow_soup_best_jf
    m_direct = rvs.extract_run_metrics(
        {
            "run_name": "g10b_p3_2_direct",
            "results": {
                "final_val_ema": {"J_and_F": 0.5800},
                "final_ema_eval_v3_hmm_v2_jf": 0.5850,
                "final_ema_eval_v3_roi_v3_jf": 0.5920,
                "final_ema_eval_v3_composed_jf": 0.6010,
                "final_ema_eval_v3_tta_jf": 0.5910,
                "final_ema_eval_v3_tta_hmm_v2_jf": 0.5940,
                "final_ema_eval_v3_tta_composed_jf": 0.6120,
                "final_ema_eval_v3_ms640_hmm_v2_jf": 0.6240,
                "final_ema_eval_v3_ms640_std_hmm_jf": 0.6230,
                "final_ema_ms640_tta_jf": 0.6100,
                "final_ema_ms640_tta_composed_jf": 0.6225,
                "final_ema_ms640_tta_composed_s2l_rz_hmm_best": 0.6240,
                "shadow_soup_best_jf": 0.5835,
                "shadow_soup_best_name": "edm2_interp_55_45",
                "extra_val_ema_eval_v3_composed_jf": 0.8050,
                "extra_val_ema_eval_v3_tta_composed_jf": 0.8110,
                "extra_val_ema_eval_v3_ms640_hmm_v2_jf": 0.8160,
                "extra_val_ema_eval_v3_ms640_std_hmm_jf": 0.8170,
                "extra_val_ema_ms640_tta_jf": 0.8010,
                "extra_val_ema_ms640_tta_composed_jf": 0.8175,
                "extra_val_ema_ms640_tta_composed_s2l_rz_hmm_best": 0.8160,
                "extra_val_shadow_soup_best_jf": 0.7950,
            },
            "training_config": {"clips_per_step": 32, "frames_per_step": 256},
            "timing_summary": {"step_total_ms": {"mean": 97.1}},
        }
    )
    assert m_direct["final_ema_eval_v3_hmm_v2_jf"] == pytest.approx(0.5850)
    assert m_direct["final_ema_eval_v3_roi_v3_jf"] == pytest.approx(0.5920)
    assert m_direct["final_ema_eval_v3_composed_jf"] == pytest.approx(0.6010)
    assert m_direct["final_ema_eval_v3_tta_jf"] == pytest.approx(0.5910)
    assert m_direct["final_ema_eval_v3_tta_hmm_v2_jf"] == pytest.approx(0.5940)
    assert m_direct["final_ema_eval_v3_tta_composed_jf"] == pytest.approx(0.6120)
    assert m_direct["final_ema_eval_v3_ms640_hmm_v2_jf"] == pytest.approx(0.6240)
    assert m_direct["final_ema_eval_v3_ms640_std_hmm_jf"] == pytest.approx(0.6230)
    assert m_direct["final_ema_ms640_tta_jf"] == pytest.approx(0.6100)
    assert m_direct["final_ema_ms640_tta_composed_jf"] == pytest.approx(0.6225)
    assert m_direct["final_ema_ms640_tta_composed_s2l_rz_hmm_best"] == pytest.approx(0.6240)
    assert m_direct["shadow_soup_best_jf"] == pytest.approx(0.5835)
    assert m_direct["shadow_soup_best_name"] == "edm2_interp_55_45"
    assert m_direct["extra_val_ema_eval_v3_ms640_hmm_v2_jf"] == pytest.approx(0.8160)
    assert m_direct["extra_val_ema_ms640_tta_composed_jf"] == pytest.approx(0.8175)
    assert m_direct["extra_val_shadow_soup_best_jf"] == pytest.approx(0.7950)

    # Fallback from nested final_val_ema / extra_val_ema dicts, and clean None when absent
    m_nested = rvs.extract_run_metrics(
        {
            "run_name": "g10b_p3_2_nested",
            "results": {
                "final_val_ema": {
                    "J_and_F": 0.5700,
                    "eval_v3_ms640_hmm_v2_jf": 0.6150,
                    "ms640_tta_composed_jf": 0.6140,
                },
                "extra_val_ema": {
                    "J_and_F": 0.7800,
                    "ms640_tta_composed_jf": 0.8080,
                },
            },
            "training_config": {"clips_per_step": 32, "frames_per_step": 256},
            "timing_summary": {"step_total_ms": {"mean": 99.0}},
        }
    )
    assert m_nested["final_ema_eval_v3_ms640_hmm_v2_jf"] == pytest.approx(0.6150)
    assert m_nested["final_ema_ms640_tta_composed_jf"] == pytest.approx(0.6140)
    assert m_nested["extra_val_ema_ms640_tta_composed_jf"] == pytest.approx(0.8080)
    assert m_nested["shadow_soup_best_jf"] is None

    # 3. [SUPPLY-CHAIN #1016 Sec 6.5]: offline runtime vars + clean LD_LIBRARY_PATH (strips trailing `:` & relative paths)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda/lib64::./evil:/opt/lib:")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    monkeypatch.delenv("PYTHONNOUSERSITE", raising=False)
    env = rvs._make_ddp_env()
    assert env["NCCL_NVLS_ENABLE"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["UV_OFFLINE"] == "1"
    assert env["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64:/opt/lib"

    monkeypatch.setenv("LD_LIBRARY_PATH", ".:relative:")
    env_empty_ld = rvs._make_ddp_env()
    assert "LD_LIBRARY_PATH" not in env_empty_ld





