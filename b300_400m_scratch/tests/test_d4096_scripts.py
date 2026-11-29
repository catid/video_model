"""CPU-only unit and end-to-end tests for the d=4096 iso-param/iso-time study scripts.

Verifies:
  1. All 18 FineWeb-Edu train shards (`000001..000018`, 1.80B tokens) + val shard headers.
  2. `scripts/run_d4096_study.py` `--dry-run` across all 3 phases (`arch`, `tune`, `full`),
     including locked `lm_head_zero_init=False`, `--qk-norm`, `--min-lr-ratio 0.05`,
     `--ema-decays 0.985,0.99,0.995`, `--only` filtering, and locked `aux_lr`.
  3. Exact step-count calibration math (`compute_calibrated_steps`, probe timing extraction,
     compile-overhead clamping, and `calibration_cache.json` reuse).
  4. Stage-1 architecture/batch winner selection (`select_arch_winners`), Stage-2 HParam winner
     selection & merging (`select_tune_winners`), endpoint boundary extension, and strict
     `is_run_complete` resume checks.
  5. `scripts/plot_d4096_results.py` synthetic end-to-end plotting against the REAL
     `results/full_okls_cans/summary.json` (plus `full_muon`, `full_adamw`, `full_okls_fast`),
     validating all 4 300-DPI PNGs, `d4096_comparison_table.md`, exact `Δ vs d=1536 Leader`,
     and harmonic throughput defeating Jensen's inequality.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path("/home/catid/second/scripts")
DATA_DIR = Path("/home/catid/second/data/finewebedu10B")
REAL_REF_RESULTS_DIR = Path("/home/catid/second/results")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rd = _load_script_module("run_d4096_study", "run_d4096_study.py")
pd = _load_script_module("plot_d4096_results", "plot_d4096_results.py")


def _write_mock_d4096_run(
    results_dir: Path,
    run_name: str,
    optimizer: str,
    model_preset: str,
    n_layers: int,
    d_ff: int,
    total_params: int,
    non_emb_params: int,
    steps: int,
    micro_bs: int,
    eval_points: list[dict[str, float]],
    timing_means: dict[str, float],
    *,
    lr: float = 1e-3,
    compile_flag: bool = True,
    optimizer_kwargs: dict[str, Any] | None = None,
    peak_vram_gb: float = 54.0,
    downstream: dict[str, float] | None = None,
    val_pos_buckets: dict[str, float] | None = None,
) -> None:
    run_dir = results_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tps = micro_bs * 1024 * 8
    with (run_dir / "metrics.jsonl").open("w") as f:
        for pt in eval_points:
            rec = {
                "event": "eval",
                "step": pt["step"],
                "tokens_seen": int(pt["step"]) * tps,
                "wall_clock_s": pt["wall_clock_s"],
                "val_loss": pt["val_loss"],
                "val_ppl": math.exp(min(pt["val_loss"], 20.0)),
            }
            if "ema_val_loss" in pt:
                rec["ema_val_loss"] = pt["ema_val_loss"]
                rec["ema_val_ppl"] = math.exp(min(pt["ema_val_loss"], 20.0))
            f.write(json.dumps(rec) + "\n")

    ts = {}
    for k, v in timing_means.items():
        ts[k] = {"mean": v, "p50": v * 0.99, "p95": v * 1.02, "p99": v * 1.04, "count": 50}

    last = eval_points[-1]
    res_block: dict[str, Any] = {
        "final_train_loss": last["val_loss"] - 0.04,
        "init_val_loss": eval_points[0]["val_loss"],
        "init_val_ppl": math.exp(min(eval_points[0]["val_loss"], 20.0)),
        "final_val_loss": last["val_loss"],
        "final_val_ppl": math.exp(min(last["val_loss"], 20.0)),
        "train_wall_clock_s": last["wall_clock_s"],
        "peak_vram_allocated_gb": peak_vram_gb,
        "val_history": [
            {
                "step": pt["step"],
                "tokens_seen": int(pt["step"]) * tps,
                "wall_clock_s": pt["wall_clock_s"],
                "val_loss": pt["val_loss"],
                "val_ppl": math.exp(min(pt["val_loss"], 20.0)),
                **(
                    {
                        "ema_val_loss": pt["ema_val_loss"],
                        "ema_val_ppl": math.exp(min(pt["ema_val_loss"], 20.0)),
                    }
                    if "ema_val_loss" in pt
                    else {}
                ),
            }
            for pt in eval_points
        ],
    }
    if "ema_val_loss" in last:
        res_block["final_ema_val_loss"] = last["ema_val_loss"]
        res_block["final_ema_val_ppl"] = math.exp(min(last["ema_val_loss"], 20.0))
    if downstream is not None:
        res_block["downstream"] = downstream
    if val_pos_buckets is not None:
        res_block["val_pos_buckets"] = val_pos_buckets

    summary = {
        "run_name": run_name,
        "optimizer": optimizer,
        "optimizer_kwargs": optimizer_kwargs or {},
        "compile": compile_flag,
        "seed": 42,
        "env": {"world_size": 8},
        "model_config": {
            "preset": model_preset,
            "d_model": 4096,
            "n_layers": n_layers,
            "d_ff": d_ff,
            "max_seq_len": 1024,
            "qk_norm": True,
            "lm_head_zero_init": False,
        },
        "model_params": {
            "total": total_params,
            "non_embedding": non_emb_params,
        },
        "training_config": {
            "steps": steps,
            "lr": lr,
            "micro_batch_size": micro_bs,
            "grad_accum": 1,
            "seq_len": 1024,
            "tokens_per_step": tps,
            "total_tokens": steps * tps,
        },
        "results": res_block,
        "timing_summary": ts,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def test_finewebedu_18_train_shards_verified() -> None:
    """Verify train_000001..000018 (1.80B tokens) + val_000000 headers exist and are intact."""
    expected_files = ["finewebedu_val_000000.bin"] + [
        f"finewebedu_train_{i:06d}.bin" for i in range(1, 19)
    ]
    total_train_tokens = 0
    for fn in expected_files:
        p = DATA_DIR / fn
        assert p.exists(), f"Missing expected FineWeb-Edu shard: {p}"
        with p.open("rb") as f:
            hdr = struct.unpack("<256i", f.read(1024))
        magic, version, ntok = hdr[0], hdr[1], hdr[2]
        assert magic == 20240520
        assert version == 1
        assert ntok == 100_000_000
        assert p.stat().st_size == 1024 + ntok * 2
        if "train_" in fn:
            total_train_tokens += ntok
    assert total_train_tokens == 1_800_000_000


def test_dry_run_all_3_phases_and_locked_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Stage 1 (--phase arch): 6 (1A) + 2 (1B) + 2 (1C) = 10 runs
    rc = rd.main(["--phase", "arch", "--output-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    out_arch = capsys.readouterr().out
    assert out_arch.count("[dry-run]") == 10
    assert "NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=8" in out_arch
    assert "--qk-norm" in out_arch
    assert "--min-lr-ratio 0.05" in out_arch
    assert "--ema-decays 0.985,0.99,0.995" in out_arch
    assert "--ema-warmup-mode short" in out_arch
    assert "--no-lm-head-zero-init" in out_arch
    # Critical #71/#124 guard: NEVER emit --lm-head-zero-init by default!
    assert " --lm-head-zero-init" not in out_arch
    # Verify Stage-1B/1C okls_fast uses upgraded exact_cov_tracking + ortho k=8 by default!
    arch_okls = [ln for ln in out_arch.splitlines() if "--optimizer okls_fast" in ln]
    assert len(arch_okls) == 3  # 2 in 1B + 1 in 1C
    assert all(
        '"exact_cov_tracking": true' in ln and '"sketch_mode": "ortho"' in ln and '"sketch_rank": 8' in ln
        for ln in arch_okls
    )
    for meta in rd.D4096_ARCH_PRESETS:
        assert meta["preset"] in out_arch

    # Filter with --only 1a -> exactly 6 runs
    rc = rd.main(["--phase", "arch", "--output-dir", str(tmp_path), "--dry-run", "--only", "1a"])
    assert rc == 0
    assert capsys.readouterr().out.count("[dry-run]") == 6

    # 2. Stage 2 (--phase tune): 5 families x 4 LRs (20) + 8 Stage-2B secondary/parity = 28 runs
    (tmp_path / "arch_summary.json").write_text(
        json.dumps(
            {
                "winner_arch": "d4096_l8_ff3584_ba2048_ft1536",
                "runner_up_arch": "d4096_l8_ff2816_ba2048_f1536",
                "winning_micro_batch_size": 32,
            }
        )
    )
    rc = rd.main(
        [
            "--phase",
            "tune",
            "--output-dir",
            str(tmp_path),
            "--dry-run",
            "--aux-lr",
            "0.0006",
        ]
    )
    assert rc == 0
    out_tune = capsys.readouterr().out
    assert out_tune.count("[dry-run]") == 28
    assert " --lm-head-zero-init" not in out_tune
    assert "--ema-warmup-mode short" in out_tune
    # All tune runs inherit Stage-1 winner_arch & winning_micro_batch_size=32
    cmd_lines = [ln for ln in out_tune.splitlines() if "second_opt.train" in ln]
    assert len(cmd_lines) == 28
    assert all("--model-preset d4096_l8_ff3584_ba2048_ft1536" in ln for ln in cmd_lines)
    assert all("--micro-batch-size 32" in ln for ln in cmd_lines)
    assert all("--ema-warmup-mode short" in ln and "--no-lm-head-zero-init" in ln for ln in cmd_lines)
    okls_lines = [ln for ln in cmd_lines if "--optimizer okls_fast" in ln]
    assert len(okls_lines) == 6  # 4 in 2A + k16 + wd0p01 in 2B
    assert all('"exact_cov_tracking": true' in ln and '"sketch_mode": "ortho"' in ln for ln in okls_lines)
    assert any("--run-name tune_okls_fast_k16" in ln and '"sketch_rank": 16' in ln for ln in okls_lines)
    shamp_lines = [ln for ln in cmd_lines if "--optimizer shampoo_fast" in ln]
    assert len(shamp_lines) == 4
    assert all(
        '"exact_cov_tracking": true' in ln and '"sketch_mode": "ortho"' in ln and '"sketch_rank": 8' in ln
        for ln in shamp_lines
    )
    muon_lines = [ln for ln in cmd_lines if "--optimizer muon" in ln]
    assert all("--aux-lr 0.0006" in ln for ln in muon_lines)
    assert any('"ns_mode": "polar_express"' in ln for ln in muon_lines)
    assert any("--optimizer okls_cans" in ln for ln in cmd_lines)

    # 3. Stage 3 (--phase full): 6 core + 2 alt = 8 runs, all with --eval-downstream & 521.8s target
    (tmp_path / "tune_summary.json").write_text(
        json.dumps(
            {
                "adamw_best_lr": 6e-4,
                "aux_lr_locked": 1.2e-3,
                "best_lr_by_family": {
                    "adamw": 6e-4,
                    "muon": 3.0e-3,
                    "okls": 1.5e-2,
                    "shampoo": 4e-4,
                    "kfac": 3e-3,
                },
                "best_val_loss_by_run": {
                    "okls_fast": 3.85,
                    "okls_cans": 3.87,
                    "muon": 3.89,
                    "adamw": 4.10,
                },
                "best_hparams_by_run": {
                    "okls_fast": {
                        "lr": 1.5e-2,
                        "weight_decay": 0.01,
                        "beta2": 0.9482,
                        "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 16, "refresh_freq": 25},
                    },
                    "muon": {
                        "lr": 3.0e-3,
                        "weight_decay": 0.05,
                        "beta2": 0.95,
                        "optimizer_kwargs": {"ns_mode": "polar_express", "ns_steps": 5},
                    },
                },
            }
        )
    )
    rc = rd.main(["--phase", "full", "--output-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    out_full = capsys.readouterr().out
    assert out_full.count("[dry-run]") == 8
    assert " --lm-head-zero-init" not in out_full
    full_cmds = [ln for ln in out_full.splitlines() if "second_opt.train" in ln]
    assert len(full_cmds) == 8
    assert all("--eval-downstream" in ln and "--ema-warmup-mode short" in ln and "--no-lm-head-zero-init" in ln for ln in full_cmds)
    # Core 6 runs on Winner #1, Alt 2 runs on Runner-Up #2 using top-2 tuned opts (okls_fast, okls_cans)
    assert sum("--model-preset d4096_l8_ff3584_ba2048_ft1536" in ln for ln in full_cmds) == 6
    assert sum("--model-preset d4096_l8_ff2816_ba2048_f1536" in ln for ln in full_cmds) == 2
    assert any(
        "--run-name d4096_full_okls_fast" in ln
        and '"exact_cov_tracking": true' in ln
        and '"sketch_mode": "ortho"' in ln
        and '"sketch_rank": 16' in ln
        and "--weight-decay 0.01" in ln
        and "--aux-lr 0.0012" in ln
        for ln in full_cmds
    )
    assert any(
        "--run-name d4096_full_shampoo_fast" in ln
        and '"exact_cov_tracking": true' in ln
        and '"sketch_mode": "ortho"' in ln
        and '"sketch_rank": 8' in ln
        for ln in full_cmds
    )
    assert any("--run-name d4096_full_muon" in ln and '"ns_mode": "polar_express"' in ln and "--weight-decay 0.05" in ln for ln in full_cmds)

    # Filter --only core -> 6 runs; --only alt -> 2 runs
    assert rd.main(["--phase", "full", "--output-dir", str(tmp_path), "--dry-run", "--only", "core"]) == 0
    assert capsys.readouterr().out.count("[dry-run]") == 6
    assert rd.main(["--phase", "full", "--output-dir", str(tmp_path), "--dry-run", "--only", "alt"]) == 0
    assert capsys.readouterr().out.count("[dry-run]") == 2


def test_step_calibration_math_and_cache(tmp_path: Path) -> None:
    # Exact reproduction of d=1536 leader (521.8s, 256.5ms/step, 8.7s compile overhead -> 2000 steps!)
    steps = rd.compute_calibrated_steps(521.8, 256.517, 8.73)
    assert steps == 2000

    # Clamp pathological compile overhead so steps stays well-defined
    steps_clamped = rd.compute_calibrated_steps(120.0, 200.0, 999.0)
    assert steps_clamped == int(math.floor((120.0 * 0.65) / 0.2))

    # Extract probe timing from a synthetic 20-step probe summary
    probe_summary = {
        "training_config": {"steps": 20},
        "results": {"train_wall_clock_s": 12.1},  # 20 * 0.20s = 4.0s steady + 8.1s init
        "timing_summary": {"step_total_ms": {"mean": 200.0}},
    }
    step_ms, init_s = rd.extract_probe_timing(probe_summary)
    assert step_ms == pytest.approx(200.0)
    assert init_s == pytest.approx(8.1)
    assert rd.compute_calibrated_steps(521.8, step_ms, init_s) == 2568

    # Verify calibration cache is honored without spawning probes
    args = rd.build_arg_parser().parse_args(["--phase", "full", "--output-dir", str(tmp_path), "--dry-run"])
    spec = rd.build_stage1a_specs(args, set(), set())[0]
    ckey = rd.calibration_key(
        spec.model_preset, spec.optimizer, spec.micro_batch_size, spec.grad_accum, spec.compile_flag, spec.optimizer_kwargs
    )
    cache = {ckey: {"step_ms": 150.0, "init_overhead_s": 6.0}}
    cal = rd.calibrate_spec_steps(spec, args, cache, tmp_path / "calibration_cache.json")
    assert cal.steps == int(math.floor((120.0 - 6.0) / 0.15))
    assert cal.warmup_steps == max(1, int(round(0.05 * cal.steps)))


def test_winner_selection_boundary_extension_and_strict_resume(tmp_path: Path) -> None:
    # Stage-1 winner selection with stability filtering (rejects spiky run!)
    arch_records = [
        {
            "spec": {"run_name": "arch_a", "stage": "1a", "optimizer": "muon", "model_preset": "d4096_l4_ff4608_gqa", "micro_batch_size": 64},
            "status": "ok",
            "final_ema_val_loss": 3.55,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "arch_b_spiky", "stage": "1a", "optimizer": "muon", "model_preset": "d4096_l4_ff5632_gqa_f1536", "micro_batch_size": 64},
            "status": "ok",
            "final_ema_val_loss": 3.40,
            "loss_spike_count": 5,  # Unstable!
        },
        {
            "spec": {"run_name": "arch_d_muon", "stage": "1a", "optimizer": "muon", "model_preset": "d4096_l8_ff2816_ba2048_f1536", "micro_batch_size": 64},
            "status": "ok",
            "final_ema_val_loss": 3.48,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "arch_e_muon", "stage": "1a", "optimizer": "muon", "model_preset": "d4096_l8_ff3584_ba2048_ft1536", "micro_batch_size": 64},
            "status": "ok",
            "final_ema_val_loss": 3.45,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "arch_e_bs32", "stage": "1c", "optimizer": "muon", "model_preset": "d4096_l8_ff3584_ba2048_ft1536", "micro_batch_size": 32},
            "status": "ok",
            "final_ema_val_loss": 3.41,
            "loss_spike_count": 0,
        },
    ]
    aw = rd.select_arch_winners(arch_records)
    # Spiky preset B (loss=3.40, spikes=5) MUST be ranked below stable presets E (3.45) & D (3.48)!
    assert aw["winner_arch"] == "d4096_l8_ff3584_ba2048_ft1536"
    assert aw["runner_up_arch"] == "d4096_l8_ff2816_ba2048_f1536"
    assert aw["winning_micro_batch_size"] == 32
    assert aw["bs32_best_val_loss"] == pytest.approx(3.41)
    assert aw["bs64_best_val_loss"] == pytest.approx(3.45)

    # Stage-2 winner selection, merging & boundary extension
    t_recs = [
        {
            "spec": {"run_name": "tune_adamw_lr0p0006", "short_name": "adamw", "stage": "2a", "family": "adamw", "lr": 6e-4, "aux_lr": None, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {}},
            "status": "ok",
            "final_ema_val_loss": 3.92,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "tune_adamw_aux1p2e-3", "short_name": "adamw", "stage": "2b", "family": "adamw", "lr": 6e-4, "aux_lr": 1.2e-3, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {}},
            "status": "ok",
            "final_ema_val_loss": 3.88,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "tune_muon_lr0p008", "short_name": "muon", "stage": "2a", "family": "muon", "lr": 8e-3, "aux_lr": 6e-4, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {}},
            "status": "ok",
            "final_ema_val_loss": 3.70,
            "loss_spike_count": 0,
        },
    ]
    tw = rd.select_tune_winners(t_recs)
    assert tw["adamw_best_lr"] == pytest.approx(6e-4)
    assert tw["aux_lr_locked"] == pytest.approx(1.2e-3)  # Decoupled aux_lr won in 2B!
    assert rd.check_boundary_extension(rd.TUNE_LR_GRIDS["muon"], [t_recs[2]]) == pytest.approx(0.0128)

    # Strict resume check
    args = rd.build_arg_parser().parse_args(["--phase", "full", "--output-dir", str(tmp_path)])
    spec = rd.build_stage3_full_specs(
        "d4096_l8_ff2816_ba2048_f1536",
        "d4096_l8_ff3584_ba2048_ft1536",
        64,
        tw,
        {},
        args,
        set(),
        set(),
    )[0]
    spec = rd.apply_schedule_for_steps(spec, 500, args)
    assert rd.is_run_complete(tmp_path, spec, args) is False
    _write_mock_d4096_run(
        tmp_path,
        spec.run_name,
        spec.optimizer,
        spec.model_preset,
        n_layers=8,
        d_ff=2816,
        total_params=611_784_704,
        non_emb_params=444_667_904,
        steps=spec.steps,
        micro_bs=spec.micro_batch_size,
        lr=spec.lr,
        compile_flag=spec.compile_flag,
        optimizer_kwargs=spec.optimizer_kwargs,
        eval_points=[
            {"step": 0.0, "wall_clock_s": 0.0, "val_loss": 10.82},
            {"step": float(spec.steps), "wall_clock_s": 521.0, "val_loss": 3.12, "ema_val_loss": 3.11},
        ],
        timing_means={"step_total_ms": 184.0},
    )
    assert rd.is_run_complete(tmp_path, spec, args) is True
    # Changing LR invalidates resume
    spec_bad_lr = rd.D4096RunSpec(**{**rd.asdict(spec), "lr": spec.lr * 1.5})
    assert rd.is_run_complete(tmp_path, spec_bad_lr, args) is False


def test_plot_d4096_results_against_real_leader_and_harmonic_throughput(tmp_path: Path) -> None:
    """End-to-end plotting test against REAL results/full_okls_cans/summary.json + synthetic d=4096 runs."""
    assert (REAL_REF_RESULTS_DIR / "full_okls_cans" / "summary.json").exists()

    def _curve(final_raw: float, final_ema: float, step_ms: float, n_steps: int) -> list[dict[str, float]]:
        pts = []
        for s in range(0, n_steps + 1, max(1, n_steps // 5)):
            if s == 0:
                pts.append({"step": 0.0, "wall_clock_s": 0.0, "val_loss": 10.95})
            else:
                frac = s / float(n_steps)
                raw = final_raw + 1.4 * ((1.0 - frac) ** 1.5)
                ema = final_ema + 1.4 * ((1.0 - frac) ** 1.5)
                pts.append(
                    {
                        "step": float(s),
                        "wall_clock_s": s * step_ms / 1000.0,
                        "val_loss": raw,
                        "ema_val_loss": ema,
                    }
                )
        return pts

    def _timings(step_ms: float, decomp: float, stats: float = 1.5, apply: float = 2.0) -> dict[str, float]:
        tok_s = 524_288.0 / (step_ms / 1000.0)
        return {
            "data_ms": 0.15,
            "fwd_ms": 58.0,
            "bwd_allreduce_ms": max(10.0, step_ms - 58.0 - decomp - stats - apply - 6.0),
            "allreduce_standalone_ms": 4.8,
            "opt_stats_ms": stats,
            "opt_decomp_ms": decomp,
            "opt_apply_ms": apply,
            "opt_sync_ms": 3.0,
            "opt_aux_ms": 1.1,
            "t_ema_ms": 1.4,
            "step_total_ms": step_ms,
            "tokens_per_sec": tok_s,
            "tflops_per_gpu": (6.0 * 444.7e6 * tok_s / 8.0) / 1e12,
        }

    # Stage 1 mock arch runs (6 presets + 2 okls_fast + 2 bs=32)
    for tag, preset, nl, ff, tot_p, ne_p, loss in [
        ("a", "d4096_l4_ff4608_gqa", 4, 4608, 600_347_648, 394_302_464, 3.62),
        ("b", "d4096_l4_ff5632_gqa_f1536", 4, 5632, 611_750_912, 444_634_112, 3.55),
        ("c", "d4096_l6_ff2560_gqa_f1536", 6, 2560, 607_573_504, 440_456_704, 3.52),
        ("d", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 3.46),
        ("d_tied", "d4096_l8_ff2432_ba2048_tied", 8, 2432, 612_964_352, 406_919_168, 3.54),
        ("e", "d4096_l8_ff3584_ba2048_ft1536", 8, 3584, 610_015_232, 520_165_376, 3.48),
    ]:
        _write_mock_d4096_run(
            tmp_path,
            f"arch_{tag}_{preset}_muon_bs64",
            "muon",
            preset,
            nl,
            ff,
            tot_p,
            ne_p,
            steps=600,
            micro_bs=64,
            eval_points=_curve(loss + 0.01, loss, 190.0, 600),
            timing_means=_timings(190.0, 3.2),
        )
    _write_mock_d4096_run(
        tmp_path,
        "arch_d_d4096_l8_ff2816_ba2048_f1536_okls_fast_bs64",
        "okls_fast",
        "d4096_l8_ff2816_ba2048_f1536",
        8,
        2816,
        611_784_704,
        444_667_904,
        steps=580,
        micro_bs=64,
        eval_points=_curve(3.45, 3.44, 198.0, 580),
        timing_means=_timings(198.0, 10.6),
    )
    _write_mock_d4096_run(
        tmp_path,
        "arch_d_d4096_l8_ff2816_ba2048_f1536_muon_bs32",
        "muon",
        "d4096_l8_ff2816_ba2048_f1536",
        8,
        2816,
        611_784_704,
        444_667_904,
        steps=1100,
        micro_bs=32,
        eval_points=_curve(3.44, 3.43, 104.0, 1100),
        timing_means=_timings(104.0, 3.2),
    )

    # Stage 3 mock full showdown runs (6 core + 2 alt) at ~521.8s
    for rname, opt, preset, nl, ff, tot_p, ne_p, steps, sms, dec, ema_l, wt, lam, hs in [
        ("d4096_full_adamw", "adamw", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2800, 184.0, 0.0, 3.1900, 39.5, 0.205, 0.290),
        ("d4096_full_muon", "muon", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2750, 187.2, 3.15, 3.0650, 33.8, 0.242, 0.308),
        ("d4096_full_okls_fast", "okls_fast", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2600, 198.7, 10.6, 3.0420, 32.9, 0.251, 0.312),
        ("d4096_full_okls_cans", "okls_cans", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2420, 213.0, 26.2, 3.0510, 33.2, 0.248, 0.310),
        ("d4096_full_shampoo_fast", "shampoo_fast", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2660, 193.6, 8.9, 3.1450, 37.2, 0.218, 0.296),
        ("d4096_full_kfac_fast", "kfac_fast", "d4096_l8_ff2816_ba2048_f1536", 8, 2816, 611_784_704, 444_667_904, 2550, 201.4, 5.3, 3.3800, 52.0, 0.160, 0.278),
        ("d4096_alt_okls_fast", "okls_fast", "d4096_l8_ff3584_ba2048_ft1536", 8, 3584, 610_015_232, 520_165_376, 2320, 221.4, 11.6, 3.0380, 32.5, 0.254, 0.315),
        ("d4096_alt_muon", "muon", "d4096_l8_ff3584_ba2048_ft1536", 8, 3584, 610_015_232, 520_165_376, 2450, 209.9, 4.9, 3.0590, 33.5, 0.245, 0.309),
    ]:
        _write_mock_d4096_run(
            tmp_path,
            rname,
            opt,
            preset,
            nl,
            ff,
            tot_p,
            ne_p,
            steps=steps,
            micro_bs=64,
            eval_points=_curve(ema_l + 0.002, ema_l, sms, steps),
            timing_means=_timings(sms, dec),
            downstream={
                "wikitext103_ppl": wt,
                "lambada_acc": lam,
                "lambada_ppl": 115.0,
                "hellaswag_acc": hs - 0.015,
                "hellaswag_acc_norm": hs,
            },
            val_pos_buckets={"0:256": ema_l + 0.16, "256:512": ema_l - 0.03, "512:1024": ema_l - 0.06},
        )

    rc = pd.main(["--results-dir", str(tmp_path), "--ref-results-dir", str(REAL_REF_RESULTS_DIR)])
    assert rc == 0

    fig_dir = tmp_path / "figures"
    for fname in (
        "d4096_arch_bakeoff.png",
        "d4096_val_loss_vs_wallclock.png",
        "d4096_vs_d1536_leader.png",
        "d4096_timing_and_throughput.png",
    ):
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing PNG {fname}"
        raw = fpath.read_bytes()
        assert len(raw) > 10_000 and raw[:8] == PNG_MAGIC

    md = (tmp_path / "d4096_comparison_table.md").read_text()
    # Verify real d=1536 leader (3.0725) and exact negative Δ math appear in table!
    assert "3.0725" in md
    assert "Δ vs d=1536 Leader" in md
    assert "-0.0345" in md  # 3.0380 - 3.072544 = -0.0345
    assert "WikiText-103 PPL" in md
    assert "Stage 1: `120 s` Iso-Time Architecture & Batch-Size Bake-Off" in md

    # Verify harmonic throughput defeats Jensen's-inequality inflation
    r_jensen = pd.RunData(
        run_name="d4096_full_okls_fast",
        group="d4096_full",
        family="okls",
        optimizer="okls_fast",
        arch_label="d4096_l8_ff2816_ba2048_f1536",
        summary={
            "training_config": {"tokens_per_step": 524_288},
            "timing_summary": {
                "step_total_ms": {"mean": 250.0},
                "tokens_per_sec": {"mean": 2_600_000.0},  # Inflated arithmetic mean
                "tflops_per_gpu": {"mean": 900.0},
            },
        },
        eval_points=[],
    )
    assert r_jensen.true_tokens_per_sec() == pytest.approx(524_288.0 / 0.25, rel=1e-6)
    assert r_jensen.true_tflops_per_gpu() == pytest.approx(
        900.0 * ((524_288.0 / 0.25) / 2_600_000.0), rel=1e-6
    )
