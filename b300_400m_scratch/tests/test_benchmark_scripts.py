"""Unit and end-to-end tests for run_benchmarks.py, plot_results.py, and ablation_scaling.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path("/home/catid/second/scripts")


def _load_script_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rb = _load_script_module("run_benchmarks", "run_benchmarks.py")
pr = _load_script_module("plot_results", "plot_results.py")
ab = _load_script_module("ablation_scaling", "ablation_scaling.py")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_mock_run(
    results_dir: Path,
    run_name: str,
    optimizer: str,
    optimizer_kwargs: dict[str, Any],
    steps: int,
    eval_points: list[dict[str, float]],
    timing_means: dict[str, float],
    *,
    lr: float = 1e-3,
    compile_flag: bool = False,
    peak_vram_gb: float = 105.0,
    p50_step_ms: float | None = None,
    p95_step_ms: float | None = None,
    downstream: dict[str, float] | None = None,
    val_pos_buckets: dict[str, float] | None = None,
) -> None:
    run_dir = results_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.jsonl").open("w") as f:
        for pt in eval_points:
            rec = {
                "event": "eval",
                "step": pt["step"],
                "tokens_seen": int(pt["step"]) * 524_288,
                "wall_clock_s": pt["wall_clock_s"],
                "val_loss": pt["val_loss"],
                "val_ppl": math.exp(min(pt["val_loss"], 20.0)) if math.isfinite(pt["val_loss"]) else float("nan"),
            }
            if "ema_val_loss" in pt:
                rec["ema_val_loss"] = pt["ema_val_loss"]
                rec["ema_val_ppl"] = math.exp(min(pt["ema_val_loss"], 20.0))
            f.write(json.dumps(rec) + "\n")

    ts = {}
    for k, v in timing_means.items():
        ts[k] = {"mean": v, "p50": v, "p95": v, "p99": v, "count": 50}
    if "step_total_ms" in ts:
        if p50_step_ms is not None:
            ts["step_total_ms"]["p50"] = p50_step_ms
        if p95_step_ms is not None:
            ts["step_total_ms"]["p95"] = p95_step_ms
            ts["step_total_ms"]["p99"] = p95_step_ms * 1.05

    last = eval_points[-1]
    res_block: dict[str, Any] = {
        "final_train_loss": last["val_loss"] - 0.05 if math.isfinite(last["val_loss"]) else float("nan"),
        "init_val_loss": eval_points[0]["val_loss"],
        "init_val_ppl": math.exp(min(eval_points[0]["val_loss"], 20.0)),
        "final_val_loss": last["val_loss"],
        "final_val_ppl": math.exp(min(last["val_loss"], 20.0)) if math.isfinite(last["val_loss"]) else float("nan"),
        "train_wall_clock_s": last["wall_clock_s"],
        "peak_vram_allocated_gb": peak_vram_gb,
        "val_history": [
            {
                "step": pt["step"],
                "tokens_seen": int(pt["step"]) * 524_288,
                "wall_clock_s": pt["wall_clock_s"],
                "val_loss": pt["val_loss"],
                "val_ppl": math.exp(min(pt["val_loss"], 20.0)) if math.isfinite(pt["val_loss"]) else float("nan"),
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
        "optimizer_kwargs": optimizer_kwargs,
        "compile": compile_flag,
        "seed": 42,
        "training_config": {
            "steps": steps,
            "lr": lr,
            "micro_batch_size": 64,
            "grad_accum": 1,
            "tokens_per_step": 524_288,
        },
        "results": res_block,
        "timing_summary": ts,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def test_dry_run_all_5_phases_and_bug49_fixes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Stage-1 sweep dry-run: 5 families x 5 LRs = 25 runs, --no-compile-for kfac works by family (#49-5)!
    rc = rb.main(
        [
            "--phase",
            "sweep",
            "--output-dir",
            str(tmp_path),
            "--dry-run",
            "--compile",
            "--no-compile-for",
            "kfac",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[dry-run]") == 25
    assert "NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS=8" in out
    assert "--qk-norm --untie-embeddings --ema-decays 0.99,0.995" in out
    assert "--lm-head-zero-init" not in out
    assert "--min-lr-ratio 0.05" in out
    # Verify K-FAC P0 fairness defaults (relative damping, wd=0.01, kl_clip=0.01, cosine)
    kfac_lines = [ln for ln in out.splitlines() if "--optimizer kfac_fast" in ln]
    assert len(kfac_lines) == 5
    assert all("--no-compile" in ln for ln in kfac_lines)
    assert all("--weight-decay 0.01" in ln for ln in kfac_lines)
    assert all('"damping_mode": "relative"' in ln and '"rel_damping": 0.05' in ln for ln in kfac_lines)
    # Verify Muon is included with --compile
    muon_lines = [ln for ln in out.splitlines() if "--optimizer muon" in ln]
    assert len(muon_lines) == 5 and all(" --compile" in ln for ln in muon_lines)

    # 2. Stage-2 refine dry-run (16 targeted knob & parity runs)
    sweep_summary = {
        "adamw_best_lr": 1.5e-3,
        "best_lr_by_family": {
            "adamw": 1.5e-3,
            "muon": 2.5e-3,
            "shampoo": 1.5e-3,
            "okls": 6.0e-2,
            "kfac": 1.0e-2,
        },
        "best_hparams_by_run": {
            "shampoo_fast": {"lr": 1.5e-3, "weight_decay": 0.05, "beta2": 0.95, "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25}},
        },
    }
    (tmp_path / "sweep_summary.json").write_text(json.dumps(sweep_summary))
    rc = rb.main(["--phase", "refine", "--output-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    out_ref = capsys.readouterr().out
    assert out_ref.count("[dry-run]") == 16
    assert "refine_adamw_lr8e-4" in out_ref
    assert "refine_kfac_fast_lr3e-3_kl0p1" in out_ref
    # Locked aux_lr = adamw_best_lr (0.0015) on non-adamw runs!
    muon_ref = [ln for ln in out_ref.splitlines() if "--optimizer muon" in ln]
    assert muon_ref and all("--aux-lr 0.0015" in ln for ln in muon_ref)

    # 3. Full 9-way phase dry-run (default 2,000 steps + --eval-downstream + locked aux_lr)
    rc = rb.main(
        [
            "--phase",
            "full",
            "--output-dir",
            str(tmp_path),
            "--dry-run",
            "--lr-override",
            '{"okls_fast": 0.045}',
        ]
    )
    assert rc == 0
    out_full = capsys.readouterr().out
    assert out_full.count("[dry-run]") == 9
    assert all("--steps 2000" in ln and "--eval-downstream" in ln for ln in out_full.splitlines() if "second_opt.train" in ln)
    assert any("--run-name full_okls_fast" in ln and "--lr 0.045" in ln and "--aux-lr 0.0015" in ln for ln in out_full.splitlines())
    assert any("--run-name full_shampoo_fast" in ln and "--weight-decay 0.05" in ln for ln in out_full.splitlines())

    # 4. profile_t1 dry-run (3 exact T=1 runs)
    rc = rb.main(["--phase", "profile_t1", "--output-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    assert capsys.readouterr().out.count("[dry-run]") == 3

    # 5. ablations dry-run (4 staleness + 9 Pareto = 13 runs, filterable by group)
    rc = rb.main(["--phase", "ablations", "--output-dir", str(tmp_path), "--dry-run"])
    assert rc == 0
    assert capsys.readouterr().out.count("[dry-run]") == 13

    rc = rb.main(["--phase", "ablations", "--output-dir", str(tmp_path), "--dry-run", "--only", "staleness"])
    assert rc == 0
    assert capsys.readouterr().out.count("[dry-run]") == 4


def test_sweep_merge_boundary_extension_and_strict_resume(tmp_path: Path) -> None:
    # Verify merging prior sweep records never clobbers other families (#49-2)
    prior = [
        {
            "spec": {"run_name": "sweep_adamw_lr0p001", "short_name": "adamw", "family": "adamw", "variant": "sweep", "lr": 1e-3, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {}},
            "status": "ok",
            "final_val_loss": 3.25,
            "final_ema_val_loss": 3.20,
            "loss_spike_count": 0,
        },
        {
            "spec": {"run_name": "sweep_adamw_lr0p0025", "short_name": "adamw", "family": "adamw", "variant": "sweep", "lr": 2.5e-3, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {}},
            "status": "ok",
            "final_val_loss": 3.10,
            "final_ema_val_loss": 3.05,
            "loss_spike_count": 5,  # Unstable -> should be rejected by stability filter!
        },
    ]
    new_recs = [
        {
            "spec": {"run_name": "sweep_muon_lr0p01", "short_name": "muon", "family": "muon", "variant": "sweep", "lr": 1e-2, "weight_decay": 0.1, "beta2": 0.95, "optimizer_kwargs": {"scale_mode": "moonlight"}},
            "status": "ok",
            "final_val_loss": 3.08,
            "final_ema_val_loss": 3.02,
            "loss_spike_count": 0,
        },
    ]
    merged = rb.merge_run_records(prior, new_recs)
    winners = rb.select_sweep_winners(merged)
    assert winners["adamw_best_lr"] == pytest.approx(1e-3)  # Rejected spiky 2.5e-3!
    assert winners["best_lr_by_family"]["muon"] == pytest.approx(1e-2)

    # Boundary extension triggers when winner lands on upper endpoint
    ext = rb._check_boundary_extension("muon", rb.SWEEP_LR_GRIDS["muon"], new_recs)
    assert ext == pytest.approx(0.016)

    # Strict resume check detects lr / compile / optimizer_kwargs mismatch & missing metrics.jsonl (#49-4)
    args = rb.build_arg_parser().parse_args(["--phase", "full", "--output-dir", str(tmp_path)])
    spec = rb.build_full_specs(args, winners, {}, set(), set())[0]
    assert rb.is_run_complete(tmp_path, spec, args) is False
    _write_mock_run(
        tmp_path,
        spec.run_name,
        spec.optimizer,
        spec.optimizer_kwargs,
        steps=spec.steps,
        lr=spec.lr,
        compile_flag=spec.compile_flag,
        eval_points=[{"step": 0.0, "wall_clock_s": 0.0, "val_loss": 10.8}, {"step": float(spec.steps), "wall_clock_s": 300.0, "val_loss": 2.9}],
        timing_means={"step_total_ms": 180.0},
    )
    assert rb.is_run_complete(tmp_path, spec, args) is True
    # Mutating LR breaks resume match
    spec_diff_lr = rb.RunSpec(**{**rb.asdict(spec), "lr": spec.lr * 2.0})
    assert rb.is_run_complete(tmp_path, spec_diff_lr, args) is False
    # Deleting metrics.jsonl breaks resume match
    (tmp_path / spec.run_name / "metrics.jsonl").unlink()
    assert rb.is_run_complete(tmp_path, spec, args) is False


def test_ablation_scaling_dry_run_and_cpu_tiny(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "ablation_dim_scaling.json"
    assert ab.main(["--dry-run", "--output", str(out_json)]) == 0
    assert "[dry-run]" in capsys.readouterr().out

    # Tiny CPU smoke run to confirm full pipeline & JSON schema without touching GPUs
    rc = ab.main(
        [
            "--dims",
            "16,32",
            "--batch-size",
            "2",
            "--q-poles",
            "4",
            "--sketch-rank",
            "2",
            "--refresh-freq",
            "5",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--device",
            "cpu",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text())
    assert len(payload["records"]) == 2
    assert "eigh_ms" in payload["power_law_slopes"]


def test_plot_results_full_9way_ema_ablations_and_bug49_resilience(tmp_path: Path) -> None:
    # Verify NaN filtering in interpolate_to_target & classify_family("muon") (#49-6)
    assert pr.classify_family("muon") == "muon"
    assert pr.classify_family("unknown_opt") == "unknown_opt"
    assert pr.canonical_key("profile_t1_kfac_std", {"optimizer": "kfac_std", "optimizer_kwargs": {"update_freq": 1}}) == (
        "kfac_eigh_t1",
        True,
    )
    pts_with_nan = [
        {"step": 0.0, "wall_clock_s": 0.0, "val_loss": 10.0},
        {"step": 100.0, "wall_clock_s": 20.0, "val_loss": 3.4},
        {"step": 150.0, "wall_clock_s": 30.0, "val_loss": float("nan")},
        {"step": 200.0, "wall_clock_s": 40.0, "val_loss": 3.0},
    ]
    assert pr.interpolate_to_target(pts_with_nan, 3.2, "step") == pytest.approx(150.0)
    assert pr.interpolate_loss_at_x(pts_with_nan, 30.0, "wall_clock_s") == pytest.approx(3.2)

    # Plant a corrupt summary.json to verify graceful skip (#49-6)
    bad_dir = tmp_path / "full_corrupt"
    bad_dir.mkdir()
    (bad_dir / "summary.json").write_text("{truncated json")

    def _curve(final_raw: float, final_ema: float, step_ms: float, n_steps: int = 2000) -> list[dict[str, float]]:
        out = []
        for s in range(0, n_steps + 1, max(50, n_steps // 5)):
            if s == 0:
                raw, ema = 10.82, 10.82
            else:
                frac = s / float(n_steps)
                raw = final_raw + 1.6 * ((1.0 - frac) ** 1.6)
                ema = final_ema + 1.6 * ((1.0 - frac) ** 1.6)
            out.append({"step": float(s), "wall_clock_s": s * step_ms / 1000.0, "val_loss": raw, "ema_val_loss": ema})
        return out

    def _timings(step_ms: float, stats: float, decomp: float, apply: float, sync: float = 3.5, aux: float = 0.7, ema: float = 0.4) -> dict[str, float]:
        tok_s = 524_288.0 / (step_ms / 1000.0)
        tflops = (6.0 * 453e6 * 524_288.0 / 8.0) / (step_ms / 1000.0) / 1e12
        return {
            "data_ms": 0.3,
            "fwd_ms": 62.0,
            "bwd_allreduce_ms": 110.0,
            "allreduce_standalone_ms": 4.2,
            "opt_stats_ms": stats,
            "opt_decomp_ms": decomp,
            "opt_apply_ms": apply,
            "opt_sync_ms": sync,
            "opt_aux_ms": aux,
            "t_ema_ms": ema,
            "opt_total_ms": stats + decomp + apply + sync + aux,
            "step_total_ms": step_ms,
            "tokens_per_sec": tok_s,
            "tflops_per_gpu": tflops,
        }

    # All 9 full runs with EMA, jitter, and downstream evals
    mock_full = [
        ("full_adamw", "adamw", {}, 2.95, 2.92, 178.0, 177.0, 181.0, 0.0, 0.0, 1.0, 102.0, 21.5, 0.31, 0.36),
        ("full_muon", "muon", {"ns_steps": 5}, 2.86, 2.83, 183.0, 182.0, 187.0, 0.5, 2.0, 1.2, 104.0, 19.8, 0.35, 0.39),
        ("full_shampoo_eigh", "shampoo_eigh", {"update_freq": 10}, 2.87, 2.84, 255.0, 185.0, 825.0, 2.5, 65.0, 3.0, 112.0, 20.1, 0.34, 0.38),
        ("full_shampoo_fast", "shampoo_fast", {"q_poles": 4}, 2.84, 2.81, 192.0, 188.0, 205.0, 1.5, 9.8, 3.5, 114.0, 19.3, 0.36, 0.40),
        ("full_okls_eigh", "okls_eigh", {"update_freq": 10}, 2.83, 2.80, 258.0, 186.0, 830.0, 2.8, 66.0, 3.2, 113.0, 19.1, 0.37, 0.40),
        ("full_okls_cans", "okls_cans", {"update_freq": 1}, 2.81, 2.78, 212.0, 210.0, 216.0, 2.5, 30.5, 2.5, 114.0, 18.7, 0.38, 0.41),
        ("full_okls_fast", "okls_fast", {"q_poles": 4}, 2.80, 2.77, 193.0, 189.0, 208.0, 1.6, 9.7, 4.0, 115.0, 18.5, 0.39, 0.42),
        ("full_kfac_eigh", "kfac_eigh", {"update_freq": 10}, 2.88, 2.85, 270.0, 195.0, 845.0, 14.0, 64.0, 3.5, 116.0, 20.2, 0.34, 0.38),
        # Intentionally include slight overlap sum > step_ms to test #49-P0 bar/speedup invariance
        ("full_kfac_fast", "kfac_fast", {"subblock_size": 256}, 2.86, 2.83, 190.0, 186.0, 202.0, 1.0, 11.4, 3.2, 114.0, 19.7, 0.35, 0.39),
    ]
    for name, opt, kw, fraw, fema, sms, p50, p95, st, dc, ap, vr, wt_ppl, lam_acc, hs_norm in mock_full:
        _write_mock_run(
            tmp_path,
            name,
            opt,
            kw,
            2000,
            _curve(fraw, fema, sms, 2000),
            _timings(sms, st, dc, ap),
            peak_vram_gb=vr,
            p50_step_ms=p50,
            p95_step_ms=p95,
            downstream={
                "wikitext103_ppl": wt_ppl,
                "lambada_acc": lam_acc,
                "lambada_ppl": 28.0,
                "hellaswag_acc": hs_norm - 0.04,
                "hellaswag_acc_norm": hs_norm,
            },
            val_pos_buckets={"0:256": fema + 0.25, "256:512": fema - 0.05, "512:1024": fema - 0.15},
        )

    # T=1 profiles
    for name, opt, sms, dc in [
        ("profile_t1_shampoo_eigh", "shampoo_eigh", 825.0, 640.0),
        ("profile_t1_okls_eigh", "okls_eigh", 830.0, 645.0),
        ("profile_t1_kfac_eigh", "kfac_eigh", 845.0, 635.0),
    ]:
        _write_mock_run(
            tmp_path,
            name,
            opt,
            {"update_freq": 1},
            60,
            [{"step": 60.0, "wall_clock_s": 60 * sms / 1000.0, "val_loss": 6.2}],
            _timings(sms, 2.5, dc, 3.0),
        )

    # Ablation 1 JSON + Ablation 2 staleness + Ablation 3 Pareto
    (tmp_path / "ablation_dim_scaling.json").write_text(
        json.dumps(
            {
                "config": {"dims": [512, 1536, 4096], "gpu_name": "NVIDIA B300 SXM6 AC"},
                "power_law_slopes": {"eigh_ms": 2.85, "it_cancels_k1_amort_ms": 2.02, "it_cancels_k2_amort_ms": 2.05},
                "records": [
                    {"d": 512, "eigh_ms": 12.0, "fresh_chol_q4_ms": 3.0, "cans_ms": 4.0, "muon_ns_ms": 0.4, "it_cancels_k1_steady_ms": 0.4, "it_cancels_k1_amort_ms": 0.5, "it_cancels_k2_amort_ms": 0.7},
                    {"d": 1536, "eigh_ms": 125.0, "fresh_chol_q4_ms": 24.0, "cans_ms": 14.0, "muon_ns_ms": 1.2, "it_cancels_k1_steady_ms": 1.9, "it_cancels_k1_amort_ms": 2.8, "it_cancels_k2_amort_ms": 3.5},
                    {"d": 4096, "eigh_ms": 515.0, "fresh_chol_q4_ms": 85.0, "cans_ms": 52.0, "muon_ns_ms": 6.0, "it_cancels_k1_steady_ms": 3.6, "it_cancels_k1_amort_ms": 6.9, "it_cancels_k2_amort_ms": 8.4},
                ],
            }
        )
    )
    for rname, opt, sms, fl in [
        ("ablation_stale_okls_eigh_t1", "okls_eigh", 830.0, 3.15),
        ("ablation_stale_okls_eigh_t10", "okls_eigh", 258.0, 3.19),
        ("ablation_stale_okls_eigh_t50", "okls_eigh", 198.0, 3.27),
        ("ablation_stale_okls_fast", "okls_fast", 193.0, 3.16),
    ]:
        _write_mock_run(tmp_path, rname, opt, {}, 400, _curve(fl, fl - 0.02, sms, 400), _timings(sms, 2.0, 10.0, 3.0))

    for tag, sms, fl in [
        ("q2_k4_r25", 187.0, 3.31),
        ("q4_k4_r25", 193.0, 3.24),
        ("q6_k4_r25", 201.0, 3.23),
        ("q4_k1_r25", 188.0, 3.29),
        ("q4_k2_r25", 190.0, 3.26),
        ("q4_k8_r25", 199.0, 3.23),
        ("q4_k4_r10", 202.0, 3.24),
        ("q4_k4_r50", 191.0, 3.25),
        ("q4_k4_r100", 190.0, 3.28),
    ]:
        _write_mock_run(tmp_path, f"ablation_pareto_okls_{tag}", "okls_fast", {}, 250, _curve(fl, fl - 0.02, sms, 250), _timings(sms, 1.5, 9.5, 3.0))

    rc = pr.main(["--results-dir", str(tmp_path)])
    assert rc == 0

    fig_dir = tmp_path / "figures"
    for fname in (
        "val_loss_vs_steps.png",
        "val_loss_vs_wallclock.png",
        "step_timing_breakdown.png",
        "decomp_speedup_and_throughput.png",
        "step_time_jitter_p50_p95.png",
        "ablation_dim_scaling.png",
        "ablation_staleness.png",
        "ablation_pareto_q_k_qref.png",
    ):
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing figure {fname}"
        raw = fpath.read_bytes()
        assert len(raw) > 10_000 and raw[:8] == PNG_MAGIC

    md = (tmp_path / "comparison_table.md").read_text()
    for token in (
        "AdamW (Baseline)",
        "Muon (NS-5)",
        "Shampoo (It Cancels, T=1)",
        "OKLS (It Cancels, T=1)",
        "K-FAC (It Cancels, T=1)",
        "Loss @ T_AdamW",
        "Steps / Wall(s) to Muon",
        "Peak VRAM (GiB)",
        "Downstream Evaluations & Long-Context Loss Breakdown",
        "WikiText-103 PPL",
        "HellaSwag Acc (Norm)",
    ):
        assert token in md, f"Missing {token!r} in comparison_table.md"


def test_harmonic_throughput_defeats_jensens_inequality() -> None:
    """Verify RunData.true_tokens_per_sec / true_tflops_per_gpu avoid periodic-spike inflation."""
    # Simulate T=10 eigh: mean step = 300ms (true tok/s = 524288/0.3 = 1.7476M),
    # while arithmetic mean of per-step tok/s is inflated to 2.13M (+22%) and TFLOPs to 724.
    run = pr.RunData(
        run_name="full_okls_eigh",
        key="okls_eigh",
        family="okls",
        optimizer="okls_eigh",
        is_profile_t1=False,
        summary={
            "training_config": {"tokens_per_step": 524_288},
            "timing_summary": {
                "step_total_ms": {"mean": 300.0},
                "tokens_per_sec": {"mean": 2_130_000.0},
                "tflops_per_gpu": {"mean": 724.0},
            },
        },
        eval_points=[],
    )
    true_tok = run.true_tokens_per_sec()
    true_tf = run.true_tflops_per_gpu()
    assert true_tok == pytest.approx(524_288 / 0.3, rel=1e-6)
    assert true_tf == pytest.approx(724.0 * (true_tok / 2_130_000.0), rel=1e-6)
    assert true_tok < 1_800_000.0 and true_tf < 600.0
