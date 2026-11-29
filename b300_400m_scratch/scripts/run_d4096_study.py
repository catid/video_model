#!/usr/bin/env python3
"""8-GPU B300 orchestrator for the iso-parameter (608M) & iso-time (521.8 s) d=4096 study.

Implements the 3-stage experimental protocol from `docs/d4096_architecture_plan.md`, writing
all outputs cleanly under `results_d4096/` (leaving the existing `results/` d=1536 campaign
completely untouched):

  - `--phase arch` (Stage 1, 120.0 s iso-time cosine-calibrated bake-off):
      * 1A: All 6 ~608M d=4096 presets (A, B, C, D, D-tied, E) on `muon` at bs=64 (524K).
      * 1B: Top-2 presets from 1A cross-checked on upgraded `okls_fast` at bs=64.
      * 1C: Batch-size bake-off (`bs=32 [262K]` vs `bs=64 [524K]`) on Winner #1 for `muon`
            and upgraded `okls_fast`.
      * Saves `results_d4096/arch_summary.json` (`winner_arch`, `runner_up_arch`,
        `winning_micro_batch_size`, ranked table, and merged run records).

  - `--phase tune` (Stage 2, 75.0 s iso-time cosine-calibrated HParam tuning on Winner #1):
      * 2A: 4-point width-scaled peak-LR sweeps across `adamw` (run first to lock
            `aux_lr = adamw_best_lr`), `muon`, `okls_fast`, `shampoo_fast`, `kfac_fast`,
            with automatic 1-step endpoint boundary extension.
      * 2B: Targeted secondary knob & parity refinement (`adamw` aux_lr/wd, `muon`
            Polar Express / wd, `okls_fast` k=16 / wd=0.01, `okls_cans` 1.0x/0.7x LR parity).
      * Saves `results_d4096/tune_summary.json` (`adamw_best_lr`, `aux_lr_locked`,
        `best_lr_by_family`, `best_hparams_by_run`, and merged run records).

  - `--phase full` (Stage 3, exact 521.8 s iso-time full cosine-decayed showdown):
      * Core (6 runs on Winner Arch #1): `adamw`, `muon`, `okls_fast`, `okls_cans`,
        `shampoo_fast`, `kfac_fast`.
      * Alt (2 runs on Runner-Up Arch #2): top-2 optimizers (`okls_fast`, `muon` by default).
      * Every run uses calibrated `N_steps = floor((521.8 - t_init) / t_step)` from a quick
        20-step timing probe so 100% of cosine decay (`min_lr_ratio=0.05`) completes right at
        `521.8 s`, with `--ema-decays 0.985,0.99,0.995` and full 8-GPU downstream evals
        (WikiText-103, LAMBADA, HellaSwag).

Safety guards:
  - Locked `lm_head_zero_init=False` by default across all d=4096 presets (per #71/#124).
  - Process-group isolation (`start_new_session=True`) + `os.killpg` cleanup on abort.
  - Strict `--resume` validation and persistent `calibration_cache.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/catid/second")
DEFAULT_TORCHRUN = Path(sys.executable).parent / "torchrun"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results_d4096"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "finewebedu10B"

LEADER_WALL_BUDGET_S = 521.8
STAGE1_WALL_BUDGET_S = 120.0
STAGE2_WALL_BUDGET_S = 75.0
CALIB_PROBE_STEPS = 20

# Finalized 607.6M +/- 2% d=4096 presets from docs/d4096_architecture_plan.md
D4096_ARCH_PRESETS: list[dict[str, Any]] = [
    {
        "tag": "a",
        "preset": "d4096_l4_ff4608_gqa",
        "params_m": 600.35,
        "n_layers": 4,
        "tied": True,
        "d_emb": None,
        "est_step_ms_bs64": {
            "adamw": 188.4,
            "muon": 194.2,
            "okls_fast": 199.8,
            "okls_cans": 212.0,
            "shampoo_fast": 195.9,
            "kfac_fast": 199.9,
        },
        "est_step_ms_bs32": {
            "adamw": 102.5,
            "muon": 108.3,
            "okls_fast": 114.0,
            "okls_cans": 126.2,
            "shampoo_fast": 110.0,
            "kfac_fast": 114.1,
        },
    },
    {
        "tag": "b",
        "preset": "d4096_l4_ff5632_gqa_f1536",
        "params_m": 611.75,
        "n_layers": 4,
        "tied": False,
        "d_emb": 1536,
        "est_step_ms_bs64": {
            "adamw": 175.1,
            "muon": 181.3,
            "okls_fast": 189.3,
            "okls_cans": 204.5,
            "shampoo_fast": 184.4,
            "kfac_fast": 188.2,
        },
        "est_step_ms_bs32": {
            "adamw": 95.7,
            "muon": 101.9,
            "okls_fast": 109.9,
            "okls_cans": 125.1,
            "shampoo_fast": 105.0,
            "kfac_fast": 108.8,
        },
    },
    {
        "tag": "c",
        "preset": "d4096_l6_ff2560_gqa_f1536",
        "params_m": 607.57,
        "n_layers": 6,
        "tied": False,
        "d_emb": 1536,
        "est_step_ms_bs64": {
            "adamw": 182.4,
            "muon": 187.6,
            "okls_fast": 196.4,
            "okls_cans": 209.9,
            "shampoo_fast": 191.6,
            "kfac_fast": 198.2,
        },
        "est_step_ms_bs32": {
            "adamw": 99.7,
            "muon": 104.9,
            "okls_fast": 113.7,
            "okls_cans": 127.1,
            "shampoo_fast": 108.9,
            "kfac_fast": 115.4,
        },
    },
    {
        "tag": "d",
        "preset": "d4096_l8_ff2816_ba2048_f1536",
        "params_m": 611.78,
        "n_layers": 8,
        "tied": False,
        "d_emb": 1536,
        "est_step_ms_bs64": {
            "adamw": 183.9,
            "muon": 187.2,
            "okls_fast": 198.7,
            "okls_cans": 213.0,
            "shampoo_fast": 193.6,
            "kfac_fast": 201.4,
        },
        "est_step_ms_bs32": {
            "adamw": 100.8,
            "muon": 104.1,
            "okls_fast": 115.6,
            "okls_cans": 129.9,
            "shampoo_fast": 110.5,
            "kfac_fast": 118.3,
        },
    },
    {
        "tag": "d_tied",
        "preset": "d4096_l8_ff2432_ba2048_tied",
        "params_m": 612.96,
        "n_layers": 8,
        "tied": True,
        "d_emb": None,
        "est_step_ms_bs64": {
            "adamw": 200.9,
            "muon": 203.5,
            "okls_fast": 214.8,
            "okls_cans": 228.6,
            "shampoo_fast": 210.0,
            "kfac_fast": 217.8,
        },
        "est_step_ms_bs32": {
            "adamw": 109.7,
            "muon": 112.3,
            "okls_fast": 123.6,
            "okls_cans": 137.4,
            "shampoo_fast": 118.8,
            "kfac_fast": 126.6,
        },
    },
    {
        "tag": "e",
        "preset": "d4096_l8_ff3584_ba2048_ft1536",
        "params_m": 610.02,
        "n_layers": 8,
        "tied": True,
        "d_emb": 1536,
        "est_step_ms_bs64": {
            "adamw": 204.9,
            "muon": 209.9,
            "okls_fast": 221.4,
            "okls_cans": 237.5,
            "shampoo_fast": 215.7,
            "kfac_fast": 223.3,
        },
        "est_step_ms_bs32": {
            "adamw": 112.0,
            "muon": 117.0,
            "okls_fast": 128.5,
            "okls_cans": 144.6,
            "shampoo_fast": 122.8,
            "kfac_fast": 130.4,
        },
    },
]

PRESET_BY_NAME: dict[str, dict[str, Any]] = {p["preset"]: p for p in D4096_ARCH_PRESETS}
PRESET_BY_TAG: dict[str, dict[str, Any]] = {p["tag"]: p for p in D4096_ARCH_PRESETS}

DEFAULT_WINNER_ARCH = "d4096_l8_ff2816_ba2048_f1536"
DEFAULT_RUNNER_UP_ARCH = "d4096_l8_ff3584_ba2048_ft1536"

# Stage-2 4-point width-scaled peak-LR grids (docs/d4096_architecture_plan.md Section 6)
TUNE_FAMILY_ORDER = ("adamw", "muon", "okls", "shampoo", "kfac")

TUNE_LR_GRIDS: dict[str, list[float]] = {
    "adamw": [3e-4, 6e-4, 1.0e-3, 1.5e-3],
    "muon": [1.5e-3, 3.0e-3, 5.0e-3, 8.0e-3],
    "okls": [7.5e-3, 1.5e-2, 3.0e-2, 5.0e-2],
    "shampoo": [2e-4, 4e-4, 8e-4, 1.5e-3],
    "kfac": [1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2],
}

DEFAULT_FAMILY_LRS: dict[str, float] = {
    "adamw": 6e-4,
    "muon": 3.0e-3,
    "okls": 1.5e-2,
    "shampoo": 4e-4,
    "kfac": 3.0e-3,
}

FAMILY_COMMON_HPARAMS: dict[str, dict[str, Any]] = {
    "adamw": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "embed_weight_decay": 0.0},
    "muon": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1, "embed_weight_decay": 0.0},
    "shampoo": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-6, "weight_decay": 0.1, "embed_weight_decay": 0.0},
    "okls": {"beta1": 0.9684, "beta2": 0.9482, "eps": 1e-9, "weight_decay": 0.0303, "embed_weight_decay": 0.0},
    "kfac": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.01, "embed_weight_decay": 0.0},
}

DEFAULT_OPT_KWARGS: dict[str, dict[str, Any]] = {
    "adamw": {},
    "muon": {"momentum": 0.95, "nesterov": True, "ns_steps": 5, "scale_mode": "moonlight"},
    "okls_fast": {
        "q_poles": 4,
        "sketch_rank": 8,
        "refresh_freq": 25,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
    },
    "okls_cans": {"update_freq": 1},
    "shampoo_fast": {
        "q_poles": 4,
        "sketch_rank": 8,
        "refresh_freq": 25,
        "exact_cov_tracking": True,
        "sketch_mode": "ortho",
    },
    "kfac_fast": {
        "subblock_size": 256,
        "sketch_rank": 4,
        "refresh_freq": 25,
        "damping_mode": "relative",
        "rel_damping": 0.01,
        "kl_clip": 1e-2,
        "kl_clip_schedule": "cosine",
    },
}

TUNE_OPT_BY_FAMILY: dict[str, str] = {
    "adamw": "adamw",
    "muon": "muon",
    "okls": "okls_fast",
    "shampoo": "shampoo_fast",
    "kfac": "kfac_fast",
}

SHOWDOWN_CORE_TEMPLATES: list[dict[str, Any]] = [
    {"short_name": "adamw", "family": "adamw", "optimizer": "adamw"},
    {"short_name": "muon", "family": "muon", "optimizer": "muon"},
    {"short_name": "okls_fast", "family": "okls", "optimizer": "okls_fast"},
    {"short_name": "okls_cans", "family": "okls", "optimizer": "okls_cans"},
    {"short_name": "shampoo_fast", "family": "shampoo", "optimizer": "shampoo_fast"},
    {"short_name": "kfac_fast", "family": "kfac", "optimizer": "kfac_fast"},
]


@dataclass
class D4096RunSpec:
    run_name: str
    short_name: str
    stage: str  # "1a", "1b", "1c", "2a", "2b", "core", "alt", "calib"
    family: str
    optimizer: str
    model_preset: str
    micro_batch_size: int
    grad_accum: int
    target_wall_s: float
    lr: float
    aux_lr: float | None
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    embed_weight_decay: float
    steps: int
    warmup_steps: int
    eval_every: int
    log_every: int
    warmup_timing_steps: int
    profile_allreduce_every: int
    optimizer_kwargs: dict[str, Any] = field(default_factory=dict)
    compile_flag: bool = True
    skip_init_eval: bool = False
    eval_downstream: bool = False


def format_lr_tag(lr: float) -> str:
    return f"{lr:.4g}".replace("+", "").replace(".", "p")


def _should_compile(
    run_name: str,
    short_name: str,
    optimizer: str,
    family: str,
    global_compile: bool,
    no_compile_for: set[str],
    compile_for: set[str],
) -> bool:
    tokens = {run_name.lower(), short_name.lower(), optimizer.lower(), family.lower()}
    if tokens & no_compile_for:
        return False
    if tokens & compile_for:
        return True
    return global_compile


def _train_supports_no_lm_head_zero_init() -> bool:
    """Detect cleanly whether `second_opt.train` accepts `--no-lm-head-zero-init`."""
    try:
        from second_opt.train import build_arg_parser as train_arg_parser

        p = train_arg_parser()
        return "--no-lm-head-zero-init" in p._option_string_actions
    except Exception:
        return False


# =============================================================================
# Step-Count Calibration for Exact Iso-Time Cosine Schedules
# =============================================================================


def compute_calibrated_steps(
    target_wall_s: float,
    step_ms: float,
    init_overhead_s: float = 0.0,
    *,
    min_steps: int = 20,
    max_init_fraction: float = 0.35,
) -> int:
    """Compute exact integer step count so full cosine decay completes right at `target_wall_s`.

    Formula:
        N_steps = max(min_steps, floor((target_wall_s - clamp(init_overhead_s)) / (step_ms / 1000)))
    """
    if target_wall_s <= 0.0:
        raise ValueError(f"target_wall_s must be > 0, got {target_wall_s}")
    if step_ms <= 0.0 or not math.isfinite(step_ms):
        raise ValueError(f"step_ms must be finite and > 0, got {step_ms}")
    clamped_init = min(max(0.0, float(init_overhead_s)), float(target_wall_s) * float(max_init_fraction))
    usable_s = max(0.0, float(target_wall_s) - clamped_init)
    steps = int(math.floor(usable_s / (float(step_ms) / 1000.0)))
    return max(int(min_steps), steps)


def extract_probe_timing(summary: dict[str, Any]) -> tuple[float, float]:
    """Extract `(steady_step_ms, init_overhead_s)` from a calibration probe `summary.json`."""
    ts = summary.get("timing_summary", {})
    step_ms = float(ts.get("step_total_ms", {}).get("mean", 0.0))
    if step_ms <= 0.0 or not math.isfinite(step_ms):
        raise ValueError("Calibration summary missing finite timing_summary.step_total_ms.mean")
    probe_steps = int(summary.get("training_config", {}).get("steps", CALIB_PROBE_STEPS))
    wall_s = float(summary.get("results", {}).get("train_wall_clock_s", 0.0))
    steady_s = probe_steps * (step_ms / 1000.0)
    init_overhead_s = max(0.0, wall_s - steady_s) if wall_s > 0.0 else 0.0
    return step_ms, init_overhead_s


def analytical_timing_prior(
    model_preset: str,
    optimizer: str,
    micro_batch_size: int,
    compile_flag: bool,
) -> tuple[float, float]:
    """Return `(est_step_ms, est_init_overhead_s)` from `docs/d4096_architecture_plan.md`."""
    meta = PRESET_BY_NAME.get(model_preset)
    if meta is not None:
        table = meta["est_step_ms_bs32"] if micro_batch_size <= 32 else meta["est_step_ms_bs64"]
        base_ms = float(table.get(optimizer.lower(), table["okls_fast"]))
        if micro_batch_size not in (32, 64):
            # Scale roughly linearly with micro-batch around bs=64
            base_ms = float(meta["est_step_ms_bs64"].get(optimizer.lower(), 200.0)) * (
                0.15 + 0.85 * (float(micro_batch_size) / 64.0)
            )
        n_layers = int(meta["n_layers"])
    else:
        base_ms = 200.0 * (float(micro_batch_size) / 64.0)
        n_layers = 8
    init_s = (2.0 + 0.8 * n_layers) if compile_flag else 1.5
    return base_ms, init_s


def calibration_key(
    model_preset: str,
    optimizer: str,
    micro_batch_size: int,
    grad_accum: int,
    compile_flag: bool,
    opt_kwargs: dict[str, Any],
) -> str:
    # Only include kwargs that materially affect step latency
    perf_keys = (
        "q_poles",
        "sketch_rank",
        "sketch_mode",
        "refresh_freq",
        "update_freq",
        "exact_cov_tracking",
        "subblock_size",
    )
    perf_subset = {k: opt_kwargs[k] for k in perf_keys if k in opt_kwargs}
    return json.dumps(
        {
            "preset": model_preset,
            "opt": optimizer.lower(),
            "bs": int(micro_batch_size),
            "ga": int(grad_accum),
            "compile": bool(compile_flag),
            "kw": perf_subset,
        },
        sort_keys=True,
    )


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[warn] Could not read {path}: {exc}", file=sys.stderr)
        return {}


def save_json_dict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def apply_schedule_for_steps(spec: D4096RunSpec, steps: int, args: argparse.Namespace) -> D4096RunSpec:
    """Update steps, warmup (5%), eval cadence, and timing-warmup cleanly for calibrated `steps`."""
    steps = max(1, int(steps))
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.05 * steps)))
    if args.eval_every is not None:
        eval_every = min(int(args.eval_every), steps)
    elif spec.stage in ("core", "alt"):
        eval_every = max(1, steps // 10)
    elif spec.stage in ("1a", "1b", "1c"):
        eval_every = max(1, steps // 2)
    else:
        eval_every = max(1, steps // 2)
    return D4096RunSpec(
        **{
            **asdict(spec),
            "steps": steps,
            "warmup_steps": min(warmup, steps),
            "eval_every": eval_every,
            "warmup_timing_steps": min(10, max(1, steps // 8)),
            "profile_allreduce_every": min(200, steps) if spec.stage in ("core", "alt") else steps,
        }
    )


# =============================================================================
# Subprocess Execution & Resume Hygiene
# =============================================================================


def build_torchrun_cmd(
    spec: D4096RunSpec,
    args: argparse.Namespace,
    *,
    explicit_no_lm_zero: bool | None = None,
) -> list[str]:
    if explicit_no_lm_zero is None:
        explicit_no_lm_zero = _train_supports_no_lm_head_zero_init()
    cmd = [
        str(args.torchrun_bin),
        "--standalone",
        f"--nproc_per_node={args.nproc}",
        "-m",
        "second_opt.train",
        "--run-name",
        spec.run_name,
        "--output-dir",
        str(args.output_dir),
        "--data-dir",
        str(args.data_dir),
        "--model-preset",
        spec.model_preset,
        "--optimizer",
        spec.optimizer,
        "--optimizer-kwargs",
        json.dumps(spec.optimizer_kwargs, sort_keys=True),
        "--lr",
        f"{spec.lr:g}",
        "--min-lr-ratio",
        f"{args.min_lr_ratio:g}",
        "--beta1",
        f"{spec.beta1:g}",
        "--beta2",
        f"{spec.beta2:g}",
        "--eps",
        f"{spec.eps:g}",
        "--weight-decay",
        f"{spec.weight_decay:g}",
        "--embed-weight-decay",
        f"{spec.embed_weight_decay:g}",
        "--grad-clip",
        f"{args.grad_clip:g}",
        "--steps",
        str(spec.steps),
        "--warmup-steps",
        str(spec.warmup_steps),
        "--micro-batch-size",
        str(spec.micro_batch_size),
        "--grad-accum",
        str(spec.grad_accum),
        "--eval-every",
        str(spec.eval_every),
        "--log-every",
        str(spec.log_every),
        "--val-tokens",
        str(args.val_tokens),
        "--warmup-timing-steps",
        str(spec.warmup_timing_steps),
        "--profile-allreduce-every",
        str(spec.profile_allreduce_every),
        "--seed",
        str(args.seed),
        "--dtype",
        args.dtype,
    ]
    if spec.aux_lr is not None:
        cmd.extend(["--aux-lr", f"{spec.aux_lr:g}"])
    if args.qk_norm:
        cmd.append("--qk-norm")
    else:
        cmd.append("--no-qk-norm")
    # Locked lm_head_zero_init=False guard (per #71 / #124): NEVER enable by default!
    if args.lm_head_zero_init:
        cmd.append("--lm-head-zero-init")
    elif explicit_no_lm_zero:
        cmd.append("--no-lm-head-zero-init")
    if args.ema_decays:
        cmd.extend(["--ema-decays", args.ema_decays])
        if args.ema_warmup_mode:
            cmd.extend(["--ema-warmup-mode", args.ema_warmup_mode])
    if spec.eval_downstream:
        cmd.append("--eval-downstream")
    cmd.append("--shard-optimizer" if args.shard_optimizer else "--no-shard-optimizer")
    cmd.append("--compile" if spec.compile_flag else "--no-compile")
    if spec.skip_init_eval:
        cmd.append("--skip-init-eval")
    return cmd


def build_subprocess_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    env["NCCL_NVLS_ENABLE"] = "0"
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    return env


def _normalize_kwargs(d: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(d, dict):
        return {}
    return {k: v for k, v in d.items() if k not in ("grad_accum", "seed", "sketch_seed")}


def is_run_complete(output_dir: Path, spec: D4096RunSpec, args: argparse.Namespace) -> bool:
    """Strict resume validation verifying summary.json & metrics.jsonl match `spec`."""
    run_dir = output_dir / spec.run_name
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not summary_path.exists() or not metrics_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text())
        tc = data["training_config"]
        res = data["results"]
        if int(tc["steps"]) != int(spec.steps):
            return False
        if str(data.get("optimizer", "")).lower() != spec.optimizer.lower():
            return False
        if not math.isclose(float(tc["lr"]), float(spec.lr), rel_tol=1e-6, abs_tol=1e-12):
            return False
        if bool(data.get("compile", False)) != bool(spec.compile_flag):
            return False
        if int(data.get("seed", args.seed)) != int(args.seed):
            return False
        if int(tc.get("micro_batch_size", spec.micro_batch_size)) != int(spec.micro_batch_size):
            return False
        if int(tc.get("grad_accum", spec.grad_accum)) != int(spec.grad_accum):
            return False
        if _normalize_kwargs(data.get("optimizer_kwargs")) != _normalize_kwargs(spec.optimizer_kwargs):
            return False
        # Verify architecture match when model_config is recorded
        mc = data.get("model_config", {})
        meta = PRESET_BY_NAME.get(spec.model_preset)
        if meta is not None and mc.get("n_layers") is not None:
            if int(mc["n_layers"]) != int(meta["n_layers"]):
                return False
        val_loss = res.get("final_val_loss")
        return val_loss is not None and math.isfinite(float(val_loss))
    except Exception:
        return False


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


def _extract_run_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    res = summary.get("results", {})
    raw_vl = res.get("final_val_loss")
    ema_vl = res.get("final_ema_val_loss")
    if ema_vl is None and isinstance(res.get("val_history"), list) and res["val_history"]:
        ema_vl = res["val_history"][-1].get("ema_val_loss")
    ts = summary.get("timing_summary", {})
    step_ms = ts.get("step_total_ms", {}).get("mean")
    return {
        "final_val_loss": float(raw_vl) if raw_vl is not None else None,
        "final_val_ppl": float(res["final_val_ppl"]) if res.get("final_val_ppl") is not None else None,
        "final_ema_val_loss": float(ema_vl) if ema_vl is not None else None,
        "loss_spike_count": int(res.get("loss_spike_count", 0) or 0),
        "train_wall_clock_s": float(res.get("train_wall_clock_s", 0.0)),
        "mean_step_ms": float(step_ms) if step_ms is not None else None,
        "total_params": summary.get("model_params", {}).get("total"),
    }


def execute_run(spec: D4096RunSpec, args: argparse.Namespace) -> dict[str, Any]:
    cmd = build_torchrun_cmd(spec, args)
    env = build_subprocess_env(args)
    env_prefix = f"NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS={args.omp_threads}"
    pretty_cmd = f"{env_prefix} " + " ".join(shlex.quote(c) for c in cmd)

    if args.resume and is_run_complete(args.output_dir, spec, args):
        summary = json.loads((args.output_dir / spec.run_name / "summary.json").read_text())
        m = _extract_run_metrics(summary)
        score = m["final_ema_val_loss"] if m["final_ema_val_loss"] is not None else m["final_val_loss"]
        print(
            f"[resume-skip] {spec.run_name} ({spec.model_preset}, {spec.steps} steps, "
            f"val_loss={score:.4f}, wall={m['train_wall_clock_s']:.1f}s)",
            flush=True,
        )
        return {
            "spec": asdict(spec),
            "status": "skipped_complete",
            "returncode": 0,
            **m,
            "command": pretty_cmd,
        }

    if args.dry_run:
        print(
            f"[dry-run] {spec.run_name} [preset={spec.model_preset}, bs={spec.micro_batch_size}, "
            f"target={spec.target_wall_s:.1f}s -> steps={spec.steps}]:\n  {pretty_cmd}",
            flush=True,
        )
        return {
            "spec": asdict(spec),
            "status": "dry_run",
            "returncode": 0,
            "command": pretty_cmd,
        }

    run_dir = args.output_dir / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "stdout.log"

    print(
        f"\n[launch] {spec.run_name} (preset={spec.model_preset}, bs={spec.micro_batch_size}, "
        f"steps={spec.steps}, target={spec.target_wall_s:.1f}s)\n  {pretty_cmd}\n  log -> {log_path}",
        flush=True,
    )
    t0 = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    try:
        with log_path.open("w") as log_f:
            log_f.write(f"# CMD: {pretty_cmd}\n")
            log_f.flush()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_f.write(line)
                log_f.flush()
            rc = proc.wait()
    except BaseException:
        if proc is not None:
            _terminate_process_group(proc)
        raise
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc)

    elapsed = time.perf_counter() - t0
    if rc != 0:
        print(f"[FAILED] {spec.run_name} exited with code {rc} after {elapsed:.1f}s", flush=True)
        return {
            "spec": asdict(spec),
            "status": "failed",
            "returncode": rc,
            "elapsed_s": elapsed,
            "final_val_loss": None,
            "final_ema_val_loss": None,
            "command": pretty_cmd,
        }

    summary = json.loads((run_dir / "summary.json").read_text())
    return {
        "spec": asdict(spec),
        "status": "ok",
        "returncode": 0,
        "elapsed_s": elapsed,
        **_extract_run_metrics(summary),
        "command": pretty_cmd,
    }


def calibrate_spec_steps(
    spec: D4096RunSpec,
    args: argparse.Namespace,
    calib_cache: dict[str, dict[str, float]],
    calib_cache_path: Path,
) -> D4096RunSpec:
    """Calibrate `spec.steps` for `spec.target_wall_s` using cache, 20-step probe, or analytical prior."""
    if args.steps is not None:
        return apply_schedule_for_steps(spec, int(args.steps), args)

    ckey = calibration_key(
        spec.model_preset,
        spec.optimizer,
        spec.micro_batch_size,
        spec.grad_accum,
        spec.compile_flag,
        spec.optimizer_kwargs,
    )
    entry = calib_cache.get(ckey)

    if entry is None and args.calibrate and not args.dry_run:
        # Run a quick 20-step timing probe on 8x B300 (skipping init/downstream evals)
        tag = PRESET_BY_NAME.get(spec.model_preset, {}).get("tag", spec.model_preset)
        k_tag = f"_k{spec.optimizer_kwargs['sketch_rank']}" if "sketch_rank" in spec.optimizer_kwargs else ""
        ec_tag = "_ec" if spec.optimizer_kwargs.get("exact_cov_tracking") else ""
        probe_name = f"calib_{tag}_{spec.optimizer}{k_tag}{ec_tag}_bs{spec.micro_batch_size}"
        probe_spec = D4096RunSpec(
            run_name=probe_name,
            short_name=spec.short_name,
            stage="calib",
            family=spec.family,
            optimizer=spec.optimizer,
            model_preset=spec.model_preset,
            micro_batch_size=spec.micro_batch_size,
            grad_accum=spec.grad_accum,
            target_wall_s=0.0,
            lr=spec.lr,
            aux_lr=spec.aux_lr,
            beta1=spec.beta1,
            beta2=spec.beta2,
            eps=spec.eps,
            weight_decay=spec.weight_decay,
            embed_weight_decay=spec.embed_weight_decay,
            steps=args.calib_steps,
            warmup_steps=max(1, args.calib_steps // 4),
            eval_every=0,
            log_every=args.calib_steps,
            warmup_timing_steps=min(8, max(2, args.calib_steps // 3)),
            profile_allreduce_every=0,
            optimizer_kwargs=dict(spec.optimizer_kwargs),
            compile_flag=spec.compile_flag,
            skip_init_eval=True,
            eval_downstream=False,
        )
        # Re-use existing probe summary if present
        probe_summary_path = args.output_dir / probe_name / "summary.json"
        if args.resume and probe_summary_path.exists():
            try:
                probe_sum = json.loads(probe_summary_path.read_text())
                step_ms, init_s = extract_probe_timing(probe_sum)
                entry = {"step_ms": step_ms, "init_overhead_s": init_s, "source": "probe_cached"}
            except Exception:
                entry = None
        if entry is None:
            rec = execute_run(probe_spec, args)
            if rec["returncode"] == 0 and probe_summary_path.exists():
                probe_sum = json.loads(probe_summary_path.read_text())
                step_ms, init_s = extract_probe_timing(probe_sum)
                entry = {"step_ms": step_ms, "init_overhead_s": init_s, "source": "probe_measured"}
        if entry is not None:
            calib_cache[ckey] = entry
            save_json_dict(calib_cache_path, calib_cache)
            print(
                f"[calib] {spec.model_preset}/{spec.optimizer}/bs={spec.micro_batch_size}: "
                f"step={entry['step_ms']:.1f}ms, init={entry['init_overhead_s']:.1f}s "
                f"-> {compute_calibrated_steps(spec.target_wall_s, entry['step_ms'], entry['init_overhead_s'])} steps "
                f"for {spec.target_wall_s:.1f}s",
                flush=True,
            )

    if entry is not None:
        step_ms = float(entry["step_ms"])
        init_s = float(entry.get("init_overhead_s", 0.0))
    else:
        step_ms, init_s = analytical_timing_prior(
            spec.model_preset, spec.optimizer, spec.micro_batch_size, spec.compile_flag
        )

    steps = compute_calibrated_steps(spec.target_wall_s, step_ms, init_s)
    return apply_schedule_for_steps(spec, steps, args)


# =============================================================================
# Merging, Winner Selection & Filtering
# =============================================================================


def merge_run_records(
    prior_records: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for rec in prior_records:
        rn = rec.get("spec", {}).get("run_name")
        if rn:
            by_name[rn] = rec
    for rec in new_records:
        rn = rec.get("spec", {}).get("run_name")
        if rn:
            by_name[rn] = rec
    return list(by_name.values())


def _record_score(rec: dict[str, Any]) -> float | None:
    if rec.get("status") not in ("ok", "skipped_complete"):
        return None
    for key in ("final_ema_val_loss", "final_val_loss"):
        v = rec.get(key)
        if v is not None and math.isfinite(float(v)):
            return float(v)
    return None


def _pick_best_stable(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    scored: list[tuple[bool, float, dict[str, Any]]] = []
    for rec in candidates:
        sc = _record_score(rec)
        if sc is None:
            continue
        spikes = int(rec.get("loss_spike_count", 0) or 0)
        scored.append((spikes > 2, sc, rec))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], t[1]))
    return scored[0][2]


def select_arch_winners(run_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select Top-2 distinct `d=4096` architectures and optimal batch size from Stage-1 records."""
    # Group Stage 1A + 1B runs by architecture preset at bs=64
    by_arch: dict[str, list[dict[str, Any]]] = {}
    for rec in run_records:
        sp = rec.get("spec", {})
        stage = sp.get("stage", "")
        preset = sp.get("model_preset")
        if preset and stage in ("1a", "1b"):
            by_arch.setdefault(preset, []).append(rec)

    ranked_archs: list[dict[str, Any]] = []
    for preset, recs in by_arch.items():
        best_muon = _pick_best_stable([r for r in recs if r.get("spec", {}).get("optimizer") == "muon"])
        best_okls = _pick_best_stable([r for r in recs if r.get("spec", {}).get("optimizer") == "okls_fast"])
        best_any = _pick_best_stable(recs)
        if best_any is None:
            continue
        muon_sc = _record_score(best_muon) if best_muon else None
        okls_sc = _record_score(best_okls) if best_okls else None
        # Primary ranking score: mean of available (muon, okls_fast) scores if both ran, else best_any
        avail = [x for x in (muon_sc, okls_sc) if x is not None]
        combined_score = float(sum(avail) / len(avail)) if avail else float(_record_score(best_any))
        best_score = float(_record_score(best_any))
        is_unstable = int(best_any.get("loss_spike_count", 0) or 0) > 2
        ranked_archs.append(
            {
                "preset": preset,
                "is_unstable": is_unstable,
                "best_val_loss": best_score,
                "combined_val_loss": combined_score,
                "muon_val_loss": muon_sc,
                "okls_fast_val_loss": okls_sc,
                "best_run": best_any["spec"]["run_name"],
            }
        )

    ranked_archs.sort(key=lambda x: (x["is_unstable"], x["best_val_loss"], x["combined_val_loss"]))
    winner_arch = ranked_archs[0]["preset"] if ranked_archs else DEFAULT_WINNER_ARCH
    runner_up_arch = (
        ranked_archs[1]["preset"]
        if len(ranked_archs) >= 2
        else (DEFAULT_RUNNER_UP_ARCH if winner_arch != DEFAULT_RUNNER_UP_ARCH else DEFAULT_WINNER_ARCH)
    )

    # Batch-size decision from Stage 1C vs Stage 1A/1B on winner_arch
    bs64_winner = _pick_best_stable(
        [
            r
            for r in run_records
            if r.get("spec", {}).get("model_preset") == winner_arch
            and int(r.get("spec", {}).get("micro_batch_size", 64)) == 64
        ]
    )
    bs32_winner = _pick_best_stable(
        [
            r
            for r in run_records
            if r.get("spec", {}).get("model_preset") == winner_arch
            and int(r.get("spec", {}).get("micro_batch_size", 64)) == 32
        ]
    )
    winning_bs = 64
    if bs32_winner is not None:
        s32 = _record_score(bs32_winner)
        s64 = _record_score(bs64_winner) if bs64_winner is not None else None
        if s32 is not None and (s64 is None or s32 < s64):
            winning_bs = 32

    return {
        "winner_arch": winner_arch,
        "runner_up_arch": runner_up_arch,
        "winning_micro_batch_size": winning_bs,
        "bs64_best_val_loss": _record_score(bs64_winner) if bs64_winner else None,
        "bs32_best_val_loss": _record_score(bs32_winner) if bs32_winner else None,
        "ranked_archs": ranked_archs,
        "runs": run_records,
    }


def select_tune_winners(run_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best LR & secondary knobs across Stage 2A + 2B with stability filtering."""
    by_family_2a: dict[str, list[dict[str, Any]]] = {}
    by_short_all: dict[str, list[dict[str, Any]]] = {}

    for rec in run_records:
        sp = rec.get("spec", {})
        fam = sp.get("family")
        short = sp.get("short_name")
        stage = sp.get("stage", "")
        if fam and stage in ("2a", "2a_boundary"):
            by_family_2a.setdefault(fam, []).append(rec)
        if short and stage in ("2a", "2a_boundary", "2b"):
            by_short_all.setdefault(short, []).append(rec)

    best_lr_by_family: dict[str, float] = {}
    best_val_by_family: dict[str, float] = {}
    best_run_by_family: dict[str, str] = {}
    for fam, cands in sorted(by_family_2a.items()):
        win = _pick_best_stable(cands)
        if win is not None:
            best_lr_by_family[fam] = float(win["spec"]["lr"])
            best_val_by_family[fam] = float(_record_score(win))
            best_run_by_family[fam] = str(win["spec"]["run_name"])

    best_lr_by_run: dict[str, float] = {}
    best_val_by_run: dict[str, float] = {}
    best_hparams_by_run: dict[str, dict[str, Any]] = {}
    for short, cands in sorted(by_short_all.items()):
        win = _pick_best_stable(cands)
        if win is not None:
            sp = win["spec"]
            best_lr_by_run[short] = float(sp["lr"])
            best_val_by_run[short] = float(_record_score(win))
            best_hparams_by_run[short] = {
                "run_name": sp["run_name"],
                "lr": float(sp["lr"]),
                "aux_lr": float(sp["aux_lr"]) if sp.get("aux_lr") is not None else None,
                "weight_decay": float(sp["weight_decay"]),
                "beta2": float(sp["beta2"]),
                "optimizer_kwargs": dict(sp.get("optimizer_kwargs", {})),
            }

    # Determine locked aux_lr: prefer AdamW Stage-2B winner's aux_lr if decoupled aux_lr won, else adamw_best_lr
    adamw_best_lr = best_lr_by_family.get("adamw")
    adamw_hp = best_hparams_by_run.get("adamw", {})
    aux_lr_locked = (
        adamw_hp.get("aux_lr")
        if adamw_hp.get("aux_lr") is not None
        else (adamw_hp.get("lr") if adamw_hp.get("lr") is not None else adamw_best_lr)
    )

    return {
        "adamw_best_lr": adamw_best_lr,
        "aux_lr_locked": aux_lr_locked,
        "best_lr_by_family": best_lr_by_family,
        "best_val_loss_by_family": best_val_by_family,
        "best_run_by_family": best_run_by_family,
        "best_lr_by_run": best_lr_by_run,
        "best_val_loss_by_run": best_val_by_run,
        "best_hparams_by_run": best_hparams_by_run,
        "runs": run_records,
    }


def check_boundary_extension(
    grid: list[float],
    family_records: list[dict[str, Any]],
) -> float | None:
    """If family's best stable LR lands on an endpoint of `grid`, propose 1 extension step."""
    win = _pick_best_stable(family_records)
    if win is None:
        return None
    best_lr = float(win["spec"]["lr"])
    if math.isclose(best_lr, grid[0], rel_tol=1e-6):
        return float(f"{0.5 * grid[0]:.4g}")
    if math.isclose(best_lr, grid[-1], rel_tol=1e-6):
        return float(f"{1.6 * grid[-1]:.4g}")
    return None


def filter_specs(
    specs: list[D4096RunSpec],
    only_csv: str | None,
    *,
    allow_empty: bool = False,
) -> list[D4096RunSpec]:
    if not only_csv:
        return specs
    wanted = {tok.strip().lower() for tok in only_csv.split(",") if tok.strip()}
    selected = []
    for s in specs:
        preset_tag = PRESET_BY_NAME.get(s.model_preset, {}).get("tag", "").lower()
        tokens = {
            s.run_name.lower(),
            s.short_name.lower(),
            s.optimizer.lower(),
            s.family.lower(),
            s.stage.lower(),
            s.model_preset.lower(),
            preset_tag,
        }
        if tokens & wanted:
            selected.append(s)
    if not selected and not allow_empty:
        avail = [s.run_name for s in specs]
        raise ValueError(f"--only={only_csv!r} matched no runs. Available: {avail}")
    return selected


# =============================================================================
# Stage Spec Builders
# =============================================================================


def _get_okls_fast_base_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kw = dict(DEFAULT_OPT_KWARGS["okls_fast"])
    if args.okls_fast_kwargs:
        kw.update(json.loads(args.okls_fast_kwargs))
    return kw


def _make_spec(
    *,
    run_name: str,
    short_name: str,
    stage: str,
    family: str,
    optimizer: str,
    model_preset: str,
    micro_batch_size: int,
    target_wall_s: float,
    lr: float,
    aux_lr: float | None,
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
    weight_decay: float | None = None,
    beta2: float | None = None,
    optimizer_kwargs: dict[str, Any] | None = None,
    eval_downstream: bool = False,
) -> D4096RunSpec:
    hp = FAMILY_COMMON_HPARAMS[family]
    kw = dict(DEFAULT_OPT_KWARGS.get(optimizer, {}))
    if optimizer == "okls_fast":
        kw = _get_okls_fast_base_kwargs(args)
    if optimizer_kwargs is not None:
        kw.update(optimizer_kwargs)
    comp = _should_compile(run_name, short_name, optimizer, family, args.compile, no_compile_for, compile_for)
    return D4096RunSpec(
        run_name=run_name,
        short_name=short_name,
        stage=stage,
        family=family,
        optimizer=optimizer,
        model_preset=model_preset,
        micro_batch_size=int(micro_batch_size),
        grad_accum=int(args.grad_accum),
        target_wall_s=float(target_wall_s),
        lr=float(lr),
        aux_lr=aux_lr,
        beta1=float(hp["beta1"]),
        beta2=float(beta2 if beta2 is not None else hp["beta2"]),
        eps=float(hp["eps"]),
        weight_decay=float(weight_decay if weight_decay is not None else hp["weight_decay"]),
        embed_weight_decay=float(hp["embed_weight_decay"]),
        steps=100,  # overwritten by calibrate_spec_steps
        warmup_steps=5,
        eval_every=50,
        log_every=args.log_every,
        warmup_timing_steps=10,
        profile_allreduce_every=100,
        optimizer_kwargs=kw,
        compile_flag=comp,
        eval_downstream=eval_downstream,
    )


def build_stage1a_specs(
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[D4096RunSpec]:
    """Stage 1A: 6 ~608M d=4096 presets on Muon at bs=64 (120 s iso-time)."""
    budget = args.wall_budget_s if args.wall_budget_s is not None else STAGE1_WALL_BUDGET_S
    specs: list[D4096RunSpec] = []
    for meta in D4096_ARCH_PRESETS:
        tag = meta["tag"]
        preset = meta["preset"]
        specs.append(
            _make_spec(
                run_name=f"arch_{tag}_{preset}_muon_bs64",
                short_name=f"arch_{tag}_muon",
                stage="1a",
                family="muon",
                optimizer="muon",
                model_preset=preset,
                micro_batch_size=64,
                target_wall_s=budget,
                lr=3.0e-3,
                aux_lr=8e-4,
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )
    return specs


def build_stage1b_specs(
    top2_presets: list[str],
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[D4096RunSpec]:
    """Stage 1B: Top-2 presets from Stage 1A cross-checked on upgraded `okls_fast` at bs=64."""
    budget = args.wall_budget_s if args.wall_budget_s is not None else STAGE1_WALL_BUDGET_S
    specs: list[D4096RunSpec] = []
    for preset in top2_presets[:2]:
        tag = PRESET_BY_NAME.get(preset, {}).get("tag", preset)
        specs.append(
            _make_spec(
                run_name=f"arch_{tag}_{preset}_okls_fast_bs64",
                short_name=f"arch_{tag}_okls_fast",
                stage="1b",
                family="okls",
                optimizer="okls_fast",
                model_preset=preset,
                micro_batch_size=64,
                target_wall_s=budget,
                lr=1.5e-2,
                aux_lr=8e-4,
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )
    return specs


def build_stage1c_specs(
    winner_preset: str,
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[D4096RunSpec]:
    """Stage 1C: Batch-size bake-off (`bs=32 [262K]` vs `bs=64 [524K]`) on Winner #1."""
    budget = args.wall_budget_s if args.wall_budget_s is not None else STAGE1_WALL_BUDGET_S
    tag = PRESET_BY_NAME.get(winner_preset, {}).get("tag", winner_preset)
    return [
        _make_spec(
            run_name=f"arch_{tag}_{winner_preset}_muon_bs32",
            short_name=f"arch_{tag}_muon_bs32",
            stage="1c",
            family="muon",
            optimizer="muon",
            model_preset=winner_preset,
            micro_batch_size=32,
            target_wall_s=budget,
            lr=2.1e-3,
            aux_lr=6e-4,
            args=args,
            no_compile_for=no_compile_for,
            compile_for=compile_for,
        ),
        _make_spec(
            run_name=f"arch_{tag}_{winner_preset}_okls_fast_bs32",
            short_name=f"arch_{tag}_okls_fast_bs32",
            stage="1c",
            family="okls",
            optimizer="okls_fast",
            model_preset=winner_preset,
            micro_batch_size=32,
            target_wall_s=budget,
            lr=1.05e-2,
            aux_lr=6e-4,
            args=args,
            no_compile_for=no_compile_for,
            compile_for=compile_for,
        ),
    ]


def build_stage2a_family_specs(
    family: str,
    lrs: list[float],
    aux_lr_locked: float | None,
    winner_preset: str,
    micro_bs: int,
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
    stage_tag: str = "2a",
) -> list[D4096RunSpec]:
    budget = args.wall_budget_s if args.wall_budget_s is not None else STAGE2_WALL_BUDGET_S
    opt_name = TUNE_OPT_BY_FAMILY[family]
    aux_lr = None if family == "adamw" else aux_lr_locked
    specs: list[D4096RunSpec] = []
    for lr in lrs:
        lr_tag = format_lr_tag(lr)
        specs.append(
            _make_spec(
                run_name=f"tune_{opt_name}_lr{lr_tag}",
                short_name=opt_name,
                stage=stage_tag,
                family=family,
                optimizer=opt_name,
                model_preset=winner_preset,
                micro_batch_size=micro_bs,
                target_wall_s=budget,
                lr=float(lr),
                aux_lr=aux_lr,
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )
    return specs


def build_stage2b_specs(
    winner_preset: str,
    micro_bs: int,
    tune_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[D4096RunSpec]:
    """Stage 2B: Targeted secondary knob tuning & okls_cans parity checks."""
    budget = args.wall_budget_s if args.wall_budget_s is not None else STAGE2_WALL_BUDGET_S

    def _fam_lr(fam: str) -> float:
        if fam in lr_overrides:
            return float(lr_overrides[fam])
        by_fam = tune_summary.get("best_lr_by_family", {})
        if fam in by_fam and by_fam[fam] is not None:
            return float(by_fam[fam])
        return float(DEFAULT_FAMILY_LRS[fam])

    eta_adamw = _fam_lr("adamw")
    eta_muon = _fam_lr("muon")
    eta_okls = _fam_lr("okls")
    aux_lr_locked = (
        float(args.aux_lr)
        if args.aux_lr is not None
        else float(tune_summary.get("aux_lr_locked") or tune_summary.get("adamw_best_lr") or eta_adamw)
    )
    okls_base = _get_okls_fast_base_kwargs(args)

    defs: list[dict[str, Any]] = [
        # AdamW secondary knobs (decoupled aux_lr for factorized d_emb=1536 + lighter WD)
        {
            "run_name": "tune_adamw_aux1p2e-3",
            "short_name": "adamw",
            "family": "adamw",
            "optimizer": "adamw",
            "lr": eta_adamw,
            "aux_lr": 1.2e-3,
            "optimizer_kwargs": {},
        },
        {
            "run_name": "tune_adamw_wd0p05",
            "short_name": "adamw",
            "family": "adamw",
            "optimizer": "adamw",
            "lr": eta_adamw,
            "aux_lr": None,
            "weight_decay": 0.05,
            "optimizer_kwargs": {},
        },
        # Muon secondary knobs (Polar Express minimax NS + lighter WD)
        {
            "run_name": "tune_muon_polar_express",
            "short_name": "muon",
            "family": "muon",
            "optimizer": "muon",
            "lr": eta_muon,
            "aux_lr": aux_lr_locked,
            "optimizer_kwargs": {**DEFAULT_OPT_KWARGS["muon"], "ns_mode": "polar_express"},
        },
        {
            "run_name": "tune_muon_wd0p05",
            "short_name": "muon",
            "family": "muon",
            "optimizer": "muon",
            "lr": eta_muon,
            "aux_lr": aux_lr_locked,
            "weight_decay": 0.05,
            "optimizer_kwargs": dict(DEFAULT_OPT_KWARGS["muon"]),
        },
        # OKLS Fast secondary knobs (k=16 higher-rank sketch + lighter AdamC WD=0.01)
        {
            "run_name": "tune_okls_fast_k16",
            "short_name": "okls_fast",
            "family": "okls",
            "optimizer": "okls_fast",
            "lr": eta_okls,
            "aux_lr": aux_lr_locked,
            "optimizer_kwargs": {**okls_base, "sketch_rank": 16},
        },
        {
            "run_name": "tune_okls_fast_wd0p01",
            "short_name": "okls_fast",
            "family": "okls",
            "optimizer": "okls_fast",
            "lr": eta_okls,
            "aux_lr": aux_lr_locked,
            "weight_decay": 0.01,
            "optimizer_kwargs": dict(okls_base),
        },
        # OKLS CANS exact LR parity (1.0x and 0.7x)
        {
            "run_name": "tune_okls_cans_lr1p0x",
            "short_name": "okls_cans",
            "family": "okls",
            "optimizer": "okls_cans",
            "lr": eta_okls,
            "aux_lr": aux_lr_locked,
            "optimizer_kwargs": {"update_freq": 1},
        },
        {
            "run_name": "tune_okls_cans_lr0p7x",
            "short_name": "okls_cans",
            "family": "okls",
            "optimizer": "okls_cans",
            "lr": float(f"{0.7 * eta_okls:.4g}"),
            "aux_lr": aux_lr_locked,
            "optimizer_kwargs": {"update_freq": 1},
        },
    ]

    specs: list[D4096RunSpec] = []
    for d in defs:
        specs.append(
            _make_spec(
                run_name=d["run_name"],
                short_name=d["short_name"],
                stage="2b",
                family=d["family"],
                optimizer=d["optimizer"],
                model_preset=winner_preset,
                micro_batch_size=micro_bs,
                target_wall_s=budget,
                lr=float(d["lr"]),
                aux_lr=d.get("aux_lr"),
                weight_decay=d.get("weight_decay"),
                optimizer_kwargs=d.get("optimizer_kwargs"),
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )
    return specs


def resolve_full_hparams(
    short_name: str,
    family: str,
    optimizer: str,
    tune_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    args: argparse.Namespace,
) -> dict[str, Any]:
    hp = dict(FAMILY_COMMON_HPARAMS[family])
    opt_kwargs = (
        _get_okls_fast_base_kwargs(args)
        if optimizer == "okls_fast"
        else dict(DEFAULT_OPT_KWARGS.get(optimizer, {}))
    )
    by_hp = tune_summary.get("best_hparams_by_run", {})
    matched = by_hp.get(short_name) or by_hp.get(optimizer)

    if isinstance(matched, dict):
        if matched.get("weight_decay") is not None:
            hp["weight_decay"] = float(matched["weight_decay"])
        if matched.get("beta2") is not None:
            hp["beta2"] = float(matched["beta2"])
        if isinstance(matched.get("optimizer_kwargs"), dict):
            for k, v in matched["optimizer_kwargs"].items():
                if k == "update_freq" and optimizer == "okls_cans":
                    continue
                opt_kwargs[k] = v

    lr: float | None = None
    for key in (short_name, optimizer, family):
        if key in lr_overrides:
            lr = float(lr_overrides[key])
            break
    if lr is None and isinstance(matched, dict) and matched.get("lr") is not None:
        lr = float(matched["lr"])
    if lr is None:
        by_fam = tune_summary.get("best_lr_by_family", {})
        if family in by_fam and by_fam[family] is not None:
            lr = float(by_fam[family])
    if lr is None:
        lr = float(DEFAULT_FAMILY_LRS[family])

    aux_lr_locked = (
        float(args.aux_lr)
        if args.aux_lr is not None
        else float(
            tune_summary.get("aux_lr_locked")
            or tune_summary.get("adamw_best_lr")
            or lr_overrides.get("adamw")
            or DEFAULT_FAMILY_LRS["adamw"]
        )
    )
    if family == "adamw":
        aux_lr = (
            float(matched["aux_lr"])
            if (isinstance(matched, dict) and matched.get("aux_lr") is not None)
            else None
        )
    else:
        aux_lr = aux_lr_locked

    return {
        "lr": lr,
        "aux_lr": aux_lr,
        "weight_decay": hp["weight_decay"],
        "beta2": hp["beta2"],
        "optimizer_kwargs": opt_kwargs,
    }


def build_stage3_full_specs(
    winner_preset: str,
    runner_up_preset: str,
    micro_bs: int,
    tune_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[D4096RunSpec]:
    """Stage 3: 6 core 521.8s showdown runs on Winner #1 + 2 runs on Runner-Up #2."""
    budget = args.wall_budget_s if args.wall_budget_s is not None else LEADER_WALL_BUDGET_S
    eval_ds = True if args.eval_downstream is None else bool(args.eval_downstream)

    specs: list[D4096RunSpec] = []
    # Core 6-way showdown on Winner #1
    for tpl in SHOWDOWN_CORE_TEMPLATES:
        short = tpl["short_name"]
        fam = tpl["family"]
        opt = tpl["optimizer"]
        res = resolve_full_hparams(short, fam, opt, tune_summary, lr_overrides, args)
        specs.append(
            _make_spec(
                run_name=f"d4096_full_{short}",
                short_name=short,
                stage="core",
                family=fam,
                optimizer=opt,
                model_preset=winner_preset,
                micro_batch_size=micro_bs,
                target_wall_s=budget,
                lr=res["lr"],
                aux_lr=res["aux_lr"],
                weight_decay=res["weight_decay"],
                beta2=res["beta2"],
                optimizer_kwargs=res["optimizer_kwargs"],
                eval_downstream=eval_ds,
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )

    # Top-2 optimizers on Runner-Up Arch #2 (default okls_fast + muon, or top-2 from Stage 2)
    alt_opts = _pick_top2_alt_optimizers(tune_summary)
    for opt in alt_opts:
        fam = "okls" if opt.startswith("okls") else ("muon" if opt == "muon" else opt.split("_")[0])
        res = resolve_full_hparams(opt, fam, opt, tune_summary, lr_overrides, args)
        specs.append(
            _make_spec(
                run_name=f"d4096_alt_{opt}",
                short_name=f"alt_{opt}",
                stage="alt",
                family=fam,
                optimizer=opt,
                model_preset=runner_up_preset,
                micro_batch_size=micro_bs,
                target_wall_s=budget,
                lr=res["lr"],
                aux_lr=res["aux_lr"],
                weight_decay=res["weight_decay"],
                beta2=res["beta2"],
                optimizer_kwargs=res["optimizer_kwargs"],
                eval_downstream=eval_ds,
                args=args,
                no_compile_for=no_compile_for,
                compile_for=compile_for,
            )
        )
    return specs


def _pick_top2_alt_optimizers(tune_summary: dict[str, Any]) -> list[str]:
    by_val = tune_summary.get("best_val_loss_by_run", {})
    candidates = [
        (float(v), k)
        for k, v in by_val.items()
        if k in ("okls_fast", "okls_cans", "muon", "shampoo_fast", "adamw")
        and v is not None
        and math.isfinite(float(v))
    ]
    if len(candidates) >= 2:
        candidates.sort(key=lambda x: x[0])
        return [candidates[0][1], candidates[1][1]]
    return ["okls_fast", "muon"]


# =============================================================================
# CLI & Orchestration Driver
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Orchestrate 8-GPU B300 d=4096 iso-param (608M) & iso-time (521.8s) study"
    )
    p.add_argument("--phase", type=str, required=True, choices=["arch", "tune", "full"])
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--torchrun-bin", type=Path, default=DEFAULT_TORCHRUN)

    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--omp-threads", type=int, default=8)
    p.add_argument("--arch", type=str, default=None, help="Override Winner #1 model preset")
    p.add_argument("--runner-up-arch", type=str, default=None, help="Override Runner-Up #2 preset")
    p.add_argument("--micro-batch-size", type=int, default=None, help="Override Stage-1 winning micro-batch")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--aux-lr", type=float, default=None)
    p.add_argument("--val-tokens", type=int, default=10_485_760)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])

    # Locked model hygiene & EMA defaults (per #124/#125/#128/#130)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lm-head-zero-init", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ema-decays", type=str, default="0.985,0.99,0.995")
    p.add_argument(
        "--ema-warmup-mode",
        type=str,
        default="short",
        choices=["legacy", "short", "fast", "bias_corrected"],
    )
    p.add_argument("--eval-downstream", action=argparse.BooleanOptionalAction, default=None)

    # Calibration & schedule controls
    p.add_argument("--wall-budget-s", type=float, default=None, help="Override target wall-clock seconds")
    p.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--calib-steps", type=int, default=CALIB_PROBE_STEPS)
    p.add_argument("--steps", type=int, default=None, help="Bypass calibration with fixed steps")
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=10)

    # Optimizer & execution controls
    p.add_argument("--okls-fast-kwargs", type=str, default="{}", help="JSON override for okls_fast kwargs")
    p.add_argument("--lr-override", type=str, default="{}", help="JSON LR overrides by run/opt/family")
    p.add_argument("--shard-optimizer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-compile-for", type=str, default="")
    p.add_argument("--compile-for", type=str, default="")
    p.add_argument("--only", type=str, default="")
    p.add_argument("--extend-boundary", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=None)
    return p


def _resolve_preset_arg(val: str | None, fallback: str) -> str:
    if not val:
        return fallback
    low = val.strip().lower()
    if low in PRESET_BY_TAG:
        return PRESET_BY_TAG[low]["preset"]
    return val.strip()


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    no_compile_for = {t.strip().lower() for t in args.no_compile_for.split(",") if t.strip()}
    compile_for = {t.strip().lower() for t in args.compile_for.split(",") if t.strip()}
    lr_overrides = {k.lower(): float(v) for k, v in json.loads(args.lr_override).items()}
    continue_on_error = (
        args.continue_on_error
        if args.continue_on_error is not None
        else (args.phase in ("arch", "tune"))
    )

    arch_sum_path = args.output_dir / "arch_summary.json"
    tune_sum_path = args.output_dir / "tune_summary.json"
    calib_cache_path = args.output_dir / "calibration_cache.json"

    arch_summary = load_json_dict(arch_sum_path)
    tune_summary = load_json_dict(tune_sum_path)
    calib_cache: dict[str, dict[str, float]] = load_json_dict(calib_cache_path)

    # -------------------------------------------------------------------------
    # STAGE 1: Architecture + Batch-Size Bake-Off (120.0 s iso-time)
    # -------------------------------------------------------------------------
    if args.phase == "arch":
        prior_records = list(arch_summary.get("runs", []))
        all_new: list[dict[str, Any]] = []
        matched_any = False
        succeeded = 0
        attempted = 0

        # 1A: 6 presets on muon (bs=64)
        specs_1a = filter_specs(build_stage1a_specs(args, no_compile_for, compile_for), args.only, allow_empty=True)
        for sp in specs_1a:
            matched_any = True
            attempted += 1
            cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
            rec = execute_run(cal_sp, args)
            all_new.append(rec)
            if rec["returncode"] == 0:
                succeeded += 1
            elif not continue_on_error:
                return rec["returncode"]

        # Select Top-2 presets from 1A (or defaults during dry-run)
        merged_1a = merge_run_records(prior_records, all_new)
        interim_1a = select_arch_winners(merged_1a)
        top2 = [interim_1a["winner_arch"], interim_1a["runner_up_arch"]]

        # 1B: Top-2 presets cross-checked on upgraded okls_fast (bs=64)
        specs_1b = filter_specs(
            build_stage1b_specs(top2, args, no_compile_for, compile_for), args.only, allow_empty=True
        )
        for sp in specs_1b:
            matched_any = True
            attempted += 1
            cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
            rec = execute_run(cal_sp, args)
            all_new.append(rec)
            if rec["returncode"] == 0:
                succeeded += 1
            elif not continue_on_error:
                return rec["returncode"]

        merged_1ab = merge_run_records(prior_records, all_new)
        interim_1ab = select_arch_winners(merged_1ab)
        winner_1ab = _resolve_preset_arg(args.arch, interim_1ab["winner_arch"])

        # 1C: Batch-size bake-off (bs=32 vs bs=64) on Winner #1
        specs_1c = filter_specs(
            build_stage1c_specs(winner_1ab, args, no_compile_for, compile_for), args.only, allow_empty=True
        )
        for sp in specs_1c:
            matched_any = True
            attempted += 1
            cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
            rec = execute_run(cal_sp, args)
            all_new.append(rec)
            if rec["returncode"] == 0:
                succeeded += 1
            elif not continue_on_error:
                return rec["returncode"]

        if not matched_any:
            raise ValueError(f"--only={args.only!r} matched no Stage-1 arch runs.")

        if not args.dry_run:
            merged = merge_run_records(prior_records, all_new)
            winners = select_arch_winners(merged)
            save_json_dict(arch_sum_path, winners)
            print(
                f"\n[arch-summary] Saved -> {arch_sum_path}\n"
                f"  winner_arch={winners['winner_arch']}, runner_up_arch={winners['runner_up_arch']}, "
                f"winning_micro_batch_size={winners['winning_micro_batch_size']}",
                flush=True,
            )
            if attempted > 0 and succeeded == 0:
                return 1
        return 0

    # -------------------------------------------------------------------------
    # STAGE 2: Disciplined 2-Pass Hyperparameter Tuning (75.0 s iso-time)
    # -------------------------------------------------------------------------
    if args.phase == "tune":
        winner_preset = _resolve_preset_arg(args.arch, arch_summary.get("winner_arch", DEFAULT_WINNER_ARCH))
        micro_bs = int(
            args.micro_batch_size
            if args.micro_batch_size is not None
            else arch_summary.get("winning_micro_batch_size", 64)
        )
        prior_records = list(tune_summary.get("runs", []))
        all_new = []
        matched_any = False
        attempted = 0
        succeeded = 0

        aux_lr_locked = (
            float(args.aux_lr)
            if args.aux_lr is not None
            else float(
                tune_summary.get("aux_lr_locked")
                or tune_summary.get("adamw_best_lr")
                or lr_overrides.get("adamw")
                or DEFAULT_FAMILY_LRS["adamw"]
            )
        )

        # 2A: 4-point LR sweeps across all 5 families (AdamW first -> locks aux_lr)
        for family in TUNE_FAMILY_ORDER:
            grid = TUNE_LR_GRIDS[family]
            fam_specs = build_stage2a_family_specs(
                family, grid, aux_lr_locked, winner_preset, micro_bs, args, no_compile_for, compile_for
            )
            fam_specs = filter_specs(fam_specs, args.only, allow_empty=True)
            if not fam_specs:
                continue
            matched_any = True
            fam_recs: list[dict[str, Any]] = []
            for sp in fam_specs:
                attempted += 1
                cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
                rec = execute_run(cal_sp, args)
                fam_recs.append(rec)
                all_new.append(rec)
                if rec["returncode"] == 0:
                    succeeded += 1
                elif not continue_on_error:
                    return rec["returncode"]

            if args.extend_boundary and not args.dry_run:
                ext_lr = check_boundary_extension(grid, fam_recs)
                if ext_lr is not None:
                    ext_specs = build_stage2a_family_specs(
                        family,
                        [ext_lr],
                        aux_lr_locked,
                        winner_preset,
                        micro_bs,
                        args,
                        no_compile_for,
                        compile_for,
                        stage_tag="2a_boundary",
                    )
                    for sp in ext_specs:
                        attempted += 1
                        cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
                        rec = execute_run(cal_sp, args)
                        fam_recs.append(rec)
                        all_new.append(rec)
                        if rec["returncode"] == 0:
                            succeeded += 1
                        elif not continue_on_error:
                            return rec["returncode"]

            if family == "adamw" and not args.dry_run:
                cur = select_tune_winners(merge_run_records(prior_records, all_new))
                if cur.get("adamw_best_lr") is not None and args.aux_lr is None:
                    aux_lr_locked = float(cur["adamw_best_lr"])
                    print(f"[tune] Locked aux_lr = adamw_best_lr = {aux_lr_locked:g}", flush=True)

        # 2B: Targeted secondary knobs + okls_cans parity
        interim_tune = select_tune_winners(merge_run_records(prior_records, all_new)) if not args.dry_run else tune_summary
        specs_2b = filter_specs(
            build_stage2b_specs(winner_preset, micro_bs, interim_tune, lr_overrides, args, no_compile_for, compile_for),
            args.only,
            allow_empty=True,
        )
        for sp in specs_2b:
            matched_any = True
            attempted += 1
            cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
            rec = execute_run(cal_sp, args)
            all_new.append(rec)
            if rec["returncode"] == 0:
                succeeded += 1
            elif not continue_on_error:
                return rec["returncode"]

        if not matched_any:
            raise ValueError(f"--only={args.only!r} matched no Stage-2 tune runs.")

        if not args.dry_run:
            merged = merge_run_records(prior_records, all_new)
            winners = select_tune_winners(merged)
            winners["winner_arch"] = winner_preset
            winners["micro_batch_size"] = micro_bs
            save_json_dict(tune_sum_path, winners)
            print(f"\n[tune-summary] Saved -> {tune_sum_path}", flush=True)
            print(json.dumps(winners["best_lr_by_run"], indent=2), flush=True)
            if attempted > 0 and succeeded == 0:
                return 1
        return 0

    # -------------------------------------------------------------------------
    # STAGE 3: Exact Calibrated 521.8 s Iso-Time Full Showdown
    # -------------------------------------------------------------------------
    winner_preset = _resolve_preset_arg(args.arch, arch_summary.get("winner_arch", DEFAULT_WINNER_ARCH))
    runner_up_preset = _resolve_preset_arg(
        args.runner_up_arch, arch_summary.get("runner_up_arch", DEFAULT_RUNNER_UP_ARCH)
    )
    micro_bs = int(
        args.micro_batch_size
        if args.micro_batch_size is not None
        else arch_summary.get("winning_micro_batch_size", 64)
    )

    full_specs = build_stage3_full_specs(
        winner_preset,
        runner_up_preset,
        micro_bs,
        tune_summary,
        lr_overrides,
        args,
        no_compile_for,
        compile_for,
    )
    full_specs = filter_specs(full_specs, args.only)
    failed = 0
    for sp in full_specs:
        cal_sp = calibrate_spec_steps(sp, args, calib_cache, calib_cache_path)
        rec = execute_run(cal_sp, args)
        if rec["returncode"] != 0:
            failed += 1
            if not continue_on_error:
                return rec["returncode"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
