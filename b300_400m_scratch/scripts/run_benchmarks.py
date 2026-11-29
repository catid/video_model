#!/usr/bin/env python3
"""8-GPU benchmark orchestrator for the 5-way / 9-config LLM optimizer study.

Optimizer families (docs/task_improvements.md Sections 4 & 5):
  1. AdamW   (`adamw`)
  2. Muon    (`muon`)
  3. Shampoo (`shampoo_eigh`, `shampoo_fast`)
  4. OKLS    (`okls_eigh`, `okls_cans`, `okls_fast`)
  5. K-FAC   (`kfac_eigh`, `kfac_fast`)

Phases:
  - sweep:      Stage 1 (300-step 5-pt LR sweep, AdamW first to lock `aux_lr = adamw_best_lr`,
                with automatic endpoint boundary extension; merges into `results/sweep_summary.json`).
  - refine:     Stage 2 (300-step secondary knob tuning + `eigh`/`cans` parity checks; merges into
                `results/sweep_summary.json` updating `best_hparams_by_run`).
  - profile_t1: 60-step zero-staleness `update_freq=1` exact `eigh` profiles for Shampoo/OKLS/K-FAC.
  - full:       2,000-step (1.05B-token) 9-config full 8-GPU campaign with QK-Norm, untied zero-init
                `lm_head`, dual weight EMA (`0.99,0.995`), and final downstream evals.
  - ablations:  Ablation 2 (staleness `T in {1,10,50}` vs fast, 400 steps) & Ablation 3
                (`(q, k, q_ref)` Pareto knee, 250 steps).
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
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "finewebedu10B"

# Stage-1 5-point log-spaced LR grids aligned with docs/task_improvements.md Section 4.2
SWEEP_FAMILY_ORDER = ("adamw", "muon", "shampoo", "okls", "kfac")

SWEEP_LR_GRIDS: dict[str, list[float]] = {
    "adamw": [6e-4, 1.0e-3, 1.5e-3, 2.5e-3, 4.0e-3],
    "muon": [6e-4, 1.2e-3, 2.5e-3, 5.0e-3, 1.0e-2],
    "shampoo": [4e-4, 8e-4, 1.5e-3, 2.5e-3, 4.0e-3],
    "okls": [1.5e-2, 3.0e-2, 6.0e-2, 9.4e-2, 1.5e-1],
    "kfac": [1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1],
}

SWEEP_OPTIMIZER_BY_FAMILY: dict[str, tuple[str, dict[str, Any]]] = {
    "adamw": ("adamw", {}),
    "muon": ("muon", {"momentum": 0.95, "nesterov": True, "ns_steps": 5, "scale_mode": "moonlight"}),
    "shampoo": ("shampoo_fast", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25}),
    "okls": ("okls_fast", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25}),
    "kfac": (
        "kfac_fast",
        {
            "subblock_size": 256,
            "sketch_rank": 4,
            "refresh_freq": 25,
            "damping_mode": "relative",
            "rel_damping": 0.05,
            "kl_clip": 1e-2,
            "kl_clip_schedule": "cosine",
        },
    ),
}

DEFAULT_FAMILY_LRS: dict[str, float] = {
    "adamw": 1.0e-3,
    "muon": 2.5e-3,
    "shampoo": 1.5e-3,
    "okls": 6.0e-2,
    "kfac": 1.0e-2,
}

FAMILY_COMMON_HPARAMS: dict[str, dict[str, Any]] = {
    "adamw": {
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "embed_weight_decay": 0.0,
    },
    "muon": {
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "embed_weight_decay": 0.0,
    },
    "shampoo": {
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-6,
        "weight_decay": 0.1,
        "embed_weight_decay": 0.0,
    },
    "okls": {
        "beta1": 0.9684,
        "beta2": 0.9482,
        "eps": 1e-9,
        "weight_decay": 0.0303,
        "embed_weight_decay": 0.0,
    },
    "kfac": {
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.01,
        "embed_weight_decay": 0.0,
    },
}

FULL_SUITE_TEMPLATES: list[dict[str, Any]] = [
    {
        "short_name": "adamw",
        "family": "adamw",
        "variant": "baseline",
        "optimizer": "adamw",
        "optimizer_kwargs": {},
    },
    {
        "short_name": "muon",
        "family": "muon",
        "variant": "baseline",
        "optimizer": "muon",
        "optimizer_kwargs": {
            "momentum": 0.95,
            "nesterov": True,
            "ns_steps": 5,
            "scale_mode": "moonlight",
        },
    },
    {
        "short_name": "shampoo_eigh",
        "family": "shampoo",
        "variant": "eigh_t10",
        "optimizer": "shampoo_eigh",
        "optimizer_kwargs": {"update_freq": 10},
    },
    {
        "short_name": "shampoo_fast",
        "family": "shampoo",
        "variant": "it_cancels",
        "optimizer": "shampoo_fast",
        "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25},
    },
    {
        "short_name": "okls_eigh",
        "family": "okls",
        "variant": "eigh_t10",
        "optimizer": "okls_eigh",
        "optimizer_kwargs": {"update_freq": 10},
    },
    {
        "short_name": "okls_cans",
        "family": "okls",
        "variant": "cans_t1",
        "optimizer": "okls_cans",
        "optimizer_kwargs": {"update_freq": 1},
    },
    {
        "short_name": "okls_fast",
        "family": "okls",
        "variant": "it_cancels",
        "optimizer": "okls_fast",
        "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25},
    },
    {
        "short_name": "kfac_eigh",
        "family": "kfac",
        "variant": "eigh_t10",
        "optimizer": "kfac_eigh",
        "optimizer_kwargs": {
            "update_freq": 10,
            "damping_mode": "relative",
            "rel_damping": 0.05,
            "kl_clip": 1e-2,
            "kl_clip_schedule": "cosine",
        },
    },
    {
        "short_name": "kfac_fast",
        "family": "kfac",
        "variant": "it_cancels",
        "optimizer": "kfac_fast",
        "optimizer_kwargs": {
            "subblock_size": 256,
            "sketch_rank": 4,
            "refresh_freq": 25,
            "damping_mode": "relative",
            "rel_damping": 0.05,
            "kl_clip": 1e-2,
            "kl_clip_schedule": "cosine",
        },
    },
]

PROFILE_T1_TEMPLATES: list[dict[str, Any]] = [
    {
        "short_name": "shampoo_eigh_t1",
        "family": "shampoo",
        "variant": "eigh_t1",
        "optimizer": "shampoo_eigh",
        "optimizer_kwargs": {"update_freq": 1},
    },
    {
        "short_name": "okls_eigh_t1",
        "family": "okls",
        "variant": "eigh_t1",
        "optimizer": "okls_eigh",
        "optimizer_kwargs": {"update_freq": 1},
    },
    {
        "short_name": "kfac_eigh_t1",
        "family": "kfac",
        "variant": "eigh_t1",
        "optimizer": "kfac_eigh",
        "optimizer_kwargs": {
            "update_freq": 1,
            "damping_mode": "relative",
            "rel_damping": 0.05,
            "kl_clip": 1e-2,
            "kl_clip_schedule": "cosine",
        },
    },
]


@dataclass
class RunSpec:
    run_name: str
    short_name: str
    family: str
    variant: str
    optimizer: str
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
    compile_flag: bool = False
    skip_init_eval: bool = False
    eval_downstream: bool = False
    ablation_group: str | None = None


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


def load_sweep_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[warn] Could not load sweep summary {path}: {exc}", file=sys.stderr)
        return {}


def resolve_adamw_aux_lr(
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    explicit_aux_lr: float | None = None,
) -> float:
    if explicit_aux_lr is not None:
        return float(explicit_aux_lr)
    if "adamw" in lr_overrides:
        return float(lr_overrides["adamw"])
    if sweep_summary.get("adamw_best_lr") is not None:
        return float(sweep_summary["adamw_best_lr"])
    by_fam = sweep_summary.get("best_lr_by_family", {})
    if by_fam.get("adamw") is not None:
        return float(by_fam["adamw"])
    return float(DEFAULT_FAMILY_LRS["adamw"])


def resolve_hparams(
    short_name: str,
    family: str,
    optimizer: str,
    base_kwargs: dict[str, Any],
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    aux_lr_locked: float,
) -> dict[str, Any]:
    """Resolve LR, weight_decay, beta2, and optimizer_kwargs from overrides > Stage 2 > Stage 1 > defaults."""
    hp = dict(FAMILY_COMMON_HPARAMS[family])
    opt_kwargs = dict(base_kwargs)
    by_hp = sweep_summary.get("best_hparams_by_run", {})
    matched_hp = by_hp.get(short_name) or by_hp.get(optimizer)

    # Secondary hparams from Stage-2 refine winners (if present)
    if isinstance(matched_hp, dict):
        if matched_hp.get("weight_decay") is not None:
            hp["weight_decay"] = float(matched_hp["weight_decay"])
        if matched_hp.get("beta2") is not None:
            hp["beta2"] = float(matched_hp["beta2"])
        if isinstance(matched_hp.get("optimizer_kwargs"), dict):
            # Merge tuned secondary knobs without clobbering update_freq on eigh/cans/t1
            for k, v in matched_hp["optimizer_kwargs"].items():
                if k == "update_freq" and "update_freq" in base_kwargs:
                    continue
                opt_kwargs[k] = v

    # LR precedence: CLI override > best_hparams_by_run > best_lr_by_run > best_lr_by_family > default
    lr: float | None = None
    for key in (short_name, optimizer, family):
        if key in lr_overrides:
            lr = float(lr_overrides[key])
            break
    if lr is None and isinstance(matched_hp, dict) and matched_hp.get("lr") is not None:
        lr = float(matched_hp["lr"])
    if lr is None:
        by_run = sweep_summary.get("best_lr_by_run", {})
        for key in (short_name, optimizer):
            if key in by_run and by_run[key] is not None:
                lr = float(by_run[key])
                break
    if lr is None:
        by_fam = sweep_summary.get("best_lr_by_family", {})
        if family in by_fam and by_fam[family] is not None:
            lr = float(by_fam[family])
    if lr is None:
        lr = float(DEFAULT_FAMILY_LRS[family])

    aux_lr = None if family == "adamw" else aux_lr_locked
    return {
        "lr": lr,
        "aux_lr": aux_lr,
        "beta1": hp["beta1"],
        "beta2": hp["beta2"],
        "eps": hp["eps"],
        "weight_decay": hp["weight_decay"],
        "embed_weight_decay": hp["embed_weight_decay"],
        "optimizer_kwargs": opt_kwargs,
    }


def build_family_sweep_specs(
    family: str,
    lrs: list[float],
    aux_lr_locked: float | None,
    args: argparse.Namespace,
    no_compile_for: set[str],
    compile_for: set[str],
    variant_tag: str = "sweep",
) -> list[RunSpec]:
    steps = args.steps if args.steps is not None else 300
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.10 * steps)))
    eval_every = args.eval_every if args.eval_every is not None else min(100, steps)

    opt_name, opt_kwargs = SWEEP_OPTIMIZER_BY_FAMILY[family]
    hp = FAMILY_COMMON_HPARAMS[family]
    aux_lr = None if family == "adamw" else aux_lr_locked

    specs: list[RunSpec] = []
    for lr in lrs:
        tag = format_lr_tag(lr)
        run_name = f"sweep_{opt_name}_lr{tag}"
        specs.append(
            RunSpec(
                run_name=run_name,
                short_name=opt_name,
                family=family,
                variant=variant_tag,
                optimizer=opt_name,
                lr=float(lr),
                aux_lr=aux_lr,
                beta1=hp["beta1"],
                beta2=hp["beta2"],
                eps=hp["eps"],
                weight_decay=hp["weight_decay"],
                embed_weight_decay=hp["embed_weight_decay"],
                steps=steps,
                warmup_steps=warmup,
                eval_every=eval_every,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, steps // 5)),
                profile_allreduce_every=max(100, steps),
                optimizer_kwargs=dict(opt_kwargs),
                compile_flag=_should_compile(
                    run_name, opt_name, opt_name, family, args.compile, no_compile_for, compile_for
                ),
                eval_downstream=bool(args.eval_downstream) if args.eval_downstream is not None else False,
            )
        )
    return specs


def build_refine_specs(
    args: argparse.Namespace,
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[RunSpec]:
    """Stage-2 targeted secondary knob tuning & exact-variant parity checks (Section 4.2)."""
    steps = args.steps if args.steps is not None else 300
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.10 * steps)))
    eval_every = args.eval_every if args.eval_every is not None else min(100, steps)
    aux_lr_locked = resolve_adamw_aux_lr(sweep_summary, lr_overrides, args.aux_lr)

    def _fam_lr(fam: str) -> float:
        if fam in lr_overrides:
            return float(lr_overrides[fam])
        by_fam = sweep_summary.get("best_lr_by_family", {})
        if fam in by_fam and by_fam[fam] is not None:
            return float(by_fam[fam])
        return float(DEFAULT_FAMILY_LRS[fam])

    eta_adamw = _fam_lr("adamw")
    eta_muon = _fam_lr("muon")
    eta_shampoo = _fam_lr("shampoo")
    eta_okls = _fam_lr("okls")
    eta_kfac = _fam_lr("kfac")

    kfac_base_fast = dict(SWEEP_OPTIMIZER_BY_FAMILY["kfac"][1])
    kfac_base_eigh = {
        "update_freq": 10,
        "damping_mode": "relative",
        "rel_damping": 0.05,
        "kl_clip": 1e-2,
        "kl_clip_schedule": "cosine",
    }

    refine_defs: list[dict[str, Any]] = [
        # AdamW (3 runs)
        {
            "run_name": "refine_adamw_lr8e-4",
            "short_name": "adamw",
            "family": "adamw",
            "optimizer": "adamw",
            "lr": 8e-4,
            "optimizer_kwargs": {},
        },
        {
            "run_name": "refine_adamw_wd0p05",
            "short_name": "adamw",
            "family": "adamw",
            "optimizer": "adamw",
            "lr": eta_adamw,
            "weight_decay": 0.05,
            "optimizer_kwargs": {},
        },
        {
            "run_name": "refine_adamw_b2_0p98",
            "short_name": "adamw",
            "family": "adamw",
            "optimizer": "adamw",
            "lr": eta_adamw,
            "beta2": 0.98,
            "optimizer_kwargs": {},
        },
        # Muon (2 runs)
        {
            "run_name": "refine_muon_wd0p05",
            "short_name": "muon",
            "family": "muon",
            "optimizer": "muon",
            "lr": eta_muon,
            "weight_decay": 0.05,
            "optimizer_kwargs": {
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "scale_mode": "moonlight",
            },
        },
        {
            "run_name": "refine_muon_sqrt_ratio",
            "short_name": "muon",
            "family": "muon",
            "optimizer": "muon",
            "lr": eta_muon,
            "optimizer_kwargs": {
                "momentum": 0.95,
                "nesterov": True,
                "ns_steps": 5,
                "scale_mode": "sqrt_ratio",
            },
        },
        # Shampoo (3 runs)
        {
            "run_name": "refine_shampoo_eigh_lr0p7x",
            "short_name": "shampoo_eigh",
            "family": "shampoo",
            "optimizer": "shampoo_eigh",
            "lr": float(f"{0.7 * eta_shampoo:.4g}"),
            "optimizer_kwargs": {"update_freq": 10},
        },
        {
            "run_name": "refine_shampoo_eigh_lr1p0x",
            "short_name": "shampoo_eigh",
            "family": "shampoo",
            "optimizer": "shampoo_eigh",
            "lr": eta_shampoo,
            "optimizer_kwargs": {"update_freq": 10},
        },
        {
            "run_name": "refine_shampoo_fast_wd0p05",
            "short_name": "shampoo_fast",
            "family": "shampoo",
            "optimizer": "shampoo_fast",
            "lr": eta_shampoo,
            "weight_decay": 0.05,
            "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25},
        },
        # OKLS (3 runs)
        {
            "run_name": "refine_okls_eigh_lr1p0x",
            "short_name": "okls_eigh",
            "family": "okls",
            "optimizer": "okls_eigh",
            "lr": eta_okls,
            "optimizer_kwargs": {"update_freq": 10},
        },
        {
            "run_name": "refine_okls_cans_lr1p0x",
            "short_name": "okls_cans",
            "family": "okls",
            "optimizer": "okls_cans",
            "lr": eta_okls,
            "optimizer_kwargs": {"update_freq": 1},
        },
        {
            "run_name": "refine_okls_fast_wd0p01",
            "short_name": "okls_fast",
            "family": "okls",
            "optimizer": "okls_fast",
            "lr": eta_okls,
            "weight_decay": 0.01,
            "optimizer_kwargs": {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25},
        },
        # K-FAC (5 runs)
        {
            "run_name": "refine_kfac_fast_rho0p01",
            "short_name": "kfac_fast",
            "family": "kfac",
            "optimizer": "kfac_fast",
            "lr": eta_kfac,
            "optimizer_kwargs": {**kfac_base_fast, "rel_damping": 0.01},
        },
        {
            "run_name": "refine_kfac_fast_rho0p2",
            "short_name": "kfac_fast",
            "family": "kfac",
            "optimizer": "kfac_fast",
            "lr": eta_kfac,
            "optimizer_kwargs": {**kfac_base_fast, "rel_damping": 0.2},
        },
        {
            "run_name": "refine_kfac_fast_kl0p1",
            "short_name": "kfac_fast",
            "family": "kfac",
            "optimizer": "kfac_fast",
            "lr": eta_kfac,
            "optimizer_kwargs": {**kfac_base_fast, "kl_clip": 1e-1},
        },
        {
            "run_name": "refine_kfac_fast_lr3e-3_kl0p1",
            "short_name": "kfac_fast",
            "family": "kfac",
            "optimizer": "kfac_fast",
            "lr": 3e-3,
            "optimizer_kwargs": {**kfac_base_fast, "kl_clip": 1e-1},
        },
        {
            "run_name": "refine_kfac_eigh_lr1p0x",
            "short_name": "kfac_eigh",
            "family": "kfac",
            "optimizer": "kfac_eigh",
            "lr": eta_kfac,
            "optimizer_kwargs": kfac_base_eigh,
        },
    ]

    specs: list[RunSpec] = []
    for d in refine_defs:
        fam = d["family"]
        hp = FAMILY_COMMON_HPARAMS[fam]
        specs.append(
            RunSpec(
                run_name=d["run_name"],
                short_name=d["short_name"],
                family=fam,
                variant="refine",
                optimizer=d["optimizer"],
                lr=float(d["lr"]),
                aux_lr=None if fam == "adamw" else aux_lr_locked,
                beta1=float(d.get("beta1", hp["beta1"])),
                beta2=float(d.get("beta2", hp["beta2"])),
                eps=float(d.get("eps", hp["eps"])),
                weight_decay=float(d.get("weight_decay", hp["weight_decay"])),
                embed_weight_decay=float(d.get("embed_weight_decay", hp["embed_weight_decay"])),
                steps=steps,
                warmup_steps=warmup,
                eval_every=eval_every,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, steps // 5)),
                profile_allreduce_every=max(100, steps),
                optimizer_kwargs=dict(d["optimizer_kwargs"]),
                compile_flag=_should_compile(
                    d["run_name"],
                    d["short_name"],
                    d["optimizer"],
                    fam,
                    args.compile,
                    no_compile_for,
                    compile_for,
                ),
                eval_downstream=bool(args.eval_downstream) if args.eval_downstream is not None else False,
            )
        )
    return specs


def build_profile_t1_specs(
    args: argparse.Namespace,
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[RunSpec]:
    steps = args.steps if args.steps is not None else 60
    warmup = args.warmup_steps if args.warmup_steps is not None else min(10, max(1, steps // 5))
    eval_every = args.eval_every if args.eval_every is not None else steps
    aux_lr_locked = resolve_adamw_aux_lr(sweep_summary, lr_overrides, args.aux_lr)

    specs: list[RunSpec] = []
    for tpl in PROFILE_T1_TEMPLATES:
        family = tpl["family"]
        resolved = resolve_hparams(
            tpl["short_name"],
            family,
            tpl["optimizer"],
            tpl["optimizer_kwargs"],
            sweep_summary,
            lr_overrides,
            aux_lr_locked,
        )
        run_name = f"profile_t1_{tpl['optimizer']}"
        specs.append(
            RunSpec(
                run_name=run_name,
                short_name=tpl["short_name"],
                family=family,
                variant=tpl["variant"],
                optimizer=tpl["optimizer"],
                lr=resolved["lr"],
                aux_lr=resolved["aux_lr"],
                beta1=resolved["beta1"],
                beta2=resolved["beta2"],
                eps=resolved["eps"],
                weight_decay=resolved["weight_decay"],
                embed_weight_decay=resolved["embed_weight_decay"],
                steps=steps,
                warmup_steps=warmup,
                eval_every=eval_every,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, steps // 4)),
                profile_allreduce_every=steps,
                optimizer_kwargs=resolved["optimizer_kwargs"],
                compile_flag=_should_compile(
                    run_name,
                    tpl["short_name"],
                    tpl["optimizer"],
                    family,
                    args.compile,
                    no_compile_for,
                    compile_for,
                ),
                skip_init_eval=True,
                eval_downstream=False,
            )
        )
    return specs


def build_full_specs(
    args: argparse.Namespace,
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[RunSpec]:
    steps = args.steps if args.steps is not None else 2000
    warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.05 * steps)))
    eval_every = args.eval_every if args.eval_every is not None else min(200, steps)
    aux_lr_locked = resolve_adamw_aux_lr(sweep_summary, lr_overrides, args.aux_lr)
    eval_downstream = True if args.eval_downstream is None else bool(args.eval_downstream)

    specs: list[RunSpec] = []
    for tpl in FULL_SUITE_TEMPLATES:
        family = tpl["family"]
        resolved = resolve_hparams(
            tpl["short_name"],
            family,
            tpl["optimizer"],
            tpl["optimizer_kwargs"],
            sweep_summary,
            lr_overrides,
            aux_lr_locked,
        )
        run_name = f"full_{tpl['short_name']}"
        specs.append(
            RunSpec(
                run_name=run_name,
                short_name=tpl["short_name"],
                family=family,
                variant=tpl["variant"],
                optimizer=tpl["optimizer"],
                lr=resolved["lr"],
                aux_lr=resolved["aux_lr"],
                beta1=resolved["beta1"],
                beta2=resolved["beta2"],
                eps=resolved["eps"],
                weight_decay=resolved["weight_decay"],
                embed_weight_decay=resolved["embed_weight_decay"],
                steps=steps,
                warmup_steps=warmup,
                eval_every=eval_every,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, steps // 10)),
                profile_allreduce_every=min(200, steps),
                optimizer_kwargs=resolved["optimizer_kwargs"],
                compile_flag=_should_compile(
                    run_name,
                    tpl["short_name"],
                    tpl["optimizer"],
                    family,
                    args.compile,
                    no_compile_for,
                    compile_for,
                ),
                eval_downstream=eval_downstream,
            )
        )
    return specs


def build_ablation_specs(
    args: argparse.Namespace,
    sweep_summary: dict[str, Any],
    lr_overrides: dict[str, float],
    no_compile_for: set[str],
    compile_for: set[str],
) -> list[RunSpec]:
    """Build Ablation 2 (zero-staleness Pareto) and Ablation 3 ((q, k, q_ref) Pareto knee)."""
    aux_lr_locked = resolve_adamw_aux_lr(sweep_summary, lr_overrides, args.aux_lr)
    fam = args.ablation_family.lower()
    if fam not in ("okls", "shampoo"):
        raise ValueError(f"--ablation-family must be 'okls' or 'shampoo', got {fam!r}")

    eigh_opt = f"{fam}_eigh"
    fast_opt = f"{fam}_fast"
    resolved_fast = resolve_hparams(
        fast_opt,
        fam,
        fast_opt,
        {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25},
        sweep_summary,
        lr_overrides,
        aux_lr_locked,
    )

    specs: list[RunSpec] = []

    # Ablation 2: Zero-staleness Pareto (400 steps, eval_every=50)
    stale_steps = args.steps if args.steps is not None else 400
    stale_warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.08 * stale_steps)))
    stale_eval = args.eval_every if args.eval_every is not None else min(50, stale_steps)
    for run_name, opt_name, kw in [
        (f"ablation_stale_{fam}_eigh_t1", eigh_opt, {"update_freq": 1}),
        (f"ablation_stale_{fam}_eigh_t10", eigh_opt, {"update_freq": 10}),
        (f"ablation_stale_{fam}_eigh_t50", eigh_opt, {"update_freq": 50}),
        (f"ablation_stale_{fam}_fast", fast_opt, {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25}),
    ]:
        specs.append(
            RunSpec(
                run_name=run_name,
                short_name=opt_name,
                family=fam,
                variant="ablation_staleness",
                optimizer=opt_name,
                lr=resolved_fast["lr"],
                aux_lr=resolved_fast["aux_lr"],
                beta1=resolved_fast["beta1"],
                beta2=resolved_fast["beta2"],
                eps=resolved_fast["eps"],
                weight_decay=resolved_fast["weight_decay"],
                embed_weight_decay=resolved_fast["embed_weight_decay"],
                steps=stale_steps,
                warmup_steps=stale_warmup,
                eval_every=stale_eval,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, stale_steps // 10)),
                profile_allreduce_every=stale_steps,
                optimizer_kwargs=kw,
                compile_flag=_should_compile(
                    run_name, opt_name, opt_name, fam, args.compile, no_compile_for, compile_for
                ),
                ablation_group="staleness",
            )
        )

    # Ablation 3: (q, k, q_ref) Pareto knee on fast_opt (250 steps, eval_every=50)
    par_steps = args.steps if args.steps is not None else 250
    par_warmup = args.warmup_steps if args.warmup_steps is not None else max(1, int(round(0.08 * par_steps)))
    par_eval = args.eval_every if args.eval_every is not None else min(50, par_steps)
    pareto_points = [
        ("q3_k4_r25", {"q_poles": 3, "sketch_rank": 4, "refresh_freq": 25}),
        ("q4_k4_r25", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 25}),
        ("q6_k4_r25", {"q_poles": 6, "sketch_rank": 4, "refresh_freq": 25}),
        ("q4_k1_r25", {"q_poles": 4, "sketch_rank": 1, "refresh_freq": 25}),
        ("q4_k2_r25", {"q_poles": 4, "sketch_rank": 2, "refresh_freq": 25}),
        ("q4_k8_r25", {"q_poles": 4, "sketch_rank": 8, "refresh_freq": 25}),
        ("q4_k4_r10", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 10}),
        ("q4_k4_r50", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 50}),
        ("q4_k4_r100", {"q_poles": 4, "sketch_rank": 4, "refresh_freq": 100}),
    ]
    for tag, kw in pareto_points:
        run_name = f"ablation_pareto_{fam}_{tag}"
        specs.append(
            RunSpec(
                run_name=run_name,
                short_name=fast_opt,
                family=fam,
                variant="ablation_pareto",
                optimizer=fast_opt,
                lr=resolved_fast["lr"],
                aux_lr=resolved_fast["aux_lr"],
                beta1=resolved_fast["beta1"],
                beta2=resolved_fast["beta2"],
                eps=resolved_fast["eps"],
                weight_decay=resolved_fast["weight_decay"],
                embed_weight_decay=resolved_fast["embed_weight_decay"],
                steps=par_steps,
                warmup_steps=par_warmup,
                eval_every=par_eval,
                log_every=args.log_every,
                warmup_timing_steps=min(10, max(1, par_steps // 10)),
                profile_allreduce_every=par_steps,
                optimizer_kwargs=kw,
                compile_flag=_should_compile(
                    run_name, fast_opt, fast_opt, fam, args.compile, no_compile_for, compile_for
                ),
                ablation_group="pareto",
            )
        )
    return specs


def filter_specs(
    specs: list[RunSpec],
    only_csv: str | None,
    *,
    allow_empty: bool = False,
) -> list[RunSpec]:
    if not only_csv:
        return specs
    wanted = {tok.strip().lower() for tok in only_csv.split(",") if tok.strip()}
    selected = [
        s
        for s in specs
        if s.run_name.lower() in wanted
        or s.short_name.lower() in wanted
        or s.optimizer.lower() in wanted
        or s.family.lower() in wanted
        or (s.ablation_group is not None and s.ablation_group.lower() in wanted)
    ]
    if not selected and not allow_empty:
        available = [s.run_name for s in specs]
        raise ValueError(f"--only={only_csv!r} matched no runs. Available: {available}")
    return selected


def build_torchrun_cmd(spec: RunSpec, args: argparse.Namespace) -> list[str]:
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
        args.model_preset,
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
        str(args.micro_batch_size),
        "--grad-accum",
        str(args.grad_accum),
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
    if args.untie_embeddings:
        cmd.append("--untie-embeddings")
    if args.lm_head_zero_init:
        cmd.append("--lm-head-zero-init")
    if args.ema_decays:
        cmd.extend(["--ema-decays", args.ema_decays])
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


def is_run_complete(output_dir: Path, spec: RunSpec, args: argparse.Namespace) -> bool:
    """Strict resume validation verifying both summary.json & metrics.jsonl match `spec`."""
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
        if int(tc.get("micro_batch_size", args.micro_batch_size)) != int(args.micro_batch_size):
            return False
        if int(tc.get("grad_accum", args.grad_accum)) != int(args.grad_accum):
            return False
        if _normalize_kwargs(data.get("optimizer_kwargs")) != _normalize_kwargs(spec.optimizer_kwargs):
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
    return {
        "final_val_loss": float(raw_vl) if raw_vl is not None else None,
        "final_val_ppl": float(res["final_val_ppl"]) if res.get("final_val_ppl") is not None else None,
        "final_ema_val_loss": float(ema_vl) if ema_vl is not None else None,
        "loss_spike_count": int(res.get("loss_spike_count", 0) or 0),
        "train_wall_clock_s": float(res.get("train_wall_clock_s", 0.0)),
    }


def execute_run(spec: RunSpec, args: argparse.Namespace) -> dict[str, Any]:
    cmd = build_torchrun_cmd(spec, args)
    env = build_subprocess_env(args)
    env_prefix = f"NCCL_NVLS_ENABLE=0 OMP_NUM_THREADS={args.omp_threads}"
    pretty_cmd = f"{env_prefix} " + " ".join(shlex.quote(c) for c in cmd)

    if args.resume and is_run_complete(args.output_dir, spec, args):
        summary = json.loads((args.output_dir / spec.run_name / "summary.json").read_text())
        m = _extract_run_metrics(summary)
        score = m["final_ema_val_loss"] if m["final_ema_val_loss"] is not None else m["final_val_loss"]
        print(f"[resume-skip] {spec.run_name} already completed (val_loss={score:.4f})", flush=True)
        return {
            "spec": asdict(spec),
            "status": "skipped_complete",
            "returncode": 0,
            **m,
            "command": pretty_cmd,
        }

    if args.dry_run:
        print(f"[dry-run] {spec.run_name}:\n  {pretty_cmd}", flush=True)
        return {
            "spec": asdict(spec),
            "status": "dry_run",
            "returncode": 0,
            "command": pretty_cmd,
        }

    run_dir = args.output_dir / spec.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "stdout.log"

    print(f"\n[launch] {spec.run_name}\n  {pretty_cmd}\n  log -> {log_path}", flush=True)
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


def merge_run_records(
    prior_records: list[dict[str, Any]],
    new_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge run records by `spec.run_name` so partial `--only` sweeps never clobber prior families."""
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


def select_sweep_winners(run_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Select best LR & refined hparams by lowest EMA (or raw) val_loss with stability filtering."""
    # Separate stable (loss_spike_count <= 2) from fallback all-finite runs
    def _pick_best(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        scored = []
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

    by_family_stage1: dict[str, list[dict[str, Any]]] = {}
    by_short_all: dict[str, list[dict[str, Any]]] = {}
    for rec in run_records:
        spec = rec.get("spec", {})
        fam = spec.get("family")
        short = spec.get("short_name")
        var = spec.get("variant", "sweep")
        if fam and var in ("sweep", "sweep_boundary"):
            by_family_stage1.setdefault(fam, []).append(rec)
        if short:
            by_short_all.setdefault(short, []).append(rec)

    best_lr_by_family: dict[str, float] = {}
    best_val_by_family: dict[str, float] = {}
    best_run_by_family: dict[str, str] = {}
    for fam, cands in sorted(by_family_stage1.items()):
        win = _pick_best(cands)
        if win is not None:
            best_lr_by_family[fam] = float(win["spec"]["lr"])
            best_val_by_family[fam] = float(_record_score(win))
            best_run_by_family[fam] = str(win["spec"]["run_name"])

    best_lr_by_run: dict[str, float] = {}
    best_val_by_run: dict[str, float] = {}
    best_hparams_by_run: dict[str, dict[str, Any]] = {}
    for short, cands in sorted(by_short_all.items()):
        win = _pick_best(cands)
        if win is not None:
            sp = win["spec"]
            best_lr_by_run[short] = float(sp["lr"])
            best_val_by_run[short] = float(_record_score(win))
            best_hparams_by_run[short] = {
                "run_name": sp["run_name"],
                "lr": float(sp["lr"]),
                "weight_decay": float(sp["weight_decay"]),
                "beta2": float(sp["beta2"]),
                "optimizer_kwargs": dict(sp.get("optimizer_kwargs", {})),
            }

    return {
        "adamw_best_lr": best_lr_by_family.get("adamw"),
        "best_lr_by_family": best_lr_by_family,
        "best_val_loss_by_family": best_val_by_family,
        "best_run_by_family": best_run_by_family,
        "best_lr_by_run": best_lr_by_run,
        "best_val_loss_by_run": best_val_by_run,
        "best_hparams_by_run": best_hparams_by_run,
        "runs": run_records,
    }


def _check_boundary_extension(
    family: str,
    grid: list[float],
    family_records: list[dict[str, Any]],
) -> float | None:
    """If family's best finite LR sits on an endpoint of `grid`, propose 1 extension step."""
    best_lr = None
    best_score = None
    for rec in family_records:
        sc = _record_score(rec)
        if sc is None:
            continue
        if best_score is None or sc < best_score:
            best_score = sc
            best_lr = float(rec["spec"]["lr"])
    if best_lr is None:
        return None
    if math.isclose(best_lr, grid[0], rel_tol=1e-6):
        return float(f"{0.5 * grid[0]:.4g}")
    if math.isclose(best_lr, grid[-1], rel_tol=1e-6):
        return float(f"{1.6 * grid[-1]:.4g}")
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Orchestrate 8-GPU 5-way optimizer benchmark phases")
    p.add_argument(
        "--phase",
        type=str,
        required=True,
        choices=["sweep", "refine", "profile_t1", "full", "ablations"],
    )
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--torchrun-bin", type=Path, default=DEFAULT_TORCHRUN)
    p.add_argument("--sweep-summary", type=Path, default=None)

    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--omp-threads", type=int, default=8)
    p.add_argument("--model-preset", type=str, default="530m")
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--aux-lr", type=float, default=None)
    p.add_argument("--val-tokens", type=int, default=10_485_760)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])

    # Model hygiene, EMA, and downstream eval flags (Spec Section 1 & 2)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--untie-embeddings", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lm-head-zero-init", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ema-decays", type=str, default="0.99,0.995")
    p.add_argument("--eval-downstream", action=argparse.BooleanOptionalAction, default=None)

    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ablation-family", type=str, default="okls", choices=["okls", "shampoo"])

    p.add_argument("--shard-optimizer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--no-compile-for", type=str, default="")
    p.add_argument("--compile-for", type=str, default="")
    p.add_argument("--only", type=str, default="")
    p.add_argument("--lr-override", type=str, default="{}")
    p.add_argument("--extend-boundary", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    no_compile_for = {t.strip().lower() for t in args.no_compile_for.split(",") if t.strip()}
    compile_for = {t.strip().lower() for t in args.compile_for.split(",") if t.strip()}
    lr_overrides = {k.lower(): float(v) for k, v in json.loads(args.lr_override).items()}
    sweep_path = args.sweep_summary or (args.output_dir / "sweep_summary.json")
    prior_summary = load_sweep_summary(sweep_path)
    prior_records = list(prior_summary.get("runs", []))
    continue_on_error = (
        args.continue_on_error
        if args.continue_on_error is not None
        else (args.phase in ("sweep", "refine"))
    )

    if args.phase == "sweep":
        # Run AdamW first so `aux_lr = adamw_best_lr` is locked across families 2..5
        all_new_records: list[dict[str, Any]] = []
        attempted = 0
        succeeded = 0
        matched_any = False

        adamw_aux_lr = resolve_adamw_aux_lr(prior_summary, lr_overrides, args.aux_lr)
        for family in SWEEP_FAMILY_ORDER:
            grid = SWEEP_LR_GRIDS[family]
            fam_specs = build_family_sweep_specs(
                family, grid, adamw_aux_lr, args, no_compile_for, compile_for
            )
            fam_specs = filter_specs(fam_specs, args.only, allow_empty=True)
            if not fam_specs:
                continue
            matched_any = True

            fam_records: list[dict[str, Any]] = []
            for spec in fam_specs:
                attempted += 1
                rec = execute_run(spec, args)
                fam_records.append(rec)
                all_new_records.append(rec)
                if rec["returncode"] == 0:
                    succeeded += 1
                elif not continue_on_error:
                    return rec["returncode"]

            # Automatic 1-step boundary extension if winner sits on grid endpoint
            if args.extend_boundary and not args.dry_run:
                ext_lr = _check_boundary_extension(family, grid, fam_records)
                if ext_lr is not None:
                    ext_specs = build_family_sweep_specs(
                        family,
                        [ext_lr],
                        adamw_aux_lr,
                        args,
                        no_compile_for,
                        compile_for,
                        variant_tag="sweep_boundary",
                    )
                    for spec in ext_specs:
                        attempted += 1
                        rec = execute_run(spec, args)
                        fam_records.append(rec)
                        all_new_records.append(rec)
                        if rec["returncode"] == 0:
                            succeeded += 1
                        elif not continue_on_error:
                            return rec["returncode"]

            # Immediately lock adamw_best_lr after family=="adamw" completes
            if family == "adamw" and not args.dry_run:
                merged_so_far = merge_run_records(prior_records, all_new_records)
                cur_winners = select_sweep_winners(merged_so_far)
                if cur_winners.get("adamw_best_lr") is not None and args.aux_lr is None:
                    adamw_aux_lr = float(cur_winners["adamw_best_lr"])
                    print(f"[sweep] Locked aux_lr = adamw_best_lr = {adamw_aux_lr:g}", flush=True)

        if not matched_any:
            raise ValueError(f"--only={args.only!r} matched no sweep runs.")

        if not args.dry_run:
            merged = merge_run_records(prior_records, all_new_records)
            winners = select_sweep_winners(merged)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            sweep_path.write_text(json.dumps(winners, indent=2) + "\n")
            print(f"\n[sweep-summary] Saved -> {sweep_path}")
            print(json.dumps(winners["best_lr_by_family"], indent=2))
            if attempted > 0 and succeeded == 0:
                return 1
        return 0

    if args.phase == "refine":
        specs = filter_specs(
            build_refine_specs(args, prior_summary, lr_overrides, no_compile_for, compile_for),
            args.only,
        )
        new_records: list[dict[str, Any]] = []
        succeeded = 0
        for spec in specs:
            rec = execute_run(spec, args)
            new_records.append(rec)
            if rec["returncode"] == 0:
                succeeded += 1
            elif not continue_on_error:
                return rec["returncode"]
        if not args.dry_run:
            merged = merge_run_records(prior_records, new_records)
            winners = select_sweep_winners(merged)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            sweep_path.write_text(json.dumps(winners, indent=2) + "\n")
            print(f"\n[refine-summary] Updated -> {sweep_path}")
            if specs and succeeded == 0:
                return 1
        return 0

    if args.phase == "profile_t1":
        specs = build_profile_t1_specs(args, prior_summary, lr_overrides, no_compile_for, compile_for)
    elif args.phase == "full":
        specs = build_full_specs(args, prior_summary, lr_overrides, no_compile_for, compile_for)
    elif args.phase == "ablations":
        specs = build_ablation_specs(args, prior_summary, lr_overrides, no_compile_for, compile_for)
    else:
        raise ValueError(f"Unsupported phase {args.phase}")

    specs = filter_specs(specs, args.only)
    failed = 0
    for spec in specs:
        rec = execute_run(spec, args)
        if rec["returncode"] != 0:
            failed += 1
            if not continue_on_error:
                return rec["returncode"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
