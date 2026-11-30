"""Gen 10B (`#979` item 2) `train_vos.py` wiring regression suite.

Covers:
  1. Monotone non-decreasing `--okls-rf-anneal` (`#967` flag #2): C2 raising `total_steps` can never
     bounce `refresh_freq` `24 -> 32 -> 24 -> 32`.
  2. C2 step calibration (`#967` flag #1): outlier-trimmed 16-step mean taken 30 steps into the final
     stage (6 entry + >= 8 warm-up skipped) prices 1-in-4 cadences exactly; the old 10-sample median read high.
  3. K=3 `corr_aux` guards lifted (`#969`): real `train_vos()` K=3 run feeds (B*K) `corr_aux` into
     `VOSMultiObjLossQ4` (finite loss, 0 IMA under `CUDA_LAUNCH_BLOCKING=1`).
  4. `--save-fork-frac` / `--resume-from-fork` (Fork-After-Rewind): save -> resume step/LR continuity,
     exact model-weight restore, optimizer + EMA + ZClip state restore, branch seed override.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

import second_opt.vos.train_vos as tv
from second_opt.vos.train_vos import (
    SelfCalibratingStepBudget,
    _iter_stateful_optimizer_leaves,
    _remap_fork_stage_ends,
    _scheduled_okls_rf,
    build_vos_arg_parser,
    train_vos,
)

# ---------------------------------------------------------------------------
# 1. Monotone OKLS refresh_freq anneal
# ---------------------------------------------------------------------------


def test_okls_rf_anneal_is_monotone_under_c2_progress_rewind() -> None:
    sched = tv._parse_okls_rf_anneal("0.0:24,0.40:32,0.70:48")
    assert sched == [(0.0, 24), (0.40, 32), (0.70, 48)]

    # Replays the exact `bisect_r1_repro` trace: rf=32 at progress 0.400, then C2 raises total_steps so
    # progress drops to 0.345 (which used to bounce rf back to 24) before climbing again.
    trace = [0.0, 0.2, 0.399, 0.400, 0.345, 0.38, 0.41, 0.69, 0.70, 0.55, 0.95]
    cur: int | None = None
    seen: list[int] = []
    for prog in trace:
        cur = _scheduled_okls_rf(sched, prog, cur)
        seen.append(cur)
    assert seen == [24, 24, 24, 32, 32, 32, 32, 32, 48, 48, 48]
    assert all(b >= a for a, b in zip(seen, seen[1:]))

    # Without history it is exactly the legacy step function.
    assert _scheduled_okls_rf(sched, 0.345, None) == 24
    assert _scheduled_okls_rf(sched, 0.71, None) == 48


# ---------------------------------------------------------------------------
# 2. C2 calibration accuracy
# ---------------------------------------------------------------------------


def _feed_final_stage(sc: SelfCalibratingStepBudget, start_step: int, n_steps: int) -> float:
    """Final-stage trace: 6 JIT/entry steps, 8 decaying warm-up steps (+30%..+4%), then a 1-in-4
    `Recycled-Top2`-style cadence (100, 100, 100, 140 ms). Returns the true steady mean (110 ms)."""
    for i in range(n_steps):
        st = start_step + i
        if i < 6:
            ms = 2500.0 if i == 0 else 160.0
        elif i < 14:
            ms = 110.0 * (1.30 - 0.0325 * (i - 6))
        else:
            ms = 140.0 if (st % 4 == 0) else 100.0
        sc.record_step(st, 512, ms, target_t=8)
    return 110.0


def test_c2_trimmed_mean_window_prices_cadence_and_skips_warmup() -> None:
    sc = SelfCalibratingStepBudget(target_budget_s=118.0, stages=[(256, 0.15), (384, 0.35), (512, 0.50)])
    assert sc.check2_offset_steps == 30
    assert sc.check2_window == 16 and sc.check2_window % 4 == 0
    start = 460
    # Records available exactly when the new C2 fires (start + offset, inclusive).
    true_ms = _feed_final_stage(sc, start, sc.check2_offset_steps + 1)
    new_est = sc.steady_ms_mean_for_key(512, 8, default_ms=180.0, window=sc.check2_window)
    assert abs(new_est - true_ms) / true_ms < 0.01, new_est

    # Legacy C2 (offset 15, 10-sample median) on the same trace reads high (warm-up contaminated).
    sc_old = SelfCalibratingStepBudget(target_budget_s=118.0, stages=[(256, 0.15), (384, 0.35), (512, 0.50)])
    _feed_final_stage(sc_old, start, 15 + 1)
    old_est = sc_old.steady_ms_for_key(512, 8, default_ms=180.0, window=10)
    assert (old_est - true_ms) / true_ms > 0.05, old_est

    # JIT / CUDA-graph spikes inside the window are rejected by the 1.75x-median outlier cap.
    sc.record_step(start + 31, 512, 900.0, target_t=8)
    spiky = sc.steady_ms_mean_for_key(512, 8, window=sc.check2_window)
    assert abs(spiky - true_ms) / true_ms < 0.03, spiky

    # Falls back cleanly when the final stage has no steady samples yet.
    sc_empty = SelfCalibratingStepBudget(target_budget_s=118.0, stages=[(512, 1.0)])
    assert sc_empty.steady_ms_mean_for_key(512, 8, default_ms=123.0) == 123.0


def test_c2_lock_uses_budget_within_two_percent() -> None:
    """With the corrected estimate, C2's locked total_steps spends ~98-100% of the remaining budget."""
    sc = SelfCalibratingStepBudget(target_budget_s=118.0, stages=[(512, 1.0)], fp8_cooldown_frac=0.0)
    sc.check1_done = True
    true_ms = _feed_final_stage(sc, 1, 41)
    est = sc.steady_ms_mean_for_key(512, 8, window=sc.check2_window)
    elapsed = 20.0
    locked = sc.update_check2(step=41, elapsed_wall_s=elapsed, ms_final=est, stage_idx=0)
    spent = elapsed + (locked - 41) * true_ms / 1000.0
    assert 0.98 * 118.0 <= spent <= 1.0 * 118.0 + true_ms / 1000.0, (locked, spent)


# ---------------------------------------------------------------------------
# Fork helpers (CPU)
# ---------------------------------------------------------------------------


def test_fork_stage_end_remap_and_optimizer_leaf_walk() -> None:
    stages = [(256, 8, 0.15), (384, 8, 0.35), (512, 8, 1.0)]
    assert _remap_fork_stage_ends([138, 460, 1181], stages, 650, 1181) == [138, 460, 1181]
    # Branch changes #stages -> re-derive from fractions on the fork's total_steps.
    two = [(384, 8, 0.40), (512, 8, 1.0)]
    assert _remap_fork_stage_ends([138, 460, 1181], two, 650, 1000) == [400, 1000]

    class _Composite:
        def __init__(self, a: Any, b: Any) -> None:
            self.attn_opt = a
            self.mlp_opt = b

    class _Hybrid:
        def __init__(self, m: Any, aux: Any) -> None:
            self.matrix_opt = m
            self.aux_opt = aux

    p = [torch.nn.Parameter(torch.zeros(2)) for _ in range(4)]
    a, b = torch.optim.SGD([p[0]], lr=0.1), torch.optim.SGD([p[1]], lr=0.1)
    aux = torch.optim.AdamW([p[2]], lr=0.1)
    aux.post_aux_conv_opt = torch.optim.AdamW([p[3]], lr=0.1)  # type: ignore[attr-defined]
    hyb = _Hybrid(_Composite(a, b), aux)
    paths = [path for path, _ in _iter_stateful_optimizer_leaves(hyb)]
    assert paths == ["matrix_opt.attn_opt", "matrix_opt.mlp_opt", "aux_opt", "aux_opt.post_aux_conv_opt"]


# ---------------------------------------------------------------------------
# GPU end-to-end tests
# ---------------------------------------------------------------------------

_TINY_KW = (
    '{"d_model": 128, "d_ff": 256, "n_layers": 2, "layer_pattern": ["H", "A"], "head_dim": 32, '
    '"dec_dim": 32, "stem_c2": 16, "stem_c4": 32, "use_fp8_sdpa": false}'
)


def _read_train_events(run_dir: Path) -> list[dict[str, Any]]:
    out = []
    with open(run_dir / "metrics.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("event") == "train":
                out.append(rec)
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_k3_corr_aux_reaches_multiobj_loss_in_real_train_vos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from second_opt.vos import loss_kernels_q4 as lk

    seen = {"k3_calls": 0, "k3_with_corr": 0}
    orig_fwd = lk.VOSMultiObjLossQ4.forward

    # `functools.wraps` keeps `inspect.signature` == the real forward, so `train_vos` still detects
    # `criterion_accepts_corr_aux` (a bare `**kw` spy would silently disable corr_aux routing).
    @functools.wraps(orig_fwd)
    def _spy(self: Any, mask_logits: torch.Tensor, target_masks: torch.Tensor, *a: Any, **kw: Any) -> Any:
        if mask_logits.ndim == 5 and mask_logits.shape[2] > 1:
            seen["k3_calls"] += 1
            if kw.get("corr_aux_dict"):
                seen["k3_with_corr"] += 1
        return orig_fwd(self, mask_logits, target_masks, *a, **kw)

    monkeypatch.setattr(lk.VOSMultiObjLossQ4, "forward", _spy)

    from second_opt.vos.models import DEBUG_VOS_PRESETS

    # Debug presets are not CLI choices: run the full K=3 preset shrunk to its debug twin's shape.
    dbg = DEBUG_VOS_PRESETS["debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3"]
    dbg_kw = json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in dbg.items() if k != "family"})

    args = build_vos_arg_parser().parse_args(
        [
            "--run-name", "k3_corr_aux_e2e",
            "--output-dir", str(tmp_path),
            "--synthetic-smoke",
            "--synthetic-t", "4",
            "--synthetic-h", "128",
            "--synthetic-w", "128",
            "--synthetic-val-batches", "1",
            "--model-preset", "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3_2048_l8",
            "--model-kwargs", dbg_kw,
            "--optimizer", "adamw",
            "--lr", "1e-3",
            "--steps", "6",
            "--warmup-steps", "2",
            "--micro-batch-size", "2",
            "--val-batch-size", "2",
            "--loss-version", "v2",
            "--multi-obj-k", "3",
            "--corr-aux-weight", "0.10",
            "--zclip",
            "--log-every", "1",
            "--skip-init-eval",
            "--skip-final-eval",
            "--no-compile-regions",
        ]
    )
    res = train_vos(args)
    torch.cuda.synchronize()
    r = res.summary["results"]
    assert r["completed_steps"] == 6
    assert math.isfinite(float(r["final_train_loss"]))
    assert res.summary["training_config"]["multi_obj_k"] == 3
    assert seen["k3_calls"] >= 6, seen
    # Every K=3 training step now carries (B*K)-aligned corr_aux into VOSMultiObjLossQ4 (guard lifted).
    assert seen["k3_with_corr"] == seen["k3_calls"], seen
    events = _read_train_events(tmp_path / "k3_corr_aux_e2e")
    assert all(math.isfinite(e["train_loss"]) and math.isfinite(e["grad_norm"]) for e in events)


def _fork_args(tmp_path: Path, run_name: str, extra: list[str], optimizer: str) -> Any:
    base = [
        "--run-name", run_name,
        "--output-dir", str(tmp_path),
        "--synthetic-smoke",
        "--synthetic-t", "4",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--synthetic-val-batches", "1",
        "--model-preset", "iso_bal_1408_3to1",
        "--model-kwargs", _TINY_KW,
        "--optimizer", optimizer,
        "--lr", "1e-3",
        "--steps", "20",
        "--warmup-steps", "4",
        "--lr-schedule", "wsd",
        "--wsd-decay-frac", "0.5",
        "--micro-batch-size", "2",
        "--val-batch-size", "2",
        "--prog-res-stages", "48:4:0.30,64:4:0.70",
        "--loss-version", "v2",
        "--zclip",
        "--ema-mode", "power",
        "--ema-power-sigmas", "0.05,0.10",
        "--swa-tail-fracs", "0.30",
        "--log-every", "1",
        "--skip-init-eval",
        "--skip-final-eval",
        "--no-compile-regions",
    ]
    return build_vos_arg_parser().parse_args(base + extra)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("optimizer", ["adamw", "hyb_norokls_normuon_v3"])
def test_save_fork_then_resume_from_fork_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimizer: str
) -> None:
    # --- Parent run: saves a fork once step / total_steps >= 0.55 (step 11 of 20). ---
    res_a = train_vos(_fork_args(tmp_path, "parent", ["--save-fork-frac", "0.55", "--seed", "42"], optimizer))
    assert res_a.summary["results"]["completed_steps"] == 20
    fork_dir = tmp_path / "parent" / "fork_step11"
    assert (fork_dir / "model.pt").is_file() and (fork_dir / "rank0.pt").is_file()
    meta = json.loads((fork_dir / "fork_meta.json").read_text())
    assert meta["fork_step"] == 11 and meta["fork_total_steps"] == 20
    assert meta["pinned_stage_ends"] is None or meta["pinned_stage_ends"][-1] == 20
    blob_m = torch.load(fork_dir / "model.pt", map_location="cpu", weights_only=False)
    blob_r = torch.load(fork_dir / "rank0.pt", map_location="cpu", weights_only=False)
    assert blob_r["optimizer"], "no optimizer leaves saved"
    assert any(isinstance(sd, dict) and sd.get("state") for sd in blob_r["optimizer"].values())
    assert blob_r["ema"] is not None and blob_r["ema"].get("shadows")
    assert blob_r["zclip"] is not None and int(blob_r["zclip"]["_step"]) == 11
    ev_a = {e["step"]: e for e in _read_train_events(tmp_path / "parent")}

    # --- Branch: resume with an overridden seed; capture the exact restored weights + optimizer paths. ---
    captured: dict[str, Any] = {}
    orig_load_opt = tv._load_optimizer_fork_state

    def _spy_load_opt(optimizer_obj: Any, leaves: dict[str, Any]) -> tuple[list[str], list[str]]:
        loaded, fresh = orig_load_opt(optimizer_obj, leaves)
        captured["loaded"], captured["fresh"] = loaded, fresh
        return loaded, fresh

    monkeypatch.setattr(tv, "_load_optimizer_fork_state", _spy_load_opt)
    orig_load_ema = tv._load_ema_fork_state

    def _spy_load_ema(ema_obj: Any, st: Any) -> int:
        n = orig_load_ema(ema_obj, st)
        captured["ema_n"] = n
        model_ref = getattr(ema_obj, "_model", None)
        if model_ref is not None:
            captured["weights"] = {
                k: v.detach().float().cpu().clone() for k, v in tv.unwrap_vos_model(model_ref).state_dict().items()
            }
        return n

    monkeypatch.setattr(tv, "_load_ema_fork_state", _spy_load_ema)

    res_b = train_vos(
        _fork_args(tmp_path, "branch", ["--resume-from-fork", str(fork_dir), "--seed", "7"], optimizer)
    )
    rb = res_b.summary["results"]
    assert rb["completed_steps"] == 20
    assert captured.get("loaded"), captured
    assert captured.get("ema_n", 0) > 0
    print(f"[fork-test] optimizer={optimizer} loaded={captured['loaded']} fresh={captured['fresh']}")
    assert "weights" in captured, "EMA has no `_model` ref; weight restore not verified"
    for k, v in blob_m["model_state_dict"].items():
        assert torch.equal(captured["weights"][k], v.float()), k

    ev_b = _read_train_events(tmp_path / "branch")
    steps_b = [e["step"] for e in ev_b]
    assert steps_b[0] == 12 and steps_b[-1] == 20, steps_b
    # Same total_steps + cosWSD schedule => bit-identical LR at every post-fork step.
    for e in ev_b:
        assert e["lr"] == pytest.approx(ev_a[e["step"]]["lr"], rel=0, abs=1e-12), e["step"]
    # Training continues healthily from the restored state (no re-warmup blowup).
    for e in ev_b:
        assert math.isfinite(e["train_loss"]) and math.isfinite(e["grad_norm"])
        assert e["train_loss"] < 2.0 * max(ev_a[s]["train_loss"] for s in range(9, 12))
    # Wall clock continues from the fork rather than restarting at 0.
    assert ev_b[0]["wall_clock_s"] >= meta["fork_cum_train_wall_s"]
    assert not (tmp_path / "branch" / "fork_step11").exists()
