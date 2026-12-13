"""CPU regression & contract tests for PR-2G (`T-Bank-1 v1.1`):

1. Validated contiguous-run carry eligibility (`data.py` + `graft_harness.py`) fixing PR-2F's
   LVOS 319 -> 35 pool collapse while preserving all U-FV3-96 / U-FV3-97 safety invariants.
2. Opt-in `--graft-decouple-router-freeze` in `GraftScheduleController` + `train_vos.py`
   (Astra-6.3 §8) with checkpoint-resume & ordinary-WSD bit-exact parity.
3. Unconditional positive-write negative purge, full positive-bank collision rejection for DRM
   mining, and opt-in `objbank_v11_gates` (standalone admission vetoes, hard foreground support,
   visible-FG + 5x5 dilation safe DRM mining, `prov_neg_weight=0.0`, `min_confirm_obs=3`,
   `drm_decay=0.90`).
4. Matched 4k `A0` vs `A1b` `v294` screen spec parsing and 4,000-step schedule parity.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
from dataclasses import replace
import functools
import io
import json
import math
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_opt.optimizers.common import CautiousAdamW
from second_opt.train import HybridOptimizer, ParameterPartition, lr_multiplier
from second_opt.vos import attention_3d as a3d, data as vos_data, ema_clip, graft_harness as gh, models, object_bank_v1 as ob, train_vos
from second_opt.vos.data import LongRecordingWindowSampler
from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1
from test_pr2b_g1_and_streaming_objbank import _exact, _model, _video
from test_pr2e_carry_and_skip import CPU, _Recording, _block, _check_future, _pool, _stream

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/catid/second/data/manifests")


def _build_entry(
    ts: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    present: np.ndarray | None = None,
    ignored: np.ndarray | None = None,
    unknown_void: frozenset[int] = frozenset(),
    min_frames: int = 24,
    t_out: int = 24,
    dataset_name: str = "lvos_v2",
) -> list:
    index = LongRecordingWindowSampler.__new__(LongRecordingWindowSampler)
    index.min_frames = min_frames
    index.t_out = t_out
    index.entries, index.entries_by_domain = [], {}
    index.all_reapp, index.all_absent = [], []
    index.reapp_by_domain, index.absent_by_dom = {}, {}
    index.absent_by_dom_bucket, index.absent_by_bucket = {}, {}
    n = len(ts)
    v = np.ones(n, dtype=np.uint8) if valid is None else np.asarray(valid, dtype=np.uint8)
    p = v.copy() if present is None else np.asarray(present, dtype=np.uint8)
    ig = np.zeros(n, dtype=np.uint8) if ignored is None else np.asarray(ignored, dtype=np.uint8)
    index._register_entry(
        dataset_id=0,
        dataset_name=dataset_name,
        recording_key="rk",
        video="vid",
        track_id="1",
        clip_idx=0,
        frame_sources=None,
        frame_timestamps=np.asarray(ts, dtype=np.int64),
        valid_arr=v,
        present_arr=p,
        unknown_void_local=unknown_void,
        all_ignore_arr=ig,
        weight=1.0,
    )
    return index.entries


def _advance(stream: gh.SequentialTrainingChunks, step: int, batch_size: int = 1):
    assert stream.begin_step(step)
    batch, kw = stream.draw(0, batch_size, CPU)
    stream.stage(0, batch.prompt_mask, {})
    stream.finish_step(False)
    return batch, kw


# =============================================================================
# 1. Validated Contiguous-Run Carry Eligibility
# =============================================================================


def test_pr2g_contiguous_run_recovers_lvos_coarse_prefix_and_subclip_gap():
    # Pattern A (real LVOS `v70kAeiz`): coarse prefix (step 40/20/10) followed by dense step-5 run.
    ts_a = np.asarray([81, 121, 161, 201, 241, 261, 271, *[276 + 5 * k for k in range(45)]], dtype=np.int64)
    entries_a = _build_entry(ts_a)
    assert len(entries_a) == 1
    e_a = entries_a[0]
    assert e_a.cadence == 5 and e_a.cadence_tol == 8
    assert e_a.frame_present is not None and e_a.frame_present.all()

    p_start_a, span_a = gh._select_carry_run(e_a, min_length=24)
    # Index 6 -> 7 has step 5 <= 8, whereas 5 -> 6 has step 10 > 8.
    assert p_start_a == 6 and span_a == len(ts_a) - 6

    ds = _Recording()
    ds.entries = entries_a
    stream = _stream(ds)
    assert stream.records[0].num_frames == span_a
    assert stream.entry_prompts[e_a.record_id] == 6
    for step in (1, 2, 3):
        _advance(stream, step)
    for row in ds.indices:
        assert row[0] == 6
        assert all(6 <= idx < len(ts_a) for idx in row)
        row_ts = ts_a[row]
        assert np.all(np.diff(row_ts) > 0)

    # Pattern B (real LVOS `N9mGPZfJ`): 16f subclip + 440f jump + 40f dense subclip.
    ts_b = np.asarray([*[886 + 10 * k for k in range(16)], *[1476 + 5 * k for k in range(40)]], dtype=np.int64)
    entries_b = _build_entry(ts_b)
    assert len(entries_b) == 1
    p_start_b, span_b = gh._select_carry_run(entries_b[0], min_length=24)
    assert p_start_b == 16 and span_b == 40
    assert gh._carry_span(entries_b[0], min_length=24) == 40


def test_pr2g_contiguous_run_requires_visible_prompt_inside_run():
    ts = np.arange(60, dtype=np.int64)
    valid = np.ones(60, dtype=np.uint8)
    valid[8] = 0  # breaks prefix `[0..7]`
    present = np.ones(60, dtype=np.uint8)
    present[9:14] = 0  # first visible frame inside post-cut run `[9..59]` is 14!
    entries = _build_entry(ts, valid=valid, present=present)
    assert len(entries) == 1
    p_start, span = gh._select_carry_run(entries[0], min_length=24)
    assert p_start == 14 and span == 46

    # If the remaining tail from the first visible frame is < 24, MUST reject!
    present_late = np.zeros(60, dtype=np.uint8)
    present_late[0:8] = 1
    present_late[40:60] = 1  # only 20 frames >= 40
    entries_short = _build_entry(ts, valid=valid, present=present_late)
    ds = _Recording()
    ds.entries = entries_short
    with pytest.raises(ValueError, match="No eligible recordings"):
        _stream(ds)


def test_pr2g_contiguous_run_picks_longest_post_prefix_run_and_rejects_short():
    # Prefix [0..5] (6f) | gap | Run 2 [6..30] (25f) | gap | Run 3 [31..75] (45f)
    ts = np.concatenate([
        np.arange(0, 6),
        np.arange(100, 125),
        np.arange(300, 345),
    ])
    entries = _build_entry(ts)
    p_start, span = gh._select_carry_run(entries[0], min_length=24)
    assert p_start == 31 and span == 45

    # All runs strictly < 24 -> rejected cleanly even if total frames >= 60.
    ts_frag = np.concatenate([np.arange(0, 20), np.arange(100, 120), np.arange(200, 220)])
    # Construct entry manually with valid_query_indices so we test `_select_carry_run` directly.
    e_frag = SimpleNamespace(
        record_id=1, dataset_name="lvos_v2", recording_key="r", video="v", track_id="1",
        length=len(ts_frag), prompt_idx=0, frame_timestamps=ts_frag, cadence=1, cadence_tol=1,
        frame_valid=np.ones(len(ts_frag), dtype=bool),
        frame_present=np.ones(len(ts_frag), dtype=bool),
        valid_query_indices=np.arange(23, len(ts_frag), dtype=np.int64),
    )
    ds = _Recording()
    ds.entries = [e_frag]
    with pytest.raises(ValueError, match="No eligible recordings"):
        _stream(ds)


def test_pr2g_contiguous_run_resume_and_oserror_rollback(monkeypatch):
    ts = np.asarray([*[10 * k for k in range(6)], *[200 + 2 * k for k in range(32)]], dtype=np.int64)
    entries = _build_entry(ts)
    ds = _Recording()
    ds.entries = entries
    stream = _stream(ds)
    assert stream.entry_prompts[entries[0].record_id] == 6

    # Chunk 0 succeeds; snapshot & restore mid-episode.
    _advance(stream, 1, batch_size=2)
    buf = io.BytesIO()
    torch.save(stream.state_dict(), buf)
    buf.seek(0)
    saved = torch.load(buf, map_location=CPU, weights_only=True)
    resumed = _stream(ds)
    resumed.load_state_dict(saved)
    assert resumed.cursor == 1

    # Inject OSError on 2nd row of chunk 1 -> must roll back sampler cleanly (U-FV3-97).
    before_sampler = resumed.samplers[0].state_dict()
    orig_read = ds.read_entry_window_into
    seen = [0]

    def fail_second(*args, **kwargs):
        seen[0] += 1
        if seen[0] == 2:
            raise OSError("simulated read failure")
        return orig_read(*args, **kwargs)

    resumed.begin_step(2)
    with monkeypatch.context() as mp:
        mp.setattr(ds, "read_entry_window_into", fail_second)
        with pytest.raises(OSError, match="simulated read failure"):
            resumed.draw(0, 2, CPU)
    assert resumed.samplers[0].state_dict() == before_sampler and not resumed.pending

    # Retry succeeds and finishes chunks 1 & 2 strictly inside [6..37].
    ds.indices.clear()
    _advance(resumed, 2, batch_size=2)
    _advance(resumed, 3, batch_size=2)
    assert len(ds.indices) == 4
    for row in ds.indices:
        assert row[0] == 6
        assert all(6 <= idx < len(ts) for idx in row)
        assert np.all(np.diff(ts[row]) > 0)


# =============================================================================
# 2. Opt-In Router-Freeze Decoupling (`--graft-decouple-router-freeze`)
# =============================================================================


def test_pr2g_router_freeze_decouple_legacy_vs_enabled():
    cfg_base = dict(
        fork_step=179817,
        added_steps=4000,
        phase1_freeze_steps=0,
        cooldown_steps=4000,
        donor_lr_scale=1.0,
        donor_router_lr_scale=1.0,
        graft_min_lr_ratio=0.015,
        donor_min_lr_ratio=0.015,
    )
    # Legacy default (`decouple_router_freeze=False`): freezes router from local_step 1!
    legacy = gh.GraftScheduleController(gh.GraftPhaseScheduleConfig(**cfg_base))
    f_leg = legacy.compute_step_factors(179818, external_cooldown_freeze=False)
    assert f_leg["phase"] == "phase3_cooldown"
    assert f_leg["router_lr_mult"] == 0.0
    assert f_leg["freeze_router_now"] is True
    assert f_leg["permanent_cooldown_freeze"] is True

    # Decoupled (`decouple_router_freeze=True`): router decays with donor until external trigger!
    dec = gh.GraftScheduleController(gh.GraftPhaseScheduleConfig(**cfg_base, decouple_router_freeze=True))
    f1 = dec.compute_step_factors(179818, external_cooldown_freeze=False)
    assert f1["phase"] == "phase3_cooldown"
    assert f1["freeze_router_now"] is False
    assert f1["permanent_cooldown_freeze"] is False
    assert f1["router_lr_mult"] == pytest.approx(f1["donor_lr_mult"], rel=0.0, abs=0.0)
    assert f1["router_lr_mult"] > 0.99

    f_mid = dec.compute_step_factors(181817, external_cooldown_freeze=False)
    assert f_mid["freeze_router_now"] is False
    assert f_mid["router_lr_mult"] == pytest.approx(f_mid["donor_lr_mult"], rel=0.0, abs=0.0)
    assert 0.45 < f_mid["router_lr_mult"] < 0.55

    # External cooldown freeze triggers and latches permanently!
    f_frz = dec.compute_step_factors(182899, external_cooldown_freeze=True)
    assert f_frz["freeze_router_now"] is True
    assert f_frz["permanent_cooldown_freeze"] is True
    assert f_frz["router_lr_mult"] == 0.0
    assert f_frz["donor_lr_mult"] > 0.0

    # Once latched, stays frozen even if `external_cooldown_freeze=False` is passed later.
    f_after = dec.compute_step_factors(182900, external_cooldown_freeze=False)
    assert f_after["freeze_router_now"] is True
    assert f_after["permanent_cooldown_freeze"] is True
    assert f_after["router_lr_mult"] == 0.0


def test_pr2g_router_freeze_decouple_phase1_reversible_and_resume_parity():
    parser = argparse.ArgumentParser()
    gh.add_graft_arguments(parser)
    defaults = parser.parse_args([])
    assert defaults.graft_decouple_router_freeze is False
    assert defaults.objbank_v11_gates is False

    args = parser.parse_args([
        "--fork-allow-graft",
        "--graft-phase1-freeze-steps", "100",
        "--graft-cooldown-steps", "900",
        "--graft-donor-lr-scale", "0.80",
        "--graft-donor-router-lr-scale", "0.50",
        "--graft-decouple-router-freeze",
    ])
    args.min_lr_ratio = 0.015

    # Continuous run across Phase 1 -> Phase 3 -> external freeze -> end.
    ctrl_full = gh.make_graft_schedule(args, 1000, 2000, permanent_freeze=False)
    assert ctrl_full is not None
    # Phase 1: temporarily frozen
    p1 = ctrl_full.compute_step_factors(1050, external_cooldown_freeze=False)
    assert p1["temporary_graft_freeze"] is True
    assert p1["permanent_cooldown_freeze"] is False
    assert p1["router_lr_mult"] == 0.0
    # Entering Phase 3 right after Phase 1: temporary freeze releases, router unfreezes!
    p3 = ctrl_full.compute_step_factors(1101, external_cooldown_freeze=False)
    assert p3["phase"] == "phase3_cooldown"
    assert p3["temporary_graft_freeze"] is False
    assert p3["permanent_cooldown_freeze"] is False
    assert p3["freeze_router_now"] is False
    assert p3["router_lr_mult"] == pytest.approx(0.50 * (p3["donor_lr_mult"] / 0.80))

    # Checkpoint resume BEFORE external freeze vs AFTER external freeze.
    for split_step, ext_at_split in ((1500, False), (1950, True)):
        c_cont = gh.make_graft_schedule(args, 1000, 2000, permanent_freeze=False)
        assert c_cont is not None
        latched_at_split = False
        for s in range(1001, split_step + 1):
            info = c_cont.compute_step_factors(s, external_cooldown_freeze=(s >= 1950))
            latched_at_split = info["permanent_cooldown_freeze"]
        assert latched_at_split is ext_at_split

        c_res = gh.make_graft_schedule(args, 1000, 2000, permanent_freeze=latched_at_split)
        assert c_res is not None
        for s in range(split_step + 1, 2001):
            ext = s >= 1950
            assert c_res.compute_step_factors(s, external_cooldown_freeze=ext) == (
                c_cont.compute_step_factors(s, external_cooldown_freeze=ext)
            )


def test_pr2g_decouple_flag_checked_in_ddp_schedule_signature(monkeypatch):
    a_off = SimpleNamespace(
        graft_donor_lr_scale=1.0, graft_donor_router_lr_scale=1.0,
        graft_phase1_freeze_steps=0, graft_cooldown_steps=4000,
        graft_decouple_router_freeze=False,
    )
    a_on = SimpleNamespace(**{**vars(a_off), "graft_decouple_router_freeze": True})
    sig_off = train_vos._graft_schedule_signature(179817, a_off)
    sig_on = train_vos._graft_schedule_signature(179817, a_on)
    assert sig_off != sig_on

    monkeypatch.setattr(train_vos.dist, "is_available", lambda: True)
    monkeypatch.setattr(train_vos.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train_vos.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        train_vos.dist,
        "all_gather_object",
        lambda out, sig: out.__setitem__(slice(None), [sig, (*sig[:-1], sig_on)]),
    )
    with pytest.raises(RuntimeError, match="graft schedule"):
        train_vos._assert_uniform_fork_optimizer_leaves(
            SimpleNamespace(is_distributed=True, world_size=2),
            ["graft_opt"],
            [],
            graft_schedule=sig_off,
        )


def test_pr2g_decoupled_full_cosine_matches_ordinary_wsd_all_4000_steps():
    fork_step = 179817
    total_steps = 183817
    wsd_decay_frac = 4000.0 / float(total_steps)
    min_lr_ratio = 0.015
    freeze_frac = 0.995

    ctrl = gh.GraftScheduleController(
        gh.GraftPhaseScheduleConfig(
            fork_step=fork_step,
            added_steps=total_steps - fork_step,
            phase1_freeze_steps=0,
            cooldown_steps=4000,
            donor_lr_scale=1.0,
            donor_router_lr_scale=1.0,
            graft_min_lr_ratio=min_lr_ratio,
            donor_min_lr_ratio=min_lr_ratio,
            decouple_router_freeze=True,
        )
    )
    a0_latched = False
    unfrozen_steps = 0
    frozen_steps = 0
    for step in range(fork_step + 1, total_steps + 1):
        progress = float(step - 1) / float(total_steps)
        ext_freeze = progress >= freeze_frac
        a0_scale = lr_multiplier(
            step - 1,
            total_steps,
            2297,
            min_lr_ratio,
            schedule="wsd",
            wsd_decay_frac=wsd_decay_frac,
            wsd_decay_type="cosine",
        )
        a0_latched |= ext_freeze
        a0_router = 0.0 if a0_latched else a0_scale

        a1b = ctrl.compute_step_factors(step, external_cooldown_freeze=ext_freeze)
        assert a1b["donor_lr_mult"] == pytest.approx(a0_scale, rel=0.0, abs=1e-15)
        assert a1b["router_lr_mult"] == pytest.approx(a0_router, rel=0.0, abs=1e-15)
        assert a1b["freeze_router_now"] == a0_latched
        if a0_latched:
            frozen_steps += 1
        else:
            unfrozen_steps += 1
    assert unfrozen_steps > 3000 and frozen_steps > 900


# =============================================================================
# 3. DRM Contradiction Fix, Full Pos-Bank Collision Rejection, & v1.1 Gates
# =============================================================================


def _unit_vec(vals: list[float]) -> torch.Tensor:
    t = torch.tensor(vals, dtype=torch.float32)
    return t / t.norm()


def _call_writer(
    *,
    anchor: list[float],
    feat_hw: torch.Tensor,
    mask_logits_hw: torch.Tensor,
    occ_prob: float,
    pred_iou: float,
    admit_prob: float,
    s_pos_hw: torch.Tensor | None = None,
    state: ob.ObjectBankState | None = None,
    mode: str = "pos_drm_presence",
    **kwargs,
) -> ob.ObjectBankState:
    Hp, Wp, D = feat_hw.shape
    anc = _unit_vec(anchor).view(1, 1, D)
    valid = torch.ones(1, 1, dtype=torch.bool)
    w_tok = torch.stack([anc.view(1, 1, D).expand(Hp, Wp, D), feat_hw], dim=0).unsqueeze(0)  # [1, 2, Hp, Wp, D]
    sp = (
        torch.ones(1, 2, Hp, Wp)
        if s_pos_hw is None
        else torch.stack([torch.ones(Hp, Wp), s_pos_hw], dim=0).unsqueeze(0)
    )
    ml = torch.stack([torch.full_like(mask_logits_hw, 12.0), mask_logits_hw], dim=0).view(
        1, 2, 1, mask_logits_hw.shape[0], mask_logits_hw.shape[1]
    )
    p_c = min(1.0 - 1e-6, max(1e-6, float(occ_prob)))
    occ_l = math.log(p_c / (1.0 - p_c))
    mid = dict(
        live_prompt_proto=anc,
        live_prompt_valid=valid,
        live_part_protos=anc,
        live_part_valid=valid,
        writer_tok=w_tok,
        admit_prob=torch.tensor([[1.0, float(admit_prob)]]),
        s_pos_map=sp,
    )
    return ob.update_object_bank_post_chunk(
        mode=mode,
        incoming_state=state,
        mid_out=mid,
        dec_out=None,
        mask_logits=ml,
        occ_logits=torch.tensor([[[8.0], [occ_l]]]),
        pred_iou=torch.tensor([[[1.0], [float(pred_iou)]]]),
        d_bank=D,
        num_parts=1,
        objbank_update_last_n=1,
        **kwargs,
    )


def test_pr2g_astra63_repro_contradictory_memory_impossible():
    """Exact Astra-6.3 §3.2 reproduction: 2 missed obs -> confirmed DRM -> positive reacquisition at s_anc=0.40."""
    anchor = [1.0, 0.0, 0.0]
    cand = [0.40, math.sqrt(1.0 - 0.16), 0.0]  # cos(cand, anchor) == 0.40 (< 0.45 legacy cancel gate!)
    ortho = [0.0, 0.0, 1.0]
    feat_cand = _unit_vec(cand).view(1, 1, 3)

    # Obs 1: missed target -> staged in provisional negatives
    s1 = _call_writer(
        anchor=anchor, feat_hw=feat_cand, mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05, pred_iou=0.05, admit_prob=0.05,
    )
    assert int(s1.prov_neg_valid.sum()) == 1
    assert int(s1.drm_valid.sum()) == 0
    assert int(s1.recent_valid.sum()) == 0

    # Obs 2: missed target again -> promoted to confirmed DRM!
    s2 = _call_writer(
        anchor=anchor, feat_hw=feat_cand, mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05, pred_iou=0.05, admit_prob=0.05, state=s1,
    )
    assert int(s2.prov_neg_valid.sum()) == 0
    assert int(s2.drm_valid.sum()) == 1
    assert int(s2.recent_valid.sum()) == 0

    # Add an unrelated orthogonal DRM negative + a colliding provisional negative to verify exact selectivity.
    s2.drm_protos[0, 1].copy_(_unit_vec(ortho))
    s2.drm_strength[0, 1] = 1.0
    s2.drm_valid[0, 1] = True
    s2.prov_neg_protos[0, 0].copy_(_unit_vec(cand))
    s2.prov_neg_count[0, 0] = 1
    s2.prov_neg_age[0, 0] = 2
    s2.prov_neg_centroid[0, 0].fill_(0.5)
    s2.prov_neg_valid[0, 0] = True

    # Obs 3: positive reacquisition at `s_anc = 0.40` and `occ_p = 0.50` (`q_rel = 0.40*0.50 + 0.35*0.80 + 0.25*0.80 = 0.68`).
    # Previously (PR-2F), `occ_p=0.50 < 0.55` and `s_anc=0.40 < 0.45` bypassed cancel, leaving `cand` in BOTH banks!
    s3 = _call_writer(
        anchor=anchor, feat_hw=feat_cand, mask_logits_hw=torch.full((1, 1), 12.0),
        occ_prob=0.50, pred_iou=0.80, admit_prob=0.80, state=s2,
    )
    assert int(s3.recent_valid.sum()) == 1
    assert int(s3.prov_neg_valid.sum()) == 0
    assert not s3.prov_neg_protos[0, 0].any()
    assert int(s3.prov_neg_age[0, 0]) == 0
    assert not s3.prov_neg_centroid[0, 0].any()

    # Colliding DRM slot 0 MUST be purged; unrelated orthogonal DRM slot 1 MUST survive!
    assert s3.drm_valid[0, 0].item() is False
    assert not s3.drm_protos[0, 0].any()
    assert s3.drm_strength[0, 0].item() == 0.0
    assert int(s3.drm_age[0, 0]) == 0
    assert s3.drm_valid[0, 1].item() is True

    # Verify zero contradiction across ALL live positive and live negative slots.
    live_pos = s3.recent_protos[0][s3.recent_valid[0]]
    live_neg = s3.drm_protos[0][s3.drm_valid[0]]
    assert float((live_pos @ live_neg.T).max().item()) < 0.72


def test_pr2g_drm_mining_rejects_collision_with_recent_and_long_positives():
    anchor = [1.0, 0.0, 0.0]
    pos_drift = [0.45, math.sqrt(1.0 - 0.45**2), 0.0]  # cos with anchor = 0.45
    # Candidate close to `pos_drift` (cos ~ 0.99 > 0.78) but far from `anchor` (cos ~ 0.45 <= 0.80)!
    near_pos = [0.46, math.sqrt(1.0 - 0.46**2), 0.0]
    distinct_neg = [0.0, 0.0, 1.0]

    # Admit `pos_drift` into recent AND long positive memory.
    s_pos = _call_writer(
        anchor=anchor,
        feat_hw=_unit_vec(pos_drift).view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), 12.0),
        occ_prob=0.90,
        pred_iou=0.90,
        admit_prob=0.90,
    )
    assert int(s_pos.recent_valid.sum()) == 1 and int(s_pos.long_valid.sum()) == 1

    # Attempt to mine `near_pos` as negative -> MUST be rejected against recent/long positive bank!
    s_after_recent = _call_writer(
        anchor=anchor,
        feat_hw=_unit_vec(near_pos).view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05,
        pred_iou=0.05,
        admit_prob=0.05,
        state=s_pos,
    )
    assert int(s_after_recent.prov_neg_valid.sum()) == 0
    assert int(s_after_recent.drm_valid.sum()) == 0

    # Clear recent (keep ONLY long positive) -> MUST STILL reject collision with `long_protos`!
    s_long_only = ob.clone_detached_tree(s_pos)
    s_long_only.recent_valid.zero_()
    s_long_only.recent_protos.zero_()
    s_after_long = _call_writer(
        anchor=anchor,
        feat_hw=_unit_vec(near_pos).view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05,
        pred_iou=0.05,
        admit_prob=0.05,
        state=s_long_only,
    )
    assert int(s_after_long.prov_neg_valid.sum()) == 0

    # Genuinely distinct distractor (`cos == 0` to anchor, recent, long) IS still mined cleanly!
    s_dist = _call_writer(
        anchor=anchor,
        feat_hw=_unit_vec(distinct_neg).view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05,
        pred_iou=0.05,
        admit_prob=0.05,
        state=s_pos,
    )
    assert int(s_dist.prov_neg_valid.sum()) == 1


def test_pr2g_v11_standalone_admission_veto_and_hard_fg_support():
    anchor = [1.0, 0.0, 0.0]
    feat = _unit_vec(anchor).view(1, 1, 3)
    fg_hi = torch.full((1, 1), 12.0)

    # 1. Astra-6.3 §3.4 exact case: p_vis=0.75, pred_iou=0.60, admit_prob=0.0 -> q=0.51.
    # Legacy admits to BOTH recent & long; v11 VETOES completely because admit_prob=0.0 < 0.35!
    s_leg = _call_writer(
        anchor=anchor, feat_hw=feat, mask_logits_hw=fg_hi,
        occ_prob=0.75, pred_iou=0.60, admit_prob=0.0, mode="pos_bank", objbank_v11_gates=False,
    )
    assert int(s_leg.recent_valid.sum()) == 1 and int(s_leg.long_valid.sum()) == 1

    s_v11_veto = _call_writer(
        anchor=anchor, feat_hw=feat, mask_logits_hw=fg_hi,
        occ_prob=0.75, pred_iou=0.60, admit_prob=0.0, mode="pos_bank", objbank_v11_gates=True,
    )
    assert int(s_v11_veto.recent_valid.sum()) == 0 and int(s_v11_veto.long_valid.sum()) == 0

    # 2. Boundary checks for every standalone threshold (recent vs long)
    cases = [
        # (occ, iou, adm, expect_recent, expect_long)
        (0.549, 0.90, 0.90, 0, 0),  # p_vis below recent 0.55
        (0.90, 0.399, 0.90, 0, 0),  # pred_iou below recent 0.40
        (0.90, 0.90, 0.349, 0, 0),  # admit_prob below recent 0.35
        (0.551, 0.401, 0.351, 1, 0),  # clears recent floor (`q = 0.4485 >= 0.42`), below long
        (0.699, 0.90, 0.90, 1, 0),  # p_vis below long 0.70
        (0.90, 0.549, 0.90, 1, 0),  # pred_iou below long 0.55
        (0.90, 0.90, 0.499, 1, 0),  # admit_prob below long 0.50
        (0.701, 0.551, 0.501, 1, 1),  # clears long floor (`q = 0.5985 >= 0.50`)
    ]
    for occ, iou, adm, exp_r, exp_l in cases:
        st = _call_writer(
            anchor=anchor, feat_hw=feat, mask_logits_hw=fg_hi,
            occ_prob=occ, pred_iou=iou, admit_prob=adm, mode="pos_bank", objbank_v11_gates=True,
        )
        assert (int(st.recent_valid.sum()), int(st.long_valid.sum())) == (exp_r, exp_l), (
            f"Failed boundary case occ={occ}, iou={iou}, adm={adm}"
        )

    # 3. Diffuse background prediction (64x64 uniform p=1e-4 -> fg_mass=0.4096 > 1e-3, ZERO pixels > 0.5)
    diffuse_logits = torch.full((64, 64), -9.21024)  # sigmoid ~ 1e-4
    feat_64 = _unit_vec(anchor).view(1, 1, 3).expand(64, 64, 3).contiguous()
    s_leg_diff = _call_writer(
        anchor=anchor, feat_hw=feat_64, mask_logits_hw=diffuse_logits,
        occ_prob=0.95, pred_iou=0.95, admit_prob=0.95, mode="pos_bank", objbank_v11_gates=False,
    )
    assert int(s_leg_diff.recent_valid.sum()) == 1  # legacy fooled by diffuse mass

    s_v11_diff = _call_writer(
        anchor=anchor, feat_hw=feat_64, mask_logits_hw=diffuse_logits,
        occ_prob=0.95, pred_iou=0.95, admit_prob=0.95, mode="pos_bank", objbank_v11_gates=True,
    )
    assert int(s_v11_diff.recent_valid.sum()) == 0 and int(s_v11_diff.long_valid.sum()) == 0


def test_pr2g_v11_safe_drm_mining_fg_gate_dilation_confirm3_decay_and_zero_prov_weight():
    anchor = [1.0, 0.0, 0.0]
    dist_vec = [0.0, 1.0, 0.0]  # orthogonal distractor

    # Build a 9x9 stride-16 grid with target FG at center (4, 4).
    Hp, Wp = 9, 9
    feat = torch.zeros(Hp, Wp, 3)
    feat[:] = _unit_vec(anchor)
    ml_fg = torch.full((Hp, Wp), -12.0)
    ml_fg[4, 4] = 12.0  # 1 hard FG patch at center (`fg_mass = 1.0 >= 0.25`)

    # 1. Absent frame (`occ_p = 0.20 < 0.60`): v11 MUST NOT mine negatives even with strong s_pos background!
    feat_far = feat.clone()
    feat_far[0, 0] = _unit_vec(dist_vec)
    sp_far = torch.zeros(Hp, Wp)
    sp_far[0, 0] = 0.90
    s_abs = _call_writer(
        anchor=anchor, feat_hw=feat_far, mask_logits_hw=torch.full((Hp, Wp), -12.0),
        occ_prob=0.20, pred_iou=0.10, admit_prob=0.10, s_pos_hw=sp_far, objbank_v11_gates=True,
    )
    assert int(s_abs.prov_neg_valid.sum()) == 0 and int(s_abs.drm_valid.sum()) == 0

    # 2. Confident FG at (4, 4), lookalike INSIDE 5x5 dilation halo at (6, 6) (`|6-4|=2 <= 2`):
    #    5x5 dilation MUST exclude (6, 6) -> ZERO negatives mined!
    feat_halo = feat.clone()
    feat_halo[6, 6] = _unit_vec(dist_vec)
    sp_halo = torch.zeros(Hp, Wp)
    sp_halo[6, 6] = 0.90
    s_halo = _call_writer(
        anchor=anchor, feat_hw=feat_halo, mask_logits_hw=ml_fg,
        occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=sp_halo, objbank_v11_gates=True,
    )
    assert int(s_halo.prov_neg_valid.sum()) == 0 and int(s_halo.drm_valid.sum()) == 0

    # 3. Confident FG at (4, 4), lookalike OUTSIDE 5x5 halo at (0, 0) (`|0-4|=4 > 2`):
    #    Requires `min_confirm_obs = 3` observations to promote to DRM!
    st = None
    for obs in (1, 2, 3):
        st = _call_writer(
            anchor=anchor, feat_hw=feat_far, mask_logits_hw=ml_fg,
            occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=sp_far, state=st, objbank_v11_gates=True,
        )
        if obs < 3:
            assert int(st.prov_neg_valid.sum()) == 1
            assert int(st.prov_neg_count[0, 0]) == obs
            assert int(st.drm_valid.sum()) == 0
        else:
            assert int(st.prov_neg_valid.sum()) == 0
            assert int(st.drm_valid.sum()) == 1
            assert st.drm_strength[0, 0].item() == pytest.approx(1.0)

    # 4. Next frame without reinforcement: `drm_decay` defaults to 0.90 under v11 (vs 0.96 legacy).
    st_next = _call_writer(
        anchor=anchor, feat_hw=feat, mask_logits_hw=ml_fg,
        occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=torch.zeros(Hp, Wp),
        state=st, objbank_v11_gates=True,
    )
    assert st_next.drm_strength[0, 0].item() == pytest.approx(0.90, abs=1e-6)

    # Tunable `drm_decay` override works too.
    st_custom = _call_writer(
        anchor=anchor, feat_hw=feat, mask_logits_hw=ml_fg,
        occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=torch.zeros(Hp, Wp),
        state=st, objbank_v11_gates=True, drm_decay=0.80,
    )
    assert st_custom.drm_strength[0, 0].item() == pytest.approx(0.80, abs=1e-6)

    # 5. Reader with `objbank_v11_gates=True` sets `prov_neg_weight=0.0` and makes provisional negatives
    #    100% invisible to BOTH `_unit_margin` AND cross-attention (bit-exact vs empty negative bank!).
    branch = ob.RevisedTBank1MidBranch(16, mode="pos_drm_presence", d_bank=16, objbank_v11_gates=True)
    assert branch.prov_neg_weight == 0.0
    with torch.no_grad():
        branch.w_out.weight.normal_(std=0.05)
    x = torch.randn(1, 2, 2, 2, 16)
    pm = torch.ones(1, 1, 2, 2)
    empty_st = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=16)
    empty_st.prompt_proto[0, 0, 0] = 1.0
    empty_st.prompt_valid[0, 0] = True
    prov_st = ob.clone_detached_tree(empty_st)
    prov_st.prov_neg_protos[0, 0, 1] = 1.0
    prov_st.prov_neg_valid[0, 0] = True
    out_empty = branch(x, pm, bank_state=empty_st)
    out_prov = branch(x, pm, bank_state=prov_st)
    for k in ("delta_x_bk", "s_pos_map", "s_neg_map", "reid_margin_map"):
        _exact(out_empty[k], out_prov[k])


@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
@torch.inference_mode()
def test_pr2g_v11_model_config_wiring_and_g1_parity(mode):
    base = _model(mode)
    cfg = replace(base.config, objbank_v11_gates=True)
    m = models.CorrHyena4DV3(cfg).eval()
    assert m.mid_corr_block.objbank_mid.objbank_v11_gates is True
    assert m.mid_corr_block.objbank_mid.prov_neg_weight == 0.0

    # Step-0 zero-conv identity still holds with v11 gates enabled.
    frames, pm = _video()
    x, p = frames[:4].float()[None] / 255, pm[:1][None]
    out_eager = m(x, p, update_objbank_state=True, objbank_update_last_n=1)
    assert out_eager["objbank_next_state"].global_frame_step.item() == 1
    g1.patch_walnut_h4k4_g1_fusions(m)
    out_g1 = m(x, p, update_objbank_state=True, objbank_update_last_n=1)
    _exact(out_eager["mask_logits"], out_g1["mask_logits"])
    _exact(out_eager["objbank_next_state"], out_g1["objbank_next_state"])


# =============================================================================
# 4. Matched 4k `A0 vs A1b` `v294` Screen Specs
# =============================================================================


def test_pr2g_matched_4k_v294_screen_specs_parity(tmp_path):
    launcher = runpy.run_path(str(ROOT / "scripts/run_vos_study.py"))
    parser = train_vos.build_vos_arg_parser()
    spec_dir = ROOT / "results_vos/specs"
    a0_path = spec_dir / "pr2g_screen4k_v294_a0_control.json"
    a1b_path = spec_dir / "pr2g_screen4k_v294_a1b_pos_bank.json"
    assert a0_path.is_file() and a1b_path.is_file()

    parsed = {}
    runs_by_arm = {}
    for arm, path in (("a0", a0_path), ("a1b", a1b_path)):
        _, runs = launcher["load_custom_spec_file"](path, 0)
        assert len(runs) == 1
        run = runs[0]
        runs_by_arm[arm] = run
        cmd = launcher["build_torchrun_command"](
            run,
            output_dir=tmp_path,
            train_manifest=run.train_manifest,
            val_manifest=str(launcher["DEFAULT_VAL_MANIFEST"]),
        )
        args = parser.parse_args(cmd[cmd.index("--run-name") :])
        parsed[arm] = args

        fork = gh.read_and_validate_fork_manifest(args.resume_from_fork, expected_world_size=8)
        assert fork.fork_step == 179817
        assert args.steps == args.fork_retarget_total_steps == 183817
        assert args.seed == 1414
        assert args.fork_reset_ema is True
        assert round(args.wsd_decay_frac * args.steps) == 4000
        assert round(args.fp8_bf16_cooldown_frac * args.steps) == 2000
        assert float(args.gmoe_bias_freeze_frac) == pytest.approx(0.995)
        assert (args.chunk_carry_frac, args.chunk_carry_len, args.chunk_carry_frontier, args.chunk_carry_occ_prob) == (
            0.15, 3, 4, 0.0,
        )
        assert args.empty_logit_cooldown_floor == pytest.approx(0.22)
        assert json.loads(args.loss_kwargs)["joint_empty_cooldown_floor"] == pytest.approx(0.10)
        assert args.graft_phase1_freeze_steps == 0
        assert args.graft_cooldown_steps == 4000
        assert args.graft_donor_lr_scale == pytest.approx(1.0)
        assert args.graft_donor_router_lr_scale == pytest.approx(1.0)
        assert args.graft_decouple_router_freeze is True
        for mpath, t in [(args.train_manifest, 8), (args.t16_manifest, 16), (args.long_window_manifest, 16)]:
            assert Path(mpath) == DATA / f"train_manifest_v17_t{t}_native1024_v294_hd3d.json"

    # Arm-specific assertions
    a0, a1b = parsed["a0"], parsed["a1b"]
    assert a0.objbank_mode == "none" and a0.fork_allow_graft is False and a0.objbank_writer_aux_weight == 0.0
    assert a0.objbank_v11_gates is False
    assert runs_by_arm["a0"].model_kwargs.get("objbank_mode") == "none"

    assert a1b.objbank_mode == "pos_bank" and a1b.fork_allow_graft is True
    assert a1b.objbank_writer_aux_weight == pytest.approx(0.10)
    assert a1b.objbank_v11_gates is True
    assert runs_by_arm["a1b"].model_kwargs.get("objbank_mode") == "pos_bank"
    assert runs_by_arm["a1b"].model_kwargs.get("objbank_v11_gates") is True

    # Verify exact 4,000-step donor & router LR + freeze parity between parsed A0 and A1b!
    sched_a0 = gh.make_graft_schedule(a0, 179817, a0.steps, False)
    sched_a1b = gh.make_graft_schedule(a1b, 179817, a1b.steps, False)
    assert sched_a0 is None and sched_a1b is not None

    a0_latched = False
    for step in range(179818, 183818):
        progress = float(step - 1) / float(a0.steps)
        ext_freeze = progress >= float(a0.gmoe_bias_freeze_frac)
        scale_a0 = lr_multiplier(
            step - 1, a0.steps, 2297, float(a0.min_lr_ratio),
            schedule=str(a0.lr_schedule), wsd_decay_frac=float(a0.wsd_decay_frac),
            wsd_decay_type=str(a0.wsd_decay_type),
        )
        a0_latched |= ext_freeze
        router_a0 = 0.0 if a0_latched else scale_a0

        info_a1b = sched_a1b.compute_step_factors(step, external_cooldown_freeze=ext_freeze)
        assert info_a1b["donor_lr_mult"] == pytest.approx(scale_a0, rel=0.0, abs=1e-15)
        assert info_a1b["router_lr_mult"] == pytest.approx(router_a0, rel=0.0, abs=1e-15)
        assert info_a1b["freeze_router_now"] == a0_latched


# =============================================================================
# 5. Urgent PR-2F Audit Regressions (U-FV3-88, 92, 97, 99, 100, 101 + Multi-Run + DRM)
# =============================================================================


@pytest.mark.parametrize(
    "mask_kind",
    ["none", "bool_ones", "float_zeros"],
)
@pytest.mark.parametrize("cloned", [False, True])
def test_pr2g_ufv3_99_dense_5d_kv_reused_by_gridless_causal_query(mask_kind, cloned):
    """P0 U-FV3-99: Dense 5D KV reused by a flat/gridless causal query MUST keep strict token causality."""
    torch.manual_seed(99)
    producer = _block(3).mixer
    consumer = a3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, asym_kv_pool=False, asym_kv_topk_k=0, backend="pytorch",
    )
    x_5d = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    # Dense 5D fallback (no salience_map): geometry=((4, 2, 2), 0, 1, 0), v0_layout="dense"
    _, (k, v) = producer(x_5d, is_causal=True, return_kv=True)
    assert k._topk_geometry == ((4, 2, 2), 0, 1, 0) and k.v0_layout == "dense"
    kv = (k.clone(), v.clone()) if cloned else (k, v)

    attn_mask = None
    if mask_kind == "bool_ones":
        attn_mask = torch.ones(16, 16, dtype=torch.bool)
    elif mask_kind == "float_zeros":
        attn_mask = torch.zeros(16, 16, dtype=x_5d.dtype)

    x_flat = x_5d.reshape(1, 16, 16)
    y = consumer(x_flat, is_causal=True, external_kv=kv, attn_mask=attn_mask)
    # Strict token causality: token t MUST have ZERO gradient wrt ANY future token > t
    # (including within frame 0 where PR-2F leaked 0.2234 via frame causality!).
    for tok in (0, 1, 2, 3, 4, 7, 11, 14):
        grad, = torch.autograd.grad(y[:, tok].sum(), x_5d, retain_graph=True)
        fut = grad.reshape(1, 16, 16)[:, tok + 1 :]
        assert float(fut.abs().max().item()) == 0.0, f"future-token leak at tok={tok}"

    # Packed TopK KV passed into a gridless causal query MUST be rejected (no frame grid).
    _, (k_pk, v_pk) = producer(x_5d, is_causal=True, salience_map=x_5d[..., 0], return_kv=True)
    with pytest.raises(ValueError, match="grid or prefix"):
        consumer(x_flat, is_causal=True, external_kv=(k_pk, v_pk), attn_mask=attn_mask)


@pytest.mark.parametrize("mask", [None, torch.ones(16, 16, dtype=torch.bool)])
def test_pr2g_ufv3_92_equal_width_packed_kv_non_topk_consumer_and_v0_resid(mask):
    """P0 U-FV3-92 residual: Cloned equal-width packed KV & v0_resid on non-TopK consumers cannot leak."""
    torch.manual_seed(92)
    producer = _block(3).mixer
    non_topk = a3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, asym_kv_pool=False, asym_kv_topk_k=0, backend="pytorch",
    )
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (k, v) = producer(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert k.size(1) == v.size(1) == 16
    assert k._topk_geometry == ((4, 2, 2), 0, 2, 3) and v.v0_layout == "packed_topk"

    # Cloned / detached / cast copies preserve `_TaggedKVTensor` layout metadata safely.
    for pair in (
        (k.clone(), v.clone()),
        (k.contiguous(), v.contiguous()),
        (k.to(torch.float32), v.to(torch.float32)),
    ):
        assert pair[0]._topk_geometry == ((4, 2, 2), 0, 2, 3)
        assert pair[1].v0_layout == "packed_topk"
        y = non_topk(x, is_causal=True, external_kv=pair, attn_mask=mask)
        _check_future(y, x)

    # Explicitly stripped untagged equal-width KV MUST be rejected even on a non-TopK consumer!
    k_raw = k.as_subclass(torch.Tensor).clone()
    v_raw = v.as_subclass(torch.Tensor).clone()
    assert getattr(k_raw, "_topk_geometry", None) is None and getattr(v_raw, "v0_layout", None) is None
    with pytest.raises(ValueError, match="geometry"):
        non_topk(x, is_causal=True, external_kv=(k_raw, v_raw), attn_mask=mask)

    # Copied equal-width packed `v.clone()` as `v0_resid` MUST be rejected on non-TopK consumer!
    for v_res in (v, v.clone(), v.detach().clone()):
        with pytest.raises(ValueError, match="packed_topk"):
            non_topk(x, is_causal=True, v0_resid=v_res, attn_mask=mask)
        # On a matching TopK consumer, `v.clone()` works with ZERO future-frame leak.
        y_ok = producer(x, is_causal=True, salience_map=x[..., 0], v0_resid=v_res)
        _check_future(y_ok, x)

    # Mismatched TopK geometry on cloned `v0_resid` MUST raise `ValueError("geometry")`.
    v_bad = v.clone()
    v_bad._topk_geometry = ((4, 2, 2), 0, 2, 2)
    with pytest.raises(ValueError, match="geometry"):
        producer(x, is_causal=True, salience_map=x[..., 0], v0_resid=v_bad)


def test_pr2g_ufv3_100_transactional_quota_complete_staging_and_zero_remaining():
    """P1 U-FV3-100: Exhausted cap, unstaged commit, duplicate draw, and staged prefetch race."""
    ds = _Recording()

    # 1. Exhausted quota (remaining == 0) cannot bypass checks or advance sampler cursor.
    pool_zero = _pool(ds, 2)
    assert pool_zero.try_consume_domain("sav_long") and pool_zero.try_consume_domain("sav_long")
    assert pool_zero._rem_cap == [0]
    stream_z = _stream(ds, quota_pool=pool_zero)
    stream_z.begin_step(1)
    with pytest.raises(RuntimeError, match="quota exhausted"):
        stream_z.draw(0, 2, CPU)
    assert not stream_z.pending and stream_z.samplers[0].state_dict()["cursor"] == 0

    # 2. Partial staging rejects `finish_step(False)` cleanly without advancing cursor or corrupting ckpt!
    pool = _pool(ds, 4)
    stream = _stream(ds, quota_pool=pool)
    stream.begin_step(1)
    b0, _ = stream.draw(0, 2, CPU)
    b1, _ = stream.draw(1, 2, CPU)
    assert pool._rem_cap == [0] and pool._committed_rem_cap == [4] and pool._drawn == [4]
    # Duplicate draw on same micro rejected without leaking reservation.
    with pytest.raises(RuntimeError, match="already pending"):
        stream.draw(0, 2, CPU)
    stream.stage(0, b0.prompt_mask, {})
    # Missing stage(1) -> MUST refuse commit and leave cursor at 0!
    with pytest.raises(RuntimeError, match="staged"):
        stream.finish_step(False)
    assert stream.cursor == 0 and pool._committed_rem_cap == [4] and pool._rem_cap == [0]
    # Rollback refunds all 4 reserved units cleanly and produces a restorable checkpoint!
    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [4] and pool._drawn == [0]
    assert not stream.pending and all(s.state_dict()["cursor"] == 0 for s in stream.samplers.values())
    saved = stream.state_dict()
    _stream(ds, quota_pool=pool).load_state_dict(saved)

    # 3. Abandoned pending step auto-refunds on next `begin_step` (zero reservation leak).
    stream.begin_step(1)
    stream.draw(0, 2, CPU)
    assert pool._rem_cap == [2] and pool._drawn == [2]
    stream.begin_step(2)
    assert pool._rem_cap == pool._committed_rem_cap == [4] and pool._drawn == [0]

    # 4. Staged prefetch race cannot undercharge total consumption.
    pool_race = _pool(ds, 5)
    stream_r = _stream(ds, quota_pool=pool_race)
    stream_r.begin_step(1)
    br, _ = stream_r.draw(0, 3, CPU)
    stream_r.stage(0, br.prompt_mask, {})
    assert pool_race.try_consume_domain("sav_long")
    assert pool_race.try_consume_domain("sav_long")
    assert not pool_race.try_consume_domain("sav_long")  # 3 reserved + 2 prefetched == cap 5!
    stream_r.finish_step(False)
    assert stream_r.cursor == 1 and pool_race._drawn == [5]
    assert pool_race._rem_cap == pool_race._committed_rem_cap == [0]


def test_pr2g_ufv3_101_stride_overlap_validation():
    """P1 U-FV3-101: Permit singleton zero-stride `(0, 1)`, reject overlapping `(1, 1)` & expanded `(0, 1)`."""
    # Direct helper checks
    assert gh._has_internal_storage_overlap(torch.as_strided(torch.ones(4), (1, 4), (0, 1))) is False
    assert gh._has_internal_storage_overlap(torch.as_strided(torch.ones(16), (2, 2), (4, 1))) is False
    assert gh._has_internal_storage_overlap(torch.as_strided(torch.ones(16), (2, 2), (2, 3))) is False
    assert gh._has_internal_storage_overlap(torch.as_strided(torch.ones(3), (2, 2), (1, 1))) is True
    assert gh._has_internal_storage_overlap(torch.ones(1, 2).expand(2, 2)) is True

    # Full `validate_donor_optimizer_state_dict` integration check
    p_sing = torch.nn.Parameter(torch.ones(1, 4))
    p_mat = torch.nn.Parameter(torch.ones(2, 2))
    opt = torch.optim.AdamW([{"params": [p_sing, p_mat], "lr": 1e-3, "group_name": "aux_norms"}])
    for p in (p_sing, p_mat):
        p.grad = torch.ones_like(p)
    opt.step()

    model = torch.nn.Module()
    model.register_parameter("p_sing", p_sing)
    model.register_parameter("p_mat", p_mat)
    manifest = gh.build_optimizer_identity_manifest(opt, model, rank=0, world_size=1)
    base_sd = {
        "param_groups": [dict(g) for g in opt.state_dict()["param_groups"]],
        "state": {k: {mk: (mv.clone() if isinstance(mv, torch.Tensor) else mv) for mk, mv in v.items()}
                  for k, v in opt.state_dict()["state"].items()},
    }

    # Safe singleton stride `(0, 1)` MUST be accepted!
    sd_singleton = {
        "param_groups": [dict(g) for g in base_sd["param_groups"]],
        "state": {k: dict(v) for k, v in base_sd["state"].items()},
    }
    sd_singleton["state"][0]["exp_avg"] = torch.as_strided(torch.ones(4), (1, 4), (0, 1))
    sd_singleton["state"][0]["exp_avg_sq"] = torch.as_strided(torch.ones(4), (1, 4), (0, 1))
    gh.validate_donor_optimizer_state_dict(
        opt, {"root": sd_singleton}, donor_manifest=manifest, current_manifest=manifest,
    )

    # Overlapping `(2, 2)` stride `(1, 1)` MUST be rejected!
    sd_overlap = {
        "param_groups": [dict(g) for g in base_sd["param_groups"]],
        "state": {k: dict(v) for k, v in base_sd["state"].items()},
    }
    sd_overlap["state"][1]["exp_avg"] = torch.as_strided(torch.ones(3), (2, 2), (1, 1))
    with pytest.raises(ValueError, match="Overlapping"):
        gh.validate_donor_optimizer_state_dict(
            opt, {"root": sd_overlap}, donor_manifest=manifest, current_manifest=manifest,
        )

    # Expanded non-singleton `(2, 2)` stride `(0, 1)` MUST be rejected!
    sd_expand = {
        "param_groups": [dict(g) for g in base_sd["param_groups"]],
        "state": {k: dict(v) for k, v in base_sd["state"].items()},
    }
    sd_expand["state"][1]["exp_avg_sq"] = torch.ones(1, 2).expand(2, 2)
    with pytest.raises(ValueError, match="Overlapping"):
        gh.validate_donor_optimizer_state_dict(
            opt, {"root": sd_expand}, donor_manifest=manifest, current_manifest=manifest,
        )
    # Sanity: clean baseline passes.
    gh.validate_donor_optimizer_state_dict(
        opt, {"root": base_sd}, donor_manifest=manifest, current_manifest=manifest,
    )


@pytest.mark.parametrize("stage_fail", ["unpack", "lookup", "occlude", "bank_rows"])
def test_pr2g_ufv3_97_residual_atomic_rollback_across_all_draw_stages(monkeypatch, stage_fail):
    """P1 U-FV3-97 residual: Any post-read failure rolls back sampler cursor, pending, and quota."""
    ds = _Recording(length=48)
    pool = _pool(ds, 8)
    mode = "pos_bank" if stage_fail == "bank_rows" else "none"
    stream = _stream(ds, mode=mode, quota_pool=pool)

    # Advance chunk 0 when testing chunk-1-only occlusion or bank continuation.
    if stage_fail in ("occlude", "bank_rows"):
        stream.begin_step(1)
        b0, _ = stream.draw(0, 2, CPU)
        out0 = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")} if mode == "pos_bank" else {}
        stream.stage(0, b0.prompt_mask, out0)
        stream.finish_step(False)

    step_num = 2 if stage_fail in ("occlude", "bank_rows") else 1
    stream.begin_step(step_num)
    sampler = stream.samplers.setdefault(0, stream._make_sampler(0, 2))
    before_sampler = sampler.state_dict()
    rem_before = list(pool._rem_cap)
    comm_before = list(pool._committed_rem_cap)
    drawn_before = list(pool._drawn)

    def _boom(*args, **kwargs):
        raise RuntimeError(f"injected {stage_fail} failure")

    with monkeypatch.context() as mp:
        if stage_fail == "unpack":
            mp.setattr(vos_data, "unpack_bitmasks_torch", _boom)
        elif stage_fail == "lookup":
            mp.setattr(stream.manager, "lookup_incoming", _boom)
        elif stage_fail == "occlude":
            mp.setattr(stream, "_occlude", _boom)
        elif stage_fail == "bank_rows":
            mp.setattr(gh, "_map_bank_rows", _boom)
        with pytest.raises(RuntimeError, match=f"injected {stage_fail} failure"):
            stream.draw(0, 2, CPU, occ_aug_prob=1.0 if stage_fail == "occlude" else 0.0)

    assert sampler.state_dict() == before_sampler
    assert not stream.pending
    assert pool._rem_cap == rem_before
    assert pool._committed_rem_cap == comm_before
    assert pool._drawn == drawn_before

    # Retry succeeds cleanly with identical geometry and commits.
    b_ok, _ = stream.draw(0, 2, CPU, occ_aug_prob=1.0 if stage_fail == "occlude" else 0.0)
    out_ok = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")} if mode == "pos_bank" else {}
    stream.stage(0, b_ok.prompt_mask, out_ok)
    stream.finish_step(False)
    assert stream.cursor == step_num


@pytest.mark.parametrize(
    "mut_name,kwargs_mut",
    [
        ("total_steps", dict(total_steps=184000)),
        ("min_lr_ratio", dict(min_lr_ratio=0.05)),
        ("router_freeze_decouple", dict(router_freeze_policy=(False, 0.995, True, False))),
        ("router_freeze_frac", dict(router_freeze_policy=(True, 0.90, True, False))),
        ("router_freeze_latched", dict(router_freeze_policy=(True, 0.995, True, True))),
    ],
)
def test_pr2g_ufv3_88_residual_rank_signature_post_retarget_duration_floor_and_policy(
    monkeypatch, mut_name, kwargs_mut,
):
    """P1 U-FV3-88 residual: Rank signature includes resolved duration, LR floor, and router freeze policy."""
    base_args = SimpleNamespace(
        graft_donor_lr_scale=1.0,
        graft_donor_router_lr_scale=1.0,
        graft_phase1_freeze_steps=0,
        graft_cooldown_steps=4000,
        graft_decouple_router_freeze=True,
        min_lr_ratio=0.015,
        steps=183817,
    )
    base_policy = (True, 0.995, True, False)
    sig_r0 = train_vos._graft_schedule_signature(
        179817, base_args, total_steps=183817, router_freeze_policy=base_policy,
    )
    peer_args = SimpleNamespace(**{**vars(base_args), **(
        {"min_lr_ratio": kwargs_mut["min_lr_ratio"]} if "min_lr_ratio" in kwargs_mut else {}
    )})
    sig_r1 = train_vos._graft_schedule_signature(
        179817,
        peer_args,
        total_steps=kwargs_mut.get("total_steps", 183817),
        router_freeze_policy=kwargs_mut.get("router_freeze_policy", base_policy),
    )
    assert sig_r0 != sig_r1, f"signature failed to distinguish {mut_name}"

    monkeypatch.setattr(train_vos.dist, "is_available", lambda: True)
    monkeypatch.setattr(train_vos.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train_vos.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        train_vos.dist,
        "all_gather_object",
        lambda out, sig: out.__setitem__(slice(None), [sig, (*sig[:-1], sig_r1)]),
    )
    with pytest.raises(RuntimeError, match="graft schedule"):
        train_vos._assert_uniform_fork_optimizer_leaves(
            SimpleNamespace(is_distributed=True, world_size=2),
            ["graft_opt"],
            [],
            graft_schedule=sig_r0,
        )


@pytest.mark.parametrize("aux_opt_cls", [torch.optim.AdamW, CautiousAdamW])
@pytest.mark.parametrize("freeze_via", ["external_cooldown", "zero_router_lr_scale"])
def test_pr2g_unified_router_freeze_adamw_cautious_adamw_and_gmoe_shadow(aux_opt_cls, freeze_via):
    """P1 Item 7: Gate AdamW/CautiousAdamW router moments, route_bias, and EMA/SWA shadows together."""
    p_router = torch.nn.Parameter(torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float32))
    p_norm = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
    groups = [
        {"params": [p_router], "lr": 1e-3, "weight_decay": 0.01, "group_name": "aux_router"},
        {"params": [p_norm], "lr": 1e-3, "weight_decay": 0.0, "group_name": "aux_norms"},
    ]
    aux_opt = aux_opt_cls(groups, lr=1e-3)
    part = SimpleNamespace(matrix_params=[])
    hyb = HybridOptimizer(
        matrix_opt=None, aux_opt=aux_opt, partition=part, sharding=None, shard_optimizer=False,
    )

    # Warm up 1 step so both params have live moments (`step == 1`).
    p_router.grad = torch.full_like(p_router, 0.3)
    p_norm.grad = torch.full_like(p_norm, 0.4)
    hyb.step()
    assert int(aux_opt.state[p_router]["step"]) == 1 and int(aux_opt.state[p_norm]["step"]) == 1

    # Mock GMoE layer + `_GMoEBufferShadow` with BOTH EMA & SWA shadows.
    mock_layer = SimpleNamespace(
        route_bias=torch.tensor([0.1, -0.1]),
        b_bg=torch.tensor([0.5]),
        c_fg=torch.tensor([0.2]),
    )
    mock_ema = SimpleNamespace(
        shadows={0.9: []},
        swa_shadows={"swa": []},
        swa_counts={"swa": 0},
        update_every=1,
        num_updates=1,
    )
    shadow = train_vos._GMoEBufferShadow(mock_ema, [mock_layer], keep_live_route_bias=True, keep_live_only_when_frozen=True)

    # Snapshot router weights, optimizer moments, and `route_bias` shadows BEFORE frozen step.
    r_w0 = p_router.detach().clone()
    r_m0 = aux_opt.state[p_router]["exp_avg"].detach().clone()
    r_v0 = aux_opt.state[p_router]["exp_avg_sq"].detach().clone()
    r_s0 = int(aux_opt.state[p_router]["step"])
    rb_ema0 = shadow.shadows[0.9][0].clone()
    rb_swa0 = shadow.swa_shadows["swa"][0].clone()
    bbg_ema0 = shadow.shadows[0.9][1].clone()

    ctrl = gh.GraftScheduleController(
        gh.GraftPhaseScheduleConfig(
            fork_step=100,
            added_steps=100,
            phase1_freeze_steps=0,
            cooldown_steps=100,
            donor_lr_scale=1.0,
            donor_router_lr_scale=0.0 if freeze_via == "zero_router_lr_scale" else 1.0,
            decouple_router_freeze=True,
        )
    )
    info = ctrl.apply_to_optimizer(
        hyb,
        150,
        external_cooldown_freeze=(freeze_via == "external_cooldown"),
        gmoe_buf_shadow=shadow,
    )
    assert info["freeze_router_now"] is True
    assert info["router_update_enabled"] is False
    assert info["router_lr_mult"] == 0.0
    assert hyb.router_update_enabled is False
    assert shadow.should_keep_live_route_bias() is True

    # Step optimizer with NON-ZERO router & norm grads -> router moments & weights MUST NOT MOVE!
    p_router.grad = torch.full_like(p_router, 2.5)
    p_norm.grad = torch.full_like(p_norm, 0.5)
    n_w0 = p_norm.detach().clone()
    hyb.step()
    _exact(p_router.detach(), r_w0)
    _exact(aux_opt.state[p_router]["exp_avg"], r_m0)
    _exact(aux_opt.state[p_router]["exp_avg_sq"], r_v0)
    assert int(aux_opt.state[p_router]["step"]) == r_s0
    # Non-router donor parameter STILL updated!
    assert int(aux_opt.state[p_norm]["step"]) == 2
    assert not torch.equal(p_norm.detach(), n_w0)

    # Sync GMoE shadow with `skip_route_bias=True`: `route_bias` EMA & SWA stay frozen while `b_bg` updates!
    mock_layer.route_bias.add_(5.0)
    mock_layer.b_bg.add_(3.0)
    mock_ema.swa_counts["swa"] = 1
    shadow.sync_step(2, skip_route_bias=not info["router_update_enabled"])
    _exact(shadow.shadows[0.9][0], rb_ema0)
    _exact(shadow.swa_shadows["swa"][0], rb_swa0)
    assert not torch.equal(shadow.shadows[0.9][1], bbg_ema0)

    # With `skip_route_bias=False` (unfrozen), `route_bias` EMA & SWA DO update.
    mock_ema.swa_counts["swa"] = 2
    shadow.sync_step(3, skip_route_bias=False)
    assert not torch.equal(shadow.shadows[0.9][0], rb_ema0)
    assert not torch.equal(shadow.swa_shadows["swa"][0], rb_swa0)


def test_pr2g_multirun_recording_first_sampling_equal_weight_pinned_prompt_and_ckpt_validation():
    """P1 Item 8: Recording-first multi-run sampling preserves recording weights, pins prompt, validates offsets."""
    # Recording 0: TWO valid contiguous runs separated by a gap (`[0..25]` and `[26..53]`).
    ts_two = np.concatenate([np.arange(0, 26), np.arange(200, 228)])
    e0 = replace(_build_entry(ts_two, dataset_name="lvos_v2")[0], record_id=10, video="vid_two_runs")

    # Recording 1: ONE valid contiguous run (`[0..25]`).
    ts_one = np.arange(0, 26)
    e1 = replace(_build_entry(ts_one, dataset_name="lvos_v2")[0], record_id=20, video="vid_one_run")

    ds = _Recording()
    ds.entries = [e0, e1]
    stream = _stream(ds)
    assert len(stream.records) == 2
    assert stream.records[0].valid_runs == ((0, 26), (26, 28))
    assert stream.records[1].valid_runs == ((0, 26),)

    # Sample 2,000 episodes via sampler: recording 0 vs recording 1 MUST be ~50/50 (NOT 2:1!),
    # and within recording 0 BOTH valid runs MUST be sampled ~50/50 with pinned prompts & no gap crossing!
    sampler = stream._make_sampler(0, 1)
    rec_counts = Counter()
    run_starts_rec0 = Counter()
    for step in range(2000):
        rec, _, chunks = sampler._draw_episode(0, step, True)
        rec_counts[rec.obj_id] += 1
        p0 = chunks[0][0]
        if rec.obj_id == 10:
            run_starts_rec0[p0] += 1
            assert p0 in (0, 26)
            r_hi = 26 if p0 == 0 else 54
            for ch in chunks:
                assert ch[0] == p0
                assert all(p0 <= f < r_hi for f in ch)
                assert all(a < b for a, b in zip(ch, ch[1:]))
        else:
            assert p0 == 0
            for ch in chunks:
                assert ch[0] == 0 and all(0 <= f < 26 for f in ch)
    assert rec_counts[10] / 2000 == pytest.approx(0.50, abs=0.04)
    assert rec_counts[20] / 2000 == pytest.approx(0.50, abs=0.04)
    assert run_starts_rec0[0] > 350 and run_starts_rec0[26] > 350

    # Checkpoint `load_state_dict` MUST reject tampered/shifted absolute run offsets!
    _advance(stream, 1, batch_size=1)
    saved = stream.state_dict()
    ep = saved["samplers"][0]["state"]["active_episodes"][0]
    tampered_fixed = {
        **saved,
        "samplers": {
            0: {
                "batch_size": saved["samplers"][0]["batch_size"],
                "state": {
                    **saved["samplers"][0]["state"],
                    "active_episodes": {
                        0: {
                            **ep,
                            "chunks": [
                                [c[0] + 1, *c[1:]] for c in ep["chunks"]
                            ],
                        }
                    },
                },
            }
        },
    }
    with pytest.raises(ValueError, match="run offsets"):
        _stream(ds).load_state_dict(tampered_fixed)


def test_pr2g_drm_contradiction_symmetric_veto_on_candidate_reinforce_and_promote():
    """P1 Item 9: Reject candidate, reinforced `blended_d`, and promoted `blended_p` at >=0.72 to recent/long."""
    anchor = [1.0, 0.0, 0.0]
    # Live positive `pos_live` at cos=0.45 to anchor (well below 0.78 anchor cap).
    pos_live = _unit_vec([0.45, math.sqrt(1.0 - 0.45**2), 0.0])

    # 1. Candidate exactly at cos=0.73 to `pos_live` (and cos < 0.78 to anchor) -> VETOED on staging!
    # Construct unit vector with dot(cand, pos_live) = 0.73, orthogonal component along z.
    z = torch.tensor([0.0, 0.0, 1.0])
    cand_hit = _unit_vec((0.73 * pos_live + math.sqrt(1.0 - 0.73**2) * z).tolist())
    assert float(torch.dot(cand_hit, pos_live)) == pytest.approx(0.73, abs=1e-5)
    assert float(torch.dot(cand_hit, _unit_vec(anchor))) < 0.70

    for bank_kind in ("recent", "long"):
        st = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
        st.prompt_proto[0, 0].copy_(_unit_vec(anchor))
        st.prompt_valid[0, 0] = True
        if bank_kind == "recent":
            st.recent_protos[0, -1].copy_(pos_live)
            st.recent_valid[0, -1] = True
        else:
            st.long_protos[0, 0].copy_(pos_live)
            st.long_valid[0, 0] = True

        out = _call_writer(
            anchor=anchor,
            feat_hw=cand_hit.view(1, 1, 3),
            mask_logits_hw=torch.full((1, 1), -12.0),
            occ_prob=0.05, pred_iou=0.05, admit_prob=0.05, state=st,
        )
        assert int(out.prov_neg_valid.sum()) == 0 and int(out.drm_valid.sum()) == 0

    # 2. Normalization-amplified blend pushes BOTH `blended_d` (DRM reinforce) and `blended_p` (prov promote)
    #    above 0.72 to `pos_live` even though BOTH individual inputs are strictly < 0.72!
    #    With `v_old = 0.71*pos_live + a*z + b*w` and `v_new = 0.71*pos_live + a*z - b*w` (`b=0.28`):
    #    `dot(v_old, v_new) = 1 - 2*b^2 = 0.8432 >= 0.84`, while normalized blends exceed `0.72`!
    w_orth = _unit_vec([-pos_live[1].item(), pos_live[0].item(), 0.0])  # orthogonal to pos_live and z
    b_c = 0.28
    a_c = math.sqrt(1.0 - 0.71**2 - b_c**2)
    v_old = _unit_vec((0.71 * pos_live + a_c * z + b_c * w_orth).tolist())
    v_new = _unit_vec((0.71 * pos_live + a_c * z - b_c * w_orth).tolist())
    assert float(torch.dot(v_old, pos_live)) < 0.72 and float(torch.dot(v_new, pos_live)) < 0.72
    assert float(torch.dot(v_old, v_new)) >= 0.84
    blend_d = (0.8 * v_old + 0.2 * v_new)
    blend_d = blend_d / blend_d.norm()
    blend_p = (0.65 * v_old + 0.35 * v_new)
    blend_p = blend_p / blend_p.norm()
    assert float(torch.dot(blend_d, pos_live)) >= 0.72
    assert float(torch.dot(blend_p, pos_live)) >= 0.72

    # 2a. Confirmed DRM reinforcement VETOED when `blended_d @ pos_live >= 0.72`:
    st_drm = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
    st_drm.prompt_proto[0, 0].copy_(_unit_vec(anchor))
    st_drm.prompt_valid[0, 0] = True
    st_drm.recent_protos[0, -1].copy_(pos_live)
    st_drm.recent_valid[0, -1] = True
    st_drm.drm_protos[0, 0].copy_(v_old)
    st_drm.drm_strength[0, 0] = 0.60
    st_drm.drm_valid[0, 0] = True
    out_drm = _call_writer(
        anchor=anchor,
        feat_hw=v_new.view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05, pred_iou=0.05, admit_prob=0.05, state=st_drm,
    )
    # Strength decayed (0.60 * 0.96 = 0.576) and was NOT reinforced (+0.25); prototype unchanged!
    assert out_drm.drm_strength[0, 0].item() == pytest.approx(0.60 * 0.96, abs=1e-5)
    _exact(out_drm.drm_protos[0, 0], v_old)

    # 2b. Provisional promotion VETOED when `blended_p @ pos_live >= 0.72`:
    st_prov = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
    st_prov.prompt_proto[0, 0].copy_(_unit_vec(anchor))
    st_prov.prompt_valid[0, 0] = True
    st_prov.long_protos[0, 0].copy_(pos_live)
    st_prov.long_valid[0, 0] = True
    st_prov.prov_neg_protos[0, 0].copy_(v_old)
    st_prov.prov_neg_centroid[0, 0].zero_()
    st_prov.prov_neg_count[0, 0] = 1
    st_prov.prov_neg_valid[0, 0] = True
    out_prov = _call_writer(
        anchor=anchor,
        feat_hw=v_new.view(1, 1, 3),
        mask_logits_hw=torch.full((1, 1), -12.0),
        occ_prob=0.05, pred_iou=0.05, admit_prob=0.05, state=st_prov,
    )
    assert int(out_prov.drm_valid.sum()) == 0
    assert int(out_prov.prov_neg_count[0, 0]) == 1
    _exact(out_prov.prov_neg_protos[0, 0], v_old)


# =============================================================================
# 6. Spin-2 Astra-6.3 Audit Regression Tests (All 2 P0 + 8 P1 + 3 P2 Findings)
# =============================================================================


def test_pr2g_spin2_p0_1_kv_provenance_across_safe_transforms_and_gridless_reject():
    """Spin-2 P0 #1: Safe transforms preserve KV provenance; gridless & stripped equal-width KV reject."""
    torch.manual_seed(201)
    producer = _block(3).mixer
    non_topk = a3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, asym_kv_pool=False, asym_kv_topk_k=0, backend="pytorch",
    )
    x_5d = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    x_flat = x_5d.reshape(1, 16, 16)
    _, (k, v) = producer(x_5d, is_causal=True, salience_map=x_5d[..., 0], return_kv=True)
    assert k.size(1) == v.size(1) == 16

    transforms = [
        ("view_same", lambda t: t.view(t.shape)),
        ("reshape_same", lambda t: t.reshape(t.shape)),
        ("reshape_roundtrip", lambda t: t.reshape(1, 16, 16).reshape(t.shape)),
        ("double_transpose", lambda t: t.transpose(1, 2).transpose(1, 2)),
        ("double_transpose_contig", lambda t: t.transpose(1, 2).contiguous().transpose(1, 2)),
        ("double_permute", lambda t: t.permute(0, 2, 1, 3).permute(0, 2, 1, 3)),
        ("clone_kwarg", lambda t: torch.clone(input=t)),
        ("copy_shallow", lambda t: copy.copy(t)),
        ("copy_deep", lambda t: copy.deepcopy(t)),
    ]
    for name, fn in transforms:
        kt, vt = fn(k), fn(v)
        assert getattr(kt, "_topk_geometry", None) == ((4, 2, 2), 0, 2, 3), name
        assert getattr(vt, "v0_layout", None) == "packed_topk", name
        # 5D non-TopK consumer uses preserved frame causality -> 0.0 future-frame grad leak!
        y_5d = non_topk(x_5d, is_causal=True, external_kv=(kt, vt))
        _check_future(y_5d, x_5d)
        # Gridless causal consumer MUST reject packed KV (no 0.057792 leak!).
        with pytest.raises(ValueError, match="grid or prefix"):
            non_topk(x_flat, is_causal=True, external_kv=(kt, vt))
        # Non-TopK dense consumer MUST reject packed `v0_resid` (no 0.008752 leak!).
        with pytest.raises(ValueError, match="packed_topk"):
            non_topk(x_5d, is_causal=True, v0_resid=vt)
        with pytest.raises(ValueError, match="packed_topk"):
            non_topk(x_flat, is_causal=True, v0_resid=vt)

    # Scrambled layout (single transpose + reshape back to original shape) MUST be rejected!
    k_scram = k.transpose(1, 2).reshape(k.shape)
    v_scram = v.transpose(1, 2).reshape(v.shape)
    with pytest.raises(ValueError, match="canonical"):
        non_topk(x_5d, is_causal=True, external_kv=(k_scram, v_scram))
    with pytest.raises(ValueError, match="canonical"):
        non_topk(x_5d, is_causal=True, v0_resid=v_scram)

    # Explicitly stripped untagged equal-width KV & `v0_resid` MUST be rejected on BOTH 5D & gridless causal!
    for k_strip, v_strip in (
        (k.as_subclass(torch.Tensor).clone(), v.as_subclass(torch.Tensor).clone()),
        (k[:], v[:]),
        (k + 0.0, v + 0.0),
    ):
        with pytest.raises(ValueError, match="geometry"):
            non_topk(x_flat, is_causal=True, external_kv=(k_strip, v_strip))
        with pytest.raises(ValueError, match="geometry"):
            non_topk(x_5d, is_causal=True, external_kv=(k_strip, v_strip))
        with pytest.raises(ValueError, match="layout"):
            non_topk(x_flat, is_causal=True, v0_resid=v_strip)
        with pytest.raises(ValueError, match="layout"):
            non_topk(x_5d, is_causal=True, v0_resid=v_strip)


def test_pr2g_spin2_p2_torch_compile_fullgraph_tagged_kv():
    """Spin-2 P2 #1: `torch.compile(fullgraph=True, backend='eager')` succeeds cleanly on tagged KV."""
    torch.manual_seed(202)
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (k_e, v_e) = attn(x, is_causal=True, salience_map=x[..., 0], return_kv=True)

    def consume_fn(inp, kk, vv):
        return attn(inp, is_causal=True, external_kv=(kk, vv))

    def pipeline_fn(inp):
        y1, (kk, vv) = attn(inp, is_causal=True, salience_map=inp[..., 0], return_kv=True)
        k2 = kk.transpose(1, 2).transpose(1, 2).view(kk.shape).clone()
        v2 = vv.clone()
        y2 = attn(inp, is_causal=True, external_kv=(k2, v2))
        y3 = attn(inp, is_causal=True, salience_map=inp[..., 0], v0_resid=v2)
        return y1 + y2 + y3

    c_consume = torch.compile(consume_fn, fullgraph=True, backend="eager")
    ref_c = consume_fn(x, k_e, v_e)
    got_c = c_consume(x, k_e, v_e)
    torch.testing.assert_close(got_c, ref_c)

    c_pipe = torch.compile(pipeline_fn, fullgraph=True, backend="eager")
    ref_p = pipeline_fn(x)
    got_p = c_pipe(x)
    torch.testing.assert_close(got_p, ref_p)
    got_p.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pr2g_spin2_p0_2_fused_qkv_forward_from_qkv_validates_packed_v0_resid():
    """Spin-2 P0 #2: `_forward_from_qkv` validates `v0_resid` BEFORE unwrapping (closes 0.040822 leak)."""
    torch.manual_seed(203)
    producer = _block(3).mixer
    non_topk = a3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, asym_kv_pool=False, asym_kv_topk_k=0, backend="pytorch",
    )
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (_, v_packed) = producer(x, is_causal=True, salience_map=x[..., 0], return_kv=True)

    x_flat = x.reshape(1, 16, 16)
    q_f = non_topk.wq(x_flat)
    k_f = non_topk.wk(x_flat)
    v_f = non_topk.wv(x_flat)

    for cand_v0 in (
        v_packed,
        v_packed.clone(),
        v_packed.view(v_packed.shape),
        v_packed.transpose(1, 2).transpose(1, 2),
        torch.clone(input=v_packed),
    ):
        with pytest.raises(ValueError, match="packed_topk"):
            non_topk._forward_from_qkv(
                q_f, k_f, v_f, B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=True,
                v0_resid=cand_v0, packed_topk=False,
            )

    # Explicit `v0_layout="packed_topk"` on a plain tensor MUST also be rejected in `_forward_from_qkv`!
    v_plain = v_packed.as_subclass(torch.Tensor).clone()
    with pytest.raises(ValueError, match="packed_topk"):
        non_topk._forward_from_qkv(
            q_f, k_f, v_f, B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=True,
            v0_resid=v_plain, v0_layout="packed_topk", packed_topk=False,
        )

    # Dense tagged residual STILL works cleanly through `_forward_from_qkv`!
    _, (_, v_dense) = producer(x, is_causal=True, return_kv=True)
    out_ok = non_topk._forward_from_qkv(
        q_f, k_f, v_f, B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=True,
        v0_resid=v_dense.clone(), packed_topk=False,
    )
    assert out_ok.shape == x.shape


def test_pr2g_spin2_p1_3_ddp_resume_sync_phase_finishes_before_schedule_gather(monkeypatch):
    """Spin-2 P1 #3: `_assert_uniform_fork_optimizer_leaves` runs strictly OUTSIDE `_ForkSyncPhase`."""
    # 1. Static AST verification on `src/second_opt/vos/train_vos.py`: no nested call inside `_ForkSyncPhase`.
    src_path = ROOT / "src/second_opt/vos/train_vos.py"
    tree = ast.parse(src_path.read_text())

    def _is_fork_sync_with(node: ast.With) -> bool:
        for item in node.items:
            ce = item.context_expr
            if isinstance(ce, ast.Call) and isinstance(ce.func, ast.Name) and ce.func.id == "_ForkSyncPhase":
                return True
        return False

    nested_calls = []
    total_calls = 0

    def _walk(node: ast.AST, in_sync: bool) -> None:
        nonlocal total_calls
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_assert_uniform_fork_optimizer_leaves":
                total_calls += 1
                if in_sync:
                    nested_calls.append(node.lineno)
        next_in_sync = in_sync or (isinstance(node, ast.With) and _is_fork_sync_with(node))
        for child in ast.iter_child_nodes(node):
            _walk(child, next_in_sync)

    _walk(tree, False)
    assert total_calls >= 1 and not nested_calls, f"Found nested schedule gather at lines {nested_calls}"

    # 2. Simulated 2-rank DDP error-sync check: if rank 1 fails inside `_ForkSyncPhase`, BOTH ranks
    #    hit the 2-field error collective and raise BEFORE either rank invokes the 3-field schedule gather!
    collectives: list[tuple[int, int]] = []  # (rank, payload_len)

    def _run_rank(rank: int, fail_ema: bool, peer_err: str | None) -> str:
        ctx = SimpleNamespace(is_distributed=True, rank=rank, world_size=2)

        def fake_all_gather(out, payload):
            collectives.append((rank, len(payload)))
            assert len(payload) == 2, f"Expected 2-field error payload, got {payload}"
            peer_rank = 1 - rank
            out[:] = [(rank, payload[1]), (peer_rank, peer_err)]

        with monkeypatch.context() as mp:
            mp.setattr(train_vos.dist, "is_available", lambda: True)
            mp.setattr(train_vos.dist, "is_initialized", lambda: True)
            mp.setattr(train_vos.dist, "get_world_size", lambda: 2)
            mp.setattr(train_vos.dist, "get_rank", lambda: rank)
            mp.setattr(train_vos.dist, "all_gather_object", fake_all_gather)
            with pytest.raises(RuntimeError, match="Fork resume state restore failed"):
                with train_vos._ForkSyncPhase(ctx, "resume state restore"):
                    if fail_ema:
                        raise RuntimeError("corrupt EMA shard")
                # Must NEVER reach downstream schedule gather when restore failed on any rank!
                train_vos._assert_uniform_fork_optimizer_leaves(ctx, ["aux_opt"], [], graft_schedule=("x",))
        return "raised_cleanly"

    assert _run_rank(0, fail_ema=False, peer_err="RuntimeError: corrupt EMA shard") == "raised_cleanly"
    assert _run_rank(1, fail_ema=True, peer_err=None) == "raised_cleanly"
    assert collectives == [(0, 2), (1, 2)]


@pytest.mark.parametrize("aux_opt_cls", [torch.optim.AdamW, CautiousAdamW])
def test_pr2g_spin2_p1_4_and_p2_a0_vs_a1b_router_parity_ema_prox_and_plateau_flush(aux_opt_cls):
    """Spin-2 P1 #4 + P2 #3: A0 & A1b share identical router moments, EMA prox guard, & plateau flush."""
    def _make_pair():
        p_r = torch.nn.Parameter(torch.tensor([[1.0, -0.5], [0.25, 0.75]], dtype=torch.float32))
        p_n = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
        opt = aux_opt_cls([
            {"params": [p_r], "lr": 1e-3, "weight_decay": 0.01, "group_name": "aux_router"},
            {"params": [p_n], "lr": 1e-3, "weight_decay": 0.0, "group_name": "aux_norms"},
        ], lr=1e-3)
        hyb = HybridOptimizer(
            matrix_opt=None, aux_opt=opt, partition=SimpleNamespace(matrix_params=[]),
            sharding=None, shard_optimizer=False,
        )
        layer = SimpleNamespace(
            route_bias=torch.tensor([0.1, -0.1]),
            b_bg=torch.tensor([0.5]),
            c_fg=torch.tensor([0.2]),
        )
        ema_stub = SimpleNamespace(
            decays=[0.9],
            shadows={0.9: [p_r.detach().clone() + 10.0, p_n.detach().clone() + 10.0]},
            swa_shadows={"swa": []},
            swa_counts={"swa": 0},
            update_every=1,
            num_updates=1,
            _params=[p_r.data, p_n.data],
            _same_dtype=True,
        )
        shadow = train_vos._GMoEBufferShadow(
            ema_stub, [layer], keep_live_route_bias=True, keep_live_only_when_frozen=True,
        )
        return p_r, p_n, opt, hyb, layer, ema_stub, shadow

    a0_r, a0_n, a0_opt, a0_hyb, a0_l, a0_ema, a0_sh = _make_pair()
    a1_r, a1_n, a1_opt, a1_hyb, a1_l, a1_ema, a1_sh = _make_pair()

    fork_step, total_steps = 179817, 183817
    wsd_decay_frac = 4000.0 / float(total_steps)
    min_lr_ratio = 0.015
    ctrl = gh.GraftScheduleController(
        gh.GraftPhaseScheduleConfig(
            fork_step=fork_step, added_steps=4000, phase1_freeze_steps=0, cooldown_steps=4000,
            donor_lr_scale=1.0, donor_router_lr_scale=1.0,
            graft_min_lr_ratio=min_lr_ratio, donor_min_lr_ratio=min_lr_ratio,
            decouple_router_freeze=True,
        )
    )
    a0_latched = False
    # Step across the exact freeze boundary (182899 is the first frozen step at 0.995!)
    for idx, step in enumerate(range(182896, 182903), start=1):
        progress = float(step - 1) / float(total_steps)
        ext_freeze = progress >= 0.995
        scale = lr_multiplier(
            step - 1, total_steps, 2297, min_lr_ratio,
            schedule="wsd", wsd_decay_frac=wsd_decay_frac, wsd_decay_type="cosine",
        )
        # A0 path (no graft controller, unified policy enabled via `--graft-decouple-router-freeze`)
        for pg in a0_hyb.param_groups:
            pg["lr"] = float(pg["base_lr"]) * scale
        a0_latched |= ext_freeze
        a0_router_en = train_vos._apply_non_graft_router_freeze_policy(
            a0_hyb, a0_sh, frozen=a0_latched, unified_policy=True,
        )
        # A1b path (with graft controller)
        a1_info = ctrl.apply_to_optimizer(
            a1_hyb, step, stage_lr_mult=1.0, external_cooldown_freeze=ext_freeze, gmoe_buf_shadow=a1_sh,
        )
        a1_router_en = bool(a1_info["router_update_enabled"])
        assert a0_router_en == a1_router_en == (step < 182899)
        assert a0_hyb.router_update_enabled == a1_hyb.router_update_enabled == a0_router_en

        g_r = torch.full_like(a0_r, 0.25 * idx)
        g_n = torch.full_like(a0_n, 0.15 * idx)
        a0_r.grad, a0_n.grad = g_r.clone(), g_n.clone()
        a1_r.grad, a1_n.grad = g_r.clone(), g_n.clone()

        r_snap = a0_r.detach().clone()
        a0_hyb.step()
        a1_hyb.step()
        if not a0_router_en:
            _exact(a0_r.detach(), r_snap)
            _exact(a1_r.detach(), r_snap)

        # Apply EMA proximal pull with router freeze guard: frozen router MUST NOT move!
        n0_before = a0_n.detach().clone()
        train_vos._apply_ema_prox_with_router_guard(a0_ema, a0_hyb, 0.05, freeze_router=not a0_router_en)
        train_vos._apply_ema_prox_with_router_guard(a1_ema, a1_hyb, 0.05, freeze_router=not a1_router_en)
        if not a0_router_en:
            _exact(a0_r.detach(), r_snap)
            _exact(a1_r.detach(), r_snap)
        assert not torch.equal(a0_n.detach(), n0_before)

        # Sync GMoE shadows (regular step + simulated plateau-exit flush!)
        a0_l.route_bias.add_(0.0 if not a0_router_en else 0.1)
        a1_l.route_bias.add_(0.0 if not a1_router_en else 0.1)
        a0_l.b_bg.add_(0.2)
        a1_l.b_bg.add_(0.2)
        a0_ema.swa_counts["swa"] = idx
        a1_ema.swa_counts["swa"] = idx
        a0_sh.sync_step(idx, skip_route_bias=not a0_router_en)
        a1_sh.sync_step(idx, skip_route_bias=not a1_router_en)

        # Bit-exact parity between A0 and A1b on router weights, moments, steps, and shadows!
        _exact(a0_r.detach(), a1_r.detach())
        _exact(a0_n.detach(), a1_n.detach())
        assert int(a0_opt.state[a0_r]["step"]) == int(a1_opt.state[a1_r]["step"])
        _exact(a0_opt.state[a0_r]["exp_avg"], a1_opt.state[a1_r]["exp_avg"])
        _exact(a0_opt.state[a0_r]["exp_avg_sq"], a1_opt.state[a1_r]["exp_avg_sq"])
        _exact(a0_sh.shadows[0.9][0], a1_sh.shadows[0.9][0])
        _exact(a0_sh.swa_shadows["swa"][0], a1_sh.swa_shadows["swa"][0])

    # Simulated plateau-exit EMA flush while frozen MUST preserve `route_bias` shadow!
    rb_before_flush = a0_sh.shadows[0.9][0].clone()
    bbg_before_flush = a0_sh.shadows[0.9][1].clone()
    a0_l.route_bias.add_(99.0)
    a0_l.b_bg.add_(9.0)
    a0_sh.sync_step(99, skip_route_bias=True)
    _exact(a0_sh.shadows[0.9][0], rb_before_flush)
    assert not torch.equal(a0_sh.shadows[0.9][1], bbg_before_flush)


@pytest.mark.parametrize("fail_mode", ["return_false", "raise_exc"])
def test_pr2g_spin2_p1_5_quota_commit_atomic_undo_on_partial_failure(monkeypatch, fail_mode):
    """Spin-2 P1 #5: Failure on reservation #2 undoes reservation #1 so rollback restores full cap `[2]`."""
    ds = _Recording()
    pool = _pool(ds, 2)
    stream = _stream(ds, quota_pool=pool)
    stream.begin_step(1)
    batch, _ = stream.draw(0, 2, CPU)
    stream.stage(0, batch.prompt_mask, {})
    assert pool._rem_cap == [0] and pool._committed_rem_cap == [2] and pool._drawn == [2]

    orig_commit = pool.commit_draw
    calls = [0]

    def fail_second_commit(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            if fail_mode == "return_false":
                return False
            raise RuntimeError("injected commit #2 failure")
        return orig_commit(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(pool, "commit_draw", fail_second_commit)
        with pytest.raises(RuntimeError):
            stream.finish_step(False)

    # Reservation #1 MUST have been undone -> committed cap stays `[2]` and both receipts stay uncommitted!
    assert pool._committed_rem_cap == [2] and pool._rem_cap == [0]
    assert len(pool._uncommitted_entries) == 2

    # Rollback now refunds BOTH reservations cleanly -> `[2]` remaining (NOT `[1]`!).
    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert not pool._uncommitted_entries


def test_pr2g_spin2_p1_6_suppressed_staging_cannot_commit_quota_or_advance_cursor():
    """Spin-2 P1 #6: Suppressed `stage_outgoing()` MUST NOT mark microbatch staged or allow commit."""
    ds = _Recording()
    pool = _pool(ds, 4)
    stream = _stream(ds, mode="pos_bank", quota_pool=pool)
    stream.begin_step(1)
    batch, _ = stream.draw(0, 2, CPU)
    bank_out = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")}

    # Stage under suppression guard -> `stage_outgoing()` returns False and leaves `_staged` empty!
    with gh.suppress_carry_staging_guard():
        stream.stage(0, batch.prompt_mask, bank_out)
    assert 0 not in stream.staged_micros and not stream.manager._staged
    with pytest.raises(RuntimeError, match="staged"):
        stream.finish_step(False)
    assert stream.cursor == 0 and pool._committed_rem_cap == [4]

    # Real staging outside guard marks microbatch staged; subsequent replay staging keeps it staged!
    stream.stage(0, batch.prompt_mask, bank_out)
    assert 0 in stream.staged_micros and len(stream.manager._staged) == 2
    with gh.suppress_carry_staging_guard():
        stream.stage(0, batch.prompt_mask, bank_out)
    assert 0 in stream.staged_micros
    stream.finish_step(False)
    assert stream.cursor == 1 and pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [2]

    # Chunk 1 finds carried predecessors cleanly (no `Missing sequential predecessor`!).
    stream.begin_step(2)
    b1, kw1 = stream.draw(0, 2, CPU)
    assert kw1["objbank_state"] is not None
    stream.stage(0, b1.prompt_mask, bank_out)
    stream.finish_step(False)
    assert stream.cursor == 2 and pool._rem_cap == pool._committed_rem_cap == [0]


@pytest.mark.parametrize("frontier", [0, 4])
def test_pr2g_spin2_p1_7_real_pr2f_head_checkpoint_compatibility(frontier):
    """Spin-2 P1 #7: Load real `HEAD` PR-2F checkpoints (incl. `frontier=0` `[0,16,32]` & multi-run growth)."""
    # Build entry with TWO valid runs:
    # Run 0 at prompt_idx=3 of length 48 (`[3..50]`), gap, Run 1 at `[55..114]` of length 60!
    # In PR-2F HEAD, ONLY Run 0 existed (`num_frames=48`, `valid_runs` absent).
    # In PR-2G, BOTH runs exist (`live_rec.num_frames=60`, `valid_runs=((3, 48), (55, 60))`).
    ts = np.concatenate([np.arange(0, 51), np.arange(500, 560)])
    present = np.ones(len(ts), dtype=np.uint8)
    present[:3] = 0
    entries = _build_entry(ts, present=present, min_frames=48 if frontier == 0 else 24, t_out=48 if frontier == 0 else 24)
    assert len(entries) == 1 and entries[0].prompt_idx == 3

    ds = _Recording()
    ds.entries = entries
    stream = _stream(ds, frontier=frontier, mode="pos_bank")
    assert stream.records[0].valid_runs == ((3, 48), (51, 60))
    assert stream.records[0].num_frames == 60

    # Craft an exact real `PR-2F HEAD` checkpoint mid-episode after chunk 0!
    rec_head = {
        "video_id": stream.records[0].video_id,
        "obj_id": stream.records[0].obj_id,
        "num_frames": 48,
        "dataset_name": "lvos_v2",
    }
    if frontier == 0:
        head_chunks = [list(range(0, 16)), list(range(16, 32)), list(range(32, 48))]
        expected_c1 = [3, *range(3 + 17, 3 + 32)]
        first_ts_c0 = [int(ts[3 + i]) for i in range(1, 16)]
    else:
        pts = torch.linspace(0.0, 47.0, steps=24).round().to(torch.int64).tolist()
        for j in range(1, len(pts)):
            pts[j] = max(pts[j], pts[j - 1] + 1)
        head_chunks = [[pts[0]] + pts[c * 4 + 1 : c * 4 + 16] for c in range(3)]
        expected_c1 = [3] + [3 + p for p in head_chunks[1][1:]]
        first_ts_c0 = [int(ts[3 + p]) for p in head_chunks[0][1:]]

    key0 = gh.ChunkStreamKey(stream.records[0].video_id, stream.records[0].obj_id, 4242, 0, 0)
    bank0 = ob.make_empty_object_bank_state(1, mode="pos_bank")
    head_state = {
        "geometry": stream._geometry(),
        "cursor": 1,
        "carry": {
            "rank": 0,
            "active_step_id": 1,
            "carry_state_enabled": True,
            "preserve_original_prompt": True,
            "num_replays_ignored": 0,
            "entries": [{
                "key": key0.to_tuple(),
                "orig_prompt_mask": torch.ones(1, 32, 32),
                "bank_state": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in vars(bank0).items()},
                "chunk_idx": 0,
                "last_timestamp": first_ts_c0[-1],
                "updated_at_step": 1,
            }],
        },
        "samplers": {
            0: {
                "batch_size": 1,
                "state": {
                    "cursor": 1,
                    "active_episodes": {
                        0: {"record": rec_head, "aug_id": 4242, "c_idx": 0, "chunks": head_chunks}
                    },
                },
            }
        },
    }
    stream.load_state_dict(head_state)
    assert stream.cursor == 1

    # Next chunk draw MUST match exact HEAD frame indices `[3, ...]` strictly inside Run 0 `[3..50]`!
    ds.indices.clear()
    stream.begin_step(2)
    b1, _ = stream.draw(0, 1, CPU)
    assert ds.indices[-1] == expected_c1
    stream.stage(0, b1.prompt_mask, {"objbank_next_state": bank0})
    stream.finish_step(False)

    # Corrupting HEAD `num_frames` (original run changed) MUST still raise `ValueError`!
    bad_state = copy.deepcopy(head_state)
    bad_state["samplers"][0]["state"]["active_episodes"][0]["record"]["num_frames"] = 47
    with pytest.raises(ValueError, match="changed on resume"):
        _stream(ds, frontier=frontier, mode="pos_bank").load_state_dict(bad_state)


def test_pr2g_spin2_p1_8_hard_5x5_drm_exclusion_with_moderate_fg_logit_4():
    """Spin-2 P1 #8: Moderate FG logit `4.0` (and `0.5`) MUST strictly zero all 5x5 halo candidates."""
    anchor = [1.0, 0.0, 0.0]
    dist_vec = [0.0, 1.0, 0.0]
    Hp, Wp = 9, 9
    feat_halo = torch.zeros(Hp, Wp, 3)
    feat_halo[:] = _unit_vec(anchor)
    feat_halo[6, 6] = _unit_vec(dist_vec)  # inside 5x5 halo around (4, 4)
    sp_halo = torch.zeros(Hp, Wp)
    sp_halo[6, 6] = 0.90

    for fg_logit in (4.0, 0.5):
        ml_mod = torch.full((Hp, Wp), -12.0)
        ml_mod[4, 4] = fg_logit
        st = None
        for _ in range(3):
            st = _call_writer(
                anchor=anchor, feat_hw=feat_halo, mask_logits_hw=ml_mod,
                occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=sp_halo,
                state=st, objbank_v11_gates=True,
            )
        assert int(st.prov_neg_valid.sum()) == 0 and int(st.drm_valid.sum()) == 0, f"leaked at logit={fg_logit}"

    # Distractor OUTSIDE 5x5 halo at (0, 0) STILL mines cleanly with logit 4.0!
    feat_out = torch.zeros(Hp, Wp, 3)
    feat_out[:] = _unit_vec(anchor)
    feat_out[0, 0] = _unit_vec(dist_vec)
    sp_out = torch.zeros(Hp, Wp)
    sp_out[0, 0] = 0.90
    ml_4 = torch.full((Hp, Wp), -12.0)
    ml_4[4, 4] = 4.0
    st_out = _call_writer(
        anchor=anchor, feat_hw=feat_out, mask_logits_hw=ml_4,
        occ_prob=0.90, pred_iou=0.90, admit_prob=0.90, s_pos_hw=sp_out,
        objbank_v11_gates=True,
    )
    assert int(st_out.prov_neg_valid.sum()) == 1


def test_pr2g_spin2_p1_9_legacy_drm_veto_preserved_when_admission_fails():
    """Spin-2 P1 #9: With gates off, recognizable FG (vis=0.7, iou=0.1, admit=0.1, s_anc=0.5) cannot mine DRM."""
    anchor = [1.0, 0.0, 0.0]
    fg_vec = _unit_vec([0.50, math.sqrt(1.0 - 0.25), 0.0])  # cos(fg_vec, anchor) == 0.50 >= 0.45
    # 2x2 grid: 1 FG patch + 3 BG patches all sharing `fg_vec` so `c_pos == d_cand == fg_vec`.
    feat = fg_vec.view(1, 1, 3).expand(2, 2, 3).contiguous()
    ml = torch.tensor([[12.0, -12.0], [-12.0, -12.0]])
    st = None
    for _ in range(2):
        st = _call_writer(
            anchor=anchor, feat_hw=feat, mask_logits_hw=ml,
            occ_prob=0.70, pred_iou=0.10, admit_prob=0.10,
            state=st, objbank_v11_gates=False,
        )
    # Positive admission failed (`q = 0.4*0.7 + 0.35*0.1 + 0.25*0.1 = 0.34 < 0.42`),
    # AND legacy foreground collision veto MUST still reject mining `fg_vec` into DRM!
    assert int(st.recent_valid.sum()) == 0
    assert int(st.prov_neg_valid.sum()) == 0
    assert int(st.drm_valid.sum()) == 0


def test_pr2g_spin2_p1_10_resume_sanitizes_live_pos_vs_neg_contradiction():
    """Spin-2 P1 #10: Checkpoint restore purges prov_neg & DRM colliding with recent/long positives."""
    anchor = _unit_vec([1.0, 0.0, 0.0])
    pos_live = _unit_vec([0.40, math.sqrt(1.0 - 0.16), 0.0])  # cos with anchor = 0.40 (< 0.80)
    ortho = _unit_vec([0.0, 0.0, 1.0])

    ds = _Recording(length=48)
    stream = _stream(ds, mode="pos_drm_presence")
    stream.begin_step(1)
    b0, _ = stream.draw(0, 1, CPU)
    bank = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
    bank.prompt_proto[0, 0].copy_(anchor)
    bank.prompt_valid[0, 0] = True
    # Inject contradictory live recent positive + identical confirmed DRM & prov_neg (cos = 1.0)!
    bank.recent_protos[0, -1].copy_(pos_live)
    bank.recent_valid[0, -1] = True
    bank.drm_protos[0, 0].copy_(pos_live)
    bank.drm_strength[0, 0] = 0.9
    bank.drm_age[0, 0] = 3
    bank.drm_valid[0, 0] = True
    bank.drm_protos[0, 1].copy_(ortho)
    bank.drm_strength[0, 1] = 0.8
    bank.drm_valid[0, 1] = True
    bank.prov_neg_protos[0, 0].copy_(pos_live)
    bank.prov_neg_count[0, 0] = 1
    bank.prov_neg_age[0, 0] = 2
    bank.prov_neg_centroid[0, 0].fill_(0.5)
    bank.prov_neg_valid[0, 0] = True
    stream.stage(0, b0.prompt_mask, {"objbank_next_state": bank})
    stream.finish_step(False)
    saved = stream.state_dict()

    restored = _stream(ds, mode="pos_drm_presence")
    restored.load_state_dict(saved)
    restored.begin_step(2)
    _, kw = restored.draw(0, 1, CPU)
    b_rest = kw["objbank_state"]
    # BEFORE first read: colliding DRM[0] and prov_neg[0] MUST be purged; orthogonal DRM[1] survives!
    assert b_rest.drm_valid[0, 0].item() is False and b_rest.drm_strength[0, 0].item() == 0.0
    assert int(b_rest.drm_age[0, 0]) == 0 and not b_rest.drm_protos[0, 0].any()
    assert b_rest.drm_valid[0, 1].item() is True
    assert b_rest.prov_neg_valid[0, 0].item() is False and not b_rest.prov_neg_protos[0, 0].any()

    # Also verify prompt-only (`n=0`) `update_object_bank_post_chunk` sanitizes `long_protos` contradiction!
    bank_l = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
    bank_l.prompt_proto[0, 0].copy_(anchor)
    bank_l.prompt_valid[0, 0] = True
    bank_l.long_protos[0, 0].copy_(pos_live)
    bank_l.long_valid[0, 0] = True
    bank_l.drm_protos[0, 0].copy_(pos_live)
    bank_l.drm_strength[0, 0] = 1.0
    bank_l.drm_valid[0, 0] = True
    san = ob.update_object_bank_post_chunk(
        mode="pos_drm_presence", incoming_state=bank_l,
        mid_out=dict(
            live_prompt_proto=anchor.view(1, 1, 3), live_prompt_valid=torch.ones(1, 1, dtype=torch.bool),
            live_part_protos=anchor.view(1, 1, 3), live_part_valid=torch.ones(1, 1, dtype=torch.bool),
        ),
        dec_out=None, mask_logits=torch.zeros(1, 2, 1, 1, 1), occ_logits=torch.zeros(1, 2, 1),
        d_bank=3, num_parts=1, objbank_update_last_n=0,
    )
    assert san.drm_valid[0, 0].item() is False and not san.drm_protos[0, 0].any()


def test_pr2g_spin2_p2_11_large_valid_interleaved_stride_accepted():
    """Spin-2 P2 #2: Large non-overlapping interleaved layouts `(32769, 2)` stride `(2, 3)` are accepted."""
    buf = torch.ones(200_000, dtype=torch.float32)
    # 65,538 distinct offsets: all (i, 0) even, all (i, 1) odd -> ZERO overlap!
    t_valid_2d = torch.as_strided(buf, (32769, 2), (2, 3))
    assert gh._has_internal_storage_overlap(t_valid_2d) is False
    # 3D with span-separated outer dim -> ZERO overlap!
    buf3 = torch.ones(1_000_000, dtype=torch.float32)
    t_valid_3d = torch.as_strided(buf3, (4, 32769, 2), (200_000, 2, 3))
    assert gh._has_internal_storage_overlap(t_valid_3d) is False
    # (32769, 3) stride (2, 3) collides at (3, 0) == (0, 2) == offset 6 -> OVERLAP!
    t_overlap_2d = torch.as_strided(buf, (32769, 3), (2, 3))
    assert gh._has_internal_storage_overlap(t_overlap_2d) is True
    t_overlap_3d = torch.as_strided(buf3, (4, 32769, 3), (200_000, 2, 3))
    assert gh._has_internal_storage_overlap(t_overlap_3d) is True

    # End-to-end `validate_donor_optimizer_state_dict` accepts large interleaved `(32769, 2)` stride `(2, 3)`!
    p = torch.nn.Parameter(torch.ones(32769, 2))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-3, "group_name": "aux_norms"}])
    p.grad = torch.ones_like(p)
    opt.step()
    model = torch.nn.Module()
    model.register_parameter("p", p)
    manifest = gh.build_optimizer_identity_manifest(opt, model, rank=0, world_size=1)
    sd = {
        "param_groups": [dict(g) for g in opt.state_dict()["param_groups"]],
        "state": {0: {
            "step": opt.state_dict()["state"][0]["step"].clone(),
            "exp_avg": t_valid_2d,
            "exp_avg_sq": t_valid_2d.clone(),
        }},
    }
    gh.validate_donor_optimizer_state_dict(opt, {"root": sd}, donor_manifest=manifest, current_manifest=manifest)
    sd_bad = {
        "param_groups": [dict(g) for g in opt.state_dict()["param_groups"]],
        "state": {0: {
            "step": opt.state_dict()["state"][0]["step"].clone(),
            "exp_avg": torch.as_strided(buf, (32769, 2), (1, 1)),
            "exp_avg_sq": t_valid_2d.clone(),
        }},
    }
    with pytest.raises(ValueError, match="Overlapping"):
        gh.validate_donor_optimizer_state_dict(opt, {"root": sd_bad}, donor_manifest=manifest, current_manifest=manifest)


# =============================================================================
# 7. Spin-3 Astra-6.3 Final Audit Regression Tests (All 5 Remaining Items)
# =============================================================================


def test_pr2g_spin3_p0_1_ref_tensor_no_false_provenance_mixed_kv_and_stripped_active_topk():
    """Spin-3 P0 #1: No reference-tensor provenance theft, independent KV checks, active TopK residual guard."""
    torch.manual_seed(301)
    producer = _block(3).mixer
    producer_k1 = _block(1).mixer
    non_topk = a3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, asym_kv_pool=False, asym_kv_topk_k=0, backend="pytorch",
    )
    x_5d = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    x_flat = x_5d.reshape(1, 16, 16)
    _, (dense_k, dense_v) = producer(x_5d, is_causal=True, return_kv=True)
    _, (packed_k, packed_v) = producer(x_5d, is_causal=True, salience_map=x_5d[..., 0], return_kv=True)

    # 1. `.to(dense_ref)` and `.type_as(dense_ref)` MUST NOT steal provenance from reference tensor!
    for spoof_k, spoof_v in (
        (packed_k[:].to(dense_k), packed_v[:].to(dense_v)),
        (packed_k[:].type_as(dense_k), packed_v[:].type_as(dense_v)),
    ):
        assert getattr(spoof_k, "_topk_geometry", None) is None
        assert getattr(spoof_k, "v0_layout", None) is None
        assert getattr(spoof_v, "_topk_geometry", None) is None
        assert getattr(spoof_v, "v0_layout", None) is None
        with pytest.raises(ValueError, match="geometry"):
            non_topk(x_5d, is_causal=True, external_kv=(spoof_k, spoof_v))
        with pytest.raises(ValueError, match="geometry"):
            non_topk(x_flat, is_causal=True, external_kv=(spoof_k, spoof_v))
        with pytest.raises(ValueError, match="layout|geometry"):
            non_topk(x_5d, is_causal=True, v0_resid=spoof_v)
        with pytest.raises(ValueError, match="geometry"):
            producer(x_5d, is_causal=True, salience_map=x_5d[..., 0], v0_resid=spoof_v)

    # 2. Mixed tagged/untagged & mismatched causal external_kv MUST be rejected (no 0.045846 leak)!
    for bad_pair in (
        (dense_k, packed_v[:]),
        (packed_k[:], dense_v),
        (packed_k, packed_v[:]),
        (dense_k, packed_v),
    ):
        with pytest.raises(ValueError, match="geometry|layout"):
            non_topk(x_5d, is_causal=True, external_kv=bad_pair)
        with pytest.raises(ValueError, match="geometry|layout"):
            non_topk(x_flat, is_causal=True, external_kv=bad_pair)
        c_mixed = torch.compile(
            lambda inp, kk, vv: non_topk(inp, is_causal=True, external_kv=(kk, vv)),
            fullgraph=True, backend="eager",
        )
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="geometry|layout"):
            c_mixed(x_5d, bad_pair[0], bad_pair[1])

    # 3. Stripped packed `v0_resid` consumed by active TopK MUST be rejected (no 0.014887 leak),
    #    including with forged `v0_layout="packed_topk"`, block-causal mask, and fullgraph compile!
    v_strip = packed_v[:]
    for prod in (producer, producer_k1):
        with pytest.raises(ValueError, match="geometry"):
            prod(x_5d, is_causal=True, salience_map=x_5d[..., 0], v0_resid=v_strip)
        with pytest.raises(ValueError, match="geometry"):
            prod(x_5d, is_causal=True, salience_map=x_5d[..., 0], v0_resid=v_strip, v0_layout="packed_topk")
        c_topk = torch.compile(
            lambda inp, vr: prod(inp, is_causal=True, salience_map=inp[..., 0], v0_resid=vr),
            fullgraph=True, backend="eager",
        )
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported), match="geometry"):
            c_topk(x_5d, v_strip)

    # Explicit chronological block-causal mask with `is_causal=False` MUST also reject stripped `v0_resid`!
    blk_mask = _block(3)._get_block_causal_mask(4, 4, x_5d.device)
    with pytest.raises(ValueError, match="geometry"):
        producer(x_5d, is_causal=False, attn_mask=blk_mask, salience_map=x_5d[..., 0], v0_resid=v_strip)


def test_pr2g_spin3_p0_2_vos_hybrid_block_forwards_v0_layout_and_causality_incl_fused_qkv(monkeypatch):
    """Spin-3 P0 #2: VOSHybridBlock forwards `v0_layout` & `is_causal=True` across standard & fused QKV."""
    torch.manual_seed(302)
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    prod_blk = _block(3)
    _, (_, packed_v) = prod_blk(x, salience_map=x[..., 0], return_kv=True)
    _, (_, dense_v) = prod_blk(x, return_kv=True)
    v_strip = packed_v[:]

    # Test non-TopK causal block across: (a) standard path, (b) forced fused QKV path, (c) register tokens!
    cons_blk = models.VOSHybridBlock(
        16, 32, "A", (4, 2, 2), head_dim=8, use_3d_rope=False, rope_mode="none",
        causal_temporal=True, asym_kv_pool=False, hyena_backend="pytorch", use_value_resid=True,
    ).eval()

    def _force_fused_qkv(x_base, pending_res, **kw):
        x_sum = x_base if pending_res is None else (x_base + pending_res)
        h_f = cons_blk.norm1(x_sum)
        return x_sum, h_f, cons_blk.mixer.wq(h_f), cons_blk.mixer.wk(h_f), cons_blk.mixer.wv(h_f), False

    for force_fused in (False, True):
        with monkeypatch.context() as mp:
            if force_fused:
                mp.setattr(cons_blk, "_run_norm1_qkv_pending", _force_fused_qkv)
            # Stripped packed residual with explicit `v0_layout="packed_topk"` MUST raise (no 0.018996 leak)!
            with pytest.raises(ValueError, match="packed_topk"):
                cons_blk(x, v0_resid=v_strip, v0_layout="packed_topk")
            # Stripped residual with `v0_layout=None` MUST raise because `is_causal=True` is forwarded!
            with pytest.raises(ValueError, match="layout|geometry"):
                cons_blk(x, v0_resid=v_strip)
            # Pending & mixer-delta entry points MUST also reject!
            with pytest.raises(ValueError, match="packed_topk"):
                cons_blk.forward_5d_pending(x, torch.zeros_like(x), v0_resid=v_strip, v0_layout="packed_topk")
            with pytest.raises(ValueError, match="packed_topk"):
                cons_blk.forward_mixer_delta_5d(x, v0_resid=v_strip, v0_layout="packed_topk")
            # Legitimate tagged dense residual succeeds with 0.0 future-frame leak!
            y_ok = cons_blk(x, v0_resid=dense_v)
            _check_future(y_ok, x)

    # Active TopK causal block MUST also reject stripped `v0_resid` (with or without forged `v0_layout="packed_topk"`).
    with pytest.raises(ValueError, match="geometry"):
        prod_blk(x, salience_map=x[..., 0], v0_resid=v_strip)
    with pytest.raises(ValueError, match="geometry"):
        prod_blk(x, salience_map=x[..., 0], v0_resid=v_strip, v0_layout="packed_topk")


@pytest.mark.parametrize("fail_point", ["post_commit_2", "carry_commit", "carry_reset"])
def test_pr2g_spin3_p1_3_outer_atomic_quota_transaction_post_mutation_and_carry_commit_failure(
    monkeypatch, fail_point,
):
    """Spin-3 P1 #3: Failure after reservation #2 mutates OR during carry commit restores full cap `[2]`."""
    ds = _Recording()
    pool = _pool(ds, 2)
    stream = _stream(ds, mode="pos_bank", quota_pool=pool)
    stream.begin_step(1)
    batch, _ = stream.draw(0, 2, CPU)
    bank_out = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")}
    stream.stage(0, batch.prompt_mask, bank_out)
    assert pool._rem_cap == [0] and pool._committed_rem_cap == [2] and pool._drawn == [2]

    orig_commit_draw = pool.commit_draw
    orig_mgr_commit = stream.manager.commit_step
    calls = [0]

    def fail_after_second_mutation(*args, **kwargs):
        calls[0] += 1
        ok = orig_commit_draw(*args, **kwargs)
        if calls[0] == 2:
            raise RuntimeError("injected post-mutation crash on reservation 2")
        return ok

    def fail_after_mgr_commit():
        orig_mgr_commit()
        raise RuntimeError("injected carry publication crash")

    with monkeypatch.context() as mp:
        if fail_point == "post_commit_2":
            mp.setattr(pool, "commit_draw", fail_after_second_mutation)
        elif fail_point == "carry_commit":
            mp.setattr(stream.manager, "commit_step", fail_after_mgr_commit)
        elif fail_point == "carry_reset":
            # Force terminal chunk reset path by setting chunks=1 check via displaced prior stream
            stream.chunks = 1
            mp.setattr(stream.manager, "reset_stream", lambda k: (_ for _ in ()).throw(RuntimeError("reset boom")))
        with pytest.raises(RuntimeError):
            stream.finish_step(False)

    # Outer transaction MUST have unwound BOTH committed receipts & restored carry state + cursor!
    assert stream.cursor == 0
    assert pool._committed_rem_cap == [2] and pool._rem_cap == [0]
    assert len(pool._uncommitted_entries) == 2
    assert not stream.manager._committed

    # Subsequent rollback refunds ALL reservations cleanly -> cap `[2]`, drawn `[0]`!
    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert not pool._uncommitted_entries and not stream.pending


def test_pr2g_spin3_p1_4a_non_graft_unified_router_policy_ddp_signature(monkeypatch):
    """Spin-3 P1 #4a: Non-graft unified router freeze policy is validated across DDP ranks."""
    sig_r0 = train_vos._non_graft_router_freeze_signature(183817, (True, 0.995, True, False))
    sig_r1 = train_vos._non_graft_router_freeze_signature(183817, (True, 0.996, True, False))
    assert sig_r0 is not None and sig_r1 is not None and sig_r0 != sig_r1
    # Legacy non-graft (`decouple=False`) returns `None` (backwards-compatible).
    assert train_vos._non_graft_router_freeze_signature(183817, (False, 0.995, True, False)) is None

    monkeypatch.setattr(train_vos.dist, "is_available", lambda: True)
    monkeypatch.setattr(train_vos.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(train_vos.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        train_vos.dist,
        "all_gather_object",
        lambda out, sig: out.__setitem__(slice(None), [sig, (*sig[:-1], sig_r1)]),
    )
    with pytest.raises(RuntimeError, match="graft schedule"):
        train_vos._assert_uniform_fork_optimizer_leaves(
            SimpleNamespace(is_distributed=True, world_size=2),
            ["aux_opt"],
            [],
            graft_schedule=sig_r0,
        )


def test_pr2g_spin3_p1_4b_resolved_model_kwargs_objbank_v11_gates_on_resume():
    """Spin-3 P1 #4b: `model_kwargs.objbank_v11_gates=True` without CLI flag enforces 0.78 cap on resume."""
    base = _model("pos_drm_presence")
    m_v11 = models.CorrHyena4DV3(replace(base.config, objbank_v11_gates=True)).eval()
    cli_off = SimpleNamespace(objbank_v11_gates=False)
    assert train_vos._resolve_objbank_v11_gates(m_v11, cli_off, {"objbank_v11_gates": True}) is True
    assert train_vos._resolve_objbank_v11_gates(m_v11, cli_off, None) is True
    assert train_vos._resolve_objbank_v11_gates(base, cli_off, None) is False

    # Construct checkpoint with DRM negative at cos = 0.79 to prompt_proto (0.78 < 0.79 < 0.80).
    anchor = _unit_vec([1.0, 0.0, 0.0])
    neg_079 = _unit_vec([0.79, math.sqrt(1.0 - 0.79**2), 0.0])
    ds = _Recording(length=48)
    s0 = _stream(ds, mode="pos_drm_presence")
    s0.begin_step(1)
    b0, _ = s0.draw(0, 1, CPU)
    bank = ob.make_empty_object_bank_state(1, mode="pos_drm_presence", d_bank=3, num_parts=1)
    bank.prompt_proto[0, 0].copy_(anchor)
    bank.prompt_valid[0, 0] = True
    bank.drm_protos[0, 0].copy_(neg_079)
    bank.drm_strength[0, 0] = 1.0
    bank.drm_valid[0, 0] = True
    s0.stage(0, b0.prompt_mask, {"objbank_next_state": bank})
    s0.finish_step(False)
    saved = s0.state_dict()

    # With resolved `objbank_v11_gates=True`, 0.79 > 0.78 -> PURGED on restore!
    resolved_flag = train_vos._resolve_objbank_v11_gates(m_v11, cli_off, {"objbank_v11_gates": True})
    s_v11 = _stream(ds, mode="pos_drm_presence", objbank_v11_gates=resolved_flag)
    s_v11.load_state_dict(saved)
    s_v11.begin_step(2)
    _, kw_v11 = s_v11.draw(0, 1, CPU)
    assert kw_v11["objbank_state"].drm_valid[0, 0].item() is False

    # Contrast: legacy (`objbank_v11_gates=False`, cap 0.80) keeps 0.79.
    s_leg = _stream(ds, mode="pos_drm_presence", objbank_v11_gates=False)
    s_leg.load_state_dict(saved)
    s_leg.begin_step(2)
    _, kw_leg = s_leg.draw(0, 1, CPU)
    assert kw_leg["objbank_state"].drm_valid[0, 0].item() is True


def test_pr2g_spin3_p2_5a_exact_large_interleaved_overlap_counterexamples():
    """Spin-3 P2 #5a: Exact residue-bucket check accepts arbitrary large non-overlapping interleaved layouts."""
    buf = torch.empty(1, dtype=torch.float32)

    def _fake_strided(shape, stride):
        return SimpleNamespace(
            shape=shape,
            stride=lambda: stride,
            numel=lambda: math.prod(shape),
        )

    # All 3 exact Astra-6.3 Spin-2 counterexamples (> 2,000,000 elements, 100% distinct offsets)!
    assert gh._has_internal_storage_overlap(_fake_strided((500_001, 2, 2), (7, 8, 10))) is False
    assert gh._has_internal_storage_overlap(_fake_strided((250_001, 2, 2, 2), (11, 12, 13, 15))) is False
    assert gh._has_internal_storage_overlap(_fake_strided((500_001, 2, 2), (14, 16, 20))) is False
    # Even 40,000,000 elements!
    assert gh._has_internal_storage_overlap(_fake_strided((10_000_000, 2, 2), (7, 8, 10))) is False
    # Boundary non-overlap: 8+6=14 == 2*7, but s_0=2 so quotient 2 is NOT < 2 -> SAFE!
    assert gh._has_internal_storage_overlap(_fake_strided((2, 2, 2), (7, 8, 6))) is False
    # True collisions MUST still be rejected!
    assert gh._has_internal_storage_overlap(_fake_strided((500_001, 2, 2), (7, 8, 6))) is True
    assert gh._has_internal_storage_overlap(_fake_strided((3, 2, 2), (7, 8, 6))) is True
    assert gh._has_internal_storage_overlap(_fake_strided((250_001, 2, 2, 2), (11, 12, 13, 20))) is True
    assert buf.numel() == 1


def test_pr2g_spin3_p2_5b_real_sharded_power_model_ema_native_router_exclusion():
    """Spin-3 P2 #5b: Real `ShardedPowerModelEMA.apply_ema_prox_` skips frozen router natively (no lerp)."""
    class TinyGMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = torch.nn.Parameter(torch.tensor([[1.0, -0.5], [0.25, 0.75]]))
            self.norm = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

    mod = TinyGMoE()
    ema = ema_clip.ShardedPowerModelEMA(mod, sigmas=(0.05,), shard_ema=False, use_triton=False)
    # Diverge EMA shadow far from live weights so ANY unskipped lerp is immediately visible!
    with torch.no_grad():
        for sh in ema.shadows[0.05]:
            sh.add_(10.0)

    r_init = mod.router.detach().clone()
    n_init = mod.norm.detach().clone()

    # 1. Direct `apply_ema_prox_(..., skip_param_ids={id(mod.router)})` WITHOUT snapshot restore!
    ema.apply_ema_prox_(0.10, skip_param_ids={id(mod.router)})
    _exact(mod.router.detach(), r_init)
    assert not torch.equal(mod.norm.detach(), n_init)

    # 2. Direct `apply_ema_prox_(..., skip_data_ptrs={mod.router.data_ptr()})` WITHOUT snapshot restore!
    n_mid = mod.norm.detach().clone()
    ema.apply_ema_prox_(0.10, skip_data_ptrs={mod.router.data_ptr()})
    _exact(mod.router.detach(), r_init)
    assert not torch.equal(mod.norm.detach(), n_mid)

    # 3. Through `_apply_ema_prox_with_router_guard`: verify router is untouched EVEN INSIDE `apply_ema_prox_`!
    opt = torch.optim.AdamW([
        {"params": [mod.router], "lr": 1e-3, "group_name": "aux_router"},
        {"params": [mod.norm], "lr": 1e-3, "group_name": "aux_norms"},
    ])
    orig_prox = ema.apply_ema_prox_
    observed_inside = []

    @functools.wraps(orig_prox)
    def spy_prox(*args, **kwargs):
        orig_prox(*args, **kwargs)
        observed_inside.append(mod.router.detach().clone())

    ema.apply_ema_prox_ = spy_prox
    n_before = mod.norm.detach().clone()
    train_vos._apply_ema_prox_with_router_guard(ema, opt, 0.10, freeze_router=True)
    assert len(observed_inside) == 1
    _exact(observed_inside[0], r_init)  # NEVER touched even BEFORE snapshot restore!
    _exact(mod.router.detach(), r_init)
    assert not torch.equal(mod.norm.detach(), n_before)


# =============================================================================
# Spin-4 Adversarial Sign-Off Regression Suite (3 P0 + 1 P1 + 1 P2)
# =============================================================================


def test_pr2g_spin4_p0_1_inplace_mutation_provenance_invalidation_eager_and_compile():
    """Spin-4 P0 #1: In-place `.copy_()` & mutating ops never retain stale dense provenance."""
    attn_topk = _block(3).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (dk, dv) = attn_dense(x.detach(), is_causal=True, return_kv=True)
    _, (pk, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert dk.shape == pk.shape == (1, 16, 2, 8)

    # 1. Exact Astra-6.3 repro: dense.detach().clone().copy_(packed_tagged) adopts packed provenance
    #    -> 0.0 future gradient on BOTH causal external_kv and active TopK, and rejected by dense!
    bk = dk.detach().clone().copy_(pk)
    bv = dv.detach().clone().copy_(pv)
    assert bk.v0_layout == "packed_topk" and bv.v0_layout == "packed_topk"
    _check_future(attn_dense(x.detach(), is_causal=True, external_kv=(bk, bv)), x)
    _check_future(attn_topk(x.detach(), is_causal=True, salience_map=x.detach()[..., 0], v0_resid=bv), x)
    with pytest.raises(ValueError, match="packed_topk"):
        attn_dense(x.detach(), is_causal=True, v0_resid=bv)

    # 2. Copying from stripped/plain tensor clears provenance -> rejected on EVERY causal path!
    pk_raw = pk.as_subclass(torch.Tensor).clone()
    pv_raw = pv.as_subclass(torch.Tensor).clone()
    bk_raw = dk.detach().clone().copy_(pk_raw)
    bv_raw = dv.detach().clone().copy_(pv_raw)
    assert bk_raw.v0_layout is None and bv_raw.v0_layout is None
    with pytest.raises(ValueError, match="geometry"):
        attn_dense(x.detach(), is_causal=True, external_kv=(bk_raw, bv_raw))
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_topk(x.detach(), is_causal=True, salience_map=x.detach()[..., 0], v0_resid=bv_raw)
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_dense(x.detach(), is_causal=True, v0_resid=bv_raw)

    # 3. Aliased view invalidation: mutating `buf` invalidates pre-existing `alias` via `_version`!
    buf_a = dv.detach().clone()
    alias_a = buf_a.view(buf_a.shape)
    buf_a.copy_(pv)  # buf_a adopts packed_topk, alias_a's old dense provenance MUST be invalidated!
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_dense(x.detach(), is_causal=True, v0_resid=alias_a)
    # Cloning an invalidated tensor must NOT resurrect provenance!
    assert getattr(alias_a.clone(), "v0_layout", None) is None

    # 4. ALL other in-place mutators clear provenance unconditionally in eager mode!
    def _fresh_buf():
        return dv.detach().clone()

    mutators = [
        ("zero_", lambda t: t.zero_()),
        ("fill_", lambda t: t.fill_(0.0)),
        ("add_", lambda t: t.add_(pv_raw)),
        ("mul_", lambda t: t.mul_(1.0)),
        ("iadd", lambda t: t.__iadd__(pv_raw)),
        ("setitem", lambda t: t.__setitem__(slice(None), pv_raw.detach())),
        ("out_kw", lambda t: torch.add(pv_raw.detach(), 0.0, out=t)),
        ("scatter_", lambda t: t.scatter_(1, torch.zeros((1, 1, 2, 8), dtype=torch.long), torch.ones((1, 1, 2, 8)))),
        ("index_put_", lambda t: t.index_put_((torch.tensor([0]),), pv_raw.detach())),
        ("set_", lambda t: t.set_(pv_raw.detach().untyped_storage(), 0, pv_raw.shape, pv_raw.stride())),
    ]
    for name, mut in mutators:
        b = _fresh_buf()
        mut(b)
        assert b.v0_layout is None and b._topk_geometry is None, f"{name} retained provenance"
        with pytest.raises(ValueError, match="geometry|layout"):
            attn_dense(x.detach(), is_causal=True, v0_resid=b)

    # 5. Fullgraph compile: copy_(packed_tagged) leaks 0.0 future grad; copy_(packed_raw) & zero_ fail closed!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_ext(x_in, dk_in, dv_in, pk_in, pv_in):
        return attn_dense(
            x_in,
            is_causal=True,
            external_kv=(dk_in.detach().clone().copy_(pk_in), dv_in.detach().clone().copy_(pv_in)),
        )

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_topk(x_in, dv_in, pv_in):
        return attn_topk(
            x_in,
            is_causal=True,
            salience_map=x_in[..., 0],
            v0_resid=dv_in.detach().clone().copy_(pv_in),
        )

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_zero(x_in, dv_in):
        b = dv_in.detach().clone()
        b.zero_()
        return attn_dense(x_in, is_causal=True, v0_resid=b)

    _check_future(compiled_ext(x.detach(), dk, dv, pk, pv), x)
    _check_future(compiled_topk(x.detach(), dv, pv), x)
    with pytest.raises(Exception, match="geometry|layout"):
        compiled_topk(x.detach(), dv, pv_raw)
    with pytest.raises(Exception, match="geometry|layout"):
        compiled_zero(x.detach(), dv)


@pytest.mark.parametrize("bad_layout", ["", "packed_topk ", "dense ", "asym_pool", "bogus"])
def test_pr2g_spin4_p0_2_strict_v0_layout_allowlist_all_entry_points(monkeypatch, bad_layout):
    """Spin-4 P0 #2: Unrecognized `v0_layout` values raise ValueError across ALL attention & block entries."""
    prod_blk = _block(3)
    cons_blk = _block(3)
    cons_blk.mixer.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16)
    _, (_, v_packed) = prod_blk.mixer(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    v_strip = v_packed.as_subclass(torch.Tensor).clone()

    # 1. FlashAttention3D.forward (active TopK & dense)
    with pytest.raises(ValueError, match="Unsupported v0_layout"):
        prod_blk.mixer(x, is_causal=True, salience_map=x[..., 0], v0_resid=v_strip, v0_layout=bad_layout)
    with pytest.raises(ValueError, match="Unsupported v0_layout"):
        cons_blk.mixer(x, is_causal=True, v0_resid=v_strip, v0_layout=bad_layout)

    # 2. FlashAttention3D._forward_from_qkv
    xf = x.reshape(1, 16, 16)
    with pytest.raises(ValueError, match="Unsupported v0_layout"):
        cons_blk.mixer._forward_from_qkv(
            cons_blk.mixer.wq(xf), cons_blk.mixer.wk(xf), cons_blk.mixer.wv(xf),
            B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=True,
            v0_resid=v_strip, v0_layout=bad_layout, packed_topk=False,
        )

    # 3. FlashAttention3D.build_v0_asym_topk
    topk_idx = torch.zeros((1, 3, 3), dtype=torch.long)
    with pytest.raises(ValueError, match="Unsupported v0_layout"):
        prod_blk.mixer.build_v0_asym_topk(
            v_strip, topk_idx, 1, (4, 2, 2), 0, v0_layout=bad_layout, is_causal=True,
        )

    # 4. VOSHybridBlock (standard AND forced fused QKV dispatch!)
    def _force_fused_qkv(x_base, pending_res, **kw):
        x_sum = x_base if pending_res is None else (x_base + pending_res)
        h_f = cons_blk.norm1(x_sum)
        return x_sum, h_f, cons_blk.mixer.wq(h_f), cons_blk.mixer.wk(h_f), cons_blk.mixer.wv(h_f), False

    for fused in (False, True):
        with monkeypatch.context() as mp:
            if fused:
                mp.setattr(cons_blk, "_run_norm1_qkv_pending", _force_fused_qkv)
            with pytest.raises(ValueError, match="Unsupported v0_layout"):
                cons_blk(x, v0_resid=v_strip, v0_layout=bad_layout)

    # 5. Conflicting explicit v0_layout="dense" on tagged packed_topk tensor MUST raise ValueError!
    with pytest.raises(ValueError, match="conflicts"):
        prod_blk.mixer(x, is_causal=True, salience_map=x[..., 0], v0_resid=v_packed, v0_layout="dense")


def test_pr2g_spin4_p0_3_chronological_mask_is_causal_false_and_mixed_batch_mask():
    """Spin-4 P0 #3: Chronological block masks with `is_causal=False` & mixed batch masks fail closed."""
    attn_topk3 = _block(3).mixer
    attn_topk1 = _block(1).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    # 1. Exact Astra-6.3 repro (`0.054413`): chronological block mask with `is_causal=False` on
    #    tagged packed `external_kv` (both equal-width L_kv=16 AND compact L_kv=10, bool & float)!
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (pk16, pv16) = attn_topk3(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    _, (pk10, pv10) = attn_topk1(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    q_f = torch.arange(4).repeat_interleave(4)
    k_f16 = torch.arange(4).repeat_interleave(4)
    k_f10 = torch.tensor([0] * 4 + [1, 1, 2, 2, 3, 3])
    chron16_bool = k_f16[None, :] <= q_f[:, None]
    chron16_float = torch.zeros(16, 16).masked_fill(~chron16_bool, -torch.inf)
    chron10_bool = k_f10[None, :] <= q_f[:, None]

    for kv, mask in (((pk16, pv16), chron16_bool), ((pk16, pv16), chron16_float), ((pk10, pv10), chron10_bool)):
        y = attn_dense(x.detach(), is_causal=False, external_kv=kv, attn_mask=mask)
        _check_future(y, x)

    # Stripped packed external_kv with chronological block mask and `is_causal=False` MUST raise!
    pk16_raw = pk16.as_subclass(torch.Tensor).clone()
    pv16_raw = pv16.as_subclass(torch.Tensor).clone()
    with pytest.raises(ValueError, match="geometry"):
        attn_dense(x.detach(), is_causal=False, external_kv=(pk16_raw, pv16_raw), attn_mask=chron16_bool)

    # Gridless 3D consumer with chronological block mask and `is_causal=False` MUST also reject packed KV!
    gridless = _block(3).mixer
    gridless.use_3d_rope = False
    gridless.asym_kv_pool = False
    x_flat = x.detach().reshape(1, 16, 16)
    with pytest.raises(ValueError, match="grid|geometry"):
        gridless(x_flat, is_causal=False, external_kv=(pk16, pv16), attn_mask=chron16_bool)
    with pytest.raises(ValueError, match="geometry"):
        gridless(x_flat, is_causal=False, external_kv=(pk16_raw, pv16_raw), attn_mask=chron16_bool)

    # 2. Mixed causal/noncausal batch mask (B=2: sample 0 causal, sample 1 noncausal, `is_causal=False`):
    #    stripped v0_resid MUST be rejected in BOTH eager AND `fullgraph=True`, while valid tagged v0_resid
    #    leaks 0.0 future grad on sample 0 and preserves noncausal attention on sample 1!
    x2 = torch.randn(2, 4, 2, 2, 16, requires_grad=True)
    _, (pk2, pv2) = attn_topk3(x2, is_causal=True, salience_map=x2[..., 0], return_kv=True)
    pv2_raw = pv2.as_subclass(torch.Tensor).clone()
    mixed_mask = torch.ones(2, 1, 16, 16, dtype=torch.bool)
    mixed_mask[0, 0] = chron16_bool

    with pytest.raises(ValueError, match="geometry|layout"):
        attn_topk3(x2.detach(), is_causal=False, salience_map=x2.detach()[..., 0], attn_mask=mixed_mask, v0_resid=pv2_raw)
    with pytest.raises(ValueError, match="geometry"):
        attn_dense(
            x2.detach(), is_causal=False,
            external_kv=(pk2.as_subclass(torch.Tensor).clone(), pv2_raw),
            attn_mask=mixed_mask,
        )

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_mixed_topk(x_in, mask_in, v0_in):
        return attn_topk3(x_in, is_causal=False, salience_map=x_in[..., 0], attn_mask=mask_in, v0_resid=v0_in)

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_mixed_ext(x_in, mask_in, k_in, v_in):
        return attn_dense(x_in, is_causal=False, external_kv=(k_in, v_in), attn_mask=mask_in)

    with pytest.raises(Exception, match="geometry|layout"):
        compiled_mixed_topk(x2.detach(), mixed_mask, pv2_raw)

    for y_mix in (
        attn_topk3(x2.detach(), is_causal=False, salience_map=x2.detach()[..., 0], attn_mask=mixed_mask, v0_resid=pv2),
        compiled_mixed_topk(x2.detach(), mixed_mask, pv2),
        attn_dense(x2.detach(), is_causal=False, external_kv=(pk2, pv2), attn_mask=mixed_mask),
        compiled_mixed_ext(x2.detach(), mixed_mask, pk2, pv2),
    ):
        g0 = torch.autograd.grad(y_mix[0, 0].sum(), x2, retain_graph=True)[0]
        assert g0[0, 1:].abs().max().item() == 0.0
        g1 = torch.autograd.grad(y_mix[1, 0].sum(), x2, retain_graph=True)[0]
        assert g1[1, 1:].abs().max().item() > 0.0


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("fail_point", ["post_commit_2", "carry_commit", "carry_reset"])
def test_pr2g_spin4_p1_4_baseexception_and_num_commits_atomic_rollback(monkeypatch, exc_cls, fail_point):
    """Spin-4 P1 #4: `KeyboardInterrupt` (BaseException) & carry publication failures roll back cap `[2]` & `num_commits`."""
    ds = _Recording()
    pool = _pool(ds, 2)
    stream = _stream(ds, mode="pos_bank", quota_pool=pool)
    stream.begin_step(1)
    batch, _ = stream.draw(0, 2, CPU)
    bank_out = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")}
    stream.stage(0, batch.prompt_mask, bank_out)
    assert stream.manager.num_commits == 0
    assert pool._rem_cap == [0] and pool._committed_rem_cap == [2] and pool._drawn == [2]

    orig_commit_draw = pool.commit_draw
    orig_mgr_commit = stream.manager.commit_step
    calls = [0]

    def fail_after_second_mutation(*args, **kwargs):
        calls[0] += 1
        ok = orig_commit_draw(*args, **kwargs)
        if calls[0] == 2:
            raise exc_cls("injected post-mutation interrupt on reservation 2")
        return ok

    def fail_after_mgr_commit():
        orig_mgr_commit()
        assert stream.manager.num_commits == 1
        raise exc_cls("injected interrupt after carry commit_step")

    def fail_reset(_k):
        raise exc_cls("injected interrupt during terminal reset_stream")

    with monkeypatch.context() as mp:
        if fail_point == "post_commit_2":
            mp.setattr(pool, "commit_draw", fail_after_second_mutation)
        elif fail_point == "carry_commit":
            mp.setattr(stream.manager, "commit_step", fail_after_mgr_commit)
        elif fail_point == "carry_reset":
            stream.chunks = 1
            mp.setattr(stream.manager, "reset_stream", fail_reset)
        with pytest.raises(exc_cls):
            stream.finish_step(False)

    # Outer BaseException transaction MUST unwind ALL quota receipts, carry entries, cursor, AND `num_commits`!
    assert stream.cursor == 0
    assert stream.manager.num_commits == 0
    assert stream.manager.state_dict()["num_commits"] == 0
    assert pool._committed_rem_cap == [2] and pool._rem_cap == [0]
    assert len(pool._uncommitted_entries) == 2
    assert not stream.manager._committed

    # Rollback refunds reservations cleanly back to full cap `[2]`, drawn `[0]`, checkpointed `num_commits == 0`!
    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert stream.manager.num_commits == 0
    assert stream.state_dict()["carry"]["num_commits"] == 0
    assert not pool._uncommitted_entries and not stream.pending


def test_pr2g_spin4_p2_5_exact_shift_peeling_high_dim_overlap_check():
    """Spin-4 P2 #5: Shift-peeling proves `(2,)*23` with `(M, M+2**0, ..., M+2**21)` safe in O(ndim)."""
    def _fake_strided(shape, stride):
        return SimpleNamespace(
            shape=shape,
            stride=lambda: stride,
            numel=lambda: math.prod(shape),
        )

    # Exact Astra-6.3 Spin-3 counterexample: 8,388,608 distinct offsets -> SAFE!
    M = 4_194_305
    shape23 = (2,) * 23
    strides_safe = (M,) + tuple(M + (1 << i) for i in range(22))
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_safe)) is False

    # Dual decreasing shift & centered mixed-sign shift -> SAFE!
    strides_dual = tuple(M - (1 << i) for i in range(22)) + (M,)
    strides_centered = (M,) + tuple(M + ((-1) ** i) * (1 << i) for i in range(22))
    strides_no_base = tuple(2 * M + (1 << i) for i in range(23))
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_dual)) is False
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_centered)) is False
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_no_base)) is False

    # True overlap variant: M = 2**21 - 3 => M + (M + 2**21) == 3*M + 1 + 2 (distinct binary indices collide!).
    M_ov = (1 << 21) - 3
    strides_overlap = (M_ov,) + tuple(M_ov + (1 << i) for i in range(22))
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_overlap)) is True

    # True overlap in M-divisible quotient dims: (M, M, M+1, M+2, ...) -> OVERLAP!
    strides_dup_q = (M, M) + tuple(M + (1 << i) for i in range(21))
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_dup_q)) is True


# =============================================================================
# Spin-5 Final Sign-Off Regression Suite (3 P0 + 1 P1 + 1 P2)
# =============================================================================


@pytest.mark.parametrize("empty_idx", [None, "empty"])
def test_pr2g_spin5_p0_1_build_v0_asym_topk_validates_before_none_or_empty_early_return(empty_idx):
    """Spin-5 P0 #1: `build_v0_asym_topk` validates layout/provenance BEFORE `topk_idx=None`/empty return."""
    attn_topk = _block(3).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (_, dv) = attn_dense(x, is_causal=True, return_kv=True)
    _, (_, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert dv.shape == pv.shape == (1, 16, 2, 8)
    idx_arg = None if empty_idx is None else torch.empty((1, 3, 0), dtype=torch.long)

    # 1. Equal-width packed_topk residual MUST NOT be pooled as dense (closes 0.058124 leak)!
    with pytest.raises(ValueError, match="Packed v0_resid"):
        attn_topk.build_v0_asym_topk(pv, idx_arg, 1, (4, 2, 2), 0, is_causal=True)
    with pytest.raises(ValueError, match="Packed v0_resid"):
        attn_topk.build_v0_asym_topk(pv, idx_arg, 1, (4, 2, 2), 0, is_causal=False)

    # 2. Invalid explicit v0_layout MUST be rejected even with topk_idx=None/empty!
    for bad in ("", "packed_topk ", "asym_pool"):
        with pytest.raises(ValueError, match="Unsupported v0_layout"):
            attn_topk.build_v0_asym_topk(dv, idx_arg, 1, (4, 2, 2), 0, v0_layout=bad, is_causal=True)

    # 3. Conflicting explicit v0_layout="dense" on tagged packed_topk MUST raise!
    with pytest.raises(ValueError, match="conflicts"):
        attn_topk.build_v0_asym_topk(pv, idx_arg, 1, (4, 2, 2), 0, v0_layout="dense", is_causal=False)

    # 4. Stripped untagged residual with is_causal=True MUST raise!
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_topk.build_v0_asym_topk(pv.as_subclass(torch.Tensor).clone(), idx_arg, 1, (4, 2, 2), 0, is_causal=True)

    # 5. Legitimate tagged dense residual pools cleanly to L_pool=7 with 0.0 future leak!
    pooled = attn_topk.build_v0_asym_topk(dv, idx_arg, 1, (4, 2, 2), 0, is_causal=True)
    assert pooled is not None and pooled.shape == (1, 7, 2, 8)
    g = torch.autograd.grad(pooled[0, :4].sum(), x)[0]
    assert g[0, 1:].abs().max().item() == 0.0


def test_pr2g_spin5_p0_2_direct_forward_from_qkv_packed_topk_chronological_mask_eager_and_compile():
    """Spin-5 P0 #2: Direct `_forward_from_qkv(..., packed_topk=True)` intersects chronological masks."""
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    x_flat = x.reshape(1, 16, 16)
    x_kv, kv_cos_sin, _ = attn.build_asym_kv_topk(
        x_flat, x[..., 0], 1, (4, 2, 2), 0, k_per_frame=3, stride=2, return_topk_idx=True,
    )
    q_f = torch.arange(4).repeat_interleave(4)
    chron_bool = q_f[None, :] <= q_f[:, None]
    chron_float = torch.zeros(16, 16).masked_fill(~chron_bool, -torch.inf)

    # Direct `_forward_from_qkv(..., packed_topk=True, is_causal=False, attn_mask=chron)` -> 0.0 future grad!
    for mask in (chron_bool, chron_float):
        y_eag = attn._forward_from_qkv(
            attn.wq(x_flat), attn.wk(x_kv), attn.wv(x_kv),
            B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=False,
            attn_mask=mask, kv_cos_sin=kv_cos_sin, packed_topk=True,
        )
        _check_future(y_eag, x)

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_direct_qkv(x_in, mask_in):
        xf = x_in.reshape(1, 16, 16)
        xk, kcs, _ = attn.build_asym_kv_topk(
            xf, x_in[..., 0], 1, (4, 2, 2), 0, k_per_frame=3, stride=2, return_topk_idx=True,
        )
        return attn._forward_from_qkv(
            attn.wq(xf), attn.wk(xk), attn.wv(xk),
            B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=False,
            attn_mask=mask_in, kv_cos_sin=kcs, packed_topk=True,
        )

    y_cmp = compiled_direct_qkv(x, chron_bool)
    _check_future(y_cmp, x)

    # Direct `_forward_from_qkv(..., packed_topk=True, is_causal=True, v0_resid=stripped)` MUST reject!
    _, (_, pv) = attn(x.detach(), is_causal=True, salience_map=x.detach()[..., 0], return_kv=True)
    with pytest.raises(ValueError, match="geometry"):
        attn._forward_from_qkv(
            attn.wq(x_flat.detach()), attn.wk(x_kv.detach()), attn.wv(x_kv.detach()),
            B=1, L=16, thw=(4, 2, 2), is_5d=True, is_causal=True,
            v0_resid=pv.as_subclass(torch.Tensor).clone(), kv_cos_sin=kv_cos_sin, packed_topk=True,
        )


def test_pr2g_spin5_p0_3_compiled_setitem_data_setter_alias_and_inference_mode_aliases():
    """Spin-5 P0 #3: Compiled `__setitem__`, `.data =`, stale aliases, and eager `inference_mode` aliases fail closed."""
    attn_topk = _block(3).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (dk, dv) = attn_dense(x.detach(), is_causal=True, return_kv=True)
    _, (pk, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    pk_raw = pk.as_subclass(torch.Tensor).detach().clone()
    pv_raw = pv.as_subclass(torch.Tensor).detach().clone()

    # 1. Compiled `__setitem__` (inside clone AND outside input) MUST fail closed on external_kv & TopK!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_setitem_ext(x_in, dk_in, dv_in, pk_in, pv_in):
        bk = dk_in.detach().clone()
        bv = dv_in.detach().clone()
        bk[:] = pk_in
        bv[:] = pv_in
        return attn_dense(x_in, is_causal=True, external_kv=(bk, bv))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_setitem_topk(x_in, dv_in, pv_in):
        bv = dv_in.detach().clone()
        bv[:] = pv_in
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=bv)

    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_setitem_ext(x.detach(), dk, dv, pk, pv)
    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_setitem_topk(x.detach(), dv, pv)

    # 2. Compiled `.data =` on outside tensor (both direct AND cloned after `.data =`) MUST fail closed!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_data_setter_direct(x_in, dk_in, dv_in, pk_in, pv_in):
        dk_in.data = pk_in
        dv_in.data = pv_in
        return attn_dense(x_in, is_causal=True, external_kv=(dk_in, dv_in))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_data_setter_then_clone(x_in, dv_in, pv_in):
        dv_in.data = pv_in
        b = dv_in.detach().clone()
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=b)

    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_data_setter_direct(x.detach(), dk.detach().clone(), dv.detach().clone(), pk_raw, pv_raw)
    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_data_setter_then_clone(x.detach(), dv.detach().clone(), pv_raw)

    # Contrast: cloning BEFORE `.data =` keeps valid provenance on the pre-mutation clone!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_clone_before_data_setter(x_in, dv_in, pv_in):
        b = dv_in.detach().clone()
        dv_in.data = pv_in
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=b)

    y_pre_clone = compiled_clone_before_data_setter(x.detach(), dv.detach().clone(), pv_raw)
    assert y_pre_clone.shape == x.shape

    # 3. Compiled stale alias mutation (`a = b.view(b.shape); b.copy_(packed); use(a)`) MUST fail closed!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_stale_alias_ext(x_in, dk_in, dv_in, pk_in, pv_in):
        bk = dk_in.detach().clone()
        bv = dv_in.detach().clone()
        ak = bk.view(bk.shape)
        av = bv.view(bv.shape)
        bk.copy_(pk_in)
        bv.copy_(pv_in)
        return attn_dense(x_in, is_causal=True, external_kv=(ak, av))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_stale_alias_topk(x_in, dv_in, pv_in):
        bv = dv_in.detach().clone()
        av = bv.view(bv.shape)
        bv.copy_(pv_in)
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=av)

    with pytest.raises(Exception, match="geometry|layout|invalidated"):
        compiled_stale_alias_ext(x.detach(), dk, dv, pk, pv)
    with pytest.raises(Exception, match="geometry|layout|invalidated"):
        compiled_stale_alias_topk(x.detach(), dv, pv)

    # 4. Eager `@torch.inference_mode()` escaped alias mutation MUST fail closed (float32 & bfloat16)!
    for dtype in (torch.float32, torch.bfloat16):
        m_topk = _block(3).mixer.to(dtype=dtype)
        m_dense = _block(3).mixer.to(dtype=dtype)
        m_dense.asym_kv_pool = False
        with torch.inference_mode():
            xi = torch.randn(1, 4, 2, 2, 16, dtype=dtype)
            _, (dki, dvi) = m_dense(xi, is_causal=True, return_kv=True)
            _, (pki, pvi) = m_topk(xi, is_causal=True, salience_map=xi[..., 0], return_kv=True)
            # Escape subclass to raw Tensor and overwrite shared storage silently inside inference_mode!
            dki_esc = dki.as_subclass(torch.Tensor)
            dvi_esc = dvi.as_subclass(torch.Tensor)
            dki_esc.copy_(pki.as_subclass(torch.Tensor))
            dvi_esc.copy_(pvi.as_subclass(torch.Tensor))
            with pytest.raises(ValueError, match="geometry|layout"):
                m_dense(xi, is_causal=True, external_kv=(dki, dvi))
            with pytest.raises(ValueError, match="geometry|layout"):
                m_topk(xi, is_causal=True, salience_map=xi[..., 0], v0_resid=dvi)

    # 5. Clean compiled repeated calls MUST incur 0 recompiles (compiles == 1) and preserve autograd!
    compiles = [0]

    def counting_eager(gm, ex):
        compiles[0] += 1
        return gm.forward

    @torch.compile(fullgraph=True, backend=counting_eager)
    def compiled_clean_ext(x_in, k_in, v_in):
        return attn_dense(x_in, is_causal=True, external_kv=(k_in, v_in))

    for _ in range(2):
        xr = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
        _, (k_r, v_r) = attn_topk(xr, is_causal=True, salience_map=xr[..., 0], return_kv=True)
        yr = compiled_clean_ext(xr.detach(), k_r, v_r)
        _check_future(yr, xr)
    assert compiles[0] == 1


def test_pr2g_spin5_p1_4_interrupt_proof_reservation_and_commit_return_boundaries(monkeypatch):
    """Spin-5 P1 #4: `KeyboardInterrupt` after reservation mutation OR at `_commit_quota_locked` return restores `[2]`."""
    # Boundary A: Interrupt inside `try_consume_domain_with_info` right AFTER mutation #2, BEFORE receipt append!
    ds = _Recording()
    pool = _pool(ds, 2)
    stream = _stream(ds, mode="pos_bank", quota_pool=pool)
    stream.begin_step(1)
    orig_consume = pool.try_consume_domain_with_info
    c_calls = [0]

    def interrupt_after_second_reserve(*args, **kwargs):
        c_calls[0] += 1
        res = orig_consume(*args, **kwargs)
        if c_calls[0] == 2:
            raise KeyboardInterrupt("interrupt right after reserve mutation #2")
        return res

    with monkeypatch.context() as mp:
        mp.setattr(pool, "try_consume_domain_with_info", interrupt_after_second_reserve)
        with pytest.raises(KeyboardInterrupt):
            stream.draw(0, 2, CPU)

    assert pool._rem_cap == [2] and pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert not pool._uncommitted_entries and not stream.pending

    # Boundary B: Interrupt right AT `_commit_quota_locked` return (after all commit_draw calls mutated)!
    stream.begin_step(1)
    batch, _ = stream.draw(0, 2, CPU)
    bank_out = {"objbank_next_state": ob.make_empty_object_bank_state(2, mode="pos_bank")}
    stream.stage(0, batch.prompt_mask, bank_out)
    assert pool._rem_cap == [0] and pool._committed_rem_cap == [2]

    orig_commit_locked = stream._commit_quota_locked

    def interrupt_at_commit_locked_return(*args, **kwargs):
        orig_commit_locked(*args, **kwargs)
        raise KeyboardInterrupt("interrupt right at _commit_quota_locked return")

    with monkeypatch.context() as mp:
        mp.setattr(stream, "_commit_quota_locked", interrupt_at_commit_locked_return)
        with pytest.raises(KeyboardInterrupt):
            stream.finish_step(False)

    assert stream.cursor == 0 and stream.manager.num_commits == 0
    assert pool._committed_rem_cap == [2] and pool._rem_cap == [0]
    assert len(pool._uncommitted_entries) == 2

    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert stream.manager.num_commits == 0 and stream.state_dict()["carry"]["num_commits"] == 0
    assert not pool._uncommitted_entries and not stream.pending


def test_pr2g_spin5_p2_5_exact_sharp_shift_peeling_m_4194303_and_4190210():
    """Spin-5 P2 #5: Quotient-bounded shift-peeling proves `(2,)*23` safe down to exact sharp `M = 4,190,210`."""
    def _fake_strided(shape, stride):
        return SimpleNamespace(
            shape=shape,
            stride=lambda: stride,
            numel=lambda: math.prod(shape),
        )

    shape23 = (2,) * 23
    # Astra-6.3 Spin-4 counterexample M = 4,194,303 AND exact sharp minimum safe M = 4,190,210 -> SAFE!
    for m_safe in (4_194_305, 4_194_304, 4_194_303, 4_190_210):
        strides = (m_safe,) + tuple(m_safe + (1 << i) for i in range(22))
        assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides)) is False, f"M={m_safe}"

    # Dual decreasing shift at M = 4,194,303 -> SAFE!
    strides_dual = tuple(4_194_303 - (1 << i) for i in range(22)) + (4_194_303,)
    assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides_dual)) is False

    # Exact sharp collision threshold M = 4,190,209 (11 top dims == dim0 + 11 bottom dims!) -> OVERLAP!
    for m_ov in (4_190_209, 2_097_149):
        strides = (m_ov,) + tuple(m_ov + (1 << i) for i in range(22))
        assert gh._has_internal_storage_overlap(_fake_strided(shape23, strides)) is True, f"M={m_ov}"


# =============================================================================
# Spin-6 Final P0 Closure Suite (3 Exact Spin-5 Reproducers)
# =============================================================================


def test_pr2g_spin6_p0_compiled_same_storage_data_restriding():
    """Spin-6 P0 #3a: Same-storage `.data =` restriding/offset shifts fail closed in eager & fullgraph."""
    attn_topk = _block(3).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16)
    _, (dk, dv) = attn_dense(x, is_causal=True, return_kv=True)

    # Same-storage restriding (zero-stride broadcast from future frame 3 onto all frames — same storage ptr!)
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_same_storage_restride_ext(x_in, dk_in, dv_in):
        # Point all 16 tokens to frame-3 slice on the EXACT SAME underlying storage!
        dk_in.data = dk_in.as_strided(dk_in.shape, (0, 0, dk_in.stride(2), dk_in.stride(3)), storage_offset=12 * dk_in.stride(1))
        dv_in.data = dv_in.as_strided(dv_in.shape, (0, 0, dv_in.stride(2), dv_in.stride(3)), storage_offset=12 * dv_in.stride(1))
        return attn_dense(x_in, is_causal=True, external_kv=(dk_in, dv_in))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_same_storage_restride_topk(x_in, dv_in):
        dv_in.data = dv_in.as_strided(dv_in.shape, (0, 0, dv_in.stride(2), dv_in.stride(3)), storage_offset=12 * dv_in.stride(1))
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=dv_in)

    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_same_storage_restride_ext(x, dk.detach().clone(), dv.detach().clone())
    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_same_storage_restride_topk(x, dv.detach().clone())

    # Even on an all-zeros buffer (identical bytes after restride!), stride/offset sentinel catches it!
    z_dv = a3d._tag_kv_tensor(torch.zeros_like(dv), geometry=dv._topk_geometry, layout=dv.v0_layout)
    with pytest.raises(ValueError, match="invalidated|mutation"):
        compiled_same_storage_restride_topk(x, z_dv)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pr2g_spin6_p0_compiled_inference_mode_setitem(dtype):
    """Spin-6 P0 #3b: Compiled `@torch.inference_mode()` `v[:] = packed_v` fails closed (closes 1.087330 leak)."""
    attn_topk = _block(3).mixer.to(dtype=dtype)
    attn_dense = _block(3).mixer.to(dtype=dtype)
    attn_dense.asym_kv_pool = False

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_inf_outside_ext(x_in, dk_in, dv_in, pk_in, pv_in):
        dk_in[:] = pk_in
        dv_in[:] = pv_in
        return attn_dense(x_in, is_causal=True, external_kv=(dk_in, dv_in))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_inf_inside_topk(x_in, pv_in):
        _, (_, dv_in) = attn_dense(x_in, is_causal=True, return_kv=True)
        dv_in[:] = pv_in
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=dv_in)

    with torch.inference_mode():
        x = torch.randn(1, 4, 2, 2, 16, dtype=dtype)
        _, (dk, dv) = attn_dense(x, is_causal=True, return_kv=True)
        _, (pk, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
        with pytest.raises(ValueError, match="invalidated|mutation"):
            compiled_inf_outside_ext(x, dk.clone(), dv.clone(), pk, pv)
        with pytest.raises(ValueError, match="invalidated|mutation"):
            compiled_inf_inside_topk(x, pv)


def test_pr2g_spin6_p0_eager_and_compiled_v_data_setitem():
    """Spin-6 P0 #3c: Eager AND compiled `v.data[:] = packed_v` fail closed (closes 1.087330 leak)."""
    attn_topk = _block(3).mixer
    attn_dense = _block(3).mixer
    attn_dense.asym_kv_pool = False

    x = torch.randn(1, 4, 2, 2, 16)
    _, (dk, dv) = attn_dense(x, is_causal=True, return_kv=True)
    _, (pk, pv) = attn_topk(x, is_causal=True, salience_map=x[..., 0], return_kv=True)

    # 1. Eager `v.data[:] = packed_v` (bypasses `_version`!) -> MUST fail closed!
    dk_e = dk.detach().clone()
    dv_e = dv.detach().clone()
    dk_e.data[:] = pk.detach()
    dv_e.data[:] = pv.detach()
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_dense(x, is_causal=True, external_kv=(dk_e, dv_e))
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_topk(x, is_causal=True, salience_map=x[..., 0], v0_resid=dv_e)

    # 2. Eager escaped `v.as_subclass(torch.Tensor).data[:] = packed_v` (bypasses __torch_function__ AND _version!) -> digest catches it!
    dv_esc = dv.detach().clone()
    dv_esc.as_subclass(torch.Tensor).data[:] = pv.detach()
    with pytest.raises(ValueError, match="geometry|layout"):
        attn_topk(x, is_causal=True, salience_map=x[..., 0], v0_resid=dv_esc)

    # 3. Compiled `v.data[:] = packed_v` (both external_kv & active TopK!) -> MUST fail closed!
    @torch.compile(fullgraph=True, backend="eager")
    def compiled_vdata_ext(x_in, dk_in, dv_in, pk_in, pv_in):
        dk_in.data[:] = pk_in
        dv_in.data[:] = pv_in
        return attn_dense(x_in, is_causal=True, external_kv=(dk_in, dv_in))

    @torch.compile(fullgraph=True, backend="eager")
    def compiled_vdata_topk(x_in, dv_in, pv_in):
        b = dv_in.detach().clone()
        b.data[:] = pv_in
        return attn_topk(x_in, is_causal=True, salience_map=x_in[..., 0], v0_resid=b)

    with pytest.raises(Exception, match="geometry|layout|invalidated|mutation"):
        compiled_vdata_ext(x, dk.detach().clone(), dv.detach().clone(), pk.detach(), pv.detach())
    with pytest.raises(Exception, match="geometry|layout|invalidated|mutation"):
        compiled_vdata_topk(x, dv.detach().clone(), pv.detach())
