"""PR-2I Group A unit tests (`results_vos/eval_vos_streaming.py`).

Covers:
  - I-04: Cohort completeness across ALL enabled views (independent, merged, hmm_v3b_*).
  - I-05: Strict frame monotonicity guard in `mode="none"` before cache/history mutation.
  - I-06: Safe persistent-state gating (`writer_aux_only` & `objbank_zero_residual=True`).
  - I-11: Shard header binding (`ckpt_sha256`, `img_size`, `tta`), `--merge-only`, dynamic `img_size` note.
  - Opt-in parameter-free probes (default `False` bit-exact parity):
      * `--stream-hmm-v41` (`keep_speckle |= is_reapp_vec`)
      * `--stream-spread-protect-last` (protect `t-1` slot in `spread_v2`)
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from results_vos import eval_vos_streaming as ev
from second_opt.vos import models


def _dummy_track(j: float = 0.80, f: float = 0.82, n_scored: int = 10) -> dict:
    return {
        "n_scored": n_scored,
        "J": j,
        "F": f,
        "J_and_F": 0.5 * (j + f),
        "reapp_j_sum": 0.0,
        "reapp_n": 0,
        "reapp5_j_sum": 0.0,
        "reapp5_n": 0,
        "absent_fp_sum": 0,
        "absent_n": 0,
        "flicker_sum": 0.0,
        "flicker_gt_sum": 0.0,
        "flicker_n": 0,
        "frame_buckets": {b[0]: [0.0, 0.0, 0] for b in ev.FRAME_BUCKETS},
        "time_buckets": {b[0]: [0.0, 0.0, 0] for b in ev.TIME_BUCKETS_SEC},
        "num_reappear_events": 0,
        "reappear_jf_scores": {f"JF_reappear@{w}": [] for w in ev.PRO6K_REAPPEAR_WINDOWS},
        "ols_stats": [0, 0.0, 0.0, 0.0, 0.0],
        "ols_eval_stats": [0, 0.0, 0.0, 0.0, 0.0],
        "absent_fp_0p1pct_sum": 0,
        "jf_by_age": {f"{lo}-{hi if hi is not None else 'inf'}": None for lo, hi in ev.PRO6K_AGE_BINS},
    }


def _make_cohort_records(*, include_hmm: bool = True) -> tuple[list[dict], dict]:
    specs = [
        ("davis2017", "v_d1", 1, 10, 0.85, 0.87),
        ("lvos_v2", "v_l1", 1, 20, 0.78, 0.80),
        ("sav", "sav_022396", 0, 15, 0.40, 0.42),
        ("sav", "sav_022397", 0, 15, 0.90, 0.92),
    ]
    records = []
    keys = []
    total_frames = 0
    for ds, vid, oid, n_sc, j, f in specs:
        keys.append(f"{ds}:{vid}:{oid}")
        total_frames += n_sc
        rec: dict = {
            "dataset": ds,
            "video_id": vid,
            "object_id": oid,
            "independent": _dummy_track(j, f, n_sc),
            "merged": _dummy_track(j + 0.01, f + 0.01, n_sc) if ds in ev.MULTI_OBJECT_MERGE_DATASETS else None,
        }
        if include_hmm:
            rec["hmm_v3b_independent"] = _dummy_track(j + 0.02, f + 0.02, n_sc)
            rec["hmm_v3b_merged"] = (
                _dummy_track(j + 0.03, f + 0.03, n_sc) if ds in ev.MULTI_OBJECT_MERGE_DATASETS else None
            )
        records.append(rec)
    keys.sort()
    expected = {
        "n_videos": len({(r["dataset"], r["video_id"]) for r in records}),
        "n_objects": len(records),
        "n_scored_frames": total_frames,
        "object_keys_sha256": hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }
    return records, expected


# =============================================================================
# I-04: Cohort Completeness Across ALL Enabled Views
# =============================================================================


def test_pr2i_i04_cohort_completeness_all_views(tmp_path: Path) -> None:
    records, expected = _make_cohort_records(include_hmm=True)
    cfg_meta = {"img_size": 1024, "hmm": "v3b", "stream_hmm_v4": True}

    # Baseline complete cohort passes both verification and aggregation.
    ev.verify_cohort_completeness(records, expected, context="complete", require_hmm=True)
    summary = ev.aggregate_streaming_metrics(records, config_meta=cfg_meta)
    assert summary["macro"]["hmm_v3b_protocol_primary_J_and_F"] is not None

    # Removing ONE HMM record (reproducing Astra's SA-V sav_022396 omission) MUST fail both!
    dropped_hmm = copy.deepcopy(records)
    dropped_hmm[2]["hmm_v3b_independent"] = None
    with pytest.raises(RuntimeError, match="hmm_v3b_independent"):
        ev.verify_cohort_completeness(dropped_hmm, expected, context="drop_hmm")
    with pytest.raises(RuntimeError, match="hmm_v3b_independent"):
        ev.aggregate_streaming_metrics(dropped_hmm, config_meta=cfg_meta)

    # Removing ONE merged record on DAVIS MUST fail (no silent fallback to independent!).
    dropped_merged = copy.deepcopy(records)
    dropped_merged[0]["merged"] = None
    with pytest.raises(RuntimeError, match="merged"):
        ev.verify_cohort_completeness(dropped_merged, expected, context="drop_merged")
    with pytest.raises(RuntimeError, match="merged"):
        ev.aggregate_streaming_metrics(dropped_merged, config_meta=cfg_meta)

    # Removing ONE hmm_v3b_merged record on LVOS MUST fail!
    dropped_hm = copy.deepcopy(records)
    dropped_hm[1]["hmm_v3b_merged"] = None
    with pytest.raises(RuntimeError, match="hmm_v3b_merged"):
        ev.verify_cohort_completeness(dropped_hm, expected, context="drop_hmm_merged")
    with pytest.raises(RuntimeError, match="hmm_v3b_merged"):
        ev.aggregate_streaming_metrics(dropped_hm, config_meta=cfg_meta)

    # Mismatched n_scored in merged or HMM track MUST fail!
    bad_frames = copy.deepcopy(records)
    bad_frames[2]["hmm_v3b_independent"]["n_scored"] = 14
    with pytest.raises(RuntimeError, match="n_scored"):
        ev.verify_cohort_completeness(bad_frames, expected, context="bad_frames")
    with pytest.raises(RuntimeError, match="n_scored"):
        ev.aggregate_streaming_metrics(bad_frames, config_meta=cfg_meta)

    # Non-finite J/F MUST fail!
    nan_rec = copy.deepcopy(records)
    nan_rec[0]["independent"]["J"] = float("nan")
    with pytest.raises(RuntimeError, match="non-finite"):
        ev.verify_cohort_completeness(nan_rec, expected, context="nan_j")
    with pytest.raises(RuntimeError, match="Non-finite"):
        ev.aggregate_streaming_metrics(nan_rec, config_meta=cfg_meta)

    # Sharded merge MUST also reject missing HMM record!
    cfg_sh = {"img_size": 1024, "tta": "none", "ckpt_sha256": "abc123", "hmm": "v3b"}
    cfg_sh["config_hash"] = ev.compute_config_hash(cfg_sh)
    for si, subset in enumerate((dropped_hmm[:2], dropped_hmm[2:])):
        pl = {
            "shard_idx": si,
            "num_shards": 2,
            "ckpt_sha256": "abc123",
            "img_size": 1024,
            "tta": "none",
            "config": cfg_sh,
            "expected_cohort": expected,
            "object_records": subset,
        }
        (tmp_path / f"shard_{si}_of_2.objects.json").write_text(json.dumps(pl))
    with pytest.raises(RuntimeError, match="hmm_v3b_independent"):
        ev.merge_shard_outputs(tmp_path)


# =============================================================================
# I-05: Strict Causality Guard in mode="none"
# =============================================================================


class _StatelessDummyModel(nn.Module):
    config = SimpleNamespace(objbank_mode="none", objbank_zero_residual=False)

    def forward(self, frames: torch.Tensor, prompt_mask: torch.Tensor, return_aux: bool = False, **kw):
        b, t, _, h, w = frames.shape
        q_n = int(kw.get("query_only_last_n") or t)
        ml = frames[:, -q_n:, :1].mean(dim=2, keepdim=True)
        ol = torch.full((b, q_n, 1), 2.0, device=frames.device)
        return {"mask_logits": ml, "occ_logits": ol}


@torch.inference_mode()
def test_pr2i_i05_strict_chronology_guard_in_mode_none() -> None:
    model = _StatelessDummyModel().eval()
    cfg = ev.SlidingWindowConfig(
        window_size=6, img_size=16, dtype="float32", rgb_norm="none", mem_policy="two_timescale"
    )
    ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
    assert ad._objbank_persistent is False

    frames = torch.randint(0, 256, (10, 3, 16, 16), dtype=torch.uint8)
    prompt = torch.zeros(16, 16)
    prompt[4:10, 4:10] = 1.0
    ad.reset(frames[0], prompt, prompt_frame_idx=0)

    # Frame equal to prompt_frame_idx must fail fast before mutating state.
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.step_strict(frames[0], 0)
    assert len(ad._history) == 0 and ad._cached_mem_sel is None and len(ad._two_ts_states) == 0

    # Normal forward step to frame 3 succeeds.
    ad.step_strict(frames[3], 3)
    assert [h.frame_idx for h in ad._history] == [3]

    # Reversed chronology (frame 2 after frame 3) MUST fail in mode="none"!
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.step_strict(frames[2], 2)
    assert [h.frame_idx for h in ad._history] == [3]

    # Repeated frame ID MUST fail in mode="none"!
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.step_strict(frames[3], 3)
    assert [h.frame_idx for h in ad._history] == [3]

    # Non-monotonic multi-frame chunk MUST fail!
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.step_chunk([frames[5], frames[4]], [5, 4])
    assert [h.frame_idx for h in ad._history] == [3]

    # Batched grouping helper `select_mem_indices_for_step` MUST fail before mutating cache/two_ts!
    ad._cached_mem_sel = None
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.select_mem_indices_for_step([2])
    assert ad._cached_mem_sel is None

    # Exception-safe retry with valid monotonic frame 4 succeeds!
    ad.step_strict(frames[4], 4)
    assert [h.frame_idx for h in ad._history] == [3, 4]

    # Mixed batch in `step_chunk_group`: item 0 valid, item 1 reversed -> NEITHER commits!
    ad2 = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
    ad2.reset(frames[0], prompt, prompt_frame_idx=0)
    ad2.step_strict(frames[5], 5)
    with pytest.raises(ValueError, match="strictly increasing"):
        ev.SlidingWindowStreamingAdapter.step_chunk_group(
            [(ad, [frames[6]], [6]), (ad2, [frames[4]], [4])]
        )
    assert [h.frame_idx for h in ad._history] == [3, 4]
    assert [h.frame_idx for h in ad2._history] == [5]


# =============================================================================
# I-06: Safe Persistent State Gate (`writer_aux_only` & `zero_residual=True`)
# =============================================================================


@pytest.mark.parametrize(
    "mode,zero_res,exp_persistent",
    [
        ("none", False, False),
        ("writer_aux_only", False, False),
        ("pos_bank", True, False),
        ("pos_bank", False, True),
    ],
)
@torch.inference_mode()
def test_pr2i_i06_safe_persistent_state_gate(mode: str, zero_res: bool, exp_persistent: bool) -> None:
    torch.manual_seed(7)
    m = models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4,
        img_size=32,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
        objbank_mode=mode,
        objbank_dim=16,
        objbank_zero_residual=zero_res,
    ).eval()
    # Default `objbank_persistent=True` (i.e. without `--no-objbank-persistent`)!
    cfg = ev.SlidingWindowConfig(window_size=4, img_size=32, dtype="float32", rgb_norm="none", objbank_persistent=True)
    ad = ev.SlidingWindowStreamingAdapter(m, cfg, device="cpu")
    assert ad._objbank_persistent is exp_persistent

    frames = torch.randint(0, 256, (4, 3, 32, 32), dtype=torch.uint8)
    prompt = torch.zeros(32, 32)
    prompt[8:20, 8:20] = 1.0
    ad.reset(frames[0], prompt, prompt_frame_idx=0)
    for t in (1, 2, 3):
        ml, ol, _ = ad.step_strict(frames[t], t)
        assert torch.isfinite(ml).all() and np.isfinite(ol)
    assert bool(ad._objbank_by_view) is exp_persistent


# =============================================================================
# I-11: Shard Header Binding & Dynamic Note Formatting
# =============================================================================


def test_pr2i_i11_shard_header_binding_and_note_formatting(tmp_path: Path) -> None:
    # 1. Dynamic note string uses cfg.img_size instead of hardcoded "512^2".
    records, expected = _make_cohort_records(include_hmm=False)
    sum_1024 = ev.aggregate_streaming_metrics(records, config_meta={"img_size": 1024})
    sum_512 = ev.aggregate_streaming_metrics(records, config_meta={"img_size": 512})
    assert "1024^2 square input" in sum_1024["note"]
    assert "512^2 square input" not in sum_1024["note"]
    assert "512^2 square input" in sum_512["note"]

    # 2. `--merge-only` CLI alias maps to `merge_shards`.
    parser = ev.build_arg_parser()
    parsed = parser.parse_args(["--merge-only", str(tmp_path)])
    assert parsed.merge_shards == tmp_path

    # 3. Consistent shard headers merge cleanly; any mismatch in ckpt_sha256/img_size/tta is rejected!
    def _write_shards(subdir: Path, hdr_override_1: dict | None = None, cfg_override_1: dict | None = None) -> None:
        subdir.mkdir(parents=True, exist_ok=True)
        base_cfg = {"ckpt_sha256": "deadbeef" * 8, "img_size": 1024, "tta": "hflip_ms640"}
        base_cfg["config_hash"] = ev.compute_config_hash(base_cfg)
        for si, subset in enumerate((records[:2], records[2:])):
            cfg_i = dict(base_cfg)
            if si == 1 and cfg_override_1:
                cfg_i.update(cfg_override_1)
            pl = {
                "shard_idx": si,
                "num_shards": 2,
                "ckpt_sha256": cfg_i["ckpt_sha256"],
                "img_size": cfg_i["img_size"],
                "tta": cfg_i["tta"],
                "config": cfg_i,
                "expected_cohort": expected,
                "object_records": subset,
            }
            if si == 1 and hdr_override_1:
                pl.update(hdr_override_1)
            (subdir / f"shard_{si}_of_2.objects.json").write_text(json.dumps(pl))

    ok_dir = tmp_path / "ok"
    _write_shards(ok_dir)
    merged = ev.merge_shard_outputs(ok_dir)
    assert "1024^2 square input" in merged["note"]
    assert merged["config"]["cohort_verified"] is True

    # Mismatched header ckpt_sha256 vs shard 0 & config -> ValueError!
    for field, bad_val in (("ckpt_sha256", "cafebabe" * 8), ("img_size", 512), ("tta", "none")):
        bad_hdr_dir = tmp_path / f"bad_hdr_{field}"
        _write_shards(bad_hdr_dir, hdr_override_1={field: bad_val})
        with pytest.raises(ValueError, match=field):
            ev.merge_shard_outputs(bad_hdr_dir)

        # Even if someone tampered both header and config while keeping stale config_hash!
        bad_both_dir = tmp_path / f"bad_both_{field}"
        _write_shards(bad_both_dir, hdr_override_1={field: bad_val}, cfg_override_1={field: bad_val})
        with pytest.raises(ValueError, match=field):
            ev.merge_shard_outputs(bad_both_dir)


def test_pr2i_i11_load_streaming_model_stamps_ckpt_sha256(tmp_path: Path) -> None:
    torch.manual_seed(11)
    m = models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4,
        img_size=32,
        hyena_backend="pytorch",
        grad_checkpoint=False,
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
    ).eval()
    ckpt_p = tmp_path / "cleanroom_tiny.pt"
    torch.save(
        {
            "model_preset": "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
            "model_config": {
                "t_len": 4,
                "img_size": 32,
                "use_gluon_gdn2": False,
                "use_fp8_sdpa": False,
            },
            "ema_state_dict": m.state_dict(),
            "model_state_dict": m.state_dict(),
        },
        ckpt_p,
    )
    expected_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    _, meta = ev.load_streaming_model(ckpt_p, which="ema", device="cpu", hyena_backend="pytorch")
    assert meta["ckpt_sha256"] == expected_sha


# =============================================================================
# Opt-In Probes (Default False Bit-Exact Parity + Enabled Behavior)
# =============================================================================


def test_pr2i_opt_in_probe_flags_defaults_and_behavior() -> None:
    parser = ev.build_arg_parser()
    def_args = parser.parse_args([])
    assert def_args.stream_hmm_v41 is False
    assert def_args.stream_spread_protect_last is False
    assert ev.SlidingWindowConfig().stream_spread_protect_last is False

    on_args = parser.parse_args(["--stream-hmm-v41", "--stream-spread-protect-last"])
    assert on_args.stream_hmm_v41 is True
    assert on_args.stream_spread_protect_last is True

    # 1. `--stream-hmm-v41`: rescues small @1 reappearances (`area_frac < 5e-4`, `p_hmm < 0.48`, `is_reapp=True`)
    #    while preserving 100% bit-exact HMM-v4 behavior when False (or when `is_reapp=False`).
    def _run_upsample(logits_hw: torch.Tensor, p_hmm: float, is_reapp: bool, v41: bool) -> int:
        runner = SimpleNamespace(
            orig_h=128,
            orig_w=128,
            video_input=SimpleNamespace(allow_multi_object_merge=False),
            indep_packed={1: {}},
            merged_packed=None,
            hmm_indep_packed={1: {}},
            hmm_merged_packed=None,
            enable_hmm_v3b=True,
            stream_hmm_v4=True,
            stream_hmm_v41=v41,
            stream_logodds_merge=False,
            save_png_dir=None,
        )
        ev._StreamingVideoRunner._upsample_and_pack_frame_objects(
            runner,
            raw_logits_by_oid={1: logits_hw},
            hmm_params_by_oid={1: (1.0, False, p_hmm, is_reapp)},
            prompt_masks_by_oid={},
            frame_idx=1,
        )
        return int(np.unpackbits(runner.hmm_indep_packed[1][1])[: 128 * 128].sum())

    logits = torch.full((128, 128), -6.0, dtype=torch.float32)
    logits[10:12, 10:12] = 6.0  # 4 px => area_frac = 2.44e-4 < 5e-4
    # Default v41=False erases small reappearance at p_hmm=0.35 (bit-exact legacy v4)
    assert _run_upsample(logits, 0.35, is_reapp=True, v41=False) == 0
    # Opt-in v41=True rescues is_reapp=True!
    assert _run_upsample(logits, 0.35, is_reapp=True, v41=True) == 4
    # Opt-in v41=True STILL suppresses non-reappearance speckles!
    assert _run_upsample(logits, 0.35, is_reapp=False, v41=True) == 0

    # 2. `--stream-spread-protect-last`: protects immediate pre-query slot `n_items - 1` (`t-1`)
    #    from being nudged away when `occ_probs[t-1] < 0.15`, while still nudging earlier slots.
    n_items, cap = 20, 6
    occ_probs = [0.9] * n_items
    occ_probs[n_items - 1] = 0.05  # immediate pre-query slot occluded
    occ_probs[10] = 0.05  # middle occluded slot

    sel_default = ev._evenly_spread_indices(
        n_items, cap, spread_v2=True, spread_protect_last=False, occ_probs=occ_probs
    )
    sel_legacy_sig = ev._evenly_spread_indices(n_items, cap, spread_v2=True, occ_probs=occ_probs)
    assert sel_default == sel_legacy_sig
    assert (n_items - 1) not in sel_default  # default nudges t-1 away

    sel_prot = ev._evenly_spread_indices(
        n_items, cap, spread_v2=True, spread_protect_last=True, occ_probs=occ_probs
    )
    assert len(sel_prot) == cap
    assert len(set(sel_prot)) == cap
    assert sel_prot == sorted(sel_prot)
    assert (n_items - 1) in sel_prot  # t-1 is protected!
    assert 10 not in sel_prot  # earlier occluded slot is still nudged to a visible neighbor!


# =============================================================================
# Spin-2 Regression Tests (Dual Pre-Landing Audit: Astra-6.3 + Carbon)
# =============================================================================


@torch.inference_mode()
def test_pr2i_spin2_i05_duplicate_adapter_batch_rejected() -> None:
    model = _StatelessDummyModel().eval()
    cfg = ev.SlidingWindowConfig(
        window_size=6, img_size=16, dtype="float32", rgb_norm="none", mem_policy="spread"
    )
    ad = ev.SlidingWindowStreamingAdapter(model, cfg, device="cpu")
    frames = torch.randint(0, 256, (8, 3, 16, 16), dtype=torch.uint8)
    prompt = torch.zeros(16, 16)
    prompt[4:10, 4:10] = 1.0
    ad.reset(frames[0], prompt, prompt_frame_idx=0)

    # Astra P1 repro: submitting the SAME adapter twice in one batch (frames 5 then 2) MUST raise ValueError
    # BEFORE preparing/mutating any window!
    with pytest.raises(ValueError, match="Duplicate adapter"):
        ev.SlidingWindowStreamingAdapter.step_chunk_group(
            [(ad, [frames[5]], [5]), (ad, [frames[2]], [2])]
        )
    assert ad._history == []
    assert ad._cached_mem_sel is None


def test_pr2i_spin2_i11_stale_config_hash_rejected_and_legacy_compat(tmp_path: Path) -> None:
    records, expected = _make_cohort_records(include_hmm=False)

    # 1. Tampering `mode` from "strict" to "chunk4" in shard 1 while keeping shard 0's stored config_hash
    #    MUST be rejected (note: dir name deliberately avoids "mode" so regex match is genuine!).
    stale_dir = tmp_path / "stale_cfg_test"
    stale_dir.mkdir()
    cfg0 = {"mode": "strict", "img_size": 1024, "tta": "none", "ckpt_sha256": "aa" * 32}
    cfg0["config_hash"] = ev.compute_config_hash(cfg0)
    cfg1_tampered = dict(cfg0)
    cfg1_tampered["mode"] = "chunk4"  # stored config_hash is now STALE!
    for si, (cfg_i, subset) in enumerate(((cfg0, records[:2]), (cfg1_tampered, records[2:]))):
        pl = {
            "shard_idx": si,
            "num_shards": 2,
            "ckpt_sha256": cfg_i["ckpt_sha256"],
            "img_size": cfg_i["img_size"],
            "tta": cfg_i["tta"],
            "config": cfg_i,
            "expected_cohort": expected,
            "object_records": subset,
        }
        (stale_dir / f"shard_{si}_of_2.objects.json").write_text(json.dumps(pl))
    with pytest.raises(ValueError, match="Stale config_hash"):
        ev.merge_shard_outputs(stale_dir)

    # 2. Tampering shard 0 itself (even identically across both shards) MUST also be rejected!
    stale0_dir = tmp_path / "stale_cfg0_test"
    stale0_dir.mkdir()
    for si, subset in enumerate((records[:2], records[2:])):
        pl = {
            "shard_idx": si,
            "num_shards": 2,
            "ckpt_sha256": cfg1_tampered["ckpt_sha256"],
            "img_size": cfg1_tampered["img_size"],
            "tta": cfg1_tampered["tta"],
            "config": dict(cfg1_tampered),
            "expected_cohort": expected,
            "object_records": subset,
        }
        (stale0_dir / f"shard_{si}_of_2.objects.json").write_text(json.dumps(pl))
    with pytest.raises(ValueError, match="Stale config_hash"):
        ev.merge_shard_outputs(stale0_dir)

    # 3. Legacy PR-2H shards (missing ckpt_sha256/img_size/tta top-level headers, valid config_hash) STILL merge!
    legacy_dir = tmp_path / "legacy_pr2h_compat"
    legacy_dir.mkdir()
    leg_cfg = {"mode": "strict", "img_size": 1024, "tta": "hflip_ms640"}
    leg_cfg["config_hash"] = ev.compute_config_hash(leg_cfg)
    for si, subset in enumerate((records[:2], records[2:])):
        pl = {
            "shard_idx": si,
            "num_shards": 2,
            "config": dict(leg_cfg),
            "expected_cohort": expected,
            "object_records": subset,
        }
        (legacy_dir / f"shard_{si}_of_2.objects.json").write_text(json.dumps(pl))
    merged_leg = ev.merge_shard_outputs(legacy_dir)
    assert merged_leg["config"]["cohort_verified"] is True


def test_pr2i_spin2_i04_standalone_aggregation_rejects_duplicate_keys() -> None:
    records, _ = _make_cohort_records(include_hmm=False)
    dup_records = list(records) + [copy.deepcopy(records[0])]
    with pytest.raises(RuntimeError, match="duplicate object record"):
        ev.aggregate_streaming_metrics(dup_records, config_meta={"img_size": 1024})


def test_pr2i_spin2_spread_protect_last_recent_policy_polish() -> None:
    # When r > 0 (`spread_r1`), recent_ids already preserves `t-1` (index n_hist - 1), so
    # `older_ids` should NOT over-protect `t-2` (index n_hist - 2) when `t-2` is occluded!
    n_hist = 20
    cap = 6
    hist = []
    for i in range(n_hist):
        occ = 0.05 if i in (n_hist - 1, n_hist - 2) else 0.90
        hist.append(SimpleNamespace(frame_idx=i + 1, fed_pos=i, occ_prob=occ, q_score=occ))

    # Policy "spread" (r=0): `spread_protect_last=True` protects t-1 (index 19).
    sel_spread = ev.select_memory_indices(
        hist, max_mem=cap, policy="spread", spread_v2=True, spread_protect_last=True
    )
    assert (n_hist - 1) in sel_spread

    # Policy "spread_r1" (r=1): recent_ids locks t-1 (index 19), while older_ids nudges occluded t-2 (index 18) away!
    sel_r1_off = ev.select_memory_indices(
        hist, max_mem=cap, policy="spread_r1", spread_v2=True, spread_protect_last=False
    )
    sel_r1_on = ev.select_memory_indices(
        hist, max_mem=cap, policy="spread_r1", spread_v2=True, spread_protect_last=True
    )
    assert (n_hist - 1) in sel_r1_on
    assert (n_hist - 2) not in sel_r1_on
    assert sel_r1_on == sel_r1_off


def test_pr2i_spin3_i11_exact_shard_index_set_equality(tmp_path: Path) -> None:
    # (P2-1): Shard indices [0, 1, 9] with num_shards=2 MUST be rejected (exact set equality)!
    records, expected = _make_cohort_records(include_hmm=False)
    bad_dir = tmp_path / "extra_shard_idx"
    bad_dir.mkdir()
    cfg = {"mode": "strict", "img_size": 1024, "tta": "none", "ckpt_sha256": "bb" * 32}
    cfg["config_hash"] = ev.compute_config_hash(cfg)
    for fname, s_idx, subset in (
        ("shard_0_of_2.objects.json", 0, records[:2]),
        ("shard_1_of_2.objects.json", 1, records[2:]),
        ("shard_9_of_2.objects.json", 9, []),
    ):
        pl = {
            "shard_idx": s_idx,
            "num_shards": 2,
            "ckpt_sha256": cfg["ckpt_sha256"],
            "img_size": cfg["img_size"],
            "tta": cfg["tta"],
            "config": dict(cfg),
            "expected_cohort": expected,
            "object_records": subset,
        }
        (bad_dir / fname).write_text(json.dumps(pl))
    with pytest.raises(ValueError, match="out of range"):
        ev.merge_shard_outputs(bad_dir)


def test_pr2i_spin4_p2_non_integer_shard_indices_rejected(tmp_path: Path) -> None:
    # Exact Astra Spin-3 P2 repro: `[0, 1.5]`, `[-0.5, 1]`, `[False, True]`, float `num_shards=2.0` MUST fail!
    records, expected = _make_cohort_records(include_hmm=False)
    cfg = {"mode": "strict", "img_size": 1024, "tta": "none", "ckpt_sha256": "cc" * 32}
    cfg["config_hash"] = ev.compute_config_hash(cfg)

    for case_name, num_sh, idx_pair in (
        ("float_hi", 2, (0, 1.5)),
        ("float_neg", 2, (-0.5, 1)),
        ("bool_idx", 2, (False, True)),
        ("float_num_shards", 2.0, (0, 1)),
    ):
        c_dir = tmp_path / case_name
        c_dir.mkdir()
        for fi, (s_idx, subset) in enumerate(zip(idx_pair, (records[:2], records[2:]))):
            pl = {
                "shard_idx": s_idx,
                "num_shards": num_sh,
                "ckpt_sha256": cfg["ckpt_sha256"],
                "img_size": cfg["img_size"],
                "tta": cfg["tta"],
                "config": dict(cfg),
                "expected_cohort": expected,
                "object_records": subset,
            }
            (c_dir / f"shard_{fi}_of_2.objects.json").write_text(json.dumps(pl))
        with pytest.raises(ValueError, match="Non-integer"):
            ev.merge_shard_outputs(c_dir)
