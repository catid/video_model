"""Tests for Task G21-B (`g21_phase6_4stack_composition_verify.py`): Phase-6 4-stack composition stress.

CPU (default): plan / batch kinds, the G19 freeze rule restatement vs the live `GMoEBiasFreezeSchedule`, freeze-log
auditing, ZeRO-1 ownership + state classification, named-state collection, the inference-tensor leak scanner (+ its
negative controls), the G19-B data source (pooled FDs, budget cap, deterministic fast-forward), gates, the stacked
3-patch temp worktree gate and source hygiene. GPU (CUDA + `G21B_GPU=1`): the world-size-1 lifecycle pilot.
The live 2-node run is launched with `cache/tmp_g12_infra/run_2node.sh <module> --mode lifecycle`.
"""

from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import types
import uuid
import warnings

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
from gb300_speedup_lab.walnut_h4k4_lab import g21_phase6_4stack_composition_verify as g21

LAB = pathlib.Path(__file__).resolve().parent
REPO = LAB.parents[1]
TMP_BASE = pathlib.Path(os.environ.get("G21B_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g21b"))
TMP_BASE.mkdir(parents=True, exist_ok=True)
CUDA = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("G21B_GPU") == "1"),
                          reason="GPU lifecycle pilot: CUDA + G21B_GPU=1")


# ----------------------------------------------------------------------------------------------- plan / batches
def test_plan_schedule_phases_kinds_and_progress() -> None:
    p = g21.Plan(world=2)
    ss = p.steps()
    assert len(ss) == p.total == 28 and p.fork_step == 22
    assert [s.step for s in ss] == list(range(1, 29))
    by = {ph: [s for s in ss if s.phase == ph] for ph in ("A", "A_post_eval", "B", "cont")}
    assert [len(v) for v in by.values()] == [12, 2, 8, 6]
    assert {s.shape for s in by["A"] + by["A_post_eval"]} == {(8, 8, 512)}
    assert {s.shape for s in by["B"] + by["cont"]} == {(4, 16, 512)}
    a_kinds = [set(s.kind_by_rank) for s in by["A"]]
    assert set().union(*a_kinds) == set(g21.BATCH_KINDS)                     # every kind inside stage A
    for s in ss:                                                          # void ONLY on rank 1
        assert s.kind_by_rank[0] != "void"
        if "void" in s.kind_by_rank:
            assert s.kind_by_rank == ("normal", "void")
    assert any("void" in s.kind_by_rank for s in by["A"]) and any("drop" in s.kind_by_rank for s in by["B"])
    p1 = g21.Plan(world=1)
    assert any(s.kind_by_rank == ("void",) for s in p1.steps())             # ws=1 pilot trains the void batch
    # progress spans both freeze thresholds inside the continuation (legacy 0.90 vs auto 0.94)
    prog = {s.step: p.progress(s.step) for s in ss}
    legacy_only = [s for s, v in prog.items() if 0.90 <= v < 0.94]
    frozen = [s for s, v in prog.items() if v >= 0.94]
    assert legacy_only and frozen and min(legacy_only + frozen) > p.fork_step
    assert all(0.0 <= v < 1.0 for v in prog.values())


def test_make_batch_kinds_deterministic_per_rank_and_salt() -> None:
    dev = torch.device("cpu")
    for kind in g21.BATCH_KINDS:
        b = g21.make_batch(kind, 2, 3, 32, rank=1, step=5, dev=dev)
        assert b["frames"].shape == (2, 3, 3, 32, 32) and b["frames"].dtype == torch.bfloat16
        assert b["targets"].shape == (2, 3, 1, 32, 32) and b["prompt"].shape == (2, 1, 32, 32)
        assert b["drop_pass1"] == (kind == "drop") and b["kind"] == kind
        assert bool((b["valid_frame_mask"] == 0).all()) == (kind == "void")
        assert bool((b["valid_frame_mask"] == 1).all()) == (kind != "void")
        if kind in ("empty", "void"):
            assert int(b["targets"].count_nonzero()) == 0
        if kind == "tiny":
            assert int(b["targets"].sum()) == 2 * 3 * 4 and int(b["prompt"].sum()) == 2 * 4
    x = g21.make_batch("normal", 1, 2, 16, 0, 3, dev)
    y = g21.make_batch("normal", 1, 2, 16, 0, 3, dev)
    z = g21.make_batch("normal", 1, 2, 16, 1, 3, dev)
    w = g21.make_batch("normal", 1, 2, 16, 0, 3, dev, salt=77)
    assert torch.equal(x["frames"], y["frames"]) and torch.equal(x["targets"], y["targets"])
    assert not torch.equal(x["frames"], z["frames"]) and not torch.equal(x["frames"], w["frames"])
    with pytest.raises(ValueError):
        g21.make_batch("bogus", 1, 1, 8, 0, 1, dev)


# ------------------------------------------------------------------------------------------------- freeze rule
def test_expected_auto_freeze_equals_live_g19_schedule_every_progress() -> None:
    box = {"p": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                     # "auto" must not warn
        sched = g19.GMoEBiasFreezeSchedule("auto", g21.FP8_BF16_COOLDOWN_FRAC, True, progress_fn=lambda: box["p"])
    assert sched.resolved == 1.0 - g21.FP8_BF16_COOLDOWN_FRAC
    flips = 0
    for i in range(0, 2001):
        box["p"] = i / 2000.0
        for lp in (True, False):
            caller = g21.legacy_freeze(box["p"], lp)
            assert sched.decide(caller) == g21.expected_auto_freeze(box["p"], caller), (box["p"], caller)
        flips += int(g21.legacy_freeze(box["p"]) != sched.decide(g21.legacy_freeze(box["p"])))
    assert flips > 0                                                       # legacy and auto genuinely differ
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leg = g19.GMoEBiasFreezeSchedule("legacy", g21.FP8_BF16_COOLDOWN_FRAC, True, progress_fn=lambda: 0.92)
    assert leg.decide(True) != g21.expected_auto_freeze(0.92, True)          # negative control: legacy != rule


def test_freeze_log_auditor_catches_every_failure_mode() -> None:
    ok = [[27, 26 / 28, True, False, 1, True], [28, 27 / 28, True, True, 1, False], [5, 4 / 28, False, False, 1, True]]
    assert g21.freeze_log_mismatches(ok) == []
    assert g21.freeze_log_mismatches([[27, 26 / 28, True, True, 1, False]]) == [27]      # decided like legacy
    assert g21.freeze_log_mismatches([[28, 27 / 28, True, True, 0, False]]) == [28]      # wrapper not called
    assert g21.freeze_log_mismatches([[28, 27 / 28, True, True, 1, True]]) == [28]       # moved while frozen
    assert g21.freeze_log_mismatches([[3, 2 / 28, False, False, 2, True]]) == [3]        # called twice


# ------------------------------------------------------------------------------------ ownership / classification
def test_ownership_check_exact_misplaced_duplicated_missing() -> None:
    owner = {"a": 0, "b": 1, "c": 1}
    good = g21.ownership_check([{"a"}, {"b", "c"}], owner)
    assert good["pass"] and good["n_sharded_state_params"] == 3 and good["n_owned_without_state"] == 0
    mis = g21.ownership_check([{"a", "b"}, {"c"}], owner)
    assert not mis["pass"] and mis["n_misplaced"] == 1 and mis["misplaced"][0] == ("b", 0, 1)
    dup = g21.ownership_check([{"a", "c"}, {"b", "c"}], owner)
    assert not dup["pass"] and dup["n_duplicated"] == 1 and dup["duplicated"] == ["c"]
    miss = g21.ownership_check([{"a"}, {"b"}], owner)
    assert miss["pass"] and miss["n_owned_without_state"] == 1                # reported, lazily created state
    unk = g21.ownership_check([{"zz"}, set()], owner)
    assert not unk["pass"] and unk["misplaced"][0] == ("zz", 0, None)


def test_classify_categories() -> None:
    kw = dict(sharded_params={"w.sh"}, sharded_leaves={11})
    assert g21.classify("param/w.sh", "w.sh", None, **kw) == "replicated"   # params: all-gathered -> replicated
    assert g21.classify("buf/x.route_bias", None, None, **kw) == "replicated"
    assert g21.classify("buf/x._nvfp4_amax_ring", None, None, **kw) == "rank_local"
    assert g21.classify("opt.matrix_opt.state/w.sh/m", "w.sh", 11, **kw) == "sharded"
    assert g21.classify("opt.matrix_opt._flat/0", None, 11, **kw) == "shard_local"
    assert g21.classify("opt.aux_opt.state/b/exp_avg", "b", 12, **kw) == "replicated"
    assert g21.classify("opt._parent_buf", None, None, **kw) == "replicated"
    assert g21.classify("ema/shadows/0.05/w.sh", "w.sh", None, **kw) == "sharded"
    assert g21.classify("ema/shadows/0.05/b", "b", None, **kw) == "replicated"
    assert g21.classify("zclip.muon._mu", None, None, **kw) == "replicated"


def test_expert_sync_path_is_narrow() -> None:
    non = {"blocks.6.mlp.experts.w1"}
    assert g21.expert_sync_path("opt.aux_opt.gmoe_expert_sharding._bf16_sync_plan.recv_buf", non)
    assert g21.expert_sync_path("param/blocks.6.mlp.experts.w1", non)
    assert g21.expert_sync_path("ema/shadows/0.05/blocks.6.mlp.experts.w1", non)
    assert not g21.expert_sync_path("param/blocks.4.mlp.experts.w1", non)                # owned on this rank: strict
    assert not g21.expert_sync_path("param/blocks.6.mixer.wq.weight", non)
    assert not g21.expert_sync_path("opt.matrix_opt.sub_optimizers/0._group_plans/0.V_buf", non)
    r = {"world_size": 1, "fork": {"deep_after_step1_unexplained": [], "deep_after_step1_vs_ref":
                                   {"n_mismatch": 3, "n_compared": 10}}}
    assert not g21.gate_rank(r)["checks"]["first_resumed_step_deep_state_bitwise"]      # ws=1: no carve-out at all


def test_classify_shared_zclip_tensor_under_sharded_leaf_stays_strict() -> None:
    kw = dict(sharded_params={"w.sh"}, sharded_leaves={11})
    assert g21.classify("opt.matrix_opt.clip_scale", None, 11, **kw) == "shard_local"
    assert g21.classify("opt.matrix_opt.clip_scale", None, 11, shared=True, **kw) == "replicated"


def test_classify_expert_zero1_and_ema_rules() -> None:
    kw = dict(sharded_params={"w.sh", "exp.w1"}, sharded_leaves={11}, ema_sharded_params={"w.sh"},
              bf16_synced={"exp.w1"})
    assert g21.classify("param/exp.w1", "exp.w1", None, **kw) == "bf16_synced_param"
    assert g21.classify("param/w.sh", "w.sh", None, **kw) == "replicated"
    assert g21.classify("opt.aux_opt.state/exp.w1/exp_avg", "exp.w1", 12, **kw) == "sharded"   # owner-only moments
    assert g21.classify("ema/shadows/0.05/exp.w1", "exp.w1", None, **kw) == "bf16_synced_ema"  # EMA not sharded
    assert g21.classify("ema/shadows/0.05/w.sh", "w.sh", None, **kw) == "sharded"


def test_bf16_relation_and_normwise_rel() -> None:
    torch.manual_seed(1)
    m = torch.randn(64, 32)
    assert g21.bf16_relation_ok(m, m.clone())                                   # after an FP32 sync
    assert g21.bf16_relation_ok(m, m.to(torch.bfloat16).float())                # after the BF16 all-gather
    off = m.to(torch.bfloat16).float()
    off[3, 4] = torch.nextafter(off[3, 4], torch.tensor(float("inf")))
    assert not g21.bf16_relation_ok(m, off)                                     # one FP32 ulp off: rejected
    assert not g21.bf16_relation_ok(m, m.to(torch.float16).float())             # wrong rounding: rejected
    assert not g21.bf16_relation_ok(m, m[:, :16].clone())
    assert g21.normwise_rel(m, m) == 0.0
    r = g21.normwise_rel(m, m.to(torch.bfloat16).float())
    assert 0.0 < r <= g21.BF16_EMA_REL_BOUND


class _Plan:
    def __init__(self, owner_of: dict, ws: int = 2, aux: dict | None = None) -> None:
        self.owner_of, self.world_size, self.specs_by_rank = owner_of, ws, [[] for _ in range(ws)]
        if aux is not None:
            self.aux_conv_owner_of = aux


def test_sharded_owner_maps_matrix_expert_and_ema_rule() -> None:
    m = _Tiny()
    mat = _Plan({id(m.a.weight): 1}, aux={id(m.b.weight): 0})
    exp = _Plan({id(m.b.bias): 1})
    mat.gmoe_expert_sharding = exp
    o = g21.sharded_owner_maps(m, types.SimpleNamespace(aux=types.SimpleNamespace(x=1)), mat)
    assert o.opt == {"a.weight": 1, "b.weight": 0, "b.bias": 1}
    assert o.ema == {"a.weight": 1, "b.weight": 0}                               # ShardedPowerModelEMA's own rule
    assert o.bf16_synced == {"b.bias": 1}
    # an expert plan found only inside the optimizer under a `gmoe_expert*` attribute
    mat2 = _Plan({id(m.a.weight): 0})
    o2 = g21.sharded_owner_maps(m, types.SimpleNamespace(aux_opt=types.SimpleNamespace(gmoe_expert_sharding=exp)),
                                mat2)
    assert o2.bf16_synced == {"b.bias": 1} and o2.ema == {"a.weight": 0}
    assert g21.sharded_owner_maps(m, object(), _Plan({id(m.a.weight): 0}, ws=1)).opt == {}   # ws=1: nothing sharded


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(torch.relu(self.a(x)))


def test_collect_named_state_param_keyed_and_leaf_tracking() -> None:
    torch.manual_seed(0)
    m = _Tiny()
    o1 = torch.optim.AdamW(list(m.a.parameters()), lr=1e-2)
    o2 = torch.optim.SGD(list(m.b.parameters()), lr=1e-2, momentum=0.9)
    parent = types.SimpleNamespace(matrix_opt=o1, aux_opt=o2, scratch=[torch.zeros(3)])
    m(torch.randn(5, 4)).sum().backward()
    o1.step()
    o2.step()
    zc = types.SimpleNamespace(muon=types.SimpleNamespace(_mu=torch.ones(1)), adamw=types.SimpleNamespace(_mu=torch.ones(1)))
    st = g21.collect_named_state(m, parent, zc)
    assert {k for k in st if k.startswith("param/")} == {f"param/{n}" for n, _ in m.named_parameters()}
    ea = [k for k in st if k.endswith("/exp_avg")]
    assert sorted(st[k][1] for k in ea) == ["a.bias", "a.weight"] and all(st[k][2] == id(o1) for k in ea)
    mb = [k for k in st if k.endswith("/momentum_buffer")]
    assert sorted(st[k][1] for k in mb) == ["b.bias", "b.weight"] and all(st[k][2] == id(o2) for k in mb)
    assert st["opt.scratch/0"][1] is None and st["opt.scratch/0"][2] is None
    assert "zclip.muon._mu" in st and "zclip.adamw._mu" in st
    assert g21.sharded_leaf_ids(parent, {id(m.a.weight)}) == {id(o1)}
    assert g21.sharded_leaf_ids(parent, set()) == set()
    assert {id(x) for x in g21._iter_leaves(parent)} == {id(o1), id(o2)}


# ------------------------------------------------------------------------------------------ inference leak scan
def test_scan_inference_leaks_finds_planted_tensors_and_ignores_normal_ones() -> None:
    m = _Tiny()
    m.clean_cache = {"x": torch.ones(2)}
    assert g21.scan_inference_leaks({"model": m}, module_prefixes=("g21_no_such_prefix.",)) == []
    with torch.inference_mode():
        inf = torch.ones(3)
        inf2 = torch.zeros(1)
    m.a.leaky = {"k": [inf]}                                               # nested container on a submodule
    mod = types.ModuleType("g21negtest.cachemod")
    mod._CACHE = {("dev", 1): inf2}
    sys.modules["g21negtest.cachemod"] = mod
    try:
        out = g21.scan_inference_leaks({"model": m}, module_prefixes=("g21negtest.",))
        assert any("model:a" in x and "leaky" in x for x in out), out
        assert any(x.startswith("g21negtest.cachemod._CACHE") for x in out), out
        assert len(out) == 2
        opt_like = types.SimpleNamespace(state={"p": {"buf": inf}})
        assert g21.scan_inference_leaks({"opt": opt_like}, module_prefixes=()) == ["opt.state[p][buf]"]
    finally:
        del sys.modules["g21negtest.cachemod"]


# --------------------------------------------------------------------------------------------- G19 data source
def _src(root: pathlib.Path, rank: int, pool: g19.ShardFDLRUPool) -> g21.Phase6DataSource:
    return g21.Phase6DataSource(root, rank, 2, pool)


def test_phase6_data_source_pool_bounded_budget_cap_and_resume_fast_forward() -> None:
    root = TMP_BASE / f"ds_{uuid.uuid4().hex[:6]}"
    pool = g19.ShardFDLRUPool(max_open_fds=g21.FD_POOL_CAP)
    h = g19.install_g19_phase6_hygiene(fd_pool=pool)
    try:
        s0 = _src(root, 0, pool)
        salts = [s0.next_salt() for _ in range(40)]
        st = s0.stats()
        assert 0 < st["max_open_fds"] <= g21.FD_POOL_CAP and st["per_handle_fds"] == 0, st
        assert st["pool"].get("evictions", 0) > 0, st                     # 96 paths through 16 FDs
        bc = s0.budget_check()
        assert bc["applied"] and bc["cap_holds"] and bc["tiny_expected_draws"] <= bc["tiny_cap"] + 1e-9, bc
        # a resumed source fast-forwards to the fork point and continues with the identical stream
        s1 = _src(root, 0, pool)
        s1.skip_to(25)
        assert [s1.next_salt() for _ in range(15)] == salts[25:]
        s2 = _src(root, 1, pool)                                          # other rank: different stream
        assert [s2.next_salt() for _ in range(40)] != salts
        for s in (s0, s1, s2):
            s.close()
    finally:
        h.uninstall()
    # negative control: without the G19 drop-in the upstream loader has no budget cap kwarg
    with pytest.raises(TypeError):
        g21.Phase6DataSource(root, 0, 2, pool)


# ------------------------------------------------------------------------------------------------------- gates
def _passing_res() -> dict:
    b = {"pass": True, "mismatch": {"param": 0, "opt": 0, "ema": 0, "zclip": 0, "buf": 0}, "max_abs_diff": 0.0,
         "ownership": {"pass": True}}
    return {
        "fatal": None, "boundaries": [copy.deepcopy(b) for _ in range(6)], "graph_breaks": 0, "nonfinite_losses": 0,
        "losses": [["A", 1, "8x8x512", "normal", 1.0, None, None, "hook"]],
        "eval": {"ran": True, "n_leaks": 0, "g18c_leaks": [], "negative_control_detected": True, "post_eval_steps": 2},
        "progres": {"reset_stats": True, "t16_steps": 8, "zclip_steps_after_B": [8, 8],
                    "zclip_steps_before_switch": [14, 14]},
        "fork": {"roundtrip": {"n_mismatch": 0, "n_missing_after": 0, "n_compared": 900}, "probe_bitwise_equal": True,
                 "resume_loss_max_rel_delta": 1e-5, "resume_losses": [1.0] * 6, "resume_ok": True,
                 "discriminates": True, "grads_step1_vs_ref": {"n_mismatch": 0, "n_compared": 354},
                 "deep_roundtrip": {"mismatch_all": ["zclip._total_norm_buf"], "n_compared": 3200},
                 "deep_after_step1_vs_ref": {"n_mismatch": 0, "n_compared": 3200}, "deep_after_step1_unexplained": [],
                 "replay": {"roundtrip": {"n_mismatch": 0, "n_compared": 900}, "probe_bitwise_equal": True}},
        "setups": [{"head_params_in_optimizer": True, "verify_ddp": {"ddp": True}}] * 2,
        "fallback_steps": 0, "hook_steps": 34,
        "data": {"max_open_fds": 16, "per_handle_fds": 0, "budget": {"cap_holds": True, "applied": True}},
        "freeze": {"resolved": 1.0 - g21.FP8_BF16_COOLDOWN_FRAC, "mismatch_steps": []},
        "teardowns": [{"residue_n": 0, "proc_residue_n": 0, "stacks_uninstalled": True}] * 2,
    }


_FLIPS = {
    "no_crash": lambda r: r.update(fatal="boom"),
    "all_boundaries_pass": lambda r: r["boundaries"][2].update(**{"pass": False}),
    "zero_graph_breaks": lambda r: r.update(graph_breaks=1),
    "zero_nonfinite_losses": lambda r: r.update(nonfinite_losses=1),
    "eval_zero_inference_leaks": lambda r: r["eval"].update(n_leaks=3),
    "leak_scanner_negative_control": lambda r: r["eval"].update(negative_control_detected=False),
    "eval_back_to_train_ok": lambda r: r["eval"].update(post_eval_steps=0),
    "reset_stats_called": lambda r: r["progres"].update(reset_stats=False),
    "progres_t16_steps": lambda r: r["progres"].update(t16_steps=7),
    "g18a_rewarmup_from_reset": lambda r: r["progres"].update(zclip_steps_after_B=[22, 22]),
    "fork_roundtrip_bit_identical": lambda r: r["fork"]["roundtrip"].update(n_mismatch=1),
    "fork_probe_forward_bit_identical": lambda r: r["fork"].update(probe_bitwise_equal=False),
    "resume_loss_tracks_reference": lambda r: r["fork"].update(resume_ok=False),
    "resume_gate_discriminates_broken_restore": lambda r: r["fork"].update(discriminates=False),
    "first_resumed_step_grads_and_zclip_bitwise": lambda r: r["fork"]["grads_step1_vs_ref"].update(n_mismatch=2),
    "fork_deep_restore_bit_identical": lambda r: r["fork"]["deep_roundtrip"].update(
        mismatch_all=["zclip._total_norm_buf", "opt.matrix_opt.sub_optimizers/0._group_plans/0.V_buf"]),
    "first_resumed_step_deep_state_bitwise": lambda r: r["fork"].update(deep_after_step1_unexplained=["param/x"]),
    "fork_replay_roundtrip_and_probe": lambda r: r["fork"]["replay"].update(probe_bitwise_equal=False),
    "head_params_in_optimizer": lambda r: r.update(setups=[{"head_params_in_optimizer": False,
                                                            "verify_ddp": {"ddp": True}}]),
    "g18a_hook_path_every_step": lambda r: r.update(fallback_steps=1),
    "g19_fd_pool_bounded": lambda r: r["data"].update(max_open_fds=17),
    "g19_repeat_cap_holds": lambda r: r["data"]["budget"].update(cap_holds=False),
    "g19_freeze_auto_aligned": lambda r: r["freeze"].update(mismatch_steps=[27]),
    "teardown_zero_residue": lambda r: r.update(teardowns=[{"residue_n": 1, "proc_residue_n": 0,
                                                            "stacks_uninstalled": True}]),
    "verify_ddp_ok": lambda r: r.update(setups=[{"head_params_in_optimizer": True, "verify_ddp": "REJECTED: x"}]),
}


class _LovCrit(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self._py_lov_seed = seed
        self.register_buffer("_buf_lov_seed", torch.tensor(seed, dtype=torch.int64))
        self.inner = types.SimpleNamespace(_py_lov_seed=seed + 100, _buf_lov_seed=torch.tensor(seed + 100))

    def step(self) -> None:                                               # VOSLossQ4.forward's per-call advance
        self._py_lov_seed += 1
        self._buf_lov_seed.add_(1)
        self.inner._py_lov_seed += 1
        self.inner._buf_lov_seed.add_(1)


def test_criterion_lovasz_seed_fork_roundtrip() -> None:
    a = _LovCrit(1337)
    for _ in range(22):
        a.step()
    st = g21.crit_fork_state(a)
    assert set(st) == {"crit", "crit.inner"} and st["crit"]["py"] == 1359 and int(st["crit"]["buf"]) == 1359
    b = _LovCrit(1337)                                                    # fresh rebuild: seed back at its init
    assert g21.load_crit_fork_state(b, None) == 0 and b._py_lov_seed == 1337   # upstream payload: gap stays
    assert g21.load_crit_fork_state(b, st) == 2
    assert b._py_lov_seed == a._py_lov_seed and torch.equal(b._buf_lov_seed, a._buf_lov_seed)
    assert b.inner._py_lov_seed == a.inner._py_lov_seed and torch.equal(b.inner._buf_lov_seed, a.inner._buf_lov_seed)
    a.step()
    b.step()
    assert b._py_lov_seed == a._py_lov_seed == 1360


def test_resume_metrics_exact_parity_reporting_and_discrimination() -> None:
    assert g21.bitwise_leading([1.0, 2.0, 3.0], [1.0, 2.0, 3.5]) == 2 and g21.bitwise_leading([1.0], [1.5]) == 0
    ref = [2.0, 5.0, 0.001, 3.0]
    assert g21.loss_dev(ref, ref) == 0.0
    assert g21.loss_dev(ref, [2.0, 5.0, 0.00101, 3.0]) == pytest.approx(1e-5)          # absolute below |loss| = 1
    assert g21.loss_dev(ref, [2.0, 5.005, 0.001, 3.0]) == pytest.approx(1e-3)          # relative above
    assert g21.loss_dev(ref, ref[:2]) == float("inf")
    brk = [2.0, 5.3, 0.002, 3.4]
    exact = g21.resume_metrics(ref, list(ref), list(ref), brk)
    assert exact["exact_parity_all_steps"] and exact["first_diverging_step_index"] is None and exact["resume_ok"]
    assert exact["discriminates"] and exact["replay_noise_floor"] == 0.0 and exact["resume_tol"] == 1e-3
    near = g21.resume_metrics(ref, [2.0, 5.0, 0.001, 3.0015], [2.0, 5.0, 0.001, 3.0015], brk)
    assert not near["exact_parity_all_steps"] and near["first_diverging_step_index"] == 3
    assert near["resume_ok"] and near["replay_noise_floor"] == 0.0                    # systematic, tracked, reported
    far = g21.resume_metrics(ref, [2.0, 5.2, 0.001, 3.0], [2.0, 5.2, 0.001, 3.0], brk)
    assert not far["resume_ok"] and far["first_diverging_step_index"] == 1            # fixed tol: never scaled up
    assert not g21.resume_metrics(ref, ref, ref, [2.0, 5.001, 0.001, 3.0])["discriminates"]


def test_gate_rank_positive_and_every_check_can_fail() -> None:
    g = g21.gate_rank(_passing_res())
    assert g["pass"], g
    assert set(g["checks"]) == set(_FLIPS)
    for name, flip in _FLIPS.items():
        r = _passing_res()
        flip(r)
        gg = g21.gate_rank(r)
        assert not gg["pass"] and not gg["checks"][name], name
        assert sum(not v for v in gg["checks"].values()) >= 1


def test_gate_global_totals_and_ownership() -> None:
    r0, r1 = _passing_res(), _passing_res()
    for r in (r0, r1):
        r["gate"] = g21.gate_rank(r)
    assert g21.gate_global([r0, r1])["pass"]
    r1["boundaries"][1]["mismatch"]["zclip"] = 2
    gg = g21.gate_global([r0, r1])
    assert not gg["pass"] and gg["mismatch_totals"]["zclip"] == 2
    r1["boundaries"][1]["mismatch"]["zclip"] = 0
    r0["boundaries"][0]["ownership"]["pass"] = False
    assert not g21.gate_global([r0, r1])["pass"]


# ---------------------------------------------------------------------------------- stacked 3-patch worktree
def test_stacked_patch_worktree_gate_applies_in_order_and_cleans_up() -> None:
    r = g21.stacked_patch_worktree_gate(tmp_root=TMP_BASE / "wt_test")
    assert r["pass"], json.dumps(r)[:3000]
    assert [p["patch"] for p in r["patches"]] == list(g21.PATCH_ORDER) and all(p["applied"] for p in r["patches"])
    pb = r["probe"]
    assert pb["g18_native_sites"] == pb["g18_sites"] == 29 and pb["g18_dropin_patched_on_native_tree"] == 0
    assert pb["g19_native"] and pb["g19_dropin_report"]["native"] and pb["g20_dropin_native_detect"]
    assert r["cleaned"] and not pathlib.Path(r["worktree"]).exists()
    wl = subprocess.run(["git", "worktree", "list"], cwd=str(REPO), capture_output=True, text=True).stdout
    assert "g21b_wt_" not in wl


# ------------------------------------------------------------------------------------------------- hygiene
def test_process_residue_check_detects_installed_stacks_and_clears_after_uninstall() -> None:
    """The teardown residue gate can fail: with G18-C + G19-B installed the process patch surface differs from the
    pre-install fingerprint; after the reverse-order uninstall it is identical again (0 residue)."""
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as G15
    from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18c
    from second_opt.vos import data as _data, gmoe as _gm, train_vos as _tv  # noqa: F401  (import before fp)

    fp0 = fs.patch_surface_fingerprint(None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sched = g19.GMoEBiasFreezeSchedule("auto", g21.FP8_BF16_COOLDOWN_FRAC, True, progress_fn=lambda: 0.5)
    h18 = g18c.install_g18_inference_mode_cache_guards(sweep=False)
    h19 = g19.install_g19_phase6_hygiene(fd_pool=g19.ShardFDLRUPool(4), gmoe_freeze=sched)
    try:
        live = G15.patch_residue(fp0, fs.patch_surface_fingerprint(None), None)
        assert any("update_route_biases" in k for k in live) and any("VOSShardHandle" in k for k in live), live[:20]
        assert any("attention_3d:_get_cudnn_dev_scratch" in k for k in live), live[:20]          # a G18-C site
    finally:
        h19.uninstall()
        h18.uninstall()
    assert G15.patch_residue(fp0, fs.patch_surface_fingerprint(None), None) == []


def test_source_hygiene_no_proprietary_deps_no_root_scratch() -> None:
    import ast

    bad_mods = ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack")
    for f in (LAB / "g21_phase6_4stack_composition_verify.py", pathlib.Path(__file__)):
        src = f.read_text()
        for node in ast.walk(ast.parse(src)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert n.split(".")[0] not in bad_mods, (f.name, n)
        for m in re.finditer(r"[\"'](/(?:tmp|var/tmp)[^\"']*)[\"']", src):
            assert m.group(1) == "/tmp/gb300_gpu1.lock", (f.name, m.group(1))
    msrc = (LAB / "g21_phase6_4stack_composition_verify.py").read_text()
    assert ".gemini" not in msrc and not any(b in msrc for b in bad_mods[:2])
    assert str(g21.CACHE).startswith("/home/") and g21.OUT_JSON.startswith("/home/")
    src = (LAB / "g21_phase6_4stack_composition_verify.py").read_text()
    assert "sweep_inference_mode_caches(" not in src                     # no manual sanitizer: G18-C only
    for m in re.finditer(r"(write_text|write_bytes|open\()[^\n]*", src):  # never writes into the upstream tree
        assert "b300_400m_scratch" not in m.group(0), m.group(0)


def test_files_sha256_covers_all_stack_files() -> None:
    sha = g21.files_sha256()
    for n in g21.STACK_FILES + g21.OWN_FILES:
        assert n in sha and re.fullmatch(r"[0-9a-f]{64}", sha[n]), n


_PTX_HEAD = """.visible .entry k(
)
{
ld.global.u32 %r1, [%rd1];
setp.eq.s32 %p1, %r1, 0;
@%p1 bra $L__BB0_2;
bar.sync 0;
st.global.u32 [%rd2], %r1;
ret;
$L__BB0_2:
"""


def test_barrier_finding_abort_path_waiver() -> None:
    abort = _PTX_HEAD + "call.uni __assertfail, (param0);\ntrap;\n}\n"
    live = _PTX_HEAD + "st.global.u32 [%rd3], %r1;\nret;\n}\n"
    clean = _PTX_HEAD.replace("bar.sync 0;\n", "") + "ret;\n}\n"
    assert g21.barrier_findings_waived(abort) == (1, 1)
    assert g21.barrier_findings_waived(live) == (1, 0)                           # a real finding is NOT waived
    assert g21.barrier_findings_waived(clean) == (0, 0)


# ------------------------------------------------------------------------------------------------- GPU pilot
@CUDA
def test_gpu_lifecycle_pilot_world_size_1() -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, str(LAB / "g21_phase6_4stack_composition_verify.py"), "--mode", "lifecycle",
                        "--run-id", f"pytest_{uuid.uuid4().hex[:6]}"], capture_output=True, text=True, env=env,
                       timeout=3600, cwd=str(REPO))
    line = next((x for x in r.stdout.splitlines() if x.startswith("G21B_LIFECYCLE ")), None)
    assert line is not None, r.stderr[-3000:]
    out = json.loads(line[len("G21B_LIFECYCLE "):])
    g = out["ranks"][0]["gate"]
    assert all(v for k, v in g["checks"].items() if k != "reset_stats_called"), g
