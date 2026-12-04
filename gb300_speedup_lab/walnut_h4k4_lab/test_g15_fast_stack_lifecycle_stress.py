#!/usr/bin/env python3
"""Tests for Task G15-A `g15_fast_stack_lifecycle_stress.py` (CPU unit + adversarial; the live 2-node run is the
`--mode stress` CLI under `cache/tmp_g12_infra/run_2node.sh`, recorded in
`walnut_h4k4_runs/g15_fast_stack_lifecycle_stress_gb300_bench.json`).

    pytest -q -p no:cacheprovider gb300_speedup_lab/walnut_h4k4_lab/test_g15_fast_stack_lifecycle_stress.py
"""

from __future__ import annotations

import ast
import copy
import os
import socket
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g15_fast_stack_lifecycle_stress as g15

SRC = Path(g15.__file__).read_text()


def test_source_hygiene() -> None:
    tree = ast.parse(SRC)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                assert m.split(".")[0] not in ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack"), m
    assert ".gemini" not in SRC and "/tmp/" not in SRC and "b300_400m_scratch/" not in SRC.replace(
        "edits to `b300_400m_scratch/`", "")
    assert "gpt-6-astra" not in SRC


def test_schedule_mirrors_progres_and_stage4() -> None:
    s = g15.default_schedule(3)
    order = list(s)
    assert order == ["progres_256", "progres_384", "progres_512", "stage4_interleave", "resume", "bf16_cooldown"]
    assert s["progres_256"].shapes == ((16, 8, 256),) and s["progres_384"].shapes == ((8, 8, 384),)
    assert s["progres_512"].shapes == ((8, 8, 512),)
    s4 = s["stage4_interleave"]
    assert set(s4.shapes) == {(8, 8, 512), (4, 16, 512)} and s4.stage == (4, 16, 512) and s4.steps == 6
    seen = {g15.shape_for(s4, i) for i in range(s4.steps)}
    assert seen == {(8, 8, 512), (4, 16, 512)}                       # both horizons hit inside the stage
    assert s["resume"].stage == s["bf16_cooldown"].stage == s4.stage  # no spurious stage switch after reload / CD
    assert [s[k].stage[1] for k in order[:4]] == [8, 8, 8, 16]         # exactly one T change (8 -> 16)
    # every phase's step count >= 2 for n >= 1, so each phase covers its shape(s)
    assert all(p.steps >= len(p.shapes) for p in g15.default_schedule(1).values())


def test_batches_differ_per_rank_and_step_and_are_reproducible() -> None:
    seeds = {(r, st): g15.batch_seed(r, st) for r in range(4) for st in range(1, 200)}
    assert len(set(seeds.values())) == len(seeds)
    dev = torch.device("cpu")
    a = g15.make_batch(2, 3, 16, 0, 5, dev)
    b = g15.make_batch(2, 3, 16, 0, 5, dev)
    c = g15.make_batch(2, 3, 16, 1, 5, dev)
    assert all(torch.equal(a[k], b[k]) for k in a)                   # reference == resume data stream
    assert not torch.equal(a["frames"], c["frames"])                  # per-rank data
    assert a["frames"].shape == (2, 3, 3, 16, 16) and a["targets"].shape == (2, 3, 1, 16, 16)
    assert a["prompt"].shape == (2, 1, 16, 16) and a["frames"].dtype == torch.bfloat16


def test_fallback_classification() -> None:
    d = {"g14_gmoe_bwd_sm103.bwd_fallback": 2, "g14_gmoe_bwd_sm103.bwd_g14": 9,
         "g13_kernel_opt_sm103.nvfp4_fwd_passthrough": 4, "g13_gmoe_fc1_gluon_sm103.gmoe_fc1_passthrough": 1,
         "g11_kernel_opt_sm103.fallback": 0}
    lp = g15.classify_fallbacks(d, cooldown=False)
    assert lp["unexpected"] == {"g14_gmoe_bwd_sm103.bwd_fallback": 2, "g13_kernel_opt_sm103.nvfp4_fwd_passthrough": 4,
                                "g13_gmoe_fc1_gluon_sm103.gmoe_fc1_passthrough": 1}
    cd = g15.classify_fallbacks(d, cooldown=True)
    assert cd["expected"] == {"g13_kernel_opt_sm103.nvfp4_fwd_passthrough": 4}
    assert "g14_gmoe_bwd_sm103.bwd_fallback" in cd["unexpected"] and "g11_kernel_opt_sm103.fallback" not in cd["unexpected"]
    assert g15.stats_delta({"a": 1, "b": 2}, {"a": 1, "b": 5, "c": 1}) == {"b": 3, "c": 1}
    # by-design G14-B lever-1 shape gates: expected only at exactly their constant per-step count
    bd = {"g14_opt_step_sm103.syrk_fallback": 18, "g14_opt_step_sm103.poly_fallback": 36}
    assert g15.classify_fallbacks(bd, cooldown=False, opt_steps=3)["unexpected"] == {}
    assert g15.classify_fallbacks(bd, cooldown=False, opt_steps=3)["expected"] == bd
    off = {"g14_opt_step_sm103.syrk_fallback": 19, "g14_opt_step_sm103.poly_fallback": 36}
    assert g15.classify_fallbacks(off, cooldown=False, opt_steps=3)["unexpected"] == {"g14_opt_step_sm103.syrk_fallback": 19}
    assert g15.classify_fallbacks(bd, cooldown=False)["unexpected"] == bd          # unknown step count -> unexpected
    assert g15.classify_fallbacks({"g14_opt_step_sm103.bias_prop_fallback": 3}, cooldown=True, opt_steps=3)["unexpected"]


class SelfBootstrappedMultiFrameBank(nn.Module):        # name-matched stand-in host for the CPU test
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) * 2


class _Host(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mid_corr_block = nn.Module()
        self.mid_corr_block.mf_bank = SelfBootstrappedMultiFrameBank()
        self.other = nn.Linear(4, 4)


def test_gen23_standin_exact_passthrough_and_lifecycle() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs

    m = _Host()
    x = torch.randn(3, 4)
    ref = m.mid_corr_block.mf_bank(x)
    fp0 = fs.patch_surface_fingerprint(m)
    st = g15.Gen23MFBankStandIn()
    assert st.install(m) == "mid_corr_block.mf_bank" and st.intact()
    assert torch.equal(m.mid_corr_block.mf_bank(x), ref)                       # exact pass-through
    assert m.mid_corr_block.mf_bank.mfbank_causal_best is True and m.mid_corr_block.mf_bank.mfbank_inward_logit_scale
    with pytest.raises(RuntimeError, match="already installed"):
        g15.Gen23MFBankStandIn().install(m)                                     # never double-wraps
    fp1 = fs.patch_surface_fingerprint(m)
    d = fs.fingerprint_diff(fp0, fp1, common_only=False)
    touched = g15.bank_fingerprint_keys(d["changed"] + d["added"] + d["removed"], "mid_corr_block.mf_bank")
    assert touched and all("mf_bank" in k for k in touched)                    # detector sees the bank edits
    m.other.forward = lambda z: z                                              # an unrelated patch is not "bank"
    d2 = fs.fingerprint_diff(fp1, fs.patch_surface_fingerprint(m), common_only=False)
    assert g15.bank_fingerprint_keys(d2["changed"] + d2["added"] + d2["removed"], "mid_corr_block.mf_bank") == []
    del m.other.forward
    st.uninstall()
    assert not st.intact() and "forward" not in m.mid_corr_block.mf_bank.__dict__
    assert fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(m), common_only=False) == {
        "changed": [], "added": [], "removed": []}
    # chains on top of a pre-existing instance forward (the prod base already wraps the bank) and restores it
    pre = m.mid_corr_block.mf_bank
    pre.forward = types.MethodType(lambda self_, z: type(self_).forward(self_, z) + 1, pre)
    prev_f = pre.__dict__["forward"]
    ref2 = pre(x)
    st2 = g15.Gen23MFBankStandIn()
    st2.install(m)
    assert torch.equal(pre(x), ref2) and st2.intact()
    st2.uninstall()
    assert pre.__dict__["forward"] is prev_f and torch.equal(pre(x), ref2)
    del pre.forward
    # prefix collision: `mf_bank2` is NOT inside `mf_bank`
    assert g15.bank_fingerprint_keys(["model:x.mf_bank2:forward", "model:x.mf_bank.lin:forward",
                                      "model:x.mf_bank:forward"], "x.mf_bank") == [
        "model:x.mf_bank.lin:forward", "model:x.mf_bank:forward"]


def test_patch_residue_counts_patch_surface_not_runtime_state() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs

    m = _Host()
    modname = "gb300_speedup_lab.walnut_h4k4_lab._g15_fake_mod"
    fake = types.ModuleType(modname)

    def orig_fn() -> int:
        return 1

    class K:
        def meth(self) -> int:
            return 1

    K.__module__ = modname                                               # fingerprint walks classes defined in-module
    fake.fn, fake.K, fake._LAZY, fake._HANDLE = orig_fn, K, False, None
    import sys

    sys.modules[modname] = fake
    try:
        fp0 = fs.patch_surface_fingerprint(m)
        fake._LAZY, fake._HANDLE = True, object()                       # runtime state: ignored
        m.other.cache = torch.zeros(2)                                   # per-step tensor on a module: ignored
        assert g15.patch_residue(fp0, fs.patch_surface_fingerprint(m), m) == []
        fake.fn = lambda: 2                                              # leaked module-level swap
        K.meth = lambda self: 2                                          # leaked class-attr swap
        m.other.forward = types.MethodType(lambda self, x: x, m.other)   # leaked instance patch
        r = g15.patch_residue(fp0, fs.patch_surface_fingerprint(m), m)
        assert f"{modname}:fn" in r and f"{modname}:K.meth" in r and "model:other:forward" in r
        m.other.register_forward_hook(lambda *a: None)                   # leaked hook
        assert "model:other:_forward_hooks" in g15.patch_residue(fp0, fs.patch_surface_fingerprint(m), m)
    finally:
        sys.modules.pop(modname, None)


def test_compare_states_detects_bit_flips_missing_and_signed_zero() -> None:
    a = {"x": torch.tensor([1.0, 2.0]), "y": torch.tensor([0.0]), "z": torch.ones(2)}
    b = copy.deepcopy(a)
    assert g15.compare_states(a, b)["n_mismatch"] == 0
    b["y"] = torch.tensor([-0.0])                                              # bitwise: -0 != +0
    b.pop("z")
    b["w"] = torch.ones(1)
    r = g15.compare_states(a, b)
    assert r["n_mismatch"] == 1 and r["mismatch_examples"] == ["y"] and r["n_missing_after"] == 1 and r["n_new_after"] == 1
    nan = {"q": torch.tensor([float("nan")])}
    assert g15.compare_states(nan, copy.deepcopy(nan))["n_mismatch"] == 0      # same NaN payload == equal bits
    assert g15.compare_states({"d": torch.ones(2)}, {"d": torch.ones(2, dtype=torch.float64)})["n_mismatch"] == 1


def test_train_vos_surface_used_by_harness_exists() -> None:
    from second_opt.vos import train_vos as tv

    for n in ("_to_cpu_tree", "_optimizer_fork_state", "_ema_fork_state", "_zclip_fork_state", "_rng_fork_state",
              "_s15_fork_state", "_nvfp4_fork_state", "_load_optimizer_fork_state", "_load_ema_fork_state",
              "_load_zclip_fork_state", "_load_rng_fork_state", "_load_s15_fork_state", "_load_nvfp4_fork_state",
              "_iter_stateful_optimizer_leaves", "_ZCLIP_FORK_ATTRS", "_FORK_FORMAT_VERSION", "ShardedPowerModelEMA",
              "_attach_gmoe_buffer_shadow", "_reset_nvfp4_amax_rings_safe", "_reset_s15_amax_rings_safe",
              "_clear_vos_q4_caches_safe", "_flush_optimizer_curvature", "set_fp8_enabled"):
        assert hasattr(tv, n), n


class _FakeTr:
    def __init__(self) -> None:
        torch.manual_seed(0)
        self.rank, self.ws, self.dev = 0, 1, torch.device("cpu")
        self.model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
        self.model.register_buffer("route_bias", torch.zeros(3))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.zc = types_ns(_step=torch.tensor(5, dtype=torch.int64), _mu=torch.tensor(0.5), _var=torch.tensor(0.1))
        self.ema = None
        self.sd_keys_pre = sorted(self.model.state_dict().keys())

    def step(self) -> None:
        self.opt.zero_grad()
        self.model(torch.randn(4, 8)).square().mean().backward()
        self.opt.step()


def types_ns(**kw: Any) -> Any:
    return types.SimpleNamespace(**kw)


@pytest.fixture
def gloo_world() -> Any:
    import torch.distributed as dist

    if dist.is_initialized():
        yield
        return
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_fork_save_load_roundtrip_through_train_vos_helpers(tmp_path: Path, gloo_world: Any) -> None:
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs  # noqa: F401

    tr = _FakeTr()
    for _ in range(3):
        tr.step()
    snap_m = {k: v.clone() for k, v in tr.model.state_dict().items()}
    snap_o = copy.deepcopy(tr.opt.state_dict()["state"])
    info = g15.save_fork(tr, tmp_path / "fork", step=3, total=10)  # type: ignore[arg-type]
    assert set(info["bytes"]) == {"model.pt", "rank0.pt"} and info["meta"]["fork_step"] == 3
    tr2 = _FakeTr()                                                         # fresh model + optimizer
    tr2.step()
    rep = g15.load_fork(tr2, tmp_path / "fork")  # type: ignore[arg-type]
    assert rep["opt_loaded"] == ["root"] and rep["opt_fresh"] == [] and rep["rng_restored"]
    assert all(torch.equal(snap_m[k], v) for k, v in tr2.model.state_dict().items())
    so = tr2.opt.state_dict()["state"]
    assert all(torch.equal(snap_o[p][k], so[p][k]) for p in snap_o for k in snap_o[p] if isinstance(snap_o[p][k], torch.Tensor))
    assert torch.equal(tr2.zc._mu, tr.zc._mu) and torch.equal(tr2.zc._step, tr.zc._step)
    # identical next step after resume (same data / RNG) -> bit-identical params
    torch.manual_seed(7)
    tr.step()
    torch.manual_seed(7)
    tr2.step()
    assert all(torch.equal(a, b) for a, b in zip(tr.model.parameters(), tr2.model.parameters()))


@pytest.mark.parametrize("to_disk", [True, False])
def test_edm2_archive_roundtrip_and_contamination_checks(tmp_path: Path, to_disk: bool) -> None:
    tr = _FakeTr()
    arc = g15.EDM2TailArchive(root=(tmp_path / "arc") if to_disk else None)
    for i in range(7):
        tr.step()
        arc.snap(tr, i + 1, f"d{i}")  # type: ignore[arg-type]
    if to_disk:
        assert len(list((tmp_path / "arc").glob("*.pt"))) == 7 and all("payload" not in it for it in arc.items)
    digests = [it["digest"]["0.weight"] for it in arc.items]
    assert len(set(digests)) == 7                                                   # dates really differ
    r = arc.roundtrip(tmp_path)
    assert r["dates"] == 7 and r["mismatch"] == 0 and r["checks_all_pass"] and r["tensors_compared"] == 7 * 5
    assert not (tmp_path / "arc").exists() and not list(tmp_path.glob("_g15_arc_*"))   # cleaned up
    # contamination: a callable smuggled into the archive must fail weights_only load
    arc2 = g15.EDM2TailArchive(root=tmp_path / "arc2")
    arc2.snap(tr, 1, "x")  # type: ignore[arg-type]
    blob = torch.load(arc2.items[0]["path"], weights_only=True)
    blob["model_state_dict"]["bad"] = len
    torch.save(blob, arc2.items[0]["path"])
    with pytest.raises(Exception):
        arc2.roundtrip()


def test_tensor_digest_is_bit_exact() -> None:
    x = torch.randn(1000)
    d0 = g15.tensor_digest(x)
    assert g15.tensor_digest(x.clone()) == d0
    for i in (0, 499, 999):
        y = x.clone()
        y.view(torch.int32)[i] ^= 1                                                 # 1-ulp flip anywhere
        assert g15.tensor_digest(y) != d0
    z = torch.tensor([0.0, 1.0])
    assert g15.tensor_digest(z) != g15.tensor_digest(torch.tensor([-0.0, 1.0]))      # signed zero
    assert g15.tensor_digest(torch.tensor([1.0, 2.0])) != g15.tensor_digest(torch.tensor([2.0, 1.0]))   # permutation
    assert g15.tensor_digest(torch.ones(2, 3)) != g15.tensor_digest(torch.ones(3, 2))                     # shape
    assert g15.tensor_digest(torch.ones(2)) != g15.tensor_digest(torch.ones(2, dtype=torch.bfloat16))     # dtype
    assert g15.tensor_digest(torch.tensor([True, False])) != g15.tensor_digest(torch.tensor([False, True]))
    assert g15.tensor_digest(torch.zeros(0)) == g15.tensor_digest(torch.zeros(0))
    r = g15.compare_digests({"a": d0, "b": d0}, {"a": d0, "c": d0})
    assert r["n_mismatch"] == 0 and r["n_missing_after"] == 1 and r["n_new_after"] == 1


def _ok_res() -> dict[str, Any]:
    ver = {"ddp": True, "result": {"g13_hook": True}}
    b = {"pass": True}
    return {"fatal": None, "boundaries": [b] * 8, "phases": {"p": {"fallbacks": {"unexpected": {}}}},
            "setup_a": {"verify_ddp": ver, "install_bank_touch": [], "standin_intact": True,
                        "state_dict_keys_unchanged_by_stack": True, "manifest_external": ["g8_trunk_bw"],
                        "trainer_alias_patched": True},
            "setup_b": {"verify_ddp": ver, "install_bank_touch": [], "standin_intact": True,
                        "state_dict_keys_unchanged_by_stack": True, "trainer_alias_patched": True},
            "verify_ddp_after_load": ver, "roundtrip": {"n_mismatch": 0, "n_missing_after": 0},
            "resume_equivalence": {"n_mismatch": 5}, "resume_loss_max_rel_delta": 3e-5,
            "teardown": {"uninstall_bank_touch": [], "standin_intact_after": True,
                         "stack_state": {"refs": {}, "installed": []}, "residue_n": 0, "proc_residue_n": 0},
            "standin_intact_end": True,
            "archive": {"dates": 7, "mismatch": 0, "checks_all_pass": True}}


@pytest.mark.parametrize("mut", [
    lambda r: r.update(fatal="boom"),
    lambda r: r["boundaries"].__setitem__(3, {"pass": False}),
    lambda r: r["phases"]["p"]["fallbacks"]["unexpected"].update(x=1),
    lambda r: r["setup_a"].update(verify_ddp="REJECTED: x"),
    lambda r: r.update(verify_ddp_after_load={"g13_det_norms": False}),
    lambda r: r["roundtrip"].update(n_missing_after=2),
    lambda r: r.update(resume_loss_max_rel_delta=2e-3),
    lambda r: r.pop("resume_loss_max_rel_delta"),
    lambda r: r["setup_b"].update(install_bank_touch=["model:mid_corr_block.mf_bank:forward"]),
    lambda r: r["teardown"].update(standin_intact_after=False),
    lambda r: r["setup_b"].update(state_dict_keys_unchanged_by_stack=False),
    lambda r: r["teardown"].update(residue_n=3),
    lambda r: r["archive"].update(dates=6),
    lambda r: r["setup_a"].update(manifest_external=[]),
    lambda r: r.update(boundaries=[]),
    lambda r: r["setup_b"].update(trainer_alias_patched=False),
])
def test_gate_rank_every_check_can_fail(mut: Any) -> None:
    assert g15.gate_rank(_ok_res())["pass"]
    r = _ok_res()
    mut(r)
    assert not g15.gate_rank(r)["pass"]


def test_negative_control_evaluator() -> None:
    drift = {"ranks": [{"boundaries": [{"tag": "progres_256", "mismatch": {"param": 0, "opt": 0}}]},
                       {"boundaries": [{"tag": "progres_256", "mismatch": {"param": 300, "opt": 900}}]}]}
    same = {"ranks": [{"boundaries": [{"tag": "progres_256", "mismatch": {"param": 0, "opt": 0}}]}] * 2}
    assert g15.negative_control_drifted(drift)["drifted"]
    assert not g15.negative_control_drifted(same)["drifted"]


@pytest.mark.skipif(not os.environ.get("G15_RESULT_JSON"), reason="set G15_RESULT_JSON to audit a recorded run")
def test_recorded_2node_run_passes_gate() -> None:
    import json

    d = json.loads(Path(os.environ["G15_RESULT_JSON"]).read_text())
    pos = d["stress_g14"]["result"]["ranks"]
    assert len(pos) == 2 and all(r["gate"]["pass"] for r in pos), [r["gate"] for r in pos]
    assert g15.negative_control_drifted(d["stress_g12b_neg"]["result"])["drifted"]
