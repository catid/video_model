#!/usr/bin/env python3
"""Tests + authoritative cumulative bench for Task G13-C (`g13_walnut_fast_stack_v1.py`).

CPU (fake features, no CUDA):
  - hygiene;
  - ladder configs;
  - refcount semantics across handles uninstalled in arbitrary order;
  - canonical re-layering on out-of-order acquire and on per-feature toggles;
  - external detection;
  - error rollback;
  - zero-residue fingerprint (detects a leaked swap; clean after uninstall).
GPU (real 400M H4-K4 HHAAHHAA, Walnut production GMoE semantics, dense-trunk stack + G1 ALL):
  - every real feature installs;
  - 2 handles in both uninstall orders;
  - toggle re-layering (G8-A stays on top of G4);
  - idempotence;
  - fingerprint identical to pre-install after the last uninstall;
  - forward bit-identical to the untouched model after uninstall;
  - regional `fullgraph=True` compile + `DDP(static_graph=True)` training;
  - inductor-kernel spill / barrier audit of a composed run.
CLI:
  - `--mode ladder --shape BxTxS`: one shape per process. Interleaved cumulative A/B over the ladder
    prod -> +G9 -> +G11-A -> +G12-B(+Gluon) -> +G13, plus parity vs prod (forward bits / cos, grad cos vs a
    replay control).
  - `--mode ddp_smoke`: multi-rank DDP smoke under `cache/tmp_g12_infra/run_2node.sh`.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs

CACHE = Path(os.environ.get("G13_CACHE_DIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_g13"))
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
LAB = "/home/catid/gb300_runs/alf_128m/repo/gb300_speedup_lab/walnut_h4k4_lab/"
STACK_FILES = ["g13_walnut_fast_stack_v1.py", "gmoe_bf16_align128_bwd_dw.py", "g5_elem_memcpy_fusions.py",
               "g8_gmoe_gather_opt.py", "g8_rmsnorm_sm103.py", "g8_gn_sm103.py", "g8_trunk_bw_fusions.py",
               "g9_fused_rmsnorm_quant_sm103.py", "g11_kernel_opt_sm103.py", "g11_sdpa_bprop_sm103.py",
               "g12_kernel_opt_sm103.py", "g12_hyena_prefft_gluon_sm103.py", "hyena_a_to_h_and_seam_fusions.py",
               "g13_det_muon_zclip_sm103.py", "g13_kernel_opt_sm103.py", "g13_gmoe_fc1_gluon_sm103.py",
               "g14_det_ddp_cpp_and_okls_sm103.py", "g14_opt_step_sm103.py",
               "g14_gmoe_bwd_sm103.py", "g14_gmoe_wgrad_gather_v2_sm103.py",
               "g9_vos_aug_motion_exposure_sm103.py"]

# Wired but default-off until dual audit (flip the config default + empty this tuple on sign-off).
PENDING_AUDIT: tuple[str, ...] = ()


def full_cfg() -> Any:
    """Every wired feature (default + PENDING_AUDIT): the GPU tests exercise the full 18-feature stack."""
    return fs.WalnutFastStackV1Config(**{n: True for n in PENDING_AUDIT})

# =============================================================================
# CPU: fake-feature registry tests
# =============================================================================


class _FakeWorld:
    """Fake features that bind a recorded wrapper chain on a dummy model (`model.chain`) + one process global."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.glob = types.ModuleType("gb300_speedup_lab._g13_fake_target")
        self.glob.fn = lambda: "orig"
        sys.modules[self.glob.__name__] = self.glob

    def specs(self, fail: str | None = None) -> tuple[fs.FeatureSpec, ...]:
        def mk_model(name: str, rung: str) -> fs.FeatureSpec:
            def patch(m: Any, o: Any, c: Any) -> Any:
                if name == fail:
                    raise RuntimeError("boom")
                self.calls.append(f"+{name}")
                m.chain.append(name)
                m.__dict__[f"_fake_{name}"] = True
                return {"ok": name}

            def unpatch(m: Any, r: Any, o: Any) -> Any:
                self.calls.append(f"-{name}")
                assert m.chain and m.chain[-1] == name, f"non-LIFO unpatch of {name}: {m.chain}"
                m.chain.pop()
                m.__dict__.pop(f"_fake_{name}")

            return fs.FeatureSpec(name, rung, "model", patch=patch, unpatch=unpatch,
                                  external=lambda m: m.__dict__.get(f"_ext_{name}", False))

        def mk_proc(name: str, rung: str) -> fs.FeatureSpec:
            def patch(m: Any, o: Any, c: Any) -> Any:
                self.calls.append(f"+{name}")
                prev = self.glob.fn
                self.glob.fn = lambda: f"{name}({prev()})"
                self.glob.__dict__[f"_prev_{name}"] = prev
                return {"ok": name}

            def unpatch(m: Any, r: Any, o: Any) -> Any:
                self.calls.append(f"-{name}")
                self.glob.fn = self.glob.__dict__.pop(f"_prev_{name}")

            return fs.FeatureSpec(name, rung, "process", patch=patch, unpatch=unpatch)

        def mk_opt(name: str, rung: str) -> fs.FeatureSpec:
            def patch(m: Any, o: Any, c: Any) -> Any:
                if name == fail:
                    raise RuntimeError("boom")
                self.calls.append(f"+{name}")
                m.chain.append(name)
                m.__dict__.setdefault("opt_seen", []).append(c.g11_use_lo)
                return {"use_lo": c.g11_use_lo}

            def unpatch(m: Any, r: Any, o: Any) -> Any:
                self.calls.append(f"-{name}")
                assert m.chain and m.chain[-1] == name
                m.chain.pop()

            return fs.FeatureSpec(name, rung, "model", patch=patch, unpatch=unpatch, opts=("g11_use_lo",))

        return (mk_model("a", "g9"), mk_opt("o", "g9"), mk_model("b", "g9"), mk_proc("p", "g11a"),
                mk_model("c", "g12b"), mk_proc("q", "g12b"))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Any:
    w = _FakeWorld()

    def install(fail: str | None = None) -> None:
        specs = w.specs(fail)
        monkeypatch.setattr(fs, "FEATURES", specs)
        monkeypatch.setattr(fs, "FEATURE_BY_NAME", {s.name: s for s in specs})
        monkeypatch.setattr(fs, "CANON", tuple(s.name for s in specs))
        monkeypatch.setattr(fs, "_PROC", {"refs": {}, "installed": [], "reports": {}})

    install()
    w.install = install
    yield w
    sys.modules.pop(w.glob.__name__, None)


class _Cfg:
    def __init__(self, names: list[str], **opts: Any) -> None:
        self._names = names
        self.g11_use_lo = opts.get("g11_use_lo", False)

    def wanted(self) -> list[str]:
        return list(self._names)


def _model() -> nn.Module:
    m = nn.Linear(2, 2)
    m.chain = []
    return m


def test_source_hygiene() -> None:
    src = Path(fs.__file__).read_text(encoding="utf-8")
    for bad in ("subquadratic_ops_torch", "tvm_ffi", "import warp", "from warp", "quack", "/.gemini/", "veda"):
        assert bad not in src, bad
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert all(m.split(".")[0] in ("torch", "dataclasses", "importlib", "sys", "threading", "types", "typing",
                                           "__future__", "inspect", "second_opt") for m in mods), mods


def test_ladder_configs_and_registry_order() -> None:
    assert fs.CANON[:3] == ("g4_bwd_dw", "g5_elem", "g8_gmoe")
    assert fs.CANON[12:15] == ("g13_det_norms", "g13_kernel_opts", "g13_gmoe_fc1") and fs.CANON[15] == "g14_det_ddp_okls"
    assert fs.CANON[16:] == ("g14_opt_step", "g14_gmoe_bwd") and len(fs.CANON) == 18
    assert fs.WalnutFastStackV1Config.up_to_rung("prod").wanted() == []
    g9 = fs.WalnutFastStackV1Config.up_to_rung("g9").wanted()
    assert g9 == ["g4_bwd_dw", "g5_elem", "g8_gmoe", "g8_rmsnorm", "g8_gn", "g8_trunk_bw", "g9_rmsnorm_bwd"]
    g12 = fs.WalnutFastStackV1Config.up_to_rung("g12b").wanted()
    assert g12[-3:] == ["g12_router_norm", "g12_padk", "g12_hyena_prefft"] and "g13_det_norms" not in g12
    g13 = fs.WalnutFastStackV1Config.up_to_rung("g13")
    assert g13.g13_det_norms == "auto" and g13.wanted() == [n for n in fs.CANON if fs.FEATURE_BY_NAME[n].rung != "g14"]
    assert fs.WalnutFastStackV1Config.up_to_rung("g14").wanted() == list(fs.CANON)
    dflt = fs.WalnutFastStackV1Config().wanted()                                  # default = every AUDITED feature
    assert dflt == [n for n in fs.CANON if n not in PENDING_AUDIT]
    with pytest.raises(ValueError):
        fs.WalnutFastStackV1Config.up_to_rung("g99")
    for f in fs.FEATURES:                                 # the G8-B2 / G12 router layers sit above G5's router
        assert f.scope in ("model", "process") and f.rung in fs.RUNGS
    assert fs.CANON.index("g8_gmoe") > fs.CANON.index("g4_bwd_dw")
    assert fs.CANON.index("g8_trunk_bw") > fs.CANON.index("g5_elem") < fs.CANON.index("g12_router_norm")


def test_refcount_two_handles_any_uninstall_order(fake: Any) -> None:
    for order in ((0, 1), (1, 0)):
        fake.calls.clear()
        m = _model()
        h = [fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a", "b", "p", "c", "q"])) for _ in range(2)]
        assert m.chain == ["a", "b", "c"] and fake.glob.fn() == "q(p(orig))"
        assert fake.calls == ["+a", "+b", "+p", "+c", "+q"]              # canonical; second handle: refs only
        assert fs._model_reg(m)["refs"] == {"a": 2, "b": 2, "c": 2} and fs._PROC["refs"] == {"p": 2, "q": 2}
        h[order[0]].uninstall()
        assert m.chain == ["a", "b", "c"] and fake.glob.fn() == "q(p(orig))" and len(fake.calls) == 5
        h[order[1]].uninstall()
        h[order[1]].uninstall()                                            # idempotent
        assert m.chain == [] and fake.glob.fn() == "orig" and fs._REG_KEY not in m.__dict__
        assert fs.stack_state() == {"refs": {}, "installed": []} and not fs._PROC["reports"]


def test_canonical_relayering_on_toggle_and_out_of_order_acquire(fake: Any) -> None:
    m = _model()
    h1 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["b", "c"]))
    assert m.chain == ["b", "c"]
    fake.calls.clear()
    h2 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a"]))           # `a` belongs BELOW b, c
    assert m.chain == ["a", "b", "c"] and fake.calls == ["-c", "-b", "+a", "+b", "+c"]
    fake.calls.clear()
    h1.uninstall_feature("b")                                             # toggle a middle layer off
    assert m.chain == ["a", "c"] and fake.calls == ["-c", "-b", "+c"]
    man = {r["feature"]: r for r in h1.manifest()}
    assert man["c"]["installed"] and not man["b"]["installed"] and man["c"]["refs"] == 1 and man["a"]["refs"] == 1
    h1.uninstall()
    h2.uninstall()
    assert m.chain == [] and fs._REG_KEY not in m.__dict__


def test_external_feature_is_never_touched(fake: Any) -> None:
    m = _model()
    m.__dict__["_ext_b"] = True                                           # someone else already applied `b`
    h = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a", "b", "c"]))
    assert m.chain == ["a", "c"] and {r["feature"]: r["external"] for r in h.manifest()}["b"]
    h.uninstall()
    assert m.chain == [] and m.__dict__["_ext_b"] and "+b" not in fake.calls and "-b" not in fake.calls


def test_error_rolls_back_everything_acquired(fake: Any) -> None:
    fake.install(fail="c")
    m = _model()
    keep = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["p"]))
    with pytest.raises(RuntimeError, match="boom"):
        fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a", "b", "p", "c"]))
    assert m.chain == [] and fake.glob.fn() == "p(orig)" and fs._PROC["refs"] == {"p": 1}
    keep.uninstall()
    assert fake.glob.fn() == "orig" and fs._PROC["refs"] == {}


def test_options_pinned_at_first_install_and_conflicts_rejected(fake: Any) -> None:
    m = _model()
    h1 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["b", "o"], g11_use_lo=True))
    assert m.chain == ["o", "b"] and m.opt_seen == [True]
    with pytest.raises(ValueError, match="already installed"):
        fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["o"], g11_use_lo=False))     # would silently change numerics
    assert m.chain == ["o", "b"] and fs._model_reg(m)["refs"] == {"o": 1, "b": 1}   # failed apply rolled back
    h2 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a"], g11_use_lo=False))     # `a` below `o`: re-layering
    assert m.chain == ["a", "o", "b"] and m.opt_seen == [True, True]                # re-install keeps PINNED True
    assert {r["feature"]: r["opts"] for r in h1.manifest()}["o"] == {"g11_use_lo": True}
    h1.uninstall()
    h2.uninstall()
    assert m.chain == [] and fs._REG_KEY not in m.__dict__


def test_failed_relayer_marks_failed_and_never_loops(fake: Any) -> None:
    m = _model()
    h1 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["b", "c"]))
    fake.install(fail="c")                                                  # `c` now fails on any re-install
    reg = fs._model_reg(m)
    fs._PROC.update({"refs": {}, "installed": [], "reports": {}})
    with pytest.raises(RuntimeError, match="boom"):
        fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a"]))                # unwinds b, c -> c fails re-install
    assert m.chain == ["b"] and reg["failed"] == {"c"} and "a" not in reg["refs"]
    assert {r["feature"]: r["failed"] for r in h1.manifest()}["c"]
    h1.uninstall()
    assert m.chain == [] and fs._REG_KEY not in m.__dict__


def test_deepcopied_registry_is_not_owned_by_the_copy(fake: Any) -> None:
    import copy

    m = _model()
    h = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a"]))
    twin = copy.deepcopy(m)                                                 # e.g. an EMA copy with patched methods
    reg2 = fs._model_reg(twin)
    assert reg2["copied_from"] == id(m) and reg2["refs"] == {} and twin.chain == ["a"]
    assert fs._model_reg(m)["refs"] == {"a": 1}
    h.uninstall()
    assert m.chain == [] and twin.chain == ["a"]                            # the copy is never touched by m's handle


def test_real_g12_padk_deepcopy_twin_is_external() -> None:
    """#2449 P3-1 (CPU-runnable real patcher): a deepcopy twin's inherited padK swap is external, so the original's
    handle restores it on uninstall and the twin is never unpatched by the stack."""
    import copy

    from gb300_speedup_lab.walnut_h4k4_lab import g12_kernel_opt_sm103 as g12

    cfg = fs.WalnutFastStackV1Config.up_to_rung("prod", g12_padk=True)
    c = nn.Sequential(nn.Linear(65, 64))
    hc = fs.apply_walnut_fast_stack_v1(c, config=cfg)
    assert type(c[0]) is g12._G12PadKLinear
    e = copy.deepcopy(c)
    he = fs.apply_walnut_fast_stack_v1(e, config=cfg)
    assert {r["feature"]: r["external"] for r in he.manifest()}["g12_padk"]
    hc.uninstall()
    assert type(c[0]) is nn.Linear and g12._STATE["padk"]["refs"] == 0
    he.uninstall()
    assert type(e[0]) is g12._G12PadKLinear                 # inherited by the copy; never touched by the stack


def test_det_ddp_lanes_g14a_without_g13a_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    g13a = types.ModuleType("g13a_stub")                  # hermetic: G13-A's own flag pinned off for the table
    g13a._ACTIVE = False
    monkeypatch.setitem(sys.modules, fs._LAB + "g13_det_muon_zclip_sm103", g13a)
    for inst, bad in (([], False), (["g13_det_norms"], False), (["g13_det_norms", "g14_det_ddp_okls"], False),
                      (["g14_det_ddp_okls"], True), (["g14_opt_step", "g14_det_ddp_okls"], True)):
        monkeypatch.setitem(fs._PROC, "installed", list(inst))
        if bad:
            with pytest.raises(RuntimeError, match="without g13_det_norms"):
                fs._check_det_ddp_lanes()
        else:
            fs._check_det_ddp_lanes()
    g13a._ACTIVE = True                                   # G13-A installed directly (outside the stack) -> accepted
    monkeypatch.setitem(fs._PROC, "installed", ["g14_det_ddp_okls"])
    fs._check_det_ddp_lanes()
    g13a._ACTIVE = False
    with pytest.raises(RuntimeError, match="without g13_det_norms"):
        fs._check_det_ddp_lanes()


def test_fingerprint_detects_leak_and_is_clean_after_uninstall(fake: Any) -> None:
    m = _model()
    fp0 = fs.patch_surface_fingerprint(m)
    h = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["a", "p"]))
    d = fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(m), common_only=False)
    assert "gb300_speedup_lab._g13_fake_target:fn" in d["changed"] and any("_fake_a" in k for k in d["added"])
    h.uninstall()
    d = fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(m), common_only=False)
    assert d == {"changed": [], "added": [], "removed": []}, d


def test_optional_lane_auto_skip_and_strict_raise(fake: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = fs.FeatureSpec("z", "g13", "process", patch=lambda m, o, c: None, unpatch=lambda m, r, o: None,
                          modules=("gb300_speedup_lab.walnut_h4k4_lab.__no_such_module__",), optional=True)
    monkeypatch.setattr(fs, "FEATURE_BY_NAME", {**fs.FEATURE_BY_NAME, "z": spec})
    monkeypatch.setattr(fs, "CANON", (*fs.CANON, "z"))

    class C(_Cfg):
        z = "auto"

    h = fs.apply_walnut_fast_stack_v1(_model(), config=C(["z"]))
    assert "z" in h.skipped and not h.held

    class S(_Cfg):
        z = True

    with pytest.raises(RuntimeError, match="unavailable"):
        fs.apply_walnut_fast_stack_v1(_model(), config=S(["z"]))


# -----------------------------------------------------------------------------
# GMoE router chain (G17-A1 fix #5): never clobber a foreign `_router_logits` layer; deferred G8-B2 fork
# -----------------------------------------------------------------------------


class VideoGroupedMoE(nn.Module):                      # name-matched stand-in for `router_report`
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _router_world(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """Fake router features `ra` (bottom, G5-like blind unbind) and `rb` (top), bound as `_router_logits` layers."""
    mod = types.ModuleType("gb300_speedup_lab.walnut_h4k4_lab._g13_fake_router")

    def ra_router(self: Any, z: Any) -> Any:
        return ("ra", z)

    def rb_router(self: Any, z: Any) -> Any:
        return ("rb", self.__dict__["_rb_prev"](z))

    mod.ra_router, mod.rb_router = ra_router, rb_router
    sys.modules[mod.__name__] = mod

    def mk(name: str, fn: Any, tag: str) -> fs.FeatureSpec:
        def patch(m: Any, o: Any, c: Any) -> Any:
            for g in m.modules():
                if isinstance(g, VideoGroupedMoE):
                    g.__dict__[tag] = g.__dict__.get("_router_logits")
                    g._router_logits = types.MethodType(fn, g)
            return {"ok": name}

        def unpatch(m: Any, r: Any, o: Any) -> Any:                    # blind, like G5's `_unbind`
            for g in m.modules():
                if tag in g.__dict__:
                    prev = g.__dict__.pop(tag)
                    if prev is None:
                        g.__dict__.pop("_router_logits", None)
                    else:
                        g.__dict__["_router_logits"] = prev

        return fs.FeatureSpec(name, "g9", "model", patch=patch, unpatch=unpatch)

    specs = (mk("ra", ra_router, "_ra_prev"), mk("rb", rb_router, "_rb_prev"))
    monkeypatch.setattr(fs, "FEATURES", specs)
    monkeypatch.setattr(fs, "FEATURE_BY_NAME", {x.name: x for x in specs})
    monkeypatch.setattr(fs, "CANON", tuple(x.name for x in specs))
    monkeypatch.setattr(fs, "_PROC", {"refs": {}, "installed": [], "reports": {}})
    monkeypatch.setattr(fs, "_ROUTER_LAYERS", {"ra": ("_g13_fake_router", "ra_router", "_ra_prev"),
                                               "rb": ("_g13_fake_router", "rb_router", "_rb_prev")})
    m = nn.Sequential(VideoGroupedMoE(), VideoGroupedMoE())
    return mod, m


def test_router_chain_foreign_layer_is_never_clobbered(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, m = _router_world(monkeypatch)
    try:
        h = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["ra"]))
        g = m[0]
        assert fs.router_unwind_blocked(m, ["ra"]) == []
        saved = {id(gg): gg.__dict__["_router_logits"] for gg in m}

        def foreign(self: Any, z: Any) -> Any:                         # someone else layers on top of our `ra`
            return ("foreign", saved[id(self)](z))

        for gg in m:
            gg._router_logits = types.MethodType(foreign, gg)
        assert fs.router_unwind_blocked(m, ["ra"]) == ["0", "1"]
        assert fs.router_foreign_above(m, "ra") == ["0", "1"]
        h.uninstall()                                                    # must NOT pop the foreign layer
        assert g._router_logits(1) == ("foreign", ("ra", 1))
        reg = m.__dict__[fs._REG_KEY]
        assert "ra" in reg["pending"] and reg["refs"] == {"ra": 1} and reg["installed"] == ["ra"]
        h2 = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["rb"]))      # rb lands on top: no unwind needed
        assert g._router_logits(2) == ("rb", ("foreign", ("ra", 2)))
        h2.uninstall()                                                   # rb is on top -> unwinds cleanly
        assert g._router_logits(3) == ("foreign", ("ra", 3))
        fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["ra"])).uninstall()   # refcount churn on the pending ref
        assert m.__dict__[fs._REG_KEY]["refs"] == {"ra": 1}
        assert fs.retry_pending_releases(m) == {"released": [], "still_pending": ["ra"]}
        for gg in m:                                                     # the foreign party restores its saved ref
            gg.__dict__["_router_logits"] = saved[id(gg)]
        assert fs.retry_pending_releases(m) == {"released": ["ra"], "still_pending": []}
        assert all("_router_logits" not in gg.__dict__ and "_ra_prev" not in gg.__dict__ for gg in m)
        assert fs._REG_KEY not in m.__dict__                             # zero residue
    finally:
        sys.modules.pop(mod.__name__, None)


def test_router_chain_acquire_that_must_unwind_a_blocked_layer_raises_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, m = _router_world(monkeypatch)
    try:
        h_top = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["rb"]))
        saved = {id(gg): gg.__dict__["_router_logits"] for gg in m}

        def foreign(self: Any, z: Any) -> Any:
            return ("foreign", saved[id(self)](z))

        for gg in m:
            gg._router_logits = types.MethodType(foreign, gg)
        before = (dict(m.__dict__[fs._REG_KEY]["refs"]), list(m.__dict__[fs._REG_KEY]["installed"]))
        with pytest.raises(fs.RouterChainBlocked):                       # ra must go BELOW rb -> would unwind rb
            fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["ra"]))
        assert (m.__dict__[fs._REG_KEY]["refs"], m.__dict__[fs._REG_KEY]["installed"]) == before   # all-or-nothing
        for gg in m:
            gg.__dict__["_router_logits"] = saved[id(gg)]
        h_top.uninstall()
        assert all("_router_logits" not in gg.__dict__ for gg in m) and fs._REG_KEY not in m.__dict__
    finally:
        sys.modules.pop(mod.__name__, None)


def test_router_chain_managed_layers_unwind_together_and_deferred_top_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    mod, m = _router_world(monkeypatch)
    try:
        h_top = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["rb"]))  # top layer first (no bottom yet)
        assert m[0]._router_logits.__func__ is mod.rb_router
        h_bot = fs.apply_walnut_fast_stack_v1(m, config=_Cfg(["ra"]))  # bottom arrives: canonical re-layer
        assert m.__dict__[fs._REG_KEY]["installed"] == ["ra", "rb"]
        assert m[0]._router_logits(5) == ("rb", ("ra", 5))               # deferred top layer now sits on ra
        assert fs.router_unwind_blocked(m, ["ra", "rb"]) == []           # managed layers unwind together
        assert fs.router_unwind_blocked(m, ["ra"]) == ["0", "1"]         # but never ra from under rb
        h_bot.uninstall()                                                # canonical: unwind rb, drop ra, re-add rb
        assert m[0]._router_logits.__func__ is mod.rb_router and "_ra_prev" not in m[0].__dict__
        h_top.uninstall()
        assert all("_router_logits" not in g.__dict__ for g in m) and fs._REG_KEY not in m.__dict__
    finally:
        sys.modules.pop(mod.__name__, None)


# =============================================================================
# Production 400M base (Walnut GMoE semantics emulated process-locally, exactly as the audited G9..G12 benches)
# =============================================================================

_PROD_EMU: dict[str, Any] = {}


def _install_walnut_gmoe_semantics() -> None:
    """Verbatim Walnut `VideoGroupedMoE._router_logits` (layers.py:752-805) + RoutedExperts `gluon_dims_ok` guard,
    as in the audited G9-A..G12-B benches (`cache/tmp_fp8k/g12/bench_g12h_ab.py`). Idempotent, process-local."""
    if _PROD_EMU:
        return
    import torch.nn.functional as F
    from second_opt.vos.gmoe import layers as _gl
    from second_opt.vos.gmoe.expert_ops import expert_ffn as _so_expert_ffn

    def _atleast_fp32(z: torch.Tensor) -> torch.Tensor:
        return z.float() if z.dtype in (torch.bfloat16, torch.float16) else z

    def _walnut_router_logits(self: Any, z_pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = z_pre.shape[0]
        dev_type = z_pre.device.type
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            nw = self.inner_norm.weight
            if self.per_group_norm:
                zg = z_pre.view(t, self.groups, self.d_g)
                z_unit = F.rms_norm(zg, (self.d_g,), None, self.inner_norm.eps)
                if nw is not None:
                    nw_g = (nw.to(z_pre.dtype) * self.scale_g).view(1, self.groups, self.d_g)
                    z = (z_unit * nw_g).reshape(t, self.d_model)
                else:
                    z = (z_unit * self.scale_g).reshape(t, self.d_model)
            else:
                if nw is not None:
                    z = F.rms_norm(z_pre, (self.d_model,), nw.to(z_pre.dtype) * self.scale_g, self.inner_norm.eps)
                else:
                    z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * self.scale_g
            z_rtr = _atleast_fp32(z)
            rin = z_rtr.view(t, self.groups, self.d_g)
            rw_f = self.router_w.to(z_rtr.dtype)
            if self.strict_fp32_router and dev_type == "cuda" and z_rtr.dtype == torch.float32:
                prev = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev
            else:
                logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
            if self.router_logit_scale != 1.0:
                logits = logits * self.router_logit_scale
            if self.router_logit_softcap > 0.0:
                logits = self.router_logit_softcap * torch.tanh(logits / self.router_logit_softcap)
        return z, logits

    orig_re = _gl.RoutedExperts.forward

    def _walnut_routed_experts_forward(self: Any, x: Any, idx: Any, gate: Any, *, route: Any = None) -> Any:
        dims_ok = int(self.d_in) <= 256 and int(self.d_out) <= 256 and int(self.d_ff) <= 256
        if (self.use_gluon_fc2_combine_tma or self.use_gluon_infer_resident) and not dims_ok:
            w1 = self.w1.to(x.dtype) if self.w1.dtype != x.dtype else self.w1
            w2 = self.w2.to(x.dtype) if self.w2.dtype != x.dtype else self.w2
            return _so_expert_ffn(x, idx, gate, w1, w2, self.act)
        return orig_re(self, x, idx, gate, route=route)

    _gl.VideoGroupedMoE._router_logits = _walnut_router_logits
    _gl.RoutedExperts.forward = _walnut_routed_experts_forward
    _PROD_EMU["done"] = True


def build_prod_base_400m(B: int, T: int, S: int, dev: torch.device, *, compile_regions: bool = True) -> dict[str, Any]:
    """`prod` = build_walnut_h4k4_model(HHAAHHAA) + Walnut GMoE semantics + optimizer/zclip/criterion + dense-trunk
    stack + G1 ALL (+ regional fullgraph compile). Identical to the audited benches' `prod` arm."""
    _install_walnut_gmoe_semantics()
    from second_opt.vos.gmoe import collect_gmoe_layers
    from second_opt.vos.gmoe import layers as _gl

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        _build_h4k4_optimizer_and_loss,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
        count_h4k4_params,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=S, t_len=max(8, T)), device=dev,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA")})
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    opt, crit_raw, zclip = _build_h4k4_optimizer_and_loss(model, dev)
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                        criterion=None, optimizer=opt, zclip=zclip)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=True)
    crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5, occ_mode="ia_bce",
                           boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33,
                           lovasz_error_ordered=False)
    if compile_regions:
        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    g = torch.Generator(device=dev).manual_seed(123)
    batch = {"frames": torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g),
             "prompt": (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float(),
             "targets": (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()}
    return {"model": model, "opt": opt, "zclip": zclip, "crit": crit, "gmoe": collect_gmoe_layers(model),
            "batch": batch, "params": count_h4k4_params(model)}


def _fwd_bwd(base: dict[str, Any], model: nn.Module | None = None, *, backward: bool = True) -> tuple[dict, torch.Tensor]:
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    m = model if model is not None else base["model"]
    b = base["batch"]
    dev = b["frames"].device
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
        out = m(b["frames"], b["prompt"], return_aux=True)
        loss_vos, _ = base["crit"](out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                                   aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                                   pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                                   unc_logits=out.get("unc_logits"), return_metrics=False)
        aux = aux_acc.value(device=dev) / float(max(1, aux_acc.count))
        loss = loss_vos + aux
    if backward:
        loss.backward()
    return out, loss


def _train_step(base: dict[str, Any], model: nn.Module | None = None) -> tuple[float, float, float, float, float]:
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    base["opt"].zero_grad(set_to_none=True)
    evs[0].record()
    _, loss = _fwd_bwd(base, model, backward=False)
    evs[1].record()
    loss.backward()
    evs[2].record()
    base["zclip"].clip(base["model"].parameters())
    base["opt"].step()
    for gl_ in base["gmoe"]:
        gl_.update_route_biases()
    evs[3].record()
    torch.cuda.synchronize()
    lv = float(loss.detach())
    assert lv == lv and abs(lv) < 1e6, f"non-finite loss {lv}"
    return evs[0].elapsed_time(evs[1]), evs[1].elapsed_time(evs[2]), evs[2].elapsed_time(evs[3]), evs[0].elapsed_time(evs[3]), lv


class _Snapshot:
    """Every non-parameter CUDA tensor reachable from module __dict__ / buffers + NVFP4 global state + RNG
    (the audited benches' snapshot: parity runs start from identical rings / SR seeds / counters)."""

    def __init__(self, model: nn.Module) -> None:
        from second_opt.vos import nvfp4_mlp as nv4m

        self.nv4m = nv4m
        pids = {id(p) for p in model.parameters()}
        self.tensors, seen = [], set()
        for mod in model.modules():
            for k, v in list(mod.__dict__.items()) + [(n, b) for n, b in mod.named_buffers(recurse=False)]:
                if isinstance(v, torch.Tensor) and id(v) not in pids and id(v) not in seen and v.is_cuda:
                    seen.add(id(v))
                    self.tensors.append((v, v.detach().clone()))
        self.mask = dict(nv4m._RING_SEEDED_MASK)
        self.seeds = {k: v.clone() for k, v in nv4m._GPU_SR_SEED_BUFS.items()}
        self.ctr = nv4m._SR_STEP_COUNTER
        self.rank_seeded = nv4m._SR_RANK_SEEDED
        self.rng = (torch.get_rng_state(), torch.cuda.get_rng_state())

    def restore(self) -> None:
        with torch.no_grad():
            for t, c in self.tensors:
                t.copy_(c)
        self.nv4m._RING_SEEDED_MASK.clear()
        self.nv4m._RING_SEEDED_MASK.update(self.mask)
        for k, v in self.seeds.items():
            self.nv4m._GPU_SR_SEED_BUFS[k].copy_(v)
        self.nv4m._SR_STEP_COUNTER = self.ctr
        self.nv4m._SR_RANK_SEEDED = self.rank_seeded
        torch.set_rng_state(self.rng[0])
        torch.cuda.set_rng_state(self.rng[1])


# =============================================================================
# GPU: real composition
# =============================================================================


def _routed_chain(model: nn.Module) -> list[str]:
    """Forward wrapper chain of the first RoutedExperts, outermost first ('g8', 'g4', 'prod')."""
    from second_opt.vos.gmoe.layers import RoutedExperts

    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8a
    from gb300_speedup_lab.walnut_h4k4_lab import gmoe_bf16_align128_bwd_dw as g4

    mod = next(m for m in model.modules() if isinstance(m, RoutedExperts))
    out = []
    f = mod.__dict__.get("forward")
    if f is None:
        return ["prod"]
    fn = getattr(f, "__func__", f)
    if fn is g8a._g8_routed_experts_forward:
        out.append("g8")
        inner = mod.__dict__.get(g8a._TAG)
        fn = getattr(inner, "__func__", inner)
    if fn is g4._g4_routed_experts_forward:
        out.append("g4")
    out.append("prod")
    return out


@CUDA
def test_gpu_real_stack_compose_refcount_toggle_zero_residue_bit_identical() -> None:
    dev = torch.device("cuda")
    base = build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
    model = base["model"]
    assert not fs.import_all_features().keys() - {"g13_det_norms", "g13_kernel_opts"}
    snap = _Snapshot(model)

    def fwd() -> torch.Tensor:
        snap.restore()
        with torch.no_grad():
            out, _ = _fwd_bwd(base, backward=False)
        torch.cuda.synchronize()
        return out["mask_logits"].detach().clone()

    ref = fwd()
    fp0 = fs.patch_surface_fingerprint(model)
    for order in ((0, 1), (1, 0)):
        h = [fs.apply_walnut_fast_stack_v1(model, base["opt"], config=full_cfg()) for _ in range(2)]
        man = {r["feature"]: r for r in h[0].manifest()}
        real = [n for n in fs.CANON if not fs.FEATURE_BY_NAME[n].optional]
        assert all(man[n]["installed"] and man[n]["refs"] == 2 and not man[n]["external"] for n in real), man
        assert man["g4_bwd_dw"]["report"]["patched_routed_experts"] == 4 and man["g8_gmoe"]["report"]["patched_routed_experts"] == 4
        assert man["g5_elem"]["report"]["router_cast"] == 4 and man["g8_trunk_bw"]["report"]["router_cast_fork"] == 4
        assert _routed_chain(model) == ["g8", "g4", "prod"]
        out_stack = fwd()
        assert torch.isfinite(out_stack).all()
        h3 = fs.apply_walnut_fast_stack_v1(model, config=full_cfg())                                          # 3rd ref: idempotent
        assert h3.held and _routed_chain(model) == ["g8", "g4", "prod"]
        assert {r["feature"]: r["refs"] for r in h3.manifest()}["g8_gmoe"] == 3
        # per-feature toggle: drop G4 from EVERY holder -> G8-A stays on top (canonical re-layering, no clobber)
        hx = fs.apply_walnut_fast_stack_v1(model, config=fs.WalnutFastStackV1Config.up_to_rung("prod", g4_bwd_dw=True))
        for hh in (*h, h3, hx):
            hh.uninstall_feature("g4_bwd_dw")
        assert _routed_chain(model) == ["g8", "prod"] and "g4_bwd_dw" not in fs._model_reg(model)["refs"]
        hg4 = fs.apply_walnut_fast_stack_v1(model, config=fs.WalnutFastStackV1Config.up_to_rung("prod", g4_bwd_dw=True))
        assert _routed_chain(model) == ["g8", "g4", "prod"]                                    # re-inserted BELOW G8-A
        for hh in (hg4, h3, hx):
            hh.uninstall()
        h[order[0]].uninstall()
        assert fs.stack_state()["installed"]                                                   # still held by the other
        h[order[1]].uninstall()
        assert fs.stack_state() == {"refs": {}, "installed": []}
        d = fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(model))
        assert d["changed"] == [], d["changed"][:20]
        assert torch.equal(fwd(), ref)                                                         # bit-identical untouched
    print("  [g13 compose] all real features installed (2 handles x 2 uninstall orders, toggles, re-layering); "
          "fingerprint zero-residue; forward bit-identical after uninstall")


@CUDA
def test_gpu_compiled_fullgraph_ddp_static_graph_train_with_full_stack() -> None:
    import torch.distributed as dist

    dev = torch.device("cuda")
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    base = build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
    h = fs.apply_walnut_fast_stack_v1(base["model"], base["opt"], config=full_cfg())
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    apply_regional_compile(base["model"], None, mode="default", dynamic=False, fullgraph=True,
                           compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    did = False
    if not dist.is_initialized():
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
        did = True
    try:
        ddp = nn.parallel.DistributedDataParallel(base["model"], device_ids=[0], static_graph=True,
                                                  broadcast_buffers=False, find_unused_parameters=False)
        p0 = [p.detach().clone() for p in list(base["model"].parameters())[::17]]
        losses = [_train_step(base, ddp)[4] for _ in range(3)]
        moved = sum(int(not torch.equal(a, p)) for a, p in zip(p0, list(base["model"].parameters())[::17]))
        assert all(x == x for x in losses) and moved > len(p0) // 2, (losses, moved, len(p0))
    finally:
        h.uninstall()
        if did and dist.is_initialized():
            dist.destroy_process_group()
    print(f"  [g13 compile+ddp] regional fullgraph compile + DDP(static_graph) 3 steps with the full stack: losses "
          f"{[round(x, 4) for x in losses]}, {moved}/{len(p0)} probed params moved")


@CUDA
def test_gpu_router_chain_external_g8_fork_and_foreign_layer_pending() -> None:
    """G17-A1 fix #5 on the real 400M: (a) Stage-0 G8-B2 applied before any G5 router -> external, its cast fork is
    unavailable and reported; (b) a G8-B2 applied by someone else ON TOP of the stack's G5 router is never clobbered:
    the stack's release stays pending, retried after the foreign layer leaves; zero residue at the end."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_trunk_bw_fusions as b2

    dev = torch.device("cuda")
    base = build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
    model = base["model"]
    snap = _Snapshot(model)

    def fwd() -> torch.Tensor:
        snap.restore()
        with torch.no_grad():
            out, _ = _fwd_bwd(base, backward=False)
        torch.cuda.synchronize()
        return out["mask_logits"].detach().clone()

    ref = fwd()
    fp0 = fs.patch_surface_fingerprint(model)
    # (a) Stage-0 order G8-B2 -> stack(G5 ...): fork unavailable, everything still exact
    b2.patch_walnut_h4k4_g8_trunk_bw(model)
    h = fs.apply_walnut_fast_stack_v1(model, base["opt"])
    rr = fs.router_report(model)
    assert rr["fork"] == 0 and rr["fork_unavailable_external"] == 4, rr
    assert "g8_trunk_bw" in [r["feature"] for r in h.manifest() if r["external"]]
    assert torch.isfinite(fwd()).all()
    h.uninstall()
    b2.unpatch_walnut_h4k4_g8_trunk_bw(model)
    assert fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(model))["changed"] == []
    # (b) stack owns G5 only; someone else layers G8-B2 (cast fork) on top of the stack's G5 router
    cfg = fs.WalnutFastStackV1Config.up_to_rung("prod", g5_elem=True)
    h = fs.apply_walnut_fast_stack_v1(model, config=cfg)
    b2.patch_walnut_h4k4_g8_trunk_bw(model)
    assert fs.router_report(model)["fork"] == 4
    out_on = fwd()
    h.uninstall()                                                        # must not pop the foreign fork
    reg = _unwrap_reg(model)
    assert reg is not None and "g5_elem" in reg["pending"], reg
    assert fs.router_report(model)["fork"] == 4 and torch.equal(fwd(), out_on)
    assert fs.retry_pending_releases(model)["still_pending"] == ["g5_elem"]
    b2.unpatch_walnut_h4k4_g8_trunk_bw(model)                            # foreign party leaves
    assert fs.retry_pending_releases(model) == {"released": ["g5_elem"], "still_pending": []}
    assert fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(model))["changed"] == []
    assert torch.equal(fwd(), ref)
    print("  [g17 router chain] external-first G8-B2: fork unavailable (4 reported); foreign G8-B2 over stack G5: "
          "release pending, retried after it left; zero residue, forward bit-identical")


_INFER_FIRST_INNER = r"""
import re, sys, torch
from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T
from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
dev = torch.device('cuda')
base = T.build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
h = fs.apply_walnut_fast_stack_v1(base['model'], base['opt'], config=fs.WalnutFastStackV1Config.up_to_rung(sys.argv[1]))
with torch.inference_mode():                      # FIRST touch of every lazily-created buffer happens in here
    out, _ = T._fwd_bwd(base, backward=False)
    assert torch.isfinite(out['mask_logits']).all()
print('UPSTREAM_SANITIZED', T.sanitize_upstream_inference_caches(base))
for _ in range(2):                                # then grad-mode training must not hit a stack-born inference tensor
    T._train_step(base)
torch.cuda.synchronize()
h.uninstall()
print('INNER_OK')
"""


def _san_value(x: Any, depth: int = 0) -> tuple[Any, int]:
    if depth > 6:
        return x, 0
    if isinstance(x, torch.Tensor):
        return (x.clone(), 1) if x.is_inference() else (x, 0)
    if isinstance(x, dict):
        n = 0
        for k in list(x):
            x[k], c = _san_value(x[k], depth + 1)
            n += c
        return x, n
    if isinstance(x, list):
        n = 0
        for i in range(len(x)):
            x[i], c = _san_value(x[i], depth + 1)
            n += c
        return x, n
    if isinstance(x, tuple):
        vals = [_san_value(v, depth + 1) for v in x]
        n = sum(c for _, c in vals)
        return (tuple(v for v, _ in vals) if n else x), n
    return x, 0


def sanitize_upstream_inference_caches(base: dict[str, Any]) -> list[str]:
    """Clone inference tensors cached by NON-stack code (upstream `second_opt.*` modules, the prod criterion, and model
    instance caches whose attribute names are not stack-owned `_g<N>*`). Those upstream leaks (e.g. models.py
    `_coord_cache` / `_grid_cache` / `_scan_mask_cache`, loss_kernels_q4 `_SCRATCH_CACHE`, nvfp4_qkv `_EMPTY_SENTINELS`,
    VOSLossQ4Gen20D `_zero_distractor_cache`) break inference-first-then-train with the stack OFF too; they are out of
    scope here. Stack component modules (`STACK_FILES`) are never sanitized, so a leak born in the stack still fails."""
    stack = {fs._LAB + f[:-3] for f in STACK_FILES} | {fs.__name__}
    sites: list[str] = []

    def walk_obj(o: Any, path: str, seen: set[int], depth: int = 0) -> None:
        if depth > 4 or id(o) in seen:
            return
        seen.add(id(o))
        for sub in (o.modules() if isinstance(o, nn.Module) else [o]):
            if isinstance(sub, nn.Module):
                for k in list(sub._buffers):
                    b = sub._buffers[k]
                    if isinstance(b, torch.Tensor) and b.is_inference() and not re.match(r"^_g\d", k):
                        sub._buffers[k] = b.clone()
                        sites.append(f"{path}:{type(sub).__name__}._buffers.{k}")
            for k, v in list(getattr(sub, "__dict__", {}).items()):
                if k in ("_buffers", "_parameters", "_modules") or re.match(r"^_g\d", k):
                    continue
                if isinstance(v, (torch.Tensor, dict, list, tuple)):
                    nv, c = _san_value(v)
                    if c:
                        sub.__dict__[k] = nv
                        sites.append(f"{path}:{type(sub).__name__}.{k}")
                elif (hasattr(v, "__dict__") and not isinstance(v, (type, nn.Module))
                      and type(v).__module__.startswith(("second_opt", "gb300_speedup_lab"))
                      and type(v).__module__ not in stack):
                    walk_obj(v, f"{path}.{k}", seen, depth + 1)

    walk_obj(base["model"], "model", set())
    walk_obj(base["crit"], "crit", set())
    for mname, mod in list(sys.modules.items()):
        if mod is None or not mname.startswith(("second_opt.", "gb300_speedup_lab.")) or mname in stack \
                or ".test_" in mname:
            continue
        for k, v in list(vars(mod).items()):
            if k.startswith("__") or not isinstance(v, (torch.Tensor, dict, list, tuple)):
                continue
            try:
                nv, c = _san_value(v)
            except Exception:  # noqa: BLE001 - exotic containers are left alone
                continue
            if c:
                setattr(mod, k, nv)
                sites.append(f"{mname}:{k}")
    return sites


@CUDA
@pytest.mark.parametrize("rung", ["prod", "g14"])
def test_gpu_inference_mode_first_then_training_fresh_process(rung: str) -> None:
    """G17-A1 fix #5 (hermetic): in a FRESH process the very first forward runs under `torch.inference_mode()`, so every
    lazily-created cache is born as an inference tensor; after cloning the UPSTREAM / prod-criterion caches (out of
    scope, they fail with the stack off too), grad-mode training with the full 18-feature stack must work."""
    res = subprocess.run([sys.executable, "-c", _INFER_FIRST_INNER, rung], env=dict(os.environ), capture_output=True,
                         text=True, timeout=2400)
    assert res.returncode == 0 and "INNER_OK" in res.stdout, (res.stdout[-2000:], res.stderr[-4000:])
    line = next(x for x in res.stdout.splitlines() if x.startswith("UPSTREAM_SANITIZED"))
    assert "g13_walnut_fast_stack_v1" not in line
    print(f"  [g17 inference_mode first/{rung}] fresh process OK; {line[:300]}")


def _unwrap_reg(model: nn.Module) -> Any:
    return fs._unwrap(model).__dict__.get(fs._REG_KEY)


@CUDA
def test_gpu_full_stack_under_inference_mode() -> None:
    """G17-A1 fix #5: the composed 18-feature stack runs under `torch.inference_mode()` (no `._version` /
    `increment_version` on inference tensors): forward bit-identical to `no_grad`, GMoE route-bias update OK."""
    dev = torch.device("cuda")
    base = build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
    model = base["model"]
    snap = _Snapshot(model)
    h = fs.apply_walnut_fast_stack_v1(model, base["opt"])
    try:
        outs = []
        for ctx in (torch.no_grad, torch.inference_mode):
            snap.restore()
            with ctx():
                out, _ = _fwd_bwd(base, backward=False)
                outs.append(out["mask_logits"].detach().clone())
                for gl_ in base["gmoe"]:
                    gl_.update_route_biases()
            torch.cuda.synchronize()
        assert outs[1].is_inference() and torch.isfinite(outs[1]).all()
        assert torch.equal(outs[0], outs[1].clone())
    finally:
        h.uninstall()
    print("  [g17 inference_mode] 18-feature stack: inference_mode forward == no_grad forward (bitwise), "
          "route-bias update OK")


@CUDA
def test_gpu_g14_gmoe_bwd_in_stack_bit_exact_grads() -> None:
    """G14-B GO #1+#2 layered on the other 17 features. In-situ: EVERY GMoE bwd call of a full fwd+bwd also runs the
    recorded G8 `_bwd_v2_impl` on the same inputs -> dx / dgate / dW1 / dW2 bitwise equal, fast path taken, 0
    fallbacks. End-to-end: all param grads bitwise equal on/off the feature (asserted iff the run-to-run control is
    deterministic, else report-only). Toggling the feature off restores G8's impl; zero residue."""
    from gb300_speedup_lab.walnut_h4k4_lab import g8_gmoe_gather_opt as g8m

    dev = torch.device("cuda")
    base = build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
    model = base["model"]
    orig_impl = g8m._bwd_v2_impl
    h17 = fs.apply_walnut_fast_stack_v1(model, base["opt"], config=fs.WalnutFastStackV1Config(g14_gmoe_bwd=False))
    assert "g14_gmoe_bwd" not in fs.stack_state()["installed"] and g8m._bwd_v2_impl is orig_impl
    snap = _Snapshot(model)
    params = [p for p in model.parameters() if p.requires_grad]

    def grads() -> list[torch.Tensor]:
        snap.restore()
        for p in params:
            p.grad = None
        _fwd_bwd(base)
        torch.cuda.synchronize()
        return [p.grad.detach().clone() if p.grad is not None else None for p in params]

    def n_diff(a: list, b: list) -> int:
        return sum(int((x is None) != (y is None) or (x is not None and not torch.equal(_bits(x), _bits(y))))
                   for x, y in zip(a, b))

    insitu = {"calls": 0, "bad": 0}
    try:
        grads()                                                            # warm-up (lazy caches / autotune)
        g_a, g_a2 = grads(), grads()
        ctrl = n_diff(g_a, g_a2)
        g14b = fs._mod("g14_gmoe_bwd_sm103")
        hb = fs.apply_walnut_fast_stack_v1(model, config=fs.WalnutFastStackV1Config.up_to_rung("prod", g14_gmoe_bwd=True))
        assert fs.stack_state()["installed"][-1] == "g14_gmoe_bwd" and g8m._bwd_v2_impl is not orig_impl
        real_impl = g14b.g14_bwd_v2_impl

        def spy(*args: Any) -> Any:
            ref = g14b._original()(*[x.clone() if isinstance(x, torch.Tensor) else x for x in args])
            out = real_impl(*args)
            insitu["calls"] += 1
            insitu["bad"] += sum(int(not torch.equal(_bits(o), _bits(r))) for o, r in zip(out, ref))
            return out

        n0 = dict(g14b.G14B_STATS)
        g14b.g14_bwd_v2_impl = spy
        try:
            grads()
        finally:
            g14b.g14_bwd_v2_impl = real_impl
        g_b = grads()
        n1 = dict(g14b.G14B_STATS)
        fast = n1.get("bwd_g14", 0) - n0.get("bwd_g14", 0)
        fb = n1.get("bwd_fallback", 0) - n0.get("bwd_fallback", 0) + n1.get("bwd_passthrough", 0) - n0.get("bwd_passthrough", 0)
        assert insitu["calls"] > 0 and insitu["bad"] == 0, insitu
        assert fast == 2 * insitu["calls"] and fb == 0, (n0, n1, insitu)
        nd = n_diff(g_a, g_b)
        if ctrl == 0:
            assert nd == 0, f"{nd}/{len(params)} param grads differ with g14_gmoe_bwd"
        hb.uninstall()
        assert "g14_gmoe_bwd" not in fs.stack_state()["installed"] and g8m._bwd_v2_impl is orig_impl
        g_c = grads()
        if ctrl == 0:
            assert n_diff(g_a, g_c) == 0
        assert all(g is None or torch.isfinite(g).all() for g in g_b)
    finally:
        h17.uninstall()
    assert fs.stack_state() == {"refs": {}, "installed": []} and g8m._bwd_v2_impl is orig_impl
    print(f"  [g14 gmoe bwd] in-situ {insitu['calls']} GMoE bwd calls x 4 outputs bitwise == G8, {fast} fast-path calls, "
          f"0 fallbacks; e2e param grads differ on/off: {nd}/{len(params)} (run-to-run control {ctrl}/{len(params)}"
          f"{'' if ctrl == 0 else ', report-only'}); toggle-off restores G8 _bwd_v2_impl")

_SPILLS_INNER = r"""
import torch
from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T
from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
dev = torch.device('cuda')
torch._dynamo.config.cache_size_limit = 64
base = T.build_prod_base_400m(1, 8, 256, dev, compile_regions=False)
h = fs.apply_walnut_fast_stack_v1(base['model'], base['opt'], config=T.full_cfg())
from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
apply_regional_compile(base['model'], None, mode='default', dynamic=False, fullgraph=True, compile_gdn2_prologue=True, patch_1x1_channels_last=False)
for _ in range(2):
    T._train_step(base)
torch.cuda.synchronize()
print('INNER_OK')
"""


# Inductor kernel families that already spill in the `prod` base without the stack, measured on fresh caches by
# `cache/tmp_g13/attr_spills.py`: prod 415 inductor PTX / stack 417, identical spill set, 0 non-assert barriers in
# either. Report-only (upstream regional-compile output). Any other spilling inductor kernel fails the gate.
_PROD_BASELINE_SPILL_FAMILIES = (
    "triton_red_fused__adaptive_avg_pool2d__to_copy_cat_clamp_mul_ones_like_rsub_sigmoid_slice_sub_sum_unsqueeze_view_",
)


@CUDA
def test_gpu_composed_run_kernel_audit() -> None:
    """Every Triton PTX compiled by a full-stack train run: inductor-generated kernels must be 0/0/0 B (-O3 & RA2);
    a divergent-barrier finding is only accepted on inductor's `tl.device_assert` bounds-check path (the kernel
    carries `__assertfail`; G12-C #2378 analysis). Hand-written kernels are the audited components (and upstream):
    report-only here."""
    import shutil

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import DEFAULT_FLAG_SETS, ptxas_stats, scan

    root = CACHE / f"spills_{os.getpid()}_{int(time.time())}"
    (root / "triton").mkdir(parents=True)
    (root / "inductor").mkdir(parents=True)
    env = dict(os.environ, TRITON_CACHE_DIR=str(root / "triton"), TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"))
    try:
        res = subprocess.run([sys.executable, "-c", _SPILLS_INNER], env=env, capture_output=True, text=True, timeout=2400)
        assert res.returncode == 0 and "INNER_OK" in res.stdout, res.stderr[-4000:]
        ptxs = sorted((root / "triton").rglob("*.ptx"))
        gen = [p for p in ptxs if p.name.startswith("triton_")]
        assert len(gen) >= 20, len(gen)
        bad, assert_path, hand, baseline = [], [], {}, {}
        for p in ptxs:
            txt = p.read_text()
            row = []
            if scan(txt):
                if p in gen and "__assertfail" in txt:
                    assert_path.append(p.name)
                else:
                    row.append("divergent_barrier")
            for flags in DEFAULT_FLAG_SETS:
                regs, stack, sst, sld = ptxas_stats(str(p), flag_sets=(flags,), arch="sm_103a", tmp_dir=str(root))
                if (stack, sst, sld) != (0, 0, 0):
                    row.append((" ".join(flags), stack, sst, sld))
            if row:
                if p in gen and p.name.startswith(_PROD_BASELINE_SPILL_FAMILIES) and "divergent_barrier" not in row:
                    baseline[p.name] = row
                elif p in gen:
                    bad.append((p.name, row))
                else:
                    hand.setdefault(p.name, row)
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / "g13_kernel_audit.json").write_text(json.dumps(
            {"inductor_generated": len(gen), "hand_written": len(ptxs) - len(gen), "inductor_bad": bad,
             "inductor_assert_path_barriers": sorted(set(assert_path)), "inductor_prod_baseline_report_only": baseline,
             "hand_written_report_only": hand}, indent=1))
        assert not bad, bad[:20]
        print(f"  [g13 kernel audit] {len(gen)} inductor PTX x {len(DEFAULT_FLAG_SETS)} flag sets: 0/0/0 B except "
              f"{len(baseline)} prod-baseline (report-only), 0 non-assert barriers ({len(set(assert_path))} assert-path); "
              f"{len(ptxs) - len(gen)} hand-written report-only ({len(hand)} flagged)")
    finally:
        shutil.rmtree(root, ignore_errors=True)


# =============================================================================
# CLI: authoritative cumulative ladder + multi-rank smoke
# =============================================================================


def ladder(a: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    B, T, S = (int(v) for v in a.shape.split("x"))
    base = build_prod_base_400m(B, T, S, dev, compile_regions=True)
    model = base["model"]
    fs.import_all_features()
    rungs = [r for r in a.rungs.split(",") if r]
    assert rungs[0] == "prod"
    cur: dict[str, Any] = {"h": None, "rung": None}
    reports: dict[str, Any] = {}

    def set_rung(r: str) -> None:
        if cur["rung"] == r:
            return
        if cur["h"] is not None:
            cur["h"].uninstall()
            cur["h"] = None
        if r != "prod":
            cur["h"] = fs.apply_walnut_fast_stack_v1(model, base["opt"], config=fs.WalnutFastStackV1Config.up_to_rung(r))
            if r not in reports:
                reports[r] = {"held": list(cur["h"].held), "skipped": dict(cur["h"].skipped),
                              "manifest": [x for x in cur["h"].manifest() if x["installed"]]}
        cur["rung"] = r

    for r in rungs:                                            # warm every rung (compile / autotune / ring seeding)
        set_rung(r)
        for _ in range(int(a.warmup)):
            _train_step(base)
    print(f"[{time.strftime('%H:%M:%S')}] {a.shape} warm", flush=True)
    parity: dict[str, Any] = {}
    if a.parity:
        snap = _Snapshot(model)
        rw: dict[str, torch.Tensor] = {}

        def surrogate(out: dict) -> torch.Tensor:
            tot = torch.zeros((), device=dev)
            for k, t in sorted(out.items()):
                if isinstance(t, torch.Tensor) and t.is_floating_point() and t.requires_grad:
                    if k not in rw:
                        gg = torch.Generator(device=dev).manual_seed(abs(hash(k)) % (2 ** 31))
                        rw[k] = torch.randn(t.shape, device=dev, generator=gg)
                    tot = tot + (t.float() * rw[k]).mean()
            return tot

        par: dict[str, dict] = {}
        from second_opt.vos import hyena_nd as _hnd

        def _fft_noise_ctx(on: bool) -> Any:
            """G11-A's accepted control: the production FFT conv output + i.i.d. 3e-3 relative noise (deterministic
            hash noise), i.e. the Toeplitz-vs-FFT error scale, so the G11-A rung's grad cos is judged in-run."""
            import contextlib

            @contextlib.contextmanager
            def ctx() -> Any:
                if not on:
                    yield
                    return
                orig = _hnd.nvsubq_fused_fftconv2d_btchw

                def noisy(*a_: Any, **k_: Any) -> Any:
                    out_ = orig(*a_, **k_)
                    idx = torch.arange(out_.numel(), device=out_.device, dtype=torch.float32).view(out_.shape)
                    u = torch.frac(torch.sin(idx * 12.9898) * 43758.5453) * 2.0 - 1.0
                    return (out_.float() + u * (3e-3 * 1.7320508 * out_.float().pow(2).mean().sqrt())).to(out_.dtype)

                _hnd.nvsubq_fused_fftconv2d_btchw = noisy
                try:
                    yield
                finally:
                    _hnd.nvsubq_fused_fftconv2d_btchw = orig
            return ctx()

        arms = ["prod", "prod_replay", "prod_fft_noise3e-3"] + rungs[1:]
        for arm in arms:
            set_rung("prod" if arm.startswith("prod") else arm)
            snap.restore()
            base["opt"].zero_grad(set_to_none=True)
            with _fft_noise_ctx(arm == "prod_fft_noise3e-3"):
                out, loss = _fwd_bwd(base, backward=False)
                surrogate(out).backward()
            torch.cuda.synchronize()
            par[arm] = {"loss": float(loss.detach()), "mask": out["mask_logits"].detach().clone(),
                        "grads": {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}}
            del out, loss
        snap.restore()
        base["opt"].zero_grad(set_to_none=True)

        def gcos(pa: dict, pb: dict) -> float:
            dot = na = nb = 0.0
            for n, ga in pa["grads"].items():
                gb = pb["grads"].get(n)
                if ga is None or gb is None:
                    continue
                a64, b64 = ga.double(), gb.double()
                dot += float((a64 * b64).sum())
                na += float((a64 * a64).sum())
                nb += float((b64 * b64).sum())
            return dot / ((na ** 0.5) * (nb ** 0.5) + 1e-300)

        for arm in arms[1:]:
            ma, mb = par["prod"]["mask"].double().flatten(), par[arm]["mask"].double().flatten()
            parity[arm] = {"mask_bit_identical": bool(torch.equal(par["prod"]["mask"], par[arm]["mask"])),
                           "mask_cos": float((ma @ mb) / (ma.norm() * mb.norm() + 1e-300)),
                           "mask_max_abs_diff": float((ma - mb).abs().max()),
                           "grad_global_cos_vs_prod": gcos(par["prod"], par[arm]),
                           "grad_nonfinite": sum(1 for g_ in par[arm]["grads"].values() if g_ is not None and not bool(torch.isfinite(g_).all())),
                           "loss": par[arm]["loss"]}
        print("parity:", json.dumps(parity), flush=True)
        del par
        gc.collect()
        torch.cuda.empty_cache()
    rows: dict[str, list] = {r: [] for r in rungs}
    peaks = {r: 0.0 for r in rungs}
    for rd in range(int(a.rounds)):                           # interleaved; alternate direction per round
        for r in (rungs if rd % 2 == 0 else rungs[::-1]):
            set_rung(r)
            _train_step(base)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            rows[r] += [_train_step(base) for _ in range(int(a.steps))]
            peaks[r] = max(peaks[r], torch.cuda.max_memory_allocated(dev) / 2**30)
    set_rung("prod")
    res: dict[str, Any] = {}
    for r in rungs:
        rr = rows[r]
        med = lambda i: round(sorted(x[i] for x in rr)[len(rr) // 2], 3)  # noqa: E731
        res[r] = {"fwd_ms": med(0), "bwd_ms": med(1), "opt_ms": med(2), "total_ms": med(3),
                  "total_min_ms": round(min(x[3] for x in rr), 3), "total_max_ms": round(max(x[3] for x in rr), 3),
                  "peak_gib": round(peaks[r], 3), "n_steps": len(rr)}
        res[r]["delta_total_ms_vs_prod"] = round(res[r]["total_ms"] - res["prod"]["total_ms"], 3)
        res[r]["delta_pct_vs_prod"] = round(100.0 * res[r]["delta_total_ms_vs_prod"] / res["prod"]["total_ms"], 2)
        print(f"[HHAAHHAA] {a.shape:10s} {r:6s} total={res[r]['total_ms']:8.2f} (fwd={res[r]['fwd_ms']:7.2f} "
              f"bwd={res[r]['bwd_ms']:7.2f} opt={res[r]['opt_ms']:6.2f}) peak={res[r]['peak_gib']:.2f} GiB "
              f"d={res[r]['delta_total_ms_vs_prod']:+.2f} ms ({res[r]['delta_pct_vs_prod']:+.2f}%)", flush=True)
    rec = {"shape": a.shape, "pattern": "HHAAHHAA", "compiled": "regional fullgraph", "tf32": True,
           "rungs": rungs, "warmup": int(a.warmup), "steps_per_block": int(a.steps), "rounds": int(a.rounds),
           "results": res, "parity": parity, "rung_reports": reports, "params": base["params"],
           "files_sha256": {f: hashlib.sha256(open(LAB + f, "rb").read()).hexdigest() for f in STACK_FILES if os.path.exists(LAB + f)},
           "gpu": torch.cuda.get_device_name(dev), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    g14b = sys.modules.get(fs._LAB + "g14_gmoe_bwd_sm103")
    if g14b is not None:                                    # G14-B GMoE bwd path counters (fast vs fallback)
        rec["g14b_gmoe_bwd_stats"] = dict(g14b.G14B_STATS)
    print(json.dumps({"shape": a.shape, "totals": {r: res[r]["total_ms"] for r in rungs}}), flush=True)
    return rec


def ddp_smoke(a: argparse.Namespace) -> dict[str, Any]:
    """Multi-rank DDP(static_graph) smoke of the full stack (launch with cache/tmp_g12_infra/run_2node.sh)."""
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    B, T, S = (int(v) for v in a.shape.split("x"))
    base = build_prod_base_400m(B, T, S, dev, compile_regions=False)
    cfg = fs.WalnutFastStackV1Config(g13_det_norms=bool(a.g13), g13_kernel_opts=bool(a.g13))
    h = fs.apply_walnut_fast_stack_v1(base["model"], base["opt"], config=cfg)
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    apply_regional_compile(base["model"], None, mode="default", dynamic=False, fullgraph=True,
                           compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    for p in base["model"].parameters():
        dist.broadcast(p.data, 0)
    g = torch.Generator(device=dev).manual_seed(1000 + rank)                  # per-rank data
    base["batch"]["frames"] = torch.randn(base["batch"]["frames"].shape, device=dev, dtype=torch.bfloat16, generator=g)
    ddp = nn.parallel.DistributedDataParallel(base["model"], device_ids=[dev.index], static_graph=True,
                                              broadcast_buffers=False)
    ver = h.verify_ddp(ddp)
    times, losses = [], []
    for s in range(int(a.warmup) + int(a.steps)):
        r = _train_step(base, ddp)
        losses.append(r[4])
        if s >= int(a.warmup):
            times.append(r[3])
    named = [(n, p) for n, p in base["model"].named_parameters() if p.requires_grad]
    pv = torch.stack([p.detach().double().sum() for _, p in named])
    allp = [torch.zeros_like(pv) for _ in range(ws)]
    dist.all_gather(allp, pv)
    mism = [named[i][0] for i in range(len(named)) if any(not torch.equal(allp[0][i], x[i]) for x in allp)]
    res = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "shape": a.shape,
           "held": list(h.held), "skipped": list(h.skipped), "losses": [round(x, 5) for x in losses],
           "ddp_verify": fs._jsonable(ver),
           "step_ms_median": round(sorted(times)[len(times) // 2], 2), "n_params": len(named),
           "n_param_mismatch_across_ranks": len(mism), "param_mismatch_examples": mism[:8]}
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    h.uninstall()
    dist.destroy_process_group()
    if rank == 0:
        print("G13_SMOKE " + json.dumps(gathered), flush=True)
    return {"ranks": gathered}


def collect_train_state(model: nn.Module, opt: Any, zclip: Any) -> dict[str, torch.Tensor]:
    """name -> tensor for every parameter and every optimizer / zclip tensor reachable through attributes, dicts and
    lists (stable path names; pointer / address tables excluded)."""
    pid = {id(p): n for n, p in model.named_parameters()}
    out: dict[str, torch.Tensor] = {f"param/{n}": p.data for n, p in model.named_parameters()}
    seen: set[int] = set(id(p) for p in model.parameters())

    def walk(x: Any, path: str, depth: int) -> None:
        if depth > 14 or id(x) in seen:
            return
        if isinstance(x, torch.Tensor):
            seen.add(id(x))
            low = path.lower()
            if x.is_floating_point() or ("ptr" not in low and "addr" not in low and "off" not in low):
                out[path] = x
            return
        if isinstance(x, (nn.Module, type, types.FunctionType, types.MethodType, types.ModuleType)):
            return
        seen.add(id(x))
        if isinstance(x, dict):
            for k, v in x.items():
                kk = pid.get(id(k), None) if isinstance(k, torch.Tensor) else str(k)
                walk(v, f"{path}/{kk}", depth + 1)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f"{path}/{i}", depth + 1)
        elif hasattr(x, "__dict__") and not isinstance(x, (str, bytes, int, float, bool)):
            for k, v in vars(x).items():
                if k in ("param_groups_ref", "_model", "model"):
                    continue
                walk(v, f"{path}.{k}", depth + 1)

    walk(opt, "opt", 0)
    walk(zclip, "zclip", 0)
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.is_floating_point():
        return t.contiguous().view({8: torch.int64, 4: torch.int32, 2: torch.int16, 1: torch.int8}[t.element_size()])
    return t


def ddp_gate(a: argparse.Namespace) -> dict[str, Any]:
    """Live multi-node determinism gate for `walnut_fast_stack_v1`, run under `cache/tmp_g12_infra/run_2node.sh`.

    Production path: the 400M prod base with `hyb_norokls_normuon_v3`, Walnut `ema_clip.FusedGPUZClip`, and
    `register_bf16_zclip_comm_hook(prefer_cpp=True)` registered AFTER the stack. With G13 that resolves to the
    deterministic hook; without it, to A5-cpp. Also regional fullgraph compile and `DDP(static_graph)`, different data
    on every rank, and no replica sync.

    After `steps`, every parameter and every reachable optimizer / zclip tensor is compared bitwise against rank 0.
    NaN bit payloads in optimizer state, e.g. the OKLS staging buffers, are counted separately."""
    import torch.distributed as dist

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    B, T, S = (int(v) for v in a.shape.split("x"))
    base = build_prod_base_400m(B, T, S, dev, compile_regions=False)
    model, opt = base["model"], base["opt"]
    cfg = fs.WalnutFastStackV1Config.up_to_rung(a.rung)
    h = fs.apply_walnut_fast_stack_v1(model, opt, config=cfg)            # BEFORE DDP / comm-hook registration
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                           compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    g = torch.Generator(device=dev).manual_seed(1000 + rank)                  # per-rank data
    base["batch"]["frames"] = torch.randn(base["batch"]["frames"].shape, device=dev, dtype=torch.bfloat16, generator=g)
    base["batch"]["targets"] = (torch.rand(base["batch"]["targets"].shape, device=dev, generator=g) > 0.7).float()
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], static_graph=True, broadcast_buffers=False)
    from second_opt.vos import ema_clip as ec

    zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    if not ec.attach_clip_scale_to_optimizer(opt, zc):
        raise RuntimeError("attach_clip_scale_to_optimizer(ema_clip zclip) failed")
    params = [p for p in model.parameters() if p.requires_grad]
    hook_state = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=sum(p.numel() for p in params),
                                                  prefer_cpp=True)
    hook_state.zclip = zc
    res: dict[str, Any] = {"rank": rank, "world_size": ws, "host": socket.gethostname(), "shape": a.shape,
                           "rung": a.rung, "steps": int(a.steps), "held": list(h.held),
                           "hook_state_type": type(hook_state).__name__,
                           "files_sha256": {f: hashlib.sha256(open(LAB + f, "rb").read()).hexdigest()
                                            for f in STACK_FILES + ["test_g13_walnut_fast_stack_v1.py"]
                                            if os.path.exists(LAB + f)}}
    try:
        res["ddp_verify"] = fs._jsonable(h.verify_ddp(ddp))
    except RuntimeError as e:
        res["ddp_verify"] = f"REJECTED: {e}"[:300]
    times, losses = [], []
    for s in range(int(a.steps)):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.zero_grad(set_to_none=True)
        hook_state.reset_step()
        _, loss = _fwd_bwd(base, ddp)
        zc.clip(params, hook_state=hook_state)
        opt.step()
        for gl_ in base["gmoe"]:
            gl_.update_route_biases()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
        losses.append(float(loss.detach()))
    res["step_ms_median_last20"] = round(sorted(times[-20:])[len(times[-20:]) // 2], 2)
    res["loss_first_last"] = [round(losses[0], 5), round(losses[-1], 5)]
    res["hook_buckets"] = int(getattr(hook_state, "buckets_accumulated", -1))
    state = {k: v for k, v in collect_train_state(model, opt, zc).items() if v.is_cuda}   # host pinned rings: skipped
    names = sorted(state)
    allnames: list[Any] = [None] * ws
    dist.all_gather_object(allnames, names)
    res["same_tensor_set"] = all(x == names for x in allnames)
    bad_p, bad_s, maxdiff, nan_t = [], [], 0.0, []
    for n in names:
        t = state[n].detach()
        ref = t.clone()
        dist.broadcast(ref, 0)
        if not torch.equal(_bits(ref), _bits(t)):
            (bad_p if n.startswith("param/") else bad_s).append(n)
            if t.is_floating_point():
                d = (ref.double() - t.double()).abs()
                maxdiff = max(maxdiff, float(torch.nan_to_num(d, nan=float("inf")).max()))
        if t.is_floating_point() and bool(torch.isnan(t).any()):
            nan_t.append(n)
    res.update({"n_tensors": len(names), "n_params": sum(n.startswith("param/") for n in names),
                "n_opt_state": sum(n.startswith("opt") for n in names), "n_zclip": sum(n.startswith("zclip") for n in names),
                "param_mismatch": len(bad_p), "state_mismatch": len(bad_s), "mismatch_examples": (bad_p + bad_s)[:10],
                "max_abs_diff": maxdiff, "tensors_with_nan": nan_t[:20], "n_tensors_with_nan": len(nan_t),
                "okls_staging_nan": [n for n in nan_t if "stag" in n.lower()],
                "n_okls_staging_tensors": sum("stag" in n.lower() for n in names),
                "okls_staging_tensors": [n for n in names if "stag" in n.lower()][:12]})
    dist.barrier()
    gathered: list[Any] = [None] * ws
    dist.all_gather_object(gathered, res)
    h.uninstall()
    dist.destroy_process_group()
    if rank == 0:
        print("G13_GATE " + json.dumps(gathered), flush=True)
    return {"ranks": gathered}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ladder", "ddp_smoke", "ddp_gate"), required=True)
    ap.add_argument("--rung", default="g13")
    ap.add_argument("--shape", default="8x8x512")
    ap.add_argument("--rungs", default="prod,g9,g11a,g12b,g13,g14")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--parity", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--g13", type=int, default=0)
    a = ap.parse_args()
    res = {"ladder": ladder, "ddp_smoke": ddp_smoke, "ddp_gate": ddp_gate}[a.mode](a)
    if a.out and int(os.environ.get("RANK", "0")) == 0:
        out = Path(a.out)
        blob = json.loads(out.read_text()) if out.exists() else {}
        blob[a.key or f"{a.mode}_{a.shape}"] = {"result": res, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
        out.write_text(json.dumps(blob, indent=1, default=str))


if __name__ == "__main__":
    main()
