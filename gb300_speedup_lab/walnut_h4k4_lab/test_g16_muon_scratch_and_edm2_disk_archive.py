#!/usr/bin/env python3
"""Tests for Task G16-B `g16_muon_scratch_and_edm2_disk_archive.py` (CPU unit + adversarial). The real-400M GPU
gates (NaN-poisoned allocator scan arms, disk archive) are the module's `--mode scan|archive` CLI, recorded in
`walnut_h4k4_runs/g16_muon_scratch_edm2_disk_gb300_bench.json`.

    pytest -q -p no:cacheprovider gb300_speedup_lab/walnut_h4k4_lab/test_g16_muon_scratch_and_edm2_disk_archive.py
"""

from __future__ import annotations

import ast
import copy
import json
import os
import shutil
import sys
import threading
import types
import uuid
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g16_muon_scratch_and_edm2_disk_archive as g16

SRC = Path(g16.__file__).read_text()
HOME_SCRATCH = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g16b/pytest")


@pytest.fixture
def home_dir() -> Any:
    d = HOME_SCRATCH / uuid.uuid4().hex[:10]
    d.mkdir(parents=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(autouse=True)
def _clean_install_state() -> Any:
    yield
    while g16._STATE["refs"]:
        g16.uninstall_g16_muon_scratch_zero_init()


def test_source_hygiene() -> None:
    tree = ast.parse(SRC)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                assert m.split(".")[0] not in ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack"), m
    assert ".gemini" not in SRC and "/tmp/" not in SRC


# ----------------------------------------------------------------------------- module-global proxy


def _fake_module(name: str, poison: bool = True) -> types.ModuleType:
    """A builder module whose `torch` hands out garbage (NaN) like a recycled caching-allocator block."""
    mod = types.ModuleType(name)
    p = types.ModuleType("torch")
    p.__getattr__ = lambda k: getattr(torch, k)                       # type: ignore[assignment]
    p.empty = lambda *a, **kw: torch.empty(*a, **kw).fill_(float("nan"))
    p.empty_like = lambda t, **kw: torch.empty_like(t, **kw).fill_(float("nan"))
    mod.torch = p if poison else torch
    exec("def build():\n    return torch.empty(64), helper()\n"
         "def helper():\n    return torch.empty_like(torch.ones(3))\n"
         "def hot_path():\n    return torch.empty(8)\n", mod.__dict__)
    sys.modules[name] = mod
    return mod


def test_proxy_zeroes_only_registered_builders_and_forwards() -> None:
    mod = _fake_module("_g16_t_mod")
    try:
        poison = mod.torch
        slot = g16._Slot("_g16_t_mod")
        assert slot.install() == "patched" and mod.torch is slot.dropin
        with g16.builder_scope(mod.build):
            a, h = mod.build()
            assert torch.equal(a, torch.zeros(64)) and torch.equal(h, torch.zeros(3))   # helper 1 frame below
            assert torch.isnan(mod.hot_path()).all()                   # not a builder: untouched
        assert torch.isnan(mod.build()[0]).all()                       # builder not registered -> pass-through
        assert mod.torch.float32 is torch.float32 and mod.torch.Tensor is torch.Tensor
        assert "float32" in slot.dropin.__dict__                       # cached after first lookup
        x = mod.torch.empty(2, 3, memory_format=torch.contiguous_format)
        assert x.shape == (2, 3)
        assert slot.uninstall() == "restored" and mod.torch is poison
        with g16.builder_scope(mod.build):
            assert torch.isnan(mod.build()[0]).all()                   # inactive after uninstall
        assert not slot.active
    finally:
        sys.modules.pop("_g16_t_mod", None)


def test_proxy_threads() -> None:
    mod = _fake_module("_g16_t_thr")
    errs: list[str] = []
    slot = g16._Slot("_g16_t_thr")
    slot.install()

    def worker(builder: bool) -> None:
        try:
            for _ in range(300):
                if builder:
                    assert torch.equal(mod.build()[0], torch.zeros(64))
                else:
                    assert torch.isnan(mod.hot_path()).all()
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    try:
        with g16.builder_scope(mod.build):
            ts = [threading.Thread(target=worker, args=(i % 2 == 0,)) for i in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        assert not errs, errs[:2]
    finally:
        slot.uninstall()
        sys.modules.pop("_g16_t_thr", None)


def test_resolve_builder_codes_finds_true_upstream_builders() -> None:
    import gb300_speedup_lab.opt_ema.opt_wave2  # noqa: F401
    from second_opt.optimizers import muon, okls

    codes = g16._resolve_builder_codes()
    assert all(v is not None for v in codes.values()), codes
    assert codes["muon:MuonOptimizer._get_or_build_plan"] is muon.MuonOptimizer.__dict__["_get_or_build_plan"].__code__
    assert codes["okls:OKLSOptimizer._get_or_build_plan"].co_filename == okls.__file__
    assert codes["opt_wave2:_step_cov_cadence_native"].co_name == "_step_cov_cadence_native"


def test_instance_level_wrapper_holding_bound_original_is_still_covered() -> None:
    """The production OKLS instances carry an `opt_wave5` instance wrapper that calls the ORIGINAL bound builder:
    code-object matching must still zero its allocations (a class-attribute wrapper would not)."""
    from second_opt.optimizers import muon

    m, o = _muon_setup()
    _step(m, o, 1)
    bound_orig = o._get_or_build_plan                                  # captured BEFORE install (like opt_wave5)

    def instance_wrapper(*a: Any, **kw: Any) -> Any:
        return bound_orig(*a, **kw)

    o._get_or_build_plan = instance_wrapper
    sd = copy.deepcopy(o.state_dict())
    saved = muon.torch
    muon.torch = _fake_module("_g16_poison_src").torch                 # garbage allocator for muon.py
    try:
        g16.install_g16_muon_scratch_zero_init()
        o.load_state_dict(sd)                                          # rebuild through the instance wrapper
        sc = _scratch(o)
        assert sc and all(int((t != 0).sum()) == 0 for t in sc.values())
    finally:
        g16.uninstall_g16_muon_scratch_zero_init()
        muon.torch = saved
        sys.modules.pop("_g16_poison_src", None)


# ----------------------------------------------------------------------------- real upstream Muon (CPU)


def _muon_setup(seed: int = 0) -> tuple[nn.Module, Any]:
    from second_opt.optimizers.muon import NorMuonOptimizer

    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(24, 40, bias=False), nn.Linear(40, 16, bias=False), nn.Linear(16, 16, bias=False))
    opt = NorMuonOptimizer(list(m.parameters()), lr=0.02, weight_decay=0.01, use_triton=False, use_cudagraph=False,
                           max_padded_buckets=0)
    return m, opt


def _muon_padded_setup(seed: int = 0) -> tuple[nn.Module, Any]:
    from second_opt.optimizers.muon import NorMuonOptimizer

    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(24, 40, bias=False), nn.Linear(40, 16, bias=False), nn.Linear(16, 16, bias=False))
    opt = NorMuonOptimizer(list(m.parameters()), lr=0.02, weight_decay=0.01, use_triton=False, use_cudagraph=False,
                           max_padded_buckets=4)
    return m, opt


def _step(m: nn.Module, opt: Any, k: int, seed: int = 1) -> None:
    for s in range(k):
        for i, p in enumerate(m.parameters()):
            g = torch.Generator().manual_seed(seed * 7919 + s * 131 + i)
            p.grad = torch.randn(p.shape, generator=g) * 1e-2
        opt.step()


def _scratch(opt: Any) -> dict[str, torch.Tensor]:
    out = {}
    for pk, plan in opt._group_plans.items():
        objs = list(getattr(plan, "super_buckets", []) or [])
        for cb in getattr(plan, "canonical_buckets", []) or []:
            objs.append(cb)
            objs.extend(cb.slices)
        for j, o in enumerate(objs):
            for f in g16.MUON_SCRATCH_FIELDS.get(type(o).__name__, ()):
                t = getattr(o, f, None)
                if isinstance(t, torch.Tensor):
                    out[f"{pk}/{type(o).__name__}{j}.{f}"] = t
    return out


@pytest.mark.parametrize("setup", [_muon_setup, _muon_padded_setup])
def test_real_muon_reload_scratch_zero_at_birth_and_numerics_identical(setup: Any) -> None:
    """Fork-reload path (`load_state_dict` rebuilds plans immediately) under a garbage (NaN) allocator: unpatched ->
    NaN scratch before step 1; patched -> 0 NaN; after K steps params + state are bit-identical in all arms."""
    from second_opt.optimizers import muon

    m0, o0 = setup()
    _step(m0, o0, 2)
    sd_model, sd_opt = copy.deepcopy(m0.state_dict()), copy.deepcopy(o0.state_dict())

    poison = types.ModuleType("torch")
    poison.__getattr__ = lambda k: getattr(torch, k)                 # type: ignore[assignment]

    def _fill(t: torch.Tensor) -> torch.Tensor:
        return t.fill_(float("nan")) if t.is_floating_point() else t.fill_(-1)

    poison.empty = lambda *a, **kw: _fill(torch.empty(*a, **kw))
    poison.empty_like = lambda *a, **kw: _fill(torch.empty_like(*a, **kw))

    results = {}
    for arm in ("clean", "poison_unpatched", "poison_patched", "poison_helper"):
        m, o = setup()
        m.load_state_dict(sd_model)
        saved_torch = muon.torch
        if arm.startswith("poison"):
            muon.torch = poison                                       # every muon.py allocation sees garbage
        try:
            if arm == "poison_patched":
                g16.install_g16_muon_scratch_zero_init()
            o.load_state_dict(sd_opt)
            if arm == "poison_helper":
                assert g16.zero_init_muon_scratch_buffers(o) > 0
            sc = _scratch(o)
            n_nan = sum(bool(torch.isnan(t).any()) for t in sc.values() if t.is_floating_point())
            all_zero = all(int((t != 0).sum()) == 0 for t in sc.values())
            _step(m, o, 3)
        finally:
            if arm == "poison_patched":
                g16.uninstall_g16_muon_scratch_zero_init()           # LIFO: ours first, then the poison layer
            muon.torch = saved_torch
        results[arm] = {"n_scratch": len(sc), "n_nan": n_nan, "all_zero": all_zero,
                        "params": [p.detach().clone() for p in m.parameters()],
                        "state": {k: v.clone() for pid, st in o.state_dict()["state"].items()
                                  for k2, v in st.items() if isinstance(v, torch.Tensor) for k in [f"{pid}/{k2}"]}}
    assert results["clean"]["n_scratch"] > 0
    assert results["poison_unpatched"]["n_nan"] > 0                  # the hazard is real
    assert results["poison_patched"]["n_nan"] == 0 and results["poison_patched"]["all_zero"]
    assert results["poison_helper"]["n_nan"] == 0 and results["poison_helper"]["all_zero"]
    ref = results["clean"]
    for arm in ("poison_unpatched", "poison_patched", "poison_helper"):
        r = results[arm]
        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ref["params"], r["params"])), arm
        assert ref["state"].keys() == r["state"].keys()
        assert all(torch.equal(ref["state"][k], r["state"][k]) for k in ref["state"]), arm


def test_dislodged_by_pristine_restore_rewraps_on_next_install() -> None:
    """A party that saved the pristine `torch` before us and restores it while we are on top removes us from the
    chain. Our uninstall can only mark 'buried'; the next install must re-wrap (the genuine `torch` never
    delegates), not 'reactivate' an unreachable dropin."""
    mod = _fake_module("_g16_t_dis", poison=False)
    try:
        slot = g16._Slot("_g16_t_dis")
        saved = mod.torch
        slot.install()
        mod.torch = saved                                              # misbehaving restore while we are on top
        assert slot.uninstall() == "buried"
        assert slot.install() == "patched" and mod.torch is slot.dropin
        with g16.builder_scope(mod.build):
            assert int(mod.build()[0].abs().sum()) == 0
        assert slot.uninstall() == "restored" and mod.torch is torch
    finally:
        sys.modules.pop("_g16_t_dis", None)


def test_helper_never_zeroes_pointer_tables_and_pairs_caches() -> None:
    """G17-A1 fix #1: pointer tables are not scratch; if one is ever cleared, its host cache tuple is reset too."""
    assert not any("ptr" in f for fs_ in g16.MUON_SCRATCH_FIELDS.values() for f in fs_)
    o = types.SimpleNamespace(g_ptrs_dev=torch.arange(1, 5), cached_g_ptrs=(1, 2, 3, 4),
                              p_ptrs_dev=torch.arange(1, 5), cached_p_ptrs=(9,), U_buf=torch.ones(3))
    assert g16._zero_field(o, "g_ptrs_dev") and o.cached_g_ptrs == () and int(o.g_ptrs_dev.abs().sum()) == 0
    assert g16._zero_field(o, "p_ptrs_dev") and o.cached_p_ptrs == ()
    assert g16._zero_field(o, "U_buf") and not g16._zero_field(o, "missing")


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@CUDA
@pytest.mark.parametrize("padded", [0, 4])
def test_gpu_helper_after_cached_ptrs_on_stable_grad_storage_bit_exact(padded: int) -> None:
    """Live GPU regression (G17-A1 fix #1): step 1 caches `cached_g_ptrs` / `cached_p_ptrs` on STABLE grad storage,
    `zero_init_muon_scratch_buffers(opt)` runs, step 2 on the exact same storage must not crash and must be
    bit-identical to a twin optimizer that never ran the helper."""
    from second_opt.optimizers.muon import NorMuonOptimizer

    from gb300_speedup_lab.walnut_h4k4_lab import g13_det_muon_zclip_sm103 as g13a

    dev = torch.device("cuda")
    # production config: G13-A deterministic norm reductions (the padded super-bucket path's upstream norms are
    # otherwise run-to-run nondeterministic, even for two twin optimizers with no helper involved)
    g13a.install_g13_det_muon_zclip()

    def make() -> tuple[nn.Module, Any]:
        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(256, 512, bias=False), nn.Linear(512, 256, bias=False),
                          nn.Linear(256, 256, bias=False)).to(dev)
        o = NorMuonOptimizer(list(m.parameters()), lr=0.02, weight_decay=0.01, max_padded_buckets=padded)
        for p in m.parameters():
            p.grad = torch.zeros_like(p)                               # stable grad storage for every step
        return m, o

    def fill(m: nn.Module, s: int) -> None:
        for i, p in enumerate(m.parameters()):
            g = torch.Generator(device=dev).manual_seed(97 * s + i)
            p.grad.copy_(torch.randn(p.shape, device=dev, generator=g) * 1e-2)

    (m1, o1), (m2, o2) = make(), make()
    for m, o in ((m1, o1), (m2, o2)):
        fill(m, 1)
        o.step()
    torch.cuda.synchronize()

    def ptr_objs(o: Any) -> list[Any]:
        out = []
        for plan in o._group_plans.values():
            out += list(getattr(plan, "super_buckets", []) or [])
            for cb in getattr(plan, "canonical_buckets", []) or []:
                out += list(cb.slices)
        return [x for x in out if getattr(x, "g_ptrs_dev", None) is not None]

    objs = ptr_objs(o1)
    assert objs and all(len(x.cached_g_ptrs) > 0 for x in objs)        # step 1 cached the stable grad pointers
    tables = [x.g_ptrs_dev.clone() for x in objs]
    caches = [x.cached_g_ptrs for x in objs]
    assert g16.zero_init_muon_scratch_buffers(o1) > 0
    assert all(torch.equal(a, x.g_ptrs_dev) for a, x in zip(tables, objs))       # pointer tables untouched
    assert [x.cached_g_ptrs for x in objs] == caches
    # the latent bug, shown at the data level (no kernel launch): zeroing the table alone leaves a matching cache
    assert all(x.cached_g_ptrs == tuple(p.grad.data_ptr() for p in x.params) for x in objs)
    for m, o in ((m1, o1), (m2, o2)):
        fill(m, 2)
        o.step()
    torch.cuda.synchronize()                                           # no illegal-address crash
    try:
        assert all(torch.equal(a.view(torch.int32), b.view(torch.int32))
                   for a, b in zip(m1.parameters(), m2.parameters()))
        s1, s2 = o1.state_dict()["state"], o2.state_dict()["state"]
        assert all(torch.equal(s1[k][kk], s2[k][kk]) for k in s1 for kk in s1[k] if isinstance(s1[k][kk], torch.Tensor))
    finally:
        g13a.uninstall_g13_det_muon_zclip()


def test_install_refcount_zero_residue_and_restore() -> None:
    import gb300_speedup_lab.opt_ema.opt_wave2 as w2
    from second_opt.optimizers import muon, okls

    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs

    fp0 = fs.patch_surface_fingerprint(None)
    r1 = g16.install_g16_muon_scratch_zero_init()
    r2 = g16.install_g16_muon_scratch_zero_init()
    assert r1["refs"] == 1 and r2["refs"] == 2 and set(r1["slots"].values()) == {"patched"}
    assert all(r1["builders"].values())
    assert isinstance(muon.torch, g16._ZeroAllocTorch) and isinstance(okls.torch, g16._ZeroAllocTorch)
    assert isinstance(w2.torch, g16._ZeroAllocTorch) and len(g16._BUILDER_CODES) >= 4
    g16.uninstall_g16_muon_scratch_zero_init()
    assert g16.g16_state()["refs"] == 1 and all(v["on_top"] for v in g16.g16_state()["slots"].values())
    r = g16.uninstall_g16_muon_scratch_zero_init()
    assert r["refs"] == 0 and set(r["slots"].values()) == {"restored"}
    assert muon.torch is torch and okls.torch is torch and w2.torch is torch and not g16._BUILDER_CODES
    assert fs.fingerprint_diff(fp0, fs.patch_surface_fingerprint(None), common_only=False) == {
        "changed": [], "added": [], "removed": []}
    assert g16.uninstall_g16_muon_scratch_zero_init() == {"refs": 0}           # extra uninstall is a no-op


def test_buried_under_foreign_layer_reactivates_without_cycle() -> None:
    from second_opt.optimizers import muon

    g16.install_g16_muon_scratch_zero_init()
    ours = muon.torch

    class Foreign(types.ModuleType):
        def __init__(self, prev: Any) -> None:
            super().__init__("torch")
            self.prev = prev

        def __getattr__(self, k: str) -> Any:
            return getattr(self.prev, k)

    f = Foreign(ours)
    muon.torch = f
    try:
        assert g16.uninstall_g16_muon_scratch_zero_init()["slots"][g16._MUON] == "buried"
        st = g16.install_g16_muon_scratch_zero_init()["slots"][g16._MUON]
        assert st == "buried-reactivated" and muon.torch is f                    # no re-wrap
        m, o = _muon_setup()
        _step(m, o, 1)                                                           # no recursion through the chain
        o.load_state_dict(copy.deepcopy(o.state_dict()))
        assert all(int((t != 0).sum()) == 0 for t in _scratch(o).values())       # still zeroing when reached
        g16.uninstall_g16_muon_scratch_zero_init()
    finally:
        muon.torch = ours                                                        # foreign restores its reference
    st2 = g16.install_g16_muon_scratch_zero_init()
    assert st2["slots"][g16._MUON] == "patched"
    g16.uninstall_g16_muon_scratch_zero_init()
    assert muon.torch is torch


def test_fuzz_passes_and_detects_a_naive_rewrap(monkeypatch: pytest.MonkeyPatch) -> None:
    r = g16.fuzz_buried_layering(400, 40, seed=3)
    assert r["failures"] == 0, r["examples"]

    def naive_install(self: Any) -> str:                              # always re-wraps the current attribute
        m = self.mod()
        cur = getattr(m, self.attr)
        if cur is not self.dropin:
            self.orig = cur
            self.dropin._g16_flush()
            setattr(m, self.attr, self.dropin)
        self.active, self.buried = True, False
        return "patched"

    monkeypatch.setattr(g16._Slot, "install", naive_install)
    bad = g16.fuzz_buried_layering(400, 40, seed=3)
    assert bad["failures"] > 0                                        # the fuzz can see buried-layering cycles


def test_spawn_fuzz_2000() -> None:
    r = g16.spawn_fuzz(2000, 40, seed=0)
    assert r["sequences"] == 2000 and r["failures"] == 0, r["examples"]


# ----------------------------------------------------------------------------- DiskBackedEDM2Archive


class _FakeEMA:
    def __init__(self, model: nn.Module) -> None:
        ps = [p.detach() for p in model.parameters()]
        self.shadows = {0.05: [p.clone().float() for p in ps], 0.1: [p.clone().float() * 2 for p in ps]}
        self.swa_shadows = {"swa_90": [p.clone().float() * 3 for p in ps]}
        self.swa_counts = {"swa_90": 4}
        self._swa_started = {"swa_90": True}
        self.num_updates = 11
        self._gmoe_buf_shadow = types.SimpleNamespace(buffers=[torch.zeros(3)],
                                                      shadows={0.05: [torch.arange(3.0)], 0.1: [torch.ones(3)]},
                                                      swa_shadows={"swa_90": [torch.full((3,), 7.0)]},
                                                      _last_swa_counts={"swa_90": 4})

    def bump(self) -> None:
        for lst in list(self.shadows.values()) + list(self.swa_shadows.values()):
            for t in lst:
                t.add_(0.5)
        self.num_updates += 1


def _model() -> nn.Module:
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(32, 64), nn.Linear(64, 8))
    m.register_buffer("route_bias", torch.randn(5))
    return m


def test_archive_rejects_non_home() -> None:
    for bad in ("/tmp/g16_x", "/var/tmp/x", "/g16_x", "/home/../tmp/g16_x"):
        with pytest.raises(ValueError, match="/home"):
            g16.DiskBackedEDM2Archive(bad)
    assert not Path("/tmp/g16_x").exists()


def test_archive_7_dates_roundtrip_load_and_cleanup(home_dir: Path) -> None:
    from second_opt.vos import train_vos as tv

    m, ema = _model(), None
    ema = _FakeEMA(m)
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=4096)  # tiny shards -> multi-shard dates
    snaps = []
    for d in range(7):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.25)
        ema.bump()
        man = arc.snap(m, ema, step=10 + d, tag=f"d{d}")
        snaps.append((copy.deepcopy(m.state_dict()), copy.deepcopy(tv._ema_fork_state(ema))))
        assert len(man["shards"]) > 3
    with pytest.raises(RuntimeError, match="already holds"):
        arc.snap(m, ema, 99, "x")
    assert arc.committed_dates() == list(range(7))
    v = arc.verify()
    assert v["dates"] == 7 and v["mismatch"] == 0 and v["tensors_compared"] > 7 * 10
    assert not list(arc.root.glob("*.tmp.*"))
    for d in (0, 3, 6):
        back = arc.load_date(d)
        sd, est = snaps[d]
        assert back["step"] == 10 + d and back["tag"] == f"d{d}"
        assert sd.keys() == back["model_state_dict"].keys()
        assert all(torch.equal(sd[k], back["model_state_dict"][k]) for k in sd)
        e = back["ema"]
        assert set(e) >= {"shadows", "swa_shadows", "swa_counts", "_swa_started", "num_updates", "gmoe_buf_shadows"}
        assert e["num_updates"] == est["num_updates"] and e["swa_counts"] == est["swa_counts"]
        for nm in ("shadows", "swa_shadows"):
            assert est[nm].keys() == e[nm].keys()
            for k in est[nm]:
                assert all(torch.equal(a, b) for a, b in zip(est[nm][k], e[nm][k]))
        # feeds train_vos's own loader
        tgt = _FakeEMA(_model())
        n = tv._load_ema_fork_state(tgt, e)
        assert n > 0 and all(torch.equal(a, b) for a, b in zip(tgt.shadows[0.05], est["shadows"][0.05]))
    # flip one byte on disk -> verify catches it
    f = arc.root / arc._manifest(2)["shards"][0]["file"]
    obj = torch.load(f, weights_only=True)
    k0 = next(iter(obj["tensors"]))
    obj["tensors"][k0] = obj["tensors"][k0].clone()
    obj["tensors"][k0].view(-1)[0] += 1
    torch.save(obj, f)
    assert arc.verify()["mismatch"] >= 1
    c = arc.cleanup()
    assert c["removed_files"] > 7 and not c["dir_exists"] and not arc.root.exists()


def test_archive_atomic_failure_leaves_no_partial(home_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    m = _model()
    ema = _FakeEMA(m)
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=4096)
    arc.snap(m, ema, 1, "ok")
    real = os.replace
    calls = {"n": 0}

    def flaky(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        arc.snap(m, ema, 2, "bad")
    monkeypatch.setattr(os, "replace", real)
    assert arc.committed_dates() == [0] and not list(arc.root.glob("*.tmp.*"))   # tmp cleaned, no manifest
    orphans = [p for p in arc.root.glob("date1.*.pt")]
    assert orphans                                                     # shards written before the failure
    r = g16.DiskBackedEDM2Archive.recover(home_dir)
    assert r["committed"] == [0] and r["removed_orphans"] == len(orphans) and not list(arc.root.glob("date1.*"))
    assert arc.verify()["mismatch"] == 0


def _crash_child(out_dir: str) -> None:                                 # spawn target: dies mid-write
    import torch as _t

    from gb300_speedup_lab.walnut_h4k4_lab import g16_muon_scratch_and_edm2_disk_archive as m16

    m = _model()
    ema = _FakeEMA(m)
    arc = m16.DiskBackedEDM2Archive(out_dir, dates=7, shard_bytes=4096)
    arc.snap(m, ema, 1, "ok")
    real_save = _t.save

    def dying_save(obj: Any, f: Any, *a: Any, **kw: Any) -> None:
        f.write(b"PARTIAL")
        f.flush()
        os._exit(9)                                                   # SIGKILL-like: no cleanup handlers run

    _t.save = dying_save
    arc.snap(m, ema, 2, "dies")
    _t.save = real_save


def test_archive_survives_hard_kill_mid_write(home_dir: Path) -> None:
    import multiprocessing as mp

    p = mp.get_context("spawn").Process(target=_crash_child, args=(str(home_dir),))
    p.start()
    p.join(120)
    assert p.exitcode == 9
    root = home_dir / "edm2_archive"
    assert sorted(int(x.name[4:].split(".")[0]) for x in root.glob("date*.manifest.json")) == [0]
    assert list(root.glob("*.tmp.*"))                                  # the torn write is only ever a tmp file
    assert not list(root.glob("date1.*.pt"))                           # never a partial final shard
    r = g16.DiskBackedEDM2Archive.recover(home_dir)
    assert r["removed_tmp"] >= 1 and r["committed"] == [0]
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=7)                # resumes the committed date
    assert [m["date"] for m in arc.manifests] == [0]
    assert arc.verify() == {"dates": 1, "files": len(arc.manifests[0]["shards"]), "tensors_compared":
                            sum(len(s["digests"]) for s in arc.manifests[0]["shards"]), "mismatch": 0}


def test_archive_restart_then_crash_never_corrupts_committed_dates(home_dir: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """#2594 P2 repro: 2 committed dates; a NEW instance on the same dir (trainer restart) crashes after 1 shard.
    Committed dates must stay bit-exact, the new attempt appends (never reuses date 0), recover reaps the orphan."""
    m = _model()
    ema = _FakeEMA(m)
    a1 = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=4096)
    a1.snap(m, ema, 1, "a")
    a1.snap(m, ema, 2, "b")
    before = {p.name: p.read_bytes() for p in a1.root.glob("*.pt")}
    a2 = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=4096)  # restart: resumes, next date = 2
    assert [x["date"] for x in a2.manifests] == [0, 1]
    real = g16.atomic_torch_save
    calls = {"n": 0}

    def crash_after_one(obj: Any, final: Path) -> int:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("power loss")
        return real(obj, final)

    monkeypatch.setattr(g16, "atomic_torch_save", crash_after_one)
    with pytest.raises(OSError, match="power loss"):
        a2.snap(m, ema, 3, "c")
    monkeypatch.setattr(g16, "atomic_torch_save", real)
    assert {p.name: p.read_bytes() for p in a2.root.glob("date[01].*.pt")} == before   # untouched
    assert a2.committed_dates() == [0, 1] and a2.verify()["mismatch"] == 0
    new = [p for p in a2.root.glob("date2.*.pt")]
    assert len(new) == 1
    r = g16.DiskBackedEDM2Archive.recover(home_dir)
    assert r["removed_orphans"] == 1 and r["committed"] == [0, 1]
    a3 = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=4096)
    man = a3.snap(m, ema, 3, "c")
    assert man["date"] == 2 and a3.committed_dates() == [0, 1, 2] and a3.verify()["mismatch"] == 0
    with pytest.raises(FileExistsError):
        g16.DiskBackedEDM2Archive(home_dir, resume=False)
    a4 = g16.DiskBackedEDM2Archive(home_dir, overwrite=True)
    assert a4.committed_dates() == [] and not list(a4.root.iterdir())


def test_archive_fsync_failure_after_commit_is_treated_as_committed(home_dir: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    m = _model()
    ema = _FakeEMA(m)
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=7, shard_bytes=1 << 20)
    real_fsync = g16._fsync_dir
    seen = {"manifest": 0}

    def flaky_fsync(d: Path) -> None:
        if any(p.name == "date0.manifest.json" for p in d.iterdir()) and seen["manifest"] == 0:
            seen["manifest"] = 1
            raise OSError("fsync EIO")
        real_fsync(d)

    monkeypatch.setattr(g16, "_fsync_dir", flaky_fsync)
    with pytest.raises(OSError, match="fsync EIO"):
        arc.snap(m, ema, 1, "x")
    monkeypatch.setattr(g16, "_fsync_dir", real_fsync)
    assert arc.committed_dates() == [0] and [x["date"] for x in arc.manifests] == [0]
    man = arc.snap(m, ema, 2, "y")                                     # retry appends; date 0 is not rewritten
    assert man["date"] == 1 and arc.verify() == {"dates": 2, "files": arc.verify()["files"],
                                                 "tensors_compared": arc.verify()["tensors_compared"], "mismatch": 0}


def test_archive_ema_keys_never_become_path_components(home_dir: Path) -> None:
    m = _model()
    ema = _FakeEMA(m)
    ema.swa_shadows = {"../../evil/swa": ema.swa_shadows["swa_90"]}
    ema.swa_counts = {"../../evil/swa": 4}
    ema._swa_started = {"../../evil/swa": True}
    ema._gmoe_buf_shadow.swa_shadows = {"../../evil/swa": [torch.full((3,), 7.0)]}
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=1)
    arc.snap(m, ema, 1, "k")
    assert all(p.parent == arc.root for p in arc.root.rglob("*")) and not (home_dir.parent / "evil").exists()
    back = arc.load_date(0)
    assert list(back["ema"]["swa_shadows"]) == ["../../evil/swa"] and arc.verify()["mismatch"] == 0


def test_archive_shard_chunking_bounds_shard_size(home_dir: Path) -> None:
    m = nn.Sequential(*[nn.Linear(64, 64, bias=False) for _ in range(8)])    # 8 x 16 KiB fp32
    arc = g16.DiskBackedEDM2Archive(home_dir, dates=1, shard_bytes=40 << 10)
    man = arc.snap(m, None, 1, "x")
    model_shards = [s for s in man["shards"] if ".model" in s["file"]]
    assert len(model_shards) == 4                                     # 2 tensors (32 KiB) per <= 40 KiB shard
    assert arc.verify()["mismatch"] == 0
    arc.cleanup()


@pytest.mark.skipif(not os.environ.get("G16_RESULT_JSON"), reason="set G16_RESULT_JSON to audit a recorded run")
def test_recorded_gpu_gates() -> None:
    d = json.loads(Path(os.environ["G16_RESULT_JSON"]).read_text())
    assert d["summary"]["all_gates_pass"], d["summary"]["gates"]
