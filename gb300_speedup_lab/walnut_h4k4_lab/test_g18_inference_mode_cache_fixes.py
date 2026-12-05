"""G18-C tests: inference_mode cache-leak fixes (runtime drop-in + cherry-pick patch), CPU + GPU.

(a) negative control: on UNMODIFIED upstream every audited site leaks an inference tensor into its cache and a later
    grad-mode in-place update / save-for-backward fails;
(b) the runtime drop-in AND the `.patch` (applied to an isolated temp copy) fix every site;
(c) bit-exact parity: inference-born values == grad-mode-born values, drop-in == patch, model outputs unchanged;
(d) Dynamo: identical (zero) graph-break counts unpatched / drop-in / patched, `fullgraph=True` compiles;
(e) the real 400M H4-K4 (+ VOSLossQ4Gen20D, stack OFF and `walnut_fast_stack_v1` g14) runs
    eval(inference_mode) -> train(grad mode) cleanly with NO manual `sanitize_upstream_inference_caches()`.

GPU runs: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` under `flock /tmp/gb300_gpu1.lock` + safe_run_guarded.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import types
import uuid

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18

LAB = pathlib.Path(__file__).resolve().parent
REPO = LAB.parents[1]
UPSTREAM_SRC = REPO / "b300_400m_scratch" / "src"
PATCH = LAB / "g18_upstream_inference_mode_cache_fixes.patch"
TMP_BASE = pathlib.Path(os.environ.get("G18C_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g18c"))
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GB300")
PATCH_FILES = ("attention_3d.py", "gmoe/gluon_tcgen05_moe.py", "loss_kernels_q4.py", "metrics.py", "models.py",
               "nvfp4_mlp.py", "nvfp4_qkv.py", "regional_compile.py")
REPORTED = {"models:AllPairsAnchorCostVolumeV2._get_coords", "models:SAMURAIMotionGate._get_yx",
            "models:SAMURAIMotionGate._get_scan_masks", "loss_kernels_q4:VOSLossQ4._get_zero_distractor_mask",
            "nvfp4_qkv:_empty_sentinel", "loss_kernels_q4:_get_dummies", "loss_kernels_q4:_get_ones",
            "loss_kernels_q4:_get_scratch"}


# ------------------------------------------------------------------------------------------------ fixtures / util
@pytest.fixture(scope="session")
def patched_src() -> pathlib.Path:
    """Isolated temp copy of `b300_400m_scratch/src` (HEAD) with the `.patch` applied via `git apply`."""
    root = TMP_BASE / f"apply_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    dst = root / "b300_400m_scratch" / "src"
    shutil.copytree(UPSTREAM_SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    for cmd in (["git", "apply", "--check", str(PATCH)], ["git", "apply", str(PATCH)]):
        r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        assert r.returncode == 0, (cmd, r.stdout, r.stderr)
    yield dst
    shutil.rmtree(root, ignore_errors=True)


def _env(src: pathlib.Path, *, cpu: bool) -> dict[str, str]:
    env = dict(os.environ)
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and pathlib.Path(p) != UPSTREAM_SRC]
    env["PYTHONPATH"] = os.pathsep.join([str(src), str(REPO)] + rest)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _run(code: str, args: list[str], src: pathlib.Path, *, cpu: bool, timeout: int = 1800) -> dict:
    r = subprocess.run([sys.executable, "-c", code, *args], env=_env(src, cpu=cpu), capture_output=True, text=True,
                       timeout=timeout, cwd=str(REPO))
    line = next((x for x in r.stdout.splitlines() if x.startswith("G18JSON ")), None)
    assert line is not None, (r.returncode, r.stdout[-3000:], r.stderr[-5000:])
    return json.loads(line[len("G18JSON "):])


_PROBE = r"""
import json, sys, torch
from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18
import second_opt.vos.models as M
mode, dev = sys.argv[1], sys.argv[2]
rep = {}
h = g18.install_g18_inference_mode_cache_guards() if mode == 'dropin' else None
if h is not None:
    rep = {k: v for k, v in h.report.items()}
res = g18.g18_site_probe(dev)
st = g18.upstream_patch_status()
if h is not None:
    h.uninstall()
print('G18JSON ' + json.dumps({'res': res, 'status': st, 'report': rep, 'models_file': M.__file__}))
"""


def _bad(res: dict) -> list[str]:
    return [k for k, v in res.items() if v["leak"] or not v["inplace_ok"] or not v["autograd_ok"] or not v["parity"]]


def _check_negative(out: dict, n_expected: int) -> None:
    res = out["res"]
    assert len(res) == n_expected
    for k, v in res.items():
        assert v["leak"], f"{k}: unpatched upstream should leak (negative control)"
        assert not (v["inplace_ok"] and v["autograd_ok"]), f"{k}: leak must also break a grad-mode use"
        assert v["parity"], k
    assert REPORTED <= set(res)
    assert all(s == "unpatched" for s in out["status"].values())


def _check_fixed(out: dict, n_expected: int) -> None:
    res = out["res"]
    assert len(res) == n_expected and _bad(res) == [], {k: res[k] for k in _bad(res)}
    assert all(v["n_cached"] >= 1 for v in res.values()), res


# --------------------------------------------------------------------------------------------------------- CPU
N_CPU = sum(s.cpu_ok for s in g18.G18_SITES)


def test_site_table_covers_all_reported_groups_and_patch_hunks() -> None:
    keys = {s.key for s in g18.G18_SITES}
    assert len(keys) == len(g18.G18_SITES) == 29 and REPORTED <= keys
    assert {s.key for s in g18.G18_SITES if s.reported} == REPORTED
    assert {s.module.split(".")[-1] for s in g18.G18_SITES} == {
        "models", "regional_compile", "loss_kernels_q4", "nvfp4_qkv", "nvfp4_mlp", "attention_3d", "metrics",
        "gluon_tcgen05_moe"}
    # named siblings from the brief
    assert {"nvfp4_mlp:_get_gpu_sr_seed_buf", "attention_3d:_get_cudnn_dev_scratch"} <= keys
    # lazily-created persistent amax rings (neon #2669 P2)
    assert {"nvfp4_mlp:create_nvfp4_amax_ring", "nvfp4_qkv:create_nvfp4_qkv_amax_ring",
            "attention_3d:create_s15_amax_ring"} <= keys


def test_cpu_patch_is_minimal_tagged_and_applies_to_head() -> None:
    txt = PATCH.read_text()
    files = re.findall(r"^diff --git a/(\S+) b/\S+$", txt, flags=re.M)
    assert files == [f"b300_400m_scratch/src/second_opt/vos/{f}" for f in PATCH_FILES]
    added = [l[1:] for l in txt.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in txt.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert sum(g18.G18_PATCH_TAG in l for l in added) == 32   # 29 sites + 3 compile guards
    # nothing is deleted: every removed line re-appears (re-indented under `with torch.inference_mode(False):`)
    added_s = [l.strip() for l in added]
    assert all(l.strip() in added_s for l in removed), [l for l in removed if l.strip() not in added_s]
    # every new non-blank line is a tag line, the models.py helper, or a re-indented original line
    removed_s = {l.strip() for l in removed}
    extra = [l for l in added if l.strip() and l.strip() not in removed_s and g18.G18_PATCH_TAG not in l]
    assert extra[0] == "def _no_inference_cache(x: Any) -> Any:" and extra[-1] == "    return x", extra
    i0 = added.index(extra[0])
    assert [l for l in added[i0:i0 + 20] if l.strip()][:len(extra)] == extra and len(extra) <= 16, extra
    r = subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["git", "status", "--porcelain", "--", "b300_400m_scratch"], cwd=REPO, capture_output=True,
                       text=True)
    assert r.stdout.strip() == "", "b300_400m_scratch must stay unmodified"


def test_cpu_negative_control_unpatched_every_site_leaks() -> None:
    _check_negative(_run(_PROBE, ["none", "cpu", str(UPSTREAM_SRC)], UPSTREAM_SRC, cpu=True), N_CPU)


def test_cpu_runtime_dropin_fixes_every_site_bit_exact() -> None:
    out = _run(_PROBE, ["dropin", "cpu", str(UPSTREAM_SRC)], UPSTREAM_SRC, cpu=True)
    _check_fixed(out, N_CPU)
    assert len(out["report"]["wrapped"]) == 29 and out["report"]["native"] == []


def test_cpu_patch_applied_to_temp_copy_fixes_every_site(patched_src: pathlib.Path) -> None:
    out = _run(_PROBE, ["none", "cpu", str(patched_src)], patched_src, cpu=True)
    assert out["models_file"].startswith(str(patched_src)), out["models_file"]
    _check_fixed(out, N_CPU)
    assert all(s == "native" for s in out["status"].values()), out["status"]
    # the drop-in recognises the patched upstream and wraps nothing
    out2 = _run(_PROBE, ["dropin", "cpu", str(patched_src)], patched_src, cpu=True)
    _check_fixed(out2, N_CPU)
    assert out2["report"]["wrapped"] == [] and len(out2["report"]["native"]) == 29


def _attr_snapshot() -> dict[str, object]:
    snap = {}
    for s in g18.G18_SITES:
        owner, name, raw = g18._resolve(s)
        snap[s.key] = raw
    return snap


def test_cpu_install_uninstall_refcount_aliases_and_zero_residue() -> None:
    from second_opt.vos import loss_kernels_q4 as lk4
    from second_opt.vos import nvfp4_qkv as nvq

    from gb300_speedup_lab.walnut_h4k4_lab import vos_loss_q4_gen20d as g20d

    before = _attr_snapshot()
    alias0 = (g20d._get_scratch, g20d._get_ones, g20d._get_dummies)
    assert alias0 == (lk4._get_scratch, lk4._get_ones, lk4._get_dummies)
    h1 = g18.install_g18_inference_mode_cache_guards(sweep=False)
    h2 = g18.install_g18_inference_mode_cache_guards(sweep=False)
    try:
        assert g18.g18_guards_installed()
        cur = _attr_snapshot()
        assert all(g18._is_wrapper(v) for v in cur.values())
        # by-name importers re-bound (lab criterion imports the q4 scratch helpers by name)
        assert g20d._get_scratch is lk4._get_scratch and g18._is_wrapper(g20d._get_scratch)
        assert {"gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d._get_scratch"} <= set(h1.report["aliases"])
        # a module imported WHILE installed binds the wrapper; it is restored at the final uninstall
        late = types.ModuleType("g18_late_importer")
        late._get_ones = lk4._get_ones
        sys.modules[late.__name__] = late
        # bound methods keep working on real classes
        assert torch.equal(lk4._get_ones((2,), torch.device("cpu")), torch.ones(2))
        h1.uninstall()
        h1.uninstall()                                   # idempotent per handle
        assert g18.g18_guards_installed() and g18._is_wrapper(nvq._empty_sentinel)
    finally:
        h2.uninstall()
    try:
        assert not g18.g18_guards_installed()
        assert _attr_snapshot() == before                # identity-restored
        assert (g20d._get_scratch, g20d._get_ones, g20d._get_dummies) == alias0
        assert late._get_ones is alias0[1]
    finally:
        sys.modules.pop("g18_late_importer", None)


@pytest.mark.parametrize("style", ["plain", "functools_wraps"])
def test_cpu_foreign_wrapper_on_top_is_never_clobbered(style: str) -> None:
    import functools

    from second_opt.vos import nvfp4_qkv as nvq

    orig = nvq._empty_sentinel
    h = g18.install_g18_inference_mode_cache_guards(sweep=False)
    ours = nvq._empty_sentinel

    def foreign(device, dtype):                          # someone layers on top of our wrapper
        return ours(device, dtype)

    if style == "functools_wraps":                       # inherits our __dict__ markers (bug-hunter #2670 P2-1)
        foreign = functools.wraps(ours)(foreign)
        assert not g18._is_wrapper(foreign)
    nvq._empty_sentinel = foreign
    h.uninstall()
    try:
        assert nvq._empty_sentinel is foreign and ours.__g18_state__["active"] is False   # buried pass-through
        nvq._EMPTY_SENTINELS.clear()
        with torch.inference_mode():
            nvq._empty_sentinel(torch.device("cpu"), torch.float32)
        assert next(iter(nvq._EMPTY_SENTINELS.values())).is_inference()   # pass-through == original behaviour
        h2 = g18.install_g18_inference_mode_cache_guards(sweep=True)       # wraps on top of `foreign`, sweeps
        assert not next(iter(nvq._EMPTY_SENTINELS.values())).is_inference()
        assert g18._is_wrapper(nvq._empty_sentinel) and nvq._empty_sentinel is not foreign
        h2.uninstall()
        assert nvq._empty_sentinel is foreign
        h3 = g18.install_g18_inference_mode_cache_guards(sweep=False)      # cycle 3: still never clobbered
        h3.uninstall()
        assert nvq._empty_sentinel is foreign
    finally:
        nvq._empty_sentinel = orig
        nvq._EMPTY_SENTINELS.clear()
    assert not g18.g18_guards_installed()


def test_cpu_bury_revive_rebinds_by_name_aliases() -> None:
    """bug-hunter #2670 P2-2: a buried wrapper revived by the next install re-binds the by-name aliases too."""
    from second_opt.vos import loss_kernels_q4 as lk4

    from gb300_speedup_lab.walnut_h4k4_lab import vos_loss_q4_gen20d as g20d

    orig = lk4._get_ones
    h = g18.install_g18_inference_mode_cache_guards(sweep=False)
    ours = lk4._get_ones

    def foreign(*a, **k):
        return ours(*a, **k)

    lk4._get_ones = foreign
    h.uninstall()                                        # ours buried under `foreign`; aliases back to orig
    try:
        assert g20d._get_ones is orig and lk4._get_ones is foreign
        lk4._get_ones = ours                             # the foreign party leaves, ours is on top again
        h2 = g18.install_g18_inference_mode_cache_guards(sweep=False)
        assert lk4._get_ones is ours and ours.__g18_state__["active"] is True       # revived, not re-wrapped
        assert g20d._get_ones is ours                    # by-name alias re-bound
        lk4._ONES_CACHE.clear()
        with torch.inference_mode():
            g20d._get_ones((2,), torch.device("cpu"))
        assert not next(iter(lk4._ONES_CACHE.values())).is_inference()
        h2.uninstall()
        assert lk4._get_ones is orig and g20d._get_ones is orig
    finally:
        lk4._get_ones = orig
        lk4._ONES_CACHE.clear()
    assert not g18.g18_guards_installed()


def test_cpu_install_is_transactional_and_sweep_false_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    from second_opt.vos import loss_kernels_q4 as lk4

    before = _attr_snapshot()
    bogus = g18.G18Site("second_opt.vos.models", "NoSuchClass._nope", "self._x", False)
    monkeypatch.setattr(g18, "G18_SITES", g18.G18_SITES + (bogus,))
    with pytest.raises(AttributeError):
        g18.install_g18_inference_mode_cache_guards(sweep=False)
    monkeypatch.undo()
    assert not g18.g18_guards_installed() and _attr_snapshot() == before        # nothing left applied
    lk4._ONES_CACHE.clear()
    with torch.inference_mode():
        lk4._get_ones((3,), torch.device("cpu"))
    try:
        with pytest.warns(RuntimeWarning, match="sweep=False"):
            h = g18.install_g18_inference_mode_cache_guards(sweep=False)
        h.uninstall()
        import warnings as _w
        with _w.catch_warnings():                        # `-W error`: raises, and no ref is left held
            _w.simplefilter("error")
            with pytest.raises(RuntimeWarning):
                g18.install_g18_inference_mode_cache_guards(sweep=False)
        assert not g18.g18_guards_installed() and _attr_snapshot() == before
    finally:
        lk4._ONES_CACHE.clear()


def test_cpu_sweep_repairs_preexisting_inference_entries_module_and_instance() -> None:
    from second_opt.vos import loss_kernels_q4 as lk4
    from second_opt.vos import models as M

    lk4._ONES_CACHE.clear()
    gate = object.__new__(M.SAMURAIMotionGate)                  # bare instance: only the cache dict is needed
    gate.__dict__["_grid_cache"], gate.__dict__["_scan_mask_cache"] = {}, {}
    with torch.inference_mode():
        lk4._get_ones((3,), torch.device("cpu"))
        M.SAMURAIMotionGate._get_yx(gate, 4, 5, torch.device("cpu"))
        M.SAMURAIMotionGate._get_scan_masks(gate, 4, torch.device("cpu"))
    leaks = g18.find_inference_mode_cache_leaks()
    assert "loss_kernels_q4:_ONES_CACHE x1" in leaks
    assert "SAMURAIMotionGate._grid_cache x2" in leaks and "SAMURAIMotionGate._scan_mask_cache x2" in leaks
    ref = [t.clone() for t in g18._tensors(gate._grid_cache) + g18._tensors(gate._scan_mask_cache)]
    h = g18.install_g18_inference_mode_cache_guards(sweep=True)
    try:
        assert {"loss_kernels_q4:_ONES_CACHE x1", "SAMURAIMotionGate._grid_cache x2"} <= set(h.report["swept"])
        assert g18.find_inference_mode_cache_leaks() == []
        now = g18._tensors(gate._grid_cache) + g18._tensors(gate._scan_mask_cache)
        assert all(torch.equal(a, b) for a, b in zip(ref, now)) and not any(t.is_inference() for t in now)
        w = torch.ones((), requires_grad=True)
        (w * gate._grid_cache[(4, 5, "cpu", None)][0]).sum().backward()        # saved for backward: OK now
    finally:
        h.uninstall()
        lk4._ONES_CACHE.clear()


_DYNAMO = r"""
import json, sys, types, torch, torch._dynamo as dy
from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18
from second_opt.vos import models as M, loss_kernels_q4 as lk4, nvfp4_qkv as nvq, regional_compile as rc
mode = sys.argv[1]
h = g18.install_g18_inference_mode_cache_guards() if mode == 'dropin' else None
NS = types.SimpleNamespace
cpu = torch.device('cpu')
S = NS(_coord_cache={}, _grid_cache={}, _scan_mask_cache={}, _ptr_grid_cache={}, _zero_distractor_cache={})
P8, U8 = torch.ones(6, 1, 8, 8), torch.zeros(2, 3, 4, 4, 2)
fns = {
 'AllPairsAnchorCostVolumeV2._get_coords': lambda x: x + M.AllPairsAnchorCostVolumeV2._get_coords(S, 6, 5, cpu).sum(),
 'AllPairsAnchorCostVolume._get_coords': lambda x: x + M.AllPairsAnchorCostVolume._get_coords(S, 6, 5, cpu).sum(),
 'SAMURAIMotionGate._get_yx': lambda x: x + M.SAMURAIMotionGate._get_yx(S, 6, 5, cpu)[0].sum(),
 'SAMURAIMotionGate._get_scan_masks': lambda x: x + M.SAMURAIMotionGate._get_scan_masks(S, 5, cpu)[1].sum(),
 'FlowGuidedS8AnchorCorr._get_base_yx': lambda x: x + M.FlowGuidedS8AnchorCorr._get_base_yx(S, 6, 5, cpu).sum(),
 'DeVOSDeformableSkip._get_base_xy': lambda x: x + M.DeVOSDeformableSkip._get_base_xy(S, 6, 5, cpu)[0].sum(),
 'SelfBootstrappedMultiFrameBank._get_ptr_grid_yx': lambda x: x + M.SelfBootstrappedMultiFrameBank._get_ptr_grid_yx(S, 6, 5, cpu).sum(),
 'MVANetROIRefiner._get_grid_yx': lambda x: x + M.MVANetROIRefiner._get_grid_yx(S, 6, 5, cpu)[1].sum(),
 'S8WindowFusionV2._warp_prev_mask_s8': lambda x: x + M.S8WindowFusionV2._warp_prev_mask_s8(S, P8, U8, 2, 3, 8, 8).sum(),
 'lk4._get_dummies': lambda x: x + lk4._get_dummies(cpu)[0].sum(),
 'lk4._get_ones': lambda x: x + lk4._get_ones((2, 3), cpu).sum(),
 'VOSLossQ4._get_zero_distractor_mask': lambda x: x + lk4.VOSLossQ4._get_zero_distractor_mask(S, 1, 2, 4, 4, cpu).float().sum(),
}
from second_opt.vos import nvfp4_mlp as nv4m, metrics as mt
E = NS(_causal_mask_cache={}, _zero_ignore_cache={}, _zero_distractor_cache={}, _scalar_cache={})
extra = {                                    # eager-only helpers: same graph-break count in all three modes
 'X:VOSHybridBlock._get_block_causal_mask': lambda x: x + M.VOSHybridBlock._get_block_causal_mask(E, 3, 4, cpu).float().sum(),
 'X:CompilableVOSLoss._get_zero_ignore_mask': lambda x: x + rc.CompilableVOSLoss._get_zero_ignore_mask(E, 1, 2, 4, 4, cpu).float().sum(),
 'X:lk4._get_scratch': lambda x: x + lk4._get_scratch('g18_dyn', (3,), torch.float32, cpu, 0, zero=True).sum(),
 'X:nvq._empty_sentinel': lambda x: x + nvq._empty_sentinel(cpu, torch.float32).sum(),
 'X:nv4m._get_gpu_sr_seed_buf': lambda x: x + nv4m._get_gpu_sr_seed_buf(cpu).float().sum(),
 'X:mt.VOSLoss._device_scalar': lambda x: x + mt.VOSLoss._device_scalar(E, cpu, 0.5),
}
fns.update(extra)
out = {}
for name, fn in fns.items():
    for ctx in ('grad', 'inference'):
        dy.reset()
        cm = torch.inference_mode() if ctx == 'inference' else torch.enable_grad()
        with cm:
            try:
                e = dy.explain(fn)(torch.ones(()))
                g, b = e.graph_count, e.graph_break_count
            except Exception as ex:
                g, b = -1, repr(ex)[:120]
            ok = True
            try:
                torch.compile(fn, fullgraph=True, backend='eager')(torch.ones(()))
            except Exception as ex:
                ok = type(ex).__name__
        out[f'{name}/{ctx}'] = {'graphs': g, 'breaks': b, 'fullgraph': ok}
if h is not None:
    h.uninstall()
print('G18JSON ' + json.dumps(out))
"""


def test_cpu_dynamo_graph_breaks_identical_and_zero(patched_src: pathlib.Path) -> None:
    un = _run(_DYNAMO, ["none"], UPSTREAM_SRC, cpu=True)
    dr = _run(_DYNAMO, ["dropin"], UPSTREAM_SRC, cpu=True)
    pa = _run(_DYNAMO, ["none"], patched_src, cpu=True)
    assert un.keys() == dr.keys() == pa.keys() and len(un) == 36
    for k in un:
        assert dr[k] == un[k] and pa[k] == un[k], (k, un[k], dr[k], pa[k])
        if not k.startswith("X:"):                      # the compile-path getters: 0 breaks, fullgraph OK
            assert un[k]["breaks"] == 0 and un[k]["fullgraph"] is True, (k, un[k])
    print("  [g18 dynamo] " + ", ".join(f"{k}={v['breaks']}" for k, v in un.items() if k.startswith("X:")))


_TRACED = r"""
import json, types, torch
from second_opt.vos import models as M, regional_compile as rc
E = types.SimpleNamespace(_causal_mask_cache={}, _zero_ignore_cache={}, _zero_distractor_cache={})
cpu = torch.device('cpu')
def f(x):
    m = M.VOSHybridBlock._get_block_causal_mask(E, 3, 4, cpu)
    z = rc.CompilableVOSLoss._get_zero_ignore_mask(E, 1, 2, 4, 4, cpu)
    d = rc.CompilableVOSLoss._get_zero_distractor_mask(E, 1, 2, 4, 4, cpu)
    return x + m.float().sum() + z.float().sum() + d.float().sum()
with torch.inference_mode():                 # FIRST touch happens inside a fullgraph-compiled region
    torch.compile(f, fullgraph=True, backend='eager')(torch.ones(()))
vals = [t for c in (E._causal_mask_cache, E._zero_ignore_cache, E._zero_distractor_cache) for t in c.values()]
print('G18JSON ' + json.dumps({'n_cached': len(vals), 'n_inference': sum(int(t.is_inference()) for t in vals)}))
"""


def test_cpu_patch_compile_guards_traced_first_touch(patched_src: pathlib.Path) -> None:
    """neon #2669 P3-1: a first touch inside a Dynamo-traced region under inference_mode replays the cache store with
    a graph-born inference tensor (unpatched). The patch compile-guards the three guard-less stores -> nothing cached
    while compiling (the eager path caches normal tensors as usual)."""
    un = _run(_TRACED, [], UPSTREAM_SRC, cpu=True)
    pa = _run(_TRACED, [], patched_src, cpu=True)
    assert un == {"n_cached": 3, "n_inference": 3}, un
    assert pa == {"n_cached": 0, "n_inference": 0}, pa


# --------------------------------------------------------------------------------------------------------- GPU
@CUDA
def test_gpu_site_probe_all_sites_unpatched_dropin_patched(patched_src: pathlib.Path) -> None:
    n = len(g18.G18_SITES)
    _check_negative(_run(_PROBE, ["none", "cuda", str(UPSTREAM_SRC)], UPSTREAM_SRC, cpu=False), n)
    dr = _run(_PROBE, ["dropin", "cuda", str(UPSTREAM_SRC)], UPSTREAM_SRC, cpu=False)
    pa = _run(_PROBE, ["none", "cuda", str(patched_src)], patched_src, cpu=False)
    _check_fixed(dr, n)
    _check_fixed(pa, n)
    print(f"  [g18 probe/cuda] unpatched {n}/{n} sites leak + break grad-mode use; drop-in 0/{n}; patch 0/{n}")


_E2E = r"""
import json, sys, re, torch, torch.nn as nn
mode, rung, compile_regions = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
from gb300_speedup_lab.walnut_h4k4_lab import g18_inference_mode_cache_fixes as g18
from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T
from gb300_speedup_lab.walnut_h4k4_lab import test_g18_inference_mode_cache_fixes as TT
import torch._dynamo.utils as du
h = g18.install_g18_inference_mode_cache_guards() if mode == 'dropin' else None
dev = torch.device('cuda')
base = T.build_prod_base_400m(1, 8, 256, dev, compile_regions=compile_regions)
stack = None
if rung != 'off':
    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    stack = fs.apply_walnut_fast_stack_v1(base['model'], base['opt'], config=fs.WalnutFastStackV1Config.up_to_rung(rung))
snap = T._Snapshot(base['model'])
outs, eval_err = {}, {}
for ctx in ('inference_mode', 'no_grad'):        # inference-mode eval FIRST touches every lazy cache
    snap.restore()
    try:
        with getattr(torch, ctx)():
            o, _ = T._fwd_bwd(base, backward=False)
        torch.cuda.synchronize()
        outs[ctx] = o['mask_logits'].detach().clone()
    except RuntimeError as e:
        eval_err[ctx] = str(e)[:200]
leaks = TT.scan_all_inference_tensors(base)
res = {'mode': mode, 'rung': rung, 'compile': compile_regions, 'leaks': leaks, 'eval_err': eval_err,
       'eval_equal': len(outs) == 2 and bool(torch.equal(outs['no_grad'], outs['inference_mode'])),
       'eval_finite': 'inference_mode' in outs and bool(torch.isfinite(outs['inference_mode']).all())}
snap.restore()
try:
    losses = [T._train_step(base)[4] for _ in range(3)]
    torch.cuda.synchronize()
    res['train_ok'], res['losses'] = True, losses
except RuntimeError as e:
    res['train_ok'], res['err'] = False, str(e)[:200]
res['graph_breaks'] = int(sum(du.counters['graph_break'].values()))
if stack is not None:
    stack.uninstall()
if h is not None:
    res['wrapped'] = len(h.report['wrapped'])
    h.uninstall()
print('G18JSON ' + json.dumps(res))
"""


def scan_all_inference_tensors(base: dict) -> list[str]:
    """Non-mutating scan of EVERY reachable cache (model / criterion instance dicts + buffers, all `second_opt.*` and
    `gb300_speedup_lab.*` module globals) for inference tensors. No sanitizing anywhere."""
    import torch.nn as nn

    out: list[str] = []
    seen: set[int] = set()

    def val(x, path, depth=0):
        if depth > 6:
            return
        if isinstance(x, torch.Tensor):
            if x.is_inference():
                out.append(path)
        elif isinstance(x, dict):
            for v in list(x.values()):
                val(v, path, depth + 1)
        elif isinstance(x, (list, tuple)):
            for v in x:
                val(v, path, depth + 1)

    def walk(o, path, depth=0):
        if depth > 4 or id(o) in seen:
            return
        seen.add(id(o))
        for sub in (o.modules() if isinstance(o, nn.Module) else [o]):
            if isinstance(sub, nn.Module):
                for k, b in sub._buffers.items():
                    if isinstance(b, torch.Tensor) and b.is_inference():
                        out.append(f"{path}:{type(sub).__name__}._buffers.{k}")
            for k, v in list(getattr(sub, "__dict__", {}).items()):
                if k in ("_buffers", "_parameters", "_modules"):
                    continue
                if isinstance(v, (torch.Tensor, dict, list, tuple)):
                    val(v, f"{path}:{type(sub).__name__}.{k}")
                elif (hasattr(v, "__dict__") and not isinstance(v, (type, nn.Module))
                      and type(v).__module__.startswith(("second_opt", "gb300_speedup_lab"))):
                    walk(v, f"{path}.{k}", depth + 1)

    walk(base["model"], "model")
    walk(base["crit"], "crit")
    for mname, mod in list(sys.modules.items()):
        if mod is None or not mname.startswith(("second_opt.", "gb300_speedup_lab.")) or ".test_" in mname:
            continue
        for k, v in list(vars(mod).items()):
            if not k.startswith("__") and isinstance(v, (torch.Tensor, dict, list, tuple)):
                try:
                    val(v, f"{mname}:{k}")
                except Exception:  # noqa: BLE001
                    pass
    return sorted(out)


@CUDA
def test_gpu_400m_negative_control_unpatched_inference_first_train_fails() -> None:
    r = _run(_E2E, ["none", "off", "0"], UPSTREAM_SRC, cpu=False, timeout=2400)
    assert r["eval_finite"] and "inference_mode" not in r["eval_err"]
    # eval(inference_mode) -> eval(no_grad) already crashes (in-place zero_ of a cached inference scratch tensor),
    # and eval(inference_mode) -> train fails (inference tensor saved for backward / updated in place)
    assert "inference tensor" in r["eval_err"].get("no_grad", "").lower(), r["eval_err"]
    assert len(r["leaks"]) >= 25 and not r["train_ok"] and "inference" in r["err"].lower(), r
    print(f"  [g18 400M unpatched] {len(r['leaks'])} leaked cache tensors -> no_grad eval FAILS "
          f"({r['eval_err']['no_grad'][:60]}) and train FAILS ({r['err'][:60]})")


@CUDA
@pytest.mark.parametrize("rung,compile_regions", [("off", "0"), ("g14", "0"), ("off", "1")])
def test_gpu_400m_inference_first_then_train_dropin_and_patch_bit_exact(patched_src: pathlib.Path, rung: str,
                                                                        compile_regions: str) -> None:
    dr = _run(_E2E, ["dropin", rung, compile_regions], UPSTREAM_SRC, cpu=False, timeout=3000)
    pa = _run(_E2E, ["none", rung, compile_regions], patched_src, cpu=False, timeout=3000)
    for r in (dr, pa):
        assert r["leaks"] == [], r["leaks"]
        assert r["train_ok"], r.get("err")
        assert r["eval_err"] == {} and r["eval_equal"] and r["eval_finite"] and r["graph_breaks"] == 0, r
        assert all(x == x and abs(x) < 1e6 for x in r["losses"])
    assert dr["wrapped"] == 29
    # step 0 (forward + loss after the inference-first eval) is bit-identical drop-in vs patch; later steps differ only
    # by the stack's run-to-run nondeterminism (drop-in vs drop-in differs the same way, ~1e-4 rel; see report)
    assert dr["losses"][0] == pa["losses"][0], (dr["losses"], pa["losses"])
    assert all(abs(a - b) <= 2e-3 * abs(b) for a, b in zip(dr["losses"], pa["losses"])), (dr["losses"], pa["losses"])
    print(f"  [g18 400M rung={rung} compile={compile_regions}] inference-first -> train OK with 0 leaks, "
          f"0 graph breaks, eval inference==no_grad bitwise; step-0 loss drop-in == patch bitwise; "
          f"losses {dr['losses']} vs {pa['losses']}")
