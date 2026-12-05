"""G19-B tests: Phase-6 mega-manifest hygiene patch (`g19_phase6_hygiene_and_manifest.patch`) + runtime drop-in.

Every core test runs against BOTH implementations: the drop-in module and the patched upstream
`second_opt/vos/phase6_hygiene.py` loaded from a temporary `/home` git worktree (`git apply`, removed afterwards).
data.py / train_vos.py wiring is exercised in subprocesses whose PYTHONPATH points at the patched worktree, and
in-process through the drop-in on the unmodified tree (with an unpatched negative control).

GPU: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, `flock /tmp/gb300_gpu1.lock` + safe_run_guarded.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import textwrap
import threading
import uuid
import warnings

import numpy as np
import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19

LAB = pathlib.Path(__file__).resolve().parent
REPO = LAB.parents[1]
UPSTREAM_SRC = REPO / "b300_400m_scratch" / "src"
PATCH = LAB / "g19_phase6_hygiene_and_manifest.patch"
G18_PATCH = LAB / "g18_upstream_inference_mode_cache_fixes.patch"
TMP_BASE = pathlib.Path(os.environ.get("G19B_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g19b"))
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GB300")


def _nfd() -> int:
    return len(os.listdir("/proc/self/fd"))


# ------------------------------------------------------------------------------------------------- fixtures
def _git(*args: str, cwd: pathlib.Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


@pytest.fixture(scope="session")
def worktrees() -> dict[str, pathlib.Path]:
    """Two temp `/home` git worktrees of HEAD: G19 standalone, and G18 then G19 stacked. Removed at session end."""
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    out: dict[str, pathlib.Path] = {}
    made: list[pathlib.Path] = []
    try:
        for name, patches in (("standalone", [PATCH]), ("stacked", [G18_PATCH, PATCH])):
            wt = TMP_BASE / f"wt_{name}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            r = _git("worktree", "add", "--detach", str(wt), "HEAD")
            assert r.returncode == 0, r.stderr
            made.append(wt)
            for p in patches:
                for cmd in (["apply", "--check", str(p)], ["apply", str(p)]):
                    r = _git(*cmd, cwd=wt)
                    assert r.returncode == 0, (name, p.name, cmd, r.stderr)
            out[name] = wt
        yield out
    finally:
        for wt in made:
            _git("worktree", "remove", "--force", str(wt))
            shutil.rmtree(wt, ignore_errors=True)
        _git("worktree", "prune")


def _load_patched_core(wt: pathlib.Path):
    path = wt / "b300_400m_scratch/src/second_opt/vos/phase6_hygiene.py"
    spec = importlib.util.spec_from_file_location(f"g19_patched_core_{uuid.uuid4().hex[:6]}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session", params=["dropin", "patched"])
def impl(request, worktrees):
    return g19 if request.param == "dropin" else _load_patched_core(worktrees["standalone"])


def _env(src: pathlib.Path) -> dict[str, str]:
    env = dict(os.environ)
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and pathlib.Path(p) != UPSTREAM_SRC]
    env["PYTHONPATH"] = os.pathsep.join([str(src), str(REPO)] + rest)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_json(code: str, args: list[str], src: pathlib.Path, *, timeout: int = 1800, cpu: bool = True) -> dict:
    env = _env(src)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=timeout,
                       cwd=str(REPO))
    line = next((x for x in r.stdout.splitlines() if x.startswith("G19JSON ")), None)
    assert line is not None, (r.returncode, r.stdout[-3000:], r.stderr[-5000:])
    return json.loads(line[len("G19JSON "):])


# ------------------------------------------------------------------------------------------- patch structure
def test_patch_applies_standalone_and_stacked_after_g18_and_core_is_byte_identical(worktrees) -> None:
    txt = PATCH.read_text()
    files = sorted(set(l.split(" b/")[-1] for l in txt.splitlines() if l.startswith("diff --git ")))
    assert files == ["b300_400m_scratch/src/second_opt/vos/data.py",
                     "b300_400m_scratch/src/second_opt/vos/phase6_hygiene.py",
                     "b300_400m_scratch/src/second_opt/vos/train_vos.py"]
    src = (LAB / "g19_phase6_hygiene_and_manifest.py").read_text()
    core = src[src.index("# ==== G19-CORE-BEGIN ===="):src.index("# ==== G19-CORE-END ====")]
    for wt in worktrees.values():
        up = (wt / "b300_400m_scratch/src/second_opt/vos/phase6_hygiene.py").read_text()
        assert core in up, "patched phase6_hygiene.py must carry the drop-in core byte-identically"
    # stacked tree carries both patches; standalone has no G18 tags
    st = (worktrees["stacked"] / "b300_400m_scratch/src/second_opt/vos/models.py").read_text()
    sa = (worktrees["standalone"] / "b300_400m_scratch/src/second_opt/vos/models.py").read_text()
    assert "G18-C: never cache an inference tensor" in st and "G18-C" not in sa
    removed = [l[1:] for l in txt.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert len(removed) <= 45, len(removed)
    assert _git("status", "--porcelain", "--", "b300_400m_scratch").stdout.strip() == ""


# ------------------------------------------------------------------------------------------------- (1) pool
def _make_files(root: pathlib.Path, n: int, size: int = 4096) -> list[pathlib.Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = root / f"f{i:05d}.bin"
        if not p.exists():
            p.write_bytes(i.to_bytes(4, "little") * (size // 4))
        paths.append(p)
    return paths


@pytest.fixture(scope="session")
def files700() -> list[pathlib.Path]:
    root = TMP_BASE / "fd_files_700"
    paths = _make_files(root, 700)
    yield paths


def test_pool_lru_hit_miss_evict_and_bound(impl, files700) -> None:
    pool = impl.ShardFDLRUPool(max_open_fds=32)
    base = _nfd()
    for p in files700[:100]:
        assert pool.pread(p, 4, 0) == int(p.stem[1:]).to_bytes(4, "little")
        assert pool.open_fds() <= 32
    st = pool.stats()
    assert st["misses"] == 100 and st["evictions"] == 68 and st["open_fds"] == 32 and st["peak_open"] == 32
    assert _nfd() - base == 32
    for p in files700[68:100]:                         # the 32 most recent are cached -> hits
        pool.pread(p, 4, 8)
    assert pool.stats()["hits"] == 32 and pool.stats()["misses"] == 100
    pool.close_all()
    assert pool.open_fds() == 0 and _nfd() == base


def test_pool_pinned_fd_is_never_closed_by_eviction_discard_or_close_all(impl, files700) -> None:
    pool = impl.ShardFDLRUPool(max_open_fds=4)
    base = _nfd()
    fd0 = pool.acquire(files700[0])
    for p in files700[1:20]:                          # heavy churn while fd0 is pinned
        pool.pread(p, 4, 0)
    pool.discard(files700[0])
    pool.close_all()
    assert os.pread(fd0, 4, 0) == (0).to_bytes(4, "little")      # still valid: no EBADF, not recycled
    assert pool.stats()["pinned"] == 1
    pool.release(files700[0], fd0)
    assert pool.open_fds() == 0 and _nfd() == base
    with pytest.raises(OSError):
        os.fstat(fd0)                                   # closed by its last release
    # transient overflow when every slot is pinned
    pins = [(p, pool.acquire(p)) for p in files700[:6]]
    assert pool.open_fds() == 6 and pool.stats()["overflow_events"] >= 1
    for p, fd in pins:
        pool.release(p, fd)
    assert pool.open_fds() == 4
    pool.close_all()


@pytest.mark.parametrize("cap", [512, 32])
def test_pool_concurrent_stress_zero_ebadf_bounded_fds(impl, files700, cap) -> None:
    pool = impl.ShardFDLRUPool(max_open_fds=cap)
    base = _nfd()
    errors: list[str] = []
    stop = threading.Event()
    n_threads = 16
    peak = [0]

    def reader(seed: int) -> None:
        rng = random.Random(seed)
        for _ in range(1500):
            p = files700[rng.randrange(len(files700))]
            try:
                b = pool.read_exact(p, 8, 4 * rng.randrange(512))
                if b[:4] != int(p.stem[1:]).to_bytes(4, "little"):
                    errors.append(f"wrong data {p.name}")
                if not pool.fadvise(p, 0, 4096):
                    errors.append("fadvise failed")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    def evictor() -> None:
        rng = random.Random(99)
        while not stop.is_set():
            if rng.random() < 0.5:
                pool.close_all()
            else:
                pool.discard(files700[rng.randrange(len(files700))])
            peak[0] = max(peak[0], _nfd() - base)

    ths = [threading.Thread(target=reader, args=(i,)) for i in range(n_threads)]
    ev = threading.Thread(target=evictor)
    ev.start()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    stop.set()
    ev.join()
    assert errors == [], errors[:5]
    assert peak[0] <= cap + n_threads + 2, (peak[0], cap)
    assert pool.stats()["peak_open"] <= cap + n_threads
    pool.close_all()
    assert pool.open_fds() == 0 and _nfd() == base
    del pool


def test_pool_gc_closes_fds_and_capacity_warning(impl, files700) -> None:
    base = _nfd()
    pool = impl.ShardFDLRUPool(max_open_fds=8)
    for p in files700[:8]:
        pool.pread(p, 4, 0)
    assert _nfd() - base == 8
    del pool
    import gc

    gc.collect()
    assert _nfd() == base
    with pytest.warns(impl.FDPoolCapacityWarning):
        impl.ShardFDLRUPool(max_open_fds=128, n_datasets=25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        impl.ShardFDLRUPool(max_open_fds=512, n_datasets=200)
        impl.ShardFDLRUPool(max_open_fds=128, n_datasets=24)
    with pytest.raises(ValueError):
        impl.ShardFDLRUPool(max_open_fds=0)


_FORK = r"""
import json, os, sys, threading, time, importlib.util
spec = importlib.util.spec_from_file_location('core', sys.argv[1]); core = importlib.util.module_from_spec(spec)
sys.modules['core'] = core; spec.loader.exec_module(core)
files = sys.argv[2:]
pool = core.ShardFDLRUPool(max_open_fds=64)
for p in files[:40]:
    pool.pread(p, 4, 0)
held = threading.Event(); go = threading.Event()
def hog():                                  # holds the pool lock across the fork
    with pool._lock:
        held.set(); go.wait(5)
t = threading.Thread(target=hog); t.start(); held.wait()
pid = os.fork()
if pid == 0:
    try:
        n0 = pool.stats()['open_fds']       # fresh lock + inherited fds dropped by the at-fork hook
        ok = pool.read_exact(files[50], 4, 0) == (50).to_bytes(4, 'little')
        os._exit(0 if (n0 == 0 and ok and pool.stats()['fork_resets'] == 1) else 3)
    except BaseException:
        os._exit(4)
go.set(); t.join()
_, status = os.waitpid(pid, 0)
parent_ok = pool.read_exact(files[10], 4, 0) == (10).to_bytes(4, 'little') and pool.stats()['open_fds'] == 40
print('G19JSON ' + json.dumps({'child_status': os.waitstatus_to_exitcode(status), 'parent_ok': parent_ok}))
"""


def test_pool_fork_safety_child_fresh_lock_and_no_inherited_fds(impl, files700) -> None:
    core_path = pathlib.Path(impl.__file__)
    r = subprocess.run([sys.executable, "-c", _FORK, str(core_path), *[str(p) for p in files700[:60]]],
                       capture_output=True, text=True, timeout=120, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    line = next(x for x in r.stdout.splitlines() if x.startswith("G19JSON "))
    out = json.loads(line[8:])
    assert out == {"child_status": 0, "parent_ok": True}, (out, r.stderr[-2000:])


# --------------------------------------------------------------------------------------- (1b) shard wiring
_SHARDS = r"""
import json, os, sys, numpy as np
from pathlib import Path
mode, root, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
from second_opt.vos import data
if mode == 'dropin':
    from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
    h = g19.install_g19_phase6_hygiene()
hs = [data.VOSShardHandle(root / f's{i:04d}', 4, 2, 16, 16) for i in range(n)]
nfd = lambda: len(os.listdir('/proc/self/fd'))
b = nfd()
for sh in hs:
    sh.advise_willneed(1, use_fadvise=False)
off = nfd() - b
for sh in hs:
    sh.advise_willneed(2, use_fadvise=True)
    sh.advise_masks_willneed(3, use_fadvise=True)
on = nfd() - b
per_handle = sum(int(getattr(sh, '_rgb_fd', None) is not None) + int(getattr(sh, '_masks_fd', None) is not None) for sh in hs)
for sh in hs:
    sh.close_fadvise_fds()
closed = nfd() - b
res = {'fadvise_off_delta': off, 'fadvise_on_delta': on, 'per_handle_fds': per_handle, 'after_close_delta': closed,
       'native': hasattr(data, 'get_default_shard_fd_pool')}
if mode == 'dropin':
    h.uninstall()
print('G19JSON ' + json.dumps(res))
"""


@pytest.fixture(scope="session")
def shard_root() -> pathlib.Path:
    root = TMP_BASE / "shards_920"
    t, h, w = 2, 16, 16
    for i in range(920):
        d = root / f"s{i:04d}"
        if not (d / "masks.bin").exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / "rgb.bin").write_bytes(b"\0" * (4 * t * h * w * 3))
            (d / "masks.bin").write_bytes(b"\0" * (4 * t * h * (w // 8)))
    return root


def test_shard_fadvise_fds_bounded_by_pool_across_920_shards(worktrees, shard_root) -> None:
    un = _run_json(_SHARDS, ["none", str(shard_root), "920"], UPSTREAM_SRC)
    dr = _run_json(_SHARDS, ["dropin", str(shard_root), "920"], UPSTREAM_SRC)
    pa = _run_json(_SHARDS, ["none", str(shard_root), "920"],
                   worktrees["standalone"] / "b300_400m_scratch/src")
    assert un["fadvise_off_delta"] == dr["fadvise_off_delta"] == pa["fadvise_off_delta"] == 0
    assert un["fadvise_on_delta"] == 2 * 920 and un["per_handle_fds"] == 2 * 920       # negative control: unbounded
    for r in (dr, pa):
        assert r["per_handle_fds"] == 0 and 0 < r["fadvise_on_delta"] <= 512, r
        assert r["after_close_delta"] == 0, r
    assert pa["native"] and not dr["native"]


def test_upstream_data_tests_pass_on_patched_worktree(worktrees) -> None:
    wt = worktrees["stacked"]
    env = _env(wt / "b300_400m_scratch/src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        str(wt / "b300_400m_scratch/tests/test_vos_data_and_metrics.py"), "-k",
                        "zero_persistent or shard_handle or sampling_weights or memmap_dataset or v4_balanced",
                        "--basetemp", str(TMP_BASE / f"pt_{uuid.uuid4().hex[:6]}")],
                       env=env, capture_output=True, text=True, timeout=1800, cwd=str(wt / "b300_400m_scratch"))
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    assert r.returncode == 0 and "failed" not in tail, (tail, r.stdout[-3000:])
    assert "passed" in tail


# ---------------------------------------------------------------------------------------- (2) repeat cap
def _check_caps(p: dict, base: dict, elig: dict, budget: float, r) -> None:
    assert math.isclose(math.fsum(p.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)
    for k, v in p.items():
        lim = (r.get(k, 0.0) if isinstance(r, dict) else r) * elig.get(k, 0)
        assert v * budget <= lim, (k, v * budget, lim)             # strict, no tolerance
        if elig.get(k, 0) == 0 or base.get(k, 0.0) <= 0.0:
            assert v == 0.0
        else:
            assert v > 0.0, f"silent collapse of {k}"


def _kkt(p: dict, base: dict, elig: dict, budget: float, r: float) -> None:
    """Water-filling optimality: un-capped domains share ONE ratio p/b, capped domains sit exactly at their cap and
    would exceed it at that ratio."""
    free = [k for k in p if p[k] > 0 and p[k] * budget < r * elig[k] * (1 - 1e-12)]
    ratios = [p[k] / base[k] for k in free]
    if ratios:
        assert max(ratios) - min(ratios) <= 1e-12 * max(ratios)
        lam = ratios[0]
        for k in p:
            if p[k] > 0 and k not in free:
                assert lam * base[k] >= p[k] * (1 - 1e-12)


@pytest.mark.parametrize("run,budget", [("600s", 96_000.0), ("2hr", 1_150_000.0), ("72hr", 41_500_000.0)])
def test_repeat_cap_realistic_budgets(impl, run, budget) -> None:
    rng = np.random.default_rng(7)
    names = [f"d{i:02d}" for i in range(40)]
    elig = {n: int(rng.integers(1, 2_000_000)) if i % 7 else int(rng.integers(1, 300)) for i, n in enumerate(names)}
    elig["zero_rows"] = 0
    elig["single_row"] = 1
    base = {n: float(rng.random()) for n in elig}
    base["single_row"] = 0.05
    r = 5.0
    cap_sum = math.fsum(r * n / budget for n in elig.values())
    if cap_sum < 1.0:
        with pytest.warns(impl.G19BudgetInfeasibleWarning):
            p, rep = impl.compute_budget_scaled_domain_probs(base, elig, budget, r, return_report=True)
        assert not rep["feasible"]
        return
    p, rep = impl.compute_budget_scaled_domain_probs(base, elig, budget, r, return_report=True)
    assert rep["feasible"]
    _check_caps(p, base, elig, budget, r)
    _kkt(p, base, elig, budget, r)
    assert p["zero_rows"] == 0.0 and 0.0 < p["single_row"] * budget <= 5.0


def test_repeat_cap_adversarial_infeasible_zero_single_and_determinism(impl, worktrees) -> None:
    base = {"a": 0.7, "b": 0.2, "c": 0.1, "z": 0.3, "s": 0.01}
    elig = {"a": 100, "b": 50, "c": 10, "z": 0, "s": 1}
    with pytest.warns(impl.G19BudgetInfeasibleWarning) as w:
        p = impl.compute_budget_scaled_domain_probs(base, elig, 10_000, 5.0)
    assert w[0].message.report["feasible"] is False
    caps = {k: 5.0 * float(elig[k]) / 10_000.0 for k in elig}
    tot = math.fsum(caps[k] for k in ("a", "b", "c", "s"))
    for k in ("a", "b", "c", "s"):
        assert math.isclose(p[k], caps[k] / tot, rel_tol=1e-15)
    assert p["z"] == 0.0
    # per-domain limits + exact cap lock
    lim = {"a": 1.0, "b": 50.0, "c": 50.0, "s": 50.0, "z": 50.0}
    p2 = impl.compute_budget_scaled_domain_probs(base, elig, 1000, lim)
    assert p2["a"] * 1000 <= 100 * 1.0 and math.isclose(p2["a"], 0.1, rel_tol=1e-15) and p2["z"] == 0.0
    _check_caps(p2, base, elig, 1000, lim)
    # dict-order invariance (bitwise) over 50 permutations
    keys = list(base)
    ref = None
    for i in range(50):
        random.Random(i).shuffle(keys)
        pp = impl.compute_budget_scaled_domain_probs({k: base[k] for k in keys}, {k: elig[k] for k in reversed(keys)},
                                                     1000, lim)
        bits = {k: float(v).hex() for k, v in pp.items()}
        assert ref is None or bits == ref
        ref = bits
    # non-finite / negative base, invalid inputs
    p3 = impl.compute_budget_scaled_domain_probs({"a": float("nan"), "b": -1.0, "c": 1.0}, {"a": 5, "b": 5, "c": 5},
                                                 10, 5.0)
    assert p3 == {"a": 0.0, "b": 0.0, "c": 1.0}
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            impl.compute_budget_scaled_domain_probs(base, elig, bad, 5.0)
    with pytest.raises(ValueError):
        impl.compute_budget_scaled_domain_probs(base, elig, 10, -1.0)


_RANKDET = r"""
import json, sys, importlib.util
spec = importlib.util.spec_from_file_location('core', sys.argv[1]); core = importlib.util.module_from_spec(spec)
sys.modules['core'] = core; spec.loader.exec_module(core)
import numpy as np
rng = np.random.default_rng(3)
names = [f'dom_{i}' for i in range(64)]
base = {n: float(rng.random()) for n in names}; elig = {n: int(rng.integers(0, 50000)) for n in names}
p = core.compute_budget_scaled_domain_probs(base, elig, 2_000_000, 5.0)
print('G19JSON ' + json.dumps({k: float(v).hex() for k, v in sorted(p.items())}))
"""


def test_repeat_cap_bit_identical_across_processes_hashseeds(impl) -> None:
    outs = []
    for seed in ("0", "1", "12345"):
        r = subprocess.run([sys.executable, "-c", _RANKDET, str(pathlib.Path(impl.__file__))], capture_output=True,
                           text=True, timeout=120, env={**os.environ, "PYTHONHASHSEED": seed, "CUDA_VISIBLE_DEVICES": ""})
        outs.append(next(x for x in r.stdout.splitlines() if x.startswith("G19JSON ")))
    assert outs[0] == outs[1] == outs[2]


_LOADER = r"""
import json, sys, hashlib, numpy as np, warnings
mode, spec = sys.argv[1], sys.argv[2]
spec = json.loads(spec) if spec.startswith('{') else spec
from second_opt.vos import data
if mode == 'dropin':
    from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
    h = g19.install_g19_phase6_hygiene()
class FakeDS:
    def __init__(self):
        rng = np.random.default_rng(5)
        self.dataset_names = ['sav', 'mosev2', 'lvos_v2', 'tiny', 'davis2017', 'empty']
        sizes = [6000, 900, 300, 3, 60, 0]
        self.dataset_ids = np.concatenate([np.full(s, i, dtype=np.int64) for i, s in enumerate(sizes)])
        rng.shuffle(self.dataset_ids)
    def __len__(self): return len(self.dataset_ids)
    def dataset_counts(self):
        return {n: int((self.dataset_ids == i).sum()) for i, n in enumerate(self.dataset_names)}
out = {}
for budget in (None, 1e3, 20000.0, 2000.0, 1e5):
    kw = {} if budget is None else {'total_budget_clips': budget, 'domain_repeat_limit': 5.0}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        ld = data.DistributedVOSLoader(FakeDS(), 8, seed=1, dataset_sampling_weights=spec, num_threads=1, **kw)
    p = ld._probs if ld._probs is not None else np.zeros(1)
    order = np.concatenate([ld.next_indices() for _ in range(50)])
    ds = ld.dataset
    shares = {n: float(p[ds.dataset_ids == i].sum()) for i, n in enumerate(ds.dataset_names)} if ld._probs is not None else None
    out[str(budget)] = {'probs_none': ld._probs is None,
                        'applied': (getattr(ld, '_domain_budget_report', None) or {}).get('applied'),
                        'probs_sha': hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest(),
                        'order_sha': hashlib.sha256(order.tobytes()).hexdigest(), 'shares': shares,
                        'warn': [type(x.message).__name__ for x in w]}
    ld.close()
if mode == 'dropin':
    h.uninstall()
print('G19JSON ' + json.dumps(out))
"""


@pytest.mark.parametrize("spec", ["v4_balanced_hard", "natural", '{"tiny": 0.5, "sav": 0.3, "mosev2": 0.2}'])
def test_loader_budget_cap_dropin_equals_patch_and_legacy_unchanged(worktrees, spec) -> None:
    un = _run_json(_LOADER.replace("for budget in (None, 1e3, 20000.0, 2000.0, 1e5)", "for budget in (None,)"),
                   ["none", spec], UPSTREAM_SRC)
    dr = _run_json(_LOADER, ["dropin", spec], UPSTREAM_SRC)
    pa = _run_json(_LOADER, ["none", spec], worktrees["standalone"] / "b300_400m_scratch/src")
    assert dr == pa, (dr, pa)                                 # bit-identical probs + epoch order
    un_none = {k: v for k, v in un["None"].items() if k != "applied"}
    assert {k: v for k, v in dr["None"].items() if k != "applied"} == un_none   # legacy when budget is None
    sizes = {"sav": 6000, "mosev2": 900, "lvos_v2": 300, "tiny": 3, "davis2017": 60, "empty": 0}
    n_tot = sum(sizes.values())
    for b in ("1000.0", "20000.0", "2000.0", "100000.0"):
        r = dr[b]
        infeasible = 5.0 * n_tot < float(b)
        assert ("G19BudgetInfeasibleWarning" in r["warn"]) == infeasible, (b, r["warn"])
        if not r["applied"]:
            # non-binding budget (bug-hunter #2714 P2): probs + epoch order bit-identical to legacy
            # (uniform `None` stays a without-replacement permutation)
            assert {k: r[k] for k in ("probs_none", "probs_sha", "order_sha")} == \
                {k: un_none[k] for k in ("probs_none", "probs_sha", "order_sha")}, b
            continue
        assert not r["probs_none"]
        for k, v in r["shares"].items():
            if not infeasible:
                assert v * float(b) <= 5.0 * sizes[k] * (1 + 1e-12), (b, k, v)
            if sizes[k]:
                assert v > 0.0
    applied = {b: dr[b]["applied"] for b in ("1000.0", "20000.0", "2000.0", "100000.0")}
    if spec.startswith("{"):                          # tiny-heavy explicit weights: the cap binds (3 rows x 5 repeats)
        assert applied == {"1000.0": True, "20000.0": True, "2000.0": True, "100000.0": True}, applied
    else:                                             # small budget: nothing binds; infeasible budget: always applied
        assert applied["1000.0"] is False and applied["100000.0"] is True, applied
        if spec == "natural":                         # proportional mix: all-or-nothing
            assert applied == {"1000.0": False, "20000.0": False, "2000.0": False, "100000.0": True}, applied


# ---------------------------------------------------------------------------------- (3a) GMoE freeze guard
def test_gmoe_bias_freeze_resolution_and_warnings(impl) -> None:
    W = impl.GMoEBiasFreezeMisalignmentWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert impl.resolve_gmoe_bias_freeze_frac(None, 0.0) == 0.90
        assert impl.resolve_gmoe_bias_freeze_frac("legacy", 0.10) == 0.90          # exact legacy
        assert impl.resolve_gmoe_bias_freeze_frac("auto", 0.10) == 0.90
        assert impl.resolve_gmoe_bias_freeze_frac("auto", 0.0) == 0.90
        assert impl.resolve_gmoe_bias_freeze_frac("auto", 0.06) == 1.0 - 0.06
        assert impl.resolve_gmoe_bias_freeze_frac("legacy", 0.06, fp8_enabled=False) == 0.90
        assert impl.resolve_gmoe_bias_freeze_frac("auto", 0.06, fp8_enabled=False) == 0.90   # no cooldown w/o FP8
        assert impl.resolve_gmoe_bias_freeze_frac(0.97, 0.06) == 0.97
        assert impl.resolve_gmoe_bias_freeze_frac("0.94", 0.06) == 0.94
    with pytest.warns(W, match="PRECEDES"):
        assert impl.resolve_gmoe_bias_freeze_frac("legacy", 0.06) == 0.90            # the g24b 0.90 < 0.94 bug
    with pytest.warns(W):
        impl.resolve_gmoe_bias_freeze_frac(0.93, 0.06)
    for bad in (0.0, 1.5, "x", float("nan")):
        with pytest.raises(ValueError):
            impl.resolve_gmoe_bias_freeze_frac(bad, 0.06)
    with pytest.raises(ValueError):
        impl.resolve_gmoe_bias_freeze_frac("auto", 1.0)


@pytest.mark.parametrize("spec,c,fp8", [("auto", 0.06, True), ("legacy", 0.06, True), ("auto", 0.10, True),
                                        (0.97, 0.06, True), ("legacy", 0.0, False), ("auto", 0.25, True)])
def test_gmoe_freeze_schedule_dropin_matches_patched_rule_every_step(spec, c, fp8) -> None:
    total = 997
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sched = g19.GMoEBiasFreezeSchedule(spec, c, fp8, total_steps=total, start_step=1)
        f = g19.resolve_gmoe_bias_freeze_frac(spec, c, fp8_enabled=fp8, warn=False)
    flips = []
    for step in range(1, total + 1):
        progress = float(step - 1) / float(total)
        fp8_active = not (fp8 and c > 0.0 and progress >= 1.0 - c)
        legacy = bool(progress >= 0.90 or (fp8 and not fp8_active))       # unpatched caller
        patched = bool(progress >= f or (fp8 and not fp8_active))        # patched train_vos
        got = sched.decide(legacy)
        sched.calls += 1
        assert got == patched, (step, progress, got, patched)
        flips.append(patched)
    assert any(flips) and not flips[0]


_PARSER = r"""
import json, warnings
from second_opt.vos import train_vos as tv
p = tv.build_vos_arg_parser()
a = p.parse_args(['--run-name', 'x', '--gmoe-bias-freeze-frac', 'auto', '--total-budget-clips', '96000', '--domain-repeat-limit', '4'])
d = p.parse_args(['--run-name', 'x'])
src = open(tv.__file__).read()
print('G19JSON ' + json.dumps({'auto': a.gmoe_bias_freeze_frac, 'budget': a.total_budget_clips, 'lim': a.domain_repeat_limit,
      'defaults': [d.gmoe_bias_freeze_frac, d.total_budget_clips, d.domain_repeat_limit],
      'inline_090_gone': 'progress >= 0.90) or (fp8_enabled' not in src,
      'old_anchor_gone': '0.0 * unc_logits.sum()' not in src and '0.0 * pass1_s4.sum()' not in src}))
"""


def test_patched_train_vos_cli_and_inline_freeze_replaced(worktrees) -> None:
    r = _run_json(_PARSER, [], worktrees["stacked"] / "b300_400m_scratch/src")
    assert r == {"auto": "auto", "budget": 96000.0, "lim": 4.0, "defaults": ["legacy", None, 5.0],
                 "inline_090_gone": True, "old_anchor_gone": True}, r


# ------------------------------------------------------------------------------------------- (3b) anchors
def test_nan_safe_zero_anchor_exact_zero_value_and_grads(impl) -> None:
    for fill in (1.5, -2.0, float("inf"), float("-inf"), float("nan")):
        x = torch.randn(3, 4, 5, dtype=torch.float32)
        x[1, 2, 3] = fill
        x[0, 0, 0] = fill                                # also the anchored element itself
        x.requires_grad_(True)
        a = impl.nan_safe_zero_anchor(x)
        assert a.item() == 0.0 and a.dim() == 0
        a.backward()
        assert x.grad is not None and torch.count_nonzero(x.grad) == 0 and torch.isfinite(x.grad).all()
        # negative control: the legacy `0.0 * x.sum()` anchor poisons the loss on any inf/nan
        legacy = (0.0 * x.detach().sum()).item()
        assert (legacy == 0.0) == math.isfinite(fill)
    for shape in ((), (0, 3), (7,)):
        y = torch.ones(shape, requires_grad=True)
        impl.nan_safe_zero_anchor(y).backward()
        assert y.grad is not None and torch.count_nonzero(y.grad) == 0
    # exact loss delta: loss + anchor == loss bitwise (also for -0.0 anchors)
    loss = torch.tensor(0.123456789, dtype=torch.float32)
    z = torch.tensor([-3.0], requires_grad=True)
    assert torch.equal(loss + impl.nan_safe_zero_anchor(z), loss)


def test_nan_safe_zero_anchor_dynamo_fullgraph_zero_breaks(impl) -> None:
    import torch._dynamo as dy

    def f(x):
        return x.square().mean() + impl.nan_safe_zero_anchor(x * 2.0)

    dy.reset()
    e = dy.explain(f)(torch.randn(4, 5))
    assert e.graph_break_count == 0 and e.graph_count == 1
    out = torch.compile(f, fullgraph=True, backend="eager")(torch.randn(4, 5))
    assert torch.isfinite(out)


_DDP = r"""
import json, os, sys, torch, torch.nn as nn, torch.distributed as dist
rank, world, initf, variant, core_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
import importlib.util
spec = importlib.util.spec_from_file_location('core', core_path); core = importlib.util.module_from_spec(spec)
sys.modules['core'] = core; spec.loader.exec_module(core)
dist.init_process_group('gloo', init_method='file://' + initf, rank=rank, world_size=world)
torch.manual_seed(0)
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Linear(8, 8); self.mask_head = nn.Linear(8, 1); self.unc_head = nn.Linear(8, 1)
        self.pass1_mask_head = nn.Linear(8, 1)
    def forward(self, x):
        h = torch.relu(self.trunk(x))
        return {'mask': self.mask_head(h), 'unc': self.unc_head(h), 'pass1': self.pass1_mask_head(h)}
m = nn.parallel.DistributedDataParallel(M(), static_graph=True)
opt = torch.optim.SGD(m.parameters(), lr=0.1)
g = torch.Generator().manual_seed(100 + rank)
log = []
# step kinds: 'normal' (criterion uses all heads), 'tiny' (t_len<=1 / pass1-less: criterion drops unc+pass1),
# 'empty' (all-void: criterion drops them AND unc carries an inf logit)
for kind in ['normal', 'normal', 'tiny', 'empty', 'normal', 'tiny', 'normal']:
    x = torch.randn(16, 8, generator=g)
    try:
        out = m(x)
        loss = out['mask'].square().mean()
        if kind == 'normal':
            loss = loss + 0.1 * out['unc'].square().mean() + 0.2 * out['pass1'].abs().mean()
        if kind == 'empty':
            out['unc'] = out['unc'] + torch.where(torch.arange(16).view(16, 1) == 3, float('inf'), 0.0)
        if variant == 'fixed':
            loss = loss + core.nan_safe_zero_anchor(out['unc']) + core.nan_safe_zero_anchor(out['pass1'])
        elif variant == 'legacy_anchor':
            loss = loss + 0.0 * out['unc'].sum() + 0.0 * out['pass1'].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        log.append([kind, float(loss.detach()), all(torch.isfinite(p).all().item() for p in m.parameters())])
    except RuntimeError as e:
        log.append([kind, 'CRASH', str(e)[:120]])
        print('G19JSON ' + json.dumps({'log': log, 'param_hash': None}), flush=True)
        os._exit(0)
params = [p.detach().clone() for p in m.parameters()]
h = float(sum(float(p.double().sum()) for p in params))
print('G19JSON ' + json.dumps({'log': log, 'param_hash': h}) if rank == 0 else '', flush=True)
dist.destroy_process_group()
"""


def _ddp(variant: str, core_path: pathlib.Path) -> dict:
    initf = TMP_BASE / f"ddp_init_{uuid.uuid4().hex}"
    procs = [subprocess.Popen([sys.executable, "-c", _DDP, str(r), "2", str(initf), variant, str(core_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}) for r in range(2)]
    outs = [p.communicate(timeout=300) for p in procs]
    initf.unlink(missing_ok=True)
    line = next((x for x in outs[0][0].splitlines() if x.startswith("G19JSON ")), None)
    assert line is not None, outs[0][1][-3000:]
    return json.loads(line[8:])


def test_ddp_static_graph_head_drop_crash_reproduced_and_fixed(impl) -> None:
    core = pathlib.Path(impl.__file__)
    base = _ddp("none", core)
    assert any(r[1] == "CRASH" for r in base["log"]), base               # negative control: static_graph breaks
    legacy = _ddp("legacy_anchor", core)
    assert any(isinstance(r[1], float) and not math.isfinite(r[1]) or (len(r) > 2 and r[2] is False)
               for r in legacy["log"]), legacy                            # 0 * inf -> NaN loss / params
    fixed = _ddp("fixed", core)
    assert [r[0] for r in fixed["log"]] == ["normal", "normal", "tiny", "empty", "normal", "tiny", "normal"]
    assert all(isinstance(r[1], float) and math.isfinite(r[1]) and r[2] for r in fixed["log"]), fixed
    # exact parity on the normal steps that precede the first drop (identical numerics, anchors add +-0.0)
    assert fixed["log"][:2] == base["log"][:2]


_CRIT = r"""
import json, sys, torch
mode = sys.argv[1]
from gb300_speedup_lab.walnut_h4k4_lab import g19_phase6_hygiene_and_manifest as g19
from second_opt.vos import loss_kernels_q4 as lk4, metrics as mt
h = g19.install_g19_phase6_hygiene() if mode == 'dropin' else None
dev = torch.device('cuda')
crit = lk4.VOSLossQ4(mt.VOSLoss(unc_weight=0.15, pass1_aux_weight=0.25), device='cuda')
res = {}
for t_len in (1, 4):
    torch.manual_seed(0)
    logits = torch.randn(2, t_len, 1, 64, 64, device=dev, requires_grad=True)
    tgt = (torch.rand(2, t_len, 1, 64, 64, device=dev) > 0.8).float()
    p1 = torch.randn(2, t_len, 1, 16, 16, device=dev, requires_grad=True)
    unc = torch.randn(2, t_len, 1, 16, 16, device=dev, requires_grad=True)
    loss, _ = crit(logits, tgt, pass1_mask_logits_s4=p1, unc_logits=unc, unc_weight=0.15, pass1_aux_weight=0.25,
                   return_metrics=False)
    loss.backward()
    res[t_len] = {'loss': float(loss.detach()), 'p1_grad': p1.grad is not None, 'unc_grad': unc.grad is not None,
                  'p1_nz': int(torch.count_nonzero(p1.grad)) if p1.grad is not None else -1}
if h is not None:
    h.uninstall()
print('G19JSON ' + json.dumps(res))
"""


@CUDA
def test_gpu_real_criterion_drops_iter_corr_heads_and_dropin_reattaches() -> None:
    un = _run_json(_CRIT, ["none"], UPSTREAM_SRC, cpu=False)
    dr = _run_json(_CRIT, ["dropin"], UPSTREAM_SRC, cpu=False)
    assert un["1"]["p1_grad"] is False and un["1"]["unc_grad"] is False            # t_len <= 1: both dropped
    assert dr["1"]["p1_grad"] and dr["1"]["unc_grad"] and dr["1"]["p1_nz"] == 0    # anchored, exact zero grads
    assert dr["1"]["loss"] == un["1"]["loss"] and dr["4"]["loss"] == un["4"]["loss"]  # exact loss parity
    assert un["4"]["p1_grad"] and un["4"]["unc_grad"]
    print(f"  [g19 crit] t_len=1 unpatched p1/unc grads None -> drop-in anchored (0 nonzero); losses bitwise equal")


# ======================================================================================= 2-node live DDP gate
def _batch_kind(base: dict, kind: str, g: "torch.Generator") -> dict:
    b = dict(base["batch"])
    shape = b["targets"].shape
    dev = b["targets"].device
    b["frames"] = torch.randn(b["frames"].shape, device=dev, dtype=torch.bfloat16, generator=g)
    if kind == "normal":
        b["targets"] = (torch.rand(shape, device=dev, generator=g) > 0.7).float()
    elif kind == "tiny":                                # one 2x2 object, frames 0..T-1
        t = torch.zeros(shape, device=dev)
        t[..., 40:42, 60:62] = 1.0
        b["targets"] = t
    elif kind in ("empty", "void"):
        b["targets"] = torch.zeros(shape, device=dev)
    b["valid_frame_mask"] = (torch.zeros if kind == "void" else torch.ones)(shape[0], shape[1], device=dev)
    b["drop_pass1"] = kind == "drop"                    # criterion-side drop: pass-1 term absent -> VOSLossQ4 also drops
    #                                                     unc (`want_unc` needs pass1); both heads lose their grads
    if kind == "t1":                                    # single-frame batch (NOTE: 11 other params also go unused at T=1)
        b["frames"] = b["frames"][:, :1].contiguous()
        b["targets"] = (torch.rand(b["targets"][:, :1].shape, device=dev, generator=g) > 0.7).float()
        b["valid_frame_mask"] = b["valid_frame_mask"][:, :1].contiguous()
    return b


def _g19_fwd_bwd(base: dict, model: "torch.nn.Module", batch: dict, *, anchor: str, inf_unc: bool) -> "torch.Tensor":
    """`_fwd_bwd` of the G13 harness + train_vos-style loss assembly. `anchor`: 'none' | 'core' (patched train_vos:
    unconditional `nan_safe_zero_anchor` on unc / pass1) | 'dropin' (criterion forward wrapped by the drop-in)."""
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    dev = batch["frames"].device
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
        out = model(batch["frames"], batch["prompt"], return_aux=True)
        unc = out.get("unc_logits")
        p1 = out.get("pass1_mask_logits_s4")
        if inf_unc and unc is not None:                 # one non-finite unc logit (all-empty stress)
            unc = unc + torch.where(torch.arange(unc.numel(), device=dev).view(unc.shape) == 7, float("inf"), 0.0)
        loss_vos, _ = base["crit"](out["mask_logits"], batch["targets"], occ_logits=out.get("occ_logits"),
                                   valid_frame_mask=batch["valid_frame_mask"],
                                   aux_mask_logits=out.get("aux_mask_logits"), corr_aux_dict=out.get("corr_aux"),
                                   pass1_mask_logits_s4=None if batch.get("drop_pass1") else p1, unc_logits=unc, unc_weight=0.15, pass1_aux_weight=0.25,
                                   return_metrics=False)                       # train_vos defaults
        aux = aux_acc.value(device=dev) / float(max(1, aux_acc.count))
        loss = loss_vos + aux
        if anchor == "core":
            for t in (unc, p1):
                if t is not None:
                    loss = loss + g19.nan_safe_zero_anchor(t)
    loss.backward()
    return loss


def ddp_g19(a) -> dict:
    """Live 2-node RoCEv2 `DDP(static_graph=True)` gate on the real 400M H4-K4 (`cache/tmp_g12_infra/run_2node.sh`):
    normal / tiny-target / all-empty (+inf unc logit) / all-void batches, eager or regional fullgraph compile."""
    import hashlib
    import socket

    import torch.distributed as dist
    import torch.nn as nn
    import torch._dynamo.utils as du

    from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    B, Tl, S = (int(v) for v in a.shape.split("x"))
    base = T.build_prod_base_400m(B, Tl, S, dev, compile_regions=False)
    model, opt = base["model"], base["opt"]
    h = fs.apply_walnut_fast_stack_v1(model, opt, config=fs.WalnutFastStackV1Config.up_to_rung(a.rung))
    if a.compile:
        from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], static_graph=True, broadcast_buffers=False)
    params = [p for p in model.parameters() if p.requires_grad]
    heads = [n for n, _ in model.named_parameters() if ("unc_head" in n or "pass1_mask_head" in n)]
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    res: dict = {"rank": rank, "host": socket.gethostname(), "shape": a.shape, "rung": a.rung, "compile": a.compile,
                 "anchor": a.anchor, "n_iter_corr_head_params": len(heads), "held": list(h.held),
                 "files_sha256": {f: hashlib.sha256((LAB / f).read_bytes()).hexdigest() for f in
                                  ("g19_phase6_hygiene_and_manifest.py", "test_g19_phase6_hygiene_and_manifest.py",
                                   "g19_phase6_hygiene_and_manifest.patch")}}
    g19h = None
    # (a) exact parity on a normal step, from ONE forward (backward kernels are run-to-run nondeterministic, so two
    #     full backward passes are not comparable): loss vs loss + anchors bitwise, and the gradients reaching the
    #     anchored head outputs (everything upstream of them receives exactly these) bitwise.
    if a.parity:
        from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

        nb = _batch_kind(base, "normal", torch.Generator(device=dev).manual_seed(77))  # same on all ranks
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as acc:
            out = model(nb["frames"], nb["prompt"], return_aux=True)
            lv, _ = base["crit"](out["mask_logits"], nb["targets"], occ_logits=out.get("occ_logits"),
                                 valid_frame_mask=nb["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                                 corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out["pass1_mask_logits_s4"],
                                 unc_logits=out["unc_logits"], unc_weight=0.15, pass1_aux_weight=0.25,
                                 return_metrics=False)
            l0 = lv + acc.value(device=dev) / float(max(1, acc.count))
            l1 = l0 + g19.nan_safe_zero_anchor(out["unc_logits"]) + g19.nan_safe_zero_anchor(out["pass1_mask_logits_s4"])
        hv = [out["unc_logits"], out["pass1_mask_logits_s4"]]
        g1 = torch.autograd.grad(l1, hv, retain_graph=True)
        g0 = torch.autograd.grad(l0, hv, retain_graph=False)
        res["normal_step_loss_bitwise_equal"] = bool(torch.equal(l0.detach(), l1.detach()))
        res["normal_step_head_output_grads_bitwise_equal"] = bool(all(torch.equal(x, y) for x, y in zip(g0, g1)))
        del out, l0, l1, g0, g1, lv
        model.zero_grad(set_to_none=True)
    if a.anchor == "dropin" and g19h is None:
        g19h = g19.install_g19_phase6_hygiene()
    # (b) mixed schedule
    kinds = (["normal", "tiny", "empty", "void", "drop"] * ((a.steps + 4) // 5))[:a.steps]
    log = []
    du.counters["graph_break"].clear()
    for s, kind in enumerate(kinds):
        try:
            opt.zero_grad(set_to_none=True)
            batch = _batch_kind(base, kind, g)
            loss = _g19_fwd_bwd(base, ddp, batch, anchor=a.anchor if a.anchor == "core" else "none", inf_unc=False)
            opt.step()
            for gl_ in base["gmoe"]:
                gl_.update_route_biases()
            torch.cuda.synchronize()
            log.append([s, kind, float(loss.detach())])
        except RuntimeError as e:
            log.append([s, kind, "CRASH: " + str(e)[:160]])
            break
    res["log"] = log
    res["crashes"] = sum(1 for r in log if isinstance(r[2], str))
    res["nonfinite_losses"] = sum(1 for r in log if not isinstance(r[2], str) and not math.isfinite(r[2]))
    res["graph_breaks"] = int(sum(du.counters["graph_break"].values()))
    res["params_finite"] = bool(all(torch.isfinite(p).all() for p in params))
    if res["crashes"] == 0:
        bad = 0
        for p in params:
            ref = p.detach().clone()
            dist.broadcast(ref, 0)
            bad += int(not torch.equal(ref.contiguous().view(-1).view(torch.uint8),
                                       p.detach().contiguous().view(-1).view(torch.uint8)))
        res["cross_rank_param_mismatch"] = bad
        res["n_params"] = len(params)
    gathered: list = [None] * ws
    try:
        dist.all_gather_object(gathered, res)
    except Exception:  # noqa: BLE001 - after a crash the collective state may be broken
        gathered = [res]
    if g19h is not None:
        g19h.uninstall()
    h.uninstall()
    if rank == 0:
        print("G19_GATE " + json.dumps(gathered), flush=True)
    try:
        dist.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass
    if res["crashes"]:
        os._exit(0)
    return {"ranks": gathered}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ddp_g19",), required=True)
    ap.add_argument("--shape", default="1x8x256")
    ap.add_argument("--rung", default="g14")
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--anchor", choices=("none", "core", "dropin"), default="core")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--parity", type=int, default=1)
    ddp_g19(ap.parse_args())
