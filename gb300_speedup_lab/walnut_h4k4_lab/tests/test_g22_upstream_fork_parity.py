"""Tests for G22-B2 (`g22_upstream_fork_parity.py` + `.patch`): upstream fork-parity fixes found by G21-B.

CPU: patch applies standalone and stacked (G18-C -> G19-B -> G20-A -> G22-B2) with the core byte-identical and the patched
train_vos compiling / parsing; Fix 1 (Lovasz seed) round trip + legacy; Fix 3 (optimizer internals) in-place restore,
identity, address-table exclusion, legacy, real `torch.optim` + train_vos payload helpers through the drop-in; Fix 2
(`StateSnapshot` / `ddp_static_graph_resume_warmup`) state neutrality and, on a 2-process gloo `DDP(static_graph=True)`,
that 2 warm-up passes move the first real step from the delayed single bucket to the steady-state bucket layout with
params / optimizer bitwise untouched. GPU lifecycle runs are recorded in the bench JSON (`--mode lifecycle`).
"""

from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import subprocess
import sys
import types
import uuid

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g22_upstream_fork_parity as g22

LAB = pathlib.Path(g22.__file__).resolve().parent
REPO = LAB.parents[1]
PATCH = LAB / "g22_upstream_fork_parity.patch"
TMP = pathlib.Path(os.environ.get("G22B2_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g22b2"))
TMP.mkdir(parents=True, exist_ok=True)
PRIOR = ("g18_upstream_inference_mode_cache_fixes.patch", "g19_phase6_hygiene_and_manifest.patch",
         "g20_pre_mem_vis_head.patch")


def _git(*a: str, cwd: pathlib.Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=str(cwd), capture_output=True, text=True, timeout=600)


def _core(text: str) -> str:
    return text[text.index("# ==== G22-CORE-BEGIN ===="):text.index("# ==== G22-CORE-END ====")]


# ------------------------------------------------------------------------------------------------------- patch
_PROBE = r"""
import json, sys, inspect
from second_opt.vos import train_vos as tv, fork_parity as fp
src = inspect.getsource(tv)
p = tv.build_vos_arg_parser()
a = p.parse_args(['--run-name', 'x'])
b = p.parse_args(['--run-name', 'x', '--resume-ddp-warmup-iters', '0'])
print('G22P ' + json.dumps({'warm_default': a.resume_ddp_warmup_iters, 'warm_off': b.resume_ddp_warmup_iters,
      'save_keys': '"optimizer_internals": _optimizer_internal_fork_state(optimizer)' in src
                   and '"criterion": _criterion_fork_state(criterion)' in src,
      'load_calls': '_load_optimizer_internal_fork_state(optimizer, rank_blob.get("optimizer_internals"))' in src
                    and '_load_criterion_fork_state(criterion, rank_blob.get("criterion"))' in src,
      'replay': 'g22_warm_snap.restore()' in src and 'g22_batch_cache[micro_step] = batch' in src,
      'version': fp.FORK_PARITY_VERSION, 'core_file': fp.__file__}))
"""


@pytest.mark.parametrize("stacked", [False, True])
def test_patch_applies_core_identical_compiles_and_wires(stacked: bool) -> None:
    wt = TMP / f"wt_{uuid.uuid4().hex[:8]}"
    assert _git("worktree", "add", "--detach", str(wt), "HEAD").returncode == 0
    try:
        for p in (PRIOR if stacked else ()) + ("g22_upstream_fork_parity.patch",):
            r = _git("apply", "--check", str(LAB / p), cwd=wt)
            assert r.returncode == 0, (p, r.stderr[-800:])
            assert _git("apply", str(LAB / p), cwd=wt).returncode == 0
        touched = [x[3:] for x in _git("status", "--porcelain", cwd=wt).stdout.splitlines()]
        assert touched and all(t.startswith("b300_400m_scratch/src/second_opt/") for t in touched), touched
        fp = wt / "b300_400m_scratch/src/second_opt/vos/fork_parity.py"
        assert _core(fp.read_text()) == _core((LAB / "g22_upstream_fork_parity.py").read_text())   # byte-identical
        tvp = wt / "b300_400m_scratch/src/second_opt/vos/train_vos.py"
        ast.parse(tvp.read_text())
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONPATH": f"{wt}:{wt}/b300_400m_scratch/src"}
        r = subprocess.run([sys.executable, "-c", _PROBE], cwd=str(wt), env=env, capture_output=True, text=True,
                           timeout=900)
        line = next((x for x in r.stdout.splitlines() if x.startswith("G22P ")), None)
        assert line, r.stderr[-2000:]
        pr = json.loads(line[5:])
        assert pr["warm_default"] == 2 and pr["warm_off"] == 0 and pr["save_keys"] and pr["load_calls"], pr
        assert pr["replay"] and pr["version"] == 1 and pr["core_file"].startswith(str(wt)), pr
    finally:
        _git("worktree", "remove", "--force", str(wt))
        _git("worktree", "prune")
    assert "g22" not in _git("worktree", "list").stdout


def test_patch_only_touches_upstream_src_and_is_tagged() -> None:
    txt = PATCH.read_text()
    files = re.findall(r"^diff --git a/(\S+)", txt, re.M)
    assert sorted(files) == ["b300_400m_scratch/src/second_opt/vos/fork_parity.py",
                             "b300_400m_scratch/src/second_opt/vos/train_vos.py"]
    added = [x for x in txt.splitlines() if x.startswith("+") and not x.startswith("+++")]
    assert sum("G22-B2" in x for x in added) >= 6


# ------------------------------------------------------------------------------------------ Fix 1: Lovasz seed
class _Lov(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self._py_lov_seed = seed
        self.register_buffer("_buf_lov_seed", torch.tensor(seed, dtype=torch.int64))
        self.inner = types.SimpleNamespace(_py_lov_seed=seed + 7, _buf_lov_seed=torch.tensor(seed + 7))

    def advance(self) -> None:
        self._py_lov_seed += 1
        self._buf_lov_seed.add_(1)
        self.inner._py_lov_seed += 1
        self.inner._buf_lov_seed.add_(1)


def test_fix1_lovasz_seed_roundtrip_legacy_and_missing() -> None:
    a = _Lov(1337)
    for _ in range(22):
        a.advance()
    st = g22.criterion_fork_state(a)
    assert st["version"] == 1 and set(st["lovasz"]) == {"criterion", "criterion.inner"}
    assert st["lovasz"]["criterion"]["py"] == 1359 and st["lovasz"]["criterion"]["buf"].device.type == "cpu"
    b = _Lov(1337)
    assert g22.load_criterion_fork_state(b, None) == {"legacy": True, "restored": 0, "missing": []}
    assert g22.load_criterion_fork_state(b, {"version": 1}) ["legacy"] and b._py_lov_seed == 1337
    rep = g22.load_criterion_fork_state(b, st)
    assert rep == {"legacy": False, "restored": 2, "missing": []}
    assert b._py_lov_seed == 1359 and int(b._buf_lov_seed) == 1359 and b.inner._py_lov_seed == 1366
    st2 = {"version": 1, "lovasz": {**st["lovasz"], "criterion.gone": st["lovasz"]["criterion"]}}
    assert g22.load_criterion_fork_state(_Lov(1), st2)["missing"] == ["criterion.gone"]
    assert g22.criterion_fork_state(nn.Linear(2, 2)) is None


# ---------------------------------------------------------------------------------- Fix 3: optimizer internals
def _fake_opt(seed: int) -> tuple[nn.Module, types.SimpleNamespace]:
    torch.manual_seed(seed)
    m = nn.Linear(4, 3)
    leaf = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    plan = types.SimpleNamespace(V_buf=torch.zeros(5), N_buf=torch.ones(2, 2), rng_seed_cpu=torch.zeros(1, dtype=torch.int64),
                                 p_ptrs_dev=torch.arange(3), g_ptr_ring=torch.arange(4), scalar_ring=torch.zeros(3),
                                 int_ring=torch.arange(6), idx_off=torch.arange(2))
    leaf._group_plans = {0: plan}
    leaf._refresh_reject_counts = {}
    parent = types.SimpleNamespace(matrix_opt=leaf, aux=[torch.full((2,), 3.0)])
    return m, parent


def test_fix3_internal_tensors_exclude_state_params_and_address_tables() -> None:
    m, opt = _fake_opt(0)
    m(torch.randn(2, 4)).sum().backward()
    opt.matrix_opt.step()                                                   # creates SGD momentum state[p]
    names = set(g22.optimizer_internal_tensors(opt))
    assert names == {"opt.matrix_opt._group_plans/0.V_buf", "opt.matrix_opt._group_plans/0.N_buf",
                     "opt.matrix_opt._group_plans/0.rng_seed_cpu", "opt.matrix_opt._group_plans/0.scalar_ring",
                     "opt.aux/0"}, names
    # momentum buffers (state[p]), params, ptr / ring / off integer tables are never part of the payload


def test_fix3_lazy_scratch_allowlist_is_explicit() -> None:
    lazy = ["opt.aux_opt.sub_optimizers/1._aux_conv_sharding._sync_plans/(torch.float32, device(type='cuda', index=0)).recv_buf",
            "opt.aux_opt.gmoe_expert_sharding._bf16_sync_plan.send_buf", "opt.aux_opt.sub_optimizers/0._fast_plan.caut_cnt_buf",
            "opt.aux_opt.sub_optimizers/1._group_plans/0._sb_scalar_ring.cpu_ring",
            "opt.aux_opt.sub_optimizers/0._fast_plan.plain_scalars_ring._cpu_ring",
            "opt.matrix_opt.sub_optimizers/1._group_plans/0.canonical_buckets/0._wave2_aol_d_buf",
            "opt.matrix_opt.sub_optimizers/1._group_plans/0.canonical_buckets/0.slices/1._norms_buf",
            "opt.matrix_opt.sub_optimizers/1._group_plans/0.canonical_buckets/0.slices/1._v_mean_buf",
            "opt.matrix_opt.sub_optimizers/0._group_plans/0.matrix_buckets/0.left_bucket.stag_bg_S_buf",
            "opt.matrix_opt.sub_optimizers/0._grad_scalers/0._sizes_dev"]
    real = ["opt.matrix_opt.sub_optimizers/0._group_plans/0.matrix_buckets/0.left_bucket.V_buf",
            "opt.matrix_opt.sub_optimizers/0._group_plans/0.matrix_buckets/0.N_buf",
            "opt.aux_opt.sub_optimizers/1._group_plans/0.super_buckets/0.M_flat", "opt.matrix_opt.new_state_field"]
    assert all(g22.is_lazy_scratch_path(p) for p in lazy) and not any(g22.is_lazy_scratch_path(p) for p in real)
    _m, a = _fake_opt(0)
    st = g22.optimizer_internal_fork_state(a)
    st["tensors"]["opt.matrix_opt._group_plans/0.stag_bg_S_buf"] = torch.zeros(1)
    st["tensors"]["opt.matrix_opt._group_plans/0.brand_new_state"] = torch.zeros(1)
    _m2, b = _fake_opt(1)
    rep = g22.load_optimizer_internal_fork_state(b, st)
    assert rep["n_missing"] == 2 and rep["n_missing_lazy_scratch"] == 1
    assert rep["missing_unexpected"] == ["opt.matrix_opt._group_plans/0.brand_new_state"]


def test_g22_gate_logic() -> None:
    ok = {"legacy": False, "n_restored": 5, "missing_unexpected": [], "shape_mismatch": []}
    cr = {"legacy": False, "restored": 1}
    r = {"rank": 0, "gate": {"pass": True}, "fork": {"load": {"opt_internals": ok, "criterion": cr},
                                                     "replay": {"load": {"opt_internals": ok, "criterion": cr}},
                                                     "ddp_warmup": {"state_neutral": {"n_mismatch": 0, "n_compared": 9},
                                                                    "hook_buckets_per_iter": [1, 1]}}}
    assert g22.g22_gate({"ranks": [r]})["pass"]
    import copy
    for mut in (lambda x: x["fork"]["load"]["opt_internals"].update(missing_unexpected=["opt.x"]),
                lambda x: x["fork"]["replay"]["load"]["criterion"].update(legacy=True),
                lambda x: x["fork"]["ddp_warmup"]["state_neutral"].update(n_mismatch=1),
                lambda x: x["fork"]["ddp_warmup"].update(hook_buckets_per_iter=[1, 42]),
                lambda x: x["gate"].update(**{"pass": False})):
        rr = copy.deepcopy(r)
        mut(rr)
        assert not g22.g22_gate({"ranks": [rr]})["pass"]


def test_fix3_address_value_guard_skips_unnamed_pointer_tables() -> None:
    _m, a = _fake_opt(0)
    plan = a.matrix_opt._group_plans[0]
    plan.handles_dev = torch.tensor([2 ** 47 + 4096, 2 ** 47 + 8192], dtype=torch.int64)   # address-valued, no marker
    plan.seed_i64 = torch.tensor([1337, 2 ** 31 - 1], dtype=torch.int64)                   # counters / seeds: kept
    plan.raw_u64 = torch.zeros(2, dtype=torch.uint64)
    names = set(g22.optimizer_internal_tensors(a))
    assert "opt.matrix_opt._group_plans/0.seed_i64" in names
    assert "opt.matrix_opt._group_plans/0.handles_dev" not in names and "opt.matrix_opt._group_plans/0.raw_u64" not in names


def test_fix2_snapshot_restores_s15_globals_and_resets_rings_created_during_passes() -> None:
    from second_opt.vos import attention_3d as a3d

    class Att(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2)

    root = nn.Sequential(Att(), Att())
    ring0 = torch.arange(8, dtype=torch.int32).reshape(2, 4)
    root[0].register_buffer("_s15_fp8_sdpa_amax_ring", ring0.clone(), persistent=False)
    k0 = a3d._s15_ring_key(root[0]._s15_fp8_sdpa_amax_ring)
    a3d._S15_RING_SEEDED_MASK[k0] = 5
    ds0 = a3d._s15_get_ds_ring(root[0]._s15_fp8_sdpa_amax_ring)
    ds0.fill_(3)
    ds_saved = ds0.clone()
    try:
        snap = g22.StateSnapshot([root])
        root[0]._s15_fp8_sdpa_amax_ring.add_(100)                        # the passes advance ring, mask, dS
        a3d._S15_RING_SEEDED_MASK[k0] = 7
        ds0.add_(9)
        root[1].register_buffer("_s15_fp8_sdpa_amax_ring", torch.full((2, 4), 9, dtype=torch.int32),
                                persistent=False)                       # a ring first created during the passes
        k1 = a3d._s15_ring_key(root[1]._s15_fp8_sdpa_amax_ring)
        a3d._S15_RING_SEEDED_MASK[k1] = 1
        a3d._s15_get_ds_ring(root[1]._s15_fp8_sdpa_amax_ring).fill_(4)
        snap.restore()
        assert torch.equal(root[0]._s15_fp8_sdpa_amax_ring, ring0) and a3d._S15_RING_SEEDED_MASK[k0] == 5
        assert torch.equal(a3d._S15_DS_RINGS[k0], ds_saved)
        assert int(root[1]._s15_fp8_sdpa_amax_ring.count_nonzero()) == 0 and k1 not in a3d._S15_RING_SEEDED_MASK
        assert int(a3d._S15_DS_RINGS[k1].count_nonzero()) == 0
    finally:
        for m in root:
            r = getattr(m, "_s15_fp8_sdpa_amax_ring", None)
            if isinstance(r, torch.Tensor):
                a3d._S15_RING_SEEDED_MASK.pop(a3d._s15_ring_key(r), None)
                a3d._S15_DS_RINGS.pop(a3d._s15_ring_key(r), None)


def test_fix3_inplace_restore_identity_legacy_shape_mismatch() -> None:
    _m, a = _fake_opt(0)
    pa = a.matrix_opt._group_plans[0]
    pa.V_buf.copy_(torch.arange(5.0))
    pa.N_buf.fill_(7.0)
    a.aux[0].fill_(-1.0)
    st = g22.optimizer_internal_fork_state(a)
    assert st["version"] == 1 and all(v.device.type == "cpu" for v in st["tensors"].values())
    _m2, b = _fake_opt(1)
    pb = b.matrix_opt._group_plans[0]
    ids = {k: id(v) for k, v in g22.optimizer_internal_tensors(b).items()}
    leg = g22.load_optimizer_internal_fork_state(b, None)
    assert leg["legacy"] and leg["n_restored"] == 0 and torch.equal(pb.V_buf, torch.zeros(5))
    rep = g22.load_optimizer_internal_fork_state(b, st)
    assert not rep["legacy"] and rep["n_saved"] == 5 and sorted(rep["restored"]) == sorted(
        ["opt.matrix_opt._group_plans/0.V_buf", "opt.matrix_opt._group_plans/0.N_buf", "opt.aux/0"])
    assert torch.equal(pb.V_buf, torch.arange(5.0)) and torch.equal(pb.N_buf, torch.full((2, 2), 7.0))
    assert {k: id(v) for k, v in g22.optimizer_internal_tensors(b).items()} == ids          # identity kept (in place)
    assert g22.load_optimizer_internal_fork_state(b, st)["n_restored"] == 0                  # idempotent
    bad = {"version": 1, "tensors": {"opt.matrix_opt._group_plans/0.V_buf": torch.zeros(6),
                                     "opt.matrix_opt.nowhere/x": torch.zeros(1)}}
    r2 = g22.load_optimizer_internal_fork_state(b, bad)
    assert r2["shape_mismatch"] == ["opt.matrix_opt._group_plans/0.V_buf"] and r2["missing"] == ["opt.matrix_opt.nowhere/x"]
    assert g22._resolve_container(b, "opt.matrix_opt._refresh_reject_counts") is b.matrix_opt._refresh_reject_counts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="per-device dict entry recreation needs a CUDA device")
def test_fix3_recreates_lazily_created_per_device_dict_entries() -> None:
    _m, a = _fake_opt(0)
    a.matrix_opt._refresh_reject_counts[torch.device("cuda:0")] = torch.tensor([3], device="cuda:0")
    st = g22.optimizer_internal_fork_state(a)
    _m2, b = _fake_opt(0)
    rep = g22.load_optimizer_internal_fork_state(b, st)
    assert rep["created"] == ["opt.matrix_opt._refresh_reject_counts/cuda:0"]
    assert int(b.matrix_opt._refresh_reject_counts[torch.device("cuda:0")]) == 3


def test_dropin_wraps_train_vos_payload_helpers_legacy_compatible() -> None:
    from second_opt.vos import train_vos as tv

    o0, o1 = tv._optimizer_fork_state, tv._load_optimizer_fork_state
    m, a = _fake_opt(0)
    crit = _Lov(1337)
    crit.advance()
    leaf = a.matrix_opt
    m(torch.randn(2, 4)).sum().backward()
    leaf.step()
    a.matrix_opt._group_plans[0].V_buf.fill_(2.5)
    h = g22.install_g22_fork_parity(criterion=crit)
    try:
        assert g22.g22_installed() and tv._optimizer_fork_state is not o0
        payload = tv._optimizer_fork_state(leaf)
        assert g22.KEY_INTERNALS in payload and g22.KEY_CRITERION in payload
        assert payload[g22.KEY_CRITERION]["lovasz"]["criterion"]["py"] == 1338
        m2, b = _fake_opt(1)
        crit2 = _Lov(1337)
        with pytest.raises(RuntimeError, match="another criterion"):          # one criterion per live install
            g22.install_g22_fork_parity(criterion=crit2)
        h_same = g22.install_g22_fork_parity()                              # refcount, same criterion
        h_same.uninstall()
        assert g22.g22_installed()
        h.uninstall()                                                       # trainer A torn down ...
        assert not g22.g22_installed() and tv._optimizer_fork_state is o0
        h = h2 = g22.install_g22_fork_parity(criterion=crit2)               # ... resumed trainer B installs
        tv._load_optimizer_fork_state(b.matrix_opt, payload)
        rep = g22._STATE["last_load"]
        assert rep["criterion"]["restored"] == 2 and crit2._py_lov_seed == 1338 and crit2.inner._py_lov_seed == 1345
        assert rep["optimizer_internals"]["n_restored"] >= 1
        assert torch.equal(b.matrix_opt._group_plans[0].V_buf, torch.full((5,), 2.5))
        # legacy payload (upstream format, no G22 keys) still loads; G22 parts report legacy
        legacy = {k: v for k, v in payload.items() if not k.startswith("__g22_")}
        tv._load_optimizer_fork_state(b.matrix_opt, legacy)
        assert g22._STATE["last_load"]["optimizer_internals"]["legacy"] and g22._STATE["last_load"]["criterion"]["legacy"]
    finally:
        h.uninstall()
    assert not g22.g22_installed() and tv._optimizer_fork_state is o0 and tv._load_optimizer_fork_state is o1


# ------------------------------------------------------------------------------------- Fix 2: warm-up helpers
class _Stateful(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.register_buffer("ring", torch.zeros(4))
        self.hist = torch.zeros(2)                                          # plain tensor attribute (not a buffer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.ring.add_(1.0)
        self.hist.add_(2.0)
        return self.lin(x * torch.rand(1))                                  # consumes the default RNG


class _Hook:
    def __init__(self) -> None:
        self.resets, self._dirty_gpu_accum, self.buckets_accumulated = 0, True, 5

    def reset_step(self) -> None:
        self.resets += 1


def test_fix2_snapshot_and_warmup_are_state_neutral() -> None:
    torch.manual_seed(3)
    m, crit = _Stateful(), _Lov(10)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    gen = torch.Generator().manual_seed(9)
    slots = types.SimpleNamespace(_bucket_sq_buf=torch.ones(4, 2))
    ring0, hist0, rng0, gen0 = m.ring.clone(), m.hist.clone(), torch.get_rng_state(), gen.get_state()
    w0 = [p.detach().clone() for p in m.parameters()]
    hook = _Hook()

    def fwd_bwd() -> None:
        m(torch.randn(2, 3, generator=gen)).sum().backward()
        crit.advance()

    rep = g22.ddp_static_graph_resume_warmup(fwd_bwd, modules=[m], optimizer=opt, criterion=crit, zclip=slots,
                                             hook_state=hook, generators=[gen], iters=2)
    assert rep == {"iters": 2, "hook_buckets_per_iter": [5, 5]}
    assert torch.equal(m.ring, ring0) and torch.equal(m.hist, hist0)
    assert torch.equal(torch.get_rng_state(), rng0) and torch.equal(gen.get_state(), gen0)
    assert crit._py_lov_seed == 10 and int(crit._buf_lov_seed) == 10      # host counter + device mirror restored
    assert all(p.grad is None for p in m.parameters()) and all(torch.equal(p, q) for p, q in zip(m.parameters(), w0))
    assert int(slots._bucket_sq_buf.count_nonzero()) == 0 and hook.resets == 4 and hook._dirty_gpu_accum is False


_DDP = r"""
import json, os, sys, torch, torch.nn as nn, torch.distributed as dist
rank, world, initf, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
from gb300_speedup_lab.walnut_h4k4_lab import g22_upstream_fork_parity as g22
dist.init_process_group('gloo', init_method='file://' + initf, rank=rank, world_size=world)
torch.manual_seed(0)
m = nn.Sequential(*[nn.Linear(64, 64) for _ in range(6)])
ddp = nn.parallel.DistributedDataParallel(m, static_graph=True, bucket_cap_mb=0.02)
counts = []
class St: pass
st = St(); st.n = 0
def hook(state, bucket):
    state.n += 1
    fut = dist.all_reduce(bucket.buffer(), async_op=True).get_future()
    return fut.then(lambda f: f.value()[0] / world)
ddp.register_comm_hook(st, hook)
opt = torch.optim.SGD(ddp.parameters(), lr=0.1, momentum=0.9)
g = torch.Generator().manual_seed(100 + rank)
X = [torch.randn(8, 64, generator=g) for _ in range(5)]
def step(x):
    st.n = 0
    opt.zero_grad(set_to_none=True)
    ddp(x).square().mean().backward()
    n = st.n
    opt.step()
    return n
if mode == 'warm':
    w0 = [p.detach().clone() for p in m.parameters()]
    def fwd_bwd():
        st.n = 0
        ddp(X[0]).square().mean().backward()
        counts.append(st.n)
    hs = type('H', (), {'reset_step': lambda self: None})()
    rep = g22.ddp_static_graph_resume_warmup(fwd_bwd, modules=[m], optimizer=opt, hook_state=hs, iters=2)
    untouched = all(torch.equal(p, q) for p, q in zip(m.parameters(), w0)) and not opt.state
    first = [step(x) for x in X[:3]]
else:
    untouched, first = True, [step(x) for x in X[:5]]
print('G22D ' + json.dumps({'warm_buckets': counts, 'steps_buckets': first, 'untouched': untouched}) if rank == 0 else '',
      flush=True)
dist.destroy_process_group()
"""


def _ddp(mode: str) -> dict:
    initf = TMP / f"ddp_{uuid.uuid4().hex}"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    procs = [subprocess.Popen([sys.executable, "-c", _DDP, str(r), "2", str(initf), mode], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env) for r in range(2)]
    outs = [p.communicate(timeout=600) for p in procs]
    initf.unlink(missing_ok=True)
    line = next((x for x in outs[0][0].splitlines() if x.startswith("G22D ")), None)
    assert line is not None, outs[0][1][-3000:] + outs[1][1][-2000:]
    return json.loads(line[5:])


def test_fix2_gloo_static_graph_two_delayed_iterations_and_warmup_moves_first_step_to_steady_buckets() -> None:
    cold = _ddp("cold")
    steady = cold["steps_buckets"][-1]
    assert cold["steps_buckets"][:2] == [1, 1] and steady > 1 and cold["steps_buckets"][2:] == [steady] * 3, cold
    warm = _ddp("warm")
    assert warm["warm_buckets"] == [1, 1] and warm["untouched"], warm               # warm-up = the 2 delayed passes
    assert warm["steps_buckets"] == [steady] * 3, warm                             # first real step: steady layout


# ------------------------------------------------------------------------------------------------------ hygiene
def test_core_is_self_contained_and_no_proprietary_or_root_paths() -> None:
    src = (LAB / "g22_upstream_fork_parity.py").read_text()
    core = _core(src)
    tree = ast.parse(core.replace("# ==== G22-CORE-BEGIN ====", ""))
    mods = {(n.module or "") for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
        {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(x.startswith("gb300_speedup_lab") for x in mods), mods        # upstream module: no lab imports
    for f in (LAB / "g22_upstream_fork_parity.py", pathlib.Path(__file__)):
        t = f.read_text()
        for node in ast.walk(ast.parse(t)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(n.split(".")[0] in ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack") for n in names)
        for mm in re.finditer(r"[\"'](/(?:tmp|var/tmp)[^\"']*)[\"']", t):
            assert mm.group(1) == "/tmp/gb300_gpu1.lock", (f.name, mm.group(1))
    assert g22.OUT_JSON.startswith("/home/")
