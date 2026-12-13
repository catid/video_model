"""G45 launch ABI, provider ownership, PTX, isolated ACV and training gates."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from gb300_speedup_lab.walnut_h4k4_lab import g45_pr2e_acv_1024_nospill_sm103 as g

ck = g.ck
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
pr2e = pytest.mark.skipif(
    Path(ck.__file__).resolve().parents[2] != g._SRC, reason="requires pinned PR-2E",
)


@pytest.fixture(autouse=True)
def cleanup():
    torch.manual_seed(45)
    try:
        yield
    finally:
        g.uninstall_g45()


def _op():
    return ck._anchor_cv_q2_fwd_v1_op


@gpu
def test_opcheck():
    g.install_g45()
    x = g._inputs()
    assert set(torch.library.opcheck(_op(), x).values()) == {"SUCCESS"}
    y = _op()(*x)
    args = g._backward_args(x, y, [torch.randn_like(a) for a in y[:8]])
    inputs = tuple(a.detach() if isinstance(a, torch.Tensor) else a for a in args)
    check = torch.library.opcheck(ck._anchor_cv_q2_bwd_v1_op, inputs)
    assert set(check.values()) == {"SUCCESS"}
    assert min(g.g45_status()["kernel_hits"].values()) > 0


@gpu
@pytest.mark.parametrize("case", ["normal", "ties", "no_fg", "no_bg", "partial", "mixed"])
def test_exact_autograd(case):
    x = list(g._inputs())
    if case == "ties":
        x[1] = torch.zeros_like(x[1], requires_grad=True)
    if case in ("no_fg", "no_bg", "mixed"):
        x[3].fill_(int(case == "no_bg"))
        if case == "mixed":
            x[3][1].fill_(1)
        x[4], x[5] = x[3].amax(1), 1 - x[3].amin(1)
    params = x[0], x[1], x[7], x[8]
    y = _op()(*x)
    dy = [torch.randn_like(a) for a in y[:8]]
    dy[1] = nn.functional.pad(dy[1], (0, 11))[..., :192]
    assert dy[1].stride(-2) == 203
    chosen = slice(1, 2) if case == "partial" else slice(8)
    expected = torch.autograd.grad(y[chosen], params, dy[chosen])
    g.install_g45()
    for _ in range(2):
        z = _op()(*x)
        g._exact(z, y)
        g._exact(torch.autograd.grad(z[chosen], params, dy[chosen]), expected)
    assert g.g45_status()["kernel_hits"] == dict.fromkeys(g._FAST, 2)


@gpu
def test_inductor_fullgraph_ddp(tmp_path):
    class ACV(nn.Module):
        def __init__(self, args):
            super().__init__()
            self.q, self.k, self.dust, self.scale = (
                nn.Parameter(args[i].contiguous()) for i in (0, 1, 7, 8)
            )

        def forward(self, m, fg, hf, hb, coords):
            return torch.ops.second_opt.anchor_cv_q2_fwd_v1.default(
                self.q, self.k, m, fg, hf, hb, coords, self.dust, self.scale,
                True, True, True, True,
            )

    x = g._inputs()
    model = ACV(x)
    args = x[2:7]
    y = model(*args)
    dy = [torch.randn_like(a) for a in y[:8]]
    expected = torch.autograd.grad(y[:8], tuple(model.parameters()), dy)
    g.install_g45(model)
    dist.init_process_group("gloo", init_method=(tmp_path / "g45").as_uri(), rank=0, world_size=1)
    try:
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        ddp = nn.parallel.DistributedDataParallel(compiled, device_ids=[0], static_graph=True)
        for _ in range(3):
            ddp.zero_grad(set_to_none=True)
            z = ddp(*args)
            torch.autograd.backward(z[:8], dy)
            g._exact(z, y)
            g._exact([p.grad for p in model.parameters()], expected)
        assert min(g.g45_status()["kernel_hits"].values()) >= 3
    finally:
        dist.destroy_process_group()


@gpu
def test_launch_boundaries(monkeypatch):
    for key in g._FAST:
        inputs = tuple(torch.empty(shape, device="cuda", dtype=dtype) for shape, dtype in g._LAYOUTS[key])
        args = (*inputs, *g._DIMS)
        assert g._eligible(key, args)
        with monkeypatch.context() as mp:
            mp.setattr(g.triton.knobs.language, "default_fp_fusion", False)
            assert not g._eligible(key, args)
        for i, t in enumerate(inputs):
            bad = torch.empty(t.numel() + 1, device="cuda", dtype=t.dtype)[1:].view_as(t)
            assert not g._eligible(key, (*args[:i], bad, *args[i+1:]))
            assert not g._eligible(key, (*args[:i], t[:0], *args[i+1:]))
            assert not g._eligible(key, (*args[:i], t.double(), *args[i+1:]))
        assert not g._eligible(key, (*args[:-1], 128))
    x = list(g._inputs())
    x[7] = nn.functional.pad(x[7], (1, 0))[1:]
    y = _op()(*x)
    g.install_g45()
    g._exact(_op()(*x), y)
    assert g.g45_status()["hits"] == 0


@gpu
def test_unsupported_cycle():
    x = (*g._inputs()[:11], False, True)
    ref = _op()(*x)
    g.install_g45()
    g._exact(_op()(*x), ref)
    assert not g.g45_status()["hits"]


def test_ownership():
    owners = tuple(getattr(ck, name, None) for name in ("_acv_q2_fwd_impl", "_acv_q2_bwd_impl",
                                                       "_mf_bank_q2_bwd_impl"))
    with pytest.raises(TypeError):
        g.install_g45(object())
    first = g.install_g45()
    assert first == g.install_g45()
    assert first["active"] == all(g._NATIVE[k] is not None for k in g._FAST)
    assert owners == tuple(getattr(ck, name, None) for name in ("_acv_q2_fwd_impl", "_acv_q2_bwd_impl",
                                                              "_mf_bank_q2_bwd_impl"))
    for key in ("lse_col", "dcol_pre"):
        assert getattr(ck, g._SLOTS[key], None) is g._NATIVE[key]
    assert not g.uninstall_g45()["active"]
    assert not g.uninstall_g45()["installed"]
    assert all(getattr(ck, name, None) is g._NATIVE[k] for k, name in g._SLOTS.items())


def test_stale_provider(monkeypatch):
    if not all(g._NATIVE.values()):
        pytest.skip("no Q2 replay")
    slot = g._SLOTS["dq"]
    monkeypatch.setattr(ck, slot, g._NATIVE["dq"])
    g.install_g45()
    saved = getattr(ck, slot)
    foreign = object()
    monkeypatch.setattr(ck, slot, foreign)
    assert not g.g45_status()["active"]
    with pytest.raises(RuntimeError, match="changed"):
        g.install_g45()
    g.uninstall_g45()
    assert getattr(ck, slot) is foreign
    with pytest.raises(RuntimeError, match="unexpected"):
        g.install_g45()
    assert getattr(ck, g._SLOTS["fwd"]) is g._NATIVE["fwd"]
    monkeypatch.setattr(ck, slot, g._NATIVE["dq"])
    g.install_g45()
    monkeypatch.setattr(saved, "original", {(64, 32): lambda: "original"})
    monkeypatch.setattr(g, "_eligible", lambda *_: pytest.fail("stale dispatch"))
    assert saved[64, 32]() == "original"


@pytest.mark.parametrize("key", list(g._FAST))
def test_host_meta(key):
    assert not g._eligible(key, ())
    for dev in ("meta", "cpu"):
        inputs = tuple(torch.empty(s, device=dev, dtype=d) for s, d in g._LAYOUTS[key])
        assert not g._eligible(key, (*inputs, *g._DIMS))


@pytest.mark.parametrize("op", ["atom.global.add.f32", "red.global.add.u32", "div.u64",
                                "rem.s64", "@!%p2 bar.sync", "@%p8 barrier.sync"])
def test_audit_rejects(op):
    with pytest.raises(RuntimeError, match="unsafe PTX"):
        g._audit_ptx(".target sm_103a\n" + op, "probe")


def test_zero_spill():
    rows = g.audit_sm103a()
    assert [r["role"] for r in rows] == ["fwd", "dq", "dk"]
    for row in rows:
        assert row["spill_bytes_by_mode"] == dict(O3=0, RA2=0, RUL2=0)
        assert min(row["registers_by_mode"].values()) > 0
        assert row["stack"] == row["atomics"] == row["div64"] == row["pred_barriers"] == 0
        assert row["mma_sync"] + row["tcgen05_mma"] > 0
        assert row["target"] == "sm_103a"


@pr2e
def test_pinned_sources_and_stack():
    hashes = g._verify()
    assert hashes["tests"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert hashes["module"] == hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()
    g35, g37, g36, g42 = g._providers()
    with g.ExitStack() as parent:
        g._stack(parent, None, False)
        assert not g.g45_status()["installed"]
        with g.ExitStack() as child:
            g._stack(child, None, True)
            assert g.g45_status()["active"]
        assert not g.g45_status()["installed"]
        assert all(s()["active"] for s in (g37.g37_status, g36.g36_status, g42.g42_status))
    assert not g35.g35_status()["installed"]


@pr2e
def test_stack_rollback(monkeypatch):
    g35, g37, g36, g42 = g._providers()
    monkeypatch.setattr(g, "install_g45", lambda _: {"active": False})
    with pytest.raises(RuntimeError, match="inactive provider"), g.ExitStack() as stack:
        g._stack(stack, None, True)
    assert not any(s()["installed"] for s in (g35.g35_status, g37.g37_status, g36.g36_status,
                                             g42.g42_status))


@pr2e
@pytest.mark.parametrize("bad", ["seed", "nan", "loss", "step", "baseline_hits", "extra_hit",
                                 "missing_hit", "by_kernel", "waves", "provider", "g42", "determinism"])
def test_rejects_invalid_pair(bad):
    g35, g37, g36, g42 = g._providers()
    arm = g._ARMS[0]
    count = g._expected_hits(6, 6)
    assert count == 144
    base = dict(deterministic_algorithms=False, seed=322, mode="pos_bank", parameters=10, graft_tensors=3, chunk_carry_len=3,
                preset="model", optimizer="opt", fast_stack=["a"], model_ref_img_size=512,
                writer_aux_weight=0.1, median_ms_per_step=2., peak_alloc_GiB=1., step_ms=[2.] * 6,
                warmup_and_measured_losses=[0.9] * 12, hits=0, upstream_acv_installed=True,
                waves=[g35._WAVE, g37._WAVE, g36._WAVE, g42._WAVE], g42_hits=24,
                kernel_hits=dict.fromkeys(g._FAST, 0))
    fast = dict(base, hits=count, waves=base["waves"] + [g._WAVE], kernel_hits=dict.fromkeys(g._FAST, 48))
    assert g._compare(arm, base, fast, 6, 6)["max_abs_loss_delta"] == 0.
    if bad == "baseline_hits":
        base["hits"] = 1
    else:
        fast.update(dict(
            seed=dict(seed=325), nan=dict(warmup_and_measured_losses=[float("nan")] * 12),
            loss=dict(warmup_and_measured_losses=[0.90011] + [0.9] * 11), step=dict(step_ms=[2.] * 5),
            extra_hit=dict(hits=count + 1), missing_hit=dict(hits=count - 1),
            by_kernel=dict(kernel_hits=dict(fwd=47, dq=49, dk=48)), waves=dict(waves=[]),
            provider=dict(upstream_acv_installed=False), g42=dict(g42_hits=0),
            determinism=dict(deterministic_algorithms=True),
        )[bad])
    with pytest.raises(RuntimeError):
        g._compare(arm, base, fast, 6, 6)


@pr2e
def test_saved_results_if_present():
    if g._OUTPUT.exists():
        data = json.loads(g._OUTPUT.read_text())
        g._validate(data)
        assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns < g._OUTPUT.stat().st_mtime_ns
        assert (data["version"], data["stale_sections"]) == ("v1", [])
        assert data["files_sha256"] == g.files_sha256()
        assert data["pytest_cpu_pr2e_ufv3"] == "140 passed"
        assert data["max_abs_loss_delta"] <= 1e-4
        data["a2_live_parity"]["nonidentical_bytes_by_output"]["dk"][0] = 1
        with pytest.raises(RuntimeError, match="live parity"):
            g._validate(data)


def test_fixed_geometry():
    assert g._DIMS == (2, 32, 16, 4096, 192)
    assert g._SCHEDULE["fwd"] == (64, 64, 4, 1)
    assert g._SCHEDULE["dq"] == (64, 64, 8, 2)
    assert g._SCHEDULE["dk"] == (32, 128, 4, 3)
    assert g._expected_hits(6, 6) == 144


@pr2e
def test_source_root():
    assert (g._SRC.parent / "results_vos/eval_vos_streaming.py").is_file()
    assert Path(ck.__file__).resolve() == g._SRC / "second_opt/vos/corr_kernels.py"
