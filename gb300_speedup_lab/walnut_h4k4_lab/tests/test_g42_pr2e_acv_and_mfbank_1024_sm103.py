"""G42 contracts, isolated SM103 checks and PR-2E benchmark invariants."""
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn

from gb300_speedup_lab.walnut_h4k4_lab import g42_pr2e_acv_and_mfbank_1024_sm103 as g

ck = g.ck
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 required",
)


@pytest.fixture(autouse=True)
def cleanup():
    torch.manual_seed(42)
    try:
        yield
    finally:
        g.uninstall_g42()


def inputs():
    x = torch.randn(g._SHAPE, device="cuda")
    phi = nn.functional.normalize(x, dim=-1).bfloat16().requires_grad_()
    mem = torch.rand(g._PAIR, device="cuda")
    t = torch.arange(16, dtype=torch.int32, device="cuda").expand(2, -1)
    prev = (t - 1).clamp_min(0)
    best = (torch.rand(2, 16, device="cuda") * t).int()
    weights = torch.rand(2, 16, device="cuda")
    sc = torch.tensor([12.25], device="cuda", requires_grad=True)
    zd = torch.tensor([-0.7], device="cuda", requires_grad=True)
    return phi, mem, prev, best, weights, 1 - weights, sc, zd, 0.05


def backward_args(x, y, grads):
    return (*x[:4], x[6], *y[:3], *y[5:], *grads)


def exact(got, ref):
    for a, b in zip(got, ref, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.isfinite(a).all()
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@gpu
def test_opcheck():
    x = inputs()
    g.install_g42()
    fwd = ck._mf_bank_flash_q2_fwd_v1_op
    bwd = ck._mf_bank_flash_q2_bwd_v1_op
    assert set(torch.library.opcheck(fwd, x).values()) == {"SUCCESS"}
    assert g.g42_status()["hits"] > 0
    y = fwd(*x)
    args = backward_args(x, y, [torch.randn_like(t) for t in y[:6]])
    assert set(torch.library.opcheck(bwd, tuple(a.detach() for a in args)).values()) == {"SUCCESS"}


@gpu
@pytest.mark.parametrize("case", ["normal", "shared", "no_fg", "no_bg", "partial"])
def test_exact_autograd(case):
    x = inputs()
    if case == "shared":
        x[2].zero_()
        x[3].zero_()
    if case in ("no_fg", "no_bg"):
        x[1].fill_(float(case == "no_bg"))
    fwd = ck._mf_bank_flash_q2_fwd_v1_op
    params = x[0], x[6], x[7]
    ref = fwd(*x)
    d = [torch.randn_like(a) for a in ref[:6]]
    d[2] = nn.functional.pad(d[2], (0, 6))[..., :128]
    assert d[2].stride(-2) == 134
    selection = slice(2, 3) if case == "partial" else slice(6)
    grad = torch.autograd.grad(ref[selection], params, d[selection])
    g.install_g42()
    for _ in range(2):
        got = fwd(*x)
        exact(got, ref)
        exact(torch.autograd.grad(got[selection], params, d[selection]), grad)
    assert g.g42_status()["hits"] == 2


@gpu
def test_inductor_fullgraph_ddp(tmp_path):
    class Bank(nn.Module):
        def __init__(self, x):
            super().__init__()
            self.phi, self.sc, self.zd = (nn.Parameter(x[i]) for i in (0, 6, 7))

        def forward(self, mem, prev, best, wp, wb):
            return torch.ops.second_opt.mf_bank_flash_q2_fwd_v1.default(
                self.phi, mem, prev, best, wp, wb, self.sc, self.zd, 0.05
            )

    x = inputs()
    layer = Bank(x)
    args = x[1:6]
    ref = layer(*args)
    grads = [torch.randn_like(a) for a in ref[:6]]
    expected = torch.autograd.grad(ref[:6], tuple(layer.parameters()), grads)
    g.install_g42(layer)
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "g42").as_uri(), rank=0, world_size=1,
    )
    try:
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)
        ddp = nn.parallel.DistributedDataParallel(compiled, device_ids=[0], static_graph=True)
        for _ in range(3):
            ddp.zero_grad(set_to_none=True)
            y = ddp(*args)
            torch.autograd.backward(y[:6], grads)
            exact(y, ref)
            exact([p.grad for p in layer.parameters()], expected)
        assert g.g42_status()["hits"] >= 3
    finally:
        dist.destroy_process_group()


@gpu
def test_offset_and_shape_fallback():
    x = inputs()
    y = ck._mf_bank_flash_q2_fwd_v1_op(*x)
    args = list(backward_args(x, y, [torch.randn_like(t) for t in y[:6]]))
    assert g._eligible(args)
    before = ck._mf_bank_q2_bwd_impl
    g.install_g42()
    for i in range(len(args)):
        assert not g._eligible([*args[:i], args[i].double(), *args[i+1:]])
        assert not g._eligible([*args[:i], args[i][:0], *args[i+1:]])
    args[4] = nn.functional.pad(args[4], (1, 0))[1:]
    assert not g._eligible(args)
    exact(ck._mf_bank_q2_bwd_impl(*args), before(*args))
    assert g.g42_status()["hits"] == 0


def test_lifecycle_and_acv_owner():
    acv = ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl
    mf = ck._mf_bank_q2_fwd_impl, ck._mf_bank_q2_bwd_impl
    with pytest.raises(TypeError):
        g.install_g42(object())
    installed = g.install_g42()
    assert g.install_g42() == installed
    assert installed["active"] == hasattr(ck, "_mf_bank_q2_bwd_drow_kernel")
    assert (ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl) == acv
    assert ck._mf_bank_q2_fwd_impl is mf[0]
    assert not g.uninstall_g42()["installed"]
    assert not g.uninstall_g42()["active"]
    assert ck._mf_bank_q2_bwd_impl is mf[1]


def test_buried_dispatch(monkeypatch):
    if not hasattr(ck, "_mf_bank_q2_bwd_drow_kernel"):
        pytest.skip("no upstream Q2 replay")
    original = ck._mf_bank_q2_bwd_impl
    monkeypatch.setattr(ck, g._SLOT, original)
    g.install_g42()
    saved = ck._mf_bank_q2_bwd_impl
    foreign = lambda *a: saved(*a)
    monkeypatch.setattr(ck, g._SLOT, foreign)
    assert not g.g42_status()["active"]
    with pytest.raises(RuntimeError, match="changed"):
        g.install_g42()
    g.uninstall_g42()
    assert ck._mf_bank_q2_bwd_impl is foreign
    with pytest.raises(RuntimeError, match="unexpected"):
        g.install_g42()
    monkeypatch.setattr(ck, g._SLOT, original)
    assert g.install_g42()["active"]
    monkeypatch.setattr(g, "_eligible", lambda _: pytest.fail("stale dispatch"))
    with pytest.raises(TypeError):
        saved()


def test_cpu_and_fake_fallback():
    assert not g._eligible(())
    assert not g._eligible([None] * 18)
    assert not g._eligible([torch.empty(0)] * 18)
    assert not g._eligible([torch.empty(s, dtype=d, device="meta") for s, d in g._LAYOUT])
    if hasattr(ck, "_mf_bank_flash_q2_bwd_v1_op"):
        g.install_g42()
        args = tuple(torch.empty(s, dtype=d, device="meta") for s, d in g._LAYOUT)
        a, b, c = ck._mf_bank_flash_q2_bwd_v1_op(*args)
        assert a.shape == g._SHAPE and a.dtype == torch.bfloat16
        assert b.shape == c.shape == (1,) and b.dtype == c.dtype == torch.float32
        assert not g.g42_status()["hits"]


def test_acv_budget():
    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv

    score_bytes = 2 * 16 * 4096 * 4096 * 4
    assert acv.MAX_SM103_TRANSIENT_BYTES == 2**30
    assert score_bytes == 2 * acv.MAX_SM103_TRANSIENT_BYTES
    assert 2 * score_bytes == 4 * acv.MAX_SM103_TRANSIENT_BYTES


@pytest.mark.parametrize("op", ["atom.global.add.f32", "red.global.add.u32",
                                "div.u64", "rem.s64", "@!%p2 bar.sync"])
def test_ptx_rejection(op):
    with pytest.raises(RuntimeError, match="unsafe PTX"):
        g._audit_ptx(".target sm_103a\n" + op, "probe")


def test_offline_ptx():
    if not hasattr(ck, "_mf_bank_q2_bwd_drow_kernel"):
        pytest.skip("no upstream Q2 replay")
    rows = g.audit_sm103a()
    assert len(rows) == 4
    for r in rows:
        assert r["spill_bytes_by_mode"] == {"O3": 0, "RA2": 0, "RUL2": 0}
        assert r["stack"] == r["atomics"] == r["div64"] == r["pred_barriers"] == 0
        assert min(r["registers_by_mode"].values()) > 0
    assert [(r["num_warps"], r["num_stages"]) for r in rows[:2]] == [(2, 3), (4, 2)]
    assert all(r["BLOCK_Q"] == r["BLOCK_K"] == 32 for r in rows[:2])


pr2e = pytest.mark.skipif(
    Path(ck.__file__).resolve().parents[2] != g._SRC, reason="pinned PR-2E only"
)


@pr2e
def test_verified_sources():
    hashes = g._verify()
    assert hashes["module"] == hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()
    assert hashes["tests"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert g._VERSION == "v1" and g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns


@pr2e
def test_owns_only_new_layers():
    g35, g37, g36 = g._providers()
    with g.ExitStack() as parent:
        g._stack(parent, None, False)
        with g.ExitStack() as child:
            g._stack(child, None, True)
            assert g.g42_status()["active"]
        assert not g.g42_status()["installed"]
        assert g37.g37_status()["active"] and g36.g36_status()["active"]
    assert not g35.g35_status()["installed"]


@pr2e
def test_stack_rollback(monkeypatch):
    g35, g37, g36 = g._providers()
    monkeypatch.setattr(g, "install_g42", lambda _: {"active": False})
    with pytest.raises(RuntimeError, match="inactive provider"), g.ExitStack() as stack:
        g._stack(stack, None, True)
    assert not any(s()["installed"] for s in (g35.g35_status, g37.g37_status, g36.g36_status))


@pr2e
@pytest.mark.parametrize("error", ["seed", "nan", "trace", "delta", "hits", "samples", "wave"])
def test_loss_gate(error):
    g35, g37, g36 = g._providers()
    arm = g._ARMS[0]
    base = dict(
        seed=322, mode="pos_bank", parameters=10, graft_tensors=3, chunk_carry_len=3,
        preset="model", optimizer="opt", fast_stack=["a"], model_ref_img_size=512,
        writer_aux_weight=0.1, median_ms_per_step=2.0, peak_alloc_GiB=1.0, step_ms=[2.] * 6,
        warmup_and_measured_losses=[0.9] * 12, hits=0, upstream_acv_installed=True,
        waves=[g35._WAVE, g37._WAVE, g36._WAVE],
    )
    fast = dict(base, waves=base["waves"] + [g._WAVE], hits=24)
    assert g._compare(arm, base, fast, 6, 6)["max_abs_loss_delta"] == 0
    losses = "warmup_and_measured_losses"
    fast.update({
        "seed": dict(seed=323), "nan": {losses: [float("nan")] * 12},
        "trace": {losses: [0.9] * 11}, "delta": {losses: [0.90011] + [0.9] * 11},
        "hits": dict(hits=0), "samples": dict(step_ms=[1.] * 6), "wave": dict(waves=[]),
    }[error])
    with pytest.raises(RuntimeError):
        g._compare(arm, base, fast, 6, 6)


@pr2e
def test_saved_results_if_present():
    if g._OUTPUT.exists():
        data = json.loads(g._OUTPUT.read_text())
        assert data["files_sha256"] == g.files_sha256()
        assert g._TESTS.stat().st_mtime_ns < g._OUTPUT.stat().st_mtime_ns
        assert (data["warmup"], data["iters"], data["version"], data["stale_sections"]) == (6, 6, "v1", [])
        assert data["max_abs_loss_delta"] <= 1e-4
        for arm in g._ARMS:
            pair = data["arms"][arm]
            assert pair == g._compare(arm, pair["baseline"], pair["g42"], 6, 6)
