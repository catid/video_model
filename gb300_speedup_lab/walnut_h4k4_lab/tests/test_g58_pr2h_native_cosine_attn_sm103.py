"""G58 kernel, checkpoint and live PR-2H integration gates."""
import hashlib
import json
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g58_pr2h_native_cosine_attn_sm103 as g

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SRC = g._source()
BANK = SRC / "second_opt/vos/object_bank_v1.py"
PR2H = BANK.is_file() and g._sha(BANK) == g._BANK_SHA
native = pytest.mark.skipif(not PR2H, reason="native PR-2H branch required")
if PR2H:
    from second_opt.vos import object_bank_v1 as bank


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(5801)


@pytest.fixture(scope="module")
def evidence():
    result = dict(parity={}, boundaries={}, opcheck={}, composition={})
    yield result
    if DEV == "cuda" and result["parity"]:
        result["device_ptx"] = g._device_ptx()
        g._check_ptx(result["device_ptx"])
    if path := os.environ.get("G58_GPU_REPORT"):
        assert DEV == "cuda"
        result.update(gpu=g._gpu(), files_sha256=g.files_sha256())
        Path(path).write_text(json.dumps(result, allow_nan=False))


def _sample(m=19, d=32, dtype=torch.float32, length=67):
    q, k, v = [torch.randn(3, n, 4, d, device=DEV, dtype=dtype).transpose(1, 2).requires_grad_()
               for n in (length, m, m)]
    scale = torch.full((4,), math.log(8.), device=DEV, requires_grad=True)
    valid = torch.rand(3, m, device=DEV) > .3
    valid[0] = False
    valid[1] = True
    return q, k, v, scale, valid


def _oracle(q, k, v, log_scale, valid):
    def norm(x):
        if PR2H:
            return bank._safe_l2_norm_fp32(x)
        x = x.float()
        x = torch.where(x.isfinite().all(-1, True), x, 0.)
        ss = x.square().sum(-1, True)
        ok = ss.isfinite() & (ss > 1.e-12)
        return torch.where(ok, x / torch.where(ok, ss, 1.).sqrt(), 0.)

    q, k = norm(q), norm(k)
    v = torch.where(valid[:, None, :, None], v.float(), 0.)
    zero = q.new_zeros(*q.shape[:2], 1, q.size(-1))
    keys = torch.cat((k, zero), 2)
    values = torch.cat((v, zero), 2)
    mask = torch.nn.functional.pad(valid, (0, 1), value=True)
    scale = log_scale.float().clamp(-2., 4.).exp().view(1, -1, 1, 1)
    z = (q @ keys.transpose(-1, -2)) * scale
    y = z.masked_fill(~mask[:, None, None], -1.e4).softmax(-1) @ values
    return torch.where(valid.any(-1)[:, None, None, None], y, 0.)


def _parity(args, dy=None):
    if dy is None:
        dy = torch.randn_like(args[0], dtype=torch.float32)
        dy /= dy.norm()
    def run(fn):
        y = fn(*args)
        return (y.detach(), *torch.autograd.grad(y, args[:4], dy))
    ref, actual = run(_oracle), run(g.native_cosine_attention)
    errors = {}
    for name, x, y in zip(("out", "dq", "dk", "dv", "d_log_scale"), ref, actual, strict=True):
        assert x.dtype == y.dtype
        assert y.isfinite().all()
        if name != "d_log_scale":
            assert not y[0].count_nonzero()
        errors[name] = (x.float() - y.float()).abs().max().item()
    assert max(errors.values()) <= (1.e-5 if args[0].dtype == torch.float32 else 1.e-3), errors
    return errors, actual


@pytest.mark.parametrize("m,d", g._AUDIT_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sink_and_vjp(m, d, dtype, evidence):
    args = _sample(m, d, dtype)
    q, k, v, _, live = args
    with torch.no_grad():
        k.masked_fill_(~live[:, None, :, None], float("nan"))
        v.masked_fill_(~live[:, None, :, None], float("nan"))
        q[:, :, :2] = 0.
        q[:, :, 2, 0] = float("nan")
        k[1, :, 0, 0] = float("inf")
        k[1, :, 1] = 1.e30
    errors, (_, dq, dk, dv, dl) = _parity(args)
    assert not dq[:, :, :3].count_nonzero() and not dk[1, :, :2].count_nonzero()
    for grad in dk, dv:
        assert not grad.masked_select(~live[:, None, :, None]).count_nonzero()
    assert dl.norm() > 0
    evidence["parity"][f"{dtype}_{m}_{d}"] = errors


@pytest.mark.parametrize("side", ["q", "k"])
def test_strict_norm_boundary(side, evidence):
    args = _sample(m=5)
    x = args[side == "k"]
    with torch.no_grad():
        x[:, :, :3] = 0.
        x[:, :, :3, 0] = torch.tensor([0., .5e-6, 1.e-6], device=DEV)
    errors, result = _parity(args)
    grad = result[1 if side == "q" else 2]
    assert grad[1, :, 3:].norm() > 0 and not grad[:, :, :3].count_nonzero()
    evidence["boundaries"][side] = errors


@pytest.mark.parametrize("endpoint", [-2., 4.])
def test_strict_clamp_boundary(endpoint, evidence):
    args = _sample(m=5)
    with torch.no_grad():
        args[3].copy_(torch.tensor([endpoint, endpoint-.01, endpoint+.01, 1.], device=DEV))
    errors, result = _parity(args)
    ds = result[-1]
    assert ds[0] == ds[1 if endpoint == -2. else 2] == 0
    assert ds[2 if endpoint == -2. else 1] != 0 and ds[-1] != 0
    evidence["boundaries"][str(endpoint)] = dict(errors=errors, d_log_scale=ds.tolist())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_opcheck(dtype, evidence):
    q, k, v, s, mask = _sample(dtype=dtype)
    args = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), s, mask
    grad = torch.randn_like(args[0], dtype=torch.float32)
    for name, op, inputs in (("forward", g._cosine, args),
                             ("backward", g._backward, (*(x.detach() for x in args), grad))):
        checks = torch.library.opcheck(op, inputs)
        assert checks and set(checks.values()) == {"SUCCESS"}
        evidence["opcheck"][f"{dtype}_{name}"] = checks


def test_validation_and_empty():
    q, k, v, scale, live = _sample()
    with pytest.raises(ValueError):
        g.native_cosine_attention(q, k, v, scale, live.byte())
    with pytest.raises(ValueError):
        g.native_cosine_attention(q, k, v, scale[:2], live)
    with pytest.raises(ValueError):
        g.native_cosine_attention(q, v, k[:, :, :1], scale, live)
    assert not g.native_cosine_attention(q, k[:, :, :0], v[:, :, :0], scale, live[:, :0]).count_nonzero()


def test_source_boundary():
    if not PR2H:
        with pytest.raises(RuntimeError, match="PR-2H"):
            g.install_pr2h_native_cosine_attn(torch.nn.Identity())
        return
    assert g.verify_pr2h_native_cosine_attn()["bank"] == hashlib.sha256(BANK.read_bytes()).hexdigest()
    with patch.object(g, "_BANK_SHA", "0"*64), pytest.raises(RuntimeError, match="SHA-256"):
        g.install_pr2h_native_cosine_attn(_branch())
    with patch.object(g, "_SRC", SRC.parent), pytest.raises(RuntimeError, match="disabled"):
        g.verify_pr2h_native_cosine_attn(allow_live_repo=False)
    with patch.object(bank, "__file__", str(SRC / "wrong.py")), pytest.raises(RuntimeError, match="mixed"):
        g.verify_pr2h_native_cosine_attn()


def _branch(cosine=True):
    mid = bank.RevisedTBank1MidBranch(24, mode="pos_bank", objbank_v11_gates=True,
                                      objbank_cosine_attn=cosine).to(DEV)
    with torch.no_grad():
        mid.w_out.weight.normal_(std=.05)
    return mid


def _batch():
    return (torch.randn(2, 4, 3, 4, 24, device=DEV, requires_grad=True),
            torch.rand(2, 1, 12, 16, device=DEV))


@native
def test_checkpoint_scope():
    mid, peer = _branch(), _branch()
    original = mid._safe_sink_cross_attention.__func__
    params = list(mid.named_parameters())
    before = {k: v.clone() for k, v in mid.state_dict().items()}
    model = torch.nn.Sequential(mid)
    with g.install_pr2h_native_cosine_attn(model=model, allow_live_repo=True) as lease:
        assert lease.active and lease.mid is mid
        assert peer._safe_sink_cross_attention.__func__ is original
        assert mid._safe_sink_cross_attention.__func__ is g._cross_attend_bank
        assert list(mid.named_parameters()) == params
        assert mid.read_attn_log_scale is dict(params)["read_attn_log_scale"]
        mid.load_state_dict(before, strict=True)
        peer.load_state_dict(mid.state_dict(), strict=True)
        for k, v in mid.state_dict().items():
            assert torch.equal(before[k], v)
        with pytest.raises(RuntimeError, match="overwrite"):
            g.install_pr2h_native_cosine_attn(model)
    lease.close()
    assert not lease.active and g._SLOT not in vars(mid)
    assert mid._safe_sink_cross_attention.__func__ is original
    with pytest.raises(ValueError):
        g.install_pr2h_native_cosine_attn(_branch(False))
    with pytest.raises(ValueError):
        g.install_pr2h_native_cosine_attn(torch.nn.ModuleList([mid, peer]))


@native
@pytest.mark.parametrize("amp", [False, True])
def test_native_projection_and_mask(amp, evidence):
    mid = _branch()
    q, k, r = (torch.randn(3, n, 128, device=DEV, requires_grad=True) for n in (67, 19, 19))
    dy = torch.randn_like(q)
    dy /= dy.norm()
    valid = torch.rand(3, 19, device=DEV) > .25
    valid[0] = False
    with torch.no_grad():
        k[~valid] = float("nan")
        r[~valid] = float("inf")
    inputs = (q, k, r, mid.read_attn_log_scale, *(m.weight for m in (mid.read_q_proj, mid.read_k_proj, mid.read_v_proj)))
    def run():
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=amp):
            y = mid._safe_sink_cross_attention(q, k, r, valid)
        assert y.dtype == torch.float32 and not y[0].count_nonzero()
        return y.detach(), *torch.autograd.grad(y, inputs, dy)
    expected = run()
    with g.install_pr2h_native_cosine_attn(mid):
        actual = run()
        empty = mid._safe_sink_cross_attention(q, k[:, :0], r[:, :0], valid[:, :0])
        assert not empty.count_nonzero()
    errors = {n: (x-y).abs().max().item() for n, x, y in zip(
        ("out", "q_tok", "tokens", "roles", "d_log_scale", "wq", "wk", "wv"), expected, actual, strict=True)}
    assert all(x.isfinite().all() for x in actual)
    assert max(errors.values()) <= (1.e-3 if amp else 1.e-5), errors
    evidence["parity"][f"native_amp_{amp}"] = errors


@native
def test_live_repo_no_marker(tmp_path):
    import shutil
    import subprocess
    src = tmp_path / "sim_live_pr2h/src"
    shutil.copytree(SRC / "second_opt", src / "second_opt")
    assert [p.name for p in src.parent.iterdir()] == ["src"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (src, g._REPO))), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", "-c", """
from gb300_speedup_lab.walnut_h4k4_lab import g58_pr2h_native_cosine_attn_sm103 as g
from second_opt.vos.object_bank_v1 import RevisedTBank1MidBranch
model = RevisedTBank1MidBranch(24, mode="pos_bank", objbank_cosine_attn=True)
with g.install_pr2h_native_cosine_attn(model=model, allow_live_repo=True) as handle:
    assert handle.active and g._source() != g._SRC
"""], cwd=tmp_path, env=env, check=True)


@native
def test_fullgraph_and_causal(evidence):
    mid = _branch()
    x, mask = _batch()
    state = bank.make_empty_object_bank_state(2, device=DEV, mode=mid.mode)
    state.recent_valid[:, :3] = True
    state.recent_protos.normal_()
    with g.install_pr2h_native_cosine_attn(mid):
        graphs = []

        def capture(graph, example_inputs):
            graphs.append(str(graph.graph))
            return graph.forward

        def run(x, state):
            return mid(x, mask, bank_state=state)["delta_x_bk"].square().mean()

        compiled = torch.compile(run, backend=capture, fullgraph=True)
        for carry in (None, state):
            mid.zero_grad(set_to_none=True)
            y = compiled(x, carry)
            y.backward()
            assert torch.equal(y, run(x, carry))
            assert mid.read_q_proj.weight.grad.norm() > 0 and mid.read_attn_log_scale.grad.norm() > 0
        assert len(graphs) == 2 and all("g58_pr2h.native_cosine" in s for s in graphs)
        evidence["fullgraph"] = dict(fullgraph=True, initial_and_carry=True, graphs=len(graphs))
        evidence["causal"] = g._causality(mid, size=4, frames=4)


@native
def test_static_graph_ddp(evidence):
    import torch.distributed as dist
    backend = "nccl" if DEV == "cuda" else "gloo"
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        mid = _branch()
        scale = mid.read_attn_log_scale.detach().clone()
        x, mask = _batch()
        state = bank.make_empty_object_bank_state(2, mode=mid.mode, device=DEV)
        state.recent_valid[:, :2] = True
        state.recent_protos.normal_()
        with g.install_pr2h_native_cosine_attn(mid):
            ddp = torch.nn.parallel.DistributedDataParallel(mid, static_graph=True)
            opt = torch.optim.SGD(ddp.parameters(), lr=.0001)
            for carry in (None, state, state):
                opt.zero_grad(set_to_none=True)
                out = ddp(x, mask, bank_state=carry)
                out["delta_x_bk"].sum().backward()
                for p in (mid.read_attn_log_scale, mid.read_q_proj.weight,
                          mid.read_k_proj.weight, mid.read_v_proj.weight):
                    assert p.grad.isfinite().all() and p.grad.norm() > 0
                opt.step()
            assert not torch.equal(scale, mid.read_attn_log_scale)
            evidence["ddp"] = dict(static_graph=ddp.static_graph, backend=backend,
                                   world_size=dist.get_world_size(), steps=3)
    finally:
        dist.destroy_process_group()


@native
def test_g51_delegates_training_options():
    from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g57

    mid = _branch()
    opt = torch.optim.SGD(mid.parameters(), lr=.01)
    live = SRC != g._SRC
    with (patch.object(g57, "install_pr2h_production_stack", wraps=g57.install_pr2h_production_stack) as install,
          g.install_pr2h_g51(mid, opt, enable_g46=False, allow_live_repo=live) as handle):
        install.assert_called_once_with(mid, opt, mode="train_t16", enable_bank=True,
                                        enable_g46=False, allow_live_repo=live)
        assert handle.active


@native
def test_g51_writer_aux_only_has_no_carry():
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _case

    with g.install_pr2h_g51(_branch()):
        assert bank.update_object_bank_post_chunk(**_case(mode="writer_aux_only", steps=2)) is None


@native
@pytest.mark.parametrize("v11", [False, True])
def test_g51_item4_drm_cancellation(v11):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _case

    # The first row writes e0. Its cosine with the existing negative falls
    # between the tightened positive cap and the reacquisition threshold.
    kw = _case(v11=v11, steps=4, n=0)
    state = bank.update_object_bank_post_chunk(**kw)
    negative = state.drm_protos[0, 0]
    negative.zero_()
    negative[0], negative[1] = .66, math.sqrt(1 - .66**2)
    state.drm_valid[0, 0] = True
    state.drm_strength[0, 0] = 1.
    kw.update(incoming_state=state, objbank_update_last_n=1, cancel_reacq_sim=.72)
    with g.install_pr2h_g51(_branch()):
        control = bank.update_object_bank_post_chunk(**kw, max_pos_sim_cap=.78)
        tightened = bank.update_object_bank_post_chunk(**kw, max_pos_sim_cap=.60)
        assert state.drm_valid[0, 0] and control.drm_valid[0, 0]
        assert not tightened.drm_valid[0, 0]


@native
def test_g51_zero_residual_presence_no_occ_leak():
    head = bank.DecoupledPresenceHead(24, zero_residual=True).to(DEV)
    with torch.no_grad():
        head.pres_occ_out.bias.fill_(1.)
    x, mask = _batch()
    occ = torch.randn(2, 4, 1, device=DEV)
    with g.install_pr2h_g51(head):
        out = head(taps=[x], f8=x, f4=x, logits_full=mask, occ_logits=occ.clone(),
                   prompt_mask=mask, B=2, K=1, T=4, out_hw=mask.shape[-2:])
        assert (out["occ_logits"] - occ).abs().max().item() == 0.
        assert not out["delta_occ_pres"].count_nonzero()


@native
@pytest.mark.parametrize("release", ["restore", "uninstall"])
def test_g51_native_cosine_after_g58_close(release):
    mid = _branch()
    x, mask = _batch()
    sink = mid._safe_sink_cross_attention.__func__

    def read():
        delta = mid(x, mask)["delta_x_bk"]
        return delta.detach(), torch.autograd.grad(delta.sum(), mid.read_attn_log_scale)[0]

    expected = read()
    # G32 and G35 can share the sink method. Check the whole branch dispatch.
    with (patch.object(type(mid), "forward", autospec=True, side_effect=type(mid).forward) as native_forward,
          g.install_pr2h_g51(mid) as master, g.install_pr2h_native_cosine_attn(mid) as lease):
        assert lease.active and mid._safe_sink_cross_attention.__func__ is g._cross_attend_bank
        getattr(lease, release)()
        assert master.active and not lease.active and g._SLOT not in vars(mid)
        assert mid._safe_sink_cross_attention.__func__ is sink
        actual = read()
        native_forward.assert_called_once_with(mid, x, mask)
        assert actual[1].norm() > 0
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@native
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("provider", ["g51", "g57"])
def test_composition(provider, first, evidence):
    from gb300_speedup_lab.walnut_h4k4_lab import g51_pr2g_v11_bank_writer_and_master_stack_sm103 as g51
    from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g57

    mid = _branch()
    x, mask = _batch()
    original = mid._safe_sink_cross_attention.__func__
    params = dict(mid.named_parameters())
    with ExitStack() as stack:
        if first:
            lease = stack.enter_context(g.install_pr2h_native_cosine_attn(mid))
        if provider == "g51":
            check = g51._verify
            master = stack.enter_context(g.install_pr2h_g51(mid, allow_live_repo=True))
            assert g51._verify is check
        else:
            master = stack.enter_context(g57.install_pr2h_production_stack(
                mid, enable_bank=True, allow_live_repo=True))
        if not first:
            lease = stack.enter_context(g.install_pr2h_native_cosine_attn(mid))
        assert master.active and lease.active
        mid(x, mask)["delta_x_bk"].sum().backward()
        assert mid.read_attn_log_scale.grad.norm() > 0 and dict(mid.named_parameters()) == params
        if first:
            lease.close()
            assert master.active
        else:
            master.close()
            assert lease.active
    assert mid._safe_sink_cross_attention.__func__ is original and not g51.g51_status()["installed"]
    evidence["composition"][f"{provider}_g58_first_{first}"] = True


def _regression(fixtures):
    """Run every upstream test as published, with a live G58 model.

    The additional runs supply external data for the v294 spec, then for
    both v294 and the older absolute-path v269 launcher. No deselections.
    """
    assert PR2H and not torch.cuda.is_available()
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = SRC.parent / "tests"
    files = sorted(directory.glob("test_pr2[bcdefgh]_*.py"))
    assert len(files) == 7 and files[-1].name == "test_pr2h_hardening.py"
    sys.path.insert(0, str(directory))
    from test_pr2h_hardening import _tiny_model
    plugins = []
    if fixtures in ("v294", "both"):
        from test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _LocalFork
        plugins.append(_LocalFork())
    if fixtures == "both":
        from test_g57_pr2h_walnut_native_master_stack_sm103 import _V269Inputs
        plugins.append(_V269Inputs())
    model = _tiny_model("pos_bank", objbank_v11_gates=True, objbank_cosine_attn=True)
    with g.install_pr2h_native_cosine_attn(model=model, allow_live_repo=True) as handle:
        assert handle.active
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=", *map(str, files)], plugins=plugins)
        assert handle.active
    return rc


@native
def test_native_7c_uses_installed_readout():
    """Exercise the upstream sharpness and sink assertions directly through G58."""
    directory = SRC.parent / "tests"
    with patch.object(sys, "path", [str(directory), *sys.path]):
        from test_pr2h_hardening import test_pr2h_7c_objbank_cosine_attn_sharp_logits_and_default_bit_exact
    original = bank.build_mid_object_bank
    installed = []
    with ExitStack() as scope:
        def build(*args, **kwargs):
            mid = original(*args, **kwargs)
            if mid.objbank_cosine_attn:
                installed.append(scope.enter_context(g.install_pr2h_native_cosine_attn(mid)))
            return mid
        with patch.object(bank, "build_mid_object_bank", build):
            test_pr2h_7c_objbank_cosine_attn_sharp_logits_and_default_bit_exact()
        assert installed and all(lease.active for lease in installed)


@native
def test_manifest():
    assert g._VERSION == "v2" and g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns
    paths = g._paths()
    assert {"module", "tests", "bank", "test_pr2h_hardening"} <= paths.keys()
    assert {"g57", "g57_tests"}.isdisjoint(paths)
    assert g.files_sha256() == {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
