"""Numerical and integration tests for G56 on PR-2G v6."""
import hashlib
import json
import os
import sys
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g56_pr2h_cosine_bank_attn_and_writer_aux_only_sm103 as g

bank = g.bank
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PR2G = bank is not None and Path(bank.__file__).resolve().parents[2] == g._SRC
pinned = pytest.mark.skipif(not PR2G, reason="PR-2G v6 model integration")
MODES = tuple(g._INSTALL)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(5601)


@pytest.fixture(scope="module")
def evidence():
    result = dict(parity={}, boundaries={}, causal={}, fullgraph={}, ddp={}, writer={}, opcheck={})
    yield result
    path = os.environ.get("G56_GPU_REPORT")
    if path:
        assert DEV == "cuda"
        result.update(gpu=g.g51.g42._gpu(), device_ptx=g._device_ptx(), files_sha256=g._verify())
        Path(path).write_text(json.dumps(result, allow_nan=False))


def _inputs(dtype=torch.float32, m=19, l=67, dense=False, b=3, h=4, d=32):

    def sample(n):
        return torch.randn(b, n, h, d, device=DEV, dtype=dtype).transpose(1, 2).requires_grad_()

    q, k, v = sample(l), sample(m), sample(m)
    tau = torch.full((h,), 8., device=DEV, requires_grad=True)
    bias = torch.randn(b, h, l if dense else 1, m, device=DEV, requires_grad=True)
    valid = torch.rand(b, m, device=DEV) > .3
    valid[0] = False
    valid[1] = True
    return q, k, v, tau, bias, valid


def _oracle(q, k, v, tau, bias, valid):
    # Explicit extra slot, independent of G56's implicit softmax denominator.
    qn = F.normalize(q.float(), dim=-1, eps=1e-6)
    kn = F.normalize(k.float(), dim=-1, eps=1e-6)
    score = torch.matmul(qn, kn.transpose(-1, -2)) * tau.clamp(1., 32.)[None, :, None, None]
    score = (score + bias).masked_fill(~valid[:, None, None], -torch.inf)
    return F.pad(score, (0, 1)).softmax(-1) @ F.pad(v.float(), (0, 0, 0, 1))


@pytest.mark.parametrize("dtype,shape,dense", g._AUDIT_CASES)
def test_parity(dtype, shape, dense, evidence):
    b, h, l, m, d = shape
    dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
    args = _inputs(dtype, m, l, dense, b, h, d)
    if d > 32:
        assert g._config(*args)[1][5:] == (16, 64, 64)
    q, k, v, tau, bias, valid = args
    # A unit-norm vector-Jacobian product makes absolute tolerances meaningful
    # across different sequence lengths, including the shared K/V reductions.
    probe = torch.randn_like(q, dtype=torch.float32)
    probe /= probe.norm()

    def run(fn):
        y = fn(*args)
        assert torch.count_nonzero(y[0]) == 0
        grads = torch.autograd.grad(y, args[:-1], probe)
        for grad in grads:
            assert grad.isfinite().all() and grad.abs().max() > 0
        for grad in grads[1:3]:
            assert not grad.transpose(1, 2)[~valid].count_nonzero()
        assert not grads[-1].masked_select(~valid[:, None, None]).count_nonzero()
        return (y, *grads)

    actual, expected = run(g.cosine_bank_attention), run(_oracle)
    names = ("out", "dq", "dk", "dv", "dtau", "dbias")
    errors = {name: (a.float() - e.float()).abs().max().item()
              for name, a, e in zip(names, actual, expected, strict=True)}
    assert max(errors.values()) <= (1e-5 if dtype == torch.float32 else 1e-3), errors
    evidence["parity"][f"{dtype}_{shape}_{'full' if dense else 'slot'}"] = errors


def test_sharp_logits_and_clamp(evidence):
    q = torch.zeros(1, 4, 2, 32, device=DEV)
    q[..., 0, 0], q[..., 1, 0] = 32., -64.
    k = q[:, :, :1] * 37.
    v = torch.ones_like(k)
    # One real key against the sink gives sigmoid(logit) exactly.
    tau = torch.full((4,), 8., device=DEV)
    expected = torch.tensor([8., -8.], device=DEV)
    y = g.cosine_bank_attention(q, k, v, tau)
    torch.testing.assert_close(y[0, :, :, 0], expected.sigmoid().expand(4, 2), atol=1e-7, rtol=0.)
    logits = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1) * 8.
    assert logits.min() == -8. and logits.max() == 8.
    evidence["sharp_logit_range"] = [logits.min().item(), logits.max().item()]
    args = list(_inputs())
    args[3] = torch.tensor([-2., 1., 32., 80.], device=DEV, requires_grad=True)
    grad = torch.autograd.grad(g.cosine_bank_attention(*args).sum(), args[3])[0]
    ref, = torch.autograd.grad(_oracle(*args).sum(), args[3])
    assert torch.equal(grad, ref) and not ref.count_nonzero()


@pytest.mark.parametrize("temperature", [1., 32.])
@pytest.mark.parametrize("swap", [False, True])
def test_exact_boundary_gradients(temperature, swap, evidence):
    def vector(x, y):
        return torch.tensor([[[[x, y]]]], device=DEV, requires_grad=True)

    q, k, v = vector(1e-6, 0.), vector(1., 0.), vector(1., 1.)
    if swap:
        q, k = k, q
    tau = torch.tensor([temperature], device=DEV, requires_grad=True)
    valid = torch.ones(1, 1, dtype=torch.bool, device=DEV)
    # Also cancel the logit so saturation cannot hide a nonzero d(tau) at 32.
    for offset in (0., -temperature):
        bias = torch.full((1, 1, 1, 1), offset, device=DEV, requires_grad=True)
        inputs = q, k, v, tau, bias
        out = g.cosine_bank_attention(*inputs, valid)
        ref = _oracle(*inputs, valid)
        torch.testing.assert_close(out, ref, atol=0., rtol=0.)
        actual = torch.autograd.grad(out.sum(), inputs)
        expected = torch.autograd.grad(ref.sum(), inputs)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, atol=0., rtol=0.)
        assert expected[3].item() == 0.
        if offset:
            assert expected[int(swap)].flatten()[0] == temperature * 5e5
            assert expected[4].item() == .5
        key = f"{'k' if swap else 'q'}_eps_tau{temperature}_bias{offset}"
        evidence["boundaries"][key] = sum((a != e).count_nonzero().item()
                                          for a, e in zip(actual, expected, strict=True))


@pytest.mark.parametrize("m", [0, 1, 19, 65])
def test_empty_invalid_and_epsilon(m):
    q, k, v, tau, bias, valid = _inputs(m=m, l=7)
    with torch.no_grad():
        q[:, :, 0].zero_()
        q[:, :, 1].mul_(1e-9)
        k[0].fill_(float("nan"))
        v[0].fill_(float("inf"))
        bias[0].fill_(float("nan"))
    y = g.cosine_bank_attention(q, k, v, tau, bias, valid)
    assert y.isfinite().all() and torch.count_nonzero(y[0]) == 0
    grads = torch.autograd.grad(y.sum(), (q, k, v, tau, bias))
    assert all(x.isfinite().all() for x in grads)
    if m:
        assert grads[0][1, :, 0].abs().max() > 0
        ref = _oracle(q[1:], k[1:], v[1:], tau, bias[1:], valid[1:])
        torch.testing.assert_close(grads[0][1:, :, :2], torch.autograd.grad(ref.sum(), q)[0][1:, :, :2],
                                   atol=5., rtol=1e-5)


def test_broadcast_bias_and_layout():
    q, k, v, tau, bias, valid = _inputs()
    bias = bias[0, :, 0].detach().requires_grad_()
    out = g.cosine_bank_attention(q, k, v, tau, bias, valid)
    ref = _oracle(q, k, v, tau, bias[None, :, None], valid)
    torch.testing.assert_close(out, ref, rtol=0., atol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(out.mean(), bias), torch.autograd.grad(ref.mean(), bias))
    with pytest.raises(ValueError):
        g.cosine_bank_attention(q, k, v, tau[:-1], bias, valid)
    with pytest.raises(ValueError):
        g.cosine_bank_attention(q, k, v, tau, bias, valid.float())


def test_opcheck(evidence):
    args = _inputs(l=17)
    for name, op, inputs in (("forward", g._cosine, args),
                             ("backward", g._backward, (*[x.detach() for x in args], torch.randn_like(args[0])))):
        checks = torch.library.opcheck(op, inputs)
        assert set(checks.values()) == {"SUCCESS"}
        evidence["opcheck"][name] = checks


def test_attention_fullgraph(evidence):
    args = _inputs(torch.bfloat16)
    compiled = torch.compile(g.cosine_bank_attention, fullgraph=True, backend="aot_eager")
    actual, expected = compiled(*args), g.cosine_bank_attention(*args)
    assert torch.equal(actual, expected)
    derivatives = [torch.autograd.grad(x.square().mean(), args[:-1]) for x in (actual, expected)]
    assert all(torch.equal(a, b) for a, b in zip(*derivatives))
    evidence["fullgraph"]["attention"] = True


def _branch(mode="pos_bank", **kw):
    m = bank.RevisedTBank1MidBranch(24, mode=mode, d_bank=128, objbank_v11_gates=True, **kw).to(DEV)
    with torch.no_grad():
        m.w_out.weight.normal_(std=.05)
    return m


def _batch(b=2):
    x = torch.randn(b, 4, 3, 4, 24, device=DEV, requires_grad=True)
    mask = torch.rand(b, 1, 12, 16, device=DEV)
    cues = dict(p_mid=torch.rand(b, 4, 3, 4, device=DEV), conf=torch.rand(b, 4, device=DEV))
    return x, mask, cues


def _labels(k=1):
    logits = torch.randn(2, 4, k, 12, 16, device=DEV)
    return dict(mask_logits=logits, target_masks=torch.rand_like(logits) > .45,
                sample_weights=torch.tensor([.2, 1.1], device=DEV),
                valid_objects=torch.ones(2, k, device=DEV, dtype=torch.bool),
                valid_frame_mask=torch.rand(2, 4, device=DEV) > .1,
                ignore_pixel_mask=torch.rand_like(logits) < .2,
                distractor_mask=torch.rand_like(logits) > .8)


class _Forbidden:
    def __getattribute__(self, key):
        raise AssertionError(f"read bank state {key}")


def _forbid(*args, **kwargs):
    raise AssertionError("ran a bank read or update")


@pinned
@pytest.mark.parametrize("amp,k", [(False, 1), (True, 2)])
def test_writer_exact(amp, k, evidence):
    m = _branch()
    x, mask, cues = _batch(2*k)
    labels = _labels(k)
    native = bank.compute_objbank_writer_aux_loss
    assert g.compute_objbank_writer_aux_loss is native
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=amp):
        expected = m(x, mask, **cues)
        ref, metrics = native({"mid": expected}, **labels)
    params = x, m.writer_proj.weight, m.encoder_proj.weight, m.admission_fc1.weight, m.part_seed_queries
    expected_grads = torch.autograd.grad(ref, params)
    probe = g.g51._WriterProbe()
    with (g.g51.install_pr2g_master_stack(m, enable_bank=True) as master,
          g.install_g56_writer_aux_only(m), ExitStack() as stack):
        for layer in (m.read_q_proj, m.read_k_proj, m.read_v_proj, m.read_norm, m.read_fuse, m.w_out):
            stack.enter_context(patch.object(layer, "forward", _forbid))
        with probe, torch.autocast(DEV, dtype=torch.bfloat16, enabled=amp):
            out = m(x, mask, **cues, bank_state=_Forbidden())
            loss, values = g.compute_objbank_writer_aux_loss({"mid": out}, **labels)
        with probe:
            grads = torch.autograd.grad(loss, params)
        assert master.active and probe.ops and not probe.scalars and not probe.dynamic
        assert not out["delta_x_bk"].count_nonzero()
        for name in out.keys() - {"delta_x_bk"}:
            assert torch.equal(out[name], expected[name]), name
        assert torch.equal(loss, ref) and loss > 0
        assert all(torch.equal(metrics[key], val) for key, val in values.items())
        assert all(torch.equal(a, b) for a, b in zip(expected_grads, grads))
        assert grads[0].norm() > 0 and grads[1].norm() > 0
        evidence["writer"][f"k{k}"] = dict(loss=loss.item(), loss_max_abs=(loss-ref).abs().item(),
            grad_max_abs=max((a-b).abs().max().item() for a, b in zip(expected_grads, grads)),
            bank_item_syncs=probe.scalars, bank_state_reads=0, ops=probe.ops)


@pinned
def test_writer_native_carry_and_eval(monkeypatch, evidence):
    monkeypatch.syspath_prepend(str(g._SRC.parent / "tests"))
    from test_pr2b_g1_and_streaming_objbank import _exact, _model
    from test_pr2e_carry_and_skip import _Recording
    from second_opt.vos import graft_harness, train_vos
    from second_opt.vos.sm103_speedups.hyena_a_to_h_and_seam_fusions import patch_walnut_h4k4_g1_fusions

    model = _model("pos_bank").to(DEV)
    recording = _Recording()
    recording.t_len = model.config.t_len
    stream = graft_harness.SequentialTrainingChunks(
        recording, rank=0, seed=77, mode="pos_bank", fraction=1., chunks=3, frontier=2)
    x = torch.rand(1, 9, 3, 32, 32, device=DEV)
    mask = torch.ones(1, 1, 32, 32, device=DEV)
    probe = g.g51._WriterProbe()
    opaque = _Forbidden()
    inputs = []

    def check_input(module, args, kw):
        inputs.append(kw.get("bank_state"))

    # Probe both G56 carry hooks and the writer, excluding unrelated trunk scalars.
    def measured(fn):
        def run(*args, **kw):
            with probe:
                return fn(*args, **kw)
        return run

    def measure_hooks(register):
        return lambda fn, **kw: register(measured(fn), **kw)

    with monkeypatch.context() as hooks:
        for name in ("register_forward_pre_hook", "register_forward_hook"):
            hooks.setattr(model, name, measure_hooks(getattr(model, name)))
        hooks.setattr(g, "_writer", measured(g._writer))
        lease = g.install_g56_writer_aux_only(model)

    with (lease, patch.object(g.g46.models, "_update_objbank_output", _forbid),
          lease.mid.register_forward_pre_hook(check_input, with_kwargs=True), ExitStack() as stack):
        mid = lease.mid
        for layer in (mid.read_q_proj, mid.read_k_proj, mid.read_v_proj, mid.read_norm, mid.read_fuse, mid.w_out):
            stack.enter_context(patch.object(layer, "forward", _forbid))
        assert "objbank_next_state" not in model(x[:, :4], mask)
        out = model(x[:, :4], mask, return_objbank_state=True, objbank_state=opaque)
        assert out["objbank_next_state"] is opaque
        patch_walnut_h4k4_g1_fusions(model)
        with g.g51.install_pr2g_master_stack(model) as master:
            model.train()
            for step in range(1, 4):
                assert stream.begin_step(step)
                batch, kw = stream.draw(0, 2, torch.device(DEV))
                assert kw["update_objbank_state"] and (kw["objbank_state"] is None) == (step == 1)
                out = model(batch.frames, batch.prompt_mask, return_aux=True, **kw)
                with probe:
                    stream.stage(0, batch.prompt_mask, out)
                    stream.finish_step(False)
                state = out["objbank_next_state"]
                if step == 1:
                    _exact(state, bank.make_empty_object_bank_state(2, mode=mid.mode, d_bank=mid.d_bank, device=DEV))
                else:
                    assert state is kw["objbank_state"]
                assert "hidden_bank" not in out["objbank_aux"]["mid"]
                assert out["objbank_aux"]["mid"]["writer_tok"].requires_grad
            model.eval()
            masks, occ = train_vos._eval_forward_chunked(model, x, mask, nullcontext)
            assert masks.shape[:2] == occ.shape[:2] == x.shape[:2]
            assert masks.isfinite().all() and occ.isfinite().all()
            assert master.active and lease.active
    reads = sum(state is not None for state in inputs)
    assert stream.cursor == 3 and len(inputs) == 7
    assert probe.ops and reads == probe.scalars == probe.dynamic == 0
    evidence["writer_carry"] = dict(chunks=stream.cursor, eval_frames=masks.size(1),
                                    bank_item_syncs=probe.scalars, bank_state_reads=reads,
                                    bank_dynamic_reads=probe.dynamic, ops=probe.ops)


@pinned
@pytest.mark.parametrize("stacked", [False, True])
def test_nonfinite_invalid_prototypes(stacked, evidence):
    m = _branch("pos_provisional_drm", prov_neg_weight=0.)
    x, mask, cues = _batch()
    state = bank.make_empty_object_bank_state(2, device=DEV, mode=m.mode)
    state.prompt_valid[:, 0] = True
    state.prompt_proto.normal_()
    state.recent_valid[:, 0] = True
    state.recent_protos[:, 0].normal_()
    state.prov_neg_valid[:, 0] = True  # Disabled by the v1.1 zero weight.

    def run():
        out = m(x, mask, **cues, bank_state=state)
        loss = out["delta_x_bk"].square().sum() + out["reid_margin_map"].sum() + out["admit_logit"].sum()
        return torch.autograd.grad(loss, (m.encoder_proj.weight, x))

    with (g.install_g56_cosine_bank(m),
          g.g51.install_pr2g_master_stack(m, enable_bank=True) if stacked else nullcontext()):
        ref = run()
        state.recent_protos[:, 1:].fill_(float("nan"))
        state.long_protos.fill_(float("inf"))
        state.slow_part_protos.fill_(float("nan"))
        state.prov_neg_protos.fill_(float("nan"))
        state.drm_protos.fill_(float("nan"))
        grads = run()
        assert state.recent_protos[:, 1:].isnan().all()
        for grad, expected in zip(grads, ref, strict=True):
            assert grad.isfinite().all() and grad.norm() > 0
            torch.testing.assert_close(grad, expected, rtol=0., atol=0.)
        evidence.setdefault("encoder_nan_count", {})["g51" if stacked else "native"] = grads[0].isnan().sum().item()


@pinned
@pytest.mark.parametrize("weight", [0., .15])
def test_v11_provisional_and_drm(weight, evidence):
    m = _branch("pos_provisional_drm", prov_neg_weight=weight)
    x, mask, cues = _batch()
    state = bank.make_empty_object_bank_state(2, device=DEV, mode=m.mode)
    state.prov_neg_valid[:, 0] = True
    state.prov_neg_protos[:, 0].normal_()
    state.drm_protos[:, 0].normal_()
    state.drm_strength[:, 0] = .8
    with g.install_g56_cosine_bank(m), g.g51.install_pr2g_master_stack(m, enable_bank=True) as master:
        before = m(x, mask, **cues, bank_state=state)
        grad = torch.autograd.grad(before["delta_x_bk"].sum(), m.cosine_bias)[0]
        assert bool(grad[:, 19:25].count_nonzero()) == (weight > 0)
        assert not grad[:, 25:].count_nonzero()
        assert state.prov_neg_valid[:, 0].all()
        state.prov_neg_valid.zero_()
        after = m(x, mask, **cues, bank_state=state)
        for name in ("delta_x_bk", "s_neg_map", "reid_margin_map"):
            assert torch.equal(before[name], after[name]) == (weight == 0)
        state.drm_valid[:, 0] = True
        confirmed = m(x, mask, **cues, bank_state=state)
        assert not torch.equal(confirmed["delta_x_bk"], after["delta_x_bk"]) and master.active
        if not weight:
            evidence["zero_weight_provisional"] = True


@pinned
@pytest.mark.parametrize("mode", MODES)
def test_causal(mode, evidence):
    mid = _branch()
    x, mask, cues = _batch()
    state = _Forbidden()
    if mode == "cosine_bank":
        state = bank.make_empty_object_bank_state(2, device=DEV, mode=mid.mode)
        state.recent_valid[:, :2] = True
        state.recent_protos.normal_()
    with g.g51.install_pr2g_master_stack(mid, enable_bank=True), g._INSTALL[mode](mid):
        def run(value, cond):
            out = mid(value, mask, **cond, bank_state=state)
            return out["delta_x_bk"], out["writer_tok"], out["admit_logit"]

        original = run(x, cues)
        rows = []
        for end in range(1, x.size(1)):
            changed = x.detach().clone()
            changed[:, end:].normal_()
            altered = {k: v.clone() for k, v in cues.items()}
            for v in altered.values():
                v[:, end:].uniform_()
            other = run(changed, altered)
            delta = max((a[:, :end]-b[:, :end]).abs().max().item() for a, b in zip(original, other))
            # Avoid hiding a dead cosine path behind the writer gradient.
            loss = (original[0][:, :end].sum() if mode == "cosine_bank" else
                    original[1][:, :end, ..., 0].sum() + original[2][:, :end].sum())
            grad, = torch.autograd.grad(loss, x, retain_graph=True)
            leak = grad[:, end:].abs().max().item()
            assert grad[:, :end].norm() > 0 and delta == leak == 0.
            rows.append(dict(cutoff=end, prefix_delta_max_abs=delta, future_grad_max_abs=leak))
        evidence["causal"][mode] = rows


@pinned
@pytest.mark.parametrize("mode", MODES)
def test_fullgraph_branch_and_loss(mode, evidence):
    mid = _branch()
    x, mask, cues = _batch()
    labels = _labels()
    with g._INSTALL[mode](mid), g.g51.install_pr2g_master_stack(mid, enable_bank=True):
        def objective(tap, prompt):
            out = mid(tap, prompt, **cues)
            aux, _ = g.compute_objbank_writer_aux_loss({"mid": out}, **labels)
            return aux + out["delta_x_bk"].square().mean()

        graphs = []

        def capture(graph, example_inputs):
            graphs.append("\n".join(str(sub.graph) for sub in graph.modules() if hasattr(sub, "graph")))
            return graph.forward

        compiled = torch.compile(objective, fullgraph=True, backend=capture)
        loss = compiled(x, mask)
        loss.backward()
        assert len(graphs) == 1 and torch.equal(loss, objective(x, mask))
        assert mid.writer_proj.weight.grad.norm() > 0
        if mode == "cosine_bank":
            assert "g56_pr2h.cosine" in graphs[0] and mid.tau.grad.norm() > 0
        else:
            for forbidden in ("g56_pr2h", "read_q_proj", "read_k_proj", "read_v_proj", "w_out", "bank_state"):
                assert forbidden not in graphs[0]
        evidence["fullgraph"][mode] = True


@pinned
@pytest.mark.parametrize("mode", MODES)
def test_static_ddp(mode, evidence):
    import torch.distributed as dist
    backend = "nccl" if DEV == "cuda" else "gloo"
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        mid = _branch()
        x, mask, cues = _batch()
        labels = _labels()
        with g._INSTALL[mode](mid), g.g51.install_pr2g_master_stack(mid, enable_bank=True) as master:
            ddp = torch.nn.parallel.DistributedDataParallel(mid, static_graph=True)
            opt = torch.optim.SGD(ddp.parameters(), lr=.01)
            state = None
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                out = ddp(x, mask, **cues, bank_state=state)
                aux, _ = g.compute_objbank_writer_aux_loss({"mid": out}, sync_ddp_denoms=True, **labels)
                (aux + out["delta_x_bk"].sum()).backward()
                assert mid.writer_proj.weight.grad.norm() > 0
                if mode == "cosine_bank":
                    assert mid.role_pos.grad is not None and mid.tau.grad.norm() > 0
                    state = bank.update_object_bank_post_chunk(
                        mode=mid.mode, incoming_state=state, mid_out=out, dec_out=None, d_bank=128,
                        mask_logits=labels["mask_logits"], occ_logits=torch.ones(2, 4, 1, device=DEV),
                        objbank_v11_gates=True)
                    state.recent_valid[:, 0] = True
                else:
                    assert mid.read_q_proj.weight.grad is None
                opt.step()
            if mode == "cosine_bank":
                assert not torch.equal(mid.tau, torch.full_like(mid.tau, 8.))
            assert master.active
            evidence["ddp"][mode] = dict(static_graph=ddp.static_graph, backend=backend,
                                         world_size=dist.get_world_size(), steps=step+1)
    finally:
        dist.destroy_process_group()


@pinned
@pytest.mark.parametrize("mode", MODES)
def test_scope_and_restoration(mode):
    mid, peer = _branch(), _branch()
    mid.encoder_proj.weight.requires_grad_(False)
    before = [(n, id(p), p.requires_grad) for n, p in mid.named_parameters()]
    with g.g51.install_pr2g_master_stack(mid, enable_bank=True) as master:
        original = peer.forward.__func__, peer._safe_sink_cross_attention.__func__
        with g._INSTALL[mode](mid) as lease:
            assert lease.active and master.active
            for install in g._INSTALL.values():
                with pytest.raises(RuntimeError, match="active G56"):
                    install(mid)
            assert (peer.forward.__func__, peer._safe_sink_cross_attention.__func__) == original
            assert not hasattr(peer, "tau")
            if mode == "cosine_bank":
                assert torch.equal(mid.tau, torch.full((4,), 8., device=DEV))
                assert mid.tau.requires_grad and not mid.cosine_bias.count_nonzero()
        lease.close()
        assert master.active and not lease.active
        assert (mid.forward.__func__, mid._safe_sink_cross_attention.__func__) == original
        assert before == [(n, id(p), p.requires_grad) for n, p in mid.named_parameters()]
    assert not g.g51.g51_status()["installed"]


@pinned
def test_partial_install_rollback():
    mid = _branch()
    mid.cosine_bias = nn_bias = torch.nn.Parameter(torch.zeros(4, device=DEV))
    with pytest.raises(RuntimeError, match="refusing"):
        g.install_g56_cosine_bank(mid)
    assert mid.cosine_bias is nn_bias and not hasattr(mid, "tau") and not hasattr(mid, "_g56_mode")


def test_source_boundary():
    if not PR2G:
        with pytest.raises(RuntimeError, match="PR-2G"):
            g.install_g56_writer_aux_only(torch.nn.Identity())
        return
    hashes = g._verify()
    for name, path in g._paths().items():
        assert hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert g._VERSION == "v2" and g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns


def _regression(mode, fixture=False):
    """Run the unchanged PR-2B through G suites while both G51 and G56 are active."""
    from second_opt.optimizers.common import CautiousAdamW
    from test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _LocalFork

    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = g._SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model
    files = sorted(directory.glob("test_pr2[bcdefg]_*.py"))
    assert len(files) == 6 and not torch.cuda.is_available()
    model = _model("pos_bank")
    with (g._INSTALL[mode](model) as lease,
          g.g51.install_pr2g_master_stack(model, CautiousAdamW(model.parameters())) as master):
        assert lease.active and master.active
        rc = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider",
                          "-k", "not test_v269_specs", *map(str, files)],
                         plugins=[_LocalFork()] if fixture else [])
        assert lease.active and master.active
        return rc
