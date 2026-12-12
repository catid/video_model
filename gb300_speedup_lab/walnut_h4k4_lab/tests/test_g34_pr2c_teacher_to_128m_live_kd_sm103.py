"""G34 CPU, offline sm_103a and optional native CUDA checks."""
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

try:
    HAS_BANK = importlib.util.find_spec("second_opt.vos.object_bank_v1") is not None
except ModuleNotFoundError:
    HAS_BANK = False

requires_bank = pytest.mark.skipif(not HAS_BANK, reason="requires Walnut PR-2C object_bank_v1")
if HAS_BANK:
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    from second_opt.vos.object_bank_v1 import ObjectBankState

from gb300_speedup_lab.walnut_h4k4_lab import g34_pr2c_teacher_to_128m_live_kd_sm103 as g

DEVICES = ["cpu"]
if torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3):
    DEVICES.append("cuda")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def operands(device="cpu", dtype=torch.float32):
    torch.manual_seed(3461)
    shape = (2, 4, 2)

    def rand(*hw):
        return torch.randn(*shape, *hw, device=device, dtype=dtype)

    s = rand(18, 16).transpose(-2, -1).requires_grad_()
    o = rand().requires_grad_()
    valid = torch.rand(shape, device=device) > 0.25
    return s, o, g.Targets(rand(16, 18), rand(), rand(), rand(4, 6)), valid


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_transfer_value_and_scaled_gradients(device, dtype):
    s, o, targets, valid = operands(device, dtype)
    for t in targets:
        t.requires_grad_()
    with torch.no_grad():
        for x in (s, o, *targets):
            x[:, 0] = torch.nan
            x[~valid] = torch.nan
        s[0, 1, 0, 0, :2] = torch.tensor([1000., -1000.], device=device)
    eager = g.live_kd_loss(s, o, targets, valid, fused=False)
    fused = g.live_kd_loss(s, o, targets, valid)
    torch.testing.assert_close(fused, eager, atol=2e-6, rtol=1e-5)
    grads = torch.autograd.grad(fused * 17., (s, o, *targets), allow_unused=True)
    assert grads[2:] == (None,) * 4
    for actual, ref in zip(grads[:2], torch.autograd.grad(eager * 17., (s, o)), strict=True):
        assert torch.isfinite(actual).all() and actual.abs().sum() > 0
        assert not actual[:, 0].count_nonzero() and not actual[~valid].count_nonzero()
        torch.testing.assert_close(actual, ref, atol=2e-6, rtol=0.01 if dtype == torch.bfloat16 else 2e-5)
    empty = g.live_kd_loss(s, o, targets, valid.zero_())
    assert empty == 0
    assert all(not d.count_nonzero() for d in torch.autograd.grad(empty, (s, o)))


@pytest.mark.parametrize("fused", [False, True])
def test_bank_margin_is_gated_by_teacher_mask_uncertainty(fused):
    # With student == teacher and zero margin, the only nonzero term is
    # KL(Bernoulli(0.5) || Bernoulli(sigmoid(s))) = log(cosh(s/2)).
    m = torch.tensor([-20., -2., 2., 20.]).expand(1, 2, 1, 1, 4).requires_grad_()
    s = m.detach().clone().requires_grad_()
    o = torch.zeros(1, 2, 1)
    bank = torch.zeros(1, 2, 1, 1, 1, requires_grad=True)
    loss = g.live_kd_loss(s, o, g.Targets(m, o, o, bank), fused=fused)
    ds, dm, db = torch.autograd.grad(loss, (s, m, bank), allow_unused=True)
    assert dm is None and db is None
    x = s.detach()[:, 1]
    p = x.sigmoid()
    weight = p * (-x).sigmoid()
    torch.testing.assert_close(loss, (weight * (x / 2).cosh().log()).mean())
    torch.testing.assert_close(ds[:, 1], weight * (p - 0.5) / x.numel())
    assert ds[:, 1, ..., [0, -1]].abs().max() < 1e-8


def test_independent_bank_and_presence_labels():
    s, o, _, _ = operands()
    zero = torch.zeros_like
    a = torch.ones_like(o)
    bank = a[..., None, None].expand(*a.shape, 4, 6)
    loss = g.live_kd_loss(zero(s), zero(o), g.Targets(zero(s), zero(o), a, bank))
    q = a.new_tensor(1.).sigmoid()
    kl = q * (2*q).log() + (1-q) * (2*(1-q)).log()
    torch.testing.assert_close(loss, (0.25 + 0.05) * kl)
    with pytest.raises(ValueError, match="tile"):
        g.live_kd_loss(s, o, g.Targets(zero(s), zero(o), a, bank[..., :3, :]))
    with pytest.raises(ValueError, match="valid"):
        g.live_kd_loss(s, o, g.Targets(zero(s), zero(o), a, bank), a)


@pytest.mark.parametrize("fused", [False, True])
def test_extreme_teacher_logits_preserve_kl(fused):
    # At student logit zero a deterministic teacher contributes log(2).
    s = torch.zeros(1, 3, 1, 1, 3, requires_grad=True)
    o = torch.zeros(1, 3, 1, requires_grad=True)
    p = torch.tensor([0., 1e8, -1e8]).view_as(o)
    bank = p[..., None, None].expand_as(s)
    m = bank.clone()
    m[..., 2] = 0.  # Only the uncertainty-weighted bank contributes here.
    loss = g.live_kd_loss(s, o, g.Targets(m, p, p, bank), fused=fused)
    torch.testing.assert_close(loss, s.new_tensor(((2 + 0.25) / 3 + 0.1) * math.log(2)))
    ds, do = torch.autograd.grad(loss, (s, o))
    expected = -p.sign() / 2
    torch.testing.assert_close(ds, expected[..., None, None] * s.new_tensor([1., 1., .25]) / 6)
    torch.testing.assert_close(do, expected * .05)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fused", [False, True])
def test_confident_logits_preserve_kl_and_slopes(device, fused):
    # Positive FP32 sigmoid saturates here. Both signs must still agree
    # with Bernoulli KL and its gradient computed independently in FP64.
    o = torch.tensor([0., 20., -20., 18., -18.], device=device).view(1, 5, 1).requires_grad_()
    p = o.detach().new_tensor([0., 18., -18., 40., -40.]).view_as(o)
    s = o.detach()[..., None, None].requires_grad_()
    m = p[..., None, None]
    loss = g.live_kd_loss(s, o, g.Targets(m, p, p, torch.zeros_like(m)), fused=fused)
    ds, do = torch.autograd.grad(loss, (s, o))

    x, y = o.detach().double()[:, 1:], p.double()[:, 1:]
    logp = torch.nn.functional.logsigmoid
    pos, neg = y.sigmoid(), (-y).sigmoid()
    kl = pos * (logp(y) - logp(x)) + neg * (logp(-y) - logp(-x))
    weight = pos * neg
    expected = (1.1 * kl + weight * (x / 2).cosh().log()).mean()
    slope = torch.where(x > 0, neg - (-x).sigmoid(), x.sigmoid() - pos)
    mask_grad = (slope + weight * (x.sigmoid() - .5)) / x.numel()
    torch.testing.assert_close(loss, expected.float(), rtol=2e-5, atol=0.)
    torch.testing.assert_close(ds[:, 1:, :, 0, 0], mask_grad.float(), rtol=2e-5, atol=0.)
    torch.testing.assert_close(do[:, 1:], (.1 * slope / x.numel()).float(), rtol=2e-5, atol=0.)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("student,teacher,margin", [
    (.3, .2999, .2999), (-.3, -.2999, -.2999), (1e38, 90., 0.), (-1e38, -90., 0.), (1e38, 110., 0.),
])
def test_fp32_kl_cancellation_and_tiny_teacher_tail(fused, student, teacher, margin):
    # One query isolates the small KL. A zero bank margin at huge s also
    # tests whether a tiny uncertainty weight survives multiplication.
    s = torch.full((1, 2, 1, 1, 1), student, requires_grad=True)
    m = torch.full_like(s, teacher)
    bank = torch.full_like(s, margin)
    o = torch.zeros(1, 2, 1)
    loss = g.live_kd_loss(s, o, g.Targets(m, o, o, bank), fused=fused)
    ds, = torch.autograd.grad(loss, s)

    x, y, z = (v.detach().double().flatten()[-1] for v in (s, m, bank))
    logp = torch.nn.functional.logsigmoid

    def kl(t):
        return t.sigmoid() * (logp(t) - logp(x)) + (-t).sigmoid() * (logp(-t) - logp(-x))

    weight = y.sigmoid() * (-y).sigmoid()
    expected = kl(y) + weight * kl(z)
    sign = x.sign()
    tail = (-sign * x).sigmoid()
    slope = sign * (((-sign * y).sigmoid() - tail) + weight * ((-sign * z).sigmoid() - tail))
    assert 0. < loss < torch.inf
    torch.testing.assert_close(loss, expected.float(), rtol=2e-5, atol=0.)
    torch.testing.assert_close(ds.flatten()[-1], slope.float(), rtol=2e-5, atol=0.)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fused", [False, True])
def test_fp32_large_finite_pixel_query_and_presence_means(device, fused):
    # Each of the pixel sum, query sum and unweighted presence pair
    # exceeds FP32 range. The normalized objective and slopes are finite.
    s = torch.full((1, 5, 1, 16, 18), 1e38, device=device, requires_grad=True)
    o = torch.full((1, 5, 1), 2e38, device=device, requires_grad=True)
    m, p = torch.full_like(s, -90.), torch.full_like(o, -90.)
    loss = g.live_kd_loss(s, o, g.Targets(m, p, p, torch.zeros_like(m)), fused=fused)
    torch.testing.assert_close(loss, s.new_tensor(1.2e38))
    ds, do = torch.autograd.grad(loss, (s, o))
    assert not ds[:, 0].count_nonzero() and not do[:, 0].count_nonzero()
    torch.testing.assert_close(ds[:, 1:], torch.full_like(ds[:, 1:], 1. / (4 * 16 * 18)))
    torch.testing.assert_close(do[:, 1:], torch.full_like(do[:, 1:], .1 / 4))


@pytest.mark.parametrize("device", DEVICES)
def test_opcheck_and_fullgraph(device):
    s, o, targets, valid = operands(device)
    checks = torch.library.opcheck(g.transfer, (s, o, *targets, valid))
    assert all(result == "SUCCESS" for result in checks.values())
    compiled = torch.compile(g.live_kd_loss, backend="aot_eager", fullgraph=True)
    actual = compiled(s, o, targets, valid)
    expected = g.live_kd_loss(s, o, targets, valid, fused=False)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (s, o)), torch.autograd.grad(expected, (s, o)))


def test_sm103a_assembly():
    rows = g.audit_sm103a()
    assert len(rows) == 12
    assert {r["mode"] for r in rows} == {"O3", "RA2", "RUL2"}
    for r in rows:
        assert r["registers"] > 0
        for key in ("stack", "spill_stores", "spill_loads", "atomics", "div64", "predicated_barriers"):
            assert r[key] == 0


def test_kernel_interpreter():
    # Exercise the actual Triton indexing and masked tail on CPU. Triton
    # chooses the interpreter when the decorated functions are imported.
    program = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g34_pr2c_teacher_to_128m_live_kd_sm103 as g
torch.manual_seed(34)
torch.set_num_threads(1)
for dt in [torch.float32, torch.bfloat16]:
    o = torch.randn(1, 3, 2)
    s = torch.randn(1, 3, 2, 16, 18, dtype=dt)
    valid = torch.tensor([[[False, True], [True, False], [True, True]]])
    args = (s, o, torch.randn_like(s), torch.randn_like(o), torch.randn_like(o),
            torch.randn(1, 3, 2, 4, 6), valid)
    for x in args[:-1]:
        x[~valid] = torch.nan
    torch.testing.assert_close(g._launch(*args), g._reference(*args), atol=2e-6, rtol=2e-5)

# Nearest's FP32 scale differs from integer tiling on both axes at 41.
o = torch.zeros(1, 2, 1)
s = torch.zeros(1, 2, 1, 82, 82)
bank = torch.tensor([[-3., 1.], [2., -4.]]).repeat(1, 2, 1, 1, 1)
valid = torch.ones_like(o, dtype=torch.bool)
args = (s, o, s, o, o, bank, valid)
torch.testing.assert_close(g._launch(*args), g._reference(*args), atol=2e-6, rtol=2e-5)
p = torch.tensor([1e8, -1e8]).view_as(o)
m = p[..., None, None].contiguous()
args = (torch.zeros_like(m), o, m, p, p, m, valid)
torch.testing.assert_close(g._launch(*args), g._reference(*args), atol=2e-6, rtol=2e-5)
o = torch.tensor([20., -20.]).view_as(o)
p = torch.tensor([18., -18.]).view_as(o)
s, m = o[..., None, None], p[..., None, None]
args = (s, o, m, p, p, torch.zeros_like(m), valid)
torch.testing.assert_close(g._launch(*args), g._reference(*args), atol=0., rtol=2e-5)
for x, y, z in ((.3, .2999, .2999), (1e38, 90., 0.), (1e38, 110., 0.)):
    o = torch.tensor([x, -x]).view_as(o)
    p = torch.tensor([y, -y]).view_as(o)
    bank = torch.tensor([z, -z]).view_as(m)
    args = (o[..., None, None], o, p[..., None, None], p, p, bank, valid)
    actual = g._launch(*args)
    assert 0. < actual[0] < torch.inf
    torch.testing.assert_close(actual, g._reference(*args), atol=0., rtol=2e-5)

s = torch.full((1, 4, 1, 16, 18), 1e38)
o = torch.full((1, 4, 1), 2e38)
m, p = torch.full_like(s, -90.), torch.full_like(o, -90.)
args = (s, o, m, p, p, torch.zeros_like(m), torch.ones_like(o, dtype=torch.bool))
loss, ds, do = g._launch(*args)
torch.testing.assert_close(loss, loss.new_tensor(4.8e38), atol=0., rtol=2e-5)
torch.testing.assert_close(ds, torch.ones_like(ds))
torch.testing.assert_close(do, torch.full_like(do, .1))

# Even after scaling, a 9x9 FP32 reduction rounds up to infinity.
limit = torch.finfo(torch.float32).max
s = torch.full((1, 2, 1, 9, 9), limit)
o = torch.zeros(1, 2, 1)
m = torch.full_like(s, -90.)
loss, _, _ = g._launch(s, o, m, o, o, m, torch.tensor([[[False], [True]]]))
assert loss.float().item() == limit
"""
    subprocess.run([sys.executable, "-B", "-c", program], check=True,
                   env=dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=""))


def tiny(mode, *, pattern="AAAA", spatial_temporal_mode="3d", **kwargs):
    cfg = VOSModelConfig(family="corr_4d_v3", t_len=4, img_size=64, d_model=64, n_layers=4,
                         layer_pattern=tuple(pattern), d_ff=128, head_dim=32, dec_dim=64, stem_c2=16,
                         stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
                         corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
                         causal_temporal=mode == "none", hyena_backend="pytorch",
                         spatial_temporal_mode=spatial_temporal_mode, **kwargs)
    model = CorrHyena4DV3(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "objbank_" in name and "out.weight" in name:
                p.normal_(std=0.04)
    return model


@requires_bank
@pytest.mark.parametrize("arm", ["a1b", "a1d"])
def test_production_screen(arm):
    with torch.device("meta"):
        teacher = g.build_teacher(arm, "meta")
    cfg = teacher.config
    assert cfg.objbank_mode == g.ARMS[arm] and cfg.objbank_dim == 128
    assert (cfg.d_model, cfg.t_len, cfg.gmoe_top_k, cfg.gmoe_experts_per_group) == (2048, 16, 4, 64)
    assert tuple(cfg.layer_pattern) == tuple("HHAAHHAA")
    assert teacher.mid_corr_block.objbank_mid is not None
    assert (teacher.decoder.objbank_dec is not None) == (arm == "a1d")


@requires_bank
@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
def test_carried_targets_match_direct_pr2c(mode):
    torch.manual_seed(31)
    teacher, student = tiny(mode).eval(), tiny("none")
    frames = torch.randn(2, 4, 3, 64, 64)
    prompt = (frames[:, 0, :2] > 0).float()
    valid = torch.ones(2, 2, dtype=torch.bool)
    refs = []
    state = None
    with torch.no_grad():
        for _ in range(3):
            x = frames.clone()
            x[:, 1:].normal_()
            raw = teacher(x, prompt, valid_objects=valid, objbank_state=state, update_objbank_state=True)
            state = raw["objbank_next_state"]
            refs.append((x, raw))
    teacher.train()
    with g.LiveKDBridge(teacher, student) as bridge:
        assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
        state = None
        for i, (x, raw) in enumerate(refs, 1):
            targets, new = bridge.teacher_chunk(x, prompt, state, valid_objects=valid)
            assert isinstance(new, ObjectBankState)
            assert (new.global_frame_step == i * 3).all()
            for name, tensor in vars(new).items():
                if isinstance(tensor, torch.Tensor):
                    assert not tensor.requires_grad and not tensor.is_inference()
                    torch.testing.assert_close(tensor, getattr(raw["objbank_next_state"], name))
                    if state is not None:
                        assert tensor.data_ptr() != getattr(state, name).data_ptr()
            if state is not None:
                assert (state.global_frame_step == (i-1) * 3).all()
            state = new
            aux = raw["objbank_aux"]
            margin = aux["mid"]["reid_margin_map"].view(2, 2, 4, 4, 4).transpose(1, 2)
            pres = raw["occ_logits"] if mode == "pos_bank" else (
                aux["dec"]["aux_presence_logit"].view(2, 2, 4).transpose(1, 2))
            torch.testing.assert_close(tuple(targets), (raw["mask_logits"], raw["occ_logits"], pres, margin))
        _, restarted = bridge.teacher_chunk(frames, prompt, valid_objects=valid)
        assert (restarted.global_frame_step == 3).all()
    assert teacher.training and next(teacher.parameters()).requires_grad
    assert not bridge.guard.active
    with pytest.raises(RuntimeError, match="closed"):
        bridge.teacher_chunk(frames, prompt)


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_masked_queries_and_padded_tracks_preserve_bank(fast):
    torch.manual_seed(34)
    teacher, student = tiny("pos_drm_presence"), tiny("none")
    frames = torch.randn(2, 4, 3, 64, 64)
    prompt = torch.ones(2, 2, 64, 64)
    objects = torch.tensor([[True, False], [True, True]])
    valid = torch.tensor([[False, True, False, True], [True, True, False, False]])

    def scripted_observations(module, args, out):
        # The first query is absent. Both later queries would write positives.
        out["occ_logits"] = torch.full_like(out["occ_logits"], 10.)
        out["occ_logits"][:, 1] = -10.
        out["mask_logits"] = torch.zeros_like(out["mask_logits"])
        out["pred_iou"] = torch.ones_like(out["occ_logits"])
        mid = out["objbank_aux"]["mid"]
        mid["writer_tok"] = mid["live_prompt_proto"][:, :, None, None].expand_as(mid["writer_tok"])
        mid["s_pos_map"] = torch.zeros_like(mid["s_pos_map"])

    with teacher.register_forward_hook(scripted_observations), g.LiveKDBridge(teacher, student, fast=fast) as bridge:
        targets, cold = bridge.teacher_chunk(frames, prompt, valid_frame_mask=valid, valid_objects=objects)
        assert torch.isfinite(targets.occ).all()
        assert cold.global_frame_step.tolist() == [2, 0, 1, 1]
        assert cold.prompt_valid.flatten().tolist() == [True, False, True, True]
        assert cold.recent_valid.sum(1).tolist() == [1, 0, 0, 0]
        assert cold.recent_step[0, -1] == 2
        assert cold.occ_streak.tolist() == [0, 0, 1, 1]

        _, incoming = bridge.teacher_chunk(frames, prompt)
        incoming.drm_valid[:, 0] = True
        incoming.drm_strength[:, 0] = 1.
        before = {k: v.clone() for k, v in vars(incoming).items() if isinstance(v, torch.Tensor)}
        result = bridge(frames, prompt, incoming, valid_frame_mask=valid, valid_objects=objects)
        new = result.next_state
        assert new.global_frame_step.tolist() == [5, 3, 4, 4]
        assert new.drm_age[:, 0].tolist() == [2, 0, 1, 1]
        assert new.recent_step[0, -1] == 5
        assert new.occ_streak.tolist() == [0, 0, 1, 1]
        _, skipped = bridge.teacher_chunk(frames, prompt, incoming, valid_frame_mask=torch.zeros_like(valid))
        for name, old in before.items():
            torch.testing.assert_close(getattr(incoming, name), old)
            torch.testing.assert_close(getattr(new, name)[1], old[1])
            torch.testing.assert_close(getattr(skipped, name), old)


def bank_observations():
    # Every query would admit a positive matching the prompt.
    basis = torch.eye(16)
    mid = dict(live_prompt_proto=basis[0].view(1, 1, -1), live_prompt_valid=torch.ones(1, 1, dtype=torch.bool),
               live_part_protos=basis[1:3].unsqueeze(0), live_part_valid=torch.ones(1, 2, dtype=torch.bool),
               writer_tok=basis[0].expand(1, 4, 2, 2, -1), admit_prob=torch.ones(1, 4),
               s_pos_map=torch.zeros(1, 4, 2, 2))
    return dict(mask_logits=torch.zeros(1, 4, 1, 4, 4), occ_logits=torch.full((1, 4, 1), 10.),
                objbank_aux={"mid": mid})


@requires_bank
@pytest.mark.parametrize("masked", [False, True])
def test_query_writes_purge_recovered_negatives_in_fp32(masked):
    cfg = tiny("pos_drm_presence").config
    out = bank_observations()
    mid = out["objbank_aux"]["mid"]
    mid["live_part_valid"][0, 0] = False
    cold = g._write_bank(cfg, out, None, None)
    mid["live_part_valid"][0, 0] = True
    # Both similarities round to the same BF16 value as the 0.80 cap.
    sims = torch.tensor([.8001, .7999])
    for prefix in ("drm", "prov_neg"):
        getattr(cold, prefix + "_valid")[0, :2] = True
        protos = getattr(cold, prefix + "_protos")
        protos[0, :2, 1] = sims
        protos[0, :2, 3] = (1 - sims.square()).sqrt()
    cold.drm_strength[0, :2] = 1.
    cold.prov_neg_count[0, :2] = 1
    valid = torch.tensor([[[True], [False], [True], [True]]]) if masked else None
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        new = g._write_bank(cfg, out, cold, valid)
    assert new.part_valid.all() and not cold.part_valid[0, 0]
    for prefix in ("drm", "prov_neg"):
        assert getattr(new, prefix + "_valid")[0, :2].tolist() == [False, True]
        assert not getattr(new, prefix + "_protos")[0, 0].count_nonzero()


@requires_bank
@pytest.mark.parametrize("masked", [False, True])
def test_infinite_mask_pixels_skip_admission_but_advance_time(masked):
    out = bank_observations()
    out["mask_logits"][0, 1, 0, 0, 0] = torch.inf
    out["mask_logits"][0, 2, 0, -1, -1] = -torch.inf
    valid = torch.ones_like(out["occ_logits"], dtype=torch.bool) if masked else None
    state = g._write_bank(tiny("pos_bank").config, out, None, valid)
    assert state.global_frame_step.item() == 3
    assert state.recent_step[state.recent_valid].tolist() == [3]
    assert state.long_step[state.long_valid].tolist() == [3]
    assert (out["occ_logits"] == 10.).all()


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_prompt_only_seeds_and_recovers_parts_without_aging(fast):
    teacher = tiny("pos_drm_presence")
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.ones(1, 2, 64, 64)
    valid = torch.tensor([[1, 0, 0, 0]])
    basis = torch.eye(16)

    def scripted_anchors(module, args, out):
        mid = out["objbank_aux"]["mid"]
        mid["live_prompt_proto"] = basis[0].expand(2, 1, -1)
        mid["live_part_protos"] = basis[1:3].expand(2, -1, -1)
        mid["live_prompt_valid"] = torch.ones(2, 1, dtype=torch.bool)
        mid["live_part_valid"] = torch.ones(2, 2, dtype=torch.bool)

    with teacher.register_forward_hook(scripted_anchors), g.LiveKDBridge(teacher, tiny("none"), fast=fast) as bridge:
        result = bridge(frames, prompt, valid_frame_mask=valid)
        cold = result.next_state
        assert result.loss.item() == 0. and not cold.global_frame_step.any()
        assert cold.prompt_valid.all() and cold.part_valid.all()
        torch.testing.assert_close(cold.prompt_proto[:, 0], basis[0].expand(2, -1))

        cold.global_frame_step.fill_(7)
        cold.occ_streak.fill_(3)
        cold.part_valid[:, 0] = False
        cold.immutable_part_protos[:, 0] = cold.slow_part_protos[:, 0] = 0.
        # Slot zero collides with the missing part. Slot one is unrelated.
        for prefix in ("drm", "prov_neg"):
            getattr(cold, prefix + "_valid")[:, :2] = True
            getattr(cold, prefix + "_protos")[:, :2] = basis[[1, 3]]
            getattr(cold, prefix + "_age")[:, :2] = 4
        cold.drm_strength[:, :2] = .75
        cold.prov_neg_count[:, :2] = 2
        cold.prov_neg_centroid[:, :2] = .5
        before = {k: v.clone() for k, v in vars(cold).items() if isinstance(v, torch.Tensor)}
        _, new = bridge.teacher_chunk(frames, prompt, cold, valid_frame_mask=valid,
                                      valid_objects=torch.tensor([[True, False]]))
        assert new.part_valid[:, 0].tolist() == [True, False]
        for parts in (new.immutable_part_protos, new.slow_part_protos):
            torch.testing.assert_close(parts[0, 0], basis[1])
        for name, old in before.items():
            torch.testing.assert_close(getattr(cold, name), old)
            value = getattr(new, name)
            torch.testing.assert_close(value[1], old[1])
            if name.startswith(("drm_", "prov_neg_")):
                assert not value[0, 0].count_nonzero()
                torch.testing.assert_close(value[0, 1:], old[0, 1:])
            elif name not in ("part_valid", "immutable_part_protos", "slow_part_protos"):
                torch.testing.assert_close(value, old)

        # A second track can advance normally in the same batch.
        _, mixed = bridge.teacher_chunk(frames.expand(2, -1, -1, -1, -1), prompt.transpose(0, 1), cold,
                                        valid_frame_mask=torch.tensor([[1, 0, 0, 0], [1, 0, 1, 1]]))
        assert mixed.global_frame_step.tolist() == [7, 9]
        for name in before:
            torch.testing.assert_close(getattr(mixed, name)[0], getattr(new, name)[0])


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_bridge_normalizes_masks_and_rejects_wrong_axes(fast):
    torch.manual_seed(35)
    frames = torch.randn(2, 4, 3, 64, 64)
    prompt = (frames[:, 0, :2] > 0).float()
    valid = torch.tensor([[1., 0., -2., 0.], [0., 3., 0., 1.]])
    objects = torch.tensor([[2, 0], [0, -1]], dtype=torch.int32)
    with g.LiveKDBridge(tiny("pos_bank"), tiny("none").eval(), fast=fast) as bridge:
        result = bridge(frames, prompt, valid_frame_mask=valid, valid_objects=objects)
        clean = frames.masked_fill(~valid.bool()[:, :, None, None, None], 0.)
        pm = prompt.masked_fill(~objects.bool()[:, :, None, None], 0.)
        targets, _ = bridge.teacher_chunk(clean, pm, valid_objects=objects.bool())
        student = bridge.student(clean, pm, valid_objects=objects.bool(), return_aux=False)
        rows = valid.bool()[:, :, None] & objects.bool()[:, None, :]
        expected = g.live_kd_loss(student["mask_logits"], student["occ_logits"], targets, rows, fused=False)
        torch.testing.assert_close(result.loss, expected)
        assert result.next_state.global_frame_step.tolist() == [1, 0, 0, 2]
        def unexpected_forward(*args):
            pytest.fail("mask validation must precede the teacher forward")

        with bridge.teacher.register_forward_pre_hook(unexpected_forward):
            for call in (bridge, bridge.teacher_chunk):
                for bad in (valid.T, valid[:, :1], valid.unsqueeze(-1)):
                    with pytest.raises(ValueError, match="valid_frame_mask"):
                        call(frames, prompt, valid_frame_mask=bad)
                with pytest.raises(ValueError, match="valid_objects"):
                    call(frames, prompt, valid_objects=objects.flatten())
                for name, mask in (("valid_frame_mask", valid), ("valid_objects", objects.float())):
                    for value in (torch.nan, torch.inf, -torch.inf):
                        bad = mask.clone()
                        bad[0, 1] = value
                        with pytest.raises(ValueError, match=f"{name}.*finite"):
                            call(frames, prompt, **{name: bad})


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_nan_padding_and_empty_batches_have_finite_student_gradients(fast):
    torch.manual_seed(36)
    teacher, student = tiny("pos_drm_presence"), tiny("none")
    frames = torch.randn(2, 4, 3, 64, 64)
    prompt = (frames[:, 0, :1] > 0).float()
    valid = torch.tensor([[True, False, True, False], [False, False, False, False]])
    objects = torch.ones(2, 1, dtype=torch.bool)
    with g.LiveKDBridge(teacher, student, fast=fast) as bridge:
        for vf, vo in ((valid, objects), (torch.zeros_like(valid), objects), (valid, torch.zeros_like(objects))):
            student.zero_grad(set_to_none=True)
            keep = vf & vo
            x = frames.masked_fill(~keep[:, :, None, None, None], torch.nan).requires_grad_()
            pm = prompt.masked_fill(~keep.any(1)[:, None, None, None], torch.nan)
            result = bridge(x, pm, valid_frame_mask=vf, valid_objects=vo)
            assert torch.isfinite(result.mask_logits).all() and torch.isfinite(result.occ_logits).all()
            assert torch.isfinite(result.loss)
            result.loss.backward()
            grads = [p.grad for p in student.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(grad).all() for grad in grads)
            assert torch.isfinite(x.grad).all() and not x.grad[~keep].count_nonzero()
            if keep.any():
                assert result.loss > 0 and any(grad.count_nonzero() for grad in grads)
            else:
                assert result.loss.item() == 0.0
                assert all(not grad.count_nonzero() for grad in grads)
                assert not result.next_state.global_frame_step.count_nonzero()


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_reject_noncausal_student_mixers_before_install(fast):
    teacher = tiny("pos_bank")
    student = tiny("none", pattern="AHAG", spatial_temporal_mode="2d_plus_1d_causal")
    student.blocks[-1].mixer.bidirectional = True
    with pytest.raises(ValueError, match="GDN2.*bidirectional"):
        g.LiveKDBridge(teacher, student, fast=fast)
    student.blocks[-1].mixer.bidirectional = False
    student.blocks[1].mixer.causal_temporal = False
    with pytest.raises(ValueError, match="causal Hyena"):
        g.LiveKDBridge(teacher, student, fast=fast)
    student = tiny("none", pattern="AHAG", spatial_temporal_mode="3d")
    with pytest.raises(ValueError, match="Hyena.*3d"):
        g.LiveKDBridge(teacher, student, fast=fast)
    assert teacher.training and all(p.requires_grad for p in teacher.parameters())


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("flag", ["corr_bidir_adj", "use_s8_win_fusion", "use_s8_recmem", "use_cutie_drm", "layer_pattern"])
def test_reject_future_frame_paths_before_install(fast, flag):
    teacher = tiny("pos_bank")
    options = {"pattern": "AYAA"} if flag == "layer_pattern" else {flag: True}
    student = tiny("none", **options)
    # Also reject the live module if its config was reset after construction.
    for value in (getattr(student.config, flag), tuple("AAAA") if flag == "layer_pattern" else False):
        setattr(student.config, flag, value)
        with pytest.raises(ValueError, match=flag):
            g.LiveKDBridge(teacher, student, fast=fast)
        assert teacher.training and all(p.requires_grad for p in teacher.parameters())


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("prefix", ["num_registers", "delta_num_anchors"])
def test_reject_sprint_prefix_before_install(fast, prefix):
    teacher = tiny("pos_bank")
    student = tiny("none", use_sprint_vos=True, **{prefix: 4})
    for reset in (False, True):
        if reset:
            student.config.use_sprint_vos = False
            setattr(student.config, prefix, 0)
        with pytest.raises(ValueError, match="use_sprint_vos.*prefix"):
            g.LiveKDBridge(teacher, student, fast=fast)
        assert teacher.training and all(p.requires_grad for p in teacher.parameters())
    with g.LiveKDBridge(teacher, tiny("none", use_sprint_vos=True), fast=fast):
        pass


@requires_bank
def test_eager_packed_topk_value_residual_requires_layout():
    # Both attention layers follow the midpoint. For a 4x4 grid, 4 pooled
    # tokens + 12 salient tokens have the same length as the full grid.
    student = tiny("none", pattern="HHAA", spatial_temporal_mode="2d_plus_1d_causal",
                   use_value_resid=True, asym_kv_pool=True, asym_kv_min_hw=1,
                   asym_kv_topk_k=12, asym_kv_v0_resid_mode="exact_gather")
    teacher = tiny("pos_bank")
    mixer = student.blocks[-1].mixer
    assert student.blocks[-1].use_value_resid and mixer.asym_kv_topk_k == 12
    if "v0_layout" in inspect.signature(mixer.build_v0_asym_topk).parameters:
        with g.LiveKDBridge(teacher, student, fast=False):
            frames = torch.randn(1, 4, 3, 64, 64)
            assert g._future_leak(student, frames, torch.ones(1, 1, 64, 64)) == 0.
    else:
        for k in (12, 0):
            student.config.asym_kv_topk_k = k
            with pytest.raises(ValueError, match="Top-K.*exact_gather"):
                g.LiveKDBridge(teacher, student, fast=False)
            assert teacher.training and all(p.requires_grad for p in teacher.parameters())


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_reject_disabled_mfbank_causality_before_install(fast):
    teacher, student = tiny("pos_bank"), tiny("none", use_mf_bank=True)
    mid = student.mid_corr_block
    for obj, flag in ((student.config, "mfbank_causal_best"), (mid, "causal_temporal"),
                      (mid.mf_bank, "causal_best"), (mid.mf_bank, "causal_temporal")):
        assert getattr(obj, flag)
        setattr(obj, flag, False)
        with pytest.raises(ValueError, match=flag):
            g.LiveKDBridge(teacher, student, fast=fast)
        assert teacher.training and all(p.requires_grad for p in teacher.parameters())
        setattr(obj, flag, True)


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_reject_shared_teacher_parameters_and_storage(fast):
    teacher, student = tiny("pos_bank"), tiny("none")
    weight = next(p for p in teacher.parameters() if p.numel() > 1 and p.is_contiguous())
    view = torch.nn.Parameter(weight.detach().view(-1)[1:])
    assert view.data_ptr() != weight.data_ptr()
    offset = torch.nn.Parameter(torch.from_dlpack(view.detach()))
    assert offset.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()
    for alias in (weight, torch.nn.Parameter(weight.detach()), view, offset):
        student.alias = alias
        with pytest.raises(ValueError, match="disjoint weights"):
            g.LiveKDBridge(teacher, student, fast=fast)
        assert teacher.training and weight.requires_grad


@pytest.mark.parametrize("teacher_buffer,student_buffer", [(False, False), (False, True), (True, False), (True, True)])
def test_offset_dlpack_storage_overlap(teacher_buffer, student_buffer):
    # Independent storages with different pointers into the same allocation.
    backing = torch.arange(16, dtype=torch.float32)

    def model(view, buffer):
        module = torch.nn.Module()
        alias = torch.from_dlpack(view)
        if buffer:
            module.register_buffer("alias", alias, persistent=False)
        else:
            module.alias = torch.nn.Parameter(alias)
        return module

    teacher = model(backing[4:12], teacher_buffer)
    for start in (0, 8):
        student = model(backing[start:start + 8], student_buffer)
        assert teacher.alias.untyped_storage().data_ptr() != student.alias.untyped_storage().data_ptr()
        with pytest.raises(ValueError, match="disjoint weights"):
            g._validate_disjoint(teacher, student)
    g._validate_disjoint(teacher, model(backing[12:], student_buffer))


@requires_bank
def test_external_phase7_student_requires_causal_ic2():
    from gb300_speedup_lab.walnut_h4k4_lab.phase7_128m_online_distill import build_phase7_student_128m

    student = build_phase7_student_128m("cpu", img_size=64, t_len=4, extra_model_kwargs=dict(
        hyena_backend="pytorch", mfbank_causal_best=True, ic2_causal_proto=False))
    teacher = tiny("pos_bank")
    for config_flag, decoder_flag in ((False, False), (True, False), (False, True)):
        student.config.ic2_causal_proto = config_flag
        student.decoder.iter_corr.ic2_causal_proto = decoder_flag
        for fast in (False, True):
            with pytest.raises(ValueError, match="ic2_causal_proto"):
                g.LiveKDBridge(teacher, student, fast=fast)
            assert teacher.training and next(teacher.parameters()).requires_grad


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_external_prompt_anchors_require_single_object(fast):
    student = tiny("none", delta_num_anchors=4)
    with g.LiveKDBridge(tiny("pos_bank"), student, fast=fast) as bridge:
        with pytest.raises(ValueError, match="K=1"):
            bridge(torch.randn(1, 4, 3, 64, 64), torch.ones(1, 2, 64, 64))
    with pytest.raises(ValueError, match="anchor_tok"):
        g.online_student(student.eval())


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_teacher_prompt_anchors_require_single_object_before_forward(fast):
    teacher = tiny("pos_bank", delta_num_anchors=4)
    frames = torch.randn(1, 4, 3, 64, 64)
    prompt = torch.ones(1, 2, 64, 64)

    def unexpected_forward(*args):
        pytest.fail("anchor geometry must be checked before the teacher forward")

    with g.LiveKDBridge(teacher, tiny("none"), fast=fast) as bridge:
        with teacher.register_forward_pre_hook(unexpected_forward):
            for call in (bridge, bridge.teacher_chunk):
                with pytest.raises(ValueError, match="teacher.*K=1"):
                    call(frames, prompt)
        targets, _ = bridge.teacher_chunk(frames, prompt[:, 0])
        assert targets.mask.shape[:3] == (1, 4, 1)


@requires_bank
def test_real_128m_zero_future_leak_and_bounded_stream():
    torch.manual_seed(73)
    student = g.build_student("cpu", size=64, t_len=4)
    assert 125_000_000 < sum(p.numel() for p in student.parameters()) < 132_000_000
    assert student.config.num_registers == student.config.delta_num_anchors == 0
    assert student.registers is None and student.anchor_tok is None
    x = torch.randn(1, 4, 3, 64, 64, requires_grad=True)
    prompt = (x.detach()[:, 0, :1] > 0).float()
    teacher = tiny("pos_drm_presence")
    with g.LiveKDBridge(teacher, student, fast=False) as bridge:
        assert g._future_leak(student, x, prompt) == 0.
    with g.LiveKDBridge(teacher, student) as bridge:
        report = bridge.guard.report
        assert report["staircase_blocks"] == 4 and report["use_fp8_staircase"]
        assert (report["causal_gdn2_patched"], report["causal_mfbank_patched"], report["causal_ic2_patched"]) == (2, 1, 1)
        assert g._future_leak(student, x, prompt) == 0.
        result = bridge(x, prompt)
        for cut in (1, 2, 3):
            y = x.detach().clone()
            y[:, cut:].normal_(std=8.)
            with torch.no_grad():
                changed = bridge(y, prompt)
            for old, new in ((result.mask_logits, changed.mask_logits), (result.occ_logits, changed.occ_logits)):
                assert torch.equal(old[:, :cut], new[:, :cut])
            assert not torch.equal(result.mask_logits[:, cut:], changed.mask_logits[:, cut:])
        prefix = result.mask_logits[:, :2].mean() + result.occ_logits[:, :2].mean()
        grad, = torch.autograd.grad(prefix, x, retain_graph=True)
        assert grad[:, :2].abs().max() > 0 and grad[:, 2:].abs().max() == 0.
        result.loss.backward()
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in student.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        student.zero_grad(set_to_none=True)
    with closing(g.online_student(student.eval(), capacity=4)) as online:
        outputs = [online.reset(x[:, 0], prompt)]
        for i in range(1, 8):
            out = online.step(x[:, 1 + (i-1) % 3])
            assert torch.isfinite(out["mask_logits"]).all()
            if i <= 3:
                outputs.append(out)
            if i == 4:
                full = online.state_breakdown()
        assert online.state_breakdown() == full and full["fa3d_kv"] > 0
        for name in ("mask_logits", "occ_logits"):
            streamed = torch.cat([out[name] for out in outputs], dim=1)
            torch.testing.assert_close(streamed, getattr(result, name), atol=1e-5, rtol=1e-5)


@requires_bank
@pytest.mark.parametrize("fast", [False, True])
def test_ddp_static_graph(fast):
    from torch.testing._internal.distributed import multi_threaded_pg  # registers socket-free backend

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        teacher = tiny("pos_drm_presence")
        student = g.build_student("cpu", size=64, t_len=4) if fast else tiny("none")
        ddp = torch.nn.parallel.DistributedDataParallel(student, static_graph=True)
        x = torch.randn(1, 4, 3, 64, 64)
        prompt = (x[:, 0, :1] > 0).float()
        optimizer = torch.optim.SGD(ddp.parameters(), lr=1e-4)
        with g.LiveKDBridge(teacher, ddp, fast=fast) as bridge:
            states = [None, None]
            for step in range(3):
                optimizer.zero_grad(set_to_none=True)
                valid = torch.full((1, 4), step != 1, dtype=torch.bool)
                for lane in range(2):
                    x[:, 1:].normal_()
                    padded = torch.full_like(x, torch.nan) if step == 1 else x
                    result = bridge(padded, prompt, states[lane], valid_frame_mask=valid)
                    if step == 1:
                        assert result.loss.item() == 0.0
                    states[lane] = result.next_state
                    (result.loss / 2).backward()
                    assert states[lane].global_frame_step.item() == (3, 3, 6)[step]
                if fast:
                    for head in (student.decoder.iter_corr.pass1_mask_head, student.decoder.iter_corr.unc_head):
                        assert all(p.grad is not None and not p.grad.count_nonzero() for p in head.parameters())
                grad = student.decoder.fuse_s4[1].pw2.weight.grad if fast else next(
                    p.grad for p in student.parameters() if p.grad is not None)
                assert torch.isfinite(grad).all()
                assert bool(grad.count_nonzero()) == (step != 1)
                if step == 1:
                    assert all(p.grad is None or not p.grad.count_nonzero() for p in student.parameters())
                assert all(p.grad is None for p in teacher.parameters())
                optimizer.step()
    finally:
        dist.destroy_process_group()


@requires_bank
def test_invalid_teacher_and_student():
    with pytest.raises(ValueError, match="teacher"):
        g.LiveKDBridge(tiny("none"), tiny("none"))
    with pytest.raises(ValueError, match="causal"):
        g.LiveKDBridge(tiny("pos_bank"), tiny("pos_bank"))


def test_benchmark_matrix(monkeypatch, tmp_path):
    calls = []

    def measure(arm, size, mbs, ga, fast, iterations):
        calls.append((arm, size, mbs, ga, fast, iterations))
        return dict(median_ms=1 if fast else 2)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(g, "_measure", measure)
    monkeypatch.setattr(g, "audit_sm103a", lambda: [])
    assert g.BENCH_JSON == Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g34_pr2c_live_kd_gb300_bench.json")
    path = tmp_path / "report.json"
    report = g.benchmark(path, iterations=3)
    assert report == json.loads(path.read_text())
    assert report["version"] == "v7" and report["stale_sections"] == []
    assert calls == [(arm, s, b, a, fast, 3) for arm in ("a1b", "a1d")
                     for s, b, a in ((512, 4, 1), (1024, 2, 2)) for fast in (False, True)]
    for row in report["comparisons"].values():
        assert set(row) == {"512:16", "1024:16"}
        assert all(r["speedup"] == 2 for r in row.values())
