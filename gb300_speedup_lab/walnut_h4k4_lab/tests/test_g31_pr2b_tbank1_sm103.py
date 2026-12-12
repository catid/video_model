"""Run with walnut_pr2b_src/src on PYTHONPATH and PYTHONDONTWRITEBYTECODE=1."""

import copy
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import g31_pr2b_tbank1_sm103 as g

if (
    importlib.util.find_spec("second_opt") is not None
    and importlib.util.find_spec("second_opt.vos") is not None
    and importlib.util.find_spec("second_opt.vos.object_bank_v1") is not None
):
    from second_opt.vos import graft_harness
    from second_opt.vos import object_bank_v1 as ob
else:
    graft_harness = ob = None

requires_ob = pytest.mark.skipif(ob is None, reason="requires walnut_pr2b_src object_bank_v1")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def clean_install():
    torch.manual_seed(123)
    try:
        yield
    finally:
        g.uninstall_g31_pr2b_tbank1_fastpath()


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


class NoReadback(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func not in (
            torch.ops.aten._local_scalar_dense.default,
            torch.ops.aten.nonzero.default,
            torch.ops.aten.masked_select.default,
        )
        return func(*args, **(kwargs or {}))


def _case(mode, device="cpu", n=None, t=6):
    b, k, h, w = 2, 2, 2, 3
    bk = b * k
    dec = mode == "a2"
    d = 48 if dec else 8
    basis = torch.eye(d, device=device)
    proto = basis[0].expand(bk, 1, d)
    valid = torch.tensor([[1], [1], [1], [0]], device=device, dtype=torch.bool)
    z = torch.zeros(bk, t, h, w, d, device=device)
    z[:, :, :, 0] = basis[0]
    z[:, :, :, 1:] = basis[1]
    z[1, -1] = basis[0]
    z[2] = basis[1]
    scores = torch.ones_like(z[..., 0])
    mask = torch.full((b, t, k, h, w), -100.0, device=device)
    mask[:, :, :, :, 0] = 100.0
    mask[1, 1:] = -100.0
    occ = torch.full((b, t, k), 5.0, device=device)
    occ[0, 1, 0] = -0.5
    out = {
        "writer_tok": z,
        "z_enc": z,
        "s_pos_map": scores,
        "live_prompt_proto": proto,
        "live_prompt_valid": valid,
        "live_part_protos": proto.expand(bk, 2, d),
        "live_part_valid": valid.expand(bk, 2),
        "admit_prob": scores[..., 0, 0],
    }
    return {
        "mode": mode,
        "incoming_state": None,
        "mid_out": None if dec else out,
        "dec_out": out if dec else None,
        "mask_logits": mask,
        "occ_logits": occ,
        "d_bank": d,
        "num_parts": 2,
        "objbank_update_last_n": n,
        "long_slots": 2,
        "prov_neg_slots": 2,
        "drm_slots": 2,
        "recent_slots": 2,
    }


def same_state(actual, expected):
    for name, x in vars(expected).items():
        y = getattr(actual, name)
        if isinstance(x, torch.Tensor):
            assert not y.requires_grad
            torch.testing.assert_close(y, x, atol=0, rtol=0, msg=lambda s, name=name: name + " " + s)
        else:
            assert y == x


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1c", "a1d", "a2"])
@pytest.mark.parametrize("amp", [False, True])
def test_carry(mode, device, amp):
    args = _case(mode, device)
    with torch.amp.autocast(device, dtype=torch.bfloat16, enabled=amp):
        for n in (0, 1, None, 3):
            args["objbank_update_last_n"] = n
            prev = args["incoming_state"]
            before = copy.deepcopy(prev)
            expected = ob.update_object_bank_post_chunk(**args)
            with NoReadback():
                actual = g.update_object_bank_post_chunk(**args)
            same_state(actual, expected)
            if prev is not None:
                same_state(prev, before)
                assert not (
                    graft_harness.collect_tensor_storage_ptrs(prev) & graft_harness.collect_tensor_storage_ptrs(actual)
                )
            args["incoming_state"] = actual
    if mode in ("a1c", "a1d"):
        assert actual.drm_valid[0, 0]
    if mode == "a2":
        assert actual.dec_comp_valid[0].all()


@requires_ob
def test_carry_reacquisition_expiry_and_zero_slots():
    kw = _case("a1d", n=1)
    s = ob.update_object_bank_post_chunk(**kw)
    s.prov_neg_valid.fill_(True)
    s.prov_neg_count.fill_(3)
    s.prov_neg_age[:, 1] = 12
    s.prov_neg_protos[:] = s.prompt_proto
    s.drm_valid.fill_(True)
    s.drm_strength[:, 0] = 0.8
    s.drm_strength[:, 1] = 0.15
    s.drm_protos[:] = s.prompt_proto
    kw["incoming_state"] = s
    actual = g.update_object_bank_post_chunk(**kw)
    same_state(actual, ob.update_object_bank_post_chunk(**kw))
    assert not actual.drm_valid[0].any()
    with graft_harness.suppress_carry_staging_guard():
        same_state(g.update_object_bank_post_chunk(**kw), s)
    kw.update(incoming_state=None, recent_slots=0, long_slots=0, drm_slots=0, prov_neg_slots=0)
    same_state(g.update_object_bank_post_chunk(**kw), ob.update_object_bank_post_chunk(**kw))
    with pytest.raises(ValueError):
        g.update_object_bank_post_chunk(**dict(kw, objbank_update_last_n=6))


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1d", "a2"])
@pytest.mark.parametrize("n", [0, 2])
def test_carry_detaches_forward_ad(mode, n):
    kw = _case(mode, n=n)
    kw["pred_iou"] = torch.ones_like(kw["occ_logits"])
    out = kw["mid_out"] or kw["dec_out"]
    with torch.autograd.forward_ad.dual_level():
        for inputs in (out, kw):
            for key, value in inputs.items():
                if isinstance(value, torch.Tensor) and value.is_floating_point():
                    x = value.clone().requires_grad_()
                    inputs[key] = torch.autograd.forward_ad.make_dual(x, torch.ones_like(x))
        state = g.update_object_bank_post_chunk(**kw)
        same_state(state, ob.update_object_bank_post_chunk(**kw))
        for value in vars(state).values():
            if isinstance(value, torch.Tensor):
                assert torch.autograd.forward_ad.unpack_dual(value).tangent is None


@pytest.mark.parametrize("device", DEVICES)
def test_batched_dots(device, monkeypatch):
    x = torch.randint(-3, 4, (2, 15, 4, 128), device=device).float()
    y = torch.randint(-3, 4, (2, 1, 4, 128), device=device).float()
    expected = (x * y).sum(-1)
    launches = []
    if device == "cuda" and g.triton is not None:
        kernel = g._dots_kernel

        class CountLaunches:
            def __getitem__(self, grid):
                launches.append(grid)
                return kernel[grid]

        monkeypatch.setattr(g, "_dots_kernel", CountLaunches())
    with NoReadback(), torch.autocast(device, dtype=torch.bfloat16):
        actual = g._dots(x, y)
    exact(actual, expected)
    if device == "cuda" and g.triton is not None:
        assert launches == [(expected.numel(),)]


@pytest.mark.parametrize("amp", [False, True])
def test_native_bank_products(amp):
    # Large reductions also exercise BLAS implementations whose reduction
    # changes with matrix height. Include holes and an empty object.
    bank = torch.randn(3, 8, 1024)
    query = torch.randn(3, 4, 1024)
    valid = torch.tensor([[0] * 8, [1, 0, 1, 0, 1, 0, 0, 0], [1] * 8], dtype=torch.bool)
    with torch.autocast("cpu", enabled=amp):
        full = torch.stack([bank[b] @ query[b, 1] for b in range(3)])
        expected = torch.full((3, 4), -torch.inf)
        for b in (1, 2):
            for frame in range(4):
                expected[b, frame] = (bank[b][valid[b]] @ query[b, frame]).amax()
        with NoReadback():
            actual = g._similarity(bank, query[:, 1])
            maximum = g._valid_max(bank, valid, query)
        exact(actual, full)
        exact(maximum, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("amp", [False, True])
def test_native_frame_projections(device, amp):
    weights = torch.randn(3, 4, 257, device=device)
    features = torch.randn(3, 4, 257, 48, device=device)
    coords = torch.randn(257, 2, device=device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        for matrix in (features, coords):
            actual = g._pool(weights, matrix)
            for t in range(4):
                for b in range(3):
                    src = matrix[b, t] if matrix.ndim == 4 else matrix
                    exact(actual[b, t], (weights[b, t][None] @ src)[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_peak_infinite_gradient(device, weighted):
    x = torch.tensor([[[0.5, 0.5, 0.25, 0.0, 2.0]]], device=device, requires_grad=True)
    valid = torch.tensor([[True, True, True, False, False]], device=device)
    w = torch.ones_like(valid, dtype=torch.float32, requires_grad=True) if weighted else None
    inputs = (x, w) if weighted else (x,)
    for value in (torch.inf, -torch.inf, torch.nan):
        grad = torch.full((1, 1), value, device=device)
        expected = torch.autograd.grad(g._peak_torch(x, valid, w), inputs, grad)
        actual = torch.autograd.grad(g._peak(x, valid, w), inputs, grad)
        exact(actual, expected)


@requires_ob
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1d", "a2"])
def test_projection_carry(mode, amp):
    # Multiple objects, frames and distinct strided part weights. Use native
    # bank widths and nonuniform fractional masks so rounding reaches state.
    kw = _case(mode, n=3)
    out = kw["mid_out"] or kw["dec_out"]
    d = 48 if mode == "a2" else 128
    kw.update(d_bank=d, num_parts=4, long_slots=8, mask_logits=torch.randn(2, 6, 2, 5, 13))
    kw["occ_logits"].fill_(5.0)
    proto = torch.eye(d)[0].expand(4, 1, d)
    parts = torch.nn.functional.normalize(proto + 0.01 * torch.randn(4, 4, d), dim=-1)
    z = torch.randn(4, 6, 5, 13, d)
    z[..., 0] += 5.0
    out.update(
        z_enc=z,
        writer_tok=z,
        s_pos_map=torch.rand(4, 6, 5, 13),
        live_prompt_proto=proto,
        live_part_protos=parts,
        live_part_valid=torch.ones(4, 4, dtype=torch.bool),
    )
    kw["max_anchor_sim_cap"] = 1.0
    with torch.autocast("cpu", enabled=amp):
        expected = ob.update_object_bank_post_chunk(**kw)
        with NoReadback():
            actual = g.update_object_bank_post_chunk(**kw)
        same_state(actual, expected)
    if mode == "a1a":
        assert not torch.equal(actual.slow_part_protos, parts)
    elif mode == "a2":
        assert actual.dec_comp_valid.any()
    else:
        assert actual.recent_valid.any()


@requires_ob
def test_drm_prompt_dot_at_similarity_cap():
    kw = _case("a1d", n=2, t=3)
    out = kw["mid_out"]
    kw["mask_logits"].fill_(-100.0)
    out["live_part_valid"] = torch.zeros_like(out["live_part_valid"])
    out["live_prompt_proto"] = torch.full_like(out["live_prompt_proto"], 8**-0.5)
    # Cosine 16 / sqrt(8 * 50). FP32 dot and sum of products can
    # round to opposite sides of the cap. Repeat to exercise promotion.
    z = out["writer_tok"].zero_()
    z[:, :, 0, 1] = torch.tensor([5, 1, 2, 3, 1, 3, 1, 0])
    candidate = z[0, 0, 0, 1]
    score = torch.dot(candidate / candidate.norm(), out["live_prompt_proto"][0, 0])
    expected = ob.update_object_bank_post_chunk(**kw)
    assert expected.drm_valid[0, 0].item() == (score.item() <= 0.80)
    with NoReadback():
        actual = g.update_object_bank_post_chunk(**kw)
    same_state(actual, expected)


@requires_ob
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize(
    "threshold, direction",
    [
        (0.70, [1, -3, 0, 1, 3, -2, 3, -1]),
        (0.72, [-3, 2, 1, 3, 1, -3, -2, 0]),
        (0.76, [3, -1, -3, 3, -3, -3, 0, -3]),
        (0.80, [-3, 2, 1, -2, 1, 1, -1, 1]),
        (0.84, [0, 3, 0, -1, -1, 1, -3, -1]),
        (0.94, [2, 2, -2, -3, -3, 3, 0, -3]),
    ],
)
def test_carry_at_similarity_threshold(threshold, direction, amp):
    # Construct a unit vector at the desired cosine to the all-ones candidate.
    # These directions expose rounding differences between dot, sum and bmm.
    candidate = torch.full((8,), 8**-0.5)
    v = torch.tensor(direction, dtype=torch.float32)
    v = v - v.mean()
    proto = threshold * candidate + (1 - threshold**2) ** 0.5 * (v / v.norm())
    kw = _case("a1a" if threshold == 0.70 else "a1d", n=0)
    s = kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    kw["objbank_update_last_n"] = 1
    kw["mask_logits"].fill_(-100.0)
    z = kw["mid_out"]["writer_tok"].zero_()
    z[:, -1, 0, 0] = 1.0
    if threshold in (0.70, 0.72, 0.94):
        kw["mask_logits"][:, -1, :, 0, 0] = 100.0
        s.prompt_proto[:] = candidate
    if threshold in (0.70, 0.80):
        s.immutable_part_protos[:] = proto
    elif threshold in (0.72, 0.84):
        if threshold == 0.72:
            z[:, -1, 0, 1] = proto
        s.drm_valid[:, 0] = True
        s.drm_strength[:, 0] = 1.0
        s.drm_protos[:, 0] = proto
    elif threshold == 0.76:
        s.prov_neg_valid[:, 0] = True
        s.prov_neg_count[:, 0] = 1
        s.prov_neg_protos[:, 0] = proto
    elif threshold == 0.94:
        s.long_valid[:, 0] = True
        s.long_step[:, 0] = -4
        s.long_protos[:, 0] = proto
    with torch.autocast("cpu", enabled=amp):
        with NoReadback():
            actual = g.update_object_bank_post_chunk(**kw)
        same_state(actual, ob.update_object_bank_post_chunk(**kw))


@requires_ob
@pytest.mark.parametrize("hw", [(0, 4), (4, 0)])
def test_no_pixels_without_ignore_mask(hw):
    mask = torch.empty(1, 2, 1, *hw)
    logits = torch.ones(1, 2, requires_grad=True)
    aux = {"dec": {"admit_logit": logits, "aux_presence_logit": logits}}
    kwargs = {"mask_logits": mask, "target_masks": mask}
    loss, metrics = g.compute_objbank_writer_aux_loss(aux, **kwargs)
    exact((loss, metrics), ob.compute_objbank_writer_aux_loss(aux, **kwargs))
    assert loss.item() == 0.0
    loss.backward()
    exact(logits.grad, torch.zeros_like(logits))


@requires_ob
def test_presence_noncontiguous_valid_objects():
    head = ob.DecoupledPresenceHead(8, hidden_dim=8)
    valid = torch.tensor([[True, False], [True, True]]).T
    args = {
        "taps": [torch.randn(2, 3, 2, 3, 8)],
        "f8": None,
        "f4": None,
        "logits_full": None,
        "occ_logits": torch.randn(4, 3, 1),
        "prompt_mask": None,
        "B": 2,
        "K": 2,
        "T": 3,
        "out_hw": (4, 6),
        "valid_objects": valid,
    }
    exact(g._presence(head, **args), head(**args))


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [0, 1, 5, 19, 33])
@pytest.mark.parametrize("amp", [False, True])
def test_margin(device, size, amp):
    z = torch.randn(3, 8, 11, device=device).transpose(-1, -2)
    z[1, 0] = torch.nan
    z[1, 1] = torch.inf
    z[2, 0] = 0
    p = torch.randn(3, 8, size, device=device).transpose(1, 2)
    if size >= 2:
        p[:, 1] = p[:, 0]
    v = torch.ones(3, size, dtype=torch.bool, device=device)
    v[0] = False
    w = torch.rand(3, size, device=device)
    args = [a.requires_grad_() for a in (z, p, p.clone(), w)]

    def run(fn):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            out = fn(args[0], args[1], v, args[2], v, w, tau=9.0)
            loss = sum((i + 0.75) * a.sum() for i, a in enumerate(out))
        assert all(a.isfinite().all() for a in out)
        return out, torch.autograd.grad(loss, args, allow_unused=True)

    exact(run(g.compute_finite_spherical_margin), run(ob.compute_finite_spherical_margin))


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("case", ["visible", "absent", "ignored", "empty_prompt"])
def test_end_to_end_branches(device, mode, case):
    b, k, t = 1, 2, 3
    bk = b * k

    def rand(*shape):
        return torch.randn(*shape, device=device).requires_grad_()

    mid = ob.RevisedTBank1MidBranch(8, mode=mode, d_bank=8, num_parts=2) if mode != "a2" else None
    dec = (
        ob.DecoupledPresenceHead(8, hidden_dim=8)
        if mode == "a1d"
        else ob.DecoderCompIC2Branch(8, 8, hidden_dim=8)
        if mode == "a2"
        else None
    )
    modules = torch.nn.ModuleList([m for m in (mid, dec) if m is not None]).to(device)
    with torch.no_grad():
        for name, param in modules.named_parameters():
            if "out.weight" in name:
                param.normal_(std=0.02)
    x = rand(bk, t, 3, 2, 8).transpose(2, 3)
    tap = rand(b, t, 3, 2, 8).transpose(2, 3)
    f4, f8 = rand(bk * t, 8, 3, 2).transpose(-1, -2), rand(bk * t, 8, 1, 2)
    mask = rand(bk * t, 1, 6, 4).transpose(-1, -2)
    occ, prompt = rand(bk, t, 1), torch.rand(bk, 1, 4, 6, device=device)
    target = torch.rand(b, t, k, 4, 6, device=device)
    target[:, 1] = 0
    if case == "absent":
        target.zero_()
    if case == "empty_prompt":
        prompt.zero_()
    ignore = torch.full((b, t, 1, 4, 6), case == "ignored", dtype=torch.bool, device=device)
    valid = torch.tensor([[True, False]], device=device)
    state = ob.make_empty_object_bank_state(bk, mode=mode, d_bank=8, num_parts=2, device=device)
    state.occ_streak.fill_(3)
    state.drm_valid[:, 0] = True
    state.drm_protos[:, 0].normal_()
    state.drm_strength[:, 0] = 0.7
    inputs = [x, tap, f4, f8, mask, occ, *modules.parameters()]

    def run():
        with torch.autocast(device, dtype=torch.bfloat16):
            m = (
                None
                if mid is None
                else mid(
                    x,
                    prompt,
                    p_mid=x[..., 0].sigmoid(),
                    conf=occ[..., 0],
                    log_g=x[..., 1],
                    bank_state=state,
                    valid_objects=valid,
                )
            )
            d = (
                None
                if dec is None
                else dec(
                    taps=[tap],
                    f4=f4,
                    f8=f8,
                    logits_full=mask,
                    occ_logits=occ,
                    prompt_mask=prompt,
                    B=b,
                    K=k,
                    T=t,
                    out_hw=(4, 6),
                    objbank_mid_out=m,
                    bank_state=state,
                    valid_objects=valid,
                )
            )
            logit = (mask if d is None else d["logits_full"]).reshape(b, k, t, 4, 6).transpose(1, 2)
            loss, metrics = ob.compute_objbank_writer_aux_loss(
                {"mid": m, "dec": d},
                mask_logits=logit,
                target_masks=target,
                ignore_pixel_mask=ignore,
                valid_objects=valid,
                distractor_mask=1.0 - target[:, :, :1],
            )
            # Exercise all differentiable returns, including the normally zero residuals.
            total = loss
            for group in (m, d):
                for value in (group or {}).values():
                    if value.requires_grad:
                        total = total + value.square().mean()
        return (m, d, loss, metrics), torch.autograd.grad(total, inputs, allow_unused=True)

    expected = run()
    g.install_g31_pr2b_tbank1_fastpath(modules)
    actual = run()
    exact(actual[0], expected[0])
    tol = {"rtol": 1e-5, "atol": 1e-6} if device == "cuda" else {"rtol": 0, "atol": 0}
    for name, actual_grad, expected_grad in zip(
        ["x", "tap", "f4", "f8", "mask", "occ", *dict(modules.named_parameters())], actual[1], expected[1]
    ):
        torch.testing.assert_close(actual_grad, expected_grad, **tol, msg=lambda s, name=name: name + " " + s)


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1d", "a2"])
@pytest.mark.parametrize("amp", [False, True])
def test_fractional_carry(mode, amp):
    kw = _case(mode)
    out = kw["mid_out"] or kw["dec_out"]
    z = torch.randn_like(out["writer_tok"]) * 0.5
    z[..., 0] += 1
    out.update(z_enc=z, writer_tok=z, s_pos_map=torch.rand_like(z[..., 0]))
    kw["mask_logits"].normal_()
    kw["occ_logits"].fill_(4)
    with torch.autocast("cpu", enabled=amp):
        same_state(g.update_object_bank_post_chunk(**kw), ob.update_object_bank_post_chunk(**kw))


@requires_ob
def test_lifecycle():
    original = (
        ob.update_object_bank_post_chunk,
        ob.compute_finite_spherical_margin,
        ob.compute_objbank_writer_aux_loss,
        ob.RevisedTBank1MidBranch._safe_sink_cross_attention,
        ob.DecoupledPresenceHead.forward,
        ob.DecoderCompIC2Branch.forward,
        ob._safe_l2_norm_fp32,
    )
    assert not g.g31_pr2b_status()["installed"]
    status = g.install_g31_pr2b_tbank1_fastpath()
    assert status["active"] and status == g.install_g31_pr2b_tbank1_fastpath()
    assert ob.compute_objbank_writer_aux_loss is g.compute_objbank_writer_aux_loss
    assert not g.uninstall_g31_pr2b_tbank1_fastpath()["installed"]
    assert not g.uninstall_g31_pr2b_tbank1_fastpath()["installed"]
    assert original == (
        ob.update_object_bank_post_chunk,
        ob.compute_finite_spherical_margin,
        ob.compute_objbank_writer_aux_loss,
        ob.RevisedTBank1MidBranch._safe_sink_cross_attention,
        ob.DecoupledPresenceHead.forward,
        ob.DecoderCompIC2Branch.forward,
        ob._safe_l2_norm_fp32,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_opcheck(device):
    x = torch.randn(2, 5, 7, device=device).transpose(1, 2).requires_grad_()
    w = torch.rand(2, 5, device=device, requires_grad=True)
    v = w > 0.25
    y = g._peak(x, v, w).detach()
    low = x.detach().bfloat16()
    cases = [
        ("peak", (x, v, w)),
        ("peak", (x, v, None)),
        ("peak", (low, v, w)),
        ("peak_grad", (x.detach(), v, w.detach(), y, torch.randn_like(y))),
        ("peak_grad", (low, v, w.detach(), y, y.bfloat16())),
        ("peak_grad", (x.detach(), v, None, y, y.bfloat16())),
        ("clean", (x, True)),
        ("clean", (x.to(torch.bfloat16), False)),
        ("refine", (x[:, None], x[:, None].clone(), torch.rand(2, 7, 7, 5, device=device, requires_grad=True))),
        ("refine", (low[:, None], x[:, None], torch.rand(2, 7, 7, 5, device=device))),
        ("spatial_peak", (x[:, None],)),
        ("dots", (x.detach(), w.detach()[:, None])),
        ("attention_mask", (x[:, None], v, 0.25, False)),
        ("iou_terms", (x.detach(), torch.rand_like(x), torch.ones_like(x))),
        ("iou_terms", (low, torch.rand_like(x), torch.ones_like(low))),
    ]
    for name, args in cases:
        op = getattr(torch.ops.g31_tbank1, name).default
        for key in ("AutocastCUDA", "AutocastCPU", "Meta"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key("g31_tbank1::" + name, key)
        result = torch.library.opcheck(
            op,
            args,
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor", "test_aot_dispatch_dynamic"),
        )
        assert set(result.values()) == {"SUCCESS"}


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
def test_fullgraph_carry(mode):
    kw = _case(mode, n=1, t=3)
    kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    expected = ob.update_object_bank_post_chunk(**kw)
    fn = torch.compile(g._update_object_bank_post_chunk, fullgraph=True, backend="eager")
    same_state(fn(replay=False, **kw), expected)
    same_state(fn(replay=True, **kw), kw["incoming_state"])


@requires_ob
def test_compiled_carry_rechecks_replay():
    kw = _case("a1d", n=1, t=3)
    state = kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    expected = ob.update_object_bank_post_chunk(**kw)
    fn = torch.compile(g.update_object_bank_post_chunk, backend="eager")
    same_state(fn(**kw), expected)
    with graft_harness.suppress_carry_staging_guard():
        same_state(fn(**kw), state)

    replay = []
    x = torch.ones((), requires_grad=True)
    x.register_hook(lambda grad: replay.append(fn(**kw)))
    x.square().backward()
    same_state(replay[0], state)
    assert not (graft_harness.collect_tensor_storage_ptrs(state) & graft_harness.collect_tensor_storage_ptrs(replay[0]))
    same_state(fn(**kw), expected)


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
def test_fullgraph_training(device):
    module = ob.RevisedTBank1MidBranch(8, d_bank=8, num_parts=2).to(device)
    x = torch.randn(2, 3, 2, 3, 8, device=device, requires_grad=True)
    y = torch.rand(2, 3, 1, 4, 6, device=device)

    def train(x, y):
        mid = module(x, y[:, 0])
        loss, _ = ob.compute_objbank_writer_aux_loss({"mid": mid}, mask_logits=y, target_masks=y)
        return loss + mid["hidden_bank"].mean()

    def run(fn):
        loss = fn(x, y)
        return loss, torch.autograd.grad(loss, (x, *module.parameters()), allow_unused=True)

    expected = run(train)
    g.install_g31_pr2b_tbank1_fastpath()
    exact(run(torch.compile(train, fullgraph=True, backend="aot_eager")), expected)


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d"])
def test_ddp_static_graph(mode):
    if dist.is_initialized():
        pytest.skip("requires an isolated process group")
    # The fake transport runs the real DDP reducer without binding a TCP socket.
    backend = os.environ.get("G31_DDP_BACKEND", "fake")
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        module = ob.RevisedTBank1MidBranch(8, mode=mode, d_bank=8, num_parts=2)
        g.install_g31_pr2b_tbank1_fastpath(module)
        ddp = torch.nn.parallel.DistributedDataParallel(module, static_graph=True)
        if backend == "fake":

            def identity(state, bucket):
                done = torch.futures.Future()
                done.set_result(bucket.buffer())
                return done

            ddp.register_comm_hook(None, identity)
        x = torch.randn(2, 3, 2, 3, 8)
        roles = [module.role_pos, module.role_neg] if module.enable_drm_bank else [module.role_pos]
        state = None
        for value in (0.0, 1.0, 0.0):
            ddp.zero_grad(set_to_none=True)
            out = ddp(x, torch.full((2, 1, 4, 6), value), bank_state=state)
            (out["hidden_bank"].sum() + out["delta_x_bk"].sum()).backward()
            assert torch.isfinite(module.encoder_proj.weight.grad).all()
            for role in roles:
                assert torch.isfinite(role.grad).all()
                if state is None:
                    exact(role.grad, torch.zeros_like(role))
                else:
                    assert role.grad.count_nonzero()
            state = ob.update_object_bank_post_chunk(
                mode=mode,
                incoming_state=state,
                mid_out=out,
                dec_out=None,
                mask_logits=torch.zeros(2, 3, 1, 4, 6),
                occ_logits=torch.ones(2, 3, 1),
                d_bank=8,
                num_parts=2,
            )
            assert state.initialized
            # Give each enabled role a live slot on the next step.
            state.recent_valid[:, 0] = True
            if module.enable_drm_bank:
                state.drm_valid[:, 0] = True
                state.drm_strength[:, 0] = 1.0
    finally:
        dist.destroy_process_group()


def test_ptx(monkeypatch):
    if g.triton is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("requires the Triton compiler")
    if not (Path(g.triton.__file__).parent / "backends/nvidia/bin/ptxas-blackwell").is_file():
        pytest.skip("Blackwell assembler unavailable")
    with tempfile.TemporaryDirectory() as directory:
        monkeypatch.setenv("TRITON_CACHE_DIR", directory)
        monkeypatch.setattr(g.triton.knobs.cache, "dir", directory)
        rows = g.audit_sm103a()
    assert {"_dots_kernel", "_drm_kernel", "_decoder_kernel"} <= {row["kernel"] for row in rows}
    assert rows and all(row["stack"] == row["spill_loads"] == row["spill_stores"] == 0 for row in rows)


@requires_ob
@pytest.mark.parametrize("kind", ["a1d", "a2"])
@pytest.mark.parametrize("k", [1, 2])
def test_head_fullgraph(kind, k):
    t = 3
    if kind == "a1d":
        head = ob.DecoupledPresenceHead(8, hidden_dim=8)
    else:
        head = ob.DecoderCompIC2Branch(8, 8, hidden_dim=8).to(memory_format=torch.channels_last)
    x = torch.randn(k * t, 8, 4, 6).contiguous(memory_format=torch.channels_last).requires_grad_()
    tap = torch.randn(1, t, 2, 3, 8, requires_grad=True)
    params = {
        "taps": [tap],
        "f8": x[:, :, ::2, ::2],
        "f4": x,
        "logits_full": torch.randn(k * t, 1, 8, 12),
        "occ_logits": torch.randn(k, t, 1),
        "prompt_mask": torch.rand(k, 1, 8, 12) if k == 1 else None,
        "B": 1,
        "T": t,
        "K": k,
        "out_hw": (8, 12),
    }

    def run(fn):
        out = fn(**params)
        total = sum(v.square().mean() for v in out.values() if v.requires_grad)
        return out, torch.autograd.grad(total, (x, tap, *head.parameters()), allow_unused=True)

    expected = run(head)
    g.install_g31_pr2b_tbank1_fastpath(head)
    exact(run(torch.compile(head, fullgraph=True, backend="eager")), expected)


def _check_drm_kernel():
    # Reinforcement, promotion with ties, expiry + reuse, cancellation and
    # an observation with an entirely empty confirmed bank.
    b, m, p, d = 6, 8, 6, 37
    neg, pos = torch.eye(d)[:2, None].expand(-1, b, -1).contiguous()
    state = SimpleNamespace(
        drm_protos=torch.zeros(b, m, d),
        drm_valid=torch.ones(b, m, dtype=torch.bool),
        drm_strength=torch.ones(b, m),
        drm_age=torch.full((b, m), 3, dtype=torch.int32),
        prov_neg_protos=torch.zeros(b, p, d),
        prov_neg_valid=torch.ones(b, p, dtype=torch.bool),
        prov_neg_count=torch.ones(b, p, dtype=torch.int32),
        prov_neg_age=torch.full((b, p), 5, dtype=torch.int32),
        prov_neg_centroid=torch.zeros(b, p, 2),
    )
    state.drm_protos[0, :2, 0] = 0.9
    state.drm_strength[:, 1:3] = 0.5
    state.prov_neg_protos[1, 2:4, 0] = 0.8
    state.prov_neg_age[2, 3] = 12
    state.drm_strength[2, 0] = 0.15
    state.prov_neg_protos[3, 2, 1] = state.drm_protos[3, 3, 1] = 1.0
    state.drm_valid[4] = False
    state.drm_protos[5, 0, 0] = 0.84
    expected = copy.deepcopy(state)
    for step in range(3):
        mine = torch.tensor([True, True, True, step > 0, True, True])
        args = (pos, torch.ones(b, dtype=torch.bool), 0.72, 0.96, 12, neg, torch.full((b, 2), step * 0.125), mine, 2)
        g._negative_step(expected, *args)
        g._launch_drm(state, *args)
        same_state(state, expected)


def _check_decoder_kernel():
    b, t, m, d = 3, 11, 4, 48
    bank, strength = torch.randn(b, m, d), torch.rand(b, m)
    live = strength >= 0.15
    strength[1].fill_(0.5)
    live[1].fill_(True)
    cand = torch.randn(b, t, d)
    keep = torch.rand(b, t) > 0.4
    keep[0].fill_(False)
    expected = bank.clone(), strength.clone(), live.clone()
    g._decoder_kernel[(b,)](bank, strength, live, cand, keep, t, m, d, 0.96, num_warps=1)
    out, costs, valid = expected
    for frame in range(t):
        costs.mul_(0.96)
        valid &= costs >= 0.15
        for obj in range(b):
            if keep[obj, frame]:
                slot = costs[obj].masked_fill(~valid[obj], -torch.inf).argmin()
                out[obj, slot] = cand[obj, frame]
                costs[obj, slot] = 1.0
                valid[obj, slot] = True
    exact((bank, strength, live), expected)


def test_triton_interpreter():
    if g.triton is None:
        pytest.skip("requires Triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        # The interpreter must be enabled before the decorators are evaluated.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                f"{__file__}::test_triton_interpreter",
            ],
            check=True,
            env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return
    # Run the actual JIT bodies, including masked tails, on CPU-only builders.
    _check_drm_kernel()
    _check_decoder_kernel()
    for width in (8, 48, 128, 157):
        a = torch.randint(-4, 5, (2, 3, 4, width * 2)).float()[..., ::2]
        b = torch.randint(-4, 5, (2, 1, 4, width)).float()
        exact(g._launch_dots(*torch.broadcast_tensors(a, b)), g._dots(a, b))
        exact(g._launch_dots(*torch.broadcast_tensors(a[:, :, 0], b[:, :, 0])), g._dots(a[:, :, 0], b[:, :, 0]))
    x = torch.randn(3, 13, 19)
    v = torch.rand(3, 19) > 0.4
    v[0] = False
    w = torch.rand(3, 19)
    v[1, :2] = torch.tensor([True, False])
    x[1, 0, 0] = x[1, 1, 1] = torch.nan
    w[2, 0] = torch.nan
    v[2, 0] = True
    y, dy, dx = torch.empty(3, 13), torch.randn(3, 13), torch.empty_like(x)
    dy[1, 2:5] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    dy[0, 0] = torch.inf
    v[1, 2] = True
    x[1, 2, :3] = torch.tensor([0.75, 0.0, -0.5])
    for weighted in (True, False):
        weights = w if weighted else None
        for backward in (False, True):
            g._peak_kernel[(2, 3)](x, v, w, y, dy, dx, 13, 19, weighted, backward, 32, num_warps=1)
        exact(y, g._peak(x, v, weights))
        exact(dx, g._peak_grad(x, v, weights, y, dy))
    for backward in (False, True):
        g._attention_kernel[(1, 3)](x, v, dx, 13 * 19, 19, 0.125, backward)
        exact(dx[:, None], g._attention_mask(x[:, None], v, 0.125, backward))
    proj = torch.randn(2, 3, 135, 19)
    proj[:, :, ::5, :3] = 12.0
    best = torch.empty(2, 3, 19)
    ties = torch.empty_like(best, dtype=torch.int32)
    g._spatial_peak_kernel[(2, 6)](proj, best, ties, 135, 19)
    exact((best, ties), g._spatial_peak(proj))
    a, b = torch.empty_like(x), torch.empty_like(x)
    target = (x > 0).float()
    valid = (x < 0.6).float()
    g._iou_kernel[(3,)](x, target, valid, a, b, x.numel())
    exact((a, b), g._iou_terms(x, target, valid))
    x[0, 0, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan])
    for clip in (False, True):
        g._clean_kernel[(3,)](x, a, x.numel(), clip)
        exact(a, g._clean(x, clip))
    for layout in [torch.channels_last, torch.contiguous_format]:
        features = torch.randn(3, 8, 4, 6).contiguous(memory_format=layout)
        writer = torch.randn(3, 8, 4, 6)
        cues = torch.randn(3, 7, 4, 6)
        result = torch.empty(3, 15, 4, 6)
        g._refine_kernel[(5,)](
            features, writer, cues, result, result.numel(), 8, 24, features.stride(3), features.stride(1), 1, 24
        )
        exact(result, g._refine(features, writer, cues))
