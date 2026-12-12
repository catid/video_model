"""G36 CPU contracts, offline sm_103a audit, interpreter and optional device parity."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import (
    g36_pr2d_fused_writer_and_aux_loss_sm103 as g,
)
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import (
    NoReadback,
    _case,
    exact,
    same_state,
)

ob = g.bank
modern = pytest.mark.skipif(not g.g32._PR2C, reason="PR-2C/D/E required")
pr2d = pytest.mark.skipif(not g._PR2D, reason="PR-2D required")
pr2e = pytest.mark.skipif(not g._PR2E, reason="PR-2E required")
devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def reset():
    torch.manual_seed(36)
    try:
        yield
    finally:
        g.uninstall_g36_pr2d_full_stack()
        g.g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()


def test_artifact():
    assert (
        g._sha(g.__file__)
        == "67f090936ed4726c04ff88518de4a419cb71d252b85ed3b091705595e3fd9bec"
    )


def test_install():
    with pytest.raises(TypeError):
        g.install_g36_pr2d_full_stack(object())
    if not g.g32._PR2C:
        assert not g.install_g36_pr2d_full_stack()["installed"]
        assert not g.g35.g35_status()["installed"]
        return
    before = (
        ob.update_object_bank_post_chunk,
        ob.compute_objbank_writer_aux_loss,
        g.g32._mid_write,
    )
    status = g.install_g36_pr2d_full_stack()
    assert status["active"] and status["stack"][-2:] == (g.g35._WAVE, g._WAVE)
    assert g.g35.g35_status()["active"] and g.g32.g32_status()["active"]
    assert g.g32.base.g31_pr2b_status()["active"]
    assert g.install_g36_pr2d_full_stack() == status
    assert not g.uninstall_g36_pr2d_full_stack()["installed"]
    assert not g.g35.g35_status()["installed"]
    assert (
        ob.update_object_bank_post_chunk,
        ob.compute_objbank_writer_aux_loss,
        g.g32._mid_write,
    ) == before


@modern
def test_borrow_drift_and_rollback():
    g.g35.install_g35_pr2c_full_stack()
    parent = g.g35.g35_status()
    g.install_g36_pr2d_full_stack()
    g.uninstall_g36_pr2d_full_stack()
    assert parent == g.g35.g35_status()
    assert g.g32._bf16 is g._bf16_reference
    assert ob.compute_objbank_writer_aux_loss is g.g35.compute_objbank_writer_aux_loss
    g.install_g36_pr2d_full_stack()
    other = object()
    try:
        g.g32._parts_write = other
        assert not g.g36_status()["active"]
        with pytest.raises(RuntimeError):
            g.install_g36_pr2d_full_stack()
        g.uninstall_g36_pr2d_full_stack()
        assert g.g32._parts_write is other
        with pytest.raises(RuntimeError):
            g.install_g36_pr2d_full_stack()
        assert not g.g36_status()["installed"] and g.g32._mid_write is g._mid_reference
    finally:
        g.g32._parts_write = g._parts_reference


@modern
@pytest.mark.skipif(g.triton is None, reason="G29 requires Triton")
def test_external_kv_guard_and_restore():
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_400m_sub900_hyena_conv_attn_sm103 as g29,
    )

    g.g35.install_g35_pr2c_full_stack()
    parent = g29._require_causal_mask
    g.install_g36_pr2e_master_stack()
    module = SimpleNamespace(is_causal=True)
    kv = (torch.empty(1, 7), torch.empty(1, 7))
    kv[1]._topk_geometry = ((4, 2, 2), 0, 2, 0)
    kw = {"external_kv": kv, "attn_mask": torch.ones(1, 1, 1, 7, dtype=torch.bool)}
    if g._PR2E:
        # Only V still has producer metadata. Native PR-2E handles this case.
        g29._require_causal_mask(module, 16, 7, kw)
    else:
        assert g29._require_causal_mask is parent
        with pytest.raises(ValueError, match="trailing shape"):
            g29._require_causal_mask(module, 16, 7, kw)
    with pytest.raises(ValueError, match="trailing shape"):
        g29._require_causal_mask(module, 16, 7, {})
    g.uninstall_g36_pr2e_master_stack()
    assert g29._require_causal_mask is parent
    assert g.g35.g35_status()["active"]


@modern
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1c", "a1d", "a2"])
def test_carry(device, mode):
    kw = _case(mode, device=device, n=0)
    initial = ob.update_object_bank_post_chunk(**kw)
    initial.prov_pos_protos.fill_(7.0)
    initial.prov_pos_valid.fill_(True)
    initial.global_frame_step.fill_(2**34)
    kw["incoming_state"] = initial
    if g._PR2D:
        kw["mask_logits"][0, -1, 0, 0, 0] = torch.inf
    kw["occ_logits"][0, -2, 1] = torch.nan
    kw["objbank_update_last_n"] = 4
    original = copy.deepcopy(initial)
    want = ob.update_object_bank_post_chunk(**kw)
    g.install_g36_pr2d_full_stack()
    with NoReadback(), torch.autocast(device, dtype=torch.bfloat16):
        got = ob.update_object_bank_post_chunk(**kw)
        replay = g.g32._update_object_bank_post_chunk(replay=True, **kw)
    same_state(initial, original)
    same_state(replay, original)
    same_state(got, want)
    assert got.prov_pos_protos.data_ptr() != initial.prov_pos_protos.data_ptr()


@pr2d
def test_recovery_and_prompt_only():
    kw = _case("a1d", n=0)
    s = ob.update_object_bank_post_chunk(**kw)
    s.part_valid[:, 1] = False
    kw["mid_out"]["live_part_protos"] = torch.eye(8)[1:3].expand(4, 2, 8)
    for prefix in ("drm", "prov_neg"):
        getattr(s, prefix + "_valid")[:, 0] = True
        getattr(s, prefix + "_protos")[:, 0] = torch.eye(8)[2]
    s.drm_strength.fill_(1)
    s.prov_neg_count.fill_(2)
    kw["incoming_state"] = s
    want = ob.update_object_bank_post_chunk(**kw)
    g.install_g36_pr2d_full_stack()
    with NoReadback():
        got = ob.update_object_bank_post_chunk(**kw)
    same_state(got, want)
    assert not got.prov_neg_valid[:3].any() and not got.drm_valid[:3].any()
    assert s.prov_neg_valid.all(0)[0]


def _inputs(device, t, heads):
    b, k, d = 3, 2, 8
    bk = b * k

    def leaf(*size):
        return torch.randn(*size, device=device, requires_grad=True)

    logits = torch.randn(b, t, k, 7, 11, device=device)
    logits[0, 0, 0, 0, :3] = torch.tensor(
        [torch.inf, -torch.inf, torch.nan], device=device
    )
    target = torch.rand_like(logits) > 0.55
    target[0, -1, 1] = False
    ignore = torch.rand(b, t, 7, 11, device=device) < 0.12
    ignore[1, 0] = True
    mask = torch.ones(b, t, dtype=torch.bool, device=device)
    obj = torch.ones(b, k, dtype=torch.bool, device=device)
    obj[1, 1] = False
    args = {
        "mask_logits": logits.requires_grad_(),
        "target_masks": target,
        "distractor_mask": torch.rand_like(logits),
        "ignore_pixel_mask": ignore,
        "unknown_void_frames": ~mask,
        "valid_frame_mask": mask,
        "supervise_frame_mask": mask,
        "valid_objects": obj,
        "occ_void_absent_guard": t == 1,
        "sample_weights": torch.tensor(
            [0.37, 1.73, float("nan")], device=device, dtype=torch.float64
        ),
    }
    mid, dec = {}, {}
    if "w" in heads:
        p = leaf(bk, 1, d)
        mid.update(
            writer_tok=leaf(bk, t, 3, 4, d),
            live_prompt_proto=p,
            live_prompt_valid=obj.reshape(bk, 1),
            live_part_protos=p.detach().expand(bk, 2, d).clone().requires_grad_(),
            live_part_valid=obj.reshape(bk, 1).expand(bk, 2),
        )
    if "a" in heads:
        mid["admit_logit"] = leaf(bk, t)
    if "p" in heads:
        dec["aux_presence_logit"] = leaf(bk, t)
    return {"mid": mid, "dec": dec}, args


def _run_loss(fn, aux, args, amp=False):
    leaves = [x for head in aux.values() for x in head.values() if x.requires_grad]
    with torch.autocast(
        args["mask_logits"].device.type, dtype=torch.bfloat16, enabled=amp
    ):
        loss, stats = fn(aux, **args)
    assert not any(v.requires_grad for v in stats.values())
    grad = torch.autograd.grad(loss, leaves) if leaves else ()
    assert args["mask_logits"].grad is None
    return loss.detach(), stats, grad


@modern
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("heads", ["wap", "wa", "p", "a", "w", ""])
@pytest.mark.parametrize("t", [1, 5])
def test_exact_aux(device, heads, t):
    aux, args = _inputs(device, t, heads)
    # CUDA G35 saves its own Triton sigmoid slope for the presence head.
    ref = (
        g.g35.compute_objbank_writer_aux_loss
        if device == "cuda"
        else ob.compute_objbank_writer_aux_loss
    )
    want = _run_loss(ref, aux, args)
    g.install_g36_pr2d_full_stack()
    with NoReadback():
        got = _run_loss(ob.compute_objbank_writer_aux_loss, aux, args, amp=True)
    exact(got, want)


def _check_decoder_write(device, monkeypatch):
    state = ob.update_object_bank_post_chunk(**_case("a2", device=device, t=16, n=0))
    p = torch.rand(4, 15, 257, device=device)
    z = torch.randn(4, 15, 257, 48, device=device).bfloat16().float()
    args = p, z, torch.rand_like(p), 0.96, 0.8, torch.rand_like(p[..., 0]) > 0.1
    for amp in (False, True):
        want, got = copy.deepcopy(state), copy.deepcopy(state)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            g._decoder_reference(want, *args)
            with monkeypatch.context() as patch, NoReadback():
                if device == "cpu":
                    patch.setattr(g.g32, "_cuda", lambda x: True)
                    patch.setattr(g, "_decoder", g._launch_decoder)
                g._decoder_write(got, *args)
        assert want.dec_comp_valid[0].all()
        same_state(got, want)


def _check_decoder_steps(device):
    # CompIC2 uses the same live tensor for prompt and part. Check the
    # accumulated gradient through both tied maxima and the BF16 projection.
    b, t, d = 2, 16, 48
    features = torch.randn(b, t, 4, 6, 8, device=device).bfloat16()
    init = torch.randn(8, d, device=device)
    logits = torch.randn(b, t, 1, 16, 24, device=device).bfloat16()
    valid = torch.ones(b, 1, dtype=torch.bool, device=device)
    args = {
        "mask_logits": logits,
        "target_masks": (logits > 1.5).float(),
        "distractor_mask": logits < -1.5,
    }

    def train(fn):
        weight = init.clone().requires_grad_()
        opt = torch.optim.AdamW([weight], lr=0.001)
        trace = []
        for _ in range(7):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                tok = g.g32._unit(features @ weight)
                live = tok[:, :1, 0, 0]
                dec = {
                    "writer_tok": tok,
                    "live_prompt_proto": live,
                    "live_prompt_valid": valid,
                    "live_part_protos": live,
                    "live_part_valid": valid,
                    "admit_logit": tok[..., 0].mean((-2, -1)),
                }
                loss, stats = fn({"mid": None, "dec": dec}, **args)
                scaled = 0.1 * loss / 2
            scaled.backward()
            opt.step()
            trace.append((loss.detach(), stats, weight.grad, weight.detach().clone()))
        return trace

    exact(
        train(g.compute_objbank_writer_aux_loss),
        train(g.g35.compute_objbank_writer_aux_loss),
    )


@modern
@pytest.mark.parametrize("device", devices)
def test_a2_decoder_steps(device, monkeypatch):
    if device == "cuda":
        _check_decoder_write(device, monkeypatch)
    _check_decoder_steps(device)


@pr2d
@pytest.mark.parametrize("device", devices)
def test_a1d_dense_carry(device):
    # The old one-hot fixture had exact sums under any reduction order.
    # Stage, promote and repeatedly reinforce a dense 128-channel negative.
    kw = _case("a1d", device=device, t=16, n=15)
    kw["d_bank"] = d = 128
    out = kw["mid_out"]
    anchor = torch.eye(d, device=device)[0]
    out["live_prompt_proto"] = anchor.expand(4, 1, d)
    out["live_part_protos"] = anchor.expand(4, 2, d)
    z = torch.randn(4, 1, 1, 1, d, device=device)
    z = z + 0.1 * torch.randn(4, 16, 2, 3, d, device=device)
    z[..., 0] = 0
    z[:, :, :, 0] = anchor
    out["writer_tok"] = out["z_enc"] = z.bfloat16()
    g.g35.install_g35_pr2c_full_stack()
    with torch.autocast(device, dtype=torch.bfloat16):
        first = ob.update_object_bank_post_chunk(**kw)
        kw["incoming_state"] = first
        second = ob.update_object_bank_post_chunk(**kw)
    assert first.drm_valid[0].any()
    kw["incoming_state"] = None
    g.install_g36_pr2d_full_stack()
    with NoReadback(), torch.autocast(device, dtype=torch.bfloat16):
        got = ob.update_object_bank_post_chunk(**kw)
        kw["incoming_state"] = got
        carried = ob.update_object_bank_post_chunk(**kw)
    same_state(got, first)
    same_state(carried, second)


def _check_presence_steps(device):
    aux, args = _inputs(device, 16, "wap")
    args["mask_logits"] = args["mask_logits"].detach().bfloat16().requires_grad_()
    initial = torch.linspace(-4, 4, 96, device=device).reshape(6, 16, 1)

    def train(fn):
        pres = initial.clone().requires_grad_()
        aux["dec"]["aux_presence_logit"] = pres
        opt = torch.optim.AdamW([pres], lr=0.001)
        trace = []
        for _ in range(7):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                loss, stats = fn(aux, **args)
                scaled = 0.1 * loss / 2
            (pres.grad,) = torch.autograd.grad(scaled, pres)
            opt.step()
            trace.append((loss.detach(), stats, pres.grad, pres.detach().clone()))
        return trace

    exact(
        train(g.compute_objbank_writer_aux_loss),
        train(g.g35.compute_objbank_writer_aux_loss),
    )


@modern
@pytest.mark.parametrize("device", devices)
def test_a1d_presence_steps(device):
    _check_presence_steps(device)


@pr2e
def test_ufv3_91_compiled_decoder_fp32_tap_proj_no_nan_grads():
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups.g13_walnut_fast_stack_v1 import (
        apply_walnut_fast_stack_v1,
    )
    from torch._functorch import config

    torch.manual_seed(7)
    decoder = models.SimpleFPNSkipDecoderV2(
        32,
        n_taps=2,
        dec_dim=64,
        c2=16,
        c4=32,
        use_s8_anchor_corr=False,
        use_sobel_boundary=False,
        use_s2_convex_up=False,
        use_s8_aux=False,
        occ_stats_dim=0,
        objbank_mode="pos_drm_presence",
        objbank_dim=16,
    )

    def bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)

    taps = [bf16(1, 3, 2, 2, 32) for _ in range(2)]
    s2, s4 = bf16(3, 16, 16, 16), bf16(3, 32, 8, 8)
    prompt = torch.ones(1, 1, 32, 32)
    proj = decoder.objbank_dec.tap_proj

    def check_projection(module, args, out):
        # CPU BF16 can yield finite gradients even with the wrong GEMM dtype.
        assert args[0].dtype == out.dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")

    with apply_walnut_fast_stack_v1(decoder) as walnut:
        assert walnut.active
        assert g.install_g36_pr2e_master_stack(decoder)["active"]
        try:
            with (
                proj.register_forward_hook(check_projection),
                config.patch(backward_pass_autocast="same_as_forward"),
            ):
                compiled = torch.compile(decoder, backend="aot_eager", fullgraph=True)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    out = compiled(
                        taps, s2, s4, (32, 32), prompt_mask=prompt, return_aux=True
                    )
                    pres = out["objbank_aux"]["dec"]["aux_presence_logit"]
                    loss = sum(
                        v.float().square().mean()
                        for v in (pres, out["occ_logits"], out["mask_logits"])
                    )
                loss.backward()
            assert proj.weight.grad.norm() > 0
            for name, param in decoder.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all(), name
            for x in (*taps, s2, s4):
                assert x.grad is not None and torch.isfinite(x.grad).all()
        finally:
            g.uninstall_g36_pr2e_master_stack()


@modern
def test_ddp_packed(monkeypatch):
    aux, args = _inputs("cpu", 5, "wap")
    seen = []

    def reduce(x):
        assert x.shape == (2, 4) and x.dtype == torch.float64 and not x.requires_grad
        seen.append(x.clone())
        x.add_(1.0)

    monkeypatch.setattr(g.dist, "is_available", lambda: True)
    monkeypatch.setattr(g.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(g.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(g.dist, "all_reduce", reduce)
    args["sync_ddp_denoms"] = True
    want = _run_loss(ob.compute_objbank_writer_aux_loss, aux, args)
    got = _run_loss(g.compute_objbank_writer_aux_loss, aux, args)
    assert len(seen) == 2
    exact(*seen)
    exact(got, want)


def _term_inputs(b, t, device):
    def data():
        return torch.rand(t, b, device=device).T.contiguous()

    return (
        *(data().requires_grad_() for _ in range(3)),
        data(),
        *(data() > 0.25 for _ in range(4)),
        data().double(),
    )


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("size", [(1, 1), (2, 7), (6, 16), (4, 33)])
def test_terms(device, size):
    args = _term_inputs(*size, device)
    weight = torch.randn(3, device=device, dtype=torch.float64)

    def run(fn):
        num, den, _ = fn(*args)
        return num, den, torch.autograd.grad(num, args[:3], weight)

    exact(run(g._terms), run(g._reference_terms))


@pytest.mark.parametrize("device", devices)
def test_admission_beta_boundary(device):
    args = _term_inputs(1, 2, device)
    prob, target, valid, weight = args[2], args[3], args[5], args[-1]
    with torch.no_grad():
        prob.copy_(prob.new_tensor([[0.1, 0.0]]))
        target.copy_(target.new_tensor([[0.0, 0.1]]))
        valid.fill_(True)
        weight.fill_(0.01)

    def grad(fn):
        return torch.autograd.grad(fn(*args)[0][2], prob)[0]

    exact(grad(g._terms), grad(g._reference_terms))


@modern
def test_writer_providers_and_restore():
    g.g35.install_g35_pr2c_full_stack()
    providers = [
        (ob, "update_object_bank_post_chunk", g.update_object_bank_post_chunk),
        (g.g32, "_update_object_bank_post_chunk", g._update_object_bank_post_chunk),
        (g.g32, "_decoder_write", g._decoder_write),
        (g.g32, "_negative_step_pr2c", g._step),
        (g.g35, "_step", g._step),
        (g.g35, "_purge_anchor_conflicts", g._purge_anchor_conflicts),
    ]
    orig = [getattr(o, k) for o, k, _ in providers]
    g.install_g36_pr2d_full_stack()
    for (owner, key, fn), old in zip(providers, orig, strict=True):
        assert getattr(owner, key) is fn and fn is not old
    assert g.g35.g35_status()["active"] and g.g32.g32_status()["active"]
    g.uninstall_g36_pr2d_full_stack()
    assert [getattr(o, k) for o, k, _ in providers] == orig


@pr2d
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1d", "a2"])
@pytest.mark.parametrize("axis", [0, 2])
def test_empty_bank_batch(mode, axis):
    kw = _case(mode, n=2)
    for key in ("mask_logits", "occ_logits"):
        kw[key] = kw[key].narrow(axis, 0, 0)
    out = kw["dec_out"] or kw["mid_out"]
    for key in out:
        out[key] = out[key][:0]
    want = ob.update_object_bank_post_chunk(**kw)
    g.install_g36_pr2d_full_stack()
    with NoReadback():
        got = ob.update_object_bank_post_chunk(**kw)
    same_state(got, want)


@pr2d
@pytest.mark.parametrize("n", [0, 1])
def test_existing_anchor_does_not_purge(n):
    kw = _case("a1d", n=0)
    state = ob.update_object_bank_post_chunk(**kw)
    # Both rows collide with the same part. Only row zero recovers it.
    part = torch.eye(8)[2]
    state.part_valid[0, 1] = False
    state.immutable_part_protos[1, 1] = part
    kw["mid_out"]["live_part_protos"] = torch.eye(8)[1:3].expand(4, 2, 8)
    for prefix in ("drm", "prov_neg"):
        getattr(state, prefix + "_valid")[:2] = True
        protos = getattr(state, prefix + "_protos")
        protos[:2, 0] = part
        protos[:2, 1] = torch.eye(8)[0]
    state.drm_strength.fill_(1)
    state.prov_neg_count.fill_(2)
    state.prov_neg_centroid.fill_(0.5)
    state.drm_age.fill_(3)
    state.prov_neg_age.fill_(3)
    initial = copy.deepcopy(state)
    kw.update(incoming_state=state, objbank_update_last_n=n)
    kw["occ_logits"].fill_(torch.nan)
    want = ob.update_object_bank_post_chunk(**kw)
    g.install_g36_pr2d_full_stack()
    with NoReadback():
        got = ob.update_object_bank_post_chunk(**kw)
    same_state(state, initial)
    same_state(got, want)
    for live in (got.drm_valid, got.prov_neg_valid):
        assert live[:2].tolist() == [[False, True], [True, True]]


@modern
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("layout", ["hw", "interleaved", "broadcast", "sliced"])
def test_admission_strides(device, layout):
    x = torch.randn(2, 3, 2, 19, 27, device=device)
    logits = {
        "hw": x.transpose(-2, -1),
        "interleaved": x.permute(0, 1, 4, 2, 3),
        "broadcast": x[:, :, :, :1, :].expand_as(x),
        "sliced": x[..., ::2],
    }[layout]
    assert not logits.is_contiguous()
    b, t, k = logits.shape[:3]
    aux = {
        "mid": {"admit_logit": torch.randn(b * k, t, device=device, requires_grad=True)}
    }
    kwargs = {
        "mask_logits": logits.requires_grad_(),
        "target_masks": torch.rand_like(logits) > 0.5,
        "ignore_pixel_mask": torch.rand_like(logits) < 0.12,
    }
    before = logits.detach().clone()
    want = _run_loss(ob.compute_objbank_writer_aux_loss, aux, kwargs)
    g.install_g36_pr2d_full_stack()
    for _ in range(2):
        exact(
            _run_loss(ob.compute_objbank_writer_aux_loss, aux, kwargs, amp=True), want
        )
    exact(logits, before)


def _nan_hinges(device, launch):
    args = _term_inputs(6, 1, device)
    pos, neg, _, _, visible, valid, fg, bg, weights = args
    with torch.no_grad():
        pos[:, 0] = pos.new_tensor([torch.nan, 0, 0.35, 0, 0, 0])
        neg[:, 0] = neg.new_tensor([0, torch.nan, 0, torch.nan, 0.15, 0.14])
        visible[:, 0] = torch.arange(6, device=device) < 3
        valid.fill_(True)
        fg.fill_(True)
        bg.fill_(True)
        weights.fill_(1.0)
    scale = weights.new_tensor([0.0, 2.0, 0.0])
    ref, _, den = g._reference_terms(*args)
    expected = torch.autograd.grad(ref, (pos, neg), scale)
    exact(expected[0][:, 0], pos.new_tensor([-2, -2, 0, 0, 0, 0]))
    exact(expected[1][:, 0], neg.new_tensor([2, 2, 0, 1, 0, 0]))
    if launch:
        actual = g._launch_grad(*args[:4], den, scale)[:2]
    else:
        actual = torch.autograd.grad(g._terms(*args)[0], (pos, neg), scale)
    exact(actual, expected)


@pytest.mark.parametrize("device", devices)
def test_nan_hinge_backward(device):
    _nan_hinges(device, False)


def test_training_loss_gate():
    arm = g._ARMS[0]
    base = _row(arm)
    key = "warmup_and_measured_losses"
    assert g._compare(arm, base, base)["max_abs_loss_delta"] == 0
    trace = base[key]
    for bad in (
        None,
        [],
        trace[:-1],
        [True] * 7,
        [float("nan")] * 7,
        [float("inf")] * 7,
        [*trace[:2], trace[2] + 0.014002561569213867, *trace[3:]],
        [*trace[:-1], trace[-1] + 1e-5],
    ):
        with pytest.raises(RuntimeError, match="loss"):
            g._compare(arm, base, {**base, key: bad})
    missing = base.copy()
    del missing[key]
    with pytest.raises(RuntimeError, match="loss"):
        g._compare(arm, missing, missing)


def test_fake_and_graph():
    args = _term_inputs(2, 3, "cpu")
    compiled = torch.compile(g._terms, fullgraph=True, backend="eager")
    exact(compiled(*args), g._terms(*args))
    with pytest.raises(TypeError):
        g._terms(*args[:-1], args[-1].float())
    with pytest.raises(ValueError):
        g._terms(args[0][:, :1], *args[1:])


@modern
def test_writer_graph():
    kw = _case("a1d", n=2)
    g.install_g36_pr2d_full_stack()
    kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    compiled = torch.compile(
        g.g32._update_object_bank_post_chunk, fullgraph=True, backend="eager"
    )
    same_state(compiled(replay=False, **kw), ob.update_object_bank_post_chunk(**kw))
    same_state(compiled(replay=True, **kw), kw["incoming_state"])


def _interpret_writer(monkeypatch):
    # Compare entire state trees, including the queue receiving the fused
    # mining decision. Send Triton directly to the interpreter on CPU.
    cases = []
    for mode in ("a1a", "a1b", "a1c", "a1d", "a2"):
        kw = _case(mode, n=5)
        kw["occ_logits"][0, -2, 0] = torch.nan
        (kw["mid_out"] or kw["dec_out"])["admit_prob"][2, -1] = torch.inf
        state = ob.update_object_bank_post_chunk(**kw)
        if mode in ("a1c", "a1d"):
            state.part_valid[0, 1] = False
            state.drm_protos[0, 0] = state.prompt_proto[0, 0]
            state.drm_valid[0, 0] = True
            state.drm_strength[0, 0] = 1.0
        kw["incoming_state"] = state
        cases.append((kw, ob.update_object_bank_post_chunk(**kw)))
    g.install_g36_pr2d_full_stack()
    monkeypatch.setattr(g.g32, "_cuda", lambda x: True)
    monkeypatch.setattr(g, "_positive", g._launch_positive)
    monkeypatch.setattr(g, "_mine", g._launch_mine)
    monkeypatch.setattr(g, "_parts", g._launch_parts)
    for name in ("frontier", "purge", "decoder", "queue"):
        monkeypatch.setattr(g, "_" + name, getattr(g, "_launch_" + name))
    for kw, ref in cases:
        same_state(ob.update_object_bank_post_chunk(**kw), ref)


def _interpret_boundaries():
    # The nearest fp32 value of 0.48 is below the Python scalar threshold.
    # Conversely fp32(0.001) is above its threshold. Both comparisons matter.
    state = ob.make_empty_object_bank_state(1, mode="pos_bank", d_bank=1, device="cpu")
    occ = torch.tensor([[0.48, 0.6, 0.6, 0.58]]).double()
    quality = torch.tensor([[1.0, 0.42, 0.8, 0.8]]).double()
    mass = torch.tensor([[1.0, 1.0, 0.001, 1.0]])
    enabled = torch.ones_like(mass, dtype=torch.bool)
    result = g._launch_positive(
        [getattr(state, k) for k in g._FIELDS],
        torch.ones(1, 4, 1),
        mass,
        enabled,
        occ,
        quality,
        torch.ones(1, 1, 1),
        enabled[:, :1],
        1,
    )
    exact(result[12], torch.tensor([[False, False, True, True]]))
    exact(result[13], torch.tensor([[False, False, True, False]]))


def _interpret_long():
    for r, l, d in ((0, 0, 1), (1, 1, 8), (3, 3, 17), (6, 8, 128)):
        b, t = 2, 7
        eye = torch.eye(d)
        state = ob.make_empty_object_bank_state(
            b, mode="pos_bank", d_bank=d, recent_slots=r, long_slots=l, device="cpu"
        )
        state.global_frame_step.fill_(2**35)
        state.occ_streak.fill_(4)
        state.prompt_proto[:, 0] = eye[0]
        state.prompt_valid.fill_(True)
        if l:
            state.long_valid.fill_(True)
            state.long_protos[:] = eye[-1]
            state.long_qual.fill_(0.2)
        state.recent_qual.uniform_()
        raw = eye[0].expand(b, t, d).clone()
        if d > 1:
            raw[:, 1::2, 0] = 0.6
            raw[:, 1::2, 1] = 0.8
        raw[1, 1] = torch.nan
        raw[1, 3] = 0
        mass = torch.ones(b, t)
        mass[0, 2] = 0.0
        occ = torch.ones(b, t, dtype=torch.float64)
        occ[1, -1] = 0.3
        quality = occ * 0.85
        eligible = torch.ones(b, t, dtype=torch.bool)
        eligible[0, -2] = False
        result = g._launch_positive(
            [getattr(state, k) for k in g._FIELDS],
            raw,
            mass,
            eligible,
            occ,
            quality,
            state.prompt_proto,
            state.prompt_valid,
            2,
        )
        g._mid_reference(
            state,
            mass[..., None],
            raw.unsqueeze(2),
            mass[..., None],
            occ,
            quality,
            1,
            1,
            12,
            0.96,
            0.80,
            0.72,
            2,
            2,
            eligible,
        )
        for key, got in zip(g._FIELDS, result):
            exact(got, getattr(state, key))


@pytest.mark.skipif(g.triton is None, reason="requires Triton")
def test_interpreter(monkeypatch):
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-s",
                "-p",
                "no:cacheprovider",
                f"{__file__}::test_interpreter",
            ],
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
                "TRITON_INTERPRET": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
            },
            check=True,
        )
        return
    if g.triton.__version__ == "3.9.0":
        from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

        # Triton 3.9.0 keeps the operand dtype on scalar comparisons. Broadcasting
        # HasIgnore != 0 then produces an int32 load mask instead of int1.
        create_splat = InterpreterBuilder.create_splat

        def splat(self, ret_ty, arg):
            if ret_ty.element_ty == g.tl.int1 and arg.data.dtype == bool:
                arg = TensorHandle(arg.data, g.tl.int1)
            return create_splat(self, ret_ty, arg)

        monkeypatch.setattr(InterpreterBuilder, "create_splat", splat)

    _nan_hinges("cpu", True)
    for b, t in ((1, 1), (6, 16), (4, 33)):
        args = _term_inputs(b, t, "cpu")
        ref = g._reference_terms(*args)
        got = g._launch_terms(*args)
        exact(got, ref)
        # Non-unit upstream scales exercise the FP64 multiply before
        # downcast. Compare every derivative against native ATen autograd.
        grad = torch.randn(3, dtype=torch.float64)
        back = (*args[:4], ref[-1], grad)
        exact(
            g._launch_grad(*back),
            torch.autograd.grad(ref[0], args[:3], grad),
        )
    logits = torch.randn(3, 103)
    logits[0, :3] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    target = logits > 0
    ignore = logits < -0.3
    for masked in (False, True):
        exact(
            g._launch_pixels(logits, target, ignore, masked),
            g._pixels(logits, target, ignore, masked),
        )
    if g.g32._PR2C:
        # These registrations live only in the interpreter subprocess.
        g._terms.register_kernel("cpu")(g._launch_terms)
        g._terms_grad.register_kernel("cpu")(g._launch_grad)
        g._pixels.register_kernel("cpu")(g._launch_pixels)
        aux, kwargs = _inputs("cpu", 5, "wap")
        exact(
            _run_loss(g.compute_objbank_writer_aux_loss, aux, kwargs),
            _run_loss(ob.compute_objbank_writer_aux_loss, aux, kwargs),
        )
        from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g35_pr2c_a1d_speed_and_midbranch_vram_sm103 import (
            check_queue,
            queue_inputs,
        )

        def queue(args):
            return tuple(
                g._launch_queue(
                    list(args[:9]), *(v[:, None] for v in args[9:14]), *args[14:]
                )
            )

        for d, m, p in ((8, 4, 3), (127, 7, 5), (128, 8, 6)):
            check_queue(queue_inputs("cpu", d, m, p), queue)
        # Force the actual G35 presence kernel on CPU too. The ordinary
        # CPU fallback uses native BCE and would miss a slope mismatch.
        g.g35._presence_loss.register_kernel("cpu")(g.g35._launch_loss)
        _check_presence_steps("cpu")
        _check_decoder_write("cpu", monkeypatch)
        _check_decoder_steps("cpu")
        _interpret_boundaries()
        _interpret_long()
        _interpret_writer(monkeypatch)


def test_source_identity(monkeypatch):
    if not g._PR2E:
        with pytest.raises(RuntimeError):
            g._verify_source()
        return
    before = sys.path.copy()
    h = g._load_harness(g._HARNESS)
    assert h.SRC == g._SRC == g._ROOT / "cache/walnut_pr2e_src/src"
    assert sys.path == before and h.BANK == Path(ob.__file__)
    assert h.ARMS[1:] == g._ARMS
    monkeypatch.setattr(ob, "__file__", str(g._SRC / "other.py"))
    with pytest.raises(RuntimeError, match="exact PR-2E"):
        g._verify_source()


def _row(arm):
    return {
        "seed": 1414,
        "mode": arm.split("_", 1)[1],
        "chunk_carry_len": 3,
        "parameters": 400,
        "graft_tensors": 27,
        "median_ms_per_step": 1200.0,
        "peak_alloc_GiB": 166.0,
        "warmup_and_measured_losses": [4.0, 3.8, 3.2, 3.0, 2.9, 2.8, 2.7],
    }


@pytest.mark.parametrize("key", g._PROVENANCE)
def test_provenance(key):
    arm = g._ARMS[0]
    row = _row(arm)
    report = g._compare(arm, row, dict(row, peak_alloc_GiB=151.0))
    assert report["saved_GiB"] == 15 and report["g35"] == row
    partial = row.copy()
    del partial[key]
    with pytest.raises(RuntimeError, match=key):
        g._compare(arm, partial, partial)
    for wrong in (True, None, "bad"):
        with pytest.raises(RuntimeError, match=key):
            g._compare(arm, row, {**row, key: wrong})


@pr2e
def test_bench_matrix(monkeypatch):
    seen = []

    class Worker:
        def __init__(self, cmd, **kw):
            assert kw["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
            arm = cmd[cmd.index("--worker") + 1]
            seen.append((arm, cmd[cmd.index("--variant") + 1]))
            self.stdout = ["G36_RESULT " + json.dumps(_row(arm))]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(g.subprocess, "Popen", Worker)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GB300")
    monkeypatch.setattr(g, "audit_sm103a", list)
    fields = {k: "recorded" for k in g._PYTEST_FIELDS}
    report = g._bench(SimpleNamespace(warmup=4, iters=3, harness=g._HARNESS, **fields))
    assert report["wave"] == "G36-PR2E-MasterStack" and report["version"] == "v4"
    assert fields.items() <= report.items() and report["source_commit"] == "81d66ac"
    assert report["files_sha256"]["module"] == g._sha(g.__file__)
    assert not report["stale_sections"]
    assert list(report["arms"]) == list(g._ARMS)
    assert seen == [(arm, v) for arm in g._ARMS for v in ("g35", "g36")]


@pytest.mark.skipif(g.triton is None, reason="requires Triton")
def test_audit():
    rows = g.audit_sm103a()
    assert len(rows) == 26
    assert {(r["kernel"], r["signature"], r["aligned"]) for r in rows} == {
        (fn.__name__, signature, aligned)
        for fn, signature, _ in g._cases()
        for aligned in (False, True)
    }
    for r in rows:
        assert set(r["registers_by_mode"]) == {"O3", "RA2", "RUL2"}
        assert r["stack"] == r["spill_loads"] == r["spill_stores"] == 0


@modern
def test_aux_graph():
    g.install_g36_pr2d_full_stack()
    aux, args = _inputs("cpu", 5, "wap")
    compiled = torch.compile(
        ob.compute_objbank_writer_aux_loss, backend="eager", fullgraph=True
    )
    exact(
        _run_loss(compiled, aux, args),
        _run_loss(g.g32.compute_objbank_writer_aux_loss, aux, args),
    )


def test_operator_contract():
    torch.library.opcheck(
        g._terms,
        _term_inputs(2, 5, "cpu"),
        test_utils=("test_schema", "test_faketensor", "test_autograd_registration"),
    )


@pytest.mark.skipif(g.triton is None, reason="requires Triton")
def test_singleton_specializations():
    from triton.compiler import ASTSource

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import scan

    # At runtime a size of one can become a Python constant. Compile
    # each such case independently of the generic three-mode audit.
    for fn, signature, warps in g._cases():
        types = dict(zip(fn.arg_names, signature.split(), strict=True))
        for name, kind in types.items():
            if kind == "i32":
                src = ASTSource(
                    fn,
                    signature={**types, name: "constexpr"},
                    constexprs={name: 1},
                    attrs={},
                )
                ptx = g._ptx(src, warps)
                assert ".target sm_103a" in ptx and not scan(ptx)
