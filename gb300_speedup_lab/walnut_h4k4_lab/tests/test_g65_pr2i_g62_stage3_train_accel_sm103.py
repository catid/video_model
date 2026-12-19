"""Release, objective, training and graph regression tests for G65."""
from __future__ import annotations

from datetime import timedelta
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

_SRC = Path(__file__).resolve().parents[4] / "cache/walnut_pr2k_src/src"
_GPU = os.environ.get("G65_TEST_DEVICE") != "cpu" and torch.cuda.is_available()
with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(_SRC))
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g62_pr2i_stage3_realsoup_repin_sm103 import (
        ProbeTeacher, tiny,
    )


@pytest.fixture(autouse=True)
def isolate():
    from second_opt.vos import attention_3d as a, models
    old = (a.FlashAttention3D._forward_from_qkv, a.FlashAttention3D.forward,
           a._kv_provenance_fresh, a._guard_causal_mask_tensor, models.DecoderIterCorr2Pass.forward)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(65)
        yield
    assert not g.g62.g57._BRIDGES and not g.g59._bridges
    assert not g.g62.g57._PENDING and g.g62.g57.g55._TRAINING is None
    assert old == (a.FlashAttention3D._forward_from_qkv, a.FlashAttention3D.forward,
                   a._kv_provenance_fresh, a._guard_causal_mask_tensor, models.DecoderIterCorr2Pass.forward)


def test_pin_and_release_policy(monkeypatch):
    assert g._VERSION == "v6"
    assert g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    assert len(g.g62.verify_pr2i_stage3_hashes()) == 102
    assert g._SRC == _SRC
    g._verify(allow_live_repo=True)
    if g.g61._source() == _SRC:
        g._verify(allow_live_repo=False)
    else:
        with pytest.raises(RuntimeError, match="disabled"):
            g._verify(False)
    with monkeypatch.context() as versions:
        for b in ("v2", "v3"):
            for a in ("v4", "v5"):
                versions.setattr(g.g63a, "_VERSION", a)
                versions.setattr(g.g63b, "_VERSION", b)
                g._verify()
        versions.setattr(g.g63b, "_VERSION", "v4")
        with pytest.raises(RuntimeError, match="incompatible"):
            g._verify()
    original = g.g62.g57._sha
    monkeypatch.setattr(g.g62.g57, "_sha", lambda p: "0"*64 if p.name == "self_kd.py" else original(p))
    with pytest.raises(RuntimeError, match="SHA-256"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny())


def test_reject_ambiguous_source_and_bad_mode():
    with pytest.raises(ValueError, match="checkpoint"):
        g.build_g65_stage3_train_accel_bridge()
    with pytest.raises(ValueError, match="checkpoint"):
        g.build_g65_stage3_train_accel_bridge(ProbeTeacher(), checkpoint=g.SOUP7)
    with pytest.raises(ValueError, match="teacher_mode"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), teacher_mode="fp16")
    with pytest.raises(ValueError, match="causal"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(False))
    for bad in (0, 1, "on", None):
        with pytest.raises(ValueError, match="checkpoint_large_blocks"):
            g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), checkpoint_large_blocks=bad)


def test_checkpoint_rejected_before_io(monkeypatch):
    with patch.object(torch, "load", side_effect=AssertionError("opened rejected checkpoint")):
        with pytest.raises(ValueError):
            g.build_g65_stage3_train_accel_bridge(checkpoint="clip_vit_teacher.pt")


@pytest.mark.parametrize("mode", g._MODES)
def test_scope_loss_and_rollback(mode):
    teacher, student = ProbeTeacher(), tiny()
    x, p, y = g.g62.procedural_batch(size=64, seed=7)
    with g.install_g65_stage3_train_accel(teacher, student, teacher_mode=mode) as bridge:
        assert bridge.active and not teacher.training and not teacher.scale.requires_grad
        with pytest.raises(ValueError):
            bridge(x[:, :-1], p, target_masks=y)
        opt = bridge.make_optimizer()
        out = bridge(x, p, target_masks=y)
        torch.testing.assert_close(out.loss, out.hard_loss + .1*out.writer_aux_loss + out.endpoints.loss)
        assert [z[0].shape[1] for z in teacher.calls] == [8, 16]
        assert torch.equal(teacher.calls[0][0], x[:, :8].repeat_interleave(2, 0))
        out.loss.backward()
        assert teacher.scale.grad is None
        assert 0 < bridge.finish_step(opt).item() < float("inf")
        assert any(v.grad is not None for v in bridge.writer_aux.parameters())
    bridge.restore()
    assert not bridge.active and teacher.training and teacher.scale.requires_grad
    assert not student.mid_corr_block.mid_q_norm._forward_hooks
    with pytest.raises(RuntimeError, match="closed"):
        bridge(x, p, target_masks=y)


def test_validity_and_void_match_g62():
    x, p, y = g.g62.procedural_batch(size=64, seed=7)
    y = y.float()
    y[:, 7, 0] = 255
    p[:, :, :3] = float("nan")
    ignore = torch.zeros_like(y, dtype=torch.bool)
    ignore[:, 0, :, :4] = True
    valid = torch.ones(1, 16, dtype=torch.bool)
    valid[:, 3] = False
    kw = dict(target_masks=y, ignore_pixel_mask=ignore, valid_objects=torch.tensor([[True, False]]),
              valid_frame_mask=valid, supervise_frame_mask=valid, sample_weights=torch.tensor([.5]))
    teacher, student = ProbeTeacher(), tiny().eval()
    with torch.random.fork_rng(devices=[]), g.g62.build_pr2i_realsoup_stage3_bridge(
            teacher, student, fast=False) as ref:
        # G62 masks finite RGB on invalid labels. Give the reference
        # only a supervision mask so it also sees the full decoded clip.
        a = ref(x, p, **{**kw, "valid_frame_mask": None})
    with g.install_g65_stage3_train_accel(teacher, student) as bridge:
        b = bridge(x, p, **kw)
        assert all(z[1].isfinite().all() for z in teacher.calls)
        for key in ("hard_loss", "writer_aux_loss"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=0, rtol=0)
        torch.testing.assert_close(a.teacher_mask_logits[:, :, 0], b.teacher_mask_logits[:, :, 0])
        assert torch.equal(teacher.calls[-1][0], x.repeat_interleave(2, 0))
        assert not b.endpoints.mask_gate[:, 0].any()
        assert not b.endpoints.occ_gate[:, 0].any()


def test_pre_ddp_channels_last_and_bare_fallback():
    raw = tiny()
    weights = [m.weight for m in raw.stem.modules() if isinstance(m, torch.nn.Conv2d)]
    strides = [w.stride() for w in weights]
    with g._channels_last(raw, ddp=True):
        assert not raw.stem._channels_last_input
        assert [w.stride() for w in weights] == strides
    assert g.prepare_g65_student_for_ddp(raw) is raw
    assert all(w.is_contiguous(memory_format=torch.channels_last) for w in weights)
    strides = [w.stride() for w in weights]
    raw.stem._channels_last_input = False
    with g._channels_last(raw, ddp=True):
        assert raw.stem._channels_last_input
        assert [w.stride() for w in weights] == strides
    assert not raw.stem._channels_last_input


@pytest.mark.parametrize("mode", ("g62", *g._MODES))
def test_ddp_preparation_is_exclusive_to_g65(mode):
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
    teacher, raw = ProbeTeacher(), tiny()
    initial = [p.stride() for p in raw.parameters()]
    with patch.object(g54, "build_student", return_value=raw) as baseline, \
            patch.object(g, "_student", return_value=raw) as accelerated, \
            patch.object(g, "prepare_g65_student_for_ddp", return_value=raw) as prepare, \
            patch.object(g, "DDP") as ddp, \
            patch.object(g.g62, "build_pr2i_realsoup_stage3_bridge") as g62, \
            patch.object(g, "build_g65_stage3_train_accel_bridge") as g65:
        bridge = g._make(teacher, 512, mode, distributed=True)
        ddp.assert_called_once_with(raw, device_ids=[teacher.scale.device.index],
                                    bucket_cap_mb=25, static_graph=True)
        if mode == "g62":
            baseline.assert_called_once_with(teacher.scale.device, size=512, t_len=16)
            accelerated.assert_not_called()
            prepare.assert_not_called()
            assert [p.stride() for p in raw.parameters()] == initial
            g62.assert_called_once_with(teacher, ddp.return_value, size=512, fast=True)
            assert bridge is g62.return_value
        else:
            baseline.assert_not_called()
            accelerated.assert_called_once_with(teacher.scale.device, 512)
            prepare.assert_called_once_with(raw)
            g65.assert_called_once_with(teacher, ddp.return_value, size=512, teacher_mode=mode)
            assert bridge is g65.return_value


@pytest.mark.parametrize("size,mbs,expected", [(512, 4, False), (512, 8, False), (512, 12, False),
                                               (1024, 2, False), (1024, 3, False), (1024, 4, True),
                                               (1536, 5, True)])
def test_checkpoint_policy(size, mbs, expected):
    assert g._use_checkpoint("auto", size, mbs) is expected
    assert g._use_checkpoint(True, size, mbs)
    assert not g._use_checkpoint(False, size, mbs)


def test_teacher_graph_pool_leaves_room_for_large_student_batches():
    assert [g._teacher_cap(size, mbs) for size, mbs in g._CASES] == [4, 4, 4, 2, 1]


def test_checkpoint_follows_current_clip_batch_on_one_lease():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge:
        assert bridge.checkpoint_large_blocks == "auto"
        bridge.accelerated = True
        with patch.object(g, "_checkpoint_large_blocks") as checkpoint, \
                patch.object(g._Call, "_objective") as objective:
            for batch in (2, 4, 2):
                x = torch.empty(batch, 16, 3, 1024, 1024, device="meta")
                g._Call(bridge, targets=())(x, None, target_masks=None)
            assert objective.call_count == 3
            checkpoint.assert_called_once()
            assert checkpoint.call_args.args[1] is bridge.student
            assert checkpoint.call_args.kwargs == {"force": False}


def test_forced_checkpoint_recomputes_small_input_and_restores_forward():
    from contextlib import ExitStack
    from torch.utils.checkpoint import checkpoint

    student = tiny()
    block = student.stem.s2_blk
    original = block.forward
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    expected, = torch.autograd.grad(original(x).sum(), x)
    with patch("torch.utils.checkpoint.checkpoint", wraps=checkpoint) as run:
        with ExitStack() as stack:
            g._checkpoint_large_blocks(stack, student, force=True)
            loss = block(x).sum()
        assert block.forward == original
        run.assert_called_once()
        assert run.call_args.kwargs["use_reentrant"] is False
        actual, = torch.autograd.grad(loss, x)
        torch.testing.assert_close(actual, expected)


def test_writer_checkpoint_and_accumulated_update():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=7)
    # Hold the gates and denominators fixed across the two microbatches.
    frames = torch.cat([x, .99 * x])
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        params = list(b.trainable_parameters())
        assert {id(v) for v in params} == {id(v) for m in (b.student, b.writer_aux) for v in m.parameters()}
        opt = torch.optim.SGD(params, lr=.1)
        initial = {k: v.clone() for k, v in b.state_dict_with_aux().items()}
        assert all(k.startswith(("student.", "writer_aux.")) for k in initial)
        assert any(k.startswith("writer_aux.") for k in initial)
        with pytest.raises(RuntimeError, match="Missing key"):
            b.load_state_dict_with_aux({k: v for k, v in initial.items() if k.startswith("student.")})
        full = b.train_step(frames, p.repeat(2, 1, 1, 1), target_masks=y.repeat(2, 1, 1, 1, 1), optimizer=opt)
        expected = {k: v.clone() for k, v in b.state_dict_with_aux().items()}
        assert any(not torch.equal(v, initial[k]) for k, v in expected.items() if k.startswith("writer_aux."))
        b.load_state_dict_with_aux(initial)
        a = b.train_step(frames[:1], p, target_masks=y, optimizer=opt, step_optimizer=False, loss_scale=.5)
        assert all(torch.equal(v, initial[k]) for k, v in b.state_dict_with_aux().items())
        c = b.train_step(frames[1:], p, target_masks=y, optimizer=opt, zero_grad=False, loss_scale=.5)
        torch.testing.assert_close((a["loss"] + c["loss"]) / 2, full["loss"], rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(c["grad_norm"], full["grad_norm"], rtol=1e-3, atol=2e-5)
        for k, value in b.state_dict_with_aux().items():
            torch.testing.assert_close(value, expected[k], rtol=1e-4, atol=2e-5)
        with pytest.raises(ValueError, match="loss_scale"):
            b.train_step(x, p, target_masks=y, optimizer=opt, loss_scale=float("nan"))
    clean = b.export_clean_student(bare=tiny())
    assert clean.state_dict().keys() == b.student.state_dict().keys()
    assert all(torch.equal(t, b.student.state_dict()[k]) for k, t in clean.state_dict().items())


@torch.no_grad()
def test_real_soup7_masked_object_matches_g62():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=7)
    opts = dict(target_masks=y, valid_objects=torch.tensor([[True, False]]))
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, "cpu")
    student = tiny().eval()
    with g.g62.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False) as ref:
        expected = ref(x, p, **opts)
    with g.install_g65_stage3_train_accel(teacher, student) as bridge:
        with patch.object(teacher, "forward", wraps=teacher.forward) as forward:
            out = bridge(x, p, **opts)
            assert forward.call_count == 2
            for call in forward.call_args_list:
                assert call.kwargs["cached_rgb_stem"] and "valid_objects" not in call.kwargs
        for name in ("teacher_mask_logits", "teacher_occ_logits"):
            # Invalid prompts see real RGB in G65, unlike G62.
            assert (getattr(out, name)[:, :, 0] - getattr(expected, name)[:, :, 0]).abs().max().item() < 2e-5
        assert not out.endpoints.mask_gate[..., 1].any() and not out.endpoints.occ_gate[..., 1].any()


def test_soup7_cpu_shared_stem_and_strict_export():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=7)
    with g.build_g65_stage3_train_accel_bridge(checkpoint=g.SOUP7, size=64) as bridge:
        teacher = bridge.teacher
        assert len(teacher.state_dict()) == 366
        with patch.object(teacher.stem, "encode_rgb_2d", wraps=teacher.stem.encode_rgb_2d) as stem, \
                patch.object(teacher, "forward", wraps=teacher.forward) as forward:
            out = bridge(x, p, target_masks=y)
            assert stem.call_count == 1 and stem.call_args.args[0].shape == x.shape
            assert [(c.args[0].size(1), c.kwargs["query_only_last_n"]) for c in forward.call_args_list] == [
                (8, 1), (16, 1)]
        for i, n in enumerate((8, 16)):
            ref = bridge._teacher_endpoint(x[:, :n], p)
            torch.testing.assert_close(out.teacher_mask_logits[:, i], ref[0], rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(out.teacher_occ_logits[:, i], ref[1], rtol=1e-4, atol=2e-5)
        # A diffuse teacher can agree on occupancy while soft IoU is below the ramp.
        assert out.endpoints.occ_gate.any()
        assert torch.equal(out.endpoints.mask_gate, out.endpoints.occ_gate & (out.endpoints.iou > .35))
        out.loss.backward()
        opt = bridge.make_optimizer()
        assert bridge.finish_step(opt).isfinite()
        opt.zero_grad(set_to_none=True)
    clean = bridge.export_clean_student()
    certify = g.g62._bind(g.g63b._certify_export, _WORK=g._WORK)
    cert = certify(bridge.student, clean, x, p)
    assert cert["extra_tensors"] == cert["bitwise_max_abs"] == 0
    assert cert["build_vos_model_strict"] and cert["eval_vos_streaming_strict"]


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_endpoint_value_and_gradient(dtype):
    device = "cuda" if _GPU else "cpu"
    x, _, y = g.g62.procedural_batch(2, 64, 2, seed=7, device=device, occlusions=True)
    mask = x[:, :, :2].to(dtype).requires_grad_()
    occ = torch.zeros(y.shape[:3], device=device, dtype=dtype, requires_grad=True)
    tm = y[:, 7::8].float() * 12 - 6
    tm[0, 0, 1, 0, 2] = float("nan")
    to = torch.where(y[:, 7::8].any((-1, -2)), 4., -4.)
    # Dense non-contiguous ignore, fractional weights, and a nonfinite teacher.
    ignore = torch.zeros_like(y)
    ignore[..., :2] = True
    weights = torch.tensor([.1, .25], device=device)
    with patch.object(g.g62, "endpoint_kd_loss", side_effect=AssertionError("unfused")):
        kd = g._endpoint_kd(mask, occ, tm, to, y, ignore_pixel_mask=ignore, sample_weights=weights)
    assert kd.mask_gate.any() and not (kd.occ_gate & ~kd.mask_gate).any()
    assert not kd.mask_gate[0, 0, 1]
    from second_opt.vos.self_kd import SelfKDConfig, compute_self_kd_loss
    cfg = SelfKDConfig(weight=1., mask_weight=1., occ_weight=0., band_balance=True)
    ref_mask, ref_occ = [], []
    # The native criterion excludes t=0. Invoke it on each endpoint with
    # a dummy prompt so the two denominators remain independent.
    for i, frame in enumerate((7, 15)):
        ref_loss, _ = compute_self_kd_loss(
            mask[:, [0, frame]], tm[:, [i, i]], y[:, [0, frame]], cfg=cfg,
            ignore_pixel_mask=ignore[:, [0, frame]], sample_weights=weights,
            sync_ddp_denoms=False)
        ref_mask.append(ref_loss)
        eligible = y[:, frame].any((-1, -2)) & tm[:, i].isfinite().all((-1, -2))
        eff = weights[:, None] * eligible
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            occ[:, frame].float(), to[:, i].sigmoid(), reduction="none")
        ref_occ.append((eff * bce).sum() / eff.sum().clamp_min(1e-6))
    ref = torch.stack(ref_mask).float(), torch.stack(ref_occ).float()
    for u, v in zip(ref, kd[:2], strict=True):
        torch.testing.assert_close(u, v, atol=1e-6, rtol=1e-5)
    loss = (ref[0] + .1 * ref[1]).mean()
    for u, v in zip(torch.autograd.grad(loss, (mask, occ)), torch.autograd.grad(kd.loss, (mask, occ)), strict=True):
        torch.testing.assert_close(u, v, atol=1e-7, rtol=1e-5)
    if device == "cuda":
        assert len(g.audit_sm103a()) >= 2


@pytest.mark.parametrize("teacher,student", [(1e8, 0.), (-1e8, 0.), (1e8, 2.), (-1e8, -2.),
                                               (1e8, -1e8), (-1e8, 1e8), (1e8, 1e8), (-1e8, -1e8)])
def test_saturated_finite_mask_kl(teacher, student):
    device = "cuda" if _GPU else "cpu"
    s = torch.full((1, 2, 1, 17, 19), student, device=device, requires_grad=True)
    t = torch.full_like(s, teacher)
    kl, _ = g._MaskKL.apply(s, t, t > 0)
    ref = 4. * torch.nn.functional.softplus(s * (-.5 if teacher > 0 else .5)).mean((-1, -2))
    torch.testing.assert_close(kl, ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(kl.sum(), s)[0], torch.autograd.grad(ref.sum(), s)[0])


def test_pair_math_and_oom_exclusion():
    rows = {}
    for mbs in (2, 4):
        r = dict(hw=1024, mbs=mbs, vanilla_oom=(mbs == 4))
        for order in ("forward", "reverse"):
            r[order] = {mode: dict(mbs=mbs, ms_per_step=ms, peak_vram_gib=210)
                        for mode, ms in zip(("g62", *g._MODES), (200., 150., 100.))}
        r["summary"] = g._summary(r)
        rows[mbs] = r
    rollup = g._rollup(rows)["1024"]
    assert rollup["g62"]["mbs"] == 2 and rollup["fp8_fast"]["mbs"] == 4
    assert rollup["fp8_fast"]["speedup"] == rollup["fp8_fast"]["native_speedup"] == 4
    assert rollup["fp8_fast"]["baseline_mbs"] == 2 and rollup["fp8_fast"]["meets_native_1_4x"]
    assert rows[4]["summary"]["fp8_fast"]["speedup"] == 2


def test_ddp_speed_gate_requires_both_modes_and_both_orders():
    case = dict(hw=512, mbs=4)
    for section in ("forward", "reverse", "summary"):
        case[section] = {m: dict(speedup=1.25) for m in g._MODES}
    g._check_ddp_speed(case)
    for mode in g._MODES:
        for label, speed in (("forward", .99), ("reverse", .99), ("summary", 1.249)):
            with patch.dict(case[label][mode], speedup=speed), pytest.raises(RuntimeError, match="speed gate"):
                g._check_ddp_speed(case)


def test_scope_exception_discards_midpoint():
    student = tiny()
    x, p, y = g.g62.procedural_batch(1, 64, 2)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), student) as bridge:
        with patch.object(student.decoder, "forward", side_effect=RuntimeError("test failure")):
            with pytest.raises(RuntimeError, match="test failure"):
                bridge(x, p, target_masks=y)
        assert bridge._lease._capture is None
        assert bridge(x, p, target_masks=y).loss.isfinite()


@pytest.mark.parametrize("mode", g._MODES)
def test_real_train_and_teardown_gpu(mode):
    if not _GPU:
        pytest.skip("GB300 required")
    device, _ = g.g62._gb300()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    before = [t.requires_grad for t in teacher.parameters()]
    layout = [(t.data_ptr(), t.stride(), t._version) for t in teacher.parameters()]
    result = g._smoke(teacher, mode, steps=2)
    assert result["steps"] == 2 and result["graph_breaks"] == 0 and result["unique_graphs"] > 0
    assert result["engines"]["replays"] == 2 and result["engines"]["stem_calls"] == 2
    for n in (7, 15):
        audit = result["causality"][f"t{n}"]
        assert audit["future_frame_max_abs"] == audit["future_frame_grad_max_abs"] == 0
        assert audit["endpoint_grad_max_abs"] > 0
    assert result["export"]["extra_tensors"] == result["export"]["bitwise_max_abs"] == 0
    assert before == [t.requires_grad for t in teacher.parameters()]
    assert layout == [(t.data_ptr(), t.stride(), t._version) for t in teacher.parameters()]
    assert result["compiled_regions"] == list(g._REGIONS)


def test_static_step_replay_reads_current_inputs_and_grads():
    if not _GPU:
        pytest.skip("GB300 required")
    device, _ = g.g62._gb300()
    torch._dynamo.reset()
    torch.manual_seed(65)
    with g.build_g65_stage3_train_accel_bridge(checkpoint=g.SOUP7, device=device, teacher_mode="fp8_fast") as b:
        opt = b.make_optimizer(lr=0.)
        assert opt.defaults["fused"]
        a, c = [g.g62.procedural_batch(1, 512, 2, device=device, seed=i) for i in (21, 22)]

        def update(batch):
            row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt)
            assert torch.stack(list(row.values())).isfinite().all()
            assert row["grad_norm"] > 0
            return row

        with pytest.raises(ValueError, match="boolean"):
            b.train_step(*a[:2], target_masks=a.target_masks.float(), optimizer=opt)
        with pytest.raises(ValueError, match="prompt"):
            b.train_step(a.frames[..., :64, :64], a.prompt, target_masks=a.target_masks, optimizer=opt)
        update(a)
        update(c)
        before = update(a)
        loss = before["loss"].clone()

        def gradient():
            return torch.cat([p.grad.reshape(-1) for p in b.trainable.parameters() if p.grad is not None])

        reference_grad = gradient()
        different = update(c)
        # The graph reuses its recorded .grad addresses after set_to_none.
        # Any accumulation into these buffers will propagate the NaNs.
        with torch.no_grad():
            for p in b.trainable.parameters():
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
        again = update(a)
        replay_grad = gradient()
        assert torch.isfinite(replay_grad).all()
        assert torch.nn.functional.cosine_similarity(reference_grad, replay_grad, dim=0) > .9999
        assert b.stats["train_replays"] == 3
        assert b.stats["captures"] == 1 and b.stats["fp8_sdpa"] == 40
        assert loss == before["loss"] and loss != different["loss"]
        for key in g._FIELDS:
            # Mixed-precision backward reductions need not be bitwise reproducible.
            rtol = 1e-3 if key == "grad_norm" else 1e-4
            torch.testing.assert_close(again[key], before[key], atol=1e-5, rtol=rtol)
        larger = g.g62.procedural_batch(2, 512, 2, device=device, seed=23)
        update(larger)
        assert b._training_plan is None and b.stats["train_replays"] == 3
        update(a)
        assert b._training_plan is None and b.stats["train_replays"] == 3
        # The same lease can also capture an update with no teacher graph.
        b.hard_gt_only = True
        for _ in range(g._SINGLE_WARMUP + 1):
            hard = update(a)
            assert hard["loss"] == hard["q4_loss"] and hard["writer_aux"] == 0.
        assert b._training_plan is not None and b._plan is None
        b.veto_norm_max = 1e-12
        veto = update(c)
        assert veto["step_vetoed"] and veto["vetoed_steps"] == 1
        assert all(p.grad is None or not p.grad.count_nonzero() for p in b.trainable.parameters())
        b.veto_norm_max = 1e4
        assert not update(a)["step_vetoed"]
    assert b._training_plan is None and b._plan is None
    with pytest.raises(RuntimeError, match="active"):
        update(a)


def test_parity_gate_rejects_unrelated_gradients_and_nonfinite_metrics():
    with pytest.raises(RuntimeError, match="gradient"):
        g._gate_parity(dict(student_gradient_cosine=.99899))
    with pytest.raises(RuntimeError, match="loss"):
        g._gate_parity(dict(student_gradient_cosine=1., metrics={"loss": 1.}, abs_delta={"loss": .05}))
    with pytest.raises(RuntimeError, match="invalid training"):
        g._values(torch.tensor([1., 2., float("nan"), .5, .1, 1.]))


def test_accumulation_gate_checks_writer_too():
    row = dict(grad_accum=2, microbatch=1, reference_mbs=2, loss_abs_delta=.001,
               grad_norm_relative_error=.005, student_gradient_cosine=.9999, writer_aux_gradient_cosine=.9999)
    g._check_accumulation(row)
    for k, v in (("writer_aux_gradient_cosine", .9989), ("grad_norm_relative_error", float("nan")),
                 ("loss_abs_delta", .2), ("reference_mbs", 1)):
        with pytest.raises(RuntimeError, match="accumulation"):
            g._check_accumulation(dict(row, **{k: v}))


def test_replay_gate_checks_both_reducers():
    row = dict(loss_abs_delta=.0001, student_gradient_cosine=.999, writer_aux_gradient_cosine=.99999)
    g._check_replay(row)
    for key in ("student_gradient_cosine", "writer_aux_gradient_cosine"):
        with pytest.raises(RuntimeError, match="replay"):
            g._check_replay(dict(row, **{key: .9989}))


def test_gate_checks_both_teacher_logit_tensors():
    logits = dict(mean_abs=.01, rmse=.02, max_abs=.1)
    row = dict(student_gradient_cosine=.999, gradient_tensors=313, metrics=dict.fromkeys(g._FIELDS, 1.),
               abs_delta=dict.fromkeys(g._FIELDS, .001), teacher_mask_logits=logits, teacher_occ_logits=logits)
    g._gate_parity(row)
    for name in g._LOGITS:
        with pytest.raises(RuntimeError, match=name):
            g._gate_parity(dict(row, **{name: dict(logits, max_abs=float("nan"))}))


def test_ddp_capture_requires_static_synchronized_nccl_and_one_dense_step():
    from types import SimpleNamespace

    class Reducer:
        static_graph = require_backward_grad_sync = True

    frames = torch.empty(4, 16, 3, 512, 512, device="meta")
    bridge = SimpleNamespace(student=Reducer(), writer_aux=Reducer(), cuda_graph=True,
                             teacher=SimpleNamespace(config=SimpleNamespace(d_model=2048)),
                             _lease=SimpleNamespace(_teacher_single_object=True), _train_stream=object(), _group=None)

    def eligible(x=frames, zero=True, step=True, scale=1.):
        return g.Stage3TrainAccelBridge._can_capture(bridge, x, zero, step, scale)

    with patch.object(g, "DDP", Reducer), patch.object(torch.cuda, "default_stream") as default, \
            patch.object(g.dist, "get_backend", return_value="nccl") as backend:
        assert eligible()
        assert not eligible(frames[..., :64, :64])
        assert not eligible(zero=False) and not eligible(step=False) and not eligible(scale=.5)
        for reducer in (bridge.student, bridge.writer_aux):
            with patch.object(reducer, "static_graph", False):
                assert not eligible()
            with patch.object(reducer, "require_backward_grad_sync", False):
                assert not eligible()
        backend.return_value = "gloo"
        assert not eligible()
        backend.return_value = "nccl"
        bridge._train_stream = default.return_value
        assert not eligible()


def test_pointwise_ddp_gradient_metadata_preserves_values_and_storage():
    layer = torch.nn.Conv2d(32, 4, 1, bias=False)
    weight = layer.weight
    before = weight.stride(), weight.data_ptr()
    grad = torch.randn_like(weight).to(memory_format=torch.channels_last)
    assert grad.stride() != weight.stride()
    g._match_pointwise_grad_strides(layer)
    seen = []
    weight.register_hook(lambda x: seen.append((x.data_ptr(), x.stride())))
    weight.backward(grad)
    assert seen == [(grad.data_ptr(), weight.stride())]
    assert before == (weight.stride(), weight.data_ptr())
    assert torch.equal(grad, weight.grad)


def test_ddp_replay_starts_after_reducer_timing_window():
    from types import SimpleNamespace

    class Wrapper:
        pass

    bridge = SimpleNamespace(student=Wrapper(), _plan=object(), _training_plan=None, _warm=0, _rollout_graph=False)
    update = g.Stage3TrainAccelBridge._update_on_stream
    with patch.object(g, "DDP", Wrapper), patch.object(g, "_metrics", return_value="eager"), \
            patch.object(g, "_train_step", return_value=(None, None, None)) as eager, \
            patch.object(g, "_static_update", return_value=("plan", "replay")) as replay:
        for _ in range(11):
            assert update(bridge, None, (), None) == ("eager", None)
        assert eager.call_count == 11
        replay.assert_not_called()
        assert update(bridge, None, (), None) == ("replay", None)
        assert bridge._training_plan == "plan"


def test_unused_aux_anchor_preserves_bucket_strides():
    from types import SimpleNamespace
    head = torch.nn.Conv2d(256, 1, 1).to(memory_format=torch.channels_last)
    model = SimpleNamespace(decoder=SimpleNamespace(aux_heads=head))
    out = g._anchor_unused_aux(model, (), {"occ_logits": torch.ones(2)})
    out["occ_logits"].sum().backward()
    for p in head.parameters():
        assert p.grad.stride() == p.stride()
        assert torch.count_nonzero(p.grad) == 0


def test_capture_restores_gc_after_failure():
    from contextlib import nullcontext
    enabled = gc.isenabled()
    with patch.object(torch.cuda, "graph", return_value=nullcontext()), pytest.raises(ValueError, match="abort"):
        with g._capture_graph(None):
            assert not gc.isenabled()
            raise ValueError("abort")
    assert gc.isenabled() == enabled


@pytest.mark.parametrize("fill", [0., 255., float("nan")])
def test_unlabeled_endpoint_confidence_and_missing_targets(fill):
    device = "cuda" if _GPU else "cpu"
    shape = (8, 16, 2, 32, 64)
    mask = torch.zeros(shape, device=device, requires_grad=True)
    occ = torch.full(shape[:3], -2., device=device, requires_grad=True)
    truth = torch.zeros_like(mask)
    truth[:, 7] = fill
    tm = torch.full_like(mask[:, 7::8], -4.)
    tm[:, :, 0, :2] = 4.
    to = torch.full_like(occ[:, 7::8], -4.)
    to[:, :, 0] = 4.
    # Each row after zero fails one independent requirement.
    ctx = torch.ones(shape[:2], device=device, dtype=torch.bool)
    ctx[1, 7:] = False
    labels = torch.ones_like(ctx)
    labels[:, 7] = False
    labels[2, 7] = True  # labeled but excluded by the original schedule
    ignore = torch.zeros_like(truth, dtype=torch.bool)
    ignore[3, 7, 0, 0, 0] = True
    objects = torch.ones(shape[0], 2, device=device, dtype=torch.bool)
    objects[4] = False
    tm[5, 0, 0, 0, 0] = float("nan")
    to[5, 0, 1] = float("inf")
    sw = torch.ones(shape[0], device=device)
    sw[6] = float("nan")
    to[7, 0] = 0.
    options = dict(context_frame_mask=ctx, label_valid_mask=labels, valid_objects=objects,
                   supervise_frame_mask=torch.zeros_like(ctx), ignore_pixel_mask=ignore, sample_weights=sw)
    default = g._endpoint_kd(mask, occ, tm, to, truth, **options)
    assert not default.mask_gate.any() and not default.occ_gate.any() and default.loss == 0
    kd = g._endpoint_kd(mask, occ, tm, to, truth, unlabeled_kd_gate=True, **options)
    assert kd.mask_gate.nonzero().tolist() == [[0, 0, 0]]
    assert kd.occ_gate.nonzero().tolist() == [[0, 0, 0], [0, 0, 1]]
    assert kd.loss.isfinite() and kd.loss > 0
    dmask, docc = torch.autograd.grad(kd.loss, (mask, occ))
    assert dmask.abs().sum((-2, -1)).nonzero().tolist() == [[0, 7, 0]]
    assert docc.nonzero().tolist() == [[0, 7, 0], [0, 7, 1]]
    assert dmask.isfinite().all() and docc.isfinite().all()
    # The occupancy logit alone is insufficient in either direction.
    tm[0, 0, 0].fill_(-1.)
    tm[0, 0, 0, 0, 0] = 1.
    tm[0, 0, 1, 0, :2] = 1.
    reject = g._endpoint_kd(mask, occ, tm, to, truth, unlabeled_kd_gate=True, **options)
    assert not reject.mask_gate.any() and not reject.occ_gate.any()


def test_sparse_rgb_and_invalid_objects_reach_student_and_teacher():
    x, p, y = g.g62.procedural_batch(2, 64, 2, seed=69)
    labels = torch.ones(2, 16, dtype=torch.bool)
    labels[:, 7] = False
    objects = torch.tensor([[True, True], [False, False]])
    y = y.float()
    y[:, 7] = float("nan")
    teacher, student = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, student) as b:
        calls = []
        handle = student.register_forward_pre_hook(lambda _, args: calls.append(args))
        try:
            with patch.object(b, "q4", wraps=b.q4) as q4:
                row = b.train_step(x, p, target_masks=y, optimizer=b.make_optimizer(), valid_objects=objects,
                                   context_frame_mask=torch.ones_like(labels), label_valid_mask=labels)
            assert 0 < row["grad_norm"] < 1e3 and not row["step_vetoed"]
            assert torch.equal(calls[0][0], x) and not calls[0][1][1].any()
            assert torch.equal(teacher.calls[-1][0], x.repeat_interleave(2, 0))
            assert not teacher.calls[-1][1][2:].any()
            expected = labels.clone()
            expected[:, 0] = False
            assert torch.equal(q4.call_args.kwargs["valid_frame_mask"], expected)
            assert torch.equal(q4.call_args.kwargs["valid_objects"], objects)
        finally:
            handle.remove()


def test_frame_supervision_without_valid_objects():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    objects = torch.zeros(1, 2, dtype=torch.bool)
    context = torch.ones(1, 16, dtype=torch.bool)
    context[:, 12:] = False
    labels = torch.ones_like(context)
    labels[:, 7] = False
    original = torch.ones_like(context)
    original[:, 5] = False
    expected = context & labels & original
    expected[:, 0] = False
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, \
            patch.object(b, "q4", wraps=b.q4) as q4, patch.object(b, "_writer_loss", wraps=b._writer_loss) as writer:
        out = b(x, p, target_masks=y, context_frame_mask=context, label_valid_mask=labels,
                supervise_frame_mask=original, valid_objects=objects)
        assert torch.equal(q4.call_args.kwargs["valid_frame_mask"], expected)
        assert torch.equal(writer.call_args.kwargs["supervise_frame_mask"], expected)
        assert torch.equal(writer.call_args.kwargs["valid_frame_mask"], context)
        for call in (q4, writer):
            assert torch.equal(call.call_args.kwargs["valid_objects"], objects)
        assert not out.endpoints.mask_gate.any() and not out.endpoints.occ_gate.any()
        assert context[0, 0] and labels[0, 0] and original[0, 0]


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("fault", ["nan_loss", "inf_metric", "opposing_grads"])
def test_microbatch_veto_survives_clean_commit(manual, fault):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    ema = []
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), ema_callback=lambda: ema.append(True)) as b:
        opt = b.make_optimizer()
        with torch.no_grad():
            template = b(x, p, target_masks=y)
        param = next(v for v in b.student.parameters() if v.requires_grad and v.numel() >= 2)
        initial = param.detach().clone()
        # Two independent coordinates make the residual 6.20 even in float32.
        a, c = param.flatten()[:2].unbind()
        scale = 200000. if fault == "opposing_grads" else 1.
        first = template._replace(loss=scale * a)
        if fault == "nan_loss":
            first = first._replace(loss=first.loss + float("nan"))  # finite derivative
        if fault == "inf_metric":
            first = first._replace(writer_aux_loss=torch.tensor(float("inf")))
        second = template._replace(loss=-scale * a + 6.20 * c)
        with patch.object(g._Call, "__call__", side_effect=[first, second]), \
                patch.object(b, "_group", object()) as group, patch.object(dist, "all_reduce") as vote:
            if manual:
                b.forward(x, p, target_masks=y).loss.backward()
                assert param.grad.norm() == scale
                vote.assert_not_called()
                b.forward(x, p, target_masks=y).loss.backward()
                norm = b.finish_step(opt)
            else:
                row = b.train_step(x, p, target_masks=y, optimizer=opt, step_optimizer=False)
                assert row["grad_norm"] == scale and not row["step_vetoed"]
                vote.assert_not_called()
                row = b.train_step(x, p, target_masks=y, optimizer=opt, zero_grad=False)
                assert row["step_vetoed"] and row["loss"].isfinite() and row["writer_aux"].isfinite()
                norm = row["grad_norm"]
            torch.testing.assert_close(norm, torch.tensor(6.20))
            vote.assert_called_once()
            flag, = vote.call_args.args
            assert flag.dtype == torch.int32 and flag.numel() == 1 and flag.item() == 1
            assert vote.call_args.kwargs == dict(op=dist.ReduceOp.MAX, group=group)
        assert b.step_vetoed and b.stats["vetoed_steps"] == 1 and not ema and not opt.state
        assert torch.equal(param, initial) and all(v.grad is None for v in b.trainable.parameters())
        recovered = b.train_step(x, p, target_masks=y, optimizer=opt, zero_grad=False)
        assert not recovered["step_vetoed"] and recovered["vetoed_steps"] == 1 and ema == [True]


def test_student_only_optimizer_veto_clears_writer_grads():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), veto_norm_max=1e-9) as b:
        opt = torch.optim.AdamW(b.student.parameters())
        b(x, p, target_masks=y).loss.backward()
        assert any(v.grad is not None and v.grad.any() for v in b.writer_aux.parameters())
        b.finish_step(opt)
        assert b.step_vetoed and not opt.state
        assert all(v.grad is None for v in b.trainable.parameters())


@pytest.mark.parametrize("manual", [False, True])
def test_zero_grad_discards_uncommitted_veto_and_writer_participation(manual):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), veto_norm_max=1e-9) as b:
        opt = b.make_optimizer()
        if manual:
            b(x, p, target_masks=y).loss.backward()
        else:
            b.train_step(x, p, target_masks=y, optimizer=opt, step_optimizer=False)
        assert b._pending_veto and not b.stats["vetoed_steps"]
        b.veto_norm_max = 1e4
        if manual:
            b.zero_grad()
            b(x, p, target_masks=y, hard_gt_only=True).loss.backward()
            b.finish_step(opt)
        else:
            b.train_step(x, p, target_masks=y, optimizer=opt, zero_grad=True, hard_gt_only=True)
        assert not b.step_vetoed and not b.stats["vetoed_steps"] and opt.state
        assert all(v.grad is None and v not in opt.state for v in b.writer_aux.parameters())


@pytest.mark.parametrize("manual", [False, True])
def test_hard_gt_only_preserves_earlier_writer_update(manual):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        opt = torch.optim.SGD(b.trainable_parameters(), lr=.1)
        writer = list(b.writer_aux.parameters())
        initial = [v.detach().clone() for v in writer]
        if manual:
            b(x, p, target_masks=y).loss.backward()
            b(x, p, target_masks=y, hard_gt_only=True).loss.backward()
            b.finish_step(opt)
        else:
            b.train_step(x, p, target_masks=y, optimizer=opt, step_optimizer=False)
            b.train_step(x, p, target_masks=y, optimizer=opt, zero_grad=False, hard_gt_only=True)
        assert not b.step_vetoed
        assert any(not torch.equal(v, old) for v, old in zip(writer, initial, strict=True))
        b.train_step(x, p, target_masks=y, optimizer=opt, hard_gt_only=True)
        assert all(v.grad is None for v in writer)


@pytest.mark.parametrize("fault", ["norm", "nonfinite", "metric"])
def test_eager_and_finish_veto_and_recovery(fault):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69)
    ema = []
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), ema_callback=lambda: ema.append(True)) as b:
        opt = b.make_optimizer()
        initial = [v.detach().clone() for v in b.trainable.parameters()]
        if fault == "norm":
            b.veto_norm_max = 1e-9
            row = b.train_step(x, p, target_masks=y, optimizer=opt)
            assert row["vetoed_steps"] == 1 and row["step_vetoed"] and row["grad_norm"].isfinite()
            b.veto_norm_max = 1e4
        else:
            result = b.forward(x, p, target_masks=y)
            result.loss.backward()
            if fault == "nonfinite":
                next(v.grad for v in b.trainable.parameters() if v.grad is not None).fill_(float("inf"))
            else:
                b._pending_metrics[0] = float("nan")
            b.finish_step(opt)
        assert b.step_vetoed and b.stats["vetoed_steps"] == 1 and not ema and not opt.state
        assert all(v.grad is None and torch.equal(v, old)
                   for v, old in zip(b.trainable.parameters(), initial, strict=True))
        ok = b.train_step(x, p, target_masks=y, optimizer=opt)
        assert not ok["step_vetoed"] and ok["vetoed_steps"] == 1 and ema == [True]


@pytest.mark.skipif("G65_DDP_RANK" not in os.environ, reason="requires guarded gemini1 + gemini2 GPU1 workers")
@pytest.mark.parametrize("injected", [2e5, float("nan")])
def test_nccl_veto_rank_one_only(injected):
    """Use G65_DDP_RANK=0/1 and the same G65_DDP_PORT base on both hosts."""
    rank = int(os.environ["G65_DDP_RANK"])
    # Rank 1 can reach the next case while rank 0 still serves the old
    # TCPStore. Give each process group a distinct rendezvous.
    port = int(os.environ.get("G65_DDP_PORT", "29693")) + int(math.isnan(injected))
    device, gpu = g._gpu1()
    assert socket.gethostname() == g._HOSTS[rank][0]
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=device,
                            init_method=f"tcp://{g._HOSTS[0][1]}:{port}", timeout=timedelta(minutes=15))
    try:
        assert len(set(g._gather((g._sha(g._MODULE), g._sha(g._TESTS))))) == 1
        teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
        before = g._breaks()
        with torch._dynamo.config.patch(optimize_ddp=False), g._make(teacher, 512, "bf16_exact", True) as b, \
                torch.cuda.stream(b._train_stream):
            opt = b.make_optimizer()
            ema = []
            b.ema_callback = lambda: ema.append(True)
            x, p, y = g.g62.procedural_batch(1, 512, 2, seed=69+rank, device=device)
            labels = torch.ones(1, 16, device=device, dtype=torch.bool)
            labels[:, 7] = False

            def update():
                return b.train_step(x, p, target_masks=y, optimizer=opt, label_valid_mask=labels)

            for _ in range(g._DDP_WARMUP):
                assert not update()["step_vetoed"]
            # Insert the fault *after* DDP has synchronized gradients. Capture
            # the add once, then change only rank one's scalar before replay.
            fault = torch.zeros((), device=device)
            clip = torch.nn.utils.clip_grad_norm_

            def inject(parameters, *args, **kwargs):
                grad = next(v.grad for v in parameters if v.grad is not None)
                grad[(0,) * grad.ndim].add_(fault)
                return clip(parameters, *args, **kwargs)

            with patch.object(torch.nn.utils, "clip_grad_norm_", inject):
                assert not update()["step_vetoed"]
            assert b.stats["train_captures"] == b.stats["train_replays"] == 1
            initial = [v.detach().clone() for v in b.trainable.parameters()]
            steps = len(ema)
            if rank == 1:
                fault.fill_(injected)
            with patch.object(opt, "step", wraps=opt.step) as step:
                row = update()
                sync = g._sync_max_abs(b)
                report = dict(rank=rank, host=socket.gethostname(), gpu=gpu,
                              norm=row["grad_norm"].item(), vetoed_steps=row["vetoed_steps"].item(),
                              step_vetoed=row["step_vetoed"].item(), sync_max_abs=sync,
                              optimizer_steps=step.call_count, ema_steps=len(ema)-steps,
                              **g._check_graphs(before))
                reports = g._gather(report)
                print("NCCL veto", reports, flush=True)
                assert reports[0]["norm"] < 1e3
                assert reports[1]["norm"] > 1e4 if injected == 2e5 else math.isnan(reports[1]["norm"])
                for r in reports:
                    assert r["vetoed_steps"] == 1 and r["step_vetoed"] and r["sync_max_abs"] == 0.
                    assert r["optimizer_steps"] == r["ema_steps"] == r["graph_breaks"] == 0
            assert b.stats["vetoed_steps"] == 1
            assert all(v.grad is None and torch.equal(v, old)
                       for v, old in zip(b.trainable.parameters(), initial, strict=True))
            fault.zero_()
            with patch.object(opt, "step", wraps=opt.step) as step:
                recovered = update()
            assert not recovered["step_vetoed"] and recovered["vetoed_steps"] == 1
            assert 0 < recovered["grad_norm"] < 1e3 and step.call_count == 1
            assert b.stats["train_replays"] == 3 and len(ema) == steps + 1
            recovery = dict(norm=recovered["grad_norm"].item(), sync_max_abs=g._sync_max_abs(b),
                            optimizer_steps=step.call_count, ema_steps=len(ema)-steps,
                            vetoed_steps=recovered["vetoed_steps"].item(), step_vetoed=recovered["step_vetoed"].item(),
                            **g._check_graphs(before))
            assert recovery["sync_max_abs"] == 0.
            if math.isnan(report["norm"]):
                report["norm"] = "NaN"
            print("NCCL recovery", json.dumps(dict(fault="nan" if math.isnan(injected) else "catastrophic",
                                                   veto=report, recovery=recovery, engines=dict(b.stats)),
                                              allow_nan=False), flush=True)
    finally:
        dist.destroy_process_group()


def test_staircase_defaults_and_scoped_repair_hook():
    from contextlib import ExitStack
    from unittest.mock import MagicMock
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29,
        g52_pr2g_stage3_live_kd_sm103 as g52,
    )
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge:
        assert not bridge.use_fp8_staircase and not bridge.unlabeled_kd_gate
        assert not any(bridge.staircase_stats().values())
        bridge._g29_stats = dict.fromkeys(g._STAIR_STATS, 2)
        with bridge._count_stairs():
            bridge._g29_stats["stair_bf16_fwd"] += 1
            bridge._g29_stats["stair_bf16_bwd"] += 1
        assert bridge.stats["stair_bf16_fwd"] == bridge.stats["stair_bf16_bwd"] == 1
        assert bridge.stats["stair_fallback"] == 0
    with pytest.raises(TypeError, match="use_fp8_staircase"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), use_fp8_staircase=1)
    raw = tiny()
    counters = torch.zeros(4, dtype=torch.int64)
    kernel = MagicMock()
    with patch.object(g.g61, "install_pr2i_production_stack"), patch.object(g52, "_decoder_scope"), \
            patch.object(g29, "install_g29_student") as install, \
            patch.object(g29, "_g29_stair_repair_flags_kernel", MagicMock(), create=True), \
            patch.object(g29, "_g29_stair_repair_kernel", kernel, create=True):
        with ExitStack() as stack:
            g._install_student(stack, raw, True)
            install.assert_called_once_with(raw, use_fp8_staircase=False, enable_strict_causal_guard=True)
            assert g29._g29_stair_repair_kernel is kernel
        with ExitStack() as stack:
            g._install_student(stack, raw, True, use_fp8_staircase=True, repair_counts=counters)
            assert install.call_args.kwargs["use_fp8_staircase"]
            # Prefix 0 includes registers. Prefix 1 has a NaN only. Prefix 2
            # has dS overflow on both heads with a simultaneous LSE hit on one.
            flags = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.int32)
            lse = torch.zeros(2, 14)
            lse[0, 0], lse[0, 10], lse[1, 9] = -75., 76., float("nan")
            with patch.object(torch.Tensor, "item", side_effect=AssertionError("sync")), \
                    patch.object(torch.Tensor, "tolist", side_effect=AssertionError("sync")):
                g29._g29_stair_repair_flags_kernel[(3, 2)](lse, None, None, flags, 14, 2, 4, BLOCK=256)
                for kv in (False, True):
                    g29._g29_stair_repair_kernel[(4, 2, 3)](
                        flags, *([None] * 13), 14, 12, 2, 4, 6, 3, .1, KV=kv)
            assert counters.tolist() == [4, 2, 2, 6 * 6 + 4 * 9 + 2 * 4 * 12]
        assert g29._g29_stair_repair_kernel is kernel


def test_band_balance_ramp_agreement_and_fractional_denominator():
    device = "cuda" if _GPU else "cpu"
    s = torch.zeros((3, 16, 1, 1, 8), device=device, requires_grad=True)
    occ = torch.zeros(s.shape[:3], device=device, requires_grad=True)
    y = torch.ones_like(s, dtype=torch.bool)
    y[..., 4:] = False
    ignore = torch.zeros_like(y)
    ignore[..., -1] = True
    p = torch.tensor([[.99, .99, .99, .20, .4, .05, .05, .99],
                      [.99, .99, .99, .99, .4, .05, .05, .99],
                      [.25, .25, .25, .25, .4, .05, .05, .99]], device=device)
    tm = p.logit()[:, None, None, None].expand(-1, 2, -1, -1, -1)
    to = torch.ones_like(occ[:, 7::8])
    sw = torch.tensor([.1, .2, .3], device=device)
    kd = g._endpoint_kd(s, occ, tm, to, y, ignore_pixel_mask=ignore, sample_weights=sw)
    assert kd.mask_gate[:, 0, 0].tolist() == [True, True, False]
    assert kd.occ_gate.all()
    torch.testing.assert_close(kd.iou[:, 0, 0], p[:, :4].sum(1) / 4.5)
    grad, = torch.autograd.grad(kd.mask_kl[0], s)
    assert not grad[:, 15].any() and not grad[2].any()
    assert not grad[0, 7, 0, 0, 3] and not grad[..., -1].any()
    ramps = ((p[:, :4].sum(1) / 4.5 - .35) / .35).clamp(0, 1)
    eff = ramps * sw
    # Uncertain background at index 4 is ROI. The two far pixels split the other half.
    expected = 2 * (.5 - (p.logit() / 2).sigmoid()) * (eff / eff.sum())[:, None]
    expected[0, 3] = 0
    expected[0, :5] *= .5 / 4
    expected[1, :5] *= .5 / 5
    expected[:, 5:7] *= .5 / 2
    expected[:, 7] = 0
    torch.testing.assert_close(grad[:, 7, 0, 0], expected)


@pytest.mark.parametrize("labeled", [False, True])
def test_absent_guard_and_unknown_override(labeled):
    s = torch.zeros(4, 16, 1, 2, 2, requires_grad=True)
    o = torch.zeros(s.shape[:3], requires_grad=True)
    with torch.no_grad():
        o[1] = -8
    y = torch.zeros_like(s, dtype=torch.bool)
    tm = torch.full_like(s[:, 7::8], -5.)
    to = torch.full_like(o[:, 7::8], -4.)
    to[2] = torch.logit(torch.tensor(.121 if labeled else .051))
    unknown = torch.zeros(s.shape[:2], dtype=torch.bool)
    unknown[3] = True
    labels = torch.full_like(unknown, labeled)
    kd = g._endpoint_kd(s, o, tm, to, y, label_valid_mask=labels, unlabeled_kd_gate=True,
                        unknown_void_frames=unknown)
    assert kd.occ_gate[:, 0, 0].tolist() == [True, False, False, False]
    assert not kd.mask_gate.any()
    ds, do = torch.autograd.grad(kd.loss, (s, o))
    assert not ds.any() and not do[1:].any() and do[0, 7] > 0
    assert g.OCC_ABS_MAX == .12
    if labeled:
        to[2] = torch.logit(torch.tensor(.119))
        kd = g._endpoint_kd(s, o, tm, to, y, unknown_void_frames=unknown)
        assert kd.occ_gate[2].all()


@pytest.mark.parametrize("labeled", [True, False])
@pytest.mark.parametrize("veto", ["unknown_void_frames", "target_vanished"])
def test_endpoint_veto_no_kd_or_hard_gradient(labeled, veto):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=107)
    unknown = torch.zeros(1, 16, dtype=torch.bool)
    unknown[:, 7::8] = True
    labels = torch.ones_like(unknown)
    labels[:, 7::8] = labeled
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), unlabeled_kd_gate=True) as bridge:
        out = bridge(x, p, target_masks=y, label_valid_mask=labels, **{veto: unknown})
        assert out.kd_loss == 0 and not out.endpoints.occ_gate.any() and not out.endpoints.mask_gate.any()
        for term in (out.hard_loss, out.kd_loss):
            grads = torch.autograd.grad(term, (out.mask_logits, out.occ_logits), retain_graph=True)
            assert all(torch.count_nonzero(d[:, 7::8]) == 0 for d in grads)


def test_repair_kernel_accumulates_across_tiles_and_launches():
    import subprocess
    import sys

    script = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g
flags = torch.zeros((90, 3), dtype=torch.int32)
flags[0, 0] = flags[0, 2] = flags[-1, 1] = flags[-1, 2] = 1
lse = torch.zeros(90, 14)
lse[0, 0], lse[0, 10], lse[-1, 9] = -75., 76., float("nan")
counters = torch.arange(4, dtype=torch.int64)
for i in range(2):
    g._g65_repair_counts[(1,)](flags, lse, counters, flags.numel(), 3, 14, 2, 4, 6, 3, BLOCK=256, num_warps=1)
    assert counters.tolist() == [4*(i+1), 1+2*(i+1), 2+2*(i+1), 3+168*(i+1)]
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1"))


def test_offline_sm103a_dense_kl_and_repair_spills():
    """Compile and assemble without opening a CUDA device."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    audit = g.g62._bind(g.g63b._audit_ptx, _WORK=Path(os.environ.get("TRITON_CACHE_DIR", g._WORK)))

    def assemble(kernel, signature, constants):
        args = dict(zip(kernel.arg_names, signature, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, arg in enumerate(signature) if arg.startswith("*")}
        src = ASTSource(kernel, args, constexprs=constants, attrs=attrs)
        obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32), options={"num_warps": 1})
        report = audit(obj.name, obj.asm["ptx"])
        assert set(report["by_mode"]) == {"O3", "RA2", "RUL2"}
        for row in report["by_mode"].values():
            assert row["stack_B"] == row["spill_stores_B"] == row["spill_loads_B"] == 0

    for size in (512, 1024):
        for dtype in ("*fp32", "*bf16"):
            inputs = [dtype, "*fp32", "*u1", "*u1"]
            constants = dict(N=size**2, BLOCK=256)
            assemble(g._g65_kl_fwd, inputs + ["*fp32", "*u1", "*fp64", "constexpr", "constexpr"], constants)
            assemble(g._g65_kl_bwd, inputs + ["*u1", "*fp32", dtype, "constexpr", "constexpr"], constants)
    assemble(g._g65_repair_counts, ["*i32", "*fp32", "*i64"] + ["i32"] * 7 + ["constexpr"],
             dict(BLOCK=256))


def test_fp64_iou_boundary_disables_mask_loss_and_gradient():
    # Ten foreground pixels give 3.5 + 5.79 ULPs of intersection.
    # A background pixel adds 4.22 ULPs to the union of 10. Each tiny
    # contribution rounds toward the even 6 or 4 ULPs in FP32 regardless
    # of the reduction tree. The other probabilities are exactly 0, .5, 1.
    logits = torch.tensor([100., 100., 100., 0., -13.4931043, *([-100.] * 5), -12.4231045])
    tm = logits.expand(1, 2, 1, 1, -1).contiguous()
    s = torch.ones(1, 16, 1, 1, logits.numel(), requires_grad=True)
    o = torch.zeros(s.shape[:3])
    truth = torch.ones_like(s, dtype=torch.bool)
    truth[..., -1] = False
    p = tm.sigmoid()
    gt = truth[:, 7::8]
    inter, union = p * gt, torch.where(gt, 1., p)
    iou32 = inter.sum(-1) / union.sum(-1)
    iou64 = inter.double().sum(-1) / union.double().sum(-1)
    assert (iou32 > .35).all() and (iou64 < .35).all()
    kd = g._endpoint_kd(s, o, tm, torch.ones_like(o[:, 7::8]), truth)
    assert not kd.mask_gate.any() and torch.equal(kd.mask_kl, torch.zeros(2))
    assert not torch.autograd.grad(kd.mask_kl.sum(), s)[0].any()


@pytest.mark.parametrize("mode", ["g62", *g._MODES])
def test_benchmark_loads_clean_student_before_bridge(mode):
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
    raw = tiny()
    expected = {name: torch.ones_like(t) for name, t in raw.state_dict().items()}
    with patch.object(g54, "build_student", return_value=raw), patch.object(g, "_student", return_value=raw), \
            patch.object(torch, "load", return_value={"model_state_dict": expected}) as load, \
            patch.object(g.g62, "build_pr2i_realsoup_stage3_bridge") as baseline, \
            patch.object(g, "build_g65_stage3_train_accel_bridge") as accelerated:
        g._make(ProbeTeacher(), 512, mode, False, student_ckpt=g._S2_STUDENT)
        assert load.call_args.args[0] == g._S2_STUDENT
        assert raw._g65_student_binding == dict(student_ckpt=str(g._S2_STUDENT),
                                                student_ckpt_sha256=g._S2_STUDENT_SHA256)
        assert (baseline if mode == "g62" else accelerated).call_args.args[1] is raw
        torch.testing.assert_close(raw.state_dict(), expected)


@pytest.mark.parametrize("manual", [False, True])
def test_backward_only_staircase_fallback(manual):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=71)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge:
        bridge._g29_stats = dict.fromkeys(g._STAIR_STATS, 7)

        def fallback(grad):
            bridge._g29_stats["stair_bf16_bwd"] += 1
            bridge._g29_stats["stair_fallback"] += 1

        with next(bridge.student.parameters()).register_hook(fallback):
            if manual:
                out = bridge(x, p, target_masks=y)
                assert bridge.stats["stair_fallback"] == 0
                out.loss.backward()
            else:
                bridge.train_step(x, p, target_masks=y, optimizer=bridge.make_optimizer())
        stats = bridge.staircase_stats()
        assert stats["stair_bf16_fwd"] == 0
        assert stats["stair_bf16_bwd"] == stats["stair_fallback"] == 1


def test_checkpoint_pin_and_actual_file(tmp_path):
    path = tmp_path / "student.pt"
    torch.save(tiny().state_dict(), path)
    raw = g._load_student(tiny(), path)
    row = dict(**raw._g65_student_binding, engines=dict(stair_fallback=0))
    assert row["student_ckpt_sha256"] == g._sha(path)
    g._check_benchmark_row(row, require_s2=False)
    for binding in (None, raw._g65_student_binding):
        with pytest.raises(RuntimeError, match="unexpected S2"):
            g._check_benchmark_row(row, binding)
    with patch.object(g, "_S2_STUDENT", path), pytest.raises(RuntimeError, match="unexpected S2"):
        g._load_student(tiny(), path)
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="student_ckpt_sha256"):
        g._check_benchmark_row(row)
    path.unlink()
    with pytest.raises(RuntimeError, match="existing student_ckpt"):
        g._check_benchmark_row(row)


def test_pgscand_only_counts_direct_and_kswapd():
    vmstat = "pgscan_kswapd 42\npgscan_direct 3\npgscan_direct_throttle 7\npgscan_file 500\n"
    with patch.object(Path, "read_text", return_value=vmstat):
        assert g._pgscand() == 45


def _synthetic_section(world, path, limits):
    eager = g._DDP_WARMUP if world == 2 else g._SINGLE_WARMUP
    warmup, iters = eager + 1, 100
    binding = g._student_binding(path)
    metrics = dict.fromkeys(g._FIELDS, 1.)
    logits = dict(mean_abs=0., rmse=0., max_abs=0.)
    parity = dict(student_gradient_cosine=1., gradient_tensors=1, metrics=metrics,
                  abs_delta=dict.fromkeys(g._FIELDS, 0.), teacher_mask_logits=logits, teacher_occ_logits=logits)

    def measure(teacher, size, mbs, mode, warmup, iters, *, student_ckpt, **kwargs):
        assert student_ckpt == path
        chunks = mbs // math.gcd(mbs, g._teacher_cap(size, mbs))
        engines = dict(stair_fallback=0, captures=1, replays=chunks * (warmup + iters),
                       train_captures=1, train_replays=warmup + iters - eager,
                       checkpoint_calls=warmup if g._use_checkpoint("auto", size, mbs) else 0)
        ms = 10000. if mode == "g62" else limits.get((size, mbs), 1.)
        common = dict(**binding, graph_breaks=0, step_ms=[ms] * iters, startup_s=14.9, pgscand_delta=0,
                      engines=engines if mode != "g62" else dict(stair_fallback=0), parity=parity)
        ranks = [dict(**common, rank=i, sync_max_abs=0., accelerated=mode != "g62",
                      compiled_regions=[] if mode == "g62" else list(g._DDP_REGIONS)) for i in range(world)]
        return dict(**common, mode=mode, hw=size, frames=16, mbs=mbs, world_size=world, warmup=warmup, iters=iters,
                    ranks=ranks if world == 2 else None, ms_per_step=ms, clips_per_s=1000*world*mbs/ms, peak_vram_gib=1.,
                    offload_gib=kwargs.get("offload", 0), metrics=[metrics] * (warmup + iters),
                    stages=["teacher_t8_fwd", "teacher_t16_fwd", "student_fwd", "student_bwd",
                            "q4_loss", "g54_writer_aux", "self_kd", "optimizer"])

    with patch.object(g, "_measure", measure):
        cases = {f"{s}:16_mbs{b}": dict(g._bench_case(None, s, b, warmup, iters, distributed=world == 2,
                                                     student_ckpt=path), reducer_warnings=0) for s, b in g._CASES}
    return dict(**binding, cases=cases, warmup=warmup, iters=iters, max_mbs=g._rollup(cases))


def _rollout_section(binding, frames, *, ddp=True, samples=g._MIN_ITERS):
    warmup = (g._DDP_WARMUP if ddp else g._SINGLE_WARMUP) + 1
    cases = {}
    for size, mbs in ((512, 2), (1024, 1)):
        ms = (4500. if size == 512 else 6500.) * (frames / 48.)
        ranks = []
        for rank, (host, _) in enumerate(g._HOSTS):
            engines = dict(stair_fallback=0, vetoed_steps=0, train_replays=0 if ddp else samples+1,
                           rollout_chunks=(warmup+samples)*(frames//16))
            ranks.append(dict(**binding, hw=size, frames=frames, mbs=mbs, objects=2, warmup=warmup,
                iters=samples, step_ms=[ms]*samples, ms_per_step=ms, peak_vram_gib=210., engines=engines,
                options={"rollout_chunks": frames//16}, hard_gt_only=False, backend="nccl", world_size=2,
                rank=rank, hostname=host, gpu_index=1, gpu="GB300",
                metrics=[dict(dict.fromkeys(g._FIELDS, 1.), step_vetoed=0) for _ in range(warmup+samples)]))
        cases[f"{size}:{frames}"] = dict(ranks=ranks) if ddp else ranks[0]
    return dict(**binding, cases=cases)


def _check_rollout_timing(validate, section, frames, binding):
    validate(section, frames, binding)  # Both resolutions at their scaled limits.
    for size in (512, 1024):
        left, right = section["cases"][f"{size}:{frames}"]["ranks"]
        slow = dict(step_ms=[90000.] * left["iters"], ms_per_step=90000.)
        with patch.dict(left, slow), patch.dict(right, slow), pytest.raises(RuntimeError, match="invalid rollout benchmark"):
            validate(section, frames, binding)
        # Each local median passes, but alternating slow ranks miss the deadline.
        limit = left["ms_per_step"]
        with patch.dict(left, step_ms=[limit+1]*40 + [limit]*60), \
                patch.dict(right, step_ms=[limit]*60 + [limit+1]*40), pytest.raises(RuntimeError, match="worst-rank"):
            validate(section, frames, binding)


@pytest.mark.parametrize("frames", [48, 64])
def test_rollout_rank_evidence(frames):
    binding = dict(student_ckpt=str(g._S2_STUDENT), student_ckpt_sha256=g._S2_STUDENT_SHA256)
    validate = g._validate_rollout
    section = _rollout_section(binding, frames)
    _check_rollout_timing(validate, section, frames, binding)
    for count in (1, g._MIN_ITERS-1):
        with pytest.raises(RuntimeError, match="rollout"):
            validate(_rollout_section(binding, frames, samples=count), frames, binding)
    for case in section["cases"].values():
        ranks = case["ranks"]
        row = ranks[1]
        for target, change in ((case, dict(ranks=ranks[:1])), (row, dict(rank=0)),
                               (row, dict(peak_vram_gib=210.01)), (row["engines"], dict(train_replays=1)),
                               (row["metrics"][0], dict(step_vetoed=1)), (row["metrics"][-1], dict(grad_norm=2.))):
            with patch.dict(target, change), pytest.raises(RuntimeError, match="rollout"):
                validate(section, frames, binding)
        for norm in (10001., float("inf"), float("nan")):
            with patch.dict(ranks[0]["metrics"][-1], grad_norm=norm), \
                    patch.dict(row["metrics"][-1], grad_norm=norm), pytest.raises(RuntimeError, match="rollout"):
                validate(section, frames, binding)


@pytest.mark.parametrize("frames", [48, 64])
def test_rollout_ddp_cli_saves_both_ranks(frames):
    from contextlib import ExitStack

    binding = dict(student_ckpt=str(g._S2_STUDENT), student_ckpt_sha256=g._S2_STUDENT_SHA256)
    section = _rollout_section(binding, frames)
    hashes = {"student_ckpt": binding["student_ckpt_sha256"]}
    with ExitStack() as stack:
        def stub(owner, name, **kwargs):
            return stack.enter_context(patch.object(owner, name, **kwargs))

        argv = ["g65", "--ddp", "--rank", "0", "--rollout-chunks", str(frames//16)]
        stack.enter_context(patch.object(g.sys, "argv", argv))
        stub(socket, "gethostname", return_value=g._HOSTS[0][0])
        stub(socket, "socket")
        stub(g, "_gpu1", return_value=(torch.device("cpu"), "GB300"))
        stub(dist, "init_process_group")
        stub(dist, "destroy_process_group")
        stub(g, "files_sha256", return_value=hashes)
        stub(g, "_gather", side_effect=lambda value: [value, value])
        stub(g.g62, "load_pr2i_frozen_soup_teacher")
        stub(g, "_student_binding", return_value=binding)
        stub(g, "_rollout_benchmark", return_value=section["cases"])
        save = stub(g, "_save_section")
        g.main()
        save.assert_called_once_with(f"rollout_{frames}", section, hashes)


def test_validate_rejects_consistent_seven_byte_non_s2_report(tmp_path):
    path = tmp_path / "student.pt"
    path.write_bytes(b"student")
    binding = g._student_binding(path)
    digest = binding["student_ckpt_sha256"]
    assert path.stat().st_size == 7 and digest != g._S2_STUDENT_SHA256

    def rank(i, static):
        steps = g._DDP_WARMUP + 3 if static else 4
        regions = list(g._DDP_REGIONS) if static else []
        parity = dict(loss_abs_delta=0., student_gradient_cosine=1., writer_aux_gradient_cosine=1.)
        return dict(**binding, rank=i, world_size=2, hw=512, frames=16, gpu_index=1, gpu="GB300",
                    hostname=g._HOSTS[i][0], address=g._HOSTS[i][1], backend="nccl", accelerated=True,
                    optimize_ddp=False, static_graph=static, writer_static_graph=static, shape_change_fallback=static,
                    steps=steps, grad_accum=1 if static else 2, no_sync_steps=0 if static else steps,
                    compiled_regions=regions, unique_graphs=len(regions), sync_max_abs=0., graph_breaks=0,
                    reducer_warnings=0, engines=dict(stair_fallback=0, train_captures=int(static),
                                                    train_replays=2 if static else 0),
                    metrics=[{}] * (steps if static else 2 * steps), replay_parity=parity,
                    accumulation_parity=dict(**parity, reference_mbs=2, microbatch=1, grad_accum=2,
                                             grad_norm_relative_error=0.))

    ddp = _synthetic_section(2, path, {})
    ddp.update(backend="nccl", world_size=2, reducer_warnings=0, target_speedup=g._DDP_TARGET,
               min_gradient_cosine=g._MIN_COSINE, compiled_regions=list(g._DDP_REGIONS), checkpoint_large_blocks="auto",
               min_speedup=min(c["summary"][m]["speedup"] for c in ddp["cases"].values() for m in g._MODES),
               ranks=[rank(i, True) for i in range(2)], accumulation_ranks=[rank(i, False) for i in range(2)])
    probe = dict(future_frame_max_abs=0., future_frame_grad_max_abs=0., endpoint_grad_max_abs=1.)
    smoke = dict(**binding, graph_breaks=0, accelerated=True, unique_graphs=len(g._REGIONS), steps=2,
                 engines=dict(stair_fallback=0), causality=dict(t7=probe, t15=probe),
                 export=dict(extra_tensors=0, bitwise_max_abs=0., build_vos_model_strict=True, eval_vos_streaming_strict=True))
    stats = dict(registers=1, stack_B=0, spill_loads_B=0, spill_stores_B=0)
    audit = [dict(kernel=k, atomics=0, div64=0, pred_barriers=0, target="sm_103a",
                  by_mode=dict.fromkeys(("O3", "RA2", "RUL2"), stats)) for k in ("_g65_kl_fwd", "_g65_kl_bwd")]
    bench = _synthetic_section(1, path, {})
    bench.update(gpu_index=1, capability=[10, 3], gpu="GB300", smoke=dict.fromkeys(g._MODES, smoke), audit_sm103a=audit,
                 compile_scope=dict(backend="inductor", mode="default", dynamic=False, fullgraph=True,
                                    optimize_ddp=True, regions=list(g._REGIONS)))
    gate = dict(**binding, passed=True, summary="1 passed")
    report = dict(**binding, files_sha256=dict(student_ckpt=digest), stale_sections=[], version=g._VERSION,
                  commit=g._COMMIT, wave=g._WAVE, source=str(g._SIM / "src"), checkpoint=str(g.SOUP7),
                  pytest_cpu=gate, pytest_gpu1=gate, ddp=ddp, bench=bench)
    for frames in (48, 64):
        report[f"single_rollout_{frames}"] = _rollout_section(binding, frames, ddp=False)
        report[f"rollout_{frames}"] = _rollout_section(binding, frames)
    cases = report["rollout_64"]["cases"]
    bench["speedups"] = g._speedups(report)
    with patch.object(g, "files_sha256", return_value=report["files_sha256"]):
        # Prove the rest of the report passes when the fixture digest is the expected one.
        with patch.object(g, "_S2_STUDENT_SHA256", digest):
            assert g._validate(report) is report
            with patch.dict(cases["512:64"]["ranks"][1]["metrics"][0], step_vetoed=1), pytest.raises(RuntimeError, match="rollout"):
                g._validate(report)
        with pytest.raises(RuntimeError, match="unexpected S2 student_ckpt_sha256"):
            g._validate(report)


@pytest.mark.parametrize("world", [1, 2])
def test_validate_cases_requires_trained_student_and_zero_fallback(world, tmp_path, monkeypatch):
    path = tmp_path / "student.pt"
    path.write_bytes(b"student")
    binding = g._student_binding(path)
    monkeypatch.setattr(g, "_S2_STUDENT_SHA256", binding["student_ckpt_sha256"])
    limits = {(512, 12): 1200., (1024, 4): 2600.}
    section = _synthetic_section(world, path, limits)
    g._validate_cases(section, world)
    with patch.dict(section, iters=1), pytest.raises(RuntimeError, match="100 post-warmup"):
        g._validate_cases(section, world)
    for key in limits:
        with patch.dict(limits, {key: 5000.}), pytest.raises(RuntimeError, match="ms_per_step"):
            g._validate_cases(_synthetic_section(world, path, limits), world)
    case = section["cases"]["1024:16_mbs4"]
    other = tmp_path / "other.pt"
    other.write_bytes(b"another checkpoint")
    alternate = g._student_binding(other)
    with patch.dict(section, alternate), pytest.raises(RuntimeError, match="student_ckpt"):
        g._validate_cases(section, world, binding)
    rows = [case["forward"]["g62"], case["reverse"]["fp8_fast"]]
    rows.append(case["profile"] if world == 1 else rows[1]["ranks"][1])
    for arm in rows:
        for change in (dict(student_ckpt=None), alternate, dict(student_ckpt_sha256=""),
                       dict(student_ckpt_sha256="x"*64), dict(student_ckpt_sha256="0"*64)):
            with patch.dict(arm, change), pytest.raises(RuntimeError, match="student_ckpt"):
                g._validate_cases(section, world)
        for field, value in (("startup_s", 20.), ("startup_s", 15.), ("pgscand_delta", 1)):
            with patch.dict(arm, {field: value}), pytest.raises(RuntimeError, match=field):
                g._validate_cases(section, world)
        with patch.dict(arm["engines"], stair_fallback=1), pytest.raises(RuntimeError, match="staircase fallback"):
            g._validate_cases(section, world)
        with patch.dict(arm["engines"]), pytest.raises(RuntimeError, match="staircase fallback"):
            del arm["engines"]["stair_fallback"]
            g._validate_cases(section, world)


def test_benchmark_rejects_staircase_fallback():
    g._check_staircase({"stair_fallback": 0})
    with pytest.raises(RuntimeError, match="staircase fallback"):
        g._check_staircase({"stair_fallback": 1})


@pytest.mark.parametrize("veto", ["target_vanished", "unknown_void_frames"])
def test_unlabeled_veto_blocks_positive_and_absent_pseudo_labels(veto):
    s = torch.zeros(1, 16, 1, 2, 2, requires_grad=True)
    o = torch.zeros(s.shape[:3], requires_grad=True)
    tm = torch.full_like(s[:, 7::8], 5.)
    tm[:, 1] = -5.
    to = tm[..., 0, 0]
    labels = torch.zeros(s.shape[:2], dtype=torch.bool)
    args = (s, o, tm, to, torch.zeros_like(s, dtype=torch.bool))
    options = dict(label_valid_mask=labels, unlabeled_kd_gate=True)
    control = g._endpoint_kd(*args, **options)
    assert control.occ_gate.all() and control.mask_gate[:, 0].all()
    kd = g._endpoint_kd(*args, **options, **{veto: ~labels})
    assert kd.loss.item() == 0.
    assert all(not grad.any() for grad in torch.autograd.grad(kd.loss, (s, o)))


@pytest.mark.parametrize("args", [[], ["--student-ckpt", "override.pt"]])
def test_benchmark_cli_student_checkpoint(args):
    with patch.object(g.sys, "argv", ["g65", "--bench", *args]), patch.object(g, "benchmark") as bench:
        g.main()
    assert bench.call_args.kwargs["iters"] == 100
    assert bench.call_args.kwargs["student_ckpt"] == (Path("override.pt") if args else g._S2_STUDENT)


def test_rollout_single_chunk_v5_path():
    device = torch.device("cuda" if _GPU else "cpu")
    raw = g._student(device, 64) if _GPU else tiny()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device) if _GPU else ProbeTeacher()
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=47, device=device)
    with g.install_g65_stage3_train_accel(teacher, raw, rollout_chunks=1,
            gdn2_l5_soft_occ_freeze=False, qm_absent_null_sink=False, compile_student=False) as bridge:
        assert not bridge.use_fp8_staircase
        # The independent single-call v5 objective has no rollout aggregation.
        ref = g._Call(bridge)(x, p, target_masks=y)
        out = bridge(x, p, target_masks=y)
        for a, b in zip(out[:6], ref[:6], strict=True):
            assert torch.equal(a, b)
        for a, b in zip(torch.autograd.grad(out.loss, (out.mask_logits, out.occ_logits)),
                        torch.autograd.grad(ref.loss, (ref.mask_logits, ref.occ_logits)), strict=True):
            assert torch.equal(a, b)


@pytest.fixture
def deterministic_rollout():
    # Atomic interpolation backward can otherwise vary even on identical
    # CUDA inputs. Demand exact equality, including for RGB gradients.
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("chunks,window", [(3, 16), (4, 24)])
def test_rollout_causal_gradients_and_veto(chunks, window, deterministic_rollout):
    device = torch.device("cuda" if _GPU else "cpu")
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=47, device=device)
    x, y = (a.repeat(1, chunks, 1, 1, 1) for a in (x, y))
    teacher = ProbeTeacher().to(device)
    void = torch.zeros(x.shape[:2], dtype=torch.bool, device=device)
    lost = torch.zeros_like(void)
    void[:, 7::16] = lost[:, 15::16] = True
    void[:, 4::16] = lost[:, 11::16] = True
    opts = dict(target_masks=y, unknown_void_frames=void, target_vanished=lost,
                label_valid_mask=~(void | lost))
    with g.install_g65_stage3_train_accel(teacher, tiny().to(device), rollout_chunks=chunks,
            teacher_window=window, unlabeled_kd_gate=True) as bridge:
        assert not bridge.cuda_graph
        with pytest.raises(ValueError, match="rollout_chunks"):
            bridge(x[:, :16], p, target_masks=y[:, :16])
        x.requires_grad_()
        out = bridge(x, p, **opts)
        assert out.mask_logits.shape == y.shape and out.teacher_mask_logits.shape == y[:, 7::8].shape
        assert not out.endpoints.mask_gate.any() and not out.endpoints.occ_gate.any()
        for i, (rgb, _) in enumerate(teacher.calls):
            end = 8 * (i+1)
            expected = x[:, :end] if end <= window else torch.cat((x[:, :1], x[:, end-window+1:end]), 1)
            assert torch.equal(rgb, expected)
        grads = torch.autograd.grad(out.loss, (out.mask_logits, out.occ_logits), retain_graph=True)
        for grad in grads:
            assert torch.isfinite(grad).all() and not grad[void | lost].count_nonzero()
            assert all(part.count_nonzero() for part in grad.chunk(chunks, 1))
            assert grad[:, 16::16].count_nonzero()
        # Differentiate the penultimate chunk independently. No future RGB
        # or autograd path through a preceding chunk's state is permitted.
        cut = x.size(1)-16
        def prefix(result, inputs):
            signal = result.mask_logits[:, cut-16:cut].float().mean() + result.occ_logits[:, cut-16:cut].float().mean()
            return torch.autograd.grad(signal, inputs)[0]
        grad = prefix(out, x)
        assert not grad[:, :cut-16].count_nonzero() and not grad[:, cut:].count_nonzero()
        assert grad[:, cut-16:cut].count_nonzero()
        changed = x.detach().clone()
        changed[:, cut:].neg_()
        changed.requires_grad_()
        other = bridge(changed, p, **opts)
        for name in ("mask_logits", "occ_logits", *g._LOGITS):
            n = cut // 8 if name in g._LOGITS else cut
            assert torch.equal(getattr(out, name)[:, :n], getattr(other, name)[:, :n])
        assert torch.equal(grad, prefix(other, changed))
        assert not torch.equal(out.mask_logits[:, cut:], other.mask_logits[:, cut:])
        with torch.no_grad():
            dense = bridge(x, p, target_masks=y)
        assert dense.endpoints.occ_gate.reshape(1, chunks, 2, 1).any(2).all()


@pytest.mark.parametrize("chunks", [True, 0, 2, 5, 3.0])
def test_rollout_invalid_length(chunks):
    with pytest.raises(ValueError, match="rollout_chunks"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks)


def test_rollout_static_ddp_accumulation():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
        x, y = (a.repeat(1, 3, 1, 1, 1) for a in (x, y))
        with g.install_g65_stage3_train_accel(ProbeTeacher(), g.DDP(tiny(), static_graph=True),
                                              rollout_chunks=3) as bridge:
            assert bridge.q4.sync_ddp_denoms
            opt = bridge.make_optimizer(lr=0.)
            opts = dict(target_masks=y, optimizer=opt)
            first = bridge.train_step(x, p, **opts, step_optimizer=False, loss_scale=.5)
            second = bridge.train_step(x, p, **opts, zero_grad=False, loss_scale=.5)
            assert not second["step_vetoed"] and torch.isfinite(second["grad_norm"])
            torch.testing.assert_close(first["grad_norm"]*2, second["grad_norm"])
            assert bridge.stats["rollout_chunks"] == 6
            assert all(t.grad is None or t.grad.isfinite().all() for t in bridge.trainable_parameters())
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def test_rollout_s2_matches_g63b_controller():
    raw = g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT).eval()
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=7)
    stream = g._Rollout(raw)
    with g.g63b.PR2ICUDAGraph128MStreamer(raw, **g.g63b.FULL_CONTROLLER) as ref:
        for chunk in range(4):
            actual = stream(x, p)
            for t in range(16):
                expected = ref.step(x[:, t]) if t or chunk else ref.reset(x[:, 0], p)
                for key in ("mask_logits", "occ_logits"):
                    torch.testing.assert_close(actual[key][:, t:t+1], expected[key], rtol=1e-4, atol=1e-4)
            engine = ref._engine
            assert torch.equal(stream.bank.step, next(iter(engine.kv_banks.values())).step)
            assert stream.bank.step.shape == (1, 14) and stream.bank.valid.all()
            assert stream.ic2_slots.shape[1] == 14
            assert torch.equal(stream.mf_state.step_bank, engine.mf_state.step_bank)
            for name in ("qm_seed", "qm_state", "ic2_slots", "mf_reliability"):
                torch.testing.assert_close(getattr(stream, name), getattr(engine, name), rtol=5e-4, atol=5e-4)
    assert stream.step_idx == 64


def test_rollout_s2_ablation_gradients_and_export():
    device = torch.device("cuda" if _GPU else "cpu")
    raw = g._load_student(g._student(device, 64), g._S2_STUDENT)
    teacher = ProbeTeacher().to(device)
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=7, device=device)
    mixer = raw.blocks[5].mixer
    with torch.no_grad():
        original = raw(x, p, return_aux=False)
    with g.install_g65_stage3_train_accel(teacher, raw, qm_absent_null_sink=True) as bridge:
        with torch.no_grad():
            initial = raw(x, p, return_aux=False)
        for key in ("mask_logits", "occ_logits"):
            assert torch.equal(initial[key], original[key])
        token = raw.qm_refiner.absent_null_sink
        assert token.count_nonzero() == 0
    with g.install_g65_stage3_train_accel(teacher, raw, qm_absent_null_sink=True,
                                          gdn2_l5_soft_occ_freeze=True, rollout_chunks=3) as bridge:
        token = raw.qm_refiner.absent_null_sink
        assert mixer.use_occ_freeze
        # An absent query holds the old memory. The same logits on the
        # prompt and a visible query leave their update coefficients alone.
        coeff = torch.full((1, 3, 1, 1), .5, device=device)
        logits = torch.tensor([[-100., -100., 100.]], device=device)
        decay, erase, write, _ = mixer._apply_occ_freeze(coeff, coeff, coeff, logits, 1, 3)
        assert decay.flatten().tolist() == [.5, 1., .5]
        assert write.flatten().tolist() == [.5, 0., .5]
        assert erase.flatten()[1] < 1e-6
        opts = dict(target_masks=y.repeat(1, 3, 1, 1, 1), optimizer=bridge.make_optimizer())
        result = bridge.train_step(x.repeat(1, 3, 1, 1, 1), p, **opts)
        assert not result["step_vetoed"] and 0 < result["grad_norm"] < float("inf")
        for param in (token, mixer.gate_up.weight, raw.mid_corr_block.mf_bank.mid_occ_head.weight):
            assert param.grad.isfinite().all() and param.grad.count_nonzero()
        assert token.count_nonzero()
    assert not mixer.use_occ_freeze and mixer.occ_freeze_scale is None
    assert "_cross_attn" not in raw.qm_refiner.__dict__
    exported = bridge.export_clean_student()
    assert torch.equal(exported.qm_refiner.absent_null_sink, token)
    assert exported.blocks[5].mixer.use_occ_freeze and not hasattr(exported, "writer_aux")


@pytest.mark.skipif(not _GPU, reason="GB300 required")
def test_rollout_1024_soup7_memory():
    device, _ = g._gpu1()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    with g._make(teacher, 1024, "bf16_exact", False, student_ckpt=g._S2_STUDENT, rollout_chunks=3) as bridge:
        x, p, y = g.g62.procedural_batch(1, 1024, 2, seed=7, device=device)
        x, y = x.repeat(1, 3, 1, 1, 1), y.repeat(1, 3, 1, 1, 1)
        opt = bridge.make_optimizer()
        for _ in range(g._SINGLE_WARMUP + 1):
            bridge.train_step(x, p, target_masks=y, optimizer=opt)
        assert isinstance(bridge._training_plan, g._StaticRollout)
        replays = bridge.stats["train_replays"]
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with g._CaptureDispatch():
                result = bridge.train_step(x, p, target_masks=y, optimizer=opt)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert bridge.stats["train_replays"] == replays + 1
        assert not result["step_vetoed"] and 0 < result["grad_norm"] < float("inf")
        assert torch.cuda.max_memory_allocated(device) <= 210 * 2**30


@torch.no_grad()
@pytest.mark.parametrize("batch,objects", [(1, 1), (1, 2), (2, 1)])
def test_rollout_s2_boundary_admission(deterministic_rollout, batch, objects):
    raw = g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT).eval()
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=8)
    raw.decoder.occ_head[-1].bias.fill_(-6.542870998382568)
    stream = g._Rollout(raw)
    with g.g63b.PR2ICUDAGraph128MStreamer(raw, **g.g63b.FULL_CONTROLLER) as ref:
        ref.reset(x[:, 0], p)
        count = batch * objects
        frames = x.repeat(batch, 1, 1, 1, 1)
        prompts = p.repeat(batch, objects, 1, 1).reshape(count, 1, 64, 64)
        stream._tick(g._expand(frames[:, :1], objects), prompts)
        for tick in (1, 2):
            expected = ref.step(x[:, tick])
            actual = stream._tick(g._expand(frames[:, tick:tick+1], objects), prompts)
            for key in ("mask_logits", "occ_logits"):
                assert torch.equal(actual[key], expected[key].expand_as(actual[key]))
            assert torch.equal(stream.last_quality, ref._engine._last_q.expand(count))
            bank = next(iter(ref._engine.kv_banks.values()))
            for name in ("valid", "step", "phys"):
                assert torch.equal(getattr(stream.bank, name), getattr(bank, name).expand(count, -1))
            if tick == 1:
                assert (stream.last_quality - .12).abs().max() < 1e-6
                assert not stream.bank.valid.any()


def test_q4_two_rank_sparse_global_denominators():
    valid = torch.arange(16)[None] < torch.tensor([[2], [16]])

    def grad(q4, frames):
        masks = torch.ones(*frames.shape, 1, 8, 8)
        occ = torch.zeros(*frames.shape, 1, requires_grad=True)
        loss, _ = q4(torch.zeros_like(masks), masks, occ_logits=occ, valid_frame_mask=frames,
                     valid_objects=torch.ones(len(frames), 1, dtype=torch.bool), return_metrics=False)
        return torch.autograd.grad(loss, occ)[0]

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge:
        expected = grad(bridge.q4, valid)
    with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "get_world_size", return_value=2), \
            g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as bridge:
        assert not bridge.q4.sync_ddp_denoms
        with patch.object(dist, "all_reduce", side_effect=AssertionError("standalone collective")):
            assert torch.equal(grad(bridge.q4, valid), expected)
        bridge.q4.sync_ddp_denoms = True  # simulate both participating ranks
        # Record the actual PR-2K denominator packs, then replay both
        # ranks with identical collective sums and average their gradients.
        packs = [[], []]
        for rank in range(2):
            with patch.object(dist, "all_reduce", lambda x, **kw: packs[rank].append(x.clone())):
                grad(bridge.q4, valid[rank:rank+1])
        assert packs[0] and len(packs[0]) == len(packs[1])
        grads = []
        for rank in range(2):
            other = iter(packs[1-rank])
            with patch.object(dist, "all_reduce", lambda x, **kw: x.add_(next(other))):
                grads.append(grad(bridge.q4, valid[rank:rank+1]))
    assert torch.equal(torch.cat(grads) / 2, expected)
    assert torch.equal(expected[valid][:, 0][1:2], torch.tensor([-.03125]))


@torch.no_grad()
def test_export_lease_cleanup_and_dustbin_roundtrip(tmp_path):
    raw = g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT)
    mf = raw.mid_corr_block.mf_bank
    mf.scale_norm_dustbin, mf.dustbin_ref_tokens = True, 256
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=7)
    native = set(raw.state_dict())
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3,
            gdn2_l5_soft_occ_freeze=True, qm_absent_null_sink=True) as bridge:
        raw.qm_refiner.absent_null_sink.fill_(1.)
        raw.blocks[5].mixer.occ_freeze_bias.fill_(.125)
        expected = raw.eval()(x, p, return_aux=False)["mask_logits"]
        active = bridge.export_clean_student()
        assert torch.equal(active(x, p, return_aux=False)["mask_logits"], expected)
        del active
    assert set(raw.state_dict()) == native
    assert "_cross_attn" not in vars(raw.qm_refiner) and not raw.blocks[5].mixer.use_occ_freeze
    clean = bridge.export_clean_student()
    assert clean.config == raw.config
    assert g.g63b._dustbin_policy(clean) == g.g63b._dustbin_policy(raw)
    with pytest.raises(ValueError, match="dustbin"):
        bridge.export_clean_student(bare=g._student(torch.device("cpu"), 64))
    assert set(g._ABLATION_KEYS) <= clean.state_dict().keys()
    path = tmp_path / "active.pt"
    torch.save(clean.state_dict(), path)
    fresh = g._student(torch.device("cpu"), 64)
    restored = g._load_student(fresh, path).eval()
    assert restored._g65_ablations == clean._g65_ablations
    assert g.g63b._dustbin_policy(restored) == g.g63b._dustbin_policy(raw)
    for key in clean._g65_ablations:
        with pytest.raises(ValueError, match="conflicts"):
            g.install_g65_stage3_train_accel(ProbeTeacher(), restored, **{key: False})
    for options in ({}, clean._g65_ablations):
        with g.install_g65_stage3_train_accel(ProbeTeacher(), restored.train(), rollout_chunks=3, **options) as resumed:
            assert resumed.gdn2_l5_soft_occ_freeze and resumed.qm_absent_null_sink
            assert restored.blocks[5].mixer.occ_freeze_bias == .125
            stream = g._Rollout(restored.eval(), resumed.gdn2_l5_soft_occ_freeze)
            stream._tick(x[:, :1], p)
            query = stream._tick(x[:, 1:2], p)["mask_logits"]
            if options:
                assert torch.equal(query, previous)
            previous = query
    restored.eval()
    assert (restored(x, p, return_aux=False)["mask_logits"] - expected).abs().max().item() == 0.
    torch.save(dict(model_config=dict(scale_norm_dustbin=True), model_state_dict=clean.state_dict()), path)
    with pytest.raises(ValueError, match="model_config"):
        g._load_student(restored, path)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw.train(), rollout_chunks=3) as default:
        assert set(default.export_clean_student().state_dict()) == native


def test_batched_kv_rejection_without_host_lengths():
    model = tiny()
    stream = g._Rollout(model)
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
    # Force different valid prefix lengths for two objects. The rejected
    # slot must be overwritten and padding must receive zero probability.
    with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host read")):
        stream._tick(x[:, :1], p)
        stream._tick(x[:, 1:2], p)
        stream.bank.valid.zero_()
        stream.bank.valid[0, -1] = True
        outputs = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def check(q, k, v, **opts):
            out = sdpa(q, k, v, **opts)
            mask = opts.get("attn_mask")
            if mask is not None:
                assert mask.shape == (2, 1, 1, 48)
                assert mask[0].all() and mask[1, :, :, :32].all() and not mask[1, :, :, 32:].any()
                ref = sdpa(q[1:], k[1:, :, :32], v[1:, :, :32], enable_gqa=opts["enable_gqa"])
                torch.testing.assert_close(out[1:], ref)
                outputs.append(out)
            return out

        with patch.object(g.F, "scaled_dot_product_attention", check):
            stream._tick(x[:, 2:3], p)
    assert len(outputs) == len(model.blocks)

def test_rollout_age_interpreter_padded_storage():
    import subprocess
    import sys
    script = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g65_pr2i_g62_stage3_train_accel_sm103 import g, tiny
x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
s = g._Rollout(tiny())
s._tick(x[:, :1], p)
bank = s.bank
assert bank.phys.stride() == (14, 1)
# A padded source keeps even a faulty second program in bounds.
backing = torch.arange(28)
bank.phys = backing[:14].expand(2, -1)
original = bank.plan_commit
def inspect(*args, **kwargs):
    global phys
    phys = bank.phys
    assert phys.is_contiguous()
    return original(*args, **kwargs)
bank.plan_commit = inspect
s._tick(x[:, 1:2], p)
out = torch.empty_like(phys)
s.g._g28b2_age_plan_kernel[(2,)](bank.step, phys, bank.qual, s.step_t, torch.zeros(2), .12,
    torch.empty_like(bank.step), out, torch.empty_like(bank.qual), torch.empty_like(bank.valid),
    torch.empty(2,13,dtype=torch.long), torch.empty(2,1,dtype=torch.bool))
assert torch.equal(out, backing[:14].expand(2, -1))
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=90,
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))


@pytest.mark.parametrize("length", [37, 64])
def test_mf_tile_sum_cpu_multiple_seeds(length):
    import numpy as np

    x = torch.stack([torch.randn(16, length, generator=torch.Generator().manual_seed(seed))
                     for seed in range(64)]).requires_grad_()
    padded = np.pad(x.detach().numpy(), ((0, 0), (0, 0), (0, 64 - length)))
    out = g._mf_tile_sum(x)
    assert torch.equal(out, torch.from_numpy(padded.sum(axis=-1, keepdims=True)))
    upstream = torch.randn_like(out)
    grad, = torch.autograd.grad(out, x, upstream)
    assert grad.is_contiguous() and torch.equal(grad, upstream.expand_as(x))


def test_mf_exp2_cpu_exact_gradient():
    import numpy as np

    x = torch.randn(16, 64, requires_grad=True)
    expected = torch.from_numpy(np.exp2(x.detach().numpy()))
    out = g._mf_exp2(x)
    assert torch.equal(out, expected)
    upstream = torch.randn_like(out)
    grad, = torch.autograd.grad(out, x, upstream)
    assert torch.equal(grad, upstream * expected * math.log(2.0))


def test_mf_log2_cpu_exact_gradient():
    import numpy as np

    x = (1 + 64 * torch.rand(16, 64)).requires_grad_()
    out = g._mf_log2(x)
    assert torch.equal(out, torch.from_numpy(np.log2(x.detach().numpy())))
    upstream = torch.randn_like(out)
    grad, = torch.autograd.grad(out, x, upstream)
    assert torch.equal(grad, upstream / (x * math.log(2.0)))


@pytest.mark.parametrize("mask,weight,expected,seed", [
    (.5046690702, .2244665027, .279296875, None),
    (torch.tensor(.55).bfloat16().float().sigmoid(), torch.tensor(.9251971244812012).square(), .384765625, None),
    (.6, .1627604216, .2734375, None),
    pytest.param(None, torch.tensor(.8736051321029663).square(), .345703125, 19, id="nonuniform-seed19"),
    pytest.param(None, torch.tensor(.8026307225227356).square(), .330078125 if _GPU else .33203125, 8, id="nonuniform-seed8"),
])
def test_rollout_mf_read_normalization(mask, weight, expected, seed):
    device = g._gpu1()[0] if _GPU else torch.device("cpu")
    _check_mf_read(device, mask, weight, expected, seed, math.log(2048), .5, .5)


@pytest.mark.parametrize("seed,logit,dust,expected,feature,p_dust", [
    (None, None, math.log(1571), .35546875, .56640625, .43359375),
    (8, 2.59375, 7.375986099243164, .404296875, .5625, .4375),
    (19, .90625, 6.403781890869141, .486328125, .7734375, .2275390625),
])
def test_rollout_mf_read_cpu_non_power_of_two_dust(seed, logit, dust, expected, feature, p_dust):
    weight = .5009971857070923 if logit is None else torch.tensor(logit).sigmoid().square()
    _check_mf_read(torch.device("cpu"), .5046690702, weight, expected, seed, dust, feature, p_dust)


@pytest.mark.parametrize("n,weight,dust,expected,feature,p_dust", [
    # Torch exp2 rounds the first mask warp up to .34375.
    (1024, .35127835, math.log(1469), .341796875, .58203125, .41796875),
    (1414, .5009971857070923, math.log(1469), .412109375, .65625, .341796875),
    # Torch log2 rounds the dust probability down to .0218505859375.
    (120, .5009971857070923, 1.6820560693740845, .61328125, .9765625, .02197265625),
])
def test_rollout_mf_read_cpu_dustbin_rounding(n, weight, dust, expected, feature, p_dust):
    _check_mf_read(torch.device("cpu"), .5046690702, weight, expected, None, dust, feature, p_dust, n=n)


def _check_mf_read(device, mask, weight, expected, seed, dust, feature, p_dust, *, n=1024):
    from types import SimpleNamespace

    s = g._Rollout(tiny().to(device))
    s.mf_state = SimpleNamespace(conf_bank=torch.zeros(1, 2, device=device))
    c = 128
    q = torch.zeros(1, n, c, dtype=torch.bfloat16, device=device)
    k = torch.zeros(1, 2, n, c, dtype=q.dtype, device=device)
    q[..., 0] = k[..., 1] = 1.
    masks = torch.ones(1, 2, n, 2, device=device)
    if seed is not None:
        noise = torch.randn(1, n, 1, generator=torch.Generator().manual_seed(seed))
        masks[:, 0] = noise.bfloat16().float().sigmoid()
    else:
        masks[:, 0] = float(mask)
    prev = torch.zeros(1, dtype=torch.int32, device=device)
    wp = torch.tensor([float(weight)], device=device, requires_grad=True)
    one = torch.ones_like(wp)
    dust = torch.tensor([dust], device=device, requires_grad=True)
    args = (q.requires_grad_(), k.requires_grad_(), masks, prev, prev+1, wp, one, one*16,
            dust, torch.zeros(1, n, device=device))
    for s.recompute in (False, True):
        out = s._read_bank(*args, out_buf=None)
        assert out.shape == (1, n, c + 6)
        assert (out[..., :2] == expected).all() and (out[..., -2] == p_dust).all()
        assert torch.equal(out[..., 2:2+c], k[:, 0] * feature)
        assert not out[..., -4:-2].count_nonzero()  # margin and foreground score
        assert torch.equal(out[..., -1], args[-1].to(q.dtype))
        if q.is_cuda:
            # Compare all channels, including feature warp and dustbin, at zero ULP.
            assert torch.equal(out, s.g.g28b2_mf_bank_stream_t1(*args))
        loss = out[..., 0].sum() + out[..., 3].sum() + out[..., -2].sum()
        grads = torch.autograd.grad(loss, (q, k, wp, dust))
        assert all(t.isfinite().all() and t.count_nonzero() for t in grads)
        assert grads[2] > 0
        if not s.recompute:
            baseline, baseline_grads = out.detach(), grads
        else:
            assert torch.equal(out, baseline)
            assert all(torch.equal(a, b) for a, b in zip(grads, baseline_grads, strict=True))


@torch.no_grad()
def test_rollout_nonfinite_midpoint_and_reset():
    raw = g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT).eval()
    raw.decoder.occ_head[-1].bias.fill_(2.)
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=8)
    def corrupt(module, inputs, output):
        result = output.clone()
        result[0, 0] = float("nan")
        return result
    mid = raw.mid_corr_block
    stream = g._Rollout(raw)
    with mid.mid_to_corr.register_forward_hook(corrupt), pytest.raises((ValueError, RuntimeError), match="nonfinite prompt"):
        stream._tick(x[:, :1], p)
    assert stream.step_idx == 0 and not stream.kv and not stream.gdn and not stream.hyena
    for i in (0, 1):
        stream._tick(x[:, i:i+1], p)
    assert stream.bank.valid.sum() == 1
    before = [v.clone() for v in (stream.ic2_slots, stream.qm_state, stream.dec_state.ic2_phi_prev,
                                 stream.dec_state.ic2_fg_dyn_num, stream.bank.step)]
    with mid.mf_bank.mid_mask_head.register_forward_hook(corrupt):
        stream._tick(x[:, 2:3], p)
    assert stream.last_quality == 0 and stream.mf_reliability == 0
    for old, new in zip(before, (stream.ic2_slots, stream.qm_state, stream.dec_state.ic2_phi_prev,
                                 stream.dec_state.ic2_fg_dyn_num, stream.bank.step), strict=True):
        assert torch.equal(old, new)
    prior = stream.gdn[5].S.clone()
    with mid.mid_to_corr.register_forward_hook(corrupt):
        stream._tick(x[:, 3:4], p)
    assert torch.equal(prior, stream.gdn[5].S)
    for i in (4, 5):
        assert stream._tick(x[:, i:i+1], p)["mask_logits"].isfinite().all()

def test_static_rollout_optimizer_no_host_reads():
    class Count(torch.utils._python_dispatch.TorchDispatchMode):
        reads = 0
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.reads += 1
            return func(*args, **(kwargs or {}))

    class EMA:
        def step_if(self, accepted):
            self.accepted = accepted

    class Replay:
        def replay(self):
            pass

    ema = EMA()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3, ema_callback=ema) as b:
        opt = b.make_optimizer()
        p = next(b.trainable_parameters())
        plan = object.__new__(g._StaticRollout)
        plan.inputs = batch = g._TrainBatch(None, None, None)
        plan.grads = [(p, torch.ones_like(p))]
        plan.graph, plan.counts = Replay(), {}
        plan.metrics, plan.norm = torch.ones(len(g._FIELDS)), torch.tensor(1.)
        with Count() as trace:
            plan.step(b, opt, batch)
        assert trace.reads == 0 and ema.accepted
        snapshot = [p.clone(), *(v.clone() for v in opt.state[p].values())]
        plan.norm.fill_(10001.)
        plan.grads[0][1].fill_(float("nan"))
        with Count() as trace:
            plan.step(b, opt, batch)
        assert trace.reads == 0 and not ema.accepted and b.step_vetoed
        for old, new in zip(snapshot, (p, *opt.state[p].values()), strict=True):
            assert torch.equal(old, new)
        assert not p.grad.count_nonzero()
        plan.grads[0][1].fill_(1.)
        plan.norm.fill_(1.)
        plan.step(b, opt, batch)
        assert ema.accepted and opt.state[p]["step"] == 2

@pytest.mark.parametrize("kind", ["hyena", "gdn"])
def test_recurrence_rejects_only_faulted_object(kind):
    import copy
    s = g._Rollout(tiny())
    s.step_idx = 2
    state = s.ss._HyenaBlockState() if kind == "hyena" else s.ss._GDN2BlockState()
    keys = ("short_hist", "h_ring", "z_ring") if kind == "hyena" else ("S", "theta_prev", "WU_prev")
    for key in keys:
        setattr(state, key, torch.ones(2, 3, 2, 2, 2))
    proposed = copy.copy(state)
    for key in keys:
        setattr(proposed, key, getattr(state, key) + 1)
    getattr(proposed, keys[1])[1, 0, 0] = float("nan")
    s._commit_recurrence(state, proposed, 2, False)
    for key in keys:
        assert (getattr(state, key)[0] == 2).all() and (getattr(state, key)[1] == 1).all()
