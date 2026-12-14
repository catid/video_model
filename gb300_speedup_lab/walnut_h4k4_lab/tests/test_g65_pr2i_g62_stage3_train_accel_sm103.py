"""Release, objective, training and graph regression tests for G65."""
from __future__ import annotations

import gc
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

_SRC = Path(__file__).resolve().parents[4] / "cache/walnut_pr2i_src/src"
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
    assert g._VERSION == "v3"
    assert g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    assert len(g.g62.verify_pr2i_stage3_hashes()) == 102
    g._verify()
    if g.g61._source() != _SRC:
        with pytest.raises(RuntimeError, match="disabled"):
            g._verify(False)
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
        a = ref(x, p, **kw)
    with g.install_g65_stage3_train_accel(teacher, student) as bridge:
        b = bridge(x, p, **kw)
        assert all(z[1].isfinite().all() for z in teacher.calls)
        for key in ("loss", "hard_loss", "kd_loss", "writer_aux_loss", "teacher_mask_logits"):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=0, rtol=0)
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
            assert (getattr(out, name) - getattr(expected, name)).abs().max().item() < 2e-5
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
        assert out.endpoints.mask_gate.any()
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
    tm = y[:, 7::8].float() * 6 - 3
    tm[0, 0, 1, 0, 0] = float("nan")
    to = torch.where(y[:, 7::8].any((-1, -2)), 4., -4.)
    args = mask, occ, tm, to, y
    a, b = g.g62.endpoint_kd_loss(*args), g._endpoint_kd(*args)
    assert a.mask_gate.any() and (a.occ_gate & ~a.mask_gate).any()
    for u, v in zip(a, b, strict=True):
        torch.testing.assert_close(u, v, atol=1e-6, rtol=1e-5)
    for u, v in zip(torch.autograd.grad(a.loss, (mask, occ)), torch.autograd.grad(b.loss, (mask, occ)), strict=True):
        torch.testing.assert_close(u, v, atol=1e-7, rtol=1e-5)
    if device == "cuda":
        assert len(g.audit_sm103a()) >= 2


@pytest.mark.parametrize("teacher,student", [(1e8, 0.), (-1e8, 0.), (1e8, 2.), (-1e8, -2.),
                                               (1e8, -1e8), (-1e8, 1e8), (1e8, 1e8), (-1e8, -1e8)])
def test_saturated_finite_mask_kl(teacher, student):
    if not _GPU:
        pytest.skip("GB300 required")
    device, _ = g.g62._gb300()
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

    bridge = SimpleNamespace(student=Wrapper(), _plan=object(), _training_plan=None, _warm=0)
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
