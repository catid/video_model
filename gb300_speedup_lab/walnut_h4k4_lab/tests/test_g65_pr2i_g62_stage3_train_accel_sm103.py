"""Release, objective, training and graph regression tests for G65."""
from __future__ import annotations

import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
from fractions import Fraction
import pickle
from types import MappingProxyType
from datetime import timedelta
import gc
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import weakref
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

_SRC = Path(__file__).resolve().parents[4] / "cache/walnut_pr2k_src/src"
_GPU = os.environ.get("G65_TEST_DEVICE") != "cpu" and torch.cuda.is_available()
with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(_SRC))
    from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g62_pr2i_stage3_realsoup_repin_sm103 import (
        ProbeTeacher, tiny,
    )


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(g, "_WORK", tmp_path)
    monkeypatch.setattr(g, "_PTX", {})
    from second_opt.vos import attention_3d as a, models
    old = (a.FlashAttention3D._forward_from_qkv, a.FlashAttention3D.forward,
           a._kv_provenance_fresh, a._guard_causal_mask_tensor, models.DecoderIterCorr2Pass.forward)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(65)
        yield
    assert not g.g62.g57._BRIDGES and not g.g59._bridges and not g._POLICY_LEASES
    assert not g._PENDING_LOADS and not g._TRANSITIONING_STUDENTS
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
            prepare.assert_called_once_with(raw, qm_absent_null_sink=False, gdn2_l5_soft_occ_freeze=False,
                                            gdn2_l5_occ_freeze_init_bias=None, qm_absent_null_sink_lr_scale=None)
            g65.assert_called_once_with(teacher, ddp.return_value, size=512, teacher_mode=mode)
            assert bridge is g65.return_value
            # Simulate a CUDA device without initializing a CUDA runtime.
            from types import SimpleNamespace
            device = torch.device("cuda", 0)
            with patch.object(teacher, "parameters", side_effect=lambda: iter([SimpleNamespace(device=device)])), \
                    patch.object(g, "g65_ddp_stream") as stream:
                for chunks in (1, 3, 4):
                    g._make(teacher, 512, mode, distributed=True, rollout_chunks=chunks,
                            qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True,
                            gdn2_l5_occ_freeze_init_bias=3.5, qm_absent_null_sink_lr_scale=25.)
                    prepare.assert_called_with(raw, qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True,
                                               gdn2_l5_occ_freeze_init_bias=3.5, qm_absent_null_sink_lr_scale=25.)
                    stream.assert_called_once_with(device)
                    stream.return_value.__enter__.assert_called_once()
                    stream.return_value.__exit__.assert_called_once()
                    stream.reset_mock()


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
    def layout():
        return [(t.data_ptr(), t.stride(), None if t.is_inference() else t._version) for t in teacher.parameters()]

    original_layout = layout()
    result = g._smoke(teacher, mode, steps=2)
    assert result["steps"] == 2 and result["graph_breaks"] == 0 and result["unique_graphs"] > 0
    assert result["engines"]["replays"] == 2 and result["engines"]["stem_calls"] == 2
    for n in (7, 15):
        audit = result["causality"][f"t{n}"]
        assert audit["future_frame_max_abs"] == audit["future_frame_grad_max_abs"] == 0
        assert audit["endpoint_grad_max_abs"] > 0
    assert result["export"]["extra_tensors"] == result["export"]["bitwise_max_abs"] == 0
    assert before == [t.requires_grad for t in teacher.parameters()]
    assert layout() == original_layout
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
        assert b._training_plan is not None and b.stats["train_replays"] == 4
        assert b.stats["train_captures"] == 1 and b.stats["captures"] == 2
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
                             accelerated=True, _rollout_graph=False,
                             teacher=SimpleNamespace(config=SimpleNamespace(d_model=2048)),
                             _lease=SimpleNamespace(_teacher_single_object=True), _train_stream=object(), _group=None)

    bridge._allowed_rollout_chunks = (1,)
    bridge._try_batch_chunks = g.Stage3TrainAccelBridge._try_batch_chunks.__get__(bridge)

    def eligible(x=frames, zero=True, step=True, scale=1.):
        return g.Stage3TrainAccelBridge._can_capture(bridge, x, zero, step, scale)

    with patch.object(g, "_teacher_engines_eligible", return_value=True), \
            patch.object(g, "DDP", Reducer), patch.object(torch.cuda, "default_stream") as default, \
            patch.object(g.dist, "get_backend", return_value="nccl") as backend:
        assert eligible()
        with patch.object(bridge, "accelerated", False):
            assert not eligible()
            with patch.object(bridge, "_rollout_graph", True):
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
    class Wrapper:
        pass

    bridge = object.__new__(g.Stage3TrainAccelBridge)
    bridge.student = Wrapper()
    bridge._current = g._GraphPlans(teacher=object())
    bridge._rollout_chunks = 1
    bridge._rollout_graph = False
    bridge._pool_live = False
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
            with patch.object(b.q4, "forward", wraps=b.q4.forward) as q4:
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
            patch.object(b.q4, "forward", wraps=b.q4.forward) as q4, patch.object(b, "_writer_loss", wraps=b._writer_loss) as writer:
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
        raw.qm_refiner = torch.nn.Identity()
        compiled = object()

        @contextmanager
        def compile_refiner(student, **kwargs):
            if student.qm_refiner._compiled_call_impl is None:
                student.qm_refiner._compiled_call_impl = compiled
                student.qm_refiner._g3_compile_mode = "reduce-overhead"
            yield

        install.side_effect = compile_refiner
        with ExitStack() as stack:
            g._install_student(stack, raw, True)
            assert raw.qm_refiner._compiled_call_impl is compiled
            install.assert_called_once_with(raw, use_fp8_staircase=False, enable_strict_causal_guard=True)
            assert g29._g29_stair_repair_kernel is kernel
        assert raw.qm_refiner._compiled_call_impl is None
        assert not hasattr(raw.qm_refiner, "_g3_compile_mode")
        raw.qm_refiner._compiled_call_impl = compiled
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
        assert raw.qm_refiner._compiled_call_impl is compiled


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
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(_SRC), *sys.path]),
                            CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1"))


def test_offline_sm103a_dense_kl_and_repair_spills(monkeypatch, tmp_path):
    """Compile and assemble without opening a CUDA device."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    audit = g.g62._bind(g.g63b._audit_ptx, _WORK=tmp_path)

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


def test_offline_sm103a_rollout_spills(monkeypatch, tmp_path):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    audit = g.g62._bind(g.g63b._audit_ptx, _WORK=tmp_path)
    seen = set()

    def assemble(fn, dtype, **constants):
        types = dict(Owner="*i32", Rstd="*fp32", Partial="*fp32", eps="fp32")
        if fn.__name__ in g._OUTER_KERNELS:
            types["W"] = "*fp32"
        types.update(dict.fromkeys(("C", "HW", "VB", "Heads", "T", "PD", "LD", "N"), "i32"))
        types.update(dict.fromkeys(constants, "constexpr"))
        sig = {key: types.get(key, dtype) for key in fn.arg_names}
        attrs = {(i,): [["tt.divisibility", 16]] for i, arg in enumerate(sig.values()) if arg.startswith("*")}
        src = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
        obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32),
                               options=dict(num_warps=4, enable_fp_fusion=fn.__name__ in g._KV_KERNELS))
        report = audit(obj.name, obj.asm["ptx"])
        seen.add(report["kernel"])
        assert set(report["by_mode"]) == {"O3", "RA2", "RUL2"}
        for row in report["by_mode"].values():
            assert row["stack_B"] == row["spill_stores_B"] == row["spill_loads_B"] == 0

    for dt in ("*bf16", "*fp16", "*fp32"):
        for flag in (True, False):
            assemble(g._g65_short3_fwd_kernel, dt, HAS_BIAS=flag, BLOCK=512)
            assemble(g._kv_pack_fwd_kernel, dt, HAS_BASE=flag, BLOCK=256)
            assemble(g._kv_materialize_slots_kernel, dt, HAS_BASE=flag, BLOCK=256)
            assemble(g._kv_pack_bwd_kernel, dt, NEED_PK=flag, NEED_PV=flag, BLOCK=256)
        for mask in (31, 15, 28, 16, 7):
            assemble(g._g65_short3_bwd_kernel, dt, NEED=mask, BLOCK=512)
        for c in (1024, 2048):
            assemble(g._g65_outer_fwd_kernel, dt, C=c)
            assemble(g._g65_outer_bwd_kernel, dt, C=c, NEED_V=True, NEED_M=True)
            assemble(g._g65_outer_dw_kernel, dt, C=c, TOKENS=64, CHANNELS=32)
    assert seen == g._SHORT_KERNELS | g._OUTER_KERNELS | g._KV_KERNELS


def _check_short3(device, b, c, h, w, dtype, bias, *, mask=31):
    xs = [torch.randn(b, c, h, w, device=device, dtype=dtype, requires_grad=bool(mask & (1 << i)))
          for i in range(3)]
    weight = torch.randn((c, 1, 3, 1, 1) if bias else (c, 1, 3), device=device, requires_grad=bool(mask & 8))
    offset = torch.randn(c, device=device, requires_grad=bool(mask & 16)) if bias else None
    taps = weight.to(dtype).float().view(1, c, 3, 1, 1)
    ref = sum(x.float() * taps[:, :, i] for i, x in enumerate(xs))
    if bias:
        ref = ref + offset.to(dtype).float().view(1, c, 1, 1)
    ref = ref.to(dtype)
    args = [x for x in (*xs, weight, offset) if x is not None and x.requires_grad]
    dy = torch.randn_like(ref) / (b*h*w)
    expected = torch.autograd.grad(ref, args, dy)
    with g._CaptureDispatch():
        y = g._G65ShortTConv3Fn.apply(*xs, weight, offset)
        actual = torch.autograd.grad(y, args, dy)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    for arg, a, e in zip(args, actual, expected, strict=True):
        # Different FP32 reduction orders can straddle a rounding midpoint
        # when parameter gradients pass back through the activation dtype.
        if arg is weight or arg is offset:
            rtol, atol = {torch.bfloat16: (1e-2, 2e-4), torch.float16: (1e-3, 1e-4),
                          torch.float32: (0, 1e-5)}[dtype]
        else:
            rtol = atol = 0
        torch.testing.assert_close(a, e, rtol=rtol, atol=atol)


def _check_outer(device, b, c, h, w, dtype, *, mask=7):
    from types import SimpleNamespace
    from second_opt.vos.hyena_nd import HyenaND3D

    v = torch.randn(b, 3*c, 1, h, w, dtype=dtype, device=device).chunk(3, 1)[2].requires_grad_(bool(mask & 1))
    mixed = torch.randn(v.shape, dtype=dtype, device=device, requires_grad=bool(mask & 2))
    weight = torch.randn(c, device=device, requires_grad=bool(mask & 4))
    m = SimpleNamespace(_rmsnorm_cf_pytorch=HyenaND3D._rmsnorm_cf_pytorch,
                        rms_norm_eps=1e-6, out_norm_w=weight, wo=None)
    args = [t for t in (v, mixed, weight) if t.requires_grad]
    ref = g._Rollout._hyena_outer_gate(m, v, mixed)
    dy = torch.randn_like(ref) / math.sqrt(b*h*w)
    expected = torch.autograd.grad(ref, args, dy)
    with g._CaptureDispatch():
        fn = g._G65HyenaOuterGateNormFn if weight.dtype == dtype else g._G65HyenaOuterGateFP32WeightFn
        y = fn.apply(v, mixed, weight, m.rms_norm_eps)
        actual = torch.autograd.grad(y, args, dy)
    assert y.shape == (b, 1, h, w, c) and y.is_contiguous()
    for a, e in zip((y, *actual), (ref, *expected), strict=True):
        rtol = {torch.bfloat16: 8e-3, torch.float16: 1e-3, torch.float32: 1e-5}[a.dtype]
        torch.testing.assert_close(a, e, rtol=rtol, atol=1e-5)


@pytest.mark.skipif(not _GPU or not g._sm103(torch.device("cuda")), reason="SM103 required")
@pytest.mark.parametrize("b", [1, 2, 4])
@pytest.mark.parametrize("h", [32, 64])
@pytest.mark.parametrize("bias", [True, False])
def test_g65_short3_cuda(b, h, bias):
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        _check_short3("cuda", b, 3072, h, h, dtype, bias)


@pytest.mark.skipif(not _GPU or not g._sm103(torch.device("cuda")), reason="SM103 required")
@pytest.mark.parametrize("b", [1, 2, 4])
@pytest.mark.parametrize("h", [32, 64])
@pytest.mark.parametrize("c", [1024, 2048])
def test_g65_outer_cuda(b, h, c):
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        _check_outer("cuda", b, c, h, h, dtype)


@pytest.mark.skipif(not _GPU or not g._sm103(torch.device("cuda")), reason="SM103 required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_g65_rollout_cuda_gradient_masks(dtype):
    for mask in range(1, 32):
        _check_short3("cuda", 2, 192, 5, 11, dtype, True, mask=mask)
    for mask in range(1, 8):
        _check_outer("cuda", 2, 2048, 5, 11, dtype, mask=mask)


@pytest.mark.parametrize("shape", [(0, 2, 2), (1, 0, 2), (1, 2, 0)])
def test_g65_empty_rollout_geometry(shape):
    b, h, w = shape
    frames = torch.empty(b, 16, 3, h, w)
    prompt = torch.empty(b, 1, h, w)
    x = torch.empty(b, 3, h, w)
    kv = torch.empty(b, 1, h, w)
    chunk = g._KVChunk(None, None, kv, 1, 0)
    with pytest.raises(ValueError, match="nonempty"):
        g._prepare_chunk(frames, prompt)
    with pytest.raises(ValueError, match="short3"):
        g._G65ShortTConv3Fn.apply(x, x, x, torch.empty(3, 1, 3), None)
    with pytest.raises(ValueError, match="nonempty"):
        g._G65HyenaOuterGateNormFn.apply(x.unsqueeze(2), x.unsqueeze(2), torch.empty(3), 1e-6)
    with pytest.raises(ValueError, match="nonempty"):
        chunk.pack(kv, kv, kv, kv, torch.zeros(b, dtype=torch.long), 0, 1)


def test_g65_outer_invalid_geometry():
    x = torch.randn(2, 8, 1, 3, 3)
    w = torch.ones(8)
    for v, mixed, weight in (
            (x, x.flatten()[:1], w), (x.squeeze(2), x.squeeze(2), w),
            (x, x, w[:1]), (x, x, w[None]), (x, x, torch.ones(16)[::2]),
            (x.transpose(-1, -2), x, w), (x, x.transpose(-1, -2), w),
            (x, x.half(), w), (x, x, w.half()), (x, x, w.to("meta")),
            (x.half(), x.half(), w), (x, x.to("meta"), w)):
        with pytest.raises(ValueError, match="outer gate"):
            g._G65HyenaOuterGateNormFn.apply(v, mixed, weight, 1e-6)
    for c in (3, 4096):
        v = torch.ones(1, c, 1, 1, 1)
        with pytest.raises(ValueError, match="outer gate"):
            g._G65HyenaOuterGateNormFn.apply(v, v, torch.ones(c), 1e-6)


def test_g65_outer_kv_int64_offsets():
    import ast
    from types import SimpleNamespace

    # Run the actual kernel address expressions with int32 launch arguments.
    # Slicing the AST before memory operations avoids multi-GB allocations.
    def offsets(kernel, grid, names, **values):
        def i32(n):
            return torch.tensor(n, dtype=torch.int32)

        # Use one-element tensors so PyTorch does not narrow a 64-bit
        # zero-dimensional scalar when adding it to a 32-bit vector.
        tl = SimpleNamespace(int32=torch.int32, int64=torch.int64,
                             program_id=lambda axis: i32(grid[axis]).view(1),
                             arange=lambda a, b: torch.arange(a, b, dtype=torch.int32),
                             cast=lambda x, dtype: x.to(dtype).view(1), cdiv=lambda x, n: (x + n - 1) // n)
        tree = ast.parse(inspect.getsource(kernel.fn))
        assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                       and ast.unparse(node.targets[0]) in names]
        env = dict(tl=tl, **{key: i32(value) for key, value in values.items()})
        for node in sorted(assignments, key=lambda node: node.lineno):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<kernel offset>", "exec"), env)
        return env

    hw = 1025 ** 2
    expected = 2048 * hw - 1
    assert expected > 2**31 - 1
    for kernel in (g._g65_outer_fwd_kernel, g._g65_outer_bwd_kernel):
        addr = offsets(kernel, (hw - 1,), {"t", "c", "j"}, HW=hw, C=2048)["j"]
        assert addr.dtype == torch.int64 and addr[-1] == expected
    addr = offsets(g._g65_outer_dw_kernel, ((hw - 1) // 64, 63, 0), {"p", "c", "j"},
                   HW=hw, TOKENS=64, CHANNELS=32)["j"]
    assert addr.dtype == torch.int64 and addr[-1, (hw - 1) % 64] == expected

    pd, ld = 256, 1 << 28
    for kernel, pitch, pos in ((g._kv_pack_fwd_kernel, "out", "dst"), (g._kv_pack_bwd_kernel, "src", "pos")):
        env = offsets(kernel, (1 + 14 * (ld // 256), 1),
                      {"(tile, bh)", "(PD, LD)", "prompt_tiles", "tiles", "s", "j", pitch, pos},
                      PD=pd, LD=ld, BLOCK=256, N=15)
        assert env[pitch].dtype == torch.int64 and env[pitch] == pd + 15 * ld
        assert env[pos][0] == (pd + 15 * ld) + pd + 14 * ld


def test_g65_kv_materialize_rejects_short_base():
    x = torch.ones(1, 1, 2, 4)
    base = torch.ones(1, 1, 14, 2, 4)
    chunk = g._KVChunk(base, base, x, 1, 0)
    with patch.object(torch.cuda, "device") as launch, pytest.raises(ValueError, match="KV pack geometry"):
        chunk.materialize()
    launch.assert_not_called()


def test_g65_kv_invalid_geometry():
    p, x = torch.ones(2, 2, 5, 4), torch.ones(2, 2, 3, 4)
    base = torch.ones(2, 2, 15, 3, 4)
    chunk = g._KVChunk(base, base, x, 2, 0)
    chunk.k.zero_()
    chunk.v.zero_()

    def reject(pk=p, pv=p, kh=x, vh=x, u=0, n=1):
        with pytest.raises(ValueError, match="KV"):
            g._G65KVPackStepFn.apply(pk, pv, kh, vh, chunk.dep, chunk, u, n)

    for n in (-1, 16):
        reject(n=n)
    for u in (-1, 2):
        reject(u=u)
    reject(pv=p.flatten()[:1])
    reject(pk=p[:1], pv=p[:1])
    reject(kh=x[:1])
    reject(vh=x.half())
    reject(pk=p.to("meta"))
    reject(kh=x.transpose(0, 1))
    for name, invalid in (("owner", chunk.owner.long()), ("owner", chunk.owner[:, :-1]),
                          ("owner", chunk.owner.to("meta")), ("v", chunk.v[:1]),
                          ("base", (base, base[:, :, :14].contiguous())),
                          ("base", (base.transpose(0, 1), base))):
        with patch.object(chunk, name, invalid):
            reject()
    assert not chunk.k.count_nonzero() and not chunk.v.count_nonzero()


def test_g65_short3_malformed_parameters():
    m = _tiny_hyena().blocks[1].mixer
    conv = m.short_conv_t
    c = 3*m.d_model
    x = torch.empty(1, c, 2, 2)
    assert g._Rollout._can_fuse_hyena(m)
    for key, tensor in (("weight", torch.empty(c-1, 1, 3, 1, 1)), ("weight", torch.empty(c, 3, 1)),
                        ("weight", torch.empty(c, 1, 6)[..., ::2]), ("bias", torch.empty(1)),
                        ("bias", torch.empty(c, 1)), ("bias", torch.empty(c, device="meta"))):
        with patch.object(conv, key, torch.nn.Parameter(tensor)):
            assert not g._Rollout._can_fuse_hyena(m)
            with pytest.raises(ValueError, match="short3"):
                g._G65ShortTConv3Fn.apply(x, x, x, conv.weight, conv.bias)
    for attr in ("in_channels", "out_channels", "groups"):
        with patch.object(conv, attr, 2*c):
            assert not g._Rollout._can_fuse_hyena(m)


def _kv_problem(device, b, dtype, ticks, heads=2, lk=9, d=32):
    def pair(l):
        return tuple(torch.randn(b, heads, l, d, device=device, dtype=dtype, requires_grad=True)
                     for _ in range(2))

    prompt = pair(2*lk+1)
    writes = [pair(lk) for _ in range(ticks)]
    # Each row rejects different consecutive ticks. Accepted writes wrap
    # across all 15 physical addresses, including the spare.
    time = torch.arange(ticks, device=device)[:, None]
    rows = torch.arange(b, device=device)
    slots = torch.cat((torch.zeros_like(rows[None]), ((time[:-1]+rows) % 5 >= 2).long().cumsum(0))) % 15
    grads = [tuple(x.detach() for x in pair(2*lk+1 + min(i+1, 15)*lk)) for i in range(ticks)]
    return prompt, writes, slots, grads


def _kv_run(problem, length, *, fast, repeat=False, first=0):
    prompt, writes, slots, grads = problem
    b, heads, lk, d = writes[0][0].shape
    rows = torch.arange(b, device=prompt[0].device)
    hs = torch.arange(heads, device=rows.device)
    base = (None, None)
    result = []
    for start in range(0, len(writes), length):
        stop = min(start + length, len(writes))
        if fast:
            chunk = g._KVChunk(*base, writes[start][0], stop-start+first, first)
        elif start == 0:
            base = tuple(t.new_zeros((b, heads, 15, lk, d)) for t in prompt)
        outputs, upstream = [], []
        for i in range(start, stop):
            n = min(i+1, 15)
            if fast:
                packed = chunk.pack(*prompt, *writes[i], slots[i], i-start+first, n)
            else:
                idx = (rows[:, None], hs, slots[i, :, None])
                base = tuple(x.index_put(idx, t) for x, t in zip(base, writes[i], strict=True))
                packed = tuple(torch.cat((p, x[:, :, :n].flatten(2, 3)), 2)
                               for p, x in zip(prompt, base, strict=True))
            outputs.extend(packed)
            upstream.extend(grads[i])
        if fast:
            base = chunk.materialize()
            outputs.append(chunk.dep)
            upstream.append(torch.zeros_like(chunk.dep))
        result.extend(x.detach() for x in outputs[:2*(stop-start)])
        base = tuple(x.detach() for x in base)
        result.extend(base)
        args = [t for pair in writes[start:stop] for t in pair]
        if start == 0:
            args = [*prompt, *args]
        if repeat:
            # A prefix-only loss starts backward before the last write.
            previous = slice(2*(stop-start-2), 2*(stop-start-1))
            partial = torch.autograd.grad(outputs[previous], args, upstream[previous],
                                          retain_graph=True, allow_unused=True)
            result.extend(x for x in partial if x is not None)
        result.extend(torch.autograd.grad(outputs, args, upstream))
        if fast:
            assert not chunk.bwd_tasks
        prompt = tuple(p.detach() for p in prompt)
    return result


def _assert_kv_equal(actual, expected):
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=0, rtol=0)


@pytest.mark.skipif(not _GPU or not g._sm103(torch.device("cuda")), reason="SM103 required")
@pytest.mark.parametrize("b", [1, 2, 4])
def test_g65_kv_cuda_chunks_and_graph(b):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        problem = _kv_problem("cuda", b, torch.bfloat16, 64)
        expected = _kv_run(problem, 16, fast=False)
        with g._CaptureDispatch():
            warm = _kv_run(problem, 16, fast=True)
        _assert_kv_equal(warm, expected)
        assert {row["kernel"] for row in g.audit_sm103a()} == g._KV_KERNELS
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), g._CaptureDispatch():
            actual = _kv_run(problem, 16, fast=True)
        prompt, writes, slots, grads = problem
        for period in (None, 3, 7):
            if period is not None:
                with torch.no_grad():
                    for tensor in (*prompt, *[x for pair in writes + grads for x in pair]):
                        tensor.normal_()
                    time = torch.arange(len(writes)-1, device=slots.device)[:, None]
                    rows = torch.arange(b, device=slots.device)
                    slots[1:].copy_(((time + rows) % period != 0).long().cumsum(0) % 15)
                expected = _kv_run(problem, 16, fast=False)
            graph.replay()
            _assert_kv_equal(actual, expected)
    torch.cuda.current_stream().wait_stream(stream)


def _check_kv_rollout_boundary():
    # Exercise dispatch and detach with CPU storage under the Triton interpreter.
    stream = g._Rollout(tiny().train())
    prompt, writes, slots, _ = _kv_problem("cpu", 2, torch.float32, 5, heads=1, lk=2, d=4)
    stream.rows = torch.arange(2)
    stream._kv_heads[1] = torch.arange(1)
    stream.kv[0] = (*prompt, None, None)
    expected = tuple(t.new_zeros(2, 1, 15, 2, 4) for t in prompt)
    with patch.object(g, "_sm103", return_value=True):
        for i, (kh, vh) in enumerate(writes):
            stream.step_idx = i+1
            stream._chunk_len, stream._chunk_tick = ((3, i+1) if i < 2 else (2, i-2))
            if i == 4:
                stream._chunk_len, stream._chunk_tick = 33, 0
            stream.slot = slots[i]
            with patch.object(torch.Tensor, "is_cuda", property(lambda t: t is kh)), torch.set_grad_enabled(i != 3):
                packed = stream._pack_kv(0, kh, vh)
            assert bool(stream._kv_chunks) == (i < 3)
            for t, p, x, y in zip(expected, prompt, (kh, vh), packed, strict=True):
                t[stream.rows, :, slots[i]] = x.detach()
                assert torch.equal(y, torch.cat((p, t[:, :, :i+1].flatten(2, 3)), 2))
            if i in (1, 3, 4):
                stream.detach()
                assert not stream._kv_chunks
                assert all(not t.requires_grad for t in stream.kv[0])
                _assert_kv_equal(stream.kv[0][2:], expected)
    stream.close()


def _check_kv_nested_and_pruned():
    prompt, writes, _, _ = _kv_problem("cpu", 1, torch.float32, 2, heads=1, lk=2, d=4)
    chunk = g._KVChunk(None, None, writes[0][0], 2, 0)
    first = chunk.pack(*prompt, *writes[0], torch.tensor([0]), 0, 1)
    last = chunk.pack(*prompt, *writes[1], torch.tensor([1]), 1, 2)
    aux = 3 * first[0].sum() + 5 * first[1].sum()
    loss = last[0].sum() + 2 * last[1].sum()
    expected = tuple(torch.full_like(t, i+1) for i, t in enumerate(writes[1]))
    _assert_kv_equal(torch.autograd.grad(loss, writes[1], retain_graph=True), expected)
    assert not chunk.bwd_tasks

    def abort(grads):
        raise RuntimeError("aborted backward")

    with first[0].grad_fn.register_prehook(abort), pytest.raises(RuntimeError, match="aborted backward"):
        torch.autograd.grad(loss, writes[0], retain_graph=True)
    assert not chunk.bwd_tasks
    nested = []

    def reenter(grads):
        handle.remove()
        outer = torch._C._current_graph_task_id()
        assert set(chunk.bwd_tasks) == {outer}
        nested.extend(torch.autograd.grad(aux, writes[0], retain_graph=True))
        assert set(chunk.bwd_tasks) == {outer}

    handle = first[0].grad_fn.register_prehook(reenter)
    _assert_kv_equal(torch.autograd.grad(loss, writes[0]), expected)
    _assert_kv_equal(nested, [torch.full_like(t, v) for t, v in zip(writes[0], (3, 5), strict=True)])
    assert not chunk.bwd_tasks


def _check_kv_grad_transition():
    for evaluation, strided in ((True, False), (False, True), (True, True)):
        stream = g._Rollout(tiny().train())
        prompt, writes, _, _ = _kv_problem("cpu", 1, torch.float32, 2, heads=1, lk=2, d=4)
        stream.kv[0] = (*prompt, None, None)
        stream.step_idx, stream._chunk_len, stream._chunk_tick = 1, 2, 0
        stream.slot = torch.tensor([0])
        with patch.object(g, "_sm103", return_value=True), patch.object(torch.Tensor, "is_cuda", True):
            stream._pack_kv(0, *writes[0])
            stream.step_idx, stream._chunk_tick = 2, 1
            stream.slot = torch.tensor([1])
            stream.model.train(not evaluation)
            with pytest.raises(RuntimeError, match="cannot switch KV"):
                stream._pack_kv(0, *[x.double() for x in writes[1]])
            if strided:
                def view(x):
                    return x.transpose(-1, -2).contiguous().transpose(-1, -2)
                stream.kv[0] = (*map(view, prompt), None, None)
                pair = tuple(map(view, writes[1]))
            else:
                pair = writes[1]
            packed = stream._pack_kv(0, *pair)
        ref = [torch.cat(parts, 2) for parts in zip(prompt, *writes, strict=True)]
        _assert_kv_equal(packed, ref)
        args = (*prompt, *writes[0], *writes[1])
        upstream = [torch.randn_like(t) for t in packed]
        _assert_kv_equal(torch.autograd.grad(packed, args, upstream), torch.autograd.grad(ref, args, upstream))
        stream.close()


def _check_kv_owner_bounds():
    # Row 1 is a canary. An unguarded row-0 owner == T would read or
    # accumulate gradients into row 1, still inside the test allocation.
    x = torch.full((2, 1, 1, 4), 7., requires_grad=True)
    base = torch.ones(2, 1, 15, 1, 4)
    chunk = g._KVChunk(base, base, x, 1, 0)
    chunk.owner[0, 0] = 1
    k, v = chunk.pack(x.detach(), x.detach(), x, x, torch.ones(2, dtype=torch.long), 0, 2)
    for packed, materialized in zip((k, v), chunk.materialize(), strict=True):
        assert not packed[0, :, 1].count_nonzero() and not materialized[0, :, 0].count_nonzero()
        assert packed[1, :, 1].eq(1).all() and materialized[1, :, 0].eq(1).all()
    (k[:, :, 1].sum() + v[:, :, 1].sum()).backward()
    assert x.grad is not None and not x.grad.count_nonzero()


def test_g65_rollout_kernels_cpu_interpreter():
    script = """
from contextlib import nullcontext
from gb300_speedup_lab.walnut_h4k4_lab.tests import test_g65_pr2i_g62_stage3_train_accel_sm103 as test
g, torch = test.g, test.torch
torch.random.default_generator.manual_seed(65)
g._remember = lambda _: None
torch.cuda.device = lambda _: nullcontext()
for mask in range(1, 32):
    test._check_short3("cpu", 2, 9, 5, 11, torch.float32, bool(mask & 16), mask=mask)
for mask in range(1, 8):
    test._check_outer("cpu", 2, 32, 3, 5, torch.float32, mask=mask)
test._check_outer("cpu", 2, 32, 3, 5, torch.float16)
problem = test._kv_problem("cpu", 2, torch.float32, 9, heads=1, lk=2, d=4)
with g._CaptureDispatch():
    actual = test._kv_run(problem, 5, fast=True, repeat=True, first=1)
expected = test._kv_run(problem, 5, fast=False, repeat=True, first=1)
test._assert_kv_equal(actual, expected)
test._check_kv_rollout_boundary()
test._check_kv_nested_and_pruned()
test._check_kv_grad_transition()
test._check_kv_owner_bounds()
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=90,
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(_SRC), *sys.path]),
                            TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", G65_TEST_DEVICE="cpu"))


def _offline_hring_audit():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    audit = g.g62._bind(g.g63b._audit_ptx, _WORK=g._WORK)
    for length in range(1, 17):
        for dtype in ("*fp32", "*bf16"):
            history = (dtype,) * length
            types = dict(H=history, DH=history, DY=dtype, Out=dtype, K="*fp32", Sc="*fp32",
                         DK="*fp32", B="i32", C="i32", HW="i32")
            for fn in (g._g65_hring_tuple_fwd_kernel, g._g65_hring_tuple_bwd_dh_kernel,
                       g._g65_hring_tuple_bwd_dk_kernel):
                sig = {name: types.get(name, "constexpr") for name in fn.arg_names}
                attrs = {}
                for i, arg in enumerate(sig.values()):
                    if isinstance(arg, tuple):
                        for j in range(length):
                            attrs[i, j] = [["tt.divisibility", 16]]
                    elif arg.startswith("*"):
                        attrs[i,] = [["tt.divisibility", 16]]
                constants = dict(L=length, BLOCK=512)
                masks = (None,)
                if "REQ_MASK" in sig:
                    full = (1 << length) - 1
                    masks = sorted({full, full & 0x5555, (1 << max(1, length // 2)) - 1})
                for mask in masks:
                    if mask is not None:
                        constants["REQ_MASK"] = mask
                    src = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
                    obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32))
                    yield audit(obj.name, obj.asm["ptx"])
                    if length == 1:
                        # Triton specializes scalar launch arguments equal to one.
                        ones = {key: 1 for key in ("B", "C", "HW") if key in sig}
                        single = {**sig, **dict.fromkeys(ones, "constexpr")}
                        src = ASTSource(fn, single, constexprs={**constants, **ones}, attrs=attrs)
                        obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32))
                        yield audit(obj.name, obj.asm["ptx"])


def test_g65_hring_tuple_tconv_parity_and_spills(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    device = torch.device("cuda" if _GPU else "cpu")
    c = 7
    for length in (1, 3, 16, 19):
        for b in (1, 2):
            for h, w in ((19, 29), (29, 19)):
                # A truncated tap table, strided history and non-contiguous cotangent.
                k = torch.randn(1, c, length + 3, device=device)[:, :, :length].requires_grad_()
                scalar = b == 2 and h > w
                sc = torch.randn(() if scalar else (1, c, 1), device=device, requires_grad=True)
                dtype = torch.bfloat16 if h > w else torch.float32
                history = []
                for lag in range(length):
                    req = (lag < (length + 1) // 2 if b == 1 else lag % 2 == 0)
                    if scalar and length == 3:
                        req = False
                    history.append(torch.randn(b, c, w, h, device=device, dtype=dtype)
                                   .transpose(2, 3).requires_grad_(req))
                y = g._G65HRingTupleTConv.apply(k, sc, *history)
                assert y.shape == (b, c, 1, h, w) and y.dtype == dtype
                dy = torch.randn(b, c, 1, w, h, device=device, dtype=dtype).transpose(3, 4)
                y.backward(dy)
                args = (k, sc, *history)
                kr, sr, *hr = [x.detach().double().requires_grad_(x.requires_grad) for x in args]
                ref = (torch.stack(hr, 2) * kr[..., None, None]).sum(2)
                ref = (ref + hr[0] * sr.reshape(1, -1, 1, 1)).unsqueeze(2)
                ref.backward(dy.double())
                tol = 8e-3 if dtype == torch.bfloat16 else 3e-6
                torch.testing.assert_close(y.double(), ref, atol=3e-6, rtol=tol)
                for x, xr in zip(args, (kr, sr, *hr), strict=True):
                    if not x.requires_grad:
                        assert x.grad is None
                    elif x is k or x is sc:
                        torch.testing.assert_close(x.grad.double(), xr.grad, atol=6e-5, rtol=3e-6)
                    else:
                        torch.testing.assert_close(x.grad.double(), xr.grad, atol=2e-6, rtol=tol)
    reports = g.audit_sm103a() if g._sm103(device) else list(_offline_hring_audit())
    assert {row["kernel"] for row in reports} == {
        "_g65_hring_tuple_fwd_kernel", "_g65_hring_tuple_bwd_dh_kernel", "_g65_hring_tuple_bwd_dk_kernel"}
    for row in reports:
        assert set(row["by_mode"]) == {"O3", "RA2", "RUL2"}
        for stats in row["by_mode"].values():
            assert stats["stack_B"] == stats["spill_stores_B"] == stats["spill_loads_B"] == 0


@pytest.mark.parametrize("channels", [1, 4])
def test_g65_hring_single_tap_independent_gradients(channels):
    device = torch.device("cuda" if _GPU else "cpu")
    k = torch.ones(1, channels, 1, device=device, requires_grad=True)
    sc = torch.ones(() if channels == 1 else k.shape, device=device, requires_grad=True)
    x = torch.ones(1, channels, 1, 1, device=device)
    for count in (1, 2):
        g._G65HRingTupleTConv.apply(k, sc, x).sum().backward()
        assert k.grad.data_ptr() != sc.grad.data_ptr()
        assert (k.grad == count).all() and (sc.grad == count).all()
    sc.grad.mul_(3)
    assert (k.grad == 2).all()
    k.grad.mul_(5)
    assert (sc.grad == 6).all() and (k.grad == 10).all()


def test_g65_hring_fallback_dtype_and_grid():
    def run(dtype):
        args = [torch.randn(shape, dtype=dtype, requires_grad=True)
                for shape in ((1, 2, 2), (), (1, 2, 2, 2), (1, 2, 2, 2))]
        out = g._G65HRingTupleTConv.apply(*args)
        assert not out.grad_fn.fast and out.dtype == dtype
        return args

    with patch.object(g, "_sm103", return_value=True):
        run(torch.float16)
        assert torch.autograd.gradcheck(g._G65HRingTupleTConv.apply, run(torch.float64))
        # Meta tensors exercise the actual grid boundary without allocating 128 MiB.
        args = [torch.empty(shape, device="meta", requires_grad=True)
                for shape in ((1, 1, 1), (), (1, 1, 65536, 512))]
        assert not g._G65HRingTupleTConv.apply(*args).grad_fn.fast


def _tiny_hyena(mode="2d_plus_1d_causal", *, film_mode="none", **kwargs):
    from second_opt.vos.hyena_nd import HyenaND3D

    model = tiny()
    block = model.blocks[1]
    block.kind = "H"
    block.mixer = HyenaND3D(64, l_cache=(16, 4, 4), film_mode=film_mode, backend="pytorch",
                            causal_temporal=True, spatial_temporal_mode=mode, short_conv_mode="separable", **kwargs)
    return model


@pytest.mark.parametrize("kwargs", [{"d_in": 32}, {"use_out_proj": False}])
def test_g65_hyena_projection_layout(kwargs):
    stream = g._Rollout(_tiny_hyena(**kwargs))
    m = stream.model.blocks[1].mixer
    stock, physical, fused = (stream.ss._HyenaBlockState() for _ in range(3))
    for i in range(3):
        stream.step_idx = i
        x = torch.randn(2, 1, 4, 4, m.d_in)
        opts = dict(step_idx=i, max_hist=stream.cfg.eff_hyena_history)
        expected = stream.ss._hyena_step(m, x, stock, **opts)
        for y in (stream._hyena_reference(m, x, physical), stream._hyena_cuda_step(m, x, fused, **opts)):
            torch.testing.assert_close(y, expected, atol=3e-6, rtol=1e-4)
    stream.close()


@torch.no_grad()
@pytest.mark.parametrize("use_out_proj", [False, True])
@pytest.mark.parametrize("seed", range(128))
def test_g65_hyena_bf16_parity_and_promotion(seed, use_out_proj):
    torch.random.default_generator.manual_seed(seed)
    stream = g._Rollout(_tiny_hyena(use_out_proj=use_out_proj))
    mixer = stream.model.blocks[1].mixer
    stock, physical, fused = (stream.ss._HyenaBlockState() for _ in range(3))
    for i in range(18):
        stream.step_idx = i
        x = torch.randn(2, 1, 4, 4, 64)
        opts = dict(step_idx=i, max_hist=stream.cfg.eff_hyena_history)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=i < 16):
            expected = stream.ss._hyena_step(mixer, x, stock, **opts)
            for y in (stream._hyena_reference(mixer, x, physical), stream._hyena_cuda_step(mixer, x, fused, **opts)):
                assert y.dtype == expected.dtype == (torch.bfloat16 if i < 16 else torch.float32)
                if i < 16:
                    assert torch.equal(y, expected)
                else:
                    torch.testing.assert_close(y, expected, atol=3e-6, rtol=1e-4)
        for name in ("short_hist", "h_ring"):
            assert getattr(physical, name).dtype == getattr(stock, name).dtype
            assert all(t.dtype == getattr(stock, name).dtype for t in getattr(fused, name))
    stream.close()


def test_g65_hyena_global_hook():
    stream = g._Rollout(_tiny_hyena())
    mixer = stream.model.blocks[1].mixer
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=18)
    seen = []
    handle = torch.nn.modules.module.register_module_forward_hook(lambda m, args, out: seen.append(m))
    try:
        stream._tick(x[:, :1], p)
        assert seen.count(mixer) == seen.count(mixer.short_conv_t) == 1
    finally:
        handle.remove()
        stream.close()


@pytest.mark.parametrize("from_stem", [False, True])
def test_g65_hyena_dynamic_hook(from_stem):
    model = _tiny_hyena()
    m = model.blocks[1].mixer
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=18)

    def run(force_stock):
        stream = g._Rollout(model)
        calls = []

        def hook(module, inputs, output):
            calls.append(stream.step_idx)
            return output + .25

        with ExitStack() as stack:
            if force_stock:
                stack.enter_context(patch.object(stream, "_can_fuse_hyena", return_value=False))

            def install(*args):
                stack.enter_context(m.short_conv_t.register_forward_hook(hook))

            if from_stem:
                stack.enter_context(model.stem.register_forward_hook(install))
            first = stream._tick(x[:, :1], p)
            if not from_stem:
                install()
            second = stream._tick(x[:, 1:2], p)
            assert calls == ([0, 1] if from_stem else [1])
        third = stream._tick(x[:, 2:3], p)
        stream.close()
        return first, second, third

    expected = run(True)
    actual = run(False)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    actual[-1]["mask_logits"].square().mean().backward()
    assert m.wq.weight.grad.isfinite().all()


def test_g65_hyena_tuple_hook_switch():
    stream = g._Rollout(_tiny_hyena())
    m = stream.model.blocks[1].mixer
    stock, old = stream.ss._HyenaBlockState(), stream.ss._HyenaBlockState()
    calls = []
    for i in range(4):
        stream.step_idx = i
        x = torch.randn(2, 1, 4, 4, 64)
        opts = dict(step_idx=i, max_hist=16)
        expected = stream.ss._hyena_step(m, x, stock, **opts)
        state = copy.copy(old)
        with ExitStack() as stack:
            if i == 2:
                for sub in (m, m.short_conv_t, m.wo):
                    stack.enter_context(sub.register_forward_hook(lambda mod, *_: calls.append(mod)))
                    assert not stream._can_fuse_hyena(m)
            actual = stream._hyena_cuda_step(m, x, state, **opts)
        stream._commit_recurrence(old, state, 2, False)
        assert isinstance(old.h_ring, tuple) == (i < 2)
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=1e-4)
    assert calls == [m.short_conv_t, m.wo, m]
    actual.square().mean().backward()
    assert m.short_conv_t.weight.grad.isfinite().all()
    stream.close()


@pytest.mark.parametrize("name", ["wq", "wk", "wv", "wo", "short_conv", "short_conv_t", "mixer"])
def test_g65_hyena_dynamic_pre_and_backward_hooks(name):
    stream = g._Rollout(_tiny_hyena())
    m = stream.model.blocks[1].mixer
    sub = m if name == "mixer" else getattr(m, name)
    state = stream.ss._HyenaBlockState()
    x = torch.randn(1, 1, 4, 4, 64, requires_grad=True)
    stream._hyena_cuda_step(m, x, state, step_idx=0, max_hist=16)
    calls = []
    with sub.register_full_backward_hook(lambda *_: calls.append("backward")):
        assert not stream._can_fuse_hyena(m)
        with sub.register_forward_pre_hook(lambda *_: calls.append("pre")):
            stream._hyena_cuda_step(m, x, state, step_idx=1, max_hist=16).sum().backward()
    assert calls == ["pre", "backward"]
    assert stream._can_fuse_hyena(m)
    stream.close()


@torch.no_grad()
def test_g65_hyena_bf16_history():
    stream = g._Rollout(_tiny_hyena())
    mixer = stream.model.blocks[1].mixer
    assert stream._can_fuse_hyena(mixer)
    ref, actual = stream.ss._HyenaBlockState(), stream.ss._HyenaBlockState()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for i in range(4):
            x = torch.randn(2, 1, 4, 4, 64, dtype=torch.bfloat16)
            expected = stream.ss._hyena_step(mixer, x, ref, step_idx=i, max_hist=16)
            got = stream._hyena_cuda_step(mixer, x, actual, step_idx=i, max_hist=16)
            assert all(t.dtype == torch.bfloat16 for t in (*actual.h_ring, *actual.short_hist))
            assert torch.equal(got, expected)
    stream.close()


@torch.no_grad()
def test_g65_hyena_cuda_step_respects_overrides():
    stream = g._Rollout(_tiny_hyena())
    mixer = stream.model.blocks[1].mixer
    state = stream.ss._HyenaBlockState()
    x = torch.randn(1, 1, 4, 4, 64)
    calls = []
    with mixer.short_conv_t.register_forward_hook(lambda *args: calls.append(1)), \
            patch.object(mixer.wq, "forward", wraps=mixer.wq.forward) as projection:
        stream._hyena_cuda_step(mixer, x, state, step_idx=0, max_hist=16)
        projection.assert_called_once()
    assert calls == [1]
    stream._hyena_cuda_step(mixer, x, state, step_idx=1, max_hist=16)
    assert torch.is_tensor(state.h_ring) and state.h_ring.size(2) == 2
    stream.close()


@pytest.mark.parametrize("mode", ["3d", "2d_plus_1d_causal"])
def test_g65_hyena_hook_and_second_chunk_kernel_gradients(mode):
    model = _tiny_hyena(mode)
    mixer = model.blocks[1].mixer
    stream = g._Rollout(model)
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=13)
    calls = []
    with mixer.short_conv_t.register_forward_hook(lambda *args: calls.append(1)):
        stream(x[:, :2], p)
    assert calls == [1, 1]
    state = stream.hyena[1]
    assert state.kern_3d_fft is state.kern_hw_fft is state.kern_t_exp is None
    # Removing the hook must not switch the layout of an existing history.
    with patch.object(stream.ss, "_hyena_step", wraps=stream.ss._hyena_step) as step:
        result = stream(x[:, 2:4], p)
        assert step.call_count == 2
    result["mask_logits"].square().mean().backward()
    grads = [v.grad for v in mixer.kernel_gen.parameters() if v.grad is not None]
    assert grads and all(t.isfinite().all() for t in grads) and any(t.count_nonzero() for t in grads)
    stream.close()


def test_g65_tuple_history_guards_newest_and_detaches():
    stream = g._Rollout(tiny())
    old = stream.ss._HyenaBlockState()
    candidate = copy.copy(old)
    previous = torch.ones(3, 2, 3, 4, requires_grad=True)
    spatial, short = previous.clone(), previous.clone()
    spatial[0, 0, 0, 0] = float("nan")
    short[1, 0, 0, 0] = float("inf")
    candidate.h_ring = (spatial, previous)
    candidate.short_hist = (previous, short)
    with pytest.raises(RuntimeError, match="nonfinite prompt recurrent state"):
        stream._commit_recurrence(old, candidate, 3, False)
    assert old.h_ring is old.short_hist is None
    stream.step_idx = 1
    stream._commit_recurrence(old, candidate, 3, False)
    assert old.h_ring[1] is previous and old.short_hist[0] is previous
    for new in (old.h_ring[0], old.short_hist[1]):
        assert not new[:2].count_nonzero() and torch.equal(new[2], previous[2])
    stream.hyena[0] = old
    old.kern_hw_fft = old.kern_t_exp = previous
    stream.detach()
    assert old.kern_hw_fft is old.kern_t_exp is None
    assert all(not t.requires_grad for t in (*old.h_ring, *old.short_hist))
    assert old.h_ring[1].data_ptr() == previous.data_ptr()
    stream.close()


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


def _kernel_audit(names):
    stats = dict(registers=1, stack_B=0, spill_loads_B=0, spill_stores_B=0)
    return [dict(kernel=k, atomics=0, div64=0, pred_barriers=0, target="sm_103a",
                 by_mode=dict.fromkeys(("O3", "RA2", "RUL2"), stats)) for k in sorted(names)]


def test_g65_rollout_exact_replica_sync():
    from types import SimpleNamespace
    model = torch.nn.Linear(2, 1, bias=False)
    bridge = SimpleNamespace(trainable=model)
    with patch.object(dist, "broadcast"), patch.object(dist, "all_reduce") as reduce:
        assert g._sync_max_abs(bridge) == 0.
        assert reduce.call_args.kwargs["op"] == dist.ReduceOp.MAX
        for diff in (1e-8, math.inf, math.nan):
            reduce.side_effect = lambda delta, op: delta.fill_(diff)
            with pytest.raises(RuntimeError, match="replicas diverged"):
                g._sync_max_abs(bridge)


def test_g65_rollout_exact_gradient_sync():
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.tensor([[3., 4.]])
    remote = torch.tensor([3., 4.])
    presence = torch.tensor([1, 0], dtype=torch.int32)

    def reduce(value, op):
        other = presence if value.dtype == torch.int32 else remote
        combine = {dist.ReduceOp.MIN: torch.minimum, dist.ReduceOp.MAX: torch.maximum}[op]
        value.copy_(combine(value, other))

    with patch.object(dist, "all_reduce", side_effect=reduce):
        assert g._grad_sync_max_abs(model) == 0.
        presence[1] = 1
        with pytest.raises(RuntimeError, match="presence"):
            g._grad_sync_max_abs(model)
        presence[1] = 0
        remote = remote.flip(0)  # Equal norm, different gradient.
        with pytest.raises(RuntimeError, match="gradients diverged"):
            g._grad_sync_max_abs(model)
        assert torch.equal(model.weight.grad, torch.tensor([[3., 4.]]))
        for bad in (math.inf, math.nan):
            model.weight.grad.fill_(bad)
            remote.fill_(bad)
            with pytest.raises(RuntimeError, match="gradients diverged"):
                g._grad_sync_max_abs(model)


def test_g65_rollout_kernel_evidence():
    all_names = g._KL_KERNELS | g._ROLLOUT_KERNELS
    assert g._valid_kernel_set(all_names | {"_g65_repair_counts"})
    assert not g._valid_kernel_set(all_names | {"unexpected"})
    assert g._valid_kernel_set(g._KL_KERNELS, rollout=False)
    assert not g._valid_kernel_set(g._KL_KERNELS)
    for missing in all_names:
        with pytest.raises(RuntimeError, match="missing kernel audit"):
            g._validate_kernel_audit(_kernel_audit(all_names - {missing}))


def _rollout_section(binding, frames, *, ddp=True, samples=g._MIN_ITERS):
    warmup = (g._ddp_warmup_steps(frames//16) if ddp else g._SINGLE_WARMUP) + 1
    cases = {}
    for size, mbs in ((512, 2), (1024, 1)):
        ms = (4500. if size == 512 else 6500.) * (frames / 48.)
        ranks = []
        for rank, (host, _) in enumerate(g._HOSTS):
            engines = dict(stair_fallback=0, vetoed_steps=0, train_replays=samples+1,
                           train_captures=1, stem_calls=(warmup+samples)*(frames//8-1),
                           prefix_calls=(warmup+samples)*(frames//8), rollout_chunks=(warmup+samples)*(frames//16))
            ranks.append(dict(**binding, hw=size, frames=frames, mbs=mbs, objects=2, warmup=warmup,
                iters=samples, step_ms=[ms]*samples, ms_per_step=ms, peak_vram_gib=210., engines=engines,
                options={"rollout_chunks": frames//16}, hard_gt_only=False, backend="nccl", world_size=2,
                rank=rank, hostname=host, gpu_index=1, gpu="GB300", sync_max_abs=0., grad_sync_max_abs=0.,
                metrics=[dict(dict.fromkeys(g._FIELDS, 1.), step_vetoed=0) for _ in range(warmup+samples)]))
        cases[f"{size}:{frames}"] = dict(ranks=ranks) if ddp else ranks[0]
    return dict(**binding, cases=cases, audit_sm103a=_kernel_audit(g._KL_KERNELS | g._ROLLOUT_KERNELS))


def test_rollout_metrics_require_exact_dict_without_reading_spoofed_class():
    class Spoof:
        @property
        def __class__(self):
            pytest.fail("read spoofed __class__")

    class Metrics(dict):
        pass

    row = dict(dict.fromkeys(g._FIELDS, 1.), step_vetoed=0)
    assert g._valid_rollout_metrics(row)
    assert not g._valid_rollout_metrics(Metrics(row))
    assert not g._valid_rollout_metrics(Spoof())

    class Label(str):
        def __hash__(self):
            return hash("grad_norm")

        def __eq__(self, other):
            pytest.fail("compared a disguised metric key")

    row[Label("wrong")] = row.pop("grad_norm")
    assert not g._valid_rollout_metrics(row)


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
        for field in ("sync_max_abs", "grad_sync_max_abs"):
            with patch.dict(row), pytest.raises(RuntimeError, match="rollout"):
                del row[field]
                validate(section, frames, binding)
            for delta in (None, False, 1e-12, float("nan"), float("inf")):
                with patch.dict(row, {field: delta}), pytest.raises(RuntimeError, match="rollout"):
                    validate(section, frames, binding)
        for name in ("train_captures", "stem_calls", "prefix_calls"):
            with patch.dict(row["engines"]), pytest.raises(RuntimeError, match="rollout"):
                del row["engines"][name]
                validate(section, frames, binding)
            with patch.dict(row["engines"], {name: 2}), pytest.raises(RuntimeError, match="rollout"):
                validate(section, frames, binding)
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
        stub(g, "audit_sm103a", return_value=section["audit_sm103a"])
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
    audit = _kernel_audit(g._KL_KERNELS)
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
            with patch.dict(report["rollout_64"], audit_sm103a=audit), pytest.raises(RuntimeError, match="kernel audit"):
                g._validate(report)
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


def _init_single_rank_cpu_group():
    # A real one-rank reducer can use in-memory collectives on socketless hosts.
    try:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    except RuntimeError as exc:
        if "Cannot resolve 127.0.0.1" not in str(exc) and "Operation not permitted" not in str(exc):
            raise
        from torch.testing._internal.distributed import multi_threaded_pg  # noqa: F401 (registers backend)
        dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)


def test_ddp_mutation_keeps_native_q4_denominators():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        with g.install_g65_stage3_train_accel(ProbeTeacher(), g.DDP(tiny())) as b:
            criterion = b.q4
            assert criterion.sync_ddp_denoms
            criterion.sync_ddp_denoms = False
            x, p, y = g.g62.procedural_batch(1, 64, 1, seed=9)
            # Native Q4 omits its packets for a one-rank group.
            with patch.object(dist, "get_world_size", return_value=2), patch.object(dist, "all_reduce") as reduce:
                b.train_step(x, p, target_masks=y, optimizer=b.make_optimizer())
            assert criterion.sync_ddp_denoms
            sizes = [call.args[0].numel() for call in reduce.call_args_list if call.args[0].dtype == torch.float32]
            assert 2 in sizes and 3 in sizes
    finally:
        dist.destroy_process_group()


def test_rollout_static_ddp_accumulation():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
        x, y = (a.repeat(1, 3, 1, 1, 1) for a in (x, y))
        with g.install_g65_stage3_train_accel(ProbeTeacher(), g.DDP(tiny(), static_graph=True),
                                              rollout_chunks=3) as bridge:
            assert bridge.q4.sync_ddp_denoms
            opt = bridge.make_optimizer(lr=0.)
            opts = dict(target_masks=y, optimizer=opt)
            with patch.object(bridge, "_shared_pool", return_value=object()) as pool, \
                    patch.object(torch.cuda, "use_mem_pool") as use:
                first = bridge.train_step(x, p, **opts, step_optimizer=False, loss_scale=.5)
                second = bridge.train_step(x, p, **opts, zero_grad=False, loss_scale=.5)
                pool.assert_not_called()
                use.assert_not_called()
            assert not second["step_vetoed"] and torch.isfinite(second["grad_norm"])
            torch.testing.assert_close(first["grad_norm"]*2, second["grad_norm"])
            assert bridge.stats["rollout_chunks"] == 6
            assert all(t.grad is None or t.grad.isfinite().all() for t in bridge.trainable_parameters())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not _GPU or not g._sm103(torch.device("cuda")), reason="SM103 required")
def test_g65_rollout_batched_bk2_fast_hyena_gpu():
    device = torch.device("cuda")
    raw = g._load_student(g._student(device, 128), g._S2_STUDENT).train()
    x, p, _ = g.g62.procedural_batch(1, 128, 2, seed=77, device=device)
    # Cross a truncation boundary after a prompt-only chunk. The next
    # chunk starts with detached history and shares every RGB projection.
    def train(stream):
        stream.recompute = True
        raw.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            stream(x[:, :1], p)
            result = stream(x[:, 1:5], p)
            loss = sum(t.float().square().mean() for t in result.values())
        loss.backward()
        grads = torch.cat([param.grad.detach().flatten().float()
                           for param in raw.parameters() if param.grad is not None])
        return {key: t.detach().float() for key, t in result.items()}, grads

    serial = g._Rollout(raw)
    try:
        with patch.object(serial, "_batch_objects", return_value=False), \
                patch.object(g._Rollout, "_hyena_cuda_step", staticmethod(serial.ss._hyena_step)):
            expected, ref_grad = train(serial)
        assert len(serial.engines) == 2
    finally:
        serial.close()

    stream = g._Rollout(raw)
    calls = []
    stem = stream.g._StatelessStemPropagate
    forward = stem.forward

    def count(module, rgb):
        calls.append(rgb.shape)
        return forward(module, rgb)

    try:
        with patch.object(stem, "forward", count), g._CaptureDispatch():
            actual, grad = train(stream)
        assert calls == [(1, 3, 128, 128)] * 4
        assert not hasattr(stream, "engines") and stream.bank.step.shape == (2, 14)
        assert stream.hyena and stream.step_idx == 5
        for state in stream.hyena.values():
            assert isinstance(state.h_ring, tuple) and isinstance(state.short_hist, tuple)
            assert all(t.dtype == torch.bfloat16 for t in (*state.h_ring, *state.short_hist))
            assert state.kern_hw_fft is state.kern_t_exp is None
            assert all(not t.requires_grad for t in (*state.h_ring, *state.short_hist))
        for key, ref in expected.items():
            assert actual[key].shape == ref.shape
            assert (actual[key] - ref).norm() <= .04 * ref.norm() + 1e-3
        assert g.F.cosine_similarity(grad.double(), ref_grad.double(), dim=0) >= .999

        def corrupt(module, inputs, out):
            bad = out.clone()
            bad[0, 0] = float("nan")
            return bad

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            previous = stream.gdn[5].S[0].clone()
            with raw.mid_corr_block.mid_to_corr.register_forward_hook(corrupt):
                stream(x[:, 5:6], p)
            assert torch.equal(previous, stream.gdn[5].S[0])
            for state in stream.hyena.values():
                assert all(t.isfinite().all() for t in (*state.h_ring, *state.short_hist))
            recovered = stream(x[:, 6:8], p)
            assert all(t.isfinite().all() for t in recovered.values())
    finally:
        stream.close()
    assert not hasattr(stream, "_shared_stem")

    # Inject a bad history after computing the delta so only the sticky
    # prompt check can reject it. The other object must remain usable.
    stream = g._Rollout(raw)
    commit = stream._commit_recurrence

    def reject_first(old, state, b, physical):
        if not stream.step_idx and isinstance(getattr(state, "h_ring", None), tuple):
            state.h_ring[0][0].fill_(float("nan"))
        commit(old, state, b, physical)

    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), g._CaptureDispatch(), \
                patch.object(stream, "_commit_recurrence", reject_first):
            first = stream(x[:, :1], p)
            histories = [state.h_ring[0] for state in stream.hyena.values()]
            second = stream(x[:, 1:3], p)
        assert all(not t[0].count_nonzero() for t in histories)
        for out in (first, second):
            assert out["occ_logits"][..., 0].isnan().all()
            assert out["occ_logits"][..., 1].isfinite().all()
    finally:
        stream.close()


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
    with ExitStack() as stack:
        stack.callback(delattr, raw.qm_refiner, "absent_null_sink")
        g._install_sink(raw, stack)
        with torch.no_grad():
            initial = raw(x, p, return_aux=False)
        for key in ("mask_logits", "occ_logits"):
            assert torch.equal(initial[key], original[key])
        token = raw.qm_refiner.absent_null_sink
        assert token.count_nonzero() == 0
    block = raw.blocks[5]
    old_flags = block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze
    # The accelerated RGB window expects the teacher to expose its stem.
    teacher.stem = torch.nn.Identity()
    with g.install_g65_stage3_train_accel(teacher, raw, qm_absent_null_sink=True,
                                          gdn2_l5_soft_occ_freeze=True) as bridge:
        assert bridge.accelerated is g._sm103(device)
        assert block._gdn2_accepts_occ_freeze and block._gdn2_qkv_accepts_occ_freeze
        assert set(bridge._installed_ablation_keys) == set(g._ABLATION_KEYS)
        if not _GPU:
            batch = g._TrainBatch(x, p, y)
            with patch.object(torch.cuda, "current_stream"):
                key = bridge._training_signature(batch)
                with patch.object(block, "_gdn2_qkv_accepts_occ_freeze", False):
                    assert key != bridge._training_signature(batch)
                for name in g._ABLATION_KEYS:
                    owner, attr = name.rsplit(".", 1)
                    module = raw.get_submodule(owner)
                    value = getattr(module, attr)
                    replacement = value.detach().clone()
                    if isinstance(value, torch.nn.Parameter):
                        replacement = torch.nn.Parameter(replacement)
                    setattr(module, attr, replacement)
                    assert key != bridge._training_signature(batch)
                    setattr(module, attr, value)
    assert old_flags == (block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze)
    assert raw.qm_refiner._compiled_call_impl is None
    assert not hasattr(raw.qm_refiner, "absent_null_sink") and not mixer.use_occ_freeze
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
        assert set(bridge._installed_ablation_keys) == set(g._ABLATION_KEYS)
        for name in ("qm_absent_null_sink", "gdn2_l5_soft_occ_freeze"):
            with pytest.raises(AttributeError):
                setattr(bridge, name, torch.tensor(False))
            # Teardown must still follow installation if internal flags drift.
            setattr(bridge, "_" + name, False)
    assert not mixer.use_occ_freeze and mixer.occ_freeze_scale is None
    assert "_cross_attn" not in raw.qm_refiner.__dict__
    exported = bridge.export_clean_student()
    assert torch.equal(exported.qm_refiner.absent_null_sink, token)
    assert exported.blocks[5].mixer.use_occ_freeze and not hasattr(exported, "writer_aux")
    restored = exported.blocks[5]
    assert restored._gdn2_qkv_accepts_occ_freeze
    restored._gdn2_accepts_occ_freeze = restored._gdn2_qkv_accepts_occ_freeze = False
    scale = restored.mixer.occ_freeze_scale
    with ExitStack() as stack:
        assert g._soft_freeze(exported, stack) == ()
        assert restored._gdn2_accepts_occ_freeze and restored._gdn2_qkv_accepts_occ_freeze
        assert restored.mixer.occ_freeze_scale is scale
    assert not restored._gdn2_accepts_occ_freeze and not restored._gdn2_qkv_accepts_occ_freeze
    exported.load_state_dict(exported.state_dict())
    assert restored._gdn2_accepts_occ_freeze and restored._gdn2_qkv_accepts_occ_freeze


@pytest.mark.skipif(not _GPU, reason="GB300 required")
@pytest.mark.parametrize("chunks,window,mode", [(3, 16, "bf16_exact"), (4, 24, "fp8_fast")])
def test_rollout_1024_soup7_memory(chunks, window, mode, monkeypatch):
    from second_opt.vos import hyena_nd as hyena

    device, _ = g._gpu1()
    for name in ("_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE"):
        monkeypatch.setattr(hyena, name, {})
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    with g._make(teacher, 1024, mode, False, student_ckpt=g._S2_STUDENT,
                 rollout_chunks=chunks, teacher_window=window) as bridge:
        x, p, y = g.g62.procedural_batch(1, 1024, 2, seed=7, device=device)
        x, y = x.repeat(1, chunks, 1, 1, 1), y.repeat(1, chunks, 1, 1, 1)
        opt = bridge.make_optimizer()
        for _ in range(g._SINGLE_WARMUP + 1):
            bridge.train_step(x, p, target_masks=y, optimizer=opt)
        plan = bridge._training_plan
        assert isinstance(plan, g._StaticRollout)
        replays = bridge.stats["train_replays"]
        refs = [weakref.ref(t) for table in hyena._W10_DFT1D_TABLE_CACHE.values() for t in table.values()]
        _churn_hyena_tables(hyena, device)
        assert refs and all(r() is not None and any(r() is x for x in plan.pins) for r in refs)
        before = bridge.student.blocks[0].mixer.short_conv_t.weight.detach().clone()
        x[:, -1].neg_()
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with g._CaptureDispatch():
                result = bridge.train_step(x, p, target_masks=y, optimizer=opt)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert bridge._training_plan is plan and bridge.stats["train_replays"] == replays + 1
        assert g._training_values(result).isfinite().all()
        assert not result["step_vetoed"] and 0 < result["grad_norm"] < float("inf")
        assert not torch.equal(before, bridge.student.blocks[0].mixer.short_conv_t.weight)
        assert torch.cuda.max_memory_allocated(device) <= 210 * 2**30
    assert not plan.pins and all(r() is None for r in refs)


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
def test_u1_rope_dustbin_export_and_checkpoint_roundtrip(tmp_path):
    raw = tiny()
    native = raw.state_dict()
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=78)
    with g.build_g65_stage3_train_accel_bridge(
            ProbeTeacher(), raw, u1_ref_hw=(64, 64), scale_norm_dustbin=True, dustbin_ref_tokens=4096) as bridge:
        raw.blocks[0].mixer.set_fov_norm_rope(False, ref_hw=(32, 48))
        raw.anchor_cv_in.dustbin_ref_tokens = 256
        rope = dict(fov_norm_rope=True, rope_ref_hw=[64, 64], overrides={
            "blocks.0.mixer": dict(fov_norm_rope=False, rope_ref_hw=[32, 48])})
        dust = dict(scale_norm_dustbin=True, dustbin_ref_tokens=4096, overrides={
            "anchor_cv_in": dict(scale_norm_dustbin=True, dustbin_ref_tokens=256)})
        assert raw.state_dict()._metadata[""]["g65_u1_rope"] == rope
        aux = bridge.state_dict_with_aux()
        raw.blocks[0].mixer.set_fov_norm_rope(True, ref_hw=(64, 64))
        bridge.load_state_dict_with_aux(aux)
        assert g.g63b._u1_rope_policy(raw) == rope
        bare = tiny()
        g.g63b._restore_dustbin(bare, dust)
        with pytest.raises(ValueError, match="u1_rope"):
            bridge.export_clean_student(bare=bare)
        expected = raw.eval()(frames, prompt, return_aux=False)["mask_logits"]
        active = bridge.export_clean_student()
    path = tmp_path / "policies.pt"
    for clean in (active, bridge.export_clean_student()):
        state = clean.state_dict()
        assert state.keys() == native.keys()
        assert g.g63b._checkpoint_u1_rope({}, state) == rope
        assert g.g63b._checkpoint_dustbin({}, state) == dust
        assert all(torch.equal(value, native[name]) for name, value in state.items())
        assert torch.equal(clean(frames, prompt, return_aux=False)["mask_logits"], expected)
    for payload in (state, dict(model_state_dict=dict(state), u1_rope_policy=rope, dustbin_policy=dust)):
        torch.save(payload, path)
        restored = g._load_student(tiny(), path)
        assert g.g63b._u1_rope_policy(restored) == rope
        assert g.g63b._dustbin_policy(restored) == dust
        assert torch.equal(restored.eval()(frames, prompt, return_aux=False)["mask_logits"], expected)
    for key, conflict in (("u1_rope", dict(rope, rope_ref_hw=[48, 48])),
                          ("dustbin", dict(dust, dustbin_ref_tokens=1024))):
        torch.save(dict(model_state_dict=state, **{key + "_policy": conflict}), path)
        with pytest.raises(ValueError, match="conflicting checkpoint " + key):
            g._load_student(tiny(), path)


@torch.no_grad()
def test_u1_rope_dustbin_lease_and_legacy_checkpoint(tmp_path):
    raw = tiny()
    raw.blocks[0].mixer._rope_ref_hw = None
    raw.blocks[1].mixer.set_fov_norm_rope(True, ref_hw=(48, 32))
    raw.anchor_cv_in.dustbin_ref_tokens = 256
    rope, dust = g.g63b._u1_rope_policy(raw), g.g63b._dustbin_policy(raw)
    frames, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=78)
    expected = raw.eval()(frames, prompt, return_aux=False)["mask_logits"]
    path = tmp_path / "legacy.pt"
    torch.save(raw.state_dict(), path)
    with patch.object(g.g63b, "apply_u1_rope_and_dustbin_policy") as apply, \
            patch.object(g.g63b, "_restore_u1_rope") as restore, patch.object(g.g63b, "_restore_dustbin") as apply_dust:
        g._load_student(raw, path)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), raw.train()):
            pass
        apply.assert_not_called()
        restore.assert_not_called()
        apply_dust.assert_not_called()
    assert torch.equal(raw.eval()(frames, prompt, return_aux=False)["mask_logits"], expected)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw.train(), u1_ref_hw=(64, 64), dustbin_ref_tokens=4096):
        assert g.g63b._u1_rope_policy(raw) == dict(fov_norm_rope=True, rope_ref_hw=[64, 64])
        assert g.g63b._dustbin_policy(raw) == dict(scale_norm_dustbin=True, dustbin_ref_tokens=4096)
    assert g.g63b._u1_rope_policy(raw) == rope
    assert raw.blocks[0].mixer._rope_ref_hw is None and not hasattr(raw, "_g63b_u1_base")
    assert g.g63b._dustbin_policy(raw) == dust
    assert torch.equal(raw.eval()(frames, prompt, return_aux=False)["mask_logits"], expected)


def _policy_hooks(raw):
    return tuple(tuple(registry) for registry in
                 (raw._state_dict_hooks, raw._load_state_dict_pre_hooks, raw._load_state_dict_post_hooks))


def _policies(raw):
    return g.g63b._dustbin_policy(raw), g.g63b._u1_rope_policy(raw)


@pytest.mark.parametrize("external", [False, True])
def test_g65_aux_policy_default_resume_resave(external):
    def student():
        return g.g63b._student(torch.device("cpu"), 64) if external else tiny()

    raw = student()
    hooks = _policy_hooks(raw)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, u1_ref_hw=(64, 48),
                                          dustbin_ref_tokens=4096) as bridge:
        next(g.g63b._rope_mixers(raw))[1].set_fov_norm_rope(False, ref_hw=(48, 32))
        raw.anchor_cv_in.dustbin_ref_tokens = 256
        dust, rope = _policies(raw)
        assert "overrides" in dust and "overrides" in rope
        state = bridge.state_dict_with_aux()
    assert _policy_hooks(raw) == hooks
    for _ in range(2):
        raw = student()
        hooks = _policy_hooks(raw)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as resumed:
            resumed.load_state_dict_with_aux(state)
            assert _policies(raw) == (dust, rope)
            state = resumed.state_dict_with_aux()
            assert state._metadata["student"]["g65_dustbin"] == dust
            assert state._metadata["student"]["g65_u1_rope"] == rope
            resumed.load_state_dict_with_aux(dict(state))
            assert _policies(raw) == (dust, rope)
        assert _policy_hooks(raw) == hooks


@pytest.mark.parametrize("first_closes_first", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_g65_policy_overlap(first_closes_first, explicit):
    teacher, raw = ProbeTeacher(), tiny()
    raw.blocks[1].mixer.set_fov_norm_rope(False, ref_hw=(48, 32))
    raw.anchor_cv_in.dustbin_ref_tokens = 256
    initial, hooks = _policies(raw), _policy_hooks(raw)
    options = dict(u1_ref_hw=(64, 64), dustbin_ref_tokens=4096)
    with ExitStack() as stack:
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, **options))
        active, installed = _policies(raw), _policy_hooks(raw)
        load = raw.load_state_dict
        for conflict in (dict(u1_ref_hw=(48, 48)), dict(dustbin_ref_tokens=2048), dict(scale_norm_dustbin=False)):
            with patch.object(g, "_init_bridge") as init, pytest.raises(RuntimeError, match="conflicting active"):
                g.install_g65_stage3_train_accel(teacher, raw, **conflict)
            init.assert_not_called()
            assert (_policies(raw), _policy_hooks(raw)) == (active, installed)
        with patch.object(g.g63b, "apply_u1_rope_and_dustbin_policy") as apply:
            b = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, **(options if explicit else {})))
            apply.assert_not_called()
        assert _policy_hooks(raw) == installed
        first, last = (a, b) if first_closes_first else (b, a)
        first.close()
        first.close()
        assert last.active and (_policies(raw), _policy_hooks(raw)) == (active, installed)
        assert raw.load_state_dict is load
        assert last.state_dict_with_aux()._metadata["student"]["g65_u1_rope"] == active[1]
    assert (_policies(raw), _policy_hooks(raw)) == (initial, hooks)
    assert "load_state_dict" not in vars(raw) and "_g65_native_load" not in vars(raw)
    assert not hasattr(raw, "_g63b_u1_base") and id(raw) not in g._POLICY_LEASES


@pytest.mark.parametrize("aux", [False, True])
def test_g65_policy_overlap_checkpoint_guard(aux):
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(64, 64), dustbin_ref_tokens=4096) as a:
        lease = g._POLICY_LEASES[id(raw)]
        active = _policies(raw)
        assert lease.effective_policy == active
        with g.install_g65_stage3_train_accel(teacher, raw) as b:
            state = b.state_dict_with_aux() if aux else raw.state_dict()
            metadata = state._metadata["student" if aux else ""]
            load = b.load_state_dict_with_aux if aux else raw.load_state_dict
            load(state)
            for key, replacement in (("g65_u1_rope", dict(fov_norm_rope=True, rope_ref_hw=[48, 48])),
                                     ("g65_dustbin", dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048))):
                with patch.dict(metadata, {key: replacement}), patch.object(g.g63b, "_restore_dustbin") as restore:
                    with pytest.raises(RuntimeError, match="cannot change student policy via checkpoint load"):
                        load(state)
                    with pytest.raises(RuntimeError, match="policy- or ablation-changing load"):
                        g._restore_ablation(raw, state, "student." if aux else "", metadata)
                    restore.assert_not_called()
                    assert _policies(raw) == lease.effective_policy == active
        metadata.update(g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]),
                        g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048))
        (a.load_state_dict_with_aux if aux else raw.load_state_dict)(state)
        assert _policies(raw) == lease.effective_policy == (metadata["g65_dustbin"], metadata["g65_u1_rope"])
        with g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(48, 48), dustbin_ref_tokens=2048):
            assert len(lease.owners) == 2


@pytest.mark.parametrize("first_closes_first", [False, True])
def test_g65_shared_mutations_close_order(first_closes_first):
    teacher, raw = ProbeTeacher(), g._student(torch.device("cpu"), 64)
    block, qm = raw.blocks[5], raw.qm_refiner
    weights = [m.weight for m in raw.stem.modules() if isinstance(m, torch.nn.Conv2d)]

    def layout():
        return raw.stem._channels_last_input, [(w.stride(), w.data_ptr()) for w in weights]

    native = layout()
    flags = block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze
    options = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True, rollout_chunks=3, cuda_graph=False,
                   gdn2_l5_occ_freeze_init_bias=2., qm_absent_null_sink_lr_scale=7.)
    with ExitStack() as stack, patch.object(g, "_sm103", return_value=True) as sm103:
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, **options))
        installed = layout()
        assert installed != native and installed[0]
        assert all(w.is_contiguous(memory_format=torch.channels_last) for w in weights)
        params = [raw.get_parameter(k) for k in g._ABLATION_KEYS]
        attention = qm._cross_attn
        for change in (dict(qm_absent_null_sink=False), dict(gdn2_l5_soft_occ_freeze=False),
                       dict(gdn2_l5_occ_freeze_init_bias=3.), dict(qm_absent_null_sink_lr_scale=9.), {}):
            sm103.return_value = bool(change)
            with pytest.raises(RuntimeError, match="conflicting active"):
                g.install_g65_stage3_train_accel(teacher, raw, **(options | change))
            assert layout() == installed and qm._cross_attn is attention
        sm103.return_value = True
        b = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, **options))
        first, last = (a, b) if first_closes_first else (b, a)
        first.close()
        assert last.active and layout() == installed
        assert qm._cross_attn is attention and attention.__func__ is g._sink_attention
        assert block.mixer.use_occ_freeze and block._gdn2_accepts_occ_freeze and block._gdn2_qkv_accepts_occ_freeze
        assert all(raw.get_parameter(k) is p for k, p in zip(g._ABLATION_KEYS, params, strict=True))
        state = last.state_dict_with_aux()
        assert all("student." + k in state for k in g._ABLATION_KEYS)
    assert layout() == native
    assert "_cross_attn" not in vars(qm) and not hasattr(qm, "absent_null_sink")
    assert not block.mixer.use_occ_freeze and all(getattr(block.mixer, k) is None for k in g._FREEZE_NAMES)
    assert (block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze) == flags
    for bridge in (a, b):
        state = bridge.state_dict_with_aux()
        assert state._metadata["student"]["qm_absent_null_sink_lr_scale"] == 7.
        assert all("student." + k in state for k in g._ABLATION_KEYS)


@pytest.mark.parametrize("first_closes_first", [False, True])
def test_g65_shared_ddp_hooks(first_closes_first, ablation_process_group):
    teacher, raw = ProbeTeacher(), tiny()
    student = g.DDP(raw)
    initial = g._hook_snapshot((raw,))
    with ExitStack() as stack:
        def install():
            return stack.enter_context(g.install_g65_stage3_train_accel(teacher, student, rollout_chunks=3))

        a = install()
        hooks = g._hook_snapshot((raw,))
        assert hooks[2] != initial[2]
        b = install()
        assert g._hook_snapshot((raw,)) == hooks
        first, last = (a, b) if first_closes_first else (b, a)
        first.close()
        assert g._hook_snapshot((raw,)) == hooks
        assert not last._has_user_hooks()
    assert g._hook_snapshot((raw,)) == initial


@pytest.mark.parametrize("first_closes_first", [False, True])
def test_g65_accelerated_ddp_logger_overlap(first_closes_first, ablation_process_group):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    teacher, raw = ProbeTeacher(), tiny()
    student = g.DDP(raw, static_graph=True)
    native = student.logger
    mixer = raw.blocks[0].mixer
    attrs = [(getattr(raw, name), "forward") for name in g._DDP_REGIONS]
    attrs.extend((mixer, name) for name in ("_inspect_causal_attn_mask", "_validate_v0_resid_layout"))
    originals = [getattr(mod, name) for mod, name in attrs]
    stream = object()
    with ExitStack() as stack:
        stack.enter_context(patch.object(g, "_sm103", return_value=True))
        stack.enter_context(patch.object(g, "dist", wraps=dist)).get_backend.return_value = "nccl"
        current = stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=stream))
        stack.enter_context(patch.object(torch.cuda, "default_stream", return_value=object()))
        stack.enter_context(patch.object(g.g61, "install_pr2i_production_stack"))
        install = stack.enter_context(patch.object(g29, "install_g29_student"))
        stack.enter_context(patch.object(g.g63a, "_RGBWindows"))
        compile_fn = stack.enter_context(patch.object(torch, "compile", side_effect=lambda f, **kw: f))
        stack.enter_context(patch.object(g, "_capture_graph"))
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, student))
        writer = a.writer_aux
        assert isinstance(writer, g.DDP)
        wrappers = student, writer
        attrs.extend((wrapper, key) for wrapper in wrappers
                     for key in ("logger", "_set_ddp_runtime_logging_sample_rate"))
        installed = [vars(mod)[key] for mod, key in attrs]
        assert all(isinstance(w.logger, g._GraphDDPLogger) for w in wrappers)
        native_writer = writer.logger._logger
        for change in (dict(compile_student=False), dict(cuda_graph=False), dict(use_fp8_staircase=True),
                       dict(ddp_runtime_logging_sample_rate=37), {}):
            current.return_value = stream if change else object()
            with patch.object(g, "_init_bridge") as init, pytest.raises(RuntimeError, match="conflicting active"):
                g.install_g65_stage3_train_accel(teacher, student, **change)
            init.assert_not_called()
        current.return_value = stream
        student._set_ddp_runtime_logging_sample_rate(37)
        with patch.object(g, "_init_bridge") as init, pytest.raises(RuntimeError, match="conflicting active"):
            g.install_g65_stage3_train_accel(teacher, student)
        init.assert_not_called()
        student._set_ddp_runtime_logging_sample_rate(100)
        b = stack.enter_context(g.install_g65_stage3_train_accel(teacher, student))
        assert a.master is b.master and b.writer_aux is writer
        assert install.call_count == 1 and compile_fn.call_count == len(g._DDP_REGIONS)
        assert all(vars(mod)[key] is obj for (mod, key), obj in zip(attrs, installed, strict=True))
        first, last = (a, b) if first_closes_first else (b, a)
        first.close()
        assert all(vars(mod)[key] is obj for (mod, key), obj in zip(attrs, installed, strict=True))
        student._set_ddp_runtime_logging_sample_rate(37)
        assert last.student.logger.sample_rate == 37 and last.writer_aux.logger.sample_rate == 100
        with g._capture_training_graph(last, object()):
            pass
    assert student.logger is native and writer.logger is native_writer
    assert all("_set_ddp_runtime_logging_sample_rate" not in vars(w) for w in wrappers)
    for (mod, key), original in zip(attrs[:len(originals)], originals, strict=True):
        assert key not in vars(mod) and getattr(mod, key) == original


def test_g65_closed_policy_identity():
    teacher, raw = ProbeTeacher(), tiny()

    def check(bridge, expected):
        meta = bridge.state_dict_with_aux()._metadata["student"]
        assert (meta["g65_dustbin"], meta["g65_u1_rope"]) == expected
        assert _policies(bridge.export_clean_student()) == expected

    with g.install_g65_stage3_train_accel(teacher, raw) as a:
        state = a.state_dict_with_aux()
        state._metadata["student"].update(g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048),
                                          g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]))
        a.load_state_dict_with_aux(state)
        resumed = _policies(raw)
    with g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(64, 64), dustbin_ref_tokens=4096) as b:
        explicit = _policies(raw)
        assert resumed != explicit
        with pytest.raises(RuntimeError, match="active G65 student lease owner"):
            a.load_state_dict_with_aux(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy == explicit
        check(a, resumed)
        assert _policies(raw) == explicit
    check(b, explicit)
    assert _policies(raw) == resumed


@pytest.mark.parametrize("aux", [False, True])
def test_g65_policy_load_hook_serialization_deadlock(aux):
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge, ThreadPoolExecutor(1) as pool:
        locked = threading.Event()

        def serialize():
            with bridge._lease._lock:
                locked.set()
                return bridge.state_dict_with_aux()

        def post_hook(*_):
            other = pool.submit(serialize)
            assert locked.wait(5), "loader held the bridge lock across a load hook"
            # Bound the old lock cycle so a failure unwinds the loader before pool shutdown.
            assert bridge._lease._lock.acquire(timeout=5), "checkpoint serialization deadlocked"
            try:
                local = bridge.state_dict_with_aux()
            finally:
                bridge._lease._lock.release()
            assert local._metadata == other.result(timeout=5)._metadata

        with raw.register_load_state_dict_post_hook(post_hook):
            if aux:
                bridge.load_state_dict_with_aux(bridge.state_dict_with_aux())
            else:
                raw.load_state_dict(raw.state_dict())


def test_g65_sink_export_reg_hook_serialization_deadlock():
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True) as bridge, \
            ThreadPoolExecutor(1) as pool:
        locked = threading.Event()

        def serialize():
            with bridge._lease._lock:
                locked.set()
                return bridge.state_dict_with_aux()

        def register(owner, name, param):
            if name != "absent_null_sink":
                return
            other = pool.submit(serialize)
            assert locked.wait(5), "export held the bridge lock during registration"
            assert bridge._lease._lock.acquire(timeout=5), "registration and serialization deadlocked"
            try:
                local = bridge.state_dict_with_aux()
            finally:
                bridge._lease._lock.release()
            assert local._metadata == other.result(timeout=5)._metadata

        handle = torch.nn.modules.module.register_module_parameter_registration_hook(register)
        try:
            exported = bridge.export_clean_student()
        finally:
            handle.remove()
        assert locked.is_set() and g.g63b._model_ablations(exported)["qm_absent_null_sink"]


@pytest.mark.parametrize("rollback", [False, True])
def test_g65_policy_rope_copy_reentrant_ownership(rollback):
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(32, 32)) as a:
        lease = g._POLICY_LEASES[id(raw)]
        before = _policies(raw)
        state = raw.state_dict()
        state._metadata[""]["g65_u1_rope"] = dict(fov_norm_rope=True, rope_ref_hw=[48, 48])
        mixer = next(g.g63b._rope_mixers(raw))[1]
        attempts = []

        class Transition(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.copy_ and args[0] is mixer._default_rope_cos:
                    attempts.append(mixer._rope_ref_hw)
                    error = "cannot transition student lease ownership during active policy commit/rollback"
                    with pytest.raises(RuntimeError, match=error):
                        a.close()
                    with pytest.raises(RuntimeError, match=error):
                        g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(64, 64))
                return func(*args, **(kwargs or {}))

        def fail():
            raise RuntimeError("injected verification failure")

        with Transition():
            if rollback:
                with pytest.raises(RuntimeError, match="injected verification failure"):
                    g._load_with_policy(raw, "", state, True, verify=fail)
            else:
                raw.load_state_dict(state)
        assert attempts == ([(48, 48), (32, 32)] if rollback else [(48, 48)])
        expected = before if rollback else (before[0], state._metadata[""]["g65_u1_rope"])
        assert a.active and lease.owners == {a}
        assert _policies(raw) == lease.effective_policy == expected
    with g.install_g65_stage3_train_accel(teacher, raw, u1_ref_hw=(64, 64)):
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        assert _policies(raw)[1] == dict(fov_norm_rope=True, rope_ref_hw=[64, 64])


@pytest.mark.parametrize("table", ["_default_rope_cos", "_default_rope_sin"])
@pytest.mark.parametrize("rollback", [False, True])
def test_g65_rope_uncaught_transition_rollback(table, rollback):
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, u1_ref_hw=(32, 32)) as bridge:
        mixers = [m for _, m in g.g63b._rope_mixers(raw) if hasattr(m, table)]
        before = [(m._default_rope_cos.clone(), m._default_rope_sin.clone(),
                   m._default_rope_ref_hw, m._default_grid_thw) for m in mixers]
        state = raw.state_dict()
        state._metadata[""]["g65_u1_rope"] = dict(fov_norm_rope=True, rope_ref_hw=[48, 48])
        target = getattr(mixers[-1], table)
        attempts = []

        class Reject(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.copy_ and args[0] is target:
                    attempts.append(mixers[-1]._rope_ref_hw)
                    if len(attempts) == (2 if rollback else 1):
                        bridge.close()
                return func(*args, **(kwargs or {}))

        def fail():
            raise RuntimeError("verification failed")

        with Reject(), pytest.raises(RuntimeError, match="cannot transition student lease ownership"):
            g._load_with_policy(raw, "", state, True, verify=fail if rollback else None)
        assert attempts == [(48, 48), (32, 32)]
        assert bridge.active and _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        for mixer, (cos, sin, ref, grid) in zip(mixers, before, strict=True):
            assert torch.equal(mixer._default_rope_cos, cos)
            assert torch.equal(mixer._default_rope_sin, sin)
            assert (mixer._default_rope_ref_hw, mixer._default_grid_thw) == (ref, grid)


def test_g65_policy_concurrent_serialization_during_commit_and_rollback():
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, u1_ref_hw=(32, 32)) as bridge, \
            ThreadPoolExecutor(1) as pool:
        before = _policies(raw)
        state = raw.state_dict()
        state._metadata[""]["g65_u1_rope"] = dict(fov_norm_rope=True, rope_ref_hw=[48, 48])
        mixers = [m for _, m in g.g63b._rope_mixers(raw) if hasattr(m, "_default_rope_cos")]
        phases = []

        class Serialize(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                if func is torch.Tensor.copy_ and any(args[0] is m._default_rope_cos for m in mixers):
                    if mixers[0]._rope_ref_hw != mixers[-1]._rope_ref_hw:
                        phases.append(mixers[0]._rope_ref_hw)
                        for serialize in (bridge.state_dict_with_aux, bridge.export_clean_student):
                            with pytest.raises(RuntimeError, match="cannot serialize student"):
                                pool.submit(serialize).result(timeout=5)
                return func(*args, **(kwargs or {}))

        def fail():
            assert phases
            phases.clear()
            raise RuntimeError("verification failed")

        with Serialize(), pytest.raises(RuntimeError, match="verification failed"):
            g._load_with_policy(raw, "", state, True, verify=fail)
        assert phases
        assert bridge.state_dict_with_aux()._metadata["student"]["g65_u1_rope"] == before[1]
        assert _policies(bridge.export_clean_student()) == before


def test_g65_retired_trainable_recursive_load():
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw) as a:
        outer = torch.nn.ModuleDict({"old": a.trainable})
        state = outer.state_dict()
        key = "old.student.stem.s2_in.conv.weight"
        before = state[key].clone()
        state[key] = before + 1
    with g.install_g65_stage3_train_accel(teacher, raw) as b:
        with pytest.raises(RuntimeError, match="cannot load state_dict through closed G65 bridge trainable root"):
            outer.load_state_dict(state)
        assert b.active and torch.equal(raw.stem.s2_in.conv.weight, before)


@pytest.mark.parametrize("pre", [True, False])
def test_g65_trainable_load_retired_by_hook(pre):
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw) as a, g.install_g65_stage3_train_accel(teacher, raw) as b:
        state = a.trainable.state_dict()
        key = "student.stem.s2_in.conv.weight"
        before = state[key].clone()
        if pre:
            state[key] = before + 1
        register = a.trainable.register_load_state_dict_pre_hook if pre else a.trainable.register_load_state_dict_post_hook
        with register(lambda *_: a.close()), pytest.raises(RuntimeError, match="active G65 student lease owner"):
            a.trainable.load_state_dict(state)
        assert b.active and not a.active and torch.equal(raw.stem.s2_in.conv.weight, before)


def test_g65_retired_trainable_policy_load():
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw, dustbin_ref_tokens=2048) as a:
        state = a.trainable.state_dict()
        saved = a.trainable.load_state_dict
        state["writer_aux.extra"] = torch.zeros(1)
    with g.install_g65_stage3_train_accel(teacher, raw, dustbin_ref_tokens=4096):
        for load in (saved, a.trainable.load_state_dict):
            with pytest.raises(RuntimeError, match="cannot load state_dict through closed G65 bridge trainable root"):
                load(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        assert _policies(raw)[0]["dustbin_ref_tokens"] == 4096


@pytest.mark.parametrize("change", ["dustbin", "rope", "sink", "freeze"])
def test_g65_outer_policy_load_missing_sibling(change):
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, dustbin_ref_tokens=4096):
        before = _policies(raw)
        outer = torch.nn.ModuleDict({"student": raw, "sibling": torch.nn.Linear(2, 2)})
        state = outer.state_dict()
        del state["sibling.weight"]
        meta = state._metadata["student"]
        if change == "dustbin":
            meta["g65_dustbin"]["dustbin_ref_tokens"] = 2048
        elif change == "rope":
            meta["g65_u1_rope"] = dict(fov_norm_rope=True, rope_ref_hw=[48, 48])
        else:
            for key in (g._ABLATION_KEYS[:1] if change == "sink" else g._ABLATION_KEYS[1:]):
                state["student." + key] = torch.ones(())
        with pytest.raises(RuntimeError, match="policy- or ablation-changing load"):
            outer.load_state_dict(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy == before
        assert before[0]["dustbin_ref_tokens"] == 4096


def test_g65_outer_sink_scale_change():
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True):
        outer = torch.nn.ModuleDict({"student": raw})
        state = outer.state_dict()
        state._metadata["student"]["qm_absent_null_sink_lr_scale"] = 25.
        with pytest.raises(RuntimeError, match="policy- or ablation-changing load"):
            outer.load_state_dict(state, strict=False)
        assert g.g63b._sink_lr_scale(raw.qm_refiner) == g._POLICY_LEASES[id(raw)].sink_lr_scale == 1.


def test_g65_outer_non_strict_native_keys():
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw):
        outer = torch.nn.ModuleDict({"student": raw})
        state = outer.state_dict()
        key = "student.stem.s2_in.conv.weight"
        del state[key]
        state["student.extra"] = torch.ones(())
        result = outer.load_state_dict(state, strict=False)
        assert isinstance(result, torch.nn.modules.module._IncompatibleKeys)
        assert result.missing_keys == [key] and result.unexpected_keys == ["student.extra"]
        with pytest.raises(RuntimeError, match="Missing key"):
            outer.load_state_dict(state, strict=True)


def test_g65_ablation_verification_failure_rollback():
    raw = g._student(torch.device("cpu"), 64)
    qm, block, mixer = g.g63b._ablation_parts(raw)
    mid = raw.mid_corr_block
    initial = _policies(raw)
    flags = g.g63b._model_ablations(raw)
    slots = [(mod, dict(mod._parameters), dict(mod._buffers)) for mod in (qm, mixer)]
    attrs = [(raw, "_g65_ablations"), (raw, "_g63b_u1_base"), (qm, "_cross_attn"),
             (qm, "_g65_absent_null_sink_lr_scale"), (qm, "__getstate__"), (mid, "forward"),
             (mid, "__getstate__"), (mixer, "use_occ_freeze"), (block, "_gdn2_accepts_occ_freeze"),
             (block, "_gdn2_qkv_accepts_occ_freeze")]
    missing = object()
    before = [vars(obj).get(key, missing) for obj, key in attrs]
    state = raw.state_dict()
    state.update(zip(g._ABLATION_KEYS, (torch.ones(qm.d_q), torch.ones(()), torch.tensor(3.49)), strict=True))
    state._metadata[""].update(qm_absent_null_sink_lr_scale=25.,
                               g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]),
                               g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=4096))

    def changed(*_):
        assert all(g.g63b._model_ablations(raw).values())
        assert mixer.use_occ_freeze and qm.absent_null_sink._lr_scale == 25.
        assert "forward" in vars(mid) and "_cross_attn" in vars(qm)
        assert all("__getstate__" in vars(mod) for mod in (mid, qm))
        return False

    with patch.object(g, "_student_binding", return_value={}), patch.object(torch, "load", return_value=state), \
            patch.object(os.path, "samestat", changed), pytest.raises(RuntimeError, match="student_ckpt changed"):
        g._load_student(raw, g.__file__)
    for mod, params, buffers in slots:
        assert mod._parameters == params and mod._buffers == buffers
    for (obj, key), old in zip(attrs, before, strict=True):
        assert vars(obj).get(key, missing) is old, key
    assert _policies(raw) == initial and g.g63b._model_ablations(raw) == flags
    assert not any(key in raw.state_dict() for key in g._ABLATION_KEYS)


def test_g65_existing_ablation_verification_failure_rollback():
    raw = g._student(torch.device("cpu"), 64)
    state = raw.state_dict()
    state.update(zip(g._ABLATION_KEYS, (torch.ones(raw.qm_refiner.d_q), torch.ones(()), torch.tensor(3.49)),
                     strict=True))
    raw.load_state_dict(state)
    params = {key: raw.get_parameter(key) for key in g._ABLATION_KEYS}
    before = {key: p.detach().clone() for key, p in params.items()}
    state = raw.state_dict()
    state.update({key: torch.full_like(p, 9.) for key, p in params.items()})
    state._metadata[""]["qm_absent_null_sink_lr_scale"] = 25.

    def changed(*_):
        assert all(torch.equal(p, state[key]) for key, p in params.items())
        return False

    with patch.object(g, "_student_binding", return_value={}), patch.object(torch, "load", return_value=state), \
            patch.object(os.path, "samestat", changed), pytest.raises(RuntimeError, match="student_ckpt changed"):
        g._load_student(raw, g.__file__)
    assert g.g63b._sink_lr_scale(raw.qm_refiner) == 1.
    for key, param in params.items():
        assert raw.get_parameter(key) is param and torch.equal(param, before[key])


def test_g65_outer_ablation_validation_and_partial_strict_false():
    raw = g._student(torch.device("cpu"), 64)

    def check(student, leased):
        outer = torch.nn.ModuleDict({"student": student})
        params = {key: student.get_parameter(key) for key in g._ABLATION_KEYS}
        for key, param in params.items():
            for value in (torch.full_like(param, float("nan")), torch.full_like(param, float("inf")),
                          torch.ones_like(param, dtype=torch.long), param.detach().bfloat16()):
                state = outer.state_dict()
                state["student." + key] = value
                with pytest.raises(ValueError):
                    outer.load_state_dict(state, assign=value.dtype == torch.bfloat16)
                assert student.get_parameter(key) is param and torch.isfinite(param).all()
            partial = outer.state_dict()
            del partial["student." + key]
            if leased:
                with pytest.raises(ValueError, match="ablation topology"):
                    outer.load_state_dict(partial, strict=False)
            else:
                result = outer.load_state_dict(partial, strict=False)
                assert result.missing_keys == ["student." + key] and not result.unexpected_keys
                assert all(student.get_parameter(k) is p for k, p in params.items())

    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True,
                                          gdn2_l5_soft_occ_freeze=True) as bridge:
        check(raw, True)
        exported = bridge.export_clean_student()
    check(exported, False)


@pytest.mark.parametrize("operation", ["close", "repeat", "install", "load"])
def test_g65_concurrent_close(operation):
    teacher, raw = ProbeTeacher(), tiny()
    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, dustbin_ref_tokens=4096))
        b = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw))
        lease = g._POLICY_LEASES[id(raw)]
        state = b.state_dict_with_aux()
        paused, resume, started = threading.Event(), threading.Event(), threading.Event()
        drop = a._drop_graph

        def pause():
            paused.set()
            assert resume.wait(10)
            drop()

        def concurrent():
            started.set()
            if operation == "repeat":
                return a.close()
            if operation == "install":
                return g.install_g65_stage3_train_accel(teacher, raw)
            if operation == "load":
                return b.load_state_dict_with_aux(state)
            return b.close()

        with patch.object(a, "_drop_graph", pause):
            first = pool.submit(a.close)
            try:
                assert paused.wait(5)
                second = pool.submit(concurrent)
                assert started.wait(5)
                if operation == "repeat":
                    second.result(timeout=5)
                else:
                    with pytest.raises(TimeoutError):
                        second.result(timeout=.1)
            finally:
                resume.set()
            first.result(timeout=5)
            result = second.result(timeout=5)
            if operation == "install":
                result.close()
        if operation != "close":
            b.close()
        assert not lease.owners and id(raw) not in g._POLICY_LEASES
        assert _policies(raw)[0]["dustbin_ref_tokens"] == 1024


def test_g65_policy_close_during_aux_load_deadlock():
    teacher, raw = ProbeTeacher(), tiny()
    with g.install_g65_stage3_train_accel(teacher, raw) as a, \
            g.install_g65_stage3_train_accel(teacher, raw) as b, ThreadPoolExecutor(1) as pool:
        state = a.state_dict_with_aux()

        def close_caller(*_):
            pool.submit(a.close).result(timeout=5)
            assert a.state_dict_with_aux()._metadata == state._metadata

        with raw.register_load_state_dict_post_hook(close_caller), pytest.raises(
                RuntimeError, match="active G65 student lease owner"):
            a.load_state_dict_with_aux(state)
        # The surviving root remains transactional and the retired one is closed.
        with pytest.raises(RuntimeError, match="closed G65 bridge trainable root"):
            a.trainable.load_state_dict(state)
        state._metadata["student"]["g65_dustbin"] = dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048)
        state["writer_aux.extra"] = torch.zeros(1)
        before = _policies(raw)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            b.trainable.load_state_dict(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy == before


@pytest.mark.parametrize("root", ["aux", "trainable", "student"])
@pytest.mark.parametrize("fail_hook", [False, True])
def test_g65_policy_replacement_owner_during_load(root, fail_hook):
    teacher, raw = ProbeTeacher(), tiny()
    with ExitStack() as stack:
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw))
        module = raw if root == "student" else a.trainable
        state = module.state_dict()
        state._metadata["" if root == "student" else "student"]["g65_dustbin"] = dict(
            scale_norm_dustbin=True, dustbin_ref_tokens=2048)
        load = a.load_state_dict_with_aux if root == "aux" else module.load_state_dict

        def replace_owner(*_):
            a.close()
            stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, dustbin_ref_tokens=4096))
            if fail_hook:
                raise RuntimeError("writer failed")

        hook = raw.blocks[-1] if root == "student" else a.writer_aux
        with hook.register_load_state_dict_post_hook(replace_owner), pytest.raises(
                RuntimeError, match="writer failed" if fail_hook else "lease changed"):
            load(state)
        assert not a.active
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        assert _policies(raw)[0]["dustbin_ref_tokens"] == 4096


def test_g65_policy_owner_joins_during_load():
    teacher, raw = ProbeTeacher(), tiny()
    with ExitStack() as stack:
        a = stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw, dustbin_ref_tokens=4096))
        state = a.state_dict_with_aux()
        state._metadata["student"]["g65_dustbin"]["dustbin_ref_tokens"] = 2048

        def join(*_):
            stack.enter_context(g.install_g65_stage3_train_accel(teacher, raw))

        with a.writer_aux.register_load_state_dict_post_hook(join), pytest.raises(RuntimeError, match="overlapping"):
            a.load_state_dict_with_aux(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        assert _policies(raw)[0]["dustbin_ref_tokens"] == 4096


@pytest.mark.parametrize("outer", [False, True])
@pytest.mark.parametrize("error", ["Missing key", "Unexpected key", "size mismatch", "meta tensor"])
def test_g65_trainable_policy_failure_rollback(outer, error):
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, dustbin_ref_tokens=4096) as bridge:
        module = torch.nn.ModuleDict({"student": raw}) if outer else bridge.trainable
        state = module.state_dict()
        state._metadata["student"]["g65_dustbin"]["dustbin_ref_tokens"] = 2048
        key = next(k for k in state if k.startswith("student.stem."))
        if error == "Missing key":
            del state[key]
        elif error == "Unexpected key":
            state["student.extra"] = torch.zeros(1)
        elif error == "size mismatch":
            state[key] = torch.empty(0)
        else:
            state[key] = state[key].to("meta")
        with pytest.raises(RuntimeError, match="policy- or ablation-changing load" if outer else error):
            module.load_state_dict(state)
        assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy
        assert _policies(raw)[0]["dustbin_ref_tokens"] == 4096


def test_g65_exported_non_strict_ablation_reopen():
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), g._student(torch.device("cpu"), 64), **flags) as bridge:
        exported = bridge.export_clean_student()
    for omitted in (g._ABLATION_KEYS[1:], g._ABLATION_KEYS[:1]):
        state = exported.state_dict()
        for key in omitted:
            del state[key]
        result = exported.load_state_dict(state, strict=False)
        assert set(result.missing_keys) == set(omitted)
        assert exported._g65_ablations == flags
        assert exported.blocks[5].mixer.use_occ_freeze
        assert all(isinstance(exported.get_parameter(key), torch.nn.Parameter) for key in g._ABLATION_KEYS)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), exported.train()) as reopened:
            assert reopened.qm_absent_null_sink and reopened.gdn2_l5_soft_occ_freeze


@pytest.mark.parametrize("ablations", [False, True])
def test_g65_exported_pickle_policy_transaction(ablations):
    raw = g._student(torch.device("cpu"), 64) if ablations else tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, dustbin_ref_tokens=4096,
                                          qm_absent_null_sink=ablations, gdn2_l5_soft_occ_freeze=ablations) as bridge:
        exported = bridge.export_clean_student()
    buf = io.BytesIO()
    torch.save(exported, buf)
    buf.seek(0)
    restored = torch.load(buf, weights_only=False)
    if ablations:
        assert restored.mid_corr_block.forward.__self__ is restored.mid_corr_block
        assert g.g63b._model_ablations(restored) == exported._g65_ablations
    state = restored.state_dict()
    state._metadata[""]["g65_dustbin"]["dustbin_ref_tokens"] = 2048
    state["extra"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        restored.load_state_dict(state)
    assert _policies(restored)[0]["dustbin_ref_tokens"] == 4096
    del state["extra"]
    restored.load_state_dict(state)
    assert _policies(restored)[0]["dustbin_ref_tokens"] == 2048
    assert _policies(exported)[0]["dustbin_ref_tokens"] == 4096


def test_g65_direct_strict_policy_preflight():
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw):
        initial = _policies(raw)
        for error in ("Unexpected key", "Missing key", "size mismatch"):
            state = raw.state_dict()
            state._metadata[""].update(g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048),
                                       g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]))
            if error == "Unexpected key":
                state["extra"] = torch.empty(1)
            elif error == "Missing key":
                del state[next(iter(state))]
            else:
                state[next(iter(state))] = torch.empty(0)
            with patch.object(g.g63b, "_restore_dustbin") as restore, pytest.raises(RuntimeError, match=error):
                raw.load_state_dict(state, strict=True)
            restore.assert_not_called()
            assert _policies(raw) == g._POLICY_LEASES[id(raw)].effective_policy == initial


def test_g65_failed_aux_restores_sink_metadata():
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True) as bridge:
        qm, lease = raw.qm_refiner, g._POLICY_LEASES[id(raw)]
        initial = _policies(raw)
        state = bridge.state_dict_with_aux()
        state._metadata["student"].update(qm_absent_null_sink_lr_scale=25.,
                                          g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]))
        # A writer failure occurs after the entire student pre-hook succeeds.
        state["writer_aux.unexpected"] = torch.empty(1)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            bridge.load_state_dict_with_aux(state)
        assert not hasattr(raw, "_g65_ablations")
        assert _policies(raw) == lease.effective_policy == initial
        assert qm._g65_absent_null_sink_lr_scale == lease.sink_lr_scale == 1.
        assert qm.absent_null_sink._lr_scale == qm.absent_null_sink._muon_lr_scale == 1.


@pytest.mark.parametrize("aux", [False, True])
def test_g65_policy_copy_failure_rollback(aux):
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True,
                                          gdn2_l5_soft_occ_freeze=True) as bridge:
        lease, qm = g._POLICY_LEASES[id(raw)], raw.qm_refiner
        initial = _policies(raw)
        state = bridge.state_dict_with_aux() if aux else raw.state_dict()
        state._metadata["student" if aux else ""].update(
            g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]),
            g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048),
            qm_absent_null_sink_lr_scale=25.)
        key = next(k for k in state if k.startswith("student.stem." if aux else "stem."))
        state[key] = state[key].to("meta")
        load = bridge.load_state_dict_with_aux if aux else raw.load_state_dict
        with patch.object(g.g63b, "_restore_dustbin") as restore, pytest.raises(RuntimeError, match="meta tensor"):
            load(state)
        restore.assert_not_called()
        assert _policies(raw) == lease.effective_policy == initial
        assert not hasattr(raw, "_g65_ablations") and not hasattr(raw, "_g63b_u1_base")
        assert qm._g65_absent_null_sink_lr_scale == lease.sink_lr_scale == 1.
        assert qm.absent_null_sink._lr_scale == qm.absent_null_sink._muon_lr_scale == 1.


@pytest.mark.parametrize("aux", [False, True])
def test_g65_non_strict_policy_restore(aux):
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True) as bridge:
        lease, qm = g._POLICY_LEASES[id(raw)], raw.qm_refiner
        state = bridge.state_dict_with_aux() if aux else raw.state_dict()
        prefix = "student." if aux else ""
        meta = state._metadata[prefix.rstrip(".")]
        meta.update(g65_u1_rope=dict(fov_norm_rope=True, rope_ref_hw=[48, 48]),
                    g65_dustbin=dict(scale_norm_dustbin=True, dustbin_ref_tokens=2048),
                    qm_absent_null_sink_lr_scale=25.)
        missing = next(k for k in state if k.startswith(prefix + "stem."))
        state[prefix + "extra"] = state.pop(missing)
        load = bridge.load_state_dict_with_aux if aux else raw.load_state_dict
        result = load(state, strict=False)
        assert result.missing_keys == [missing] and result.unexpected_keys == [prefix + "extra"]
        assert _policies(raw) == lease.effective_policy == (meta["g65_dustbin"], meta["g65_u1_rope"])
        assert all(m._rope_ref_hw == (48, 48) for _, m in g.g63b._rope_mixers(raw))
        assert qm._g65_absent_null_sink_lr_scale == lease.sink_lr_scale == 25.
        assert qm.absent_null_sink._lr_scale == qm.absent_null_sink._muon_lr_scale == 25.
        assert raw._g65_ablations == dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=False)
        del state[prefix + g._ABLATION_KEYS[0]]
        with pytest.raises(ValueError, match="checkpoint ablation topology"):
            load(state, strict=False)


def test_g65_policy_partial_install_cleanup():
    raw = tiny()
    hooks, initial = _policy_hooks(raw), _policies(raw)
    register = raw.register_state_dict_post_hook

    def fail_second(hook):
        if hook is g._save_u1_rope:
            raise KeyboardInterrupt
        return register(hook)

    with ExitStack() as stack, patch.object(raw, "register_state_dict_post_hook", fail_second):
        with pytest.raises(KeyboardInterrupt):
            g._checkpoint_hooks(raw, stack)
        assert _policy_hooks(raw) == hooks
    with patch.object(g, "_make_bridge_q4", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        g.install_g65_stage3_train_accel(ProbeTeacher(), raw, u1_ref_hw=(64, 48), dustbin_ref_tokens=4096)
    assert (_policies(raw), _policy_hooks(raw)) == (initial, hooks)
    assert id(raw) not in g._POLICY_LEASES


def test_g65_policy_load_atomic(tmp_path):
    raw = tiny()
    raw.blocks[1].mixer.set_fov_norm_rope(False, ref_hw=(48, 32))
    initial = _policies(raw)
    dust = dict(scale_norm_dustbin=True, dustbin_ref_tokens=4096)
    rope = dict(fov_norm_rope=True, rope_ref_hw=[64, 48])
    bad_rope = dict(rope, overrides={"missing": dict(rope, rope_ref_hw=[1, 2])})
    bad_dust = dict(dust, overrides={"missing": dict(dust, dustbin_ref_tokens=1)})
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge:
        for d, r in ((dust, None), (dust, bad_rope), (bad_dust, rope), (dict(dust, scale_norm_dustbin=1), rope)):
            state = raw.state_dict()
            state._metadata[""].update(g65_dustbin=d, g65_u1_rope=r)
            with patch.object(g.g63b, "_restore_dustbin") as apply, pytest.raises(ValueError):
                raw.load_state_dict(state)
            apply.assert_not_called()
            assert _policies(raw) == initial
        state = bridge.state_dict_with_aux()
        state._metadata["student"].update(g65_dustbin=dust, g65_u1_rope=rope)
        state["student.unexpected"] = torch.empty(1)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            bridge.load_state_dict_with_aux(state)
        assert _policies(raw) == initial and not hasattr(raw, "_g63b_u1_base")
        restore = g.g63b._restore_u1_rope

        def fail_after_apply(model, policy):
            restore(model, policy)
            if policy == rope:
                raise KeyboardInterrupt

        del state["student.unexpected"]
        with patch.object(g.g63b, "_restore_u1_rope", fail_after_apply), pytest.raises(KeyboardInterrupt):
            bridge.load_state_dict_with_aux(state)
        assert _policies(raw) == initial and not hasattr(raw, "_g63b_u1_base")
    path = tmp_path / "invalid.pt"
    hooks = _policy_hooks(raw)
    for policy, extra in ((bad_rope, {}), (rope, {"unexpected": torch.empty(1)})):
        torch.save(dict(model_state_dict={**raw.state_dict(), **extra}, dustbin_policy=dust,
                        u1_rope_policy=policy), path)
        with pytest.raises((ValueError, RuntimeError), match="unknown u1_rope|Unexpected key"):
            g._load_student(raw, path)
        assert _policies(raw) == initial and _policy_hooks(raw) == hooks and not hasattr(raw, "_g63b_u1_base")


def test_u1_rope_dustbin_ddp_lease(ablation_process_group):
    raw = tiny()
    ddp = g.DDP(raw, static_graph=True)
    params = tuple(map(id, ddp.parameters()))
    rope, dust = g.g63b._u1_rope_policy(raw), g.g63b._dustbin_policy(raw)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), ddp, u1_ref_hw=(64, 64), dustbin_ref_tokens=4096):
        assert tuple(map(id, ddp.parameters())) == params
        assert raw.blocks[0].mixer._rope_ref_hw == (64, 64)
        assert raw.anchor_cv_in.dustbin_ref_tokens == 4096
    assert tuple(map(id, ddp.parameters())) == params
    assert g.g63b._u1_rope_policy(raw) == rope
    assert g.g63b._dustbin_policy(raw) == dust


@pytest.mark.parametrize("bad", [
    dict(u1_ref_hw=(True, 64)), dict(u1_ref_hw=(0, 64)), dict(u1_ref_hw=(64,)),
    dict(scale_norm_dustbin=1), dict(dustbin_ref_tokens=False), dict(dustbin_ref_tokens=0),
    dict(dustbin_ref_tokens=4096.0),
])
def test_u1_rope_dustbin_validation_precedes_mutation(bad):
    raw = tiny()
    options = dict(u1_ref_hw=(64, 64), scale_norm_dustbin=True, dustbin_ref_tokens=4096)
    with patch.object(g.g63b, "apply_u1_rope_and_dustbin_policy") as apply, \
            pytest.raises(ValueError, match="rope_ref_hw|dustbin"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **(options | bad))
    apply.assert_not_called()


@torch.no_grad()
def test_export_lease_cleanup_and_dustbin_roundtrip(tmp_path):
    raw = g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT)
    mf = raw.mid_corr_block.mf_bank
    mf.scale_norm_dustbin, mf.dustbin_ref_tokens = True, 256
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=7)
    native = set(raw.state_dict())
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3,
            gdn2_l5_soft_occ_freeze=True, qm_absent_null_sink=True, qm_absent_null_sink_lr_scale=25.) as bridge:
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
    assert restored.qm_refiner.absent_null_sink._lr_scale == 25.
    assert g.g63b._dustbin_policy(restored) == g.g63b._dustbin_policy(raw)
    for key in clean._g65_ablations:
        with pytest.raises(ValueError, match="conflicts"):
            g.install_g65_stage3_train_accel(ProbeTeacher(), restored, **{key: False})
    for options in ({}, clean._g65_ablations):
        with g.install_g65_stage3_train_accel(ProbeTeacher(), restored.train(), rollout_chunks=3, **options) as resumed:
            assert resumed.gdn2_l5_soft_occ_freeze and resumed.qm_absent_null_sink
            assert restored.blocks[5].mixer.occ_freeze_bias == .125
            assert restored.qm_refiner.absent_null_sink._lr_scale == 25.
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


def test_g65_batched_kv_prefix_views_and_gradients():
    stream = g._Rollout(tiny())
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
    stream._tick(x[:, :1], p)
    stream._tick(x[:, 1:2], p)
    stream.bank.valid.zero_()
    stream.bank.valid[0, -1] = True
    prior = stream.kv[0][2:]
    prefixes = []
    cat = torch.cat

    def observe(tensors, *args, **kwargs):
        if len(tensors) == 2 and tensors[0] is stream.kv[0][len(prefixes) % 2]:
            prefixes.append(tensors[1])
        return cat(tensors, *args, **kwargs)

    with patch.object(torch, "cat", observe), _ScalarReads() as reads:
        stream._tick(x[:, 2:3], p)
        # Use only the two and one visible slots, respectively.
        grads = torch.autograd.grad(sum(t[0].sum() + t[1, :, :16].sum() for t in prefixes), prior)
    assert reads.reads == 0
    for slots, prefix, grad in zip(stream.kv[0][2:], prefixes, grads, strict=True):
        assert slots.shape == (2, 2, 15, 16, 32)
        assert prefix.data_ptr() == slots.data_ptr()
        assert torch.equal(prefix, slots[:, :, :2].flatten(2, 3))
        # Row zero kept its first slot. Row one overwrote it after rejection.
        assert (grad[0, :, 0] == 1).all() and not grad[1].count_nonzero()
    stream.close()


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
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(_SRC), *sys.path]),
                            TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""))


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


def test_zero_invalid_rows_masks_nonfinite_backward_without_scalar_reads():
    x = torch.tensor([[float("nan")], [2.]], requires_grad=True)
    ok = torch.tensor([False, True])
    assert g._zero_invalid_rows(x, None) is x
    with _ScalarReads() as trace:
        y = g._zero_invalid_rows(x, ok)
        y.backward(torch.tensor([[float("nan")], [3.]]))
    assert trace.reads == 0
    assert torch.equal(y, torch.tensor([[0.], [2.]]))
    assert torch.equal(x.grad, torch.tensor([[0.], [3.]]))


@pytest.mark.parametrize("film_mode", ["prompt_fg", "patch_mean"])
def test_rollout_conditioned_prompt_kernels(film_mode):
    raw = _tiny_hyena(film_mode=film_mode)
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
    stream = g._Rollout(raw)
    stream._prompt_ok = torch.ones(2, dtype=torch.bool)

    def corrupt(module, inputs, output):
        bad = output.clone()
        bad[0, 0] = float("nan")
        return bad

    with raw.corr_to_trunk.register_forward_hook(corrupt):
        stream._tick(x[:, :1], p)
    assert stream._prompt_ok.tolist() == [False, True]
    state = stream.hyena[1]
    for t in (state.cond_t0, state.kern_hw_fft, state.kern_t_exp):
        assert t.isfinite().all() and not t[0].count_nonzero()
    assert stream._tick(x[:, 1:2], p)["mask_logits"].isfinite().all()
    stream.close()


@pytest.mark.parametrize("projection", [
    "s8_sem_proj", "corr_enc", "prompt_proj", "mid_to_corr", "wk", "wo", "mlp", "tap", "conv",
])
def test_rollout_prompt_chunk_gradients(projection):
    _check_prompt_gradients(_tiny_hyena(), projection, False)


@pytest.mark.parametrize("film_mode", ["prompt_fg", "patch_mean"])
@pytest.mark.parametrize("projection", ["s8_sem_proj", "corr_to_trunk", "hyena_wq", "mid_proj_back"])
@pytest.mark.parametrize("public", [False, True], ids=["chunk", "bridge48"])
def test_rollout_conditioned_prompt_gradients(film_mode, projection, public):
    _check_prompt_gradients(_conditioned_student(film_mode), projection, public)


def _conditioned_student(film_mode):
    from second_opt.vos.models import CorrHyena4DV3

    cfg = replace(tiny().config, layer_pattern=tuple("AHAA"), film_mode=film_mode,
                  spatial_temporal_mode="2d_plus_1d_causal", short_conv_mode="separable")
    raw = CorrHyena4DV3(cfg)
    assert raw.blocks[1].mixer.film_mode == film_mode
    return raw


def test_rollout_reset_hook_nested_outputs():
    stream = g._Rollout(tiny())
    stream.rows = torch.arange(6)
    stream._object_shape = (2, 3)
    stream._prompt_ok = torch.ones(6, dtype=torch.bool)
    module = torch.nn.Identity()
    x = torch.ones(2, 3, 4, requires_grad=True)
    data = x.clone()
    data[0, 1, 0] = float("nan")
    bias = torch.nn.Parameter(torch.ones(6, 2))
    flags = torch.ones(6, 2, dtype=torch.bool)
    shared = torch.ones(1, 7, 4)
    with stream._guard_prompt_projections(module):
        out = module(dict(rows=([data], bias, flags, shared)))
    assert type(out) is dict and type(out["rows"]) is tuple and type(out["rows"][0]) is list
    (clean,), weight, mask, kernel = out["rows"]
    assert weight is bias and mask is flags and kernel is shared
    assert stream._prompt_ok.tolist() == [True, False, True, True, True, True]
    assert torch.equal(clean, stream._prompt_ok.view(2, 3, 1).expand_as(clean).float())
    clean.sum().backward()
    assert torch.equal(x.grad, clean) and not module._forward_hooks and not g._RESET_GUARDS.get()
    stream.close()


def test_rollout_reset_hook_installed_by_stem():
    raw = _conditioned_student("prompt_fg")
    stream = g._Rollout(raw)
    stream._prompt_ok = torch.ones(2, dtype=torch.bool)
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)

    def corrupt(module, inputs, output):
        bad = output.clone()
        bad[0, 0] = float("nan")
        return bad

    with ExitStack() as stack:
        def install(*_):
            proj = raw.blocks[1].mixer.kernel_gen.film_mlp[2]
            stack.enter_context(proj.register_forward_hook(corrupt))

        stack.enter_context(raw.stem.register_forward_hook(install))
        out = stream._tick(x[:, :1], p)
        assert stream._prompt_ok.tolist() == [False, True]
        out["mask_logits"][1].square().mean().backward()
        assert all(t.grad.isfinite().all() for t in raw.parameters() if t.grad is not None)
    stream.close()


def _observe(target, hook, global_hook):
    if global_hook:
        def dispatch(module, args, output):
            if module is target:
                return hook(module, args, output)
        return torch.nn.modules.module.register_module_forward_hook(dispatch)
    return target.register_forward_hook(hook)


@pytest.mark.parametrize("film_mode", ["prompt_fg", "patch_mean"])
@pytest.mark.parametrize("projection,global_hook", [
    ("blocks.1.mixer.kernel_gen.film_mlp.2", False),
    ("blocks.1.mixer.temporal_kernel.film_mlp.2", False),
    ("blocks.1.mixer.kernel_gen.out_linear", False),
    ("blocks.0.mlp.w1", True),
    ("decoder.tap_projs.0", True),
    ("stem.s2_in.conv", True),
])
def test_rollout_reset_hook_gradients(film_mode, projection, global_hook):
    _check_prompt_gradients(_conditioned_student(film_mode), projection, True,
                            global_hook=global_hook, train=True)


@pytest.mark.parametrize("path,global_hook", [
    ("stem.s2_blk.pw1", False), ("decoder.fuse_s4.1.dwconv", False), ("stem.s2_blk.pw1", True),
])
def test_rollout_checkpoint_passive_hook(path, global_hook):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=8)
    x, y = (a.repeat(1, 3, 1, 1, 1) for a in (x, y))
    initial = tiny()
    calls = []

    def run(observe):
        raw = copy.deepcopy(initial)
        target = raw.get_submodule(path)
        with torch.random.fork_rng(devices=[]), ExitStack() as stack:
            bridge = stack.enter_context(g.install_g65_stage3_train_accel(
                ProbeTeacher(), raw, rollout_chunks=3, checkpoint_large_blocks=True))
            if observe:
                stack.enter_context(_observe(target, lambda *_: calls.append(1), global_hook))
            row = bridge.train_step(x, p, target_masks=y, hard_gt_only=True, optimizer=bridge.make_optimizer())
            assert bridge.stats["checkpoint_calls"] == 1 and not row["step_vetoed"]
            metrics = g._training_values(row)
            assert metrics.isfinite().all() and row["grad_norm"] > 0
            return metrics, [t.detach().clone() for t in bridge.trainable.parameters()]

    expected = run(False)
    torch.testing.assert_close(run(True), expected, atol=0, rtol=0)
    assert len(calls) > 48  # continuation ticks still recompute


def _check_prompt_gradients(raw, projection, public, *, global_hook=False, train=False):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=8)
    if public:
        x, y = (a.repeat(1, 3, 1, 1, 1) for a in (x, y))
    targets = dict(s8_sem_proj=raw.decoder.iter_corr.s8_sem_proj, corr_enc=raw.corr_enc,
                  wk=raw.blocks[0].mixer.wk, wo=raw.blocks[0].mixer.wo, hyena_wq=raw.blocks[1].mixer.wq,
                  corr_to_trunk=raw.corr_to_trunk, mid_proj_back=raw.mid_corr_block.mid_proj_back,
                  mlp=raw.blocks[0].mlp.w1, tap=raw.decoder.tap_projs[0], conv=raw.stem.s2_in.conv,
                  prompt_proj=raw.patch_embed.prompt_proj, mid_to_corr=raw.mid_corr_block.mid_to_corr)
    target = targets[projection] if projection in targets else raw.get_submodule(projection)

    def run(inject, *, checkpoint=False):
        def corrupt(module, inputs, output):
            nonlocal fired
            if not fired:
                fired = True
                bad = output.clone()
                bad[(0,) * bad.ndim] = float("nan")
                return bad

        fired = False
        raw.zero_grad(set_to_none=True)
        with ExitStack() as stack:
            if public:
                bridge = stack.enter_context(g.install_g65_stage3_train_accel(
                    ProbeTeacher(), raw, rollout_chunks=3, checkpoint_large_blocks=checkpoint))
            else:
                stream = g._Rollout(raw)
                stack.callback(stream.close)
                stream._prompt_ok = torch.ones(2, dtype=torch.bool)
            if inject:
                stack.enter_context(_observe(target, corrupt, global_hook))
            if checkpoint:
                row = bridge.train_step(x, p, target_masks=y, hard_gt_only=True, optimizer=bridge.make_optimizer())
                assert fired and row["step_vetoed"] and row["grad_norm"].isfinite()
                assert bridge.stats["checkpoint_calls"] == 1
                return
            if public:
                out = bridge.forward(x, p, target_masks=y, hard_gt_only=True)
                logits = out.mask_logits, out.occ_logits
            else:
                out = stream(x, p)
                assert stream._prompt_ok.tolist() == [not inject, True]
                logits = out["mask_logits"], out["occ_logits"]
            assert fired == inject and logits[0].size(1) == (48 if public else 16)
            assert bool(logits[1][:, :, 0].isnan().all()) == inject
            queries = torch.cat([v[:, 1:, 1].flatten() for v in logits])
            assert queries.isfinite().all()
            queries.square().mean().backward()
            grads = {n: t.grad for n, t in raw.named_parameters() if t.grad is not None}
            assert grads and not [n for n, grad in grads.items() if not grad.isfinite().all()]
            if train:
                assert len(grads) == 182
            return tuple(v[:, :, 1].detach() for v in logits), grads

    clean = run(False)
    torch.testing.assert_close(run(True), clean, atol=0, rtol=0)
    if train:
        run(True, checkpoint=True)


@torch.no_grad()
def test_rollout_singleton_engines_publish_projection_rejection():
    class Refiner(torch.nn.Module):
        def forward(self, x, prompt, online_state):
            return x, None, x.mean((2, 3))

    raw = tiny()
    raw.qm_refiner = Refiner()
    stream = g._Rollout(raw)
    stream._prompt_ok = torch.ones(2, dtype=torch.bool)
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
    calls = []

    def corrupt_second(module, args, out):
        calls.append(out.shape[0])
        if len(calls) == 2:
            return torch.full_like(out, float("nan"))

    with raw.decoder.iter_corr.s8_sem_proj.register_forward_hook(corrupt_second):
        stream._tick(x[:, :1], p)
    assert calls == [1, 1] and stream._prompt_ok.tolist() == [True, False]
    stream.close()


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("fault", ["mask", "projection"])
def test_rollout_prompt_veto_survives_student_hook(k, fault):
    x, p, y = g.g62.procedural_batch(1, 64, k, seed=8)
    x, y = (t.repeat(1, 3, 1, 1, 1) for t in (x, y))
    raw = tiny()
    ema = []

    def scrub(module, args, out):
        out["occ_logits"] = out["occ_logits"].nan_to_num()

    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3,
            ema_callback=lambda: ema.append(True)) as bridge, raw.register_forward_hook(scrub):
        opt = bridge.make_optimizer()

        def update(prompt):
            return bridge.train_step(x, prompt, target_masks=y, hard_gt_only=True, optimizer=opt)

        assert not update(p)["step_vetoed"]
        before = [t.detach().clone() for t in bridge.trainable.parameters()]
        steps = {t: state["step"].clone() for t, state in opt.state.items()}
        if fault == "mask":
            bad = p.float().clone()
            bad[0, -1, 0, 0] = float("nan")
            row = update(bad)
        else:
            def corrupt(module, args, out):
                bad = out.clone()
                bad[-1, 0] = float("nan")
                return bad

            with raw.patch_embed.prompt_proj.register_forward_hook(corrupt):
                row = update(p)
        assert row["step_vetoed"] and row["grad_norm"].isfinite()
        assert ema == [True] and steps and steps.keys() == opt.state.keys()
        assert all(torch.equal(step, opt.state[t]["step"]) for t, step in steps.items())
        assert all(torch.equal(t, prev) for t, prev in zip(bridge.trainable.parameters(), before, strict=True))


@pytest.mark.parametrize("case", ["ignored", "inactive", "context", "active"])
def test_rollout_prompt_pixel_validity(case):
    k = 1 if case in ("ignored", "context") else 2
    x, p, y = g.g62.procedural_batch(2, 64, k, seed=8)
    x, y = (t.repeat(1, 3, 1, 1, 1) for t in (x, y))
    p = p.float()
    row, col = p[0, -1].nonzero()[0]
    p[0, -1, row, col] = float("nan")
    kwargs = {}
    if case == "ignored":
        ignore = torch.zeros_like(y[:, :, 0])
        ignore[0, 0, row, col] = True
        kwargs["ignore_pixel_mask"] = ignore
        p = p[:, 0]
        kwargs["valid_objects"] = torch.ones(2, dtype=torch.bool)
    elif case == "inactive":
        kwargs["valid_objects"] = torch.tensor([[True, False], [True, True]])
    elif case == "context":
        ctx = torch.ones(x.shape[:2], dtype=torch.bool)
        ctx[0, 0] = False
        kwargs["context_frame_mask"] = ctx
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as bridge:
        opt = bridge.make_optimizer()
        result = bridge.train_step(x, p, target_masks=y, hard_gt_only=True, optimizer=opt, **kwargs)
        assert bool(result["step_vetoed"]) == (case == "active")
        if case != "active":
            assert result["loss"].isfinite() and result["grad_norm"] > 0 and opt.state


@pytest.mark.parametrize("projection", ["corr_enc", "mid_to_corr", "s8_sem_proj", "s2"])
def test_rollout_invalid_prompt_state_cpu(projection):
    raw = (g._load_student(g._student(torch.device("cpu"), 64), g._S2_STUDENT).eval()
           if projection == "s2" else _tiny_hyena())
    x, p, _ = g.g62.procedural_batch(2, 64, 1, seed=8)
    ref, stream = g._Rollout(raw), g._Rollout(raw)
    # Seed the device-mask branch on CPU, including G28's bound checks.
    stream._prompt_ok = torch.ones(2, dtype=torch.bool)
    if projection == "s2":
        ref._batch_objects = stream._batch_objects = lambda *args: True
    target = dict(corr_enc=raw.corr_enc, s2=raw.corr_enc, mid_to_corr=raw.mid_corr_block.mid_to_corr,
                  s8_sem_proj=raw.decoder.iter_corr.s8_sem_proj)[projection]

    def corrupt(module, inputs, output):
        bad = output.clone()
        bad[0, 0] = float("nan")
        return bad

    def states(s):
        for name in ("phi0_in", "phi_prev_in", "phi0_mid", "phi_prev_mid", "m0_2ch_in",
                     "m0_2ch_mid", "_prompt_mask_t0", "_prompt_area_t", "qm_state", "qm_seed",
                     "ic2_slots", "mid_occ", "mf_reliability", "last_quality"):
            yield getattr(s, name, None)
        for obj in (s.dec_state, s.motion_state, s.mf_state, s.bank, *s.gdn.values()):
            if obj is not None:
                for name, value in vars(obj).items():
                    if torch.is_tensor(value) and name not in ("dense_out_buf", "scale_buf", "zdust_buf"):
                        yield value
        for values in s.kv.values():
            yield from values
        for state in s.hyena.values():
            for value in (state.short_hist, state.h_ring):
                yield value.reshape(len(value), 2, -1).transpose(0, 1)

    for i in range(2):
        frame = x[:, i:i+1]
        with torch.no_grad():
            expected = ref._tick(frame, p)
        with ExitStack() as stack:
            if projection == "s2":
                stack.enter_context(torch.no_grad())
            if not i:
                stack.enter_context(target.register_forward_hook(corrupt))
            out = stream._tick(frame, p)
        assert stream._prompt_ok.tolist() == [False, True]
        assert out["occ_logits"][0].isnan().all()
        for key in ("mask_logits", "occ_logits"):
            torch.testing.assert_close(out[key][1], expected[key][1], atol=0, rtol=0)
        assert stream.dec_state.ic2_e_fg0 is not None and stream.dec_state.ic2_e_bg0 is not None
        for t, clean in zip(states(stream), states(ref), strict=True):
            if t is not None:
                assert t.isfinite().all()
                torch.testing.assert_close(t[1], clean[1], atol=0, rtol=0)
    if projection == "s2":
        assert stream.gdn and stream.qm_state is not None and stream.mf_state is not None
    else:
        out["mask_logits"][1].square().mean().backward()
        assert all(t.grad.isfinite().all() for t in raw.parameters() if t.grad is not None)
    stream.close()
    ref.close()


@pytest.mark.skipif(not _GPU, reason="CUDA graph required")
def test_static_rollout_prompt_veto_and_recovery_gpu():
    device = torch.device("cuda")
    if not g._sm103(device):
        pytest.skip("SM103 rollout required")
    raw = g._load_student(g._student(device, 512), g._S2_STUDENT).train()
    weight = raw.blocks[0].mixer.short_conv_t.weight

    class EMA:
        def __init__(self):
            self.value = weight.detach().clone()

        @torch.no_grad()
        def step_if(self, accepted):
            self.value.copy_(torch.where(accepted, self.value.lerp(weight, .5), self.value))

    ema = EMA()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    with g.install_g65_stage3_train_accel(teacher, raw, rollout_chunks=3, ema_callback=ema) as b:
        x, p, y = g.g62.procedural_batch(1, 512, 1, seed=7, device=device)
        x, y = (t.repeat(1, 3, 1, 1, 1) for t in (x, y))
        p = p.float()
        opt = b.make_optimizer()

        def update(prompt):
            return b.train_step(x, prompt, target_masks=y, hard_gt_only=True, optimizer=opt)

        for _ in range(g._SINGLE_WARMUP):
            update(p)
        bad = p.clone()
        bad[0, 0, 0, 0] = float("nan")
        plan = None
        for prompt in (p, bad, p):
            before = weight.detach().clone()
            prev = ema.value.clone()
            state = {k: t.clone() for k, t in opt.state[weight].items()}
            row = update(prompt)
            if plan is None:
                plan = b._training_plan
            assert isinstance(plan, g._StaticRollout) and plan is b._training_plan
            assert bool(row["step_vetoed"]) == (prompt is bad)
            assert ema.value.isfinite().all()
            assert all(t.isfinite().all() for t in b.trainable.parameters())
            if prompt is bad:
                assert torch.equal(weight, before) and torch.equal(ema.value, prev)
                assert all(torch.equal(t, opt.state[weight][k]) for k, t in state.items())
            else:
                assert opt.state[weight]["step"] == state["step"] + 1
                assert not torch.equal(weight, before) and not torch.equal(ema.value, prev)
                torch.testing.assert_close(ema.value, prev.lerp(weight.detach(), .5))
        assert b.stats["train_replays"] == 3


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


class _ScalarReads(torch.utils._python_dispatch.TorchDispatchMode):
    reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.reads += 1
        return func(*args, **(kwargs or {}))


def test_static_rollout_optimizer_no_host_reads():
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
        with _ScalarReads() as trace:
            plan.step(b, opt, batch)
        assert trace.reads == 0 and ema.accepted
        snapshot = [p.clone(), *(v.clone() for v in opt.state[p].values())]
        plan.norm.fill_(10001.)
        plan.grads[0][1].fill_(float("nan"))
        with _ScalarReads() as trace:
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


_CALIBRATION = dict(q4_occ_weight=1.5, q4_empty_max_logit_weight=.55, q4_joint_empty_weight=.25,
                    q4_occ_pos_weight=.85, q4_empty_topk_pixels=1024)


@pytest.mark.skipif(not _GPU, reason="GB300 required")
@pytest.mark.parametrize("interleaved", [True, False], ids=["alternating", "sequential"])
def test_dual_resolution_nccl_replay_and_recapture(interleaved):
    device, _ = g._gpu1()
    torch.manual_seed(65)
    dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1, device_id=device)
    try:
        teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
        with g.g65_ddp_stream(device):
            raw = g.prepare_g65_student_for_ddp(g._student(device, 1024))
            student = g.DDP(raw, device_ids=[device.index], static_graph=True)
            original = student.logger
            student._set_ddp_runtime_logging_sample_rate(1)
            bridge = g.install_g65_stage3_train_accel(
                teacher, student, ddp_runtime_logging_sample_rate=1, compile_student=False,
                absent_mask_kl_weight=.4, **_CALIBRATION)
        with bridge, torch.cuda.stream(bridge._train_stream), torch.autocast(
                "cuda", dtype=torch.bfloat16, cache_enabled=True):
            assert bridge._train_stream is not None and bridge.q4.sync_ddp_denoms
            writer = bridge.writer_aux
            assert student.logger.sample_rate == 1
            writer._set_ddp_runtime_logging_sample_rate(1)
            writer_logger = writer.logger._logger
            lr = .01
            params = list(bridge.trainable_parameters())
            opt = torch.optim.SGD(params, lr=lr)
            batches = [g.g62.procedural_batch(1, size, 2, device=device, seed=size, occlusions=True)
                       for size in (1024, 512)]

            def update(batch):
                result = bridge.train_step(*batch[:2], target_masks=batch[2], optimizer=opt)
                torch.cuda.synchronize(device)
                assert not result["step_vetoed"] and result["grad_norm"] > 0, result
                return result

            # Replay must preserve the lazy tables for both resolutions,
            # even when corrupted values happen to produce finite losses.
            tables = raw.blocks[2].mixer._asym_rope_tables
            steps = g._DDP_WARMUP + 1
            order = [0, 1] * steps if interleaved else [0] * steps + [1] * steps
            for i, index in enumerate(order):
                update(batches[index])
                if i == order.index(1):
                    assert len(tables) >= 2
                    initial = {key: tuple(x.clone() for x in pair) for key, pair in tables.items()}
            assert bridge.stats["train_captures"] == 2
            torch.testing.assert_close(tables, initial, rtol=0, atol=0)
            assert len(bridge._training_plans) == 2
            for i in range(12):
                batch = batches[i % 2]
                # Compare a replay to eager backward at exactly the same weights.
                with torch.autocast("cuda", enabled=False):
                    out, _, _ = g._train_step(bridge, opt, batch, step_optimizer=False)
                    loss = out.loss.detach()
                    del out
                    norm = torch.nn.utils.clip_grad_norm_(params, 1.)
                    active = [p for p in params if p.grad is not None]
                    before = torch.cat([p.detach().flatten() for p in active])
                    expected = torch.cat([p.grad.flatten() for p in active]).mul_(-lr)
                result = update(batch)
                torch.testing.assert_close(result["loss"], loss, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(result["grad_norm"], norm, rtol=1e-3, atol=1e-5)
                delta = torch.cat([p.detach().flatten() for p in active]) - before
                assert delta.norm() > 0
                assert (delta - expected).norm() < .02 * expected.norm()
            assert bridge.stats["captures"] == bridge.stats["train_captures"] == 2
            bridge.retire_ddp_graph()
            assert not bridge._training_plans
            for _ in range(g._DDP_WARMUP + 1):
                update(batches[0])
            assert bridge.stats["captures"] == bridge.stats["train_captures"] == 3
            torch.testing.assert_close(tables, initial, rtol=0, atol=0)
        assert student.logger is original and writer.logger is writer_logger
        assert not bridge._training_plans
        # The native logger synchronizes the previous iteration's timer events.
        with torch.cuda.stream(bridge._train_stream):
            x, prompt, _ = batches[1]
            weight = raw.decoder.occ_head[-1].bias
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                before = weight.detach().clone()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = student(x, prompt, return_aux=False)
                    loss = out["occ_logits"].float().mean() + out["mask_logits"].float().mean()
                    for key in ("pass1_mask_logits_s4", "unc_logits"):
                        if out.get(key) is not None:
                            loss = loss + out[key][:0].sum(dtype=torch.float32)
                loss.backward()
                student._check_reducer_finalized()
                opt.step()
                torch.cuda.synchronize(device)
                assert loss.isfinite() and not torch.equal(weight, before)
    finally:
        dist.destroy_process_group()


def test_dual_resolution_lru_and_reset():
    assert g.SUPPORTS_MULTI_SHAPE_GRAPHS
    with patch.object(torch.cuda, "synchronize") as sync, \
            g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        assert b.max_graph_shapes == 2
        captures = []
        for index in range(2 * (g._SINGLE_WARMUP + 1) + 12):
            size = (1024, 512)[index % 2]
            b._select_graph(size)
            if b._warm < g._SINGLE_WARMUP:
                b._current.warm += 1
            elif b._training_plan is None:
                captures.append(size)
                b._current.training = object()
        assert captures == [1024, 512]
        sync.assert_not_called()
        small = b._training_plans[512]
        b._select_graph(1024)
        big = b._training_plan
        b._select_graph(256)
        assert tuple(b._training_plans) == (1024, 256)
        assert small.training is None and small.warm == 0
        assert b._training_plans[1024].training is big
        sync.assert_called_once()
        b.retire_ddp_graph()
        assert not b._training_plans and b._training_key is None and b._warm == 0
        b._select_graph(512)
    assert not b._training_plans


def test_lower_graph_capacity_retires_excess_in_lru_order(simulated_capture):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), max_graph_shapes=3) as b:
        for key in (1, 2, 3):
            b._select_graph(key)
            b._current.training = object()
        first, second, third = b._training_plans.values()
        b._select_graph(1)
        b.max_graph_shapes = torch.tensor(1)
        assert tuple(b._training_plans) == (1,) and b._current is first
        assert first.training is not None and second.training is third.training is None
        for key in (4, 5):
            previous = b._current
            b._select_graph(key)
            assert previous.training is None and tuple(b._training_plans) == (key,)
            b._current.training = object()


def test_student_warmup_pool_excludes_adamw_and_preserves_lazy_cache_keys():
    from contextlib import contextmanager

    pool = object()
    events = []

    @contextmanager
    def use_pool(selected):
        assert selected is pool
        events.append("enter")
        yield
        events.append("exit")

    def instrument(fn, event):
        def call(*args, **kwargs):
            events.append(event)
            return fn(*args, **kwargs)
        return call

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), hard_gt_only=True) as b, \
            patch.object(torch.cuda, "current_stream"), patch.object(b, "_shared_pool", return_value=pool), \
            patch.object(torch.cuda, "use_mem_pool", use_pool):
        opt = b.make_optimizer()
        batches = [g._TrainBatch(*g.g62.procedural_batch(1, size, 1, seed=9)) for size in (64, 96)]
        with patch.object(b, "_forward", instrument(b._forward, "forward")), \
                patch.object(g, "_backward", instrument(g._backward, "backward")), \
                patch.object(torch.nn.utils, "clip_grad_norm_", instrument(torch.nn.utils.clip_grad_norm_, "clip")), \
                patch.object(opt, "step", instrument(opt.step, "step")):
            for batch in batches:
                b._select_graph(b._training_signature(batch))
                b._update_on_stream(opt, batch, None)
                assert events == ["enter", "forward", "backward", "clip", "exit", "step"]
                events.clear()
        for batch in batches:
            assert b._training_plans[b._training_signature(batch)].warm == 1
        b.zero_grad()
        assert all(p.grad is None for p in b.trainable_parameters())


def test_shared_pool_survives_lru_and_drains_on_full_retirement():
    from unittest.mock import Mock

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, \
            patch.object(torch.cuda, "MemPool") as pool, patch.object(torch.cuda, "empty_cache") as empty, \
            patch.object(g.gc, "collect") as collect:
        assert b._shared_pool() is None
        b.cuda_graph = True
        with patch.object(b.trainable, "parameters", side_effect=lambda: iter([Mock(is_cuda=True)])):
            for size in (512, 1024, 256):
                b._select_graph(size)
                assert b._shared_pool() is pool.return_value
            pool.assert_called_once_with()
            collect.assert_not_called()
            empty.assert_not_called()
            b.retire_ddp_graph()
            assert b._graph_pool is None
            collect.assert_called_once_with()
            empty.assert_called_once_with()


@pytest.mark.parametrize("rate", [0, -1, 1., True])
def test_invalid_ddp_runtime_logging_sample_rate(rate):
    with pytest.raises(ValueError, match="ddp_runtime_logging_sample_rate"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), ddp_runtime_logging_sample_rate=rate)


def test_ddp_runtime_stats_suppression_is_local():
    from unittest.mock import Mock
    logger = Mock()
    logger.set_runtime_stats_and_log.side_effect = RuntimeError("CUDA_ERROR_INVALID_VALUE")
    wrapped = g._GraphDDPLogger(logger)
    wrapped.set_runtime_stats_and_log()
    logger.set_runtime_stats_and_log.assert_not_called()
    assert wrapped._get_ddp_logging_data() is logger._get_ddp_logging_data.return_value


@pytest.mark.parametrize("option,value", [
    ("absent_mask_kl_weight", -1.), ("absent_mask_kl_weight", float("nan")),
    ("q4_occ_weight", 1e39), ("absent_mask_kl_weight", 1e39),
    ("q4_joint_empty_weight", float("inf")), ("q4_empty_topk_pixels", 0),
    ("max_graph_shapes", False), ("max_graph_shapes", 0)])
def test_invalid_calibration_or_capacity(option, value):
    with pytest.raises(ValueError, match=option):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), **{option: value})


def test_absent_mask_kl_gradcheck():
    teacher = torch.tensor([-6., -.4, -5., -3.], dtype=torch.double).expand(1, 2, 1, 1, 4)
    y = torch.zeros_like(teacher, dtype=torch.bool)
    s = torch.randn_like(teacher, requires_grad=True)

    def loss(x):
        return g._MaskKL.apply(x, teacher, y, None, None, None, True)[0]

    assert torch.autograd.gradcheck(loss, (s,), atol=1e-8, rtol=1e-6)


def test_absent_mask_full_frame_scaling_veto_and_default():
    device = g._gpu1()[0] if _GPU else torch.device("cpu")
    s = torch.zeros(9, 16, 1, 1, 4, device=device, requires_grad=True)
    o = torch.zeros(s.shape[:3], device=device, requires_grad=True)
    y = torch.zeros_like(s, dtype=torch.bool)
    tm = torch.full_like(s[:, 7::8], -6.)
    tm[..., 0] = -.4  # one uncertain ROI pixel and three far background pixels
    to = torch.full_like(o[:, 7::8], -4.)
    unknown = torch.zeros(s.shape[:2], device=device, dtype=torch.bool)
    vanished, labels = unknown.clone(), ~unknown
    ignore = torch.zeros_like(y)
    unknown[1], vanished[2], labels[3] = True, True, False
    ignore[4, :, :, :, 2] = True
    tm[5, ..., 2] = 4.
    to[6] = 1.
    tm[7, ..., 1] = float("nan")
    y[8] = True
    tm[8], to[8] = 6., 4.
    kwargs = dict(unknown_void_frames=unknown, target_vanished=vanished, ignore_pixel_mask=ignore,
                  label_valid_mask=labels, unlabeled_kd_gate=True)

    def run(**settings):
        kd = g._endpoint_kd(s, o, tm, to, y, **kwargs, **settings)
        return kd, torch.autograd.grad(kd.loss, (s, o))

    off, baseline = run()
    zero, explicit = run(absent_mask_kl_weight=0.)
    for left, right in zip((*off, *baseline), (*zero, *explicit), strict=True):
        assert torch.equal(left, right)
    assert not baseline[0][:-1].any() and baseline[0][-1].any()
    on, (ds, do) = run(absent_mask_kl_weight=.375)
    assert on.mask_gate[:, 0, 0].tolist() == [True] + [False] * 7 + [True]
    assert not ds[1:8].any() and not do[1:3].any()
    assert torch.equal(ds[-1], baseline[0][-1]) and torch.equal(do, baseline[1])
    assert (ds[0, 7::8] > 0).all()
    z = tm[0] / 2
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    ref = .375 * 4 * (bce(s[0, 7::8] / 2, z.sigmoid(), reduction="none") -
                      bce(z, z.sigmoid(), reduction="none")).mean((1, 2, 3))
    torch.testing.assert_close(on.mask_kl, off.mask_kl + ref)
    torch.testing.assert_close(ds, baseline[0] + torch.autograd.grad(ref.mean(), s)[0], atol=1e-8, rtol=1e-6)
    if _GPU:
        assert len(g.audit_sm103a()) >= 2


def test_q4_calibration_defaults_and_overrides():
    device = g._gpu1()[0] if _GPU else torch.device("cpu")
    raw = g._student(device, 64) if _GPU else tiny()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device) if _GPU else ProbeTeacher()
    logits = torch.zeros((1, 16, 2, 64, 64), device=device, requires_grad=True)
    occ = torch.zeros(logits.shape[:3], device=device, requires_grad=True)
    truth = torch.zeros_like(logits)
    truth[:, :8, :, :16] = 1
    native = {}

    def run(**options):
        with g.install_g65_stage3_train_accel(teacher, raw, compile_student=False, **options) as bridge:
            assert not bridge.q4.sync_ddp_denoms
            assert bridge.absent_mask_kl_weight == options.get("absent_mask_kl_weight", 0.)
            for name in _CALIBRATION:
                actual = getattr(bridge.q4, name[3:])
                native.setdefault(name, actual)
                expected = native[name] if options.get(name) is None else options[name]
                assert actual == pytest.approx(expected)
            loss, _ = bridge.q4(logits, truth, occ_logits=occ, return_metrics=False)
            return loss.detach(), *torch.autograd.grad(loss, (logits, occ))

    with torch.no_grad():
        logits[:, 8:] = torch.linspace(-2., 2., 4096, device=device).reshape(64, 64)
    default = run()
    for name, value in dict(_CALIBRATION, q4_empty_topk_pixels=512).items():
        result = run(**{name: value})
        assert not torch.equal(result[0], default[0]), name
        assert any(not torch.equal(a, b) for a, b in zip(result[1:], default[1:], strict=True)), name
    explicit = run(**g._CALIBRATION_DEFAULTS)
    tuned = run(absent_mask_kl_weight=.4, **_CALIBRATION)
    for a, b, c in zip(default, explicit, tuned, strict=True):
        assert torch.equal(a, b) and c.isfinite().all() and not torch.equal(a, c)


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("chunks", [1, 3])
def test_ddp_zero_occupancy_hard_transitions(static, chunks):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=39)
        x, y = (t.repeat(1, chunks, 1, 1, 1) for t in (x, y))
        student = g.DDP(tiny(), static_graph=static)
        g._match_pointwise_grad_strides(student.module)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, rollout_chunks=chunks,
                q4_occ_weight=0., q4_joint_empty_weight=0.) as bridge:
            opt = bridge.make_optimizer(lr=1e-3)
            head = student.module.decoder.occ_head
            bias = head[-1].bias
            for hard in (False, True, True, False):
                before = bias.detach().clone()
                row = bridge.train_step(x, p, target_masks=y, optimizer=opt, hard_gt_only=hard)
                student._check_reducer_finalized()
                assert not row["step_vetoed"] and torch.isfinite(row["grad_norm"])
                if hard:
                    assert all(weight.grad is None for weight in head.parameters())
                    assert (bias - before).item() == 0.
                    assert opt.state[bias]["step"] == 1
                else:
                    assert bias.grad is not None and not torch.equal(bias, before)
                if not static:
                    assert all(weight.grad is None for weight in student.module.decoder.aux_heads.parameters())
            if not static and chunks == 1:
                with student.no_sync():
                    bridge.train_step(x, p, target_masks=y, optimizer=opt, step_optimizer=False)
                assert bias.grad.abs().item() > 0
                bridge.train_step(x, p, target_masks=y, optimizer=opt, zero_grad=False, hard_gt_only=True)
                assert bias.grad.abs().item() > 0 and opt.state[bias]["step"] == 3
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_partial_void_only_vetoes_affected_object_in_kd(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=23)
    x, y = (t.repeat(1, chunks, 1, 1, 1) for t in (x, y))
    y[:, 7::8] = False
    ignore = torch.zeros_like(y)
    ignore[:, 7::16, 0, 0, 0] = True
    unknown = torch.zeros(x.shape[:2], dtype=torch.bool)
    unknown[:, 15::16] = True
    targets = [(torch.full_like(p, -6.), torch.full_like(p[..., 0, 0], -4.))] * 2
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                         absent_mask_kl_weight=.4) as b, \
            patch.object(b, "_targets", return_value=targets), \
            patch.object(b, "_window_targets", return_value=targets):
        out = b(x, p, target_masks=y, ignore_pixel_mask=ignore, unknown_void_frames=unknown)
        assert out.endpoints.mask_gate.tolist() == [[[False, True], [False, False]] * chunks]
        grad, = torch.autograd.grad(out.kd_loss, out.mask_logits)
        assert not grad[:, 7::16, 0].any() and not grad[:, 15::16].any()
        assert grad[:, 7::16, 1].flatten(2).any(-1).all()


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_default_off_void_compatibility_with_cfc58a58(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=23)
    x, y = (t.repeat(1, chunks, 1, 1, 1) for t in (x, y))
    y[:, 7::8] = False
    targets = [(torch.full_like(p, -6.), torch.full_like(p[..., 0, 0], -4.))] * 2
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny().eval(), rollout_chunks=chunks) as b, \
            patch.object(b, "_targets", return_value=targets), patch.object(b, "_window_targets", return_value=targets):
        def run(ignore, unknown=None):
            out = b(x, p, target_masks=y, ignore_pixel_mask=ignore, unknown_void_frames=unknown)
            grad, = torch.autograd.grad(out.kd_loss, out.occ_logits)
            return out.kd_loss.detach(), grad

        for asymmetric in (False, True):
            ignore = torch.zeros_like(y)
            ignore[:, 7::16, :1 if asymmetric else 2, 0, 0] = True
            # cfc58a58 promoted implicit pixel voids to frame vetoes only
            # for rollouts. The second endpoint stays supervised everywhere.
            legacy_void = ignore.flatten(2).any(-1) if chunks > 1 else None
            loss, grad = run(ignore)
            old_loss, old_grad = run(ignore, legacy_void)
            if chunks == 1 or not asymmetric:
                assert torch.equal(loss, old_loss) and torch.equal(grad, old_grad)
            if asymmetric:
                assert not grad[:, 7::16, 0].any() and grad[:, 7::16, 1].ne(0).all()
                if chunks > 1:
                    assert not old_grad[:, 7::16].any()


def test_training_signature_tracks_policy_modules_and_storage():
    raw = tiny()
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 1, seed=9))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as b, patch.object(torch.cuda, "current_stream"):
        def key():
            return b._training_signature(batch)

        def change(obj, name, value):
            old = key()
            setattr(obj, name, value)
            assert key() != old

        initial = key()
        with torch.no_grad():
            next(raw.parameters()).add_(1.)
            raw.anchor_cv_in.logit_scale.add_(.01)
        assert key() == initial
        for name, value in _CALIBRATION.items():
            change(b.q4, name[3:], 512 if name == "q4_empty_topk_pixels" else value)
        change(b.q4, "_enable_joint_empty", False)
        change(b.q4, "_buf_w8", b.q4._buf_w8.clone())
        for _ in range(2):
            param = torch.nn.Parameter(torch.ones(()))
            change(b.q4, "extra_weight", param)
            assert b.q4.extra_weight is param
        change(b.q4, "mo_compete_margin", np.float64(12.))
        for name, value in dict(teacher_window=24, teacher_mode="fp8_fast", absent_mask_kl_weight=.5,
                                distractor_compete_weight=.15).items():
            change(b, name, value)
        for name, value in dict(rollout_chunks=3, use_fp8_staircase=True).items():
            old = key()
            with pytest.raises(AttributeError, match=name):
                setattr(b, name, value)
            assert key() == old
        ic = raw.decoder.iter_corr
        change(b.teacher.anchor_tok, "training", True)
        change(ic, "training", False)
        change(ic, "_pass2_gate", torch.zeros_like(ic._pass2_gate))
        block = raw.blocks[0]
        assert block.drop_path == 0
        change(block, "drop_path", .2)
        change(block, "use_value_resid", not block.use_value_resid)
        change(raw, "use_value_resid", not raw.use_value_resid)
        b.writer_aux.register_buffer("test_buffer", torch.ones(2))
        change(b.writer_aux, "test_buffer", b.writer_aux.test_buffer.clone())
        change(ic, "_mem_corrupt_enabled", not ic._mem_corrupt_enabled)
        change(ic, "_mem_corrupt_noise_std", ic._mem_corrupt_noise_std + .1)
        old = key()
        ic._mem_corrupt_prob_buf.fill_(.25)
        assert key() != old
        old = key()
        b.writer_aux.test_buffer.fill_(2.)
        assert key() == old
        change(ic, "_mem_corrupt_prob_buf", ic._mem_corrupt_prob_buf.clone())
        change(ic, "_g29_causal_ic2_owner_id", id(ic))
        change(raw, "_g3_qm_return_iter1", True)
        raw.qm_refiner = torch.nn.Identity()
        change(raw.qm_refiner, "active_loop_k", 2)
        change(raw.qm_refiner, "_g3_compile_mode", "reduce-overhead")
        assert key() in {key()}


def test_training_signature_tracks_u1_rope_and_dustbin_without_cached_tables():
    raw = tiny()
    mixer = raw.blocks[0].mixer
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge:
        def signature():
            assert not mixer._rope_tables and not mixer._asym_rope_tables
            key = bridge._module_signature(for_capture=True)
            assert key is not None
            return key

        keys = [signature()]
        mixer.set_fov_norm_rope(False, ref_hw=(64, 64))
        keys.append(signature())
        mixer.set_fov_norm_rope(True, ref_hw=(64, 64))
        keys.append(signature())
        raw.anchor_cv_in.scale_norm_dustbin = True
        keys.append(signature())
        raw.anchor_cv_in.dustbin_ref_tokens = 4096
        keys.append(signature())
        assert len(set(keys)) == len(keys)
        assert signature() == keys[-1]


def test_training_signature_tracks_fov_rope_rebuild_and_cache_storage():
    from second_opt.vos.attention_3d import set_fov_norm_rope

    raw = tiny()
    mixer = raw.blocks[0].mixer
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 1, seed=9))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as b, patch.object(torch.cuda, "current_stream"):
        def tables():
            grid, device = (4, 3, 3), torch.device("cpu")
            return mixer._get_rope(grid, device), mixer._get_asym_kv_rope(grid, device)

        before = tables()
        old = b._training_signature(batch)
        assert set_fov_norm_rope(raw, True, (48, 48))
        assert not mixer._rope_tables and not mixer._asym_rope_tables
        after = tables()
        assert all(a[0].data_ptr() != z[0].data_ptr() for a, z in zip(before, after, strict=True))
        assert b._training_signature(batch) != old
        for cache in (mixer._rope_tables, mixer._asym_rope_tables):
            old = b._training_signature(batch)
            key = next(iter(cache))
            cache[key] = tuple(t.clone() for t in cache[key])
            assert b._training_signature(batch) != old


def test_manual_targets_preserve_hard_and_dual_resolution_plans():
    from unittest.mock import Mock
    teacher = ProbeTeacher()
    teacher.config.d_model = 2048
    teacher.encode_rgb_stem_2d = Mock()
    output = ((torch.zeros(1), torch.zeros(1)),) * 2
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "device"), \
            g.install_g65_stage3_train_accel(teacher, tiny()) as b, \
            patch.object(g, "_teacher_engines_eligible", return_value=True), \
            patch.object(g.g63a._RGBWindows, "_signature", return_value=("teacher",)), \
            patch.object(g.g63a, "_engines"), patch.object(g, "_pair", return_value=output) as eager, \
            patch.object(g, "_Plan", side_effect=lambda *a, pool: Mock(calls={}, replay=Mock(return_value=output))) as make:
        b.accelerated = b.cuda_graph = True
        b._window = object()

        def targets(size):
            frame = torch.zeros(1).expand(1, 16, 3, size, size)
            # Restrict CUDA emulation to the teacher. Real student autocast
            # contexts restore the state they read from these accessors.
            with patch.object(torch, "is_autocast_enabled", return_value=True), \
                    patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16):
                b._targets(frame, frame[:, 0, :1], None)

        targets(512)
        targets(512)
        assert b._manual.teacher.replay.call_count == 2 and make.call_count == 1
        b._select_graph("hard")
        assert b._manual.teacher is None
        hard = b._current
        hard.training = object()
        targets(512)
        eager.assert_called_once()
        assert b._current is hard and hard.teacher is hard.signature is None
        assert hard.training is not None and make.call_count == 1

        # Exercise the actual replay -> commit -> EMA path twice. Manual
        # calls from EMA must never install a teacher in this hard-only slot.
        with patch.object(torch.cuda, "current_stream") as stream:
            plan = hard.training = object.__new__(g._StaticTrainStep)
            plan.stream, plan.plan, plan.graph = stream(), None, Mock()
            plan.inputs = g._TrainBatch(None, None, None, hard_gt_only=True)
            plan.targets, plan.stairs, plan.parameters, plan.grads = (), {}, [], []
            plan.metrics, plan.norm = torch.ones(len(g._FIELDS)), torch.tensor(1.)
            hard.warm = g._SINGLE_WARMUP
            b.ema_callback = lambda: targets(512)
            opt = b.make_optimizer()
            for _ in range(2):
                b._update_on_stream(opt, plan.inputs, None)
                assert hard.teacher is hard.signature is None
            assert plan.graph.replay.call_count == 2 and eager.call_count == 3
            eager.reset_mock()
        b.retire_ddp_graph()
        for size in (1024, 512):
            b._select_graph(size)
            b._in_update = True
            targets(size)
            b._in_update = False
            b._current.training = object()
            b._current.warm = 11
        big, small = b._training_plans.values()
        snapshot = [(p.teacher, p.signature, p.training, p.warm) for p in (big, small)]
        targets(1024)
        assert big.teacher.replay.call_count == 2 and small.teacher.replay.call_count == 1
        assert b._current is small and tuple(b._training_plans) == (1024, 512)
        assert snapshot == [(p.teacher, p.signature, p.training, p.warm) for p in (big, small)]
        assert make.call_count == 3 and eager.call_count == 0
        b.retire_ddp_graph()
        targets(512)
        assert b._manual.teacher is not None
    assert b._manual.teacher is None


@pytest.mark.parametrize("initial", [1, 7])
def test_capture_restores_reducer_rates_on_error(initial):
    from unittest.mock import Mock, call
    from contextlib import ExitStack

    class Wrapper:
        def __init__(self):
            self.logger = Mock()
            self.reducer = Mock()

        def _set_ddp_runtime_logging_sample_rate(self, sample_rate):
            self.reducer._set_ddp_runtime_logging_sample_rate(sample_rate)

    student, writer = Wrapper(), Wrapper()
    bridge = Mock(student=student, writer_aux=writer)
    setter = student._set_ddp_runtime_logging_sample_rate
    with ExitStack() as stack, patch.object(g, "DDP", Wrapper), patch.object(g, "_capture_graph"):
        setter(initial)
        g._GraphDDPLogger.install(stack, student, initial)
        g._GraphDDPLogger.install(stack, writer)
        with g._capture_training_graph(bridge, object()):
            pass
        student.reducer._set_ddp_runtime_logging_sample_rate.assert_called_with(initial)
        student.reducer.reset_mock()
        student._set_ddp_runtime_logging_sample_rate(sample_rate=7)
        with pytest.raises(RuntimeError, match="capture"):
            with g._capture_training_graph(bridge, object()):
                for wrapper in (student, writer):
                    wrapper.reducer._set_ddp_runtime_logging_sample_rate.assert_called_with(2147483647)
                raise RuntimeError("capture")
        assert student.reducer._set_ddp_runtime_logging_sample_rate.call_args_list == [
            call(7), call(2147483647), call(7)]
        writer.reducer._set_ddp_runtime_logging_sample_rate.assert_called_with(100)
    assert setter == student._set_ddp_runtime_logging_sample_rate


@pytest.mark.parametrize("hard,absent", [(True, 0.), (False, .25)])
@pytest.mark.parametrize("chunks,sync", [(1, True), (1, False), (3, True), (4, True)])
def test_ddp_vote_rejects_mismatched_objective_before_training(hard, absent, chunks, sync):
    # The simulated peer also runs eager, with KD on and absent KL off.
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
    x, y = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y))

    def peer(bounds, op, group):
        assert op == dist.ReduceOp.MAX
        bounds[1] = -(bounds[0] & ~3)

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                         cuda_graph=False, absent_mask_kl_weight=absent) as b:
        assert b._train_stream is None
        b.student.require_backward_grad_sync = sync
        with patch.object(g, "DDP", type(b.student)), patch.object(dist, "all_reduce", side_effect=peer) as reduce, \
                patch.object(g, "_train_step") as train, patch.object(b, "_rollout_step") as rollout:
            with pytest.raises(RuntimeError, match="retire DDP graphs"):
                b.train_step(x, p, target_masks=y, optimizer=None, hard_gt_only=hard, step_optimizer=sync)
            reduce.assert_called_once()
            train.assert_not_called()
            rollout.assert_not_called()
            with pytest.raises(RuntimeError, match="objective layout"):
                b(x, p, target_masks=y, hard_gt_only=hard)
        if chunks == 1:
            batch = g._TrainBatch(x, p, y, hard_gt_only=hard)
            with patch.object(g, "DDP", type(b.student)), patch.object(dist, "all_reduce", side_effect=peer), \
                    pytest.raises(RuntimeError, match="objective layout"):
                g._train_step(b, None, batch, step_optimizer=False)


@pytest.mark.parametrize("manual", [False, True])
def test_noninterleaved_dual_resolution_keeps_captures_until_rope_rebuild(manual):
    from second_opt.vos.attention_3d import set_fov_norm_rope

    raw = tiny()
    a, b = (g._TrainBatch(*g.g62.procedural_batch(1, size, 1, seed=9)) for size in (64, 96))
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "current_stream"), \
            patch.object(torch.cuda, "use_mem_pool"), patch.object(g, "_StaticTrainStep") as capture, \
            g.install_g65_stage3_train_accel(ProbeTeacher(), raw, hard_gt_only=True, max_graph_shapes=2) as bridge, \
            patch.object(bridge, "_shared_pool", return_value=object()):
        opt = bridge.make_optimizer()
        for batch in (a, b):
            if manual and batch is b:
                with torch.no_grad():
                    bridge(b.frames, b.prompt, target_masks=b.target_masks)
            for _ in range(g._SINGLE_WARMUP + 1):
                bridge._select_graph(bridge._training_signature(batch))
                bridge._update_on_stream(opt, batch, None)
            assert bridge._training_plan is not None
        key = bridge._training_signature(a)
        assert tuple(bridge._training_plans) == (key, bridge._training_signature(b))
        bridge._select_graph(key)
        assert tuple(bridge._training_plans) == (bridge._training_signature(b), key)
        assert bridge._training_plan is not None
        bridge._update_on_stream(opt, a, None)
        assert bridge.stats["train_captures"] == capture.call_count == 2
        assert set_fov_norm_rope(raw, True, (48, 48))
        bridge._refresh_warmup_keys()
        assert bridge._training_signature(a) not in bridge._training_plans


def test_rollout_warmup_shares_student_pool_with_teacher_windows():
    from contextlib import contextmanager

    events = []

    @contextmanager
    def use_pool(pool):
        events.append("enter")
        yield
        events.append("exit")

    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
    batch = g._TrainBatch(x.repeat(1, 3, 1, 1, 1), p, y.repeat(1, 3, 1, 1, 1))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as b, \
            patch.object(b, "_shared_pool", return_value=object()), patch.object(torch.cuda, "use_mem_pool", use_pool):
        window = b._window_targets

        def targets(*args):
            events.append("teacher")
            return window(*args)

        b._rollout_graph = True
        with patch.object(b, "_window_targets", targets):
            b._update_on_stream(b.make_optimizer(), batch, None)
        assert events == ["enter", "teacher", "teacher", "teacher", "exit"]


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("brier", [True, False])
def test_native_q4_ddp_occupancy_participation(static, chunks, brier):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=39)
        x, y = (t.repeat(1, chunks, 1, 1, 1) for t in (x, y))
        student = g.DDP(tiny(), static_graph=static)
        g._match_pointwise_grad_strides(student.module)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, rollout_chunks=chunks,
                                             q4_joint_empty_weight=0., q4_occ_weight=0. if brier else 1.) as b:
            b.q4.mo_obj_weight = 1. if brier else 0.
            if brier:
                b.q4.set_flicker_occ_weight(1.)
                assert not b._anchors_occupancy()
                b.q4.set_flicker_occ_weight(0.)
                assert b._anchors_occupancy()
                b.q4.set_occ_brier_weight(1.)
            assert b._anchors_occupancy() == (not brier)
            bias = student.module.decoder.occ_head[-1].bias
            opt = b.make_optimizer(lr=1e-3)
            for hard in (False, True):
                before = bias.detach().clone()
                row = b.train_step(x, p, target_masks=y, optimizer=opt, hard_gt_only=hard)
                student._check_reducer_finalized()
                assert not row["step_vetoed"]
                if hard and not brier:
                    assert bias.grad is None and torch.equal(bias, before)
                    assert opt.state[bias]["step"] == 1
                else:
                    assert bias.grad is not None and bias.grad.abs().item() > 0
                    assert not torch.equal(bias, before) and opt.state[bias]["step"] == 1 + int(hard)
    finally:
        dist.destroy_process_group()


def test_native_q4_ddp_votes_distinguish_denominator_packets():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        b.student.require_backward_grad_sync = True
        b._sync_ddp_denoms = True

        def vote(prompt=0., fixed_lovasz_seed=False, mo_ce_weight=1., mo_compete_weight=.25, mo_obj_weight=1.):
            b.q4._enable_prompt_recon = bool(prompt)
            b.q4._fixed_lovasz_seed = fixed_lovasz_seed
            b.q4.mo_ce_weight = mo_ce_weight
            b.q4.mo_compete_weight = mo_compete_weight
            b.q4.mo_obj_weight = mo_obj_weight
            with patch.object(dist, "all_reduce") as reduce:
                b._vote_layout(torch.device("cpu"), False)
            packet = reduce.call_args.args[0]
            assert packet.dtype == torch.int32 and packet[0] == -packet[1]
            return packet[0].item()

        default = vote()
        b.distractor_compete_weight = .15
        assert default != vote()
        b.distractor_compete_weight = 0.
        assert default != vote(fixed_lovasz_seed=True)
        assert default == vote(mo_ce_weight=0.) == vote(mo_compete_weight=0.)
        assert len({default, vote(mo_ce_weight=0., mo_compete_weight=0.),
                    vote(mo_obj_weight=0.), vote(prompt=1.)}) == 4


@pytest.mark.parametrize("regime,captures", [
    ("dynamic", 0), ("annealed", 1), ("initially_zero", 1),
    ("fixed", 1), ("no_objects", 1),
])
def test_dynamic_lovasz_seed_runs_eagerly_without_warmup(simulated_capture, regime, captures):
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=9)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, \
            patch.object(b, "_can_capture", return_value=True), \
            patch.object(b, "_student_pool", wraps=b._student_pool) as pool:
        b._train_stream = torch.cuda.current_stream()
        b.q4.set_lovasz_seed(1337, fixed=regime == "fixed")
        b.q4.mo_obj_weight = 0. if regime == "no_objects" else 1.
        b.q4.set_lovasz_weight(0. if regime == "initially_zero" else .35)
        if regime == "initially_zero":
            b.q4._enable_lovasz = False
        if regime == "annealed":
            b.q4.set_lovasz_weight(0.)
            assert b.q4._enable_lovasz
        assert b._lovasz_active() == (regime in ("dynamic", "fixed"))
        assert b._q4_graph_eligible() == bool(captures)
        opt = b.make_optimizer()
        seed = b.q4._py_lov_seed
        for step in range(1, 6):
            row = b.train_step(x, p, target_masks=y, optimizer=opt, hard_gt_only=True)
            assert not row["step_vetoed"]
            if regime == "dynamic":
                assert b.q4._py_lov_seed == seed + step
                assert not b._training_plans and b._warm == b.stats["train_captures"] == 0
        assert b.stats["train_captures"] == captures
        assert b.stats["train_replays"] == captures * (5 - g._SINGLE_WARMUP)
        if regime == "dynamic":
            pool.assert_not_called()
            b.q4.set_lovasz_seed(seed, fixed=True)
            assert b._q4_graph_eligible()
            b.q4.set_lovasz_seed(seed, fixed=False)
            b.q4.set_lovasz_weight(0.)
            assert b._q4_graph_eligible()


@pytest.fixture
def simulated_capture():
    # Run the actual capture body and gradient publication on CPU.
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "current_stream"), \
            patch.object(torch.cuda, "use_mem_pool"), patch.object(torch.cuda, "CUDAGraph"), \
            patch.object(g, "_capture_training_graph"), patch.object(g.Stage3TrainAccelBridge, "_shared_pool"):
        yield


def _hard_batch(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=9)
    return g._TrainBatch(x.repeat(1, chunks, 1, 1, 1), p, y.repeat(1, chunks, 1, 1, 1), hard_gt_only=True)


@pytest.mark.parametrize("chunks", [1, 4])
def test_inference_eval_then_graph_training(simulated_capture, chunks):
    batch = _hard_batch(chunks)
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=chunks) as b, \
            patch.object(b, "_can_capture", return_value=True):
        b._rollout_graph = chunks > 1
        b._train_stream = torch.cuda.current_stream()
        opt = b.make_optimizer()
        raw.eval()
        with torch.inference_mode():
            raw(batch.frames, batch.prompt)
            assert raw._last_mid_tap.is_inference()
            assert raw.mid_corr_block._last_mid_delta_x.is_inference()
            b.q4._last_empty_top_z = torch.ones(2)
            raw.extra_tensor = torch.ones(2)
        raw.train()
        assert g._norm_attr(raw.extra_tensor)[-1] is None
        key = b._training_signature(batch)
        row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
        assert not row["step_vetoed"] and b._warm == 1
        assert b._lookup_graph(key) is b._current
        current = b._training_signature(batch)
        raw._last_mid_tap = raw.mid_corr_block._last_mid_delta_x = b.q4._last_empty_top_z = None
        assert b._training_signature(batch) == current


@pytest.mark.parametrize("chunks", [1, 4])
def test_per_call_hard_flag_switches_captured_objectives(simulated_capture, chunks):
    batch = _hard_batch(chunks)
    batch.target_masks[:, 7::8] = False
    p = batch.prompt
    targets = [(torch.full_like(p, -6.), torch.full_like(p[..., 0, 0], -4.))] * 2
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                         absent_mask_kl_weight=.5) as b, \
            patch.object(b, "_can_capture", return_value=True), patch.object(b, "_targets", return_value=targets), \
            patch.object(b, "_window_targets", return_value=targets):
        b._train_stream = torch.cuda.current_stream()
        b._rollout_graph = chunks > 1
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        flag = torch.tensor(True)
        plans = {}
        for hard in (True, False, True, False):
            flag.fill_(hard)
            view = batch._replace(hard_gt_only=flag)
            assert view.hard_gt_only is hard
            if hard not in plans:
                b._select_graph(b._training_signature(view))
                b._current.warm = g._SINGLE_WARMUP
                if not hard and chunks == 1:
                    b._current.teacher = targets
            row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=flag)
            assert (row["mask_kd"].item() == 0) is hard
            assert b._training_plan is plans.setdefault(hard, b._training_plan)
        assert plans[True] is not plans[False]
        assert b.stats["train_captures"] == 2 and b.stats["train_replays"] == 4
        for invalid in (torch.ones(1), torch.empty((), device="meta")):
            with _ScalarReads() as trace, pytest.raises(TypeError, match="hard_gt_only"):
                b(*batch[:2], target_masks=batch.target_masks, hard_gt_only=invalid)
            assert trace.reads == 0


@pytest.mark.parametrize("chunks", [3, 4])
def test_teacher_window_is_snapshot_at_assignment(simulated_capture, chunks):
    batch = _hard_batch(chunks)._replace(hard_gt_only=False)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        w = torch.tensor(16)
        b.teacher_window = w
        b._select_graph(b._training_signature(batch))
        w.fill_(24)
        assert type(b.teacher_window) is int and b.teacher_window == 16
        assert b._lookup_graph(b._training_signature(batch)) is b._current
        b.teacher_window = w
        assert b._lookup_graph(b._training_signature(batch)) is None


@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("container", [tuple, list])
def test_conv_sequence_scalars_invalidate_capture(simulated_capture, chunks, container):
    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = chunks > 1
        conv = b.student.stem.s2_in.conv
        spacing = torch.tensor(1)
        conv.padding = conv.dilation = (spacing, spacing) if container is tuple else [1, 1]
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        b._select_graph(b._training_signature(batch))
        old, _ = b._update_on_stream(opt, batch, None)
        assert b._lookup_graph(b._training_signature(batch)) is b._current
        if container is tuple:
            spacing.fill_(2)
        else:
            conv.padding[:] = [2, 2]
        key = b._training_signature(batch)
        assert b._lookup_graph(key) is None
        b._select_graph(key)
        new, _ = b._update_on_stream(opt, batch, None)
        assert new[0] != old[0]
        conv.nested = ((spacing,),)
        key = b._training_signature(batch)
        conv.nested = ((torch.tensor(3),),)
        assert b._training_signature(batch) != key
        conv.nested = [(spacing,)]
        assert b._training_signature(batch) != key
        conv.nested.append({"loop": conv.nested})
        assert b._training_signature(batch) == b._training_signature(batch)


@pytest.mark.parametrize("chunks", [1, 4])
def test_bridge_calibration_is_snapshot_at_assignment(simulated_capture, chunks):
    batch = _hard_batch(chunks)._replace(hard_gt_only=False)
    batch.target_masks[:, 7::8] = False
    p = batch.prompt
    targets = [(torch.full_like(p, -6.), torch.full_like(p[..., 0, 0], -4.))] * 2
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b, \
            patch.object(b, "_targets", return_value=targets), patch.object(b, "_window_targets", return_value=targets):
        b._rollout_graph = chunks > 1
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        weight = torch.tensor(0.)
        b.absent_mask_kl_weight = weight
        assert type(b.absent_mask_kl_weight) is float
        for _ in range(g._SINGLE_WARMUP + 1):
            b._select_graph(b._training_signature(batch))
            b._current.teacher = targets
            old, _ = b._update_on_stream(opt, batch, None)
        assert b._training_plan is not None and old[1] == 0
        weight.fill_(.5)
        assert b.absent_mask_kl_weight == 0. and b._training_signature(batch) == b._training_key
        b.absent_mask_kl_weight = .5
        key = b._training_signature(batch)
        assert b._lookup_graph(key) is None
        b._select_graph(key)
        b._current.teacher = targets
        new, _ = b._update_on_stream(opt, batch, None)
        assert new[1] > 0 and new[0] > old[0]


def test_bridge_settings_validate_every_assignment():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        for value in (True, torch.tensor(False), -1., 1e39, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="absent_mask_kl_weight"):
                b.absent_mask_kl_weight = value
        for name in ("hard_gt_only", "unlabeled_kd_gate", "absent_mask_kl_weight"):
            for value in (torch.ones(1), torch.empty((), device="meta")):
                with pytest.raises(TypeError, match=name):
                    setattr(b, name, value)
            if name != "absent_mask_kl_weight":
                flag = torch.tensor(True)
                setattr(b, name, flag)
                flag.fill_(False)
                assert getattr(b, name) is True
        assert b.absent_mask_kl_weight == 0.
        b._window = type("Window", (), {"mode": b.teacher_mode})()
        for name, value in dict(teacher_window=24, checkpoint_large_blocks=True,
                                max_graph_shapes=3, teacher_mode="fp8_fast").items():
            source = value if isinstance(value, str) else torch.tensor(value)
            setattr(b, name, source)
            if torch.is_tensor(source):
                source.zero_()
            assert type(getattr(b, name)) is type(value) and getattr(b, name) == value
            for invalid in (torch.ones(1), torch.empty((), device="meta")):
                with _ScalarReads() as trace, pytest.raises(TypeError, match=name):
                    setattr(b, name, invalid)
                assert trace.reads == 0 and getattr(b, name) == value
        assert b._window.mode == "fp8_fast" and b._window.stages == g.g63a._MODES["fp8_fast"]
        assert b._window.stages is not g.g63a._MODES["fp8_fast"]


def test_lease_settings_are_validated_once_and_read_only():
    settings = dict(rollout_chunks=1, use_fp8_staircase=False, ddp_runtime_logging_sample_rate=100,
                    qm_absent_null_sink=False, gdn2_l5_soft_occ_freeze=False)
    teacher, raw = ProbeTeacher(), tiny()
    invalid = (torch.ones(1), torch.empty((), device="meta"))
    for name in settings:
        for value in invalid:
            with _ScalarReads() as trace, pytest.raises(TypeError, match=name):
                g.install_g65_stage3_train_accel(teacher, raw, **{name: value})
            assert trace.reads == 0
    sources = {name: torch.tensor(value) for name, value in settings.items()}
    with g.install_g65_stage3_train_accel(teacher, raw, **sources) as b:
        for name, value in settings.items():
            sources[name].fill_(4 if name == "rollout_chunks" else 2)
            for replacement in (*invalid, sources[name]):
                with _ScalarReads() as trace, pytest.raises(AttributeError, match=name):
                    setattr(b, name, replacement)
                assert trace.reads == 0 and getattr(b, name) == value
        assert b._prepare_chunk.keywords["rollout_chunks"] == 1
        assert b._installed_ablation_keys == ()


def test_bridge_q4_read_only_during_use_and_after_close():
    class UnexpectedAccess:
        @property
        def __class__(self):
            raise AssertionError("replacement was inspected")

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, \
            g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as other:
        original = b.q4
        assert type(original) is g._BridgeQ4 and type(original).__bases__ == (VOSMultiObjLossQ4,)
        assert "_initializing_q4" not in vars(b)
        assert other.q4 is not original
        other.q4.sync_ddp_denoms = True
        for candidate in (original, other.q4, UnexpectedAccess(), None):
            with pytest.raises(AttributeError, match="q4 is read-only"):
                b.q4 = candidate
            assert b.q4 is original and not original.sync_ddp_denoms and other.q4.sync_ddp_denoms
    with pytest.raises(AttributeError, match="q4 is read-only"):
        b.q4 = None
    assert b.q4 is original


def test_q4_initialization_failure_removes_write_access():
    bridge = object.__new__(g.Stage3TrainAccelBridge)
    with patch.object(g, "_make_bridge_q4", side_effect=RuntimeError("factory failed")), \
            pytest.raises(RuntimeError, match="factory failed"):
        bridge.__init__(ProbeTeacher(), tiny())
    assert "_initializing_q4" not in vars(bridge)
    with pytest.raises(AttributeError, match="q4 is read-only"):
        bridge.q4 = None


def test_profile_hook_times_q4_without_replacing_it():
    profile = g._Profile()
    masks = torch.ones(1, 64, 2, 8, 8)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, patch.object(profile, "split", return_value=None) as split:
        original = b.q4
        with profile.instrument(b):
            assert b.q4 is original
            b.q4(masks, masks, return_metrics=False)
        b.q4(masks, masks, return_metrics=False)
        split.assert_called_once_with("q4_loss")


@pytest.mark.parametrize("kind", ["buffer", "parameter"])
def test_shared_child_alias_selects_distinct_graph_and_ignores_cycles(simulated_capture, kind):
    def child(value):
        module = torch.nn.Module()
        if kind == "buffer":
            module.register_buffer("scale", torch.tensor(value))
        else:
            module.scale = torch.nn.Parameter(torch.tensor(value), requires_grad=False)
        return module

    base = torch.nn.Module()
    base.first, base.second = child(1.), child(2.)
    base.active = base.first
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 2, seed=9), hard_gt_only=True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        b.q4.extra = base
        base.first.parent = base
        members = dict(g._iter_named_members(base, "_" + kind + "s"))
        assert list(members) == ["first.scale", "second.scale", "active.scale"]
        assert members["active.scale"] is base.first.scale
        first = b._training_signature(batch)
        b._select_graph(first)
        plan = b._current
        base.active = base.second
        second = b._training_signature(batch)
        assert second != first and b._lookup_graph(second) is None
        b._select_graph(second)
        assert b._current is not plan and len(b._training_plans) == 2
        base.active = base.first
        assert b._lookup_graph(b._training_signature(batch)) is plan
        base.active.scale.add_(1.)
        assert b._training_signature(batch) != first
        del base.first.parent


def test_bridge_q4_pickle_in_fresh_process():
    buf = io.BytesIO()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        b.q4.set_lovasz_seed(torch.tensor(37), fixed=torch.tensor(False))
        b.q4.set_occ_pos_weight(weight=torch.tensor(7.))
        torch.save(b.q4, buf)
    code = """
import io, sys, torch
q4 = torch.load(io.BytesIO(sys.stdin.buffer.read()), weights_only=False)
from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g
assert type(q4) is g._BridgeQ4
assert q4._py_lov_seed == 37 and q4._fixed_lovasz_seed is False
assert q4.occ_pos_weight == 7. and q4._buf_occ_pos_weight.item() == 7.
q4.set_occ_pos_weight(torch.tensor(5.))
assert q4.occ_pos_weight == 5.
try:
    q4.set_occ_pos_weight(torch.ones(1))
except TypeError:
    pass
else:
    raise AssertionError("unguarded setter")
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(_SRC), *sys.path]))
    subprocess.run([sys.executable, "-B", "-c", code], env=env, input=buf.getvalue(), check=True)


@pytest.fixture(params=["cpu", "meta", "fake_cuda"] + (["cuda"] if _GPU else []))
def invalid_control(request):
    device = request.param
    if device == "fake_cuda":
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            return torch.empty((), device="cuda")
    return torch.ones((1,) if device == "cpu" else (), device=device)


def test_lovasz_flags_rejected_before_graph_eligibility_reads():
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, patch.object(b, "_can_capture", return_value=True):
        opt = b.make_optimizer()
        for name, helper in (("_enable_lovasz", b._lovasz_enabled), ("_fixed_lovasz_seed", b._fixed_lovasz_seed)):
            for fixed in (False, True):
                flags = {"_fixed_lovasz_seed": torch.tensor(fixed), name: torch.tensor(1)}
                with patch.dict(vars(b.q4), flags), _ScalarReads() as trace:
                    with pytest.raises(TypeError, match=name):
                        helper()
                    with pytest.raises(TypeError, match=name):
                        b._q4_graph_eligible()
                    with pytest.raises(TypeError, match=name):
                        b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
                assert trace.reads == 0


def test_all_native_q4_setters_validate_before_conversion(invalid_control):
    from second_opt.vos.loss_kernels_q4 import _VOS_Q4_SCALAR_FIELDS

    setters = {name for name in dir(VOSMultiObjLossQ4)
               if name.startswith("set_") and not hasattr(torch.nn.Module, name)}
    assert len(setters) == 23
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        before = dict(q4._py_scalars), q4._py_lov_seed
        controls = {k for k, v in vars(q4).items() if id(type(v)) in g._EXACT_SCALAR_IDS}
        with _ScalarReads() as trace:
            for name in setters:
                with pytest.raises(TypeError, match=name):
                    getattr(q4, name)(invalid_control)
                with patch.dict(q4._modules, {"_enable_occ": torch.nn.Identity()}), \
                        pytest.raises(TypeError, match="_enable_occ"):
                    getattr(q4, name)(torch.tensor(2))
            for name in controls | set(_VOS_Q4_SCALAR_FIELDS) | {"_py_scalars", "future_control"}:
                with pytest.raises(TypeError, match=name):
                    setattr(q4, name, invalid_control)
                with patch.dict(vars(q4), {name: invalid_control}), pytest.raises(TypeError, match=name):
                    b._checked_q4()
            with pytest.raises(TypeError, match="fixed"):
                q4.set_lovasz_seed(torch.tensor(999), fixed=invalid_control)
            with pytest.raises(TypeError, match="weight"):
                q4.set_lovasz_weight(weight=invalid_control)
        assert trace.reads == 0 and before == (q4._py_scalars, q4._py_lov_seed)


@pytest.mark.parametrize("chunks", [1, 4])
def test_native_q4_control_validation_before_forward(chunks):
    batch = _hard_batch(chunks)
    invalid = torch.empty((), device="meta")
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        opt = b.make_optimizer()
        names = ("sync_ddp_denoms", "_enable_lovasz", "_fixed_lovasz_seed", "_enable_prompt_recon",
                 "lovasz_num_points", "empty_topk_pixels", "mo_obj_weight")
        for name in names:
            with _ScalarReads() as trace, pytest.raises(TypeError, match=name):
                setattr(b.q4, name, invalid)
            assert trace.reads == 0
            with patch.dict(vars(b.q4), {name: invalid}), _ScalarReads() as trace:
                with pytest.raises(TypeError, match=name):
                    b._training_signature(batch)
                with pytest.raises(TypeError, match=name):
                    b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
            assert trace.reads == 0


def _inject_control(q4, fields, **values):
    # Simulate corrupted storage independently of assignment/mutation guards.
    if fields is q4._py_scalars:
        fields = g._Q4_SCALARS[q4]
    return patch.dict(fields, values)


@pytest.mark.parametrize("storage", ["attrs", "_buffers", "_parameters", "_modules", "_py_scalars"])
def test_q4_controls_and_overrides_checked_in_every_storage_map(storage):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        fields = vars(q4) if storage == "attrs" else getattr(q4, storage)
        child = torch.nn.Identity()
        seed = torch.tensor(42)
        set_seed = q4.set_lovasz_seed  # Keep the native method even when its name is shadowed.
        for name, value in (("_enable_occ", child), ("training", 1), ("_fixed_lovasz_seed", torch.tensor(1)),
                            ("mo_obj_weight", child), ("occ_weight", torch.tensor(1j)),
                            ("_base_v1", child), ("loss_version", "v1"), ("_py_scalars", []),
                            ("_device_scalar", child), ("set_late", child), ("set_lovasz_seed", child)):
            with _ScalarReads() as trace:
                with pytest.raises(TypeError, match=name):
                    setattr(q4, name, value)
                with _inject_control(q4, fields, **{name: value}):
                    with pytest.raises(TypeError, match=name):
                        b._checked_q4()
                    with pytest.raises(TypeError, match=name):
                        set_seed(seed)
                    with pytest.raises(TypeError, match=name):
                        q4.mo_ce_weight = seed
            assert trace.reads == 0


def test_q4_rejects_mutable_and_nonreal_controls_before_conversion():
    class Margin(float, torch.nn.Module):
        def __init__(self, value):
            torch.nn.Module.__init__(self)

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        for value in (np.array(0.), np.ones(2), [], {}, object(), 1j, torch.tensor(1j), "1", None,
                      np.timedelta64(1, "D"), np.datetime64("2026-01-01"), Margin(12.)):
            with _ScalarReads() as trace:
                for name in ("mo_compete_margin", "mo_obj_weight", "occ_weight"):
                    with pytest.raises(TypeError, match=name):
                        setattr(q4, name, value)
                    with patch.dict(vars(q4), {name: value}), pytest.raises(TypeError, match=name):
                        b._checked_q4()
                with pytest.raises(TypeError, match="_py_scalars"):
                    q4._py_scalars = dict(q4._py_scalars, occ_weight=value)
                with pytest.raises(TypeError, match="set_occ_pos_weight"):
                    q4.set_occ_pos_weight(value)
            assert trace.reads == 0
        assert "mo_compete_margin" not in q4._modules
        with patch.dict(q4._modules, mo_compete_margin=Margin(12.)), pytest.raises(TypeError, match="mo_compete_margin"):
            b._checked_q4()


def test_q4_rejects_spoofed_types_without_accessing_class_or_mapping_methods():
    from unittest.mock import MagicMock

    class Spoof(torch.nn.Identity):
        @property
        def __class__(self):
            torch.tensor(1).item()
            return bool

    class UnsafeDict(dict):
        def items(self):
            pytest.fail("untrusted mapping inspected")

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        spoof = Spoof()
        mock = MagicMock(spec=bool)
        with _ScalarReads() as trace:
            assert g._norm_attr(spoof) is NotImplemented
            for name in ("_enable_occ", "mo_obj_weight", "loss_version", "set_late", "_py_scalars"):
                with pytest.raises(TypeError, match=name):
                    setattr(q4, name, spoof)
            for name in ("teacher_mode", "checkpoint_large_blocks", "veto_norm_max"):
                with pytest.raises(TypeError, match=name):
                    setattr(b, name, spoof)
            for fields in (vars(q4), q4._buffers, q4._parameters, q4._modules, q4._py_scalars):
                for value in (spoof, mock):
                    with _inject_control(q4, fields, _enable_occ=value), pytest.raises(TypeError, match="_enable_occ"):
                        b._occ_inactive()
            for name in ("_buffers", "_parameters", "_modules", "_py_scalars"):
                with patch.dict(vars(q4), {name: UnsafeDict()}), pytest.raises(TypeError):
                    b._checked_q4()
        assert trace.reads == 0


def test_q4_registered_controls_rejected_before_seed_or_ddp_updates():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        seed = q4._py_lov_seed, q4._buf_lov_seed.clone()
        flag = torch.tensor(True)
        with _ScalarReads() as trace:
            for value in (torch.nn.Parameter(flag, requires_grad=False), torch.nn.Buffer(flag)):
                for name in ("sync_ddp_denoms", "_fixed_lovasz_seed", "mo_obj_weight", "occ_weight"):
                    with pytest.raises(TypeError, match=name):
                        setattr(q4, name, value)
                    with patch.dict(vars(q4), {name: value}), pytest.raises(TypeError, match=name):
                        b._checked_q4()
            for fields in (q4._buffers, q4._parameters, q4._modules):
                with patch.dict(fields, _fixed_lovasz_seed=flag), pytest.raises(TypeError, match="_fixed_lovasz_seed"):
                    q4.set_lovasz_seed(torch.tensor(123), fixed=False)
                with patch.dict(fields, mo_compete_margin=torch.tensor(1.)), pytest.raises(TypeError, match="margin"):
                    b._checked_q4()
                with patch.object(b, "_sync_ddp_denoms", True), patch.dict(fields, sync_ddp_denoms=flag), \
                        pytest.raises(TypeError, match="sync_ddp_denoms"):
                    _ = b.q4
        assert trace.reads == 0
        assert q4._py_lov_seed == seed[0] and torch.equal(q4._buf_lov_seed, seed[1])


def test_metaclass_equality_cannot_admit_controls_or_storage():
    class SpoofType(type):
        def __eq__(cls, other):
            torch.tensor(1).item()
            return True

        def __getattribute__(cls, name):
            if name == "__mro__":
                pytest.fail("untrusted MRO lookup")
            return super().__getattribute__(name)

    class Spoof(float, torch.nn.Module, metaclass=SpoofType):
        def __init__(self, value):
            torch.nn.Module.__init__(self)

        @property
        def __class__(self):
            torch.tensor(1).item()
            return float

    class SpoofMap(dict, metaclass=SpoofType):
        def items(self):
            pytest.fail("untrusted mapping inspected")

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        spoof = Spoof(1.)
        with _ScalarReads() as trace:
            assert g._norm_attr(spoof) is NotImplemented
            for name in ("mo_compete_margin", "mo_prompt_ce_scale", "empty_topk_pixels", "_enable_occ"):
                with pytest.raises(TypeError, match=name):
                    setattr(q4, name, spoof)
                assert name not in q4._modules
            with pytest.raises(TypeError):
                q4.set_occ_focal_gamma(spoof)
            with patch.dict(vars(q4), _buffers=SpoofMap()), pytest.raises(TypeError):
                b._checked_q4()
        assert trace.reads == 0


def test_q4_scalar_map_is_locked_and_native_updates_stay_coherent():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), q4_occ_weight=1., q4_joint_empty_weight=0.) as b:
        q4 = b.q4
        scalars = q4._py_scalars
        packed = q4._buf_w8.clone()
        for name, value in (("_py_scalars", dict(scalars, occ_weight=0.)), ("_buffers_ready", False),
                            ("_py_distractor_topk_pixels", 7)):
            with pytest.raises(TypeError, match=name):
                setattr(q4, name, value)
            with pytest.raises(TypeError, match=name):
                delattr(q4, name)
        assert type(scalars) is g._ReadOnlyScalars and "_owned_py_scalars" not in vars(q4)
        with pytest.raises(TypeError):
            scalars["occ_weight"] = 0.
        with pytest.raises(TypeError):
            del scalars["occ_weight"]
        with pytest.raises(TypeError):
            dict.update(scalars, occ_weight=0.)
        with pytest.raises(TypeError):
            dict.__setitem__(scalars, "occ_weight", 0.)
        with pytest.raises(TypeError):
            scalars._owner = weakref.ref(q4)
        with pytest.raises(TypeError):
            del scalars._owner
        for replacement in (MappingProxyType(scalars.copy()), g._ReadOnlyScalars(q4)):
            with patch.dict(vars(q4), _py_scalars=replacement), pytest.raises(TypeError, match="_py_scalars"):
                b._checked_q4()
        with pytest.raises(TypeError, match="deepcopy"):
            copy.copy(q4)
        assert q4._py_scalars is scalars and not b._occ_inactive()
        assert torch.equal(packed, q4._buf_w8) and q4.occ_weight == q4._buf_occ_weight.item() == 1.

        class CheckLocked(torch.utils._python_dispatch.TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                with pytest.raises(TypeError):
                    dict.update(q4._py_scalars, occ_weight=42.)
                return func(*args, **(kwargs or {}))

        with CheckLocked():
            q4.occ_weight = 0.
        assert b._occ_inactive() and q4._buf_w8[7].item() == q4._buf_occ_weight.item() == 0.
        q4.set_lovasz_weight(.5)
        assert scalars["lovasz_weight"] == q4._buf_w8[1].item() == .5
        assert scalars is q4._py_scalars


def test_q4_reflected_operations_only_expose_disposable_dicts():
    class Change:
        def __eq__(self, other):
            other.update(occ_weight=0.)
            return False

        __ne__ = __ror__ = __eq__

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), q4_joint_empty_weight=0.) as b:
        q4 = b.q4
        scalars = q4._py_scalars
        assert not hasattr(scalars, "_backing")
        assert type(iter(scalars)) is type(iter(()))
        assert (scalars == Change()) is False
        assert (scalars != Change()) is False
        assert (scalars | Change()) is False
        for snapshot in (scalars.copy(), scalars | {}, {} | scalars):
            snapshot["occ_weight"] = 0.
        assert b._checked_q4() is q4 and not b._occ_inactive()
        assert q4.occ_weight == scalars["occ_weight"] == q4._buf_w8[7].item() == 1.


def test_q4_roundtrips_isolate_scalar_storage_flags_and_buffers():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        assert not q4._enable_occ_brier
        for clone in (copy.deepcopy(q4), pickle.loads(pickle.dumps(q4))):
            assert clone._py_scalars is g._Q4_PROXIES[clone]
            assert g._Q4_SCALARS[clone] is not g._Q4_SCALARS[q4]
            clone.set_occ_brier_weight(.75)
            clone.occ_weight = .5
            assert clone._enable_occ_brier and clone.occ_brier_weight == clone._buf_occ_brier_weight.item() == .75
            assert clone.occ_weight == clone._buf_w8[7].item() == .5
            assert not q4._enable_occ_brier and q4.occ_weight == q4._buf_w8[7].item() == 1.


def test_native_buffer_conversions_and_setters_preserve_dtypes():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        before = dict(q4.named_buffers())
        assert len(before) == 56
        for convert in (q4.half, q4.bfloat16, q4.double, lambda: q4.to(dtype=torch.float16)):
            with pytest.raises(TypeError, match="_buf_"):
                convert()
            assert all(q4._buffers[k] is v for k, v in before.items())
        q4.to("cpu")
        for name, buf in before.items():
            dtype = {"_buf_lov_seed": torch.int64, "_buf_distractor_topk_pixels": torch.int32}.get(name, torch.float32)
            assert buf.dtype is dtype
            with patch.dict(q4._buffers, {name: buf.half()}), _ScalarReads() as trace:
                with pytest.raises(TypeError, match=name):
                    b._checked_q4()
                with pytest.raises(TypeError, match=name):
                    q4.set_lovasz_weight(torch.tensor(100000.))
                assert trace.reads == 0
        q4.set_lovasz_weight(100000.)
        assert q4._buf_w8[1].item() == q4.lovasz_weight == 100000.


def test_q4_rejects_float32_underflow_before_changing_occupancy():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), q4_joint_empty_weight=0.) as b:
        q4 = b.q4
        with pytest.raises(ValueError, match="occ_weight underflows to zero in float32"):
            q4.occ_weight = 1e-60
        with pytest.raises(ValueError, match="mo_compete_margin underflows"):
            q4.mo_compete_margin = -1e-60
        with pytest.raises(ValueError, match="set_lovasz_weight underflows"):
            q4.set_lovasz_weight(torch.tensor(1e-60, dtype=torch.float64))
        assert q4.occ_weight == q4._buf_w8[7].item() == 1. and not b._occ_inactive()
        q4.occ_weight = float(np.finfo(np.float32).smallest_subnormal)
        assert q4._buf_w8[7].item() == q4.occ_weight > 0.
        q4.occ_weight = 0.
        assert b._occ_inactive()


def test_native_probability_domains_and_dynamic_seed_boundary():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        for name in ("dice_eps", "scale_area_min", "scale_area_max", "scale_area_ref", "scale_area_beta",
                     "ohem_top_frac", "ohem_max_frac", "ohem_min_pixels", "distractor_min_pixels"):
            with pytest.raises(ValueError, match=name):
                setattr(q4, name, 0)
        for name in ("ohem_top_frac", "ohem_max_frac", "distractor_topk_blend", "tversky_alpha",
                     "tversky_beta", "focal_alpha", "ohem_label_smoothing"):
            with pytest.raises(ValueError, match=name):
                setattr(q4, name, torch.tensor(4.))
            with _inject_control(q4, q4._py_scalars, **{name: 1.01}), pytest.raises(ValueError, match=name):
                b._checked_q4()
        with pytest.raises(ValueError, match="ohem_label_smoothing"):
            q4.ohem_label_smoothing = 1.
        with pytest.raises(ValueError, match="ohem_label_smoothing"):
            q4.ohem_label_smoothing = 1. - 1e-12
        with pytest.raises(ValueError, match="dice_eps"):
            q4.dice_eps = 1e-100
        with pytest.raises(ValueError, match="set_ohem_top_frac"):
            q4.set_ohem_top_frac(0.)
        q4.ohem_label_smoothing = 0.
        q4.ohem_min_pixels = 1
        q4.ohem_max_frac = 1.
        q4.set_ohem_top_frac(.0001)
        for seed in (-2**62 - 1, 2**62, 2**63 - 1):
            with pytest.raises(ValueError, match="set_lovasz_seed"):
                q4.set_lovasz_seed(seed, fixed=False)
        assert q4._fixed_lovasz_seed
        q4.set_lovasz_seed(2**62 - 1, fixed=False)
        batch = _hard_batch(1)
        row = b.train_step(*batch[:2], target_masks=batch.target_masks, hard_gt_only=True, optimizer=b.make_optimizer())
        assert not row["step_vetoed"] and q4._py_lov_seed == 0


def test_native_setters_check_destination_before_any_write():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        q4.set_lovasz_seed(1337, fixed=True)
        q4.set_distractor_topk_pixels(2)
        scalars = dict(q4._py_scalars)
        buffers = {k: v.clone() for k, v in q4.named_buffers()}
        setters = [name for name in dir(VOSMultiObjLossQ4) if g._native_setter(name)]
        assert len(setters) == 23
        for name in setters:
            setter = getattr(q4, name)
            key = next(iter(inspect.signature(setter).parameters))
            options = {}
            if name == "set_lovasz_seed":
                bad = (2**63, -2**63 - 1, np.uint64(2**63 + 7))
                tensor = torch.tensor(2**63, dtype=torch.uint64)
                options = {"fixed": torch.tensor(False)}
            elif name == "set_distractor_topk_pixels":
                bad = (2**31, -2**31 - 1)
                tensor = torch.tensor(2**31)
            else:
                bad = (math.nan, math.inf, 1e39, -1e39, int(torch.finfo(torch.float32).max) + 1, torch.tensor(True))
                tensor = torch.tensor(1e39, dtype=torch.float64)
            with _ScalarReads() as trace:
                for value in bad:
                    with pytest.raises(ValueError, match=name):
                        setter(value, **options)
                    with pytest.raises(ValueError, match=name):
                        setter(**{key: value}, **options)
            assert trace.reads == 0
            with pytest.raises(ValueError, match=name):
                setter(tensor, **options)
            assert q4._py_scalars == scalars and q4._py_lov_seed == 1337 and q4._fixed_lovasz_seed
            assert q4.distractor_topk_pixels == 2
            assert all(torch.equal(v, buffers[k]) for k, v in q4.named_buffers())
        q4.set_lovasz_seed(-2**62)
        q4.set_distractor_topk_pixels(2**31 - 1)
        q4.set_proto_margin_same(-torch.finfo(torch.float32).max)
        q4.set_lovasz_weight(-1.)
        assert q4._buf_lov_seed.item() == -2**62 and q4._buf_distractor_topk_pixels.item() == 2**31 - 1
        assert q4.proto_margin_same == -torch.finfo(torch.float32).max and q4.lovasz_weight == 0.


def test_live_q4_integer_and_float_domains_and_tensor_preflight():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        integers = ("empty_topk_pixels", "lovasz_num_points", "boundary_radius", "ohem_min_pixels",
                    "distractor_guard_radius", "flicker_guard_radius", "distractor_topk_pixels", "_py_lov_seed")
        with _ScalarReads() as trace:
            for name in integers:
                for value in (True, np.bool_(False), 5., np.float32(8.), torch.tensor(False), torch.tensor(5.)):
                    with pytest.raises(TypeError, match=name):
                        setattr(q4, name, value)
                with pytest.raises(ValueError, match=name):
                    setattr(q4, name, 2**63 if name == "_py_lov_seed" else -1)
            for name in ("empty_topk_pixels", "lovasz_num_points"):
                with pytest.raises(ValueError, match=name):
                    setattr(q4, name, 0)
            for setter in (q4.set_distractor_topk_pixels, q4.set_lovasz_seed):
                for value in (True, 3., torch.tensor(3.)):
                    with pytest.raises(TypeError):
                        setter(value)
            for name in ("mo_compete_margin", "mo_prompt_ce_scale", "ohem_max_frac", "occ_focal_gamma"):
                for value in (math.nan, math.inf, -1e39, np.bool_(False), torch.tensor(True)):
                    with pytest.raises(ValueError, match=name):
                        setattr(q4, name, value)
                if name != "mo_compete_margin":
                    with pytest.raises(ValueError, match=name):
                        setattr(q4, name, -1.)
        assert trace.reads == 0
        for fields in (vars(q4), q4._py_scalars):
            for name, value in (("empty_topk_pixels", 0), ("mo_compete_margin", math.nan),
                                ("occ_focal_gamma", -1.), ("ohem_max_frac", math.inf)):
                with _inject_control(q4, fields, **{name: torch.tensor(value)}), pytest.raises(ValueError, match=name):
                    b._checked_q4()
        q4.mo_compete_margin = -1.
        q4.lovasz_num_points = np.int32(8)
        q4.empty_topk_pixels = torch.tensor(5)
        assert b._checked_q4().mo_compete_margin == -1.
        assert type(q4.lovasz_num_points) is type(q4.empty_topk_pixels) is int


def test_q4_live_weights_reject_invalid_values_before_mutation():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), q4_occ_weight=1.) as b:
        q4 = b.q4
        q4.set_lovasz_seed(42, fixed=False)
        q4.set_lovasz_weight(.35)
        scalars = q4._py_scalars
        before = scalars.copy()
        buffers = {k: v.clone() for k, v in q4._buffers.items() if k in ("_buf_occ_weight", "_buf_lovasz_weight", "_buf_w8")}
        invalid = (math.nan, math.inf, np.float16(math.inf), 1e39, True, np.bool_(False), torch.tensor(True))
        for value in (*invalid, -1., torch.tensor(-1.)):
            for name in ("occ_weight", "lovasz_weight", "mo_obj_weight"):
                with pytest.raises(ValueError, match=name):
                    setattr(q4, name, value)
                with patch.dict(vars(q4), {name: value}), pytest.raises(ValueError, match=name):
                    b._q4_graph_eligible()
            with pytest.raises(TypeError, match="_py_scalars"):
                q4._py_scalars = dict(scalars, occ_weight=value)
            with _inject_control(q4, scalars, occ_weight=value), pytest.raises(ValueError, match="occ_weight"):
                b._occ_inactive()
        for value in invalid:
            with _ScalarReads() as trace:
                with pytest.raises(ValueError, match="lovasz_weight"):
                    q4.set_lovasz_weight(value)
                with pytest.raises(ValueError, match="lovasz_weight"):
                    q4.set_lovasz_weight(weight=value)
                with pytest.raises(ValueError, match="occ_weight"):
                    q4.occ_weight = value
            assert trace.reads == 0
        assert q4._py_scalars is scalars and scalars == before
        assert all(torch.equal(q4._buffers[k], v) for k, v in buffers.items())
        assert not b._q4_graph_eligible()


def test_q4_tensor_weights_are_read_only_after_all_controls_pass_preflight():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        q4 = b.q4
        mixed = dict(q4._py_scalars, occ_weight=torch.tensor(-1.), late=torch.ones(2))
        with _ScalarReads() as trace:
            with pytest.raises(TypeError, match="_py_scalars"):
                q4._py_scalars = mixed
            with _inject_control(q4, q4._py_scalars, **mixed), pytest.raises(TypeError, match="late"):
                b._checked_q4()
        assert trace.reads == 0


def test_q4_helpers_validate_even_short_circuited_controls_without_reads():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        b.student.require_backward_grad_sync = True
        q4 = b.q4
        helpers = (b._lovasz_enabled, b._lovasz_active, b._fixed_lovasz_seed, b._q4_graph_eligible,
                   b._occ_inactive, lambda: b._vote_layout(torch.device("cpu"), False))
        bad = torch.ones(2)
        flags = ("_enable_lovasz", "_fixed_lovasz_seed", "_enable_occ", "_enable_joint_empty",
                 "_enable_occ_brier", "_enable_flicker_occ", "sync_ddp_denoms", "_enable_prompt_recon")
        for name, value in [(key, torch.tensor(1)) for key in flags] + [("occ_weight", bad), ("lovasz_weight", bad)]:
            for weight in (0., torch.tensor(1.)):
                controls = {"mo_obj_weight": weight, "_enable_lovasz": torch.tensor(False), name: value}
                with patch.dict(vars(q4), controls), _ScalarReads() as trace:
                    for helper in helpers:
                        with pytest.raises(TypeError, match=name):
                            helper()
                assert trace.reads == 0


@pytest.mark.parametrize("chunks", [1, 4])
@pytest.mark.parametrize("mixed", [False, True])
def test_manual_occupancy_supervision_survives_annealing(chunks, mixed):
    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                         q4_occ_weight=1., q4_joint_empty_weight=0.) as b:
        b.q4.occ_weight = 0.
        assert b.q4._enable_occ and b._occ_inactive()
        opt = b.make_optimizer(lr=1e-3)
        bias = b.student.decoder.occ_head[-1].bias
        before = bias.detach().clone()
        b.zero_grad()
        for i in range(1 if mixed else 2):
            out = b(*batch[:2], target_masks=batch.target_masks, hard_gt_only=True)
            loss = out.loss
            if i == 0:
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(
                    out.occ_logits, torch.ones_like(out.occ_logits))
            (loss / 2).backward()
        assert bias.grad.item() < 0 and b._pending_manual
        if mixed:
            b.train_step(*batch[:2], target_masks=batch.target_masks, hard_gt_only=True,
                         optimizer=opt, zero_grad=False, loss_scale=.5)
        else:
            b.finish_step(opt)
        assert not b._pending_manual and bias.grad.item() < 0
        assert not b.step_vetoed and opt.state[bias]["step"] == 1 and bias.item() > before.item()


@pytest.mark.parametrize("chunks", [1, 4])
def test_dense_inactive_occupancy_commit_has_no_scalar_reads(chunks):
    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b.q4.occ_weight = 0.
        opt = b.make_optimizer(fused=True)
        commit = b._commit

        def checked(*args, **kwargs):
            assert not b._pending_manual
            with _ScalarReads() as trace:
                commit(*args, **kwargs)
            assert trace.reads == 0

        with patch.object(b, "_commit", checked):
            b.train_step(*batch[:2], target_masks=batch.target_masks, hard_gt_only=True, optimizer=opt)
        assert all(p.grad is None for p in b.student.decoder.occ_head.parameters())


@pytest.mark.parametrize("chunks", [1, 4])
def test_hook_occupancy_gradients_survive_removal_before_commit(chunks):
    batch = _hard_batch(chunks)

    def add_occ(module, args, kwargs, output):
        return output[0] + kwargs["occ_logits"].mean(), output[1]

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks,
                                         q4_occ_weight=0., q4_joint_empty_weight=0.) as b:
        assert b._occ_inactive()
        bias = b.student.decoder.occ_head[-1].bias
        opt = b.make_optimizer(lr=1e-3)
        kwargs = dict(target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
        with b.q4.register_forward_hook(add_occ, with_kwargs=True):
            assert not b._q4_graph_eligible()
            b.train_step(*batch[:2], **kwargs, step_optimizer=False)
        assert b._pending_hooks and bias.grad.abs().item() > 0
        row = b.train_step(*batch[:2], **kwargs, zero_grad=False)
        assert not row["step_vetoed"] and not b._pending_hooks
        assert bias.grad.abs().item() > 0 and opt.state[bias]["step"] == 1


@pytest.mark.parametrize("chunks", [1, 4])
def test_annealed_occupancy_matches_static_ddp(chunks):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    batch = _hard_batch(chunks)

    def run(ddp):
        torch.manual_seed(65)
        raw = tiny()
        student = g.DDP(raw, static_graph=True) if ddp else raw
        g._match_pointwise_grad_strides(raw)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, rollout_chunks=chunks,
                                             q4_occ_weight=1., q4_joint_empty_weight=0.) as b:
            opt = b.make_optimizer(lr=1e-3)
            head = raw.decoder.occ_head
            bias = head[-1].bias

            def step(**kwargs):
                row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt,
                                   hard_gt_only=True, **kwargs)
                assert not row["step_vetoed"]
                if ddp:
                    student._check_reducer_finalized()

            step()
            assert bias.grad.abs().item() > 0 and opt.state[bias]["step"] == 1
            before = bias.detach().clone()
            b.q4.occ_weight = 0.
            assert b.q4._enable_occ and b._occ_inactive() and b._anchors_occupancy() == ddp
            step()
            assert all(p.grad is None for p in head.parameters())
            result = bias.grad, opt.state[bias]["step"].item(), (bias - before).item()

            # A later inactive microbatch must preserve earlier occupancy work.
            b.q4.occ_weight = 1.
            step(step_optimizer=False)
            b.q4.occ_weight = 0.
            step(zero_grad=False)
            assert bias.grad.abs().item() > 0 and opt.state[bias]["step"] == 2
            return result

    standalone = run(False)
    _init_single_rank_cpu_group()
    try:
        assert run(True) == standalone == (None, 1, 0.)
    finally:
        dist.destroy_process_group()


def test_ddp_wrapper_parameter_and_global_hooks_block_capture():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        with g.install_g65_stage3_train_accel(ProbeTeacher(), g.DDP(tiny(), static_graph=True)) as b:
            assert b._q4_graph_eligible()
            for root in (b.student, b.writer_aux):
                assert type(root) is g.DDP
                for module in (root, root.module):
                    for register in (module.register_forward_pre_hook, module.register_forward_hook,
                                     module.register_full_backward_pre_hook, module.register_full_backward_hook):
                        with register(lambda *_: None):
                            assert not b._q4_graph_eligible()
                        assert b._q4_graph_eligible()
                parameter = next(p for p in root.parameters() if p.requires_grad)
                for register in (parameter.register_hook, parameter.register_post_accumulate_grad_hook):
                    with register(lambda *_: None):
                        assert not b._q4_graph_eligible()
                    assert b._q4_graph_eligible()
            hooks = torch.nn.modules.module
            for register in (hooks.register_module_forward_hook, hooks.register_module_forward_pre_hook,
                             hooks.register_module_full_backward_hook, hooks.register_module_full_backward_pre_hook):
                with register(lambda *_: None):
                    assert not b._q4_graph_eligible()
                assert b._q4_graph_eligible()
    finally:
        dist.destroy_process_group()


def test_ddp_buffer_and_builtin_hooks_invalidate_plans(simulated_capture):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        student = g.DDP(tiny(), static_graph=True)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student) as b:
            batch = _hard_batch(1)
            before = b._training_signature(batch, for_capture=True)
            assert before is not None and b._q4_graph_eligible()
            for root in (student, b.writer_aux):
                root._register_buffer_comm_hook(None, lambda *_: None)
                assert not b._q4_graph_eligible()
                assert b._training_signature(batch, for_capture=True) is None
                assert b._training_signature(batch) != before
                del root.buffer_hook
                assert b._q4_graph_eligible() and b._training_signature(batch) == before
            b.writer_aux._register_builtin_comm_hook(dist.BuiltinCommHookType.FP16_COMPRESS)
            assert not b.writer_aux._comm_hooks and not b._q4_graph_eligible()
            assert b._training_signature(batch, for_capture=True) is None
            assert b._training_signature(batch) != before
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("static", [True, False])
def test_ddp_comm_hooks_block_capture_and_preserve_anchor_gradients(static):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")

    def add_gradient(targets, bucket):
        for param, grad in zip(bucket.parameters(), bucket.gradients(), strict=True):
            if any(param is target for target in targets):
                grad.fill_(1.)
        future = torch.futures.Future()
        future.set_result(bucket.buffer())
        return future

    _init_single_rank_cpu_group()
    try:
        student = g.DDP(tiny(), static_graph=static)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, q4_occ_weight=0.,
                                             q4_joint_empty_weight=0.) as b:
            assert b._q4_graph_eligible() and b._occ_inactive()
            for root in (student, b.writer_aux):
                with patch.object(root, "_comm_hook", add_gradient, create=True):
                    assert not b._q4_graph_eligible()
                with patch.object(root, "_comm_hooks", [(add_gradient, None)]):
                    assert not b._q4_graph_eligible()
            assert b._q4_graph_eligible()
            head = student.module.decoder.occ_head
            anchors = [(head, head[-1].bias)]
            if not static:
                anchors.append((b._anchored_aux, next(b._anchored_aux.parameters())))
            student.register_comm_hook([p for _, p in anchors], add_gradient)
            writer = next(b.writer_aux.parameters())
            b.writer_aux.register_comm_hook((writer,), add_gradient)
            assert not b._q4_graph_eligible()
            batch = _hard_batch(1)
            opt = b.make_optimizer()
            row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
            assert not row["step_vetoed"]
            for module, target in [*anchors, (b.writer_aux, writer)]:
                assert target.grad.abs().sum() > 0 and opt.state[target]["step"] == 1
                assert all(p.grad is None for p in module.parameters() if p is not target)
    finally:
        dist.destroy_process_group()


def test_manual_aux_loss_survives_dynamic_ddp_commit():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        student = g.DDP(tiny(), static_graph=False)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student) as b:
            batch = _hard_batch(1)
            opt = b.make_optimizer()
            aux = next(b._anchored_aux.parameters())
            out = b(*batch[:2], target_masks=batch.target_masks)
            (out.loss + .001 * aux.sum()).backward()
            b.finish_step(opt)
            assert not b.step_vetoed and aux.grad.abs().sum() > 0 and opt.state[aux]["step"] == 1
    finally:
        dist.destroy_process_group()


def test_preexisting_teacher_hooks_block_capture_until_removed():
    teacher = ProbeTeacher()
    forward = teacher.register_forward_hook(lambda *_: None)
    backward = teacher.scale.register_hook(lambda grad: grad)
    with g.install_g65_stage3_train_accel(teacher, tiny()) as b:
        assert not b._q4_graph_eligible()
        forward.remove()
        assert not b._q4_graph_eligible()
        backward.remove()
        assert b._q4_graph_eligible()
        with teacher.anchor_tok.register_forward_pre_hook(lambda *_: None):
            assert not b._q4_graph_eligible()


def test_mro_and_class_descriptors_never_run_in_control_or_policy_checks():
    class Meta(type):
        @property
        def __mro__(cls):
            pytest.fail("metaclass MRO descriptor ran")

        @property
        def __dict__(cls):
            pytest.fail("metaclass dictionary descriptor ran")

    class Policy(metaclass=Meta):
        @property
        def __class__(self):
            pytest.fail("instance class descriptor ran")

        def __float__(self):
            pytest.fail("numeric conversion ran")

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        value = Policy()
        for field in b.q4._scalar_fields:
            with pytest.raises(TypeError, match=field):
                setattr(b.q4, field, value)
        vars(b.student)["policy"] = value
        b.student.policy_cache = {"nested": [value]}
        assert b._module_signature() != b._module_signature()


def test_policy_dataclass_types_immutable_scalars_and_mutable_containers():
    @dataclass
    class Required:
        dim: int

    @dataclass
    class First:
        mode: int = 1

    @dataclass
    class Second:
        mode: int = 1

    class Backend(Enum):
        A = 1
        B = 2

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        block.policy = [Required, First, Required(2), Backend.A, Decimal("1.2"), Fraction(2, 3), frozenset((1, 2))]
        for i, value in enumerate((Second, Required(3), Backend.B, Decimal("1.3"), Fraction(3, 4), frozenset()), 1):
            old = b._module_signature()
            assert old == b._module_signature()
            block.policy[i] = value
            assert old != b._module_signature()
        for seq in (bytearray(2), memoryview(bytearray(2)), array.array("f", [0., 1.]), deque([0, 1])):
            block.table = seq
            old = b._module_signature()
            assert old == b._module_signature()
            seq[0] = 9
            assert old != b._module_signature()


def test_stateful_numeric_subclasses_and_frozen_parameters_invalidate_plans(simulated_capture):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        for base in (float, int):
            class Rate(base):
                def __float__(self):
                    return self.effective

            block.drop_path = Rate(0)
            block.drop_path.effective = 0.
            key = b._training_signature(batch)
            b._select_graph(key)
            assert b._training_signature(batch, for_capture=True) is None
            block.drop_path.effective = .65
            assert b._lookup_graph(b._training_signature(batch)) is None
        block.drop_path = torch.nn.Parameter(torch.tensor(0.), requires_grad=False)
        old = b._training_signature(batch)
        assert old == b._training_signature(batch)
        block.drop_path.fill_(.65)
        assert old != b._training_signature(batch)
        block.schedule = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        old = b._training_signature(batch)
        block.schedule.add_(1.)
        assert old != b._training_signature(batch)


def test_unregistered_singleton_cpu_policy_tracks_unversioned_writes(simulated_capture):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        values = np.array([.1], dtype=np.float32)
        block.drop_path = torch.from_numpy(values)
        assert "drop_path" in vars(block)
        old = b._training_signature(batch, for_capture=True)
        values[0] = .65
        updated = b._training_signature(batch, for_capture=True)
        assert old is not None and updated != old
        block.drop_path.add_(0.)
        assert updated != b._training_signature(batch, for_capture=True)
        with torch.inference_mode():
            block.drop_path = torch.tensor([[.1]])
            old = b._training_signature(batch, for_capture=True)
            block.drop_path.fill_(.65)
            assert old is not None and old != b._training_signature(batch, for_capture=True)


def test_singleton_buffers_and_frozen_parameters_track_versions_and_cpu_values(simulated_capture):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        del block.drop_path
        block.register_buffer("drop_path", torch.tensor([.1]))
        block.rate = torch.nn.Parameter(torch.ones(1, 1), requires_grad=False)
        b.q4.rate = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        for t in (block.drop_path, block.rate, b.q4.rate):
            old = b._training_signature(batch)
            t.add_(0.)  # version only
            updated = b._training_signature(batch)
            assert old != updated
            t.data.fill_(.65)  # value only
            assert updated != b._training_signature(batch)
        with torch.inference_mode():
            block.drop_path = torch.tensor([.1])
            old = b._training_signature(batch)
            block.drop_path.fill_(.65)
            assert old != b._training_signature(batch)


def test_complex_cpu_scalars_distinguish_both_components(simulated_capture):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        b.student.phase = torch.tensor(1+2j)
        b.student.register_buffer("phase_buf", torch.tensor(1+2j))
        b.student.phase_param = torch.nn.Parameter(torch.tensor(1+2j), requires_grad=False)
        for value in (b.student.phase, b.student.phase_buf, b.student.phase_param):
            assert g._norm_attr(value) == ("cpu0", "torch.complex64", ("c", 1., 2.))
            for new in (1+3j, 4+3j):
                old = b._training_signature(batch)
                value.data.fill_(new)
                assert old != b._training_signature(batch)


def test_registered_tensor_subclasses_block_capture_before_storage_reads(simulated_capture):
    class Policy:
        def data_ptr(self):
            pytest.fail("read opaque storage")

    class Tensor(Policy, torch.Tensor):
        pass

    class Parameter(Policy, torch.nn.Parameter):
        pass

    class Buffer(Policy, torch.nn.Buffer):
        pass

    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        for module in (b.student.blocks[0], b.writer_aux):
            for cls in (Parameter, Tensor, Buffer):
                value = torch.Tensor._make_subclass(cls, torch.ones(1), False)
                if cls is Parameter:
                    module.register_parameter("rate", value)
                else:
                    module.register_buffer("rate", value)
                assert b._module_signature(for_capture=True) is None
                assert b._training_signature(batch, for_capture=True) is None
                assert b._training_signature(batch) != b._training_signature(batch)
                del module.rate


def test_subclass_policies_are_opaque_before_dataclass_or_container_inspection():
    class Rate(np.float32):
        def __float__(self):
            return self.effective

    class Threshold(float):
        def __le__(self, other):
            return self.effective <= other

    @dataclass(init=False)
    class Schedule(float):
        pass

    class Rates(dict):
        def items(self):
            pytest.fail("inspected a dict subclass")

    class Plain(float):
        pass

    @dataclass
    class Box:
        base: float = .1

        def __float__(self):
            return self.effective

    class Mode(Enum):
        LOW = .1

        def __float__(self):
            return self.effective

    class Descriptor:
        @property
        def __dataclass_fields__(self):
            pytest.fail("bound dataclass metadata descriptor")

    comparisons = [type("Compare", (), {op: lambda self, other: self.flag})()
                   for op in ("__lt__", "__le__", "__gt__", "__ge__")]
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        assert b._module_signature(for_capture=True) is not None
        for value in (Rate(.1), Threshold(.1), Schedule(.1), Plain(.1), Rates(),
                      Box(), Mode.LOW, Descriptor(), *comparisons):
            block.drop_path = value
            assert b._module_signature(for_capture=True) is None
            assert b._module_signature() != b._module_signature()


def test_student_policy_snapshots_extended_scalars_and_mutable_arrays(simulated_capture):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        block = b.student.blocks[0]
        for make in (float, np.longdouble, np.array):
            block.drop_path = make(0.)
            block.schedule = ([make(0.)],)
            key = b._training_signature(batch)
            b._select_graph(key)
            if make is np.array:
                block.drop_path[...] = .65
            else:
                block.drop_path = make(.65)
            assert b._lookup_graph(b._training_signature(batch)) is None
            block.drop_path = make(0.)
            assert b._training_signature(batch) == key
            block.schedule[0][0] = make(.65)
            assert b._lookup_graph(b._training_signature(batch)) is None


@pytest.mark.parametrize("pre", [False, True])
def test_forward_hooks_guard_graph_selection_except_profiling(simulated_capture, pre):
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b:
        key = b._training_signature(batch)
        b._select_graph(key)
        with g._Profile().instrument(b):
            assert b._q4_graph_eligible() and b._training_signature(batch) == key
            for module in (b.q4, b.student.blocks[0], b.student.mid_corr_block.mid_q_norm):
                register = module.register_forward_pre_hook if pre else module.register_forward_hook
                with register(lambda *_: None):
                    assert not b._q4_graph_eligible()
                    assert b._lookup_graph(b._training_signature(batch)) is None
                assert b._q4_graph_eligible() and b._training_signature(batch) == key


@pytest.mark.parametrize("chunks", [1, 4])
def test_numpy_student_policy_invalidates_capture(simulated_capture, chunks):
    import numpy as np

    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = chunks > 1
        block = b.student.blocks[0]
        block.drop_path = np.float32(0.)
        block.mixer.use_3d_rope = np.bool_(True)
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        for _ in range(g._SINGLE_WARMUP + 1):
            b._select_graph(b._training_signature(batch))
            b._update_on_stream(opt, batch, None)
        assert b._training_plan is not None
        assert b._training_signature(batch) == b._training_key
        block.drop_path = np.float32(.5)
        assert b._lookup_graph(b._training_signature(batch)) is None
        block.drop_path = 0.
        assert b._training_signature(batch) == b._training_key
        block.mixer.use_3d_rope = np.bool_(False)
        assert b._lookup_graph(b._training_signature(batch)) is None


@pytest.mark.parametrize("parameter", [False, True])
def test_optional_loss_schedule_retains_identity(parameter):
    scale = torch.tensor(1.)
    if parameter:
        scale = torch.nn.Parameter(scale, requires_grad=False)
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 2, seed=9), hard_gt_only=True)
    masks = torch.ones(1, 64, 2, 8, 8)

    def native():
        logits = torch.zeros(1, 64, 2, requires_grad=True)
        loss, _ = criterion(masks, masks, occ_logits=logits, return_metrics=False)
        loss = loss * criterion.scale
        return loss.item(), torch.autograd.grad(loss, logits)[0].sum().item()

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, patch.object(torch.cuda, "current_stream"):
        criterion = b.q4
        with _ScalarReads() as trace:
            criterion.scale = scale
        assert trace.reads == 0 and criterion.scale is scale
        if parameter:
            assert criterion._parameters["scale"] is scale
        key = b._training_signature(batch)
        low = native()
        assert low[0] > 0 and low[1] != 0
        scale.fill_(2.)
        assert b._training_signature(batch) != key
        high = native()
        assert high == pytest.approx(tuple(2 * v for v in low))
    assert type(criterion) is g._BridgeQ4 and criterion.scale is scale
    assert native() == pytest.approx(high)
    scale.fill_(1.)
    assert native() == pytest.approx(low)


def test_custom_registered_vectors_and_transient_tensors():
    batch = _hard_batch(1)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, patch.object(torch.cuda, "current_stream"):
        multi = b.q4
        multi.register_buffer("class_weights", torch.ones(2))
        multi._last_custom = torch.ones(2)
        multi._buf_custom = torch.ones(2)
        multi.offsets = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        key = b._training_signature(batch)
        multi.class_weights = multi.class_weights.clone()
        assert b._training_signature(batch) != key
        assert multi._buffers["class_weights"] is multi.class_weights
        assert multi._parameters["offsets"] is multi.offsets
        row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=b.make_optimizer(),
                           hard_gt_only=True)
        assert not row["step_vetoed"]


def test_unregistered_tensor_signature_uses_value_or_metadata():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b, patch.object(torch.cuda, "current_stream"):
        batch = _hard_batch(1)
        for obj in (b.q4, b.student.blocks[0]):
            obj.schedule = torch.tensor(.5)
            key = b._training_signature(batch)
            obj.schedule = obj.schedule.clone()
            assert b._training_signature(batch) == key
            obj.schedule.fill_(1.)
            assert b._training_signature(batch) != key
            if obj is b.q4:
                with _ScalarReads() as trace:
                    for invalid in (torch.ones(2), torch.empty((), device="meta")):
                        with pytest.raises(TypeError, match="schedule"):
                            obj.schedule = invalid
                assert trace.reads == 0
            # Non-scalar Q4 storage belongs to the kernel buffer namespace.
            obj._buf_schedule = torch.ones(2)
            key = b._training_signature(batch)
            obj._buf_schedule.add_(1.)
            assert b._training_signature(batch) != key
            obj._buf_schedule = torch.empty((), device="meta")
            assert b._training_signature(batch) != key


@pytest.mark.parametrize("chunks", [1, 4])
def test_lovasz_reactivation_matches_eager_seeds(simulated_capture, chunks):
    from second_opt.vos import loss_kernels_q4 as native

    batch = _hard_batch(chunks)

    def run(capture):
        with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b, \
                patch.object(b, "_can_capture", return_value=capture):
            b._rollout_graph = chunks > 1
            b._train_stream = torch.cuda.current_stream()
            b.q4.set_lovasz_seed(1337, fixed=False)
            b.q4.set_lovasz_weight(.35)
            b.q4.set_lovasz_weight(0.)
            opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)

            def step():
                row = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt, hard_gt_only=True)
                assert not row["step_vetoed"]
                return b.q4._py_lov_seed

            seeds = [step() for _ in range(5)]
            replays = (5 - g._SINGLE_WARMUP) if capture else 0
            assert b.stats["train_replays"] == replays
            b.q4.set_lovasz_weight(.35)
            with patch.object(native, "_exec_pixel_core_fwd", wraps=native._exec_pixel_core_fwd) as core:
                seeds.append(step())
            assert b.stats["train_replays"] == replays
            return seeds, [call.kwargs["lov_seed_i"] for call in core.call_args_list]

    eager = run(False)
    assert eager == ([1337 + i * chunks for i in range(1, 7)],
                     list(range(1338 + 5 * chunks, 1338 + 6 * chunks)))
    assert run(True) == eager


@pytest.mark.parametrize("chunks", [1, 4])
def test_interior_dlpack_grad_survives_retirement(simulated_capture, chunks):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        batch = _hard_batch(chunks)
        b._rollout_graph = chunks > 1
        b._select_graph(b._training_signature(batch))
        b._current.warm = g._SINGLE_WARMUP
        b._update_on_stream(b.make_optimizer(), batch, None)
        target = b.student.gamma_in
        source = next(p.grad for p in b.trainable_parameters() if p.grad is not None
                      and p.grad.is_contiguous() and p.grad.numel() >= target.numel() + 7)
        alias = torch.from_dlpack(source.flatten()[7:7 + target.numel()].view_as(target))
        assert alias.data_ptr() == source.data_ptr() + 7 * source.element_size()
        b.zero_grad()
        target.grad = alias
        assert b._has_live_pooled_grads() and b._owns_grad_storage(target)
        b.retire_ddp_graph()
        assert target.grad.data_ptr() != alias.data_ptr() and torch.equal(target.grad, alias)


@pytest.mark.parametrize("retire", ["close", "retire_ddp_graph"])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("chunks", [1, 3])
def test_retirement_relocates_only_published_pool_grads(simulated_capture, retire, static, chunks):
    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = chunks > 1
        b._select_graph(b._training_signature(batch))
        b._current.warm = g._SINGLE_WARMUP if static else 0
        b._update_on_stream(b.make_optimizer(), batch, None)
        assert (b._training_plan is not None) == static
        grads = [(p, weakref.ref(p.grad), p.grad.untyped_storage().data_ptr(), p.grad.clone())
                 for p in b.trainable.parameters() if p.grad is not None]
        assert len(grads) > 2
        first = grads[0][0]
        replacement = first.grad = first.grad.clone()
        for p, ref, ptr, _ in grads[1::2]:
            p.grad = p.grad.detach()
            assert p.grad is not ref() and p.grad.untyped_storage().data_ptr() == ptr
        assert b._has_live_pooled_grads()
        getattr(b, retire)()
        gc.collect()
        assert not b._pooled_grad_storages and first.grad is replacement
        for p, ref, ptr, expected in grads:
            assert ref() is None and p.grad.untyped_storage().data_ptr() != ptr
            assert torch.equal(p.grad, expected)


@pytest.mark.parametrize("retire", ["close", "retire_ddp_graph"])
@pytest.mark.parametrize("chunks", [1, 4])
def test_retirement_in_inference_mode_keeps_grads_mutable(simulated_capture, retire, chunks):
    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = chunks > 1
        b._select_graph(b._training_signature(batch))
        b._current.warm = g._SINGLE_WARMUP
        opt = b.make_optimizer()
        b._update_on_stream(opt, batch, None)
        params = [p for p in b.trainable.parameters() if p.grad is not None]
        assert params and b._has_live_pooled_grads()
        with torch.inference_mode():
            getattr(b, retire)()
        assert all(not p.grad.is_inference() for p in params)
        opt.zero_grad(set_to_none=False)
        assert torch.nn.utils.clip_grad_norm_(params, 1.) == 0.


@pytest.mark.parametrize("failure", ["backward", "clip"])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("chunks,retire", [(1, "retire_ddp_graph"), (4, "close")])
def test_interrupted_pooled_update_retires_grads(simulated_capture, failure, static, chunks, retire):
    def abort(*args):
        raise RuntimeError("injected " + failure)

    batch = _hard_batch(chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = chunks > 1
        b._select_graph(b._training_signature(batch))
        b._current.warm = g._SINGLE_WARMUP if static else 0
        hook = (next(b.trainable_parameters()).register_post_accumulate_grad_hook(abort)
                if failure == "backward" else patch.object(torch.nn.utils, "clip_grad_norm_", abort))
        with hook, pytest.raises(RuntimeError, match="injected " + failure):
            b._update_on_stream(b.make_optimizer(), batch, None)
        assert b._pending_metrics is None and not b._pool_live
        published = [(p, p.grad.untyped_storage().data_ptr()) for p in b.trainable.parameters() if p.grad is not None]
        assert published and set(b._pooled_grad_storages) == {
            (ptr, ptr + p.grad.untyped_storage().nbytes()) for p, ptr in published}
        getattr(b, retire)()
        assert not b._pooled_grad_storages
        assert all(p.grad.untyped_storage().data_ptr() != ptr for p, ptr in published)


def _exercise_warmup_caches(b, pool, device, monkeypatch):
    from second_opt.vos import corr_kernels, hyena_nd as hyena, loss_kernels_q4 as q4
    from second_opt.vos.sm103_speedups import gluon_nvfp4_hyena_sm103 as gluon
    from second_opt.vos import attention_3d, metrics, nvfp4_mlp, nvfp4_qkv
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29

    tables = []
    for module, names in (
        (g29, ("_DFT_MATS_CACHE",)), (corr_kernels, ("_COORD_CACHE",)),
        (hyena, ("_DFT_CACHE", "_SPATIAL_2D_DFT_CACHE", "_CONV1D_T_DIAG_CACHE",
                 "_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE")),
        (gluon, ("_GLUON_HYENA_DFT_CACHE", "_GLUON_EMPTY_SENTINELS")),
        (nvfp4_mlp, ("_RHT16_MAT_CACHE", "_RHT64_BF16_CACHE", "_GPU_SR_SEED_BUFS")),
        (nvfp4_qkv, ("_EMPTY_SENTINELS",)),
        (attention_3d, ("_CUDNN_CONST_SCALARS_CACHE", "_CUDNN_DEV_SCRATCH_CACHE")),
        (metrics, ("_DISK_KERNEL_TORCH_CACHE",)), (q4, ("_DUMMY_CACHE", "_ONES_CACHE")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, {})
            tables.append(getattr(module, name))
    b.teacher.anchor_tok._grid_cache = {}
    tables.extend((b.teacher.anchor_tok._grid_cache, b.q4._zero_distractor_cache))
    old = torch.ones(1, device=device)
    monkeypatch.setattr(q4, "_SCRATCH_CACHE", g.OrderedDict(old=old))
    monkeypatch.setattr(gluon, "_GLUON_Q64_DESC_CACHE", {"old": (old, None)})
    b._current.warm = 1  # Lazy tables may first appear on later warmups.
    with b._student_pool(pool):
        g29.get_dft_mats(device, 64)
        corr_kernels._get_norm_coords_2d(8, 8, device)
        hyena._get_temporal_dft_tables(8, 8, 16, 0, 16, 16, 0, 0, device)
        hyena._get_spatial_2d_dft_tables(8, 8, 16, 16, 0, 0, 8, 8, device)
        hyena._get_conv1d_t_diag_proj(8, True, device)
        hyena._w10_get_1d_dft_tables(8, 8, 16, 0, device)
        hyena._w10_get_cufft_bwd_phase(16, 16, 0, 0, device)
        for table in tables[7:]:
            table["new"] = torch.arange(8, device=device)
        q4._get_scratch("pc_tile_stats", (1024,), torch.float32, device, 0)
        gluon._GLUON_Q64_DESC_CACHE["new"] = (old.clone(), object())
        assert all(tables) and len(q4._SCRATCH_CACHE) == 2
        originals = [x for x in torch.utils._pytree.tree_leaves(tables) if torch.is_tensor(x)]
    assert list(q4._SCRATCH_CACHE) == ["old"] and q4._SCRATCH_CACHE["old"] is old
    assert list(gluon._GLUON_Q64_DESC_CACHE) == ["old"] and gluon._GLUON_Q64_DESC_CACHE["old"][0] is old
    moved = [x for x in torch.utils._pytree.tree_leaves(tables) if torch.is_tensor(x)]
    assert {x.data_ptr() for x in originals}.isdisjoint(x.data_ptr() for x in moved)
    for x, y in zip(originals, moved, strict=True):
        assert torch.equal(x, y)
    if device.type == "cuda":
        segments = pool.snapshot(include_traces=False)

        def pooled(t):
            return any(s["address"] <= t.data_ptr() < s["address"] + s["total_size"] for s in segments)

        assert all(map(pooled, originals)) and not any(map(pooled, moved))
    return moved


def test_late_warmup_evacuates_persistent_caches_and_discards_scratch(monkeypatch):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as b, \
            patch.object(torch.cuda, "use_mem_pool"):
        _exercise_warmup_caches(b, object(), torch.device("cpu"), monkeypatch)


@pytest.mark.skipif(not _GPU, reason="GB300 required")
@pytest.mark.parametrize("retire", ["_drop_graph", "close"])
def test_gpu1_pool_cache_integrity_and_release(monkeypatch, retire):
    device, _ = g._gpu1()
    size = 32 * 1024**2
    with torch.cuda.stream(torch.cuda.Stream(device=device)), g.install_g65_stage3_train_accel(
            ProbeTeacher().to(device), tiny().to(device), rollout_chunks=3) as b:
        b.cuda_graph = True
        b._select_graph("first")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=b._shared_pool().id, stream=torch.cuda.current_stream()):
            scratch = torch.ones(size, device=device, dtype=torch.uint8)
            live = scratch.clone()
            del scratch
        b._current.training = (graph, live)
        b._select_graph("second")
        tables = _exercise_warmup_caches(b, b._shared_pool(), device, monkeypatch)
        expected = [x.clone() for x in tables]
        graph.replay()
        assert all(torch.equal(x, y) for x, y in zip(tables, expected, strict=True))
        assert live.amin().item() == 1
        del graph, live
        torch.cuda.synchronize()
        allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        getattr(b, retire)()
        torch.cuda.synchronize()
        assert b._graph_pool is None
        assert allocated - torch.cuda.memory_allocated() >= size
        assert reserved - torch.cuda.memory_reserved() >= size


@pytest.mark.parametrize("rollout", [False, True])
@pytest.mark.parametrize("warm", [0, 1, g._SINGLE_WARMUP])
@pytest.mark.parametrize("swap", [None, "trainable", "bridge", "dlpack", "dlpack_bridge"])
def test_live_student_commit_isolates_reentrant_teacher(rollout, warm, swap):
    from unittest.mock import Mock

    teacher = ProbeTeacher()
    teacher.config.d_model = 2048
    teacher.encode_rgb_stem_2d = Mock()
    frame = torch.zeros(1).expand(1, 16, 3, 512, 512)
    output = ((torch.zeros(1), torch.zeros(1)),) * 2
    resident = Mock(calls={}, replay=Mock(return_value=output))
    with patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "device"), \
            g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=4 if rollout else 1) as b, \
            patch.object(torch.cuda, "current_stream") as stream, \
            patch.object(g, "_teacher_engines_eligible", return_value=True), \
            patch.object(g.g63a._RGBWindows, "_signature", return_value=("teacher",)), \
            patch.object(g.g63a, "_engines"), patch.object(g, "_pair", return_value=output) as eager, \
            patch.object(g, "_Plan", return_value=resident):
        b.accelerated = b.cuda_graph = True
        b._window = object()

        def diagnostic(*args):
            # Restrict CUDA emulation to the teacher. Real student autocast
            # contexts restore the state they read from these accessors.
            with patch.object(torch, "is_autocast_enabled", return_value=True), \
                    patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16):
                b._targets(frame, frame[:, 0, :1], None)

        def overwrite(inputs):
            shared.fill_(9.)
            return output

        first, second = b.student.gamma_in, b.student.patch_embed.prompt_frame_emb

        def check_post_step():
            if swap:
                left, right = first.grad.detach(), second.grad.detach()
                if swap.startswith("dlpack"):
                    left, right = torch.from_dlpack(left), torch.from_dlpack(right)
                    assert left.untyped_storage() is not first.grad.untyped_storage()
                if swap != "dlpack":
                    if swap.endswith("bridge"):
                        b.zero_grad()
                    else:
                        b.trainable.zero_grad(set_to_none=True)
                    assert not b._has_live_pooled_grads()
                first.grad, second.grad = right, left
                assert b._owns_grad_storage(first) and b._owns_grad_storage(second)
            else:
                for p in b.trainable.parameters():
                    if p.grad is not None:
                        p.grad = p.grad.detach()
            independent = next(p for p in b.trainable.parameters() if p is not first and p is not second)
            replacement = independent.grad = torch.ones_like(independent)
            assert not b._owns_grad_storage(independent)
            published = [(p, p.grad.clone()) for p in b.trainable.parameters()
                         if p.grad is not None and p is not independent]
            assert published and not b._pool_live and b._has_live_pooled_grads()
            # Keep the published storages alive so CPU clones cannot reuse their addresses.
            pooled = [p.grad.untyped_storage() for p, _ in published]
            addresses = {storage.data_ptr() for storage in pooled}
            diagnostic()
            assert eager.call_count == 3 and resident.replay.call_count == 1
            assert all(torch.equal(p.grad, expected) for p, expected in published)
            b.retire_ddp_graph()
            assert independent.grad is replacement
            assert all(torch.equal(p.grad, expected) and p.grad.untyped_storage().data_ptr() not in addresses
                       for p, expected in published)

        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=9)
        chunks = b.rollout_chunks
        batch = g._TrainBatch(x.repeat(1, chunks, 1, 1, 1), p, y.repeat(1, chunks, 1, 1, 1))
        b._select_graph(b._training_signature(batch))
        b._in_update = True
        diagnostic()
        b._in_update = False
        batch = batch._replace(hard_gt_only=True)
        b._select_graph(b._training_signature(batch))
        b._current.warm = warm
        b._rollout_graph = rollout
        if warm < g._SINGLE_WARMUP:
            opt = torch.optim.SGD(b.trainable_parameters(), lr=.01)
            opt.register_step_pre_hook(diagnostic)
            b.ema_callback = diagnostic
            materialize = g._metrics

            def checked_metrics(out, norm):
                assert b._pool_live
                return materialize(out, norm)

            with patch.object(b, "_shared_pool", return_value=object()), patch.object(torch.cuda, "use_mem_pool"), \
                    patch.object(g, "_metrics", checked_metrics):
                metrics, _ = b._update_on_stream(opt, batch, None)
            assert b._warm == warm + 1 and torch.isfinite(metrics).all()
            assert eager.call_count == 2 and resident.replay.call_count == 1
            shared = first.grad if swap else next(p.grad for p in b.trainable.parameters() if p.grad is not None)
            resident.replay.side_effect = overwrite
            check_post_step()
            return
        plan = object.__new__(g._StaticRollout if rollout else g._StaticTrainStep)
        b._current.training = plan
        plan.inputs = g._TrainBatch(None, None, None, hard_gt_only=True)
        plan.graph, plan.norm = Mock(), torch.tensor(1.)
        parameter = first if swap else next(b.trainable_parameters())
        parameter.detach().zero_()
        shared = torch.ones(len(g._FIELDS) + parameter.numel())
        plan.metrics = shared[:len(g._FIELDS)]
        grad = shared[len(g._FIELDS):].view_as(parameter)
        grads = [(parameter, grad)]
        if swap:
            grads.append((second, torch.full_like(second, 2.)))
        if rollout:
            plan.counts, plan.grads = {}, grads
        else:
            plan.stream, plan.plan, plan.targets, plan.stairs = stream(), None, (), {}
            plan.parameters, plan.grads = zip(*grads, strict=True)

        resident.replay.side_effect = overwrite
        opt = torch.optim.SGD([parameter], lr=.01)
        opt.register_step_pre_hook(diagnostic)
        b.ema_callback = diagnostic
        metrics, _ = b._update_on_stream(opt, plan.inputs, None)
        assert eager.call_count == 2 and resident.replay.call_count == 1
        assert torch.equal(parameter, torch.full_like(parameter, -.01))
        check_post_step()
        assert (shared == 1.).all()
        assert torch.equal(metrics, torch.ones_like(metrics))


@pytest.mark.parametrize("chunks", [3, 4])
def test_shared_ignore_mixed_visibility_matches_t16_kd(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=23)
    y[:, 7::8, 0] = False
    y[:, 7::8, 1] = True
    ignore = torch.zeros_like(y[:, :, :1])
    ignore[:, 7::8, :, 0, 0] = True
    tm = torch.full_like(p, 6.)
    to = torch.full_like(p[..., 0, 0], 4.)
    tm[:, 0], to[:, 0] = -6., -4.
    targets = [(tm, to)] * 2
    raw = tiny().eval()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as b, patch.object(b, "_targets", return_value=targets):
        ref = b(x, p, target_masks=y, ignore_pixel_mask=ignore)
        grads = torch.autograd.grad(ref.kd_loss, (ref.mask_logits, ref.occ_logits))
        for grad in grads:
            assert not grad[:, :, 0].any() and grad[:, :, 1].any()

    # Hold logits fixed so the comparison isolates the objective from
    # changes to recurrent state after the first 16 frames.
    rollout = g._Rollout.__call__

    def fixed_logits(*args, **kwargs):
        out = rollout(*args, **kwargs)
        for name in ("mask_logits", "occ_logits"):
            out[name] = getattr(ref, name).detach().requires_grad_()
        return out

    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=chunks) as b, \
            patch.object(b, "_window_targets", return_value=targets), patch.object(g._Rollout, "__call__", fixed_logits):
        x, y, ignore = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y, ignore))
        out = b(x, p, target_masks=y, ignore_pixel_mask=ignore)
        torch.testing.assert_close(out.kd_loss, ref.kd_loss)
        for name in ("mask_gate", "occ_gate"):
            assert torch.equal(getattr(out.endpoints, name), getattr(ref.endpoints, name).repeat(1, chunks, 1))
        actual = torch.autograd.grad(out.kd_loss, (out.mask_logits, out.occ_logits))
        for grad, expected in zip(actual, grads, strict=True):
            for part in grad.chunk(chunks, 1):
                torch.testing.assert_close(part, expected / chunks)
        legacy = b(x, p, target_masks=y, ignore_pixel_mask=ignore, unknown_void_frames=ignore.flatten(2).any(-1))
        assert legacy.kd_loss == 0 and out.kd_loss > 0


def test_builtin_weakref_and_bound_method_attributes_stay_capture_eligible():
    class SubRef(weakref.ref):
        def __le__(self, other):
            return False

    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as b:
        blk = b.student.blocks[0]
        blk._owner_ref = weakref.ref(blk)
        blk._bound_fwd = blk.forward
        blk._builtin_fn = len
        assert b._module_signature(for_capture=True) is not None
        blk._owner_ref = SubRef(blk)
        assert b._module_signature(for_capture=True) is None


def test_train_step_accumulated_regularizer_preserves_anchor_grads():
    _init_single_rank_cpu_group()
    try:
        torch.manual_seed(0)
        raw = tiny()
        ddp = g.DDP(raw, static_graph=False, find_unused_parameters=False)
        x, p, y = g.g62.procedural_batch(1, 64, 2, seed=13)
        x4, y4 = x.repeat(1, 4, 1, 1, 1), y.repeat(1, 4, 1, 1, 1)
        with g.install_g65_stage3_train_accel(
                ProbeTeacher(), ddp, rollout_chunks=4, q4_occ_weight=0.0) as b:
            opt = torch.optim.AdamW(b.trainable_parameters(), lr=1e-3, weight_decay=0.0, fused=False)
            occ_p = next(raw.decoder.occ_head.parameters())
            w_p = next(b.writer_aux.parameters())
            aux_p = next(raw.decoder.aux_heads.parameters())
            before = [q.detach().clone() for q in (occ_p, w_p, aux_p)]
            with ddp.no_sync():
                b.train_step(x4, p, target_masks=y4, optimizer=opt, hard_gt_only=True,
                             loss_scale=0.5, step_optimizer=False)
            sum(0.01 * q.square().sum() for q in (occ_p, w_p, aux_p)).backward()
            res = b.train_step(x4, p, target_masks=y4, optimizer=opt, hard_gt_only=True,
                               loss_scale=0.5, zero_grad=False)
            assert not res["step_vetoed"]
            for q, prev in zip((occ_p, w_p, aux_p), before, strict=True):
                assert q.grad is not None and bool(q.grad.any())
                assert (q.detach() - prev).abs().max().item() > 1e-4
                assert q in opt.state
    finally:
        dist.destroy_process_group()


def test_dynamic_rollout_ddp_clears_zero_diagnostic_anchors_and_preserves_real_grads():
    _init_single_rank_cpu_group()
    try:
        torch.manual_seed(0)
        raw = tiny()
        ddp = g.DDP(raw, static_graph=False, find_unused_parameters=False)
        x, p, y = g.g62.procedural_batch(1, 64, 2, seed=17)
        x4, y4 = x.repeat(1, 4, 1, 1, 1), y.repeat(1, 4, 1, 1, 1)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), ddp, rollout_chunks=4) as b:
            opt = torch.optim.AdamW(b.trainable_parameters(), lr=1e-3, fused=False)
            diag = [q for n, q in raw.named_parameters()
                    if n.startswith(("decoder.iter_corr.unc_head.", "decoder.iter_corr.pass1_mask_head."))]
            assert diag
            before = [q.detach().clone() for q in diag]
            res = b.train_step(x4, p, target_masks=y4, optimizer=opt)
            assert not res["step_vetoed"]
            for q, prev in zip(diag, before, strict=True):
                assert q.grad is None
                assert torch.equal(q.detach(), prev)
                assert q not in opt.state
            # Seed momentum via manual loss, then ensure subsequent unsupervised step drifts 0.0.
            out = b(x4, p, target_masks=y4)
            (out.loss + 0.01 * diag[0].square().sum()).backward()
            b.finish_step(opt)
            assert diag[0] in opt.state and diag[0].grad is not None and bool(diag[0].grad.any())
            after_manual = diag[0].detach().clone()
            b.train_step(x4, p, target_masks=y4, optimizer=opt)
            assert diag[0].grad is None
            assert torch.equal(diag[0].detach(), after_manual)
    finally:
        dist.destroy_process_group()


def test_dynamic_rollout_ddp_zero_reads_and_active_mid_occ_zero_grad():
    from torch.utils._python_dispatch import TorchDispatchMode
    from second_opt.vos import models

    class ScalarReadCounter(TorchDispatchMode):
        def __init__(self):
            self.reads = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.reads += 1
            return func(*args, **(kwargs or {}))

    def build_soft_freeze_student():
        torch.manual_seed(0)
        return models.build_vos_model(
            g.g63b._PRESET, d_model=128, d_ff=256, kernel_groups=16, img_size=64, t_len=16,
            causal_temporal=True, spatial_temporal_mode="2d_plus_1d_causal", num_registers=0,
            delta_num_anchors=0, mfbank_causal_best=True, ic2_causal_proto=True,
            hyena_backend="pytorch", grad_checkpoint=False).train()

    _init_single_rank_cpu_group()
    try:
        x, p, y = g.g62.procedural_batch(1, 64, 1, seed=19)
        x3, y3 = x.repeat(1, 3, 1, 1, 1), y.repeat(1, 3, 1, 1, 1)
        # Part A: isolated dynamic rollout DDP _commit() performs 0 host scalar reads.
        for hard_only in (False, True):
            raw = build_soft_freeze_student()
            ddp = g.DDP(raw, static_graph=False, find_unused_parameters=False)
            with g.install_g65_stage3_train_accel(ProbeTeacher(), ddp, rollout_chunks=3) as b:
                opt = b.make_optimizer(lr=1e-3, fused=True)
                orig_commit = b._commit
                counter = ScalarReadCounter()

                def counted_commit(*args, **kwargs):
                    with counter:
                        return orig_commit(*args, **kwargs)

                with patch.object(b, "_commit", counted_commit):
                    res = b.train_step(x3, p, target_masks=y3, optimizer=opt, hard_gt_only=hard_only)
                assert not res["step_vetoed"]
                assert counter.reads == 0

        # Part B: across both gdn2_l5_soft_occ_freeze in (False, True), mid_occ_head
        # keeps consistent zero-tensor gradients and matches standalone / static DDP / dynamic DDP identically.
        nosup = torch.zeros((1, 48), dtype=torch.bool)
        for freeze in (False, True):
            results = {}
            for mode in ("standalone", "static", "dynamic"):
                raw = build_soft_freeze_student()
                if freeze:
                    g.prepare_g65_student_for_ddp(raw, gdn2_l5_soft_occ_freeze=True)
                stu = raw if mode == "standalone" else g.DDP(
                    raw, static_graph=(mode == "static"), find_unused_parameters=False)
                with g.install_g65_stage3_train_accel(
                        ProbeTeacher(), stu, rollout_chunks=3, gdn2_l5_soft_occ_freeze=freeze,
                        q4_occ_weight=0.0) as b:
                    opt = b.make_optimizer(lr=1e-3, weight_decay=0.01, fused=True)
                    assert b._anchors_occupancy() == (freeze or mode != "standalone")
                    mid_p = raw.mid_corr_block.mf_bank.mid_occ_head.weight
                    r1 = b.train_step(x3, p, target_masks=y3, optimizer=opt, hard_gt_only=True)
                    assert not r1["step_vetoed"] and mid_p in opt.state
                    if not freeze:
                        # Seed momentum via manual loss to verify zero-grad step preserves momentum identically.
                        out = b(x3, p, target_masks=y3, hard_gt_only=True)
                        (out.loss + 0.01 * mid_p.square().sum()).backward()
                        b.finish_step(opt)
                    w_prev = mid_p.detach().clone()
                    r2 = b.train_step(x3, p, target_masks=y3, optimizer=opt, hard_gt_only=True,
                                      supervise_frame_mask=nosup)
                    assert not r2["step_vetoed"]
                    assert mid_p.grad is not None and not bool(mid_p.grad.any())
                    assert int(opt.state[mid_p]["step"].item()) == (2 if freeze else 3)
                    assert (mid_p.detach() - w_prev).abs().max().item() > 0.0
                    results[mode] = (
                        mid_p.detach().clone(),
                        opt.state[mid_p]["exp_avg"].detach().clone(),
                        opt.state[mid_p]["exp_avg_sq"].detach().clone(),
                    )
            for mode in ("static", "dynamic"):
                for actual, ref in zip(results[mode], results["standalone"], strict=True):
                    torch.testing.assert_close(actual, ref, atol=0.0, rtol=0.0)
    finally:
        dist.destroy_process_group()


def test_distractor_weight_validation():
    class Float(float):
        pass

    with pytest.raises(ValueError, match="distractor_compete_weight"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), distractor_compete_weight=-1.)
    with g.build_g65_stage3_train_accel_bridge(ProbeTeacher(), tiny(), distractor_compete_weight=.25) as b:
        for value in (-1., float("nan"), float("inf"), 1e-60, True, torch.tensor(False)):
            with pytest.raises(ValueError, match="distractor_compete_weight"):
                b.distractor_compete_weight = value
        for value in (Float(.1), torch.nn.Parameter(torch.ones(())), torch.nn.Buffer(torch.ones(())),
                      torch.empty((), device="meta")):
            with pytest.raises(TypeError, match="distractor_compete_weight"):
                b.distractor_compete_weight = value
        assert b.distractor_compete_weight == .25


@pytest.mark.parametrize("k,hard", [(1, False), (1, True), (2, False), (2, True),
                                    pytest.param(3, False, id="g80-k3")])
def test_distractor_single_chunk_matches_walnut(k, hard):
    from second_opt.vos import ws2_losses

    x, p, y = g.g62.procedural_batch(2, 64, k, seed=43)
    objects = torch.ones(2, k, dtype=torch.bool)
    objects[1, -1] = False
    sw = torch.tensor([.75, 1.25])
    ignore = torch.zeros_like(y)
    ignore[:, 1:, -1, :8, :8] = True
    unknown = torch.zeros(2, 16, dtype=torch.bool)
    vanished = unknown.clone()
    unknown[:, 3] = vanished[:, 4] = True
    y[:, 8] = False
    ignore[:, 8] = False
    d = torch.ones(2, 16, k, 32, 32)
    d[..., :2, 8:] = float("inf")
    d[..., -1, :] = float("nan")
    d[:, :, 0, 8:10] = .5
    clean = (torch.isfinite(d) & (d > .5)).repeat_interleave(2, -1).repeat_interleave(2, -2)
    active = objects[:, None, :, None, None]
    clean &= ~(((y | ignore) & active).any(2, keepdim=True))
    options = dict(target_masks=y, valid_objects=objects, sample_weights=sw, ignore_pixel_mask=ignore,
                   unknown_void_frames=unknown, target_vanished=vanished, hard_gt_only=hard)
    loss = ws2_losses.compute_distractor_compete_loss
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny().eval()) as b:
        with patch.object(ws2_losses, "compute_distractor_compete_loss") as skipped:
            full = d.nan_to_num(posinf=0).repeat_interleave(2, -1).repeat_interleave(2, -2)
            baseline = b(x, p, distractor_mask=full, **options)
            b.distractor_compete_weight = 0.
            zero = b(x, p, distractor_mask=full, **options)
            skipped.assert_not_called()
            for left, right in zip(baseline[:6], zero[:6], strict=True):
                assert torch.equal(left, right)
        b.distractor_compete_weight = .15
        with patch.object(ws2_losses, "compute_distractor_compete_loss", wraps=loss) as call:
            result = b(x, p, distractor_mask=d.squeeze(2) if k == 1 else d, **options)
        call.assert_called_once()

        def flat(v):
            return torch.cat([v[i:i+1, :, j:j+1] for i in range(2) for j in range(k)])

        assert torch.equal(call.call_args.args[2], flat(clean))
        void = (unknown | vanished).repeat_interleave(k, 0)
        assert torch.equal(call.call_args.kwargs["unknown_void_frames"], void)
        dc = loss(flat(result.mask_logits), flat(y), flat(clean), ignore_pixel_mask=flat(ignore),
                  sample_weights=(sw[:, None]*objects).flatten(), unknown_void_frames=void,
                  sync_ddp_denoms=False)
        assert dc > 0
        assert torch.equal(result.hard_loss, baseline.hard_loss + .15*dc)
        assert torch.equal(result.loss, baseline.loss + .15*dc)
        torch.testing.assert_close(result.loss, result.hard_loss + g.g59.WRITER_WEIGHT*result.writer_aux_loss
                                   + result.kd_loss)
        if hard:
            assert result.writer_aux_loss == result.kd_loss == 0
        grad, = torch.autograd.grad(dc, result.mask_logits)
        assert grad.any() and not grad[unknown | vanished].any() and not grad[1, :, -1].any()
        with pytest.raises(ValueError, match="distractor_mask"):
            b(x, p, distractor_mask=d.repeat(1, 1, 3, 1, 1), **options)


@pytest.mark.parametrize("present", [False, True])
def test_distractor_ddp_denominator_and_no_scalar_reads(present):
    z = torch.rand(2, 16, 2, 8, 8, requires_grad=True)
    y = torch.zeros_like(z, dtype=torch.bool)
    d = torch.ones_like(y[:, :, :1]) if present else None
    objects = torch.tensor([[True, False], [True, True]])
    frames = torch.ones(2, 16, dtype=torch.bool)
    group = object()
    with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "get_world_size", return_value=2), \
            patch.object(dist, "all_reduce") as reduce, _ScalarReads() as trace:
        dc = g._distractor_compete(z, y, d, frames, frames, y, objects, None, None, None, group)
        dc.backward()
    assert trace.reads == 0
    reduce.assert_called_once()
    assert reduce.call_args.kwargs["group"] is group and reduce.call_args.args[0] == 45
    assert z.grad is not None and bool(z.grad.any()) == present and bool(dc > 0) == present


@pytest.mark.parametrize("chunks", [3, 4])
def test_distractor_continuations_and_train_step(chunks, deterministic_rollout):
    from second_opt.vos import ws2_losses

    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
    x, y = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y))
    d = torch.zeros_like(y)
    d[:, ::16] = True
    unknown = torch.zeros(x.shape[:2], dtype=torch.bool)
    vanished = unknown.clone()
    unknown[:, 5::16] = vanished[:, 6::16] = True
    options = dict(target_masks=y, distractor_mask=d, unknown_void_frames=unknown, target_vanished=vanished,
                   hard_gt_only=chunks == 4)
    loss = ws2_losses.compute_distractor_compete_loss
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        with patch.object(ws2_losses, "compute_distractor_compete_loss") as skipped, torch.no_grad():
            baseline = b(x, p, **options)
            skipped.assert_not_called()
        b.distractor_compete_weight = .25
        with patch.object(ws2_losses, "compute_distractor_compete_loss", wraps=loss) as calls:
            out = b(x, p, **options)
        assert [c.args[0].size(1) for c in calls.call_args_list] == [16] + [17]*(chunks-1)
        # A prompt-free reference covers the entire continuation, including its first row.
        terms = []
        for i in range(chunks):
            sl = slice(16*i, 16*(i+1))
            terms.append(loss(out.mask_logits[:, sl], y[:, sl], (d & ~y)[:, sl], slice_prop=i == 0,
                              unknown_void_frames=(unknown | vanished)[:, sl], sync_ddp_denoms=False))
        assert terms[0] == 0 and all(term > 0 for term in terms[1:])
        dc = torch.stack(terms).mean()
        torch.testing.assert_close(out.hard_loss, baseline.hard_loss + .25*dc)
        grad, = torch.autograd.grad(dc, out.mask_logits, retain_graph=True)
        assert torch.equal(grad.flatten(2).any(-1).nonzero()[:, 1], torch.arange(16, 16*chunks, 16))
        out.mask_logits.retain_grad()
        out.loss.backward()
        grads = g._gradients(b)
        chunk_grads = []
        backward = g._backward

        def capture(bridge, result, scale):
            result.mask_logits.register_hook(chunk_grads.append)
            backward(bridge, result, scale)

        with patch.object(g, "_backward", capture):
            row = b.train_step(x, p, optimizer=b.make_optimizer(lr=0.), step_optimizer=False, **options)
        torch.testing.assert_close(row["loss"], out.loss)
        assert torch.equal(torch.cat(chunk_grads, 1), out.mask_logits.grad)
        # Shared parameters accumulate in different orders in the single
        # manual backward and the chronological chunk backwards.
        live = g._gradients(b)
        assert live.keys() == grads.keys()
        expected = torch.cat([v.flatten() for v in grads.values()]).double()
        actual = torch.cat([live[name].flatten() for name in grads]).double()
        torch.testing.assert_close(actual.norm(), expected.norm(), rtol=1e-3, atol=1e-5)
        assert torch.nn.functional.cosine_similarity(actual, expected, dim=0) > .999999


@pytest.mark.parametrize("chunks,steps", [(3, 4), (4, 3)])
def test_ddp_rollout_reducer_warmup(chunks, steps):
    assert g._ddp_warmup_steps(chunks) == steps
    assert (steps-1)*chunks < g._DDP_WARMUP <= steps*chunks
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as b:
        b._rollout_graph = True
        with patch.object(g, "DDP", type(b.student)), patch.object(b, "_rollout_step") as eager, \
                patch.object(b, "zero_grad"), patch.object(g.gc, "collect") as collect, \
                patch.object(torch.cuda, "empty_cache") as clear, patch.object(g, "_StaticRollout") as capture:
            for _ in range(steps):
                b._update_on_stream(None, (), None)
            assert eager.call_count == steps
            capture.assert_not_called()
            b._update_on_stream(None, (), None)
            b._update_on_stream(None, (), None)
            collect.assert_called_once()
            clear.assert_called_once()
            capture.assert_called_once()
            assert capture.return_value.step.call_count == 2
            b._current.training = None


def test_rollout_ddp_graph_stream_and_loggers(monkeypatch):
    monkeypatch.setattr(g, "_teacher_engines_eligible", lambda model, **kw: True)
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    _init_single_rank_cpu_group()
    try:
        default, side = object(), object()
        teacher = ProbeTeacher()
        teacher.config.d_model = 2048
        for static, backend, stream, enabled in (
            (True, "nccl", side, True), (True, "nccl", default, False),
            (False, "nccl", side, False), (True, "gloo", side, False),
        ):
            student = g.DDP(tiny(), static_graph=static)
            object.__setattr__(student.module.config, "d_model", 1024)
            with patch.object(g, "_sm103", return_value=True), patch.object(g, "dist", wraps=dist) as backend_api, \
                    patch.object(torch.cuda, "current_stream", return_value=stream), \
                    patch.object(torch.cuda, "default_stream", return_value=default):
                backend_api.get_backend.return_value = backend
                with g.install_g65_stage3_train_accel(teacher, student, rollout_chunks=3) as b:
                    assert b._rollout_graph is b.cuda_graph is enabled
                    assert b._train_stream is (side if enabled else None)
                    for wrapper in (b.student, b.writer_aux):
                        assert isinstance(wrapper.logger, g._GraphDDPLogger) is enabled
                assert not isinstance(student.logger, g._GraphDDPLogger)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("sm103", [False, True])
def test_rollout_512_cuda_stream_policy(count, sm103):
    x = torch.zeros(1).expand(1, 48, 3, 1, 512)
    p = torch.ones(1).expand(1, count, 1, 512)
    batch = g._TrainBatch(x, p, p[:, None].expand(1, 48, count, 1, 512))
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3) as b, \
            patch.object(raw, "qm_refiner", create=True), patch.object(torch.cuda, "Stream") as make, \
            patch.object(torch.cuda, "current_stream", return_value=None), \
            patch.object(b, "_window_targets", side_effect=StopIteration), \
            patch.object(torch.Tensor, "is_cuda", property(lambda t: t is x)), \
            patch.object(g._TrainBatch, "prepare", return_value=(x, p, None, torch.ones(1, 48, dtype=torch.bool))), \
            patch.object(g, "_sm103", return_value=sm103):
        assert not b._rollout_graph
        mixer = raw.blocks[0].mixer
        mixer.use_2d_rope = True
        mixer._rope_ref_hw = [32, 32]
        rope = ((id(mixer), True, getattr(mixer, "_fov_norm_rope", False), (32, 32)),)
        b._warm_rollout_grids.add((x.shape[-2:], x.dtype, x.device, None, None, rope))
        with pytest.raises(StopIteration):
            b._rollout(batch)
        assert make.call_count == len(b._object_streams) == (0 if sm103 else count)
        stream = g._Rollout(raw)
        stream.object_streams = b._object_streams
        assert stream._batch_objects(x, count) is sm103
        stream.close()


def test_rollout_gdn2_list_rope_tick():
    raw = tiny()
    raw = type(raw)(replace(raw.config, layer_pattern=tuple("AGAA")))
    mixer = raw.blocks[1].mixer
    mixer.set_fov_norm_rope(True, ref_hw=(64, 64))
    mixer._rope_ref_hw = [64, 64]
    x, prompt, _ = g.g62.procedural_batch(1, 64, 1, seed=91)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3), torch.no_grad():
        assert mixer.use_2d_rope and mixer._fov_norm_rope and mixer._rope_ref_hw == (64, 64)
        stream = g._Rollout(raw)
        try:
            mixer._rope_ref_hw = [64, 64]
            stream._tick(x[:, :1], prompt)
            assert stream.step_idx == 1 and mixer._rope_ref_hw == (64, 64)
            assert any(key[4] == (64, 64) for key in mixer._rope_tables)
        finally:
            stream.close()


def test_rollout_tick_zero_interrupt_invalidates_stream():
    stream = g._Rollout(tiny())
    x, p = torch.zeros(1, 3, 3, 1, 1), torch.ones(1, 1, 1, 1)

    def interrupt(*args, **kwargs):
        stream._kv_chunks[0] = object()
        raise KeyboardInterrupt

    with patch.object(stream, "_transition", interrupt), pytest.raises(KeyboardInterrupt):
        stream(x, p)
    assert stream.step_idx == 0 and stream._failed and not stream._kv_chunks
    with pytest.raises(RuntimeError, match="invalidated"):
        stream(x, p)
    stream.close()


def test_rollout_chunk_tick_reset_on_error():
    stream = g._Rollout(tiny())
    x = torch.zeros(1, 3, 3, 1, 1)

    def fail(*args, **kwargs):
        assert (stream._chunk_len, stream._chunk_tick) == (3, 0)
        stream._kv_chunks[0] = object()
        raise ValueError("test chunk failure")

    with patch.object(stream, "_tick", fail), pytest.raises(ValueError, match="test chunk failure"):
        stream(x, torch.ones(1, 1, 1, 1))
    assert stream._chunk_len is stream._chunk_tick is None and not stream._kv_chunks
    assert not stream._failed
    with patch.object(stream, "_run_chunk", return_value="retried"):
        assert stream(x, torch.ones(1, 1, 1, 1)) == "retried"
    stream.close()


@pytest.mark.parametrize("children", [False, True])
def test_rollout_mid_chunk_failure_invalidates_stream(children):
    stream = g._Rollout(tiny())
    x, p = torch.zeros(1, 3, 3, 1, 1), torch.ones(1, 1, 1, 1)
    engines = stream._objects(2) if children else [stream]

    def fail(frame, prompt, **kwargs):
        if engines[0].step_idx == 2:
            raise KeyboardInterrupt
        engines[0]._kv_chunks[0] = object()
        engines[0].step_idx += 1

    with patch.object(stream, "_tick", fail), pytest.raises(KeyboardInterrupt):
        stream(x, p)
    for engine in (stream, *engines):
        assert engine._failed and not engine._kv_chunks
        with pytest.raises(RuntimeError, match="invalidated"):
            engine(x, p)
        with pytest.raises(RuntimeError, match="invalidated"):
            engine._tick(x[:, :1], p)
    stream.close()


@pytest.mark.parametrize("size,count,streams", [(512, 1, 0), (512, 4, 4), (512, 8, 0), (1024, 2, 0)])
def test_rollout_object_stream_sizing(size, count, streams):
    x = torch.zeros(1).expand(count, 48, 3, 1, size)
    p = torch.ones(1).expand(count, 1, 1, size)
    batch = g._TrainBatch(x, p, p[:, None].expand(count, 48, 1, 1, size))
    raw = tiny()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3) as b, \
            patch.object(raw, "qm_refiner", create=True), patch.object(torch.cuda, "Stream") as make, \
            patch.object(b, "_window_targets", side_effect=StopIteration):
        with pytest.raises(StopIteration):
            b._rollout(batch)
        assert not b._warm_rollout_grids and not make.called
        b._warm_rollout_grids.add((x.shape[-2:], x.dtype, x.device, None, None, ()))
        with pytest.raises(StopIteration):
            b._rollout(batch)
        assert not make.called  # CPU is serial even with a matching warm grid.
        with patch.object(torch.Tensor, "is_cuda", property(lambda t: t.ndim == 5)), \
                patch.object(torch.cuda, "current_stream", return_value=None), pytest.raises(StopIteration):
            b._rollout(batch)
        assert make.call_count == len(b._object_streams) == streams


@pytest.mark.parametrize("chunks", [3, 4])
@pytest.mark.parametrize("window", [16, 24])
@torch.no_grad()
def test_rollout_cached_rgb_windows_and_override(chunks, window):
    class Teacher(ProbeTeacher):
        def encode_rgb_stem_2d(self, frames):
            return dict(f2_rgb=frames[:, :, :1], f4_rgb=frames[:, :, 1:2], x_rgb=frames[:, :, 2:])

        def forward(self, x, prompt, *, query_only_last_n, cached_rgb_stem=None):
            assert query_only_last_n == 1
            rgb = cached_rgb_stem
            if rgb is None:
                assert x.stride(0) != 0
                rgb = self.encode_rgb_stem_2d(x)
            else:
                assert torch.equal(rgb["f2_rgb"], x[:, -1:, :1])
                assert torch.equal(rgb["f4_rgb"], x[:, :, 1:2])
                assert torch.equal(rgb["x_rgb"], x[:, :, 2:])
            mask = rgb["f2_rgb"][:, -1:] + rgb["f4_rgb"].mean(1, keepdim=True) + prompt[:, None]
            return dict(mask_logits=mask, occ_logits=mask.amax((-2, -1)))

    teacher = Teacher()
    _, p, y = g.g62.procedural_batch(1, 64, 2, seed=7)
    x = torch.randn(1, chunks*16, 3, 64, 64)
    y = y.repeat(1, chunks, 1, 1, 1)
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks, teacher_window=window) as b:
        objects = torch.ones(1, 2, dtype=torch.bool)
        reference = [row for i in range(chunks) for row in b._window_targets(x, p, objects, i*16)]
        with patch.object(b, "_cached_rollout_targets", side_effect=AssertionError), \
                patch.object(teacher, "encode_rgb_stem_2d", wraps=teacher.encode_rgb_stem_2d) as stem:
            exact = b(x, p, target_masks=y)
            assert [c.args[0].size(1) for c in stem.call_args_list] == [16] + [window]*((chunks-1)*2)
            for key, values in zip(g._LOGITS, zip(*reference, strict=True), strict=True):
                assert torch.equal(getattr(exact, key), torch.stack(values, 1))
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks, teacher_window=window,
                                         teacher_mode="fp8_fast") as b, \
            patch.object(b, "_rollout_fp8", return_value=True), patch.object(g.g63a, "_engines"):
        with patch.object(teacher, "encode_rgb_stem_2d", wraps=teacher.encode_rgb_stem_2d) as stem, \
                patch.object(teacher, "forward", wraps=teacher.forward) as calls:
            out = b(x, p, target_masks=y)
            assert len(stem.call_args_list) == chunks
            assert len(calls.call_args_list) == 2*chunks
            assert all(call.args[0].stride(0) == 0 for call in calls.call_args_list)
            calls.reset_mock()
            frames = torch.cat((x, -x))
            cache = Teacher.encode_rgb_stem_2d(teacher, frames)
            cache["f2_rgb"] = cache["f2_rgb"][:, 7::8]
            b._window_targets(frames, p.repeat(2, 1, 1, 1), objects.repeat(2, 1), 16, rgb_cache=cache)
            assert all(call.args[0].stride(0) != 0 for call in calls.call_args_list)
            assert torch.equal(torch.cat([c.args[0] for c in stem.call_args_list], 1), x)
            for key, values in zip(g._LOGITS, zip(*reference, strict=True), strict=True):
                assert torch.equal(getattr(out, key), torch.stack(values, 1))
            with patch.object(b, "_window_targets", side_effect=lambda x, p, o, i: reference[i//8:i//8+2]) as hook:
                b(x, p, target_masks=y)
                assert hook.call_count == chunks
            b(x, p, target_masks=y, hard_gt_only=True)
            assert stem.call_count == chunks


def test_rollout_fp8_engines_cover_cached_stem_and_windows(monkeypatch):
    monkeypatch.setattr(g, "_teacher_engines_eligible", lambda model, **kw: True)
    from contextlib import contextmanager
    teacher = ProbeTeacher()
    teacher.config.d_model = 2048
    pins = []
    events = []

    @contextmanager
    def engines(model, size, mode, pinned, counts):
        assert model is teacher and size == 512 and mode == g.g63a._MODES["fp8_fast"]
        assert pinned is pins
        events.append("enter")
        yield
        events.append("exit")

    x = torch.zeros(1).expand(1, 48, 3, 512, 512)
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=3, teacher_mode="fp8_fast") as b, \
            patch.object(g, "_sm103", return_value=True), patch.object(torch, "is_autocast_enabled", return_value=True), \
            patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16), \
            patch.object(g.g63a, "_engines", engines), patch.object(teacher, "encode_rgb_stem_2d", create=True,
                side_effect=lambda chunk: events.append("stem") or {"f2_rgb": chunk[..., :1, :1]}), \
            patch.object(b, "_window_targets", side_effect=lambda *args, **kw: events.append("window")):
        b._cached_rollout_targets(x, None, None, pins)
    assert events == ["enter"] + ["stem"]*3 + ["window"]*3 + ["exit"]


def test_walnut_numeric_masks_and_void_loss_and_gradients():
    from second_opt.vos.ws2_losses import compute_distractor_compete_loss

    truth = torch.zeros(1, 16, 1, 8, 8, dtype=torch.bool)
    objects = torch.ones(1, 1, dtype=torch.bool)
    frames = torch.ones(1, 16, dtype=torch.bool)
    for dtype, value, positive in ((torch.int64, -1, False), (torch.int16, 1, True),
                                   (torch.float32, math.nan, False), (torch.float32, math.inf, False),
                                   (torch.float32, .5, False), (torch.float32, 1., True),
                                   (torch.float64, .50000001, False), (torch.float64, 1e100, False)):
        d = torch.full_like(truth, value, dtype=dtype)
        clean = g._distractor_mask(d, truth)
        assert torch.equal(clean, torch.full_like(truth, positive))
        z = torch.zeros_like(truth, dtype=torch.float32, requires_grad=True)
        loss = g._distractor_compete(z, truth, clean, frames, frames, truth, objects, None, None, None, None)
        ref = compute_distractor_compete_loss(z, truth, d, slice_prop=True, sync_ddp_denoms=False)
        assert torch.equal(loss, ref) and bool(loss) == positive
        assert bool(torch.autograd.grad(loss, z)[0].any()) == positive

    for dtype, value, veto in ((torch.float32, .25, False), (torch.float32, .50, False),
                               (torch.float32, .75, True), (torch.float32, math.nan, True),
                               (torch.float32, math.inf, True), (torch.float64, .50000001, False),
                               (torch.float64, -1e100, True)):
        flags = torch.full((1, 16), value, dtype=dtype)
        z = torch.zeros_like(truth, dtype=torch.float32, requires_grad=True)
        ref = compute_distractor_compete_loss(z, truth, ~truth, unknown_void_frames=flags,
                                              slice_prop=True, sync_ddp_denoms=False)
        for pair in ((flags, None), (None, flags)):
            loss = g._distractor_compete(z, truth, ~truth, frames, frames, truth, objects, None, *pair, None)
            assert torch.equal(loss, ref) and bool(loss) != veto
            assert bool(torch.autograd.grad(loss, z)[0].any()) != veto
    assert torch.equal(g._walnut_flags(torch.tensor([0, 1, 255], dtype=torch.uint8), void=True),
                       torch.tensor([False, True, True]))
    for dtype in (torch.int16, torch.int64):
        with pytest.raises(ValueError, match="dtype"):
            g._walnut_flags(torch.zeros((1, 16), dtype=dtype), void=True)
    for void in (True, False):
        with pytest.raises(ValueError, match="dtype"):
            g._walnut_flags(truth.to(torch.complex64), void=void)


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_rollout_normalizes_flags_before_supervision(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
    x, y = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y))
    unknown = torch.tensor([[.25, .5, .75, math.nan]]).repeat(1, 4*chunks)
    vanished = torch.tensor([[.50000001, .75, -1e100, 0.]], dtype=torch.float64).repeat(1, 4*chunks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny().eval(), rollout_chunks=chunks,
                                         distractor_compete_weight=.15) as b, torch.no_grad():
        def forward(a, v):
            return b(x, p, target_masks=y, distractor_mask=~y, unknown_void_frames=a, target_vanished=v)
        actual = forward(unknown, vanished)
        u_bool = torch.tensor([[False, False, True, True]]).repeat(1, 4*chunks)
        v_bool = torch.tensor([[False, True, True, False]]).repeat(1, 4*chunks)
        expected = forward(u_bool, v_bool)
        for left, right in zip(actual[:6], expected[:6], strict=True):
            assert torch.equal(left, right)
        with pytest.raises(ValueError, match="dtype"):
            forward(unknown, torch.zeros((1, 16*chunks), dtype=torch.int16))


def test_benchmark_distractors_exercise_asymmetric_nonzero_loss():
    from second_opt.vos.ws2_losses import compute_distractor_compete_loss

    _, _, truth = g.g62.procedural_batch(1, 64, 2, seed=43)
    for chunks in (1, 3, 4):
        y = truth.repeat(1, chunks, 1, 1, 1)
        a, b = (g._benchmark_distractors(y, rank) for rank in (0, 1))
        assert a.sum() > b.sum() > 0 and not ((a | b) & y).any()
        assert torch.equal(g._benchmark_distractors(y, 1), b)
        for d in (a, b):
            z = torch.zeros_like(d, dtype=torch.float32, requires_grad=True)
            loss = compute_distractor_compete_loss(z, y[:, :, :1], d, slice_prop=True, sync_ddp_denoms=False)
            assert loss > 0 and torch.autograd.grad(loss, z)[0].any()


def _churn_hyena_tables(hyena, device):
    for w in range(2, 68):
        hyena._w10_get_1d_dft_tables(w, w, 2*w, 0, device)
        hyena._w10_get_cufft_bwd_phase(8, 2*w, 0, 0, device)
    assert len(hyena._W10_DFT1D_TABLE_CACHE) == len(hyena._W10_PHASE_TABLE_CACHE) == 32
    gc.collect()


@pytest.mark.parametrize("legacy", [False, True])
def test_student_hyena_reentrant_backward_tables(monkeypatch, legacy):
    from second_opt.vos import hyena_nd as hyena

    if legacy:
        monkeypatch.delattr(g.g63a, "_hyena_table_hooks", raising=False)
    g._verify()
    dft, phase = {}, {}
    monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", dft)
    monkeypatch.setattr(hyena, "_W10_PHASE_TABLE_CACHE", phase)
    originals = {name: getattr(hyena, name) for name in g._HYENA_TABLE_CACHES}
    device = torch.device("cpu")
    owner = threading.get_ident()
    pair = g._GraphPlans()
    seen = []
    workers = []

    def forward_table():
        return hyena._w10_get_1d_dft_tables(8, 15, 16, 7, device)

    class Reentrant(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, depth, cold):
            ctx.depth, ctx.cold = depth, cold
            return x

        @staticmethod
        def backward(ctx, grad):
            assert not torch.autograd.is_multithreading_enabled()
            if ctx.depth:
                with torch.enable_grad():
                    Reentrant.apply(torch.ones((), requires_grad=True), ctx.depth-1, ctx.cold).backward()
            else:
                workers.append(threading.get_ident())
                tables = forward_table(), hyena._w10_get_cufft_bwd_phase(8, 16, 1, 6 if ctx.cold else 7, device)
                seen.extend(torch.utils._pytree.tree_leaves(tables))
            return grad, None, None

    def run(cold=False):
        with g._autograd_table_owner():
            assert not torch.autograd.is_multithreading_enabled()
            forward_table()
            # Exceed the engine's inline recursion limit to force a real CPU worker.
            Reentrant.apply(torch.ones((), requires_grad=True), 70, cold).backward()

    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        with g._record_hyena_tables(pair):
            run()
        assert torch.autograd.is_multithreading_enabled()
        assert not torch._C._is_key_in_tls(g._TABLE_OWNER)
        assert len(pair.hyena_tables) == 2
        tables = g._ensure_warm_hyena_tables(pair)
        pins = torch.utils._pytree.tree_leaves(tables)
        assert len(pins) == 14
        seen.clear()
        dft.clear()
        phase.clear()
        with g._capture_hyena_tables(tables):
            run()
        assert torch.autograd.is_multithreading_enabled()
        assert all(a is b for a, b in zip(seen, pins, strict=True))
        with pytest.raises(RuntimeError, match="missing warmed Hyena table"), g._capture_hyena_tables(tables):
            run(cold=True)
        assert torch.autograd.is_multithreading_enabled()
    assert not torch._C._is_key_in_tls(g._TABLE_OWNER)
    assert len(workers) == 3 and owner not in workers
    assert not dft and not phase
    assert all(getattr(hyena, name) is getter for name, getter in originals.items())


def test_student_hyena_table_cross_thread_teardown(monkeypatch):
    from second_opt.vos import hyena_nd as hyena

    cache = {}
    monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", cache)
    originals = {name: getattr(hyena, name) for name in g._HYENA_TABLE_CACHES}
    pair = g._GraphPlans()
    refs = []

    def state():
        return torch.autograd.is_multithreading_enabled(), torch._C._is_key_in_tls(g._TABLE_OWNER)

    def enter(stack, capture):
        context = (g._capture_hyena_tables(g._ensure_warm_hyena_tables(pair)) if capture
                   else g._record_hyena_tables(pair))
        stack.enter_context(context)
        table = hyena._w10_get_1d_dft_tables(8, 15, 16, 7, torch.device("cpu"))
        refs.extend(weakref.ref(t) for t in torch.utils._pytree.tree_leaves(table) if torch.is_tensor(t))

    with torch.autograd.grad_mode.set_multithreading_enabled(False), ThreadPoolExecutor(1) as pool:
        assert pool.submit(state).result() == (True, False)
        for capture in (False, True):
            with ExitStack() as stack:
                pool.submit(enter, stack, capture).result()
                cache.clear()
                if capture:
                    assert refs and all(ref() is not None for ref in refs)
            assert state() == (False, False)
            assert pool.submit(state).result() == (True, False)
            assert all(getattr(hyena, name) is getter for name, getter in originals.items())
            assert refs and all(ref() is None for ref in refs)
            refs.clear()


def test_student_hyena_warmup_ignores_other_threads(monkeypatch):
    from second_opt.vos import hyena_nd as hyena

    for name in ("_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE"):
        monkeypatch.setattr(hyena, name, {})
    pair = g._GraphPlans()
    device = torch.device("cpu")
    with ThreadPoolExecutor(1) as pool, g._record_hyena_tables(pair):
        hyena._w10_get_1d_dft_tables(8, 15, 16, 7, device)
        hyena._w10_get_cufft_bwd_phase(8, 16, 1, 7, device)
        pool.submit(_churn_hyena_tables, hyena, device).result()
    assert len(pair.hyena_tables) == len(g._ensure_warm_hyena_tables(pair)) == 2


@torch.no_grad()
def test_static_rollout_rebuilds_evicted_warm_hyena_tables(monkeypatch):
    from second_opt.vos import hyena_nd as hyena

    # PR-2K calls the backward-phase cache _W10_PHASE_TABLE_CACHE.
    dft, phase = {}, {}
    monkeypatch.setattr(hyena, "_W10_DFT1D_TABLE_CACHE", dft)
    monkeypatch.setattr(hyena, "_W10_PHASE_TABLE_CACHE", phase)
    device = torch.device("cpu")
    batch = _hard_batch(3)
    refs = []

    def warm(*args, **kwargs):
        hyena._w10_get_1d_dft_tables(8, 15, 16, 7, device)
        hyena._w10_get_cufft_bwd_phase(8, 16, 1, 7, device)
        return torch.zeros(5)

    @contextmanager
    def capture(*args, **kwargs):
        # Both entries must exist before CUDA recording starts.
        tables = dft[8, 15, 16, 7, "cpu", None], phase[8, 16, 1, 7, "cpu", None]
        refs.extend(weakref.ref(t) for t in torch.utils._pytree.tree_leaves(tables))
        del tables
        dft.clear()
        phase.clear()
        assert len(refs) == 14 and all(r() is not None for r in refs)
        yield

    def record(*args, **kwargs):
        tables = (hyena._w10_get_1d_dft_tables(8, 15, 16, 7, device=device),
                  hyena._w10_get_cufft_bwd_phase(8, 16, 1, 7, device))
        assert all(r() is t for r, t in zip(refs, torch.utils._pytree.tree_leaves(tables), strict=True))
        for getter in (hyena._w10_get_1d_dft_tables, hyena._w10_get_cufft_bwd_phase):
            with pytest.raises(RuntimeError, match="missing warmed Hyena table during capture"):
                getter(8, 16, 16, 0, device)
        assert not dft and not phase
        return torch.zeros(5)

    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as b, \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "synchronize"), \
            patch.object(torch.cuda, "CUDAGraph"), patch.object(g, "_capture_training_graph", capture), \
            patch.object(b, "_shared_pool"), patch.object(torch, "autocast"), \
            patch.object(b, "_rollout_step", warm), patch.object(b, "_rollout", record):
        b._rollout_graph = True
        b._select_graph("hyena-warm")
        warm()  # Exercise pre-existing hits on every warmup.
        for _ in range(g._SINGLE_WARMUP):
            b._update_on_stream(None, batch, None)
        assert len(b._current.hyena_tables) == 2
        _churn_hyena_tables(hyena, device)
        assert (8, 15, 16, 7, "cpu", None) not in dft
        assert (8, 16, 1, 7, "cpu", None) not in phase
        b._current.training = plan = g._StaticRollout(b, batch)
        assert all(any(r() is t for t in plan.pins) for r in refs)
        b._drop_graph()
        assert not plan.pins and all(r() is None for r in refs)


@torch.no_grad()
def test_static_rollout_pins_global_hyena_tables(monkeypatch):
    from second_opt.vos import hyena_nd as hyena

    for name in ("_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE"):
        monkeypatch.setattr(hyena, name, {})
    device = torch.device("cpu")
    refs = []

    def seed(w):
        dft = hyena._w10_get_1d_dft_tables(w, 2*w-1, 2*w, w-1, device)
        phase = hyena._w10_get_cufft_bwd_phase(8, 2*w, 1, w-1, device)
        refs.extend(weakref.ref(t) for t in (*dft.values(), *phase))

    def capture(*args, **kwargs):
        # Unrelated workers may evict or populate global tables during capture.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(_churn_hyena_tables, hyena, device).result()
            pool.submit(seed, 8).result()
        return torch.zeros(5)

    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 1, seed=23))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=4) as b, \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "synchronize"), \
            patch.object(torch.cuda, "CUDAGraph"), patch.object(g, "_capture_training_graph"), \
            patch.object(b, "_shared_pool"), patch.object(torch, "autocast"), patch.object(b, "_rollout", capture):
        seed(64)
        b._select_graph("hyena-tables")
        b._current.training = plan = g._StaticRollout(b, batch)
        _churn_hyena_tables(hyena, device)
        assert refs and all(r() is not None and any(r() is x for x in plan.pins) for r in refs)
        b._drop_graph()
        assert not plan.pins and all(r() is None for r in refs)


@torch.no_grad()
def test_static_rollout_pins_real_hyena_lru_and_rope_until_retirement():
    from second_opt.vos.hyena_nd import HyenaND3D

    teacher = ProbeTeacher()
    teacher.hyena = HyenaND3D(32, l_cache=(24, 8, 8), film_mode="none", backend="pytorch",
                             spatial_temporal_mode="2d_plus_1d_bidir")
    teacher.attn = tiny().blocks[0].mixer
    filters = teacher.hyena._eval_filter_cache
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 1, seed=23))

    def populate(hw):
        for n in (8, 16, 24):
            teacher.hyena(torch.randn(1, n, hw, hw, 32))

    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=3, teacher_window=24) as b, \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "synchronize"):
        b._rollout_graph = True
        populate(3)
        assert len(filters) == 3
        device = torch.device("cpu")
        teacher.attn._get_rope((8, 3, 3), device)
        teacher.attn._get_asym_kv_rope((8, 3, 3), device)
        ropes = (teacher.attn._rope_tables, teacher.attn._asym_rope_tables)
        refs = [weakref.ref(x) for x in torch.utils._pytree.tree_leaves((filters, ropes)) if torch.is_tensor(x)]
        assert len(refs) == 10
        first = next(iter(filters))
        key = b._training_signature(batch)
        b._select_graph(key)
        with patch.object(torch.cuda, "CUDAGraph"), patch.object(g, "_capture_training_graph"), \
                patch.object(b, "_shared_pool"), patch.object(torch, "autocast"), \
                patch.object(b, "_rollout", return_value=torch.zeros(5)):
            b._current.training = g._StaticRollout(b, batch)
        assert all(any(r() is x for x in b._training_plan.pins) for r in refs)
        populate(4)
        extended = b._training_signature(batch)
        assert b._lookup_graph(extended) is b._current and len(filters) == 6
        populate(5)
        evicted = b._training_signature(batch)
        assert len(filters) == 8 and first not in filters and evicted != extended
        assert b._lookup_graph(evicted) is None
        for cache in ropes:
            k = next(iter(cache))
            cache[k] = tuple(x.clone() for x in cache[k])
        replaced = b._training_signature(batch)
        assert replaced != evicted
        ropes[0][next(iter(ropes[0]))][0].add_(1.)
        assert b._training_signature(batch) != replaced
        gc.collect()
        assert all(r() is not None for r in refs)
        assert b._stale_rollouts(b._training_signature(batch))
        b._drop_graph()
        assert not b._training_plans and b._training_plan is None
        assert all(r() is None for r in refs[:2] + refs[-4:])


def test_rollout_peer_cache_eviction_retires_local_plan():
    batch = g._TrainBatch(*g.g62.procedural_batch(1, 64, 1, seed=23))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=3) as b, \
            patch.object(torch.cuda, "current_stream"), patch.object(torch.cuda, "synchronize"):
        b._rollout_graph = True
        key = b._training_signature(batch)
        b._select_graph(key)
        b._current.training = object()
        b.student.require_backward_grad_sync = True
        def peer(packet, **kwargs):
            packet[1] = packet[4]  # Peer already lost its replay key.
            packet[2] = 1

        with patch.object(dist, "all_reduce", side_effect=peer) as vote:
            b._vote_layout(batch.frames.device, False, key)
            vote.assert_called_once()
        assert b._training_plan is None and not b._training_plans


@torch.no_grad()
def test_rollout_cold_owner_before_object_streams_and_after_reset():
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=23)
    batch = g._TrainBatch(x.repeat(1, 3, 1, 1, 1), p, y.repeat(1, 3, 1, 1, 1), hard_gt_only=True)
    raw = tiny()
    raw._spatial_rope_cache = {}
    raw.rope_mixer = torch.nn.Identity()
    raw.rope_mixer.use_2d_rope = False
    seen = []

    def student(stream, frames, prompt, **kwargs):
        seen.append(len(stream.object_streams))
        if not raw._spatial_rope_cache:
            assert not stream.object_streams
            raw._spatial_rope_cache["grid"] = torch.ones(1)
        if raw.rope_mixer.use_2d_rope and "rope_2d" not in raw._spatial_rope_cache:
            assert not stream.object_streams
            raw._spatial_rope_cache["rope_2d"] = torch.ones(2)
        return dict(mask_logits=y, occ_logits=y[..., 0, 0], features=y[:, :, :1])

    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=3) as b, \
            patch.object(raw, "qm_refiner", create=True), patch.object(torch.cuda, "Stream"), \
            patch.object(torch.cuda, "use_mem_pool") as use_pool, patch.object(g._Rollout, "__call__", student), \
            patch.object(b, "_chunk_loss"), patch.object(g, "_loss_metrics", return_value=torch.zeros(5)), \
            patch.object(g, "_backward"), patch.object(torch.cuda, "current_stream", return_value=None), \
            patch.object(torch.Tensor, "is_cuda", property(lambda t: t.ndim == 5)):
        b._rollout(batch, 1., pool=object())
        assert not use_pool.called
        b._rollout(batch, 1., pool=object())
        assert use_pool.call_count == 1
        b._rollout(batch, 1., pins=[])
        raw.rope_mixer.use_2d_rope = True
        b._rollout(batch, 1., pool=object())
        assert use_pool.call_count == 1
        b._rollout(batch, 1., pins=[])
        raw._spatial_rope_cache.clear()
        b._rollout(batch, 1.)
        b._rollout(batch, 1., pins=[])
        assert seen == [0]*3 + [2]*3 + [2]*3 + [0]*3 + [2]*3 + [0]*3 + [2]*3
        for field, value in (("_fov_norm_rope", True), ("_rope_ref_hw", (32, 32)),
                             ("_rope_ref_hw", (64, 64)), ("_fov_norm_rope", False)):
            setattr(raw.rope_mixer, field, value)
            b._rollout(batch, 1.)
            b._rollout(batch, 1., pins=[])
            assert seen[-6:] == [0]*3 + [2]*3
    assert not b._warm_rollout_grids


@pytest.mark.parametrize("fail", [False, True])
def test_rollout_teacher_diagnostics_restored_on_exit(fail):
    teacher = ProbeTeacher()
    teacher.mid_corr_block = torch.nn.Identity()
    old = teacher._last_mid_tap = torch.ones(1)
    old_mid = teacher.mid_corr_block._last_mid_tap = torch.ones(4)
    teacher.mid_corr_block._last_mid_delta_x = None
    refs = []
    forward = teacher.forward

    def diagnostic(*args, **kwargs):
        teacher._last_mid_delta_x = teacher.mid_corr_block._last_mid_delta_x = torch.ones(2)
        teacher._last_mid_tap = torch.ones(3)
        teacher.mid_corr_block._last_mid_tap = torch.ones(5)
        refs.extend(map(weakref.ref, (teacher._last_mid_tap, teacher._last_mid_delta_x,
                                      teacher.mid_corr_block._last_mid_tap)))
        if fail:
            raise RuntimeError("interrupted window")
        return forward(*args, **kwargs)

    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=23)
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=3) as b, \
            patch.object(teacher, "forward", diagnostic):
        with pytest.raises(RuntimeError, match="interrupted window") if fail else g.nullcontext():
            b._window_targets(x.repeat(1, 3, 1, 1, 1), p, None, 16)
        gc.collect()
        assert refs and all(r() is None for r in refs)
        assert teacher._last_mid_tap is old and not hasattr(teacher, "_last_mid_delta_x")
        assert teacher.mid_corr_block._last_mid_tap is old_mid
        assert teacher.mid_corr_block._last_mid_delta_x is None
    assert teacher._last_mid_tap is old and teacher.mid_corr_block._last_mid_tap is old_mid and all(r() is None for r in refs)


class _RolloutTeacher(ProbeTeacher):
    def __init__(self):
        super().__init__()
        self.config.d_model = 2048

    def encode_rgb_stem_2d(self, x):
        return {"f2_rgb": x[:, :, :1, :1, :1]}

    def forward(self, x, prompt, *, query_only_last_n, cached_rgb_stem=None):
        mask = x[:, -1:, :1] + prompt[:, None]
        return dict(mask_logits=mask, occ_logits=mask.amax((-2, -1)))


@torch.no_grad()
def test_rollout_manual_fp16_autocast_uses_native_windows():
    dtype = torch.get_autocast_dtype
    x48 = torch.randn(1, 48, 3, 512, 512)
    p = torch.zeros(1, 1, 512, 512)
    p[:, :, 32:96, 32:96] = 1.
    y48 = p[:, None].bool().expand(1, 48, 1, 512, 512)
    with g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), cuda_graph=False, compile_student=False,
                                         rollout_chunks=3, teacher_mode="fp8_fast") as bridge, \
            patch.object(g, "_sm103", return_value=True), \
            patch.object(torch, "is_autocast_enabled", side_effect=lambda dev="cuda": dev == "cuda"), \
            patch.object(torch, "get_autocast_dtype", side_effect=lambda dev: torch.float16 if dev == "cuda" else dtype(dev)), \
            patch.object(g.g63a, "_engines", side_effect=RuntimeError("unexpected Soup7 SDPA signature")), \
            patch.object(bridge, "_cached_rollout_targets", side_effect=AssertionError):
        bridge(x48, p, target_masks=y48)
        assert bridge.stats["stem_calls"] == 5 and bridge.stats["prefix_calls"] == 6


def test_rollout_sdpa_constants_outside_pool_across_plans(monkeypatch):
    from contextlib import contextmanager
    probe = g.g63a._providers().cudnn_fp8_sdpa_probe
    monkeypatch.setattr(probe, "_CONST_SCALARS_CACHE", {})
    original = probe._get_const_scalars
    calls, inside = [], []

    def scalars(device):
        assert not inside
        t = original(device)
        calls.append(t.data_ptr())
        return t

    @contextmanager
    def pool(token):
        inside.append(token)
        try:
            yield
        finally:
            inside.pop()

    x, p, y = g.g62.procedural_batch(1, 64, 1, seed=23)
    batch = g._TrainBatch(x.repeat(1, 3, 1, 1, 1), p, y.repeat(1, 3, 1, 1, 1))

    def cached(*args):
        assert inside and probe._CONST_SCALARS_CACHE[-1].data_ptr() == calls[-1]
        raise StopIteration

    with g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), rollout_chunks=3,
                                         teacher_mode="fp8_fast") as b, \
            patch.object(probe, "_get_const_scalars", scalars), patch.object(torch.cuda, "use_mem_pool", pool), \
            patch.object(b, "_rollout_fp8", return_value=True), patch.object(b, "_cached_rollout_targets", cached):
        for plan in (512, 1024, 512, 1024):
            b._select_graph(plan)
            with pytest.raises(StopIteration):
                b._rollout(batch, pool=object())
            assert not inside
            scales = probe._CONST_SCALARS_CACHE[-1]
            assert scales.data_ptr() == calls[0]
            assert torch.equal(scales, torch.tensor([1/448, 448., 1.]))
        assert len(b._training_plans) == 2 and len(calls) == 4
        dft = []
        g29 = g.g63a._providers().g29
        def prewarm_dft(device, n_fft):
            assert not inside and n_fft == 128
            dft.append((device, n_fft))
            return {}
        x1024 = torch.zeros(1).expand(1, 48, 3, 1024, 1024)
        p1024 = torch.ones(1).expand(1, 1, 1024, 1024)
        b1024 = g._TrainBatch(x1024, p1024, p1024[:, None].expand(1, 48, 1, 1024, 1024))
        with patch.object(g29, "get_dft_mats", prewarm_dft):
            with pytest.raises(StopIteration):
                b._rollout(b1024, pool=object())
        assert dft == [(x1024.device, 128)]


def test_rollout_eager_fp8_no_g29_spectra_and_interrupted_capture_drains(monkeypatch):
    monkeypatch.setattr(g, "_teacher_engines_eligible", lambda model, **kw: True)
    from contextlib import contextmanager
    from types import SimpleNamespace

    g29 = g.g63a._providers().g29
    with g29._LOCK:
        g29._drain_dead_eval_kf_locked()
    base_side = len(g29._EVAL_KF_TC_SIDE)
    stages = []

    @contextmanager
    def engines(model, size, mode, pins, stats):
        assert size == 1024
        stages.append(mode)
        if "fft" in mode:
            for length in (8, 16, 24):
                g29._register_eval_kf_side(torch.zeros(length), torch.ones(2), torch.ones(1), 128)
            raise RuntimeError("interrupted capture")
        yield

    x48 = torch.zeros(1).expand(1, 48, 3, 1024, 1024)
    p = torch.ones(1, 1, 1024, 1024)
    obj = torch.ones(1, 1, dtype=torch.bool)
    for capture in (False, True):
        with g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), cuda_graph=False, compile_student=False,
                rollout_chunks=3, teacher_window=24, teacher_mode="fp8_fast") as b, \
                patch.object(g, "_sm103", return_value=True), \
                patch.object(torch, "is_autocast_enabled", side_effect=lambda dev="cuda": dev == "cuda"), \
                patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16), \
                patch.object(g.g63a, "_engines", engines):
            b._cached_rollout_targets(x48, p, obj, pins=None)
            assert stages[-1] == g.g63a._MODES["fp8_fast"] - {"fft"}
            assert b.stats["g29_fft"] == 0 and not g29._DEAD_EVAL_KF_IDS
            if capture:
                with pytest.raises(RuntimeError, match="interrupted capture"):
                    b._cached_rollout_targets(x48, p, obj, pins=[])
                assert b._used_g29_rollout and g29._DEAD_EVAL_KF_IDS
        gc.collect()
        leaked_in_EVAL_KF_TC_SIDE = len(g29._EVAL_KF_TC_SIDE) - base_side
        dead_ids = len(g29._DEAD_EVAL_KF_IDS)
        assert leaked_in_EVAL_KF_TC_SIDE == dead_ids == 0

    # Simulate _StaticRollout failure propagating outside the bridge context
    # while traceback frames still hold constructor locals and filter dicts.
    @contextmanager
    def retain_filters(model, size, mode, pins, stats):
        if "fft" in mode:
            filters = {}
            for length in (8, 16, 24):
                kf_t = torch.zeros(length)
                filters[length] = kf_t
                g29._register_eval_kf_side(kf_t, torch.ones(2), torch.ones(1), 128)
            pins.append(filters)
        yield

    @contextmanager
    def fake_capture(*args, **kwargs):
        yield

    batch = g._TrainBatch(x48, p, p[:, None].expand(1, 48, 1, 1024, 1024))
    try:
        with g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), cuda_graph=False, compile_student=False,
                rollout_chunks=3, teacher_window=24, teacher_mode="fp8_fast") as b, \
                patch.object(g, "_sm103", return_value=True), \
                patch.object(torch, "is_autocast_enabled", side_effect=lambda dev="cuda": dev == "cuda"), \
                patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16), \
                patch.object(g.g63a, "_engines", retain_filters), \
                patch.object(g, "_capture_training_graph", fake_capture), \
                patch.object(g, "_CaptureDispatch", g.nullcontext), \
                patch.object(torch.cuda, "CUDAGraph", return_value=object()), \
                patch.object(torch.cuda, "current_stream", return_value=object()), \
                patch.object(torch, "autocast", lambda *a, **k: g.nullcontext()), \
                patch.object(b, "_shared_pool", return_value=SimpleNamespace(id=1)), \
                patch.object(g._Rollout, "__call__", side_effect=RuntimeError("injected student capture fail")):
            g._StaticRollout(b, batch)
        raise AssertionError("expected capture exception")
    except RuntimeError as exc:
        assert "injected student capture fail" in str(exc)
        assert len(g29._EVAL_KF_TC_SIDE) - base_side == 0
        assert len(g29._DEAD_EVAL_KF_IDS) == 0
    gc.collect()
    assert len(g29._EVAL_KF_TC_SIDE) - base_side == 0
    assert len(g29._DEAD_EVAL_KF_IDS) == 0

    # Unrelated live G29 registration must survive capture-owned teardown.
    unrelated = torch.zeros(4)
    g29._register_eval_kf_side(unrelated, torch.ones(2), torch.ones(1), 128)
    try:
        # Failure A: exception inside teacher FFT op while traceback frame holds bundle/kf_t.
        @contextmanager
        def fail_inside_fft(model, size, mode, pins, stats):
            if "fft" in mode:
                filters = {}
                for length in (8, 16, 24):
                    kf_t = torch.zeros(length)
                    filters[length] = (kf_t, torch.ones(1), 128, 1, 1)
                    g29._register_eval_kf_side(kf_t, torch.ones(2), torch.ones(1), 128)
                pins.append(filters)
                bundle = filters[8]
                try:
                    yield
                    raise RuntimeError(f"fft op failed with {bundle[0].numel()}")
                finally:
                    pass
            else:
                yield

        try:
            with g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), cuda_graph=False, compile_student=False,
                    rollout_chunks=3, teacher_window=24, teacher_mode="fp8_fast") as b, \
                    patch.object(g, "_sm103", return_value=True), \
                    patch.object(torch, "is_autocast_enabled", side_effect=lambda dev="cuda": dev == "cuda"), \
                    patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16), \
                    patch.object(g.g63a, "_engines", fail_inside_fft), \
                    patch.object(g, "_capture_training_graph", fake_capture), \
                    patch.object(g, "_CaptureDispatch", g.nullcontext), \
                    patch.object(torch.cuda, "CUDAGraph", return_value=object()), \
                    patch.object(torch.cuda, "current_stream", return_value=object()), \
                    patch.object(torch, "autocast", lambda *a, **k: g.nullcontext()), \
                    patch.object(b, "_shared_pool", return_value=SimpleNamespace(id=1)):
                g._StaticRollout(b, batch)
            raise AssertionError("expected fft capture exception")
        except RuntimeError as exc:
            assert "fft op failed" in str(exc)
            assert len(g29._EVAL_KF_TC_SIDE) - base_side == 1
            assert len(g29._DEAD_EVAL_KF_IDS) == 0
        gc.collect()
        assert len(g29._EVAL_KF_TC_SIDE) - base_side == 1 and len(g29._DEAD_EVAL_KF_IDS) == 0

        # Failure B: EMA callback exception after replay while _StaticRollout.step retains self.
        class _BadEMA:
            def __call__(self, *args, **kwargs):
                raise RuntimeError("ema boom after replay")

        fake_out = dict(mask_logits=torch.zeros(1, 16, 1, 1, 1),
                        occ_logits=torch.zeros(1, 16, 1),
                        features=torch.zeros(1, 16, 1, 1, 1))
        try:
            with patch.object(torch.cuda, "synchronize"), \
                    g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), cuda_graph=False, compile_student=False,
                    rollout_chunks=3, teacher_window=24, teacher_mode="fp8_fast", ema_callback=_BadEMA()) as b, \
                    patch.object(g, "_sm103", return_value=True), \
                    patch.object(torch, "is_autocast_enabled", side_effect=lambda dev="cuda": dev == "cuda"), \
                    patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16), \
                    patch.object(g.g63a, "_engines", retain_filters), \
                    patch.object(g, "_capture_training_graph", fake_capture), \
                    patch.object(g, "_CaptureDispatch", g.nullcontext), \
                    patch.object(torch.cuda, "CUDAGraph", return_value=SimpleNamespace(replay=lambda: None)), \
                    patch.object(torch.cuda, "current_stream", return_value=object()), \
                    patch.object(torch, "autocast", lambda *a, **k: g.nullcontext()), \
                    patch.object(b, "_shared_pool", return_value=SimpleNamespace(id=1)), \
                    patch.object(g._Rollout, "__call__", return_value=fake_out), \
                    patch.object(b, "_chunk_loss"), \
                    patch.object(g, "_loss_metrics", return_value=torch.zeros(5)), \
                    patch.object(g, "_backward"):
                plan = g._StaticRollout(b, batch)
                b._select_graph("ema-fail-plan")
                b._current.training = plan
                opt = torch.optim.SGD(b.trainable_parameters(), lr=1e-4)
                plan.step(b, opt, batch)
            raise AssertionError("expected ema callback exception")
        except RuntimeError as exc:
            assert "ema boom" in str(exc)
            assert len(g29._EVAL_KF_TC_SIDE) - base_side == 1
            assert len(g29._DEAD_EVAL_KF_IDS) == 0
        gc.collect()
        assert len(g29._EVAL_KF_TC_SIDE) - base_side == 1 and len(g29._DEAD_EVAL_KF_IDS) == 0
        assert id(unrelated) in g29._EVAL_KF_TC_SIDE
    finally:
        del unrelated
        gc.collect()
        with g29._LOCK:
            g29._drain_dead_eval_kf_locked()
    assert len(g29._EVAL_KF_TC_SIDE) - base_side == 0 and len(g29._DEAD_EVAL_KF_IDS) == 0


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_direct_g65_inactive_object_padding_preserves_writer_and_total_loss(chunks):
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=41)
    x, y = (v.repeat(1, chunks, 1, 1, 1) for v in (x, y))
    p = p.clone()
    p[:, 1].zero_()
    objects = torch.tensor([[True, False]])
    distractor = torch.zeros((1, 16*chunks, 1, 64, 64), dtype=torch.bool)
    distractor[:, :, :, :, :32] = True
    y0 = y[:, :, :1].float()
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny().eval(), rollout_chunks=chunks,
                                         distractor_compete_weight=.15) as b, torch.no_grad():
        ref = b(x, p, target_masks=torch.cat((y0, torch.zeros_like(y0)), 2),
                valid_objects=objects, distractor_mask=distractor)
        for bad_val in (-1., 1., math.nan):
            out = b(x, p, target_masks=torch.cat((y0, torch.full_like(y0, bad_val)), 2),
                    valid_objects=objects, distractor_mask=distractor)
            assert torch.equal(out.writer_aux_loss, ref.writer_aux_loss)
            assert torch.equal(out.hard_loss, ref.hard_loss)
            assert torch.equal(out.loss, ref.loss)


@pytest.fixture(scope="module")
def muon():
    with pytest.MonkeyPatch.context() as imports:
        imports.syspath_prepend(str(Path(__file__).resolve().parents[3] / "hyena_attn_128m"))
        from src.optim import muon
    return muon


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _GPU, reason="CUDA required"))])
def muon_device(request):
    return torch.device(request.param)


@contextmanager
def _no_cuda_sync(device):
    if device.type == "cpu":
        yield
        return
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@pytest.mark.parametrize("precond", ["none", "aol", "specnorm"])
@pytest.mark.parametrize("shape", [(64, 16), (3, 16, 64)])
def test_muon_polar_factor(muon, muon_device, precond, shape):
    x = torch.randn(shape)
    left, _, right = torch.linalg.svd(x.double(), full_matrices=False)
    ref = left @ right
    x = x.to(muon_device)
    actual = muon.zeropower_via_newtonschulz5(x, ns_precond=precond)
    assert actual.dtype == torch.bfloat16 and actual.shape == x.shape
    assert (actual.cpu().double() - ref).norm() / ref.norm() < .25
    zero = muon.zeropower_via_newtonschulz5(torch.zeros_like(x), ns_precond=precond)
    assert zero.count_nonzero() == 0


def _optimizer_bits(opt):
    # Compare bytes so signed zeros and subnormals are observable.
    def bits(t):
        return t.detach().reshape(-1).contiguous().view(torch.uint8).clone()

    return {(i, name): bits(t)
            for i, p in enumerate(p for group in opt.param_groups for p in group["params"])
            for name, t in (("weight", p), *opt.state.get(p, {}).items())}


def _assert_optimizer_bits(opt, expected):
    actual = _optimizer_bits(opt)
    assert actual.keys() == expected.keys()
    for key in expected:
        # A CPU-mapped AdamW counter migrates on the first resumed step.
        assert torch.equal(actual[key].to(expected[key].device), expected[key]), key


@pytest.mark.parametrize("mode", ["spectral", "mup"])
def test_muon_canonical_updates(muon, muon_device, mode):
    params = [torch.nn.Parameter(torch.zeros(shape, device=muon_device))
              for shape in [(64, 16), (16, 64), (32, 8)]]
    conv = torch.zeros(64, 16, 1, 1, device=muon_device).to(memory_format=torch.channels_last)
    params.append(torch.nn.Parameter(conv))
    opt = muon.MuonWithAuxAdamW(params, lr=.125, scale_mode=mode, momentum=0., nesterov=False)
    # Unit entries give exactly representable norm reductions with and without padding.
    base = torch.randint(0, 2, (16, 64)).float().mul_(2).sub_(1).to(muon_device)
    for p, grad in zip(params, (base.mT, base, base[:8, :32].mT, base.mT), strict=True):
        p.grad = grad.reshape_as(p).contiguous()
    ns = muon.zeropower_via_newtonschulz5
    with patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as calls:
        opt.step()
    shapes = [tuple(c.args[0].shape) for c in calls.call_args_list]
    assert shapes == ([(4, 16, 64)] if muon_device.type == "cuda" else [(1, 8, 32), (3, 16, 64)])
    for p in params:
        o, i = p.shape[:2]
        scale = .2 * math.sqrt(max(o, i))
        if mode == "mup":
            scale *= 2 * min(1., math.sqrt(o / i))
        grad = p.grad.reshape(o, i)
        ref = ns(grad).float().reshape_as(p)
        expected = torch.zeros_like(p).add_(ref, alpha=-.125 * scale)
        torch.testing.assert_close(p, expected, atol=.01, rtol=.02)
    assert torch.equal(params[0].mT, params[1] * (2 if mode == "mup" else 1))
    assert params[-1].stride() == conv.stride()


def test_muon_padding_groups_and_bounds(muon):
    # Exercise the CUDA planner on CPU without dispatching any CUDA kernels.
    keys = [(1024, 1024), (600, 1024), (463, 1024), (300, 1024), (16, 64), (32, 48), (16, 1025)]
    buckets = {key: [key] for key in keys}
    buckets[(512, 1024)] = ["a", "b"]
    assert list(muon._muon_batches(buckets, coalesce=True)) == [
        [(16, 64), (32, 48)], [(16, 1025)], [(300, 1024)], ["a", "b"],
        [(463, 1024), (600, 1024), (1024, 1024)]]
    assert list(muon._muon_batches(buckets, coalesce=False)) == [buckets[k] for k in sorted(buckets)]

    def plan(counts):
        buckets = {key: [key] * n for key, n in counts.items()}
        batches = list(muon._muon_batches(buckets, coalesce=True))
        assert sorted(item for batch in batches for item in batch) == sorted(
            item for bucket in buckets.values() for item in bucket)
        for batch in batches:
            padded = len(batch) * max(r for r, c in batch) * max(c for r, c in batch)
            assert padded <= 4 * sum(r*c for r, c in batch)
            if len(set(batch)) > 1 or max(c for r, c in batch) <= 1024:
                assert padded * 2 <= 64 * 1024**2
        return list(map(len, batches))

    big = (256, 1024)
    assert plan({(16, 16): 4096, big: 1}) == [4096, 1]
    assert plan({(16, 16): 4, big: 1}) == [4, 1]
    assert plan({(256, 256): 65, big: 1}) == [66]
    assert plan({big: 129}) == [128, 1]
    stress = {(r, 1024): 1 for r in range(500, 509)}
    stress[1024, 1024] = 32
    assert plan(stress) == [9, 32]
    # Production 128M shapes retain the full square GEMM and the unpadded 5K group.
    counts = {(32, 128): 2, (128, 528): 1, (192, 1024): 1, (256, 256): 11,
              (256, 441): 2, (256, 512): 3, (256, 1024): 5, (463, 1024): 1,
              (600, 1024): 1, (1024, 1024): 32, (1024, 5120): 16}
    assert plan(counts) == [25, 2, 32, 16]


def test_muon_bucket_merging(muon):
    rng = torch.Generator().manual_seed(8)
    inputs = [torch.randn(shape, generator=rng) for shape in [(32, 130)] * 3 + [(256, 1024)]]
    items = [(None, x) for x in inputs]
    def run():
        return muon._orthogonalize_muon_batch(items, 5, 1e-7, "none", None)

    with patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as calls, \
            patch.object(muon, "_normalize_muon", wraps=muon._normalize_muon) as normalize:
        merged = run()
        assert [tuple(c.args[0].shape) for c in normalize.call_args_list] == [(3, 32, 130), (1, 256, 1024)]
        padded = calls.call_args.args[0]
    assert padded.dtype == torch.bfloat16
    assert torch.equal(merged, run())
    for x, before, after in zip(inputs, padded, merged, strict=True):
        r, c = x.shape
        assert torch.equal(before[:r, :c], muon._normalize_muon(x, 1e-7))
        assert not before[r:].count_nonzero() and not before[:, c:].count_nonzero()
        # GEMM reduction order may differ between single and padded batched kernels.
        ref = muon.zeropower_via_newtonschulz5(x)
        torch.testing.assert_close(after[:r, :c], ref, atol=.02, rtol=.02)
        assert not after[r:].count_nonzero() and not after[:, c:].count_nonzero()


@pytest.mark.parametrize("repeated", [False, True])
def test_muon_transposed_normalization_bitwise(muon, repeated):
    rng = torch.Generator().manual_seed(74)
    inputs = [torch.randn(528, 128, generator=rng).mT]
    if repeated:
        inputs.extend([torch.randn(528, 128, generator=rng).mT,
                       torch.randn(128, 528, generator=rng), torch.randn(128, 528, generator=rng)])
    else:
        inputs.append(torch.randn(192, 1024, generator=rng))
    rows, cols = map(max, zip(*(x.shape for x in inputs)))
    padded = torch.zeros(len(inputs), rows, cols, dtype=torch.bfloat16)
    for dest, x in zip(padded, inputs, strict=True):
        dest[:x.size(0), :x.size(1)].copy_(muon._normalize_muon(x, 1e-7))
    expected = muon._newton_schulz(padded, 5, "none", 1.01, 1e-7)
    with patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as calls:
        actual = muon._orthogonalize_muon_batch([(None, x) for x in inputs], 5, 1e-7, "none", None)
    assert torch.equal(calls.call_args.args[0].view(torch.uint8), padded.view(torch.uint8))
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def _mixed_muon(muon, device, **kwargs):
    params = [torch.nn.Parameter(torch.randn(*shape).to(device))
              for shape in [(16, 64), (64, 16), (8, 32), (16,), (1,)]]
    params[1] = torch.nn.Parameter(params[1].detach().bfloat16())
    opt = muon.MuonWithAuxAdamW([dict(params=params[:3]), dict(params=params[3:], use_muon=False)], **kwargs)
    return params, opt


def test_muon_found_inf_validation(muon):
    params, opt = _mixed_muon(muon, "cpu")
    params[0].grad = torch.ones_like(params[0])
    for flag, error in ((1, TypeError), (torch.zeros(0), ValueError), (torch.ones(2), ValueError)):
        opt.found_inf = flag
        with pytest.raises(error, match="found_inf"):
            opt.step()
    opt.found_inf = torch.ones(1)
    opt.step()
    assert not opt.state


@pytest.mark.parametrize("options", [{}, dict(fused_adamw=False), dict(adamw_cautious=True)])
def test_muon_found_inf_and_resume(muon, muon_device, options):
    params, opt = _mixed_muon(muon, muon_device, **options)
    supported = muon_device.type == "cuda" and not options
    assert opt._supports_device_found_inf is supported
    if supported:
        assert muon.MuonWithAuxAdamW(params[:1])._supports_device_found_inf
        assert not muon.MuonWithAuxAdamW([params[0], torch.nn.Parameter(torch.zeros(2, 2))])._supports_device_found_inf
    for p in params[:-1]:
        p.grad = torch.randn_like(p)
    opt.step()
    assert params[-1] not in opt.state
    assert set(opt.state[params[0]]) == {"momentum_buffer"}
    assert set(opt.state[params[3]]) == {"step", "exp_avg", "exp_avg_sq"}
    copied, resumed = _mixed_muon(muon, muon_device, **options)
    saved = io.BytesIO()
    torch.save(opt.state_dict(), saved)
    saved.seek(0)
    resumed.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True))
    with torch.no_grad():
        for p, q in zip(params, copied, strict=True):
            q.copy_(p)
            if p.grad is not None:
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
    _assert_optimizer_bits(resumed, _optimizer_bits(opt))
    opt.step()
    resumed.found_inf = torch.zeros(1, device=muon_device)
    with _no_cuda_sync(muon_device if supported else torch.device("cpu")):
        resumed.step()
    _assert_optimizer_bits(resumed, _optimizer_bits(opt))
    with torch.no_grad():
        for p in copied[:-1]:
            for t in (p, *resumed.state[p].values()):
                if t.ndim:
                    t.flatten()[0] = -0.
                    t.flatten()[1] = 1e-40
    snapshot = _optimizer_bits(resumed)
    for fault in (None, float("nan"), float("inf")):
        if fault is not None:
            for p in copied[:-1]:
                p.grad.fill_(fault)
        resumed.found_inf = torch.ones((), device=muon_device)
        with _no_cuda_sync(muon_device if supported else torch.device("cpu")):
            resumed.step()
        _assert_optimizer_bits(resumed, snapshot)


@pytest.mark.parametrize("ema_kind", ["none", "gated", "plain"])
def test_muon_train_step_commit(muon, muon_device, ema_kind):
    class EMA:
        def __init__(self):
            self.calls = []

        def __call__(self):
            self.calls.append(True)

        def step_if(self, accepted):
            self.calls.append(accepted)

    ema = EMA()
    callback = {"none": None, "gated": ema, "plain": ema.__call__}[ema_kind]
    x, p, y = g.g62.procedural_batch(1, 64, 2, seed=69, device=muon_device)
    # The small probe has no accelerated teacher. Exercise real CUDA optimizer
    # dispatch independently of production graph capture.
    with patch.object(g, "_sm103", return_value=False), g.install_g65_stage3_train_accel(
            ProbeTeacher().to(muon_device), tiny().to(muon_device), ema_callback=callback) as b:
        opt = muon.build_muon_optimizer(b.trainable, include_conv1x1=True)
        device_path = opt._supports_device_found_inf and ema_kind != "plain"
        flags = []
        opt.register_step_pre_hook(lambda opt, args, kwargs: flags.append(getattr(opt, "found_inf", None)))

        def update(hard=False):
            result = b.train_step(x, p, target_masks=y, optimizer=opt, hard_gt_only=hard)
            assert not hasattr(opt, "found_inf")
            assert torch.is_tensor(b.step_vetoed) is device_path
            return result

        initial = [v.detach().clone() for v in b.trainable.parameters()]
        assert not update()["step_vetoed"]
        assert any(not torch.equal(v, old) for v, old in zip(b.trainable.parameters(), initial, strict=True))
        assert {"momentum_buffer", "step", "exp_avg", "exp_avg_sq"} == set().union(*opt.state.values())
        snapshot = _optimizer_bits(opt)
        b.veto_norm_max = 1e-12
        rejected = update()
        assert rejected["step_vetoed"] and rejected["vetoed_steps"] == 1
        _assert_optimizer_bits(opt, snapshot)
        assert all(v.grad is None or not v.grad.count_nonzero() for v in b.trainable.parameters())
        b.veto_norm_max = 1e4
        writer = [v.detach().clone() for v in b.writer_aux.parameters()]
        assert not update(hard=True)["step_vetoed"]
        assert all(v.grad is None and torch.equal(v, before)
                   for v, before in zip(b.writer_aux.parameters(), writer, strict=True))
        assert flags == ([0., 1., 0.] if device_path else [None, None])
        assert ema.calls == ([] if callback is None else [True, False, True] if device_path else [True, True])


@pytest.mark.parametrize("ema_kind", ["none", "gated", "plain"])
def test_muon_commit_device_predicate_dispatch_cpu(muon, ema_kind):
    # Force capability on CPU to exercise G65 dispatch even without CUDA.
    from types import SimpleNamespace
    calls = []
    callback = {"none": None, "gated": SimpleNamespace(step_if=calls.append),
                "plain": lambda: calls.append(True)}[ema_kind]
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), ema_callback=callback) as b, \
            patch.object(muon.MuonWithAuxAdamW, "_supports_device_found_inf", True):
        opt = muon.build_muon_optimizer(b.trainable)
        p = opt.param_groups[0]["params"][0]
        flags = []
        opt.register_step_pre_hook(lambda opt, args, kwargs: flags.append(getattr(opt, "found_inf", None)))
        for norm in (1., 1e10):
            p.grad = torch.ones_like(p)
            b._commit(opt, torch.ones(1), torch.tensor(norm))
            assert not hasattr(opt, "found_inf")
        assert flags == ([None] if ema_kind == "plain" else [0., 1.])
        assert calls == {"none": [], "gated": [True, False], "plain": [True]}[ema_kind]
        opt.found_inf = torch.ones(())
        b._pending_manual = True
        with pytest.raises(RuntimeError, match="active AMP scaler"):
            b._commit(opt, torch.ones(1), torch.tensor(1.))
        assert b._pending_manual and len(flags) == (1 if ema_kind == "plain" else 2)


@pytest.mark.skipif(not _GPU, reason="GB300 GPU1 required")
def test_gpu1_muon_static_step_with_both_ablations(muon):
    device, _ = g._gpu1()
    torch._dynamo.reset()
    raw = g._load_student(g._student(device, 512), g._S2_STUDENT)
    x, p, y = g.g62.procedural_batch(1, 512, 2, seed=65, device=device)
    block = raw.blocks[5]
    original = block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze
    with g.build_g65_stage3_train_accel_bridge(
            checkpoint=g.SOUP7, student=raw, device=device, qm_absent_null_sink=True,
            gdn2_l5_soft_occ_freeze=True) as b:
        assert b.accelerated and block._gdn2_qkv_accepts_occ_freeze
        opt = muon.build_muon_optimizer(b.trainable, include_conv1x1=True)
        assert opt._supports_device_found_inf
        for _ in range(g._SINGLE_WARMUP + 1):
            assert not b.train_step(x, p, target_masks=y, optimizer=opt)["step_vetoed"]
        assert isinstance(b._training_plan, g._StaticTrainStep)
        with _no_cuda_sync(device):
            row = b.train_step(x, p, target_masks=y, optimizer=opt)
        assert not row["step_vetoed"] and torch.is_tensor(b.step_vetoed)
        assert b.stats["train_captures"] == 1 and b.stats["train_replays"] >= 2
        grad = raw.qm_refiner.absent_null_sink.grad
        assert grad is not None and grad.isfinite().all() and grad.count_nonzero()
    assert original == (block._gdn2_accepts_occ_freeze, block._gdn2_qkv_accepts_occ_freeze)
    assert not block.mixer.use_occ_freeze and not hasattr(raw.qm_refiner, "absent_null_sink")
    assert raw.qm_refiner._compiled_call_impl is None
    assert not hasattr(raw.qm_refiner, "_g3_compile_mode")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = raw.eval()(x, p, return_aux=False)
        assert all(outputs[k].isfinite().all() for k in ("mask_logits", "occ_logits"))


def test_soft_freeze_k2_mid_occ_reduction():
    # Match PR-2K models.py:21372-21376 valid-object-weighted reduction when mem_quality is None.
    occ_bk = torch.tensor([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [10.0, 20.0, 30.0], [100.0, 200.0, 300.0]])
    occ_k1 = occ_bk[:2]

    class Mid(torch.nn.Module):
        def forward(self, x, prompt_mask, *, valid_objects=None):
            return {"occ_logit_mid": occ_bk if prompt_mask.shape[1] == 2 else occ_k1}

    wrapped = g.types.MethodType(g._mid_occ_reduce_forward, Mid())
    x = torch.zeros(2, 3, 4, 4, 8)
    # K == 1 leaves occ_logit_mid untouched.
    out_k1 = wrapped(x, torch.zeros(2, 1, 4, 4))
    assert out_k1["occ_logit_mid"] is occ_k1
    # K == 2 without valid_objects averages across objects -> [B, T].
    out_mean = wrapped(x, torch.zeros(2, 2, 4, 4))
    assert out_mean["occ_logit_mid"].shape == (2, 3)
    torch.testing.assert_close(out_mean["occ_logit_mid"], torch.tensor([[3.0, 4.0, 5.0], [55.0, 110.0, 165.0]]))
    # K == 2 with valid_objects masks invalid slot (batch 1 has only obj 0 valid).
    valid = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    out_masked = wrapped(x, torch.zeros(2, 2, 4, 4), valid_objects=valid)
    torch.testing.assert_close(out_masked["occ_logit_mid"], torch.tensor([[3.0, 4.0, 5.0], [10.0, 20.0, 30.0]]))


def test_muon_found_inf_non_binary_normalization(muon, muon_device):
    # Non-binary found_inf (e.g. 2.0 or NaN) must normalize to {0.0, 1.0} so fused AdamW
    # never corrupts step counters (`step -= found_inf`).
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32)).to(muon_device)
    opt = muon.build_muon_optimizer(model, lr=1e-3, muon_lr=1e-3, weight_decay=0.05)
    for p in model.parameters():
        p.grad = torch.ones_like(p) * 0.1
    opt.step()
    snap = _optimizer_bits(opt)
    for bad_val in (2.0, -3.0, float("inf"), float("nan")):
        for p in model.parameters():
            p.grad = torch.full_like(p, float("nan"))
        opt.found_inf = torch.tensor(bad_val, device=muon_device, dtype=torch.float32)
        try:
            opt.step()
        finally:
            del opt.found_inf
        _assert_optimizer_bits(opt, snap)


def test_soft_freeze_deepcopy_and_fullgraph():
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, gdn2_l5_soft_occ_freeze=True) as bridge:
        clean = bridge.export_clean_student()
    clone = copy.deepcopy(clean)
    original, mid = clean.mid_corr_block, clone.mid_corr_block
    assert mid.forward.__self__ is mid and original.forward.__self__ is original
    x = torch.randn(1, 16, 4, 4, 1024)
    prompt = g.g62.procedural_batch(1, 64, 2, seed=74).prompt
    calls = []
    with original.mid_q_norm.register_forward_hook(lambda *_: calls.append("original")), \
            mid.mid_q_norm.register_forward_hook(lambda *_: calls.append("clone")):
        out = mid(x, prompt)["occ_logit_mid"]
        out.sum().backward()
    assert calls == ["clone"]
    weight = mid.mf_bank.mid_occ_head.weight
    assert weight.data_ptr() != original.mf_bank.mid_occ_head.weight.data_ptr()
    assert weight.grad is not None and weight.grad.count_nonzero()
    assert all(p.grad is None for p in original.parameters())
    with torch.no_grad():
        invalid = torch.zeros(1, 2, dtype=torch.bool)
        compiled = torch.compile(mid.forward, fullgraph=True, backend="eager")
        for valid in (invalid, ~invalid):
            eager = mid(x, prompt, valid_objects=valid)["occ_logit_mid"]
            actual = compiled(x, prompt, valid_objects=valid)["occ_logit_mid"]
            assert torch.equal(actual, eager) and actual.shape == (1, 16)
            if not valid.any():
                assert not actual.count_nonzero()


@pytest.mark.parametrize("freeze", [False, True])
def test_prepared_sink_static_ddp_survives_close(freeze):
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    # A real static reducer with single-rank, in-memory collectives.
    from torch.testing._internal.distributed import multi_threaded_pg  # noqa: F401 (registers backend)
    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        raw = g._student(torch.device("cpu"), 64)
        flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=freeze)
        bias = 3.5 if freeze else 0.
        g.prepare_g65_student_for_ddp(raw, **flags, gdn2_l5_occ_freeze_init_bias=bias,
                                      qm_absent_null_sink_lr_scale=25.)
        student = g.DDP(raw, static_graph=True)
        sink = raw.qm_refiner.absent_null_sink
        block = raw.blocks[5]
        params = [sink]
        if freeze:
            params.extend([block.mixer.occ_freeze_scale, block.mixer.occ_freeze_bias])
            with pytest.raises(ValueError, match="registered occ_freeze"):
                g.install_g65_stage3_train_accel(ProbeTeacher(), student, qm_absent_null_sink=True)
            with pytest.raises(ValueError, match="init_bias conflicts"):
                g.install_g65_stage3_train_accel(ProbeTeacher(), student, **flags, gdn2_l5_occ_freeze_init_bias=2.)
        else:
            with pytest.raises(ValueError, match="prepare_g65_student_for_ddp"):
                g.install_g65_stage3_train_accel(ProbeTeacher(), student, qm_absent_null_sink=True,
                                                 gdn2_l5_soft_occ_freeze=True)
        with pytest.raises(ValueError, match="lr_scale conflicts"):
            g.install_g65_stage3_train_accel(ProbeTeacher(), student, **flags, qm_absent_null_sink_lr_scale=2.)
        x, prompt, _ = g.g62.procedural_batch(1, 64, 2, seed=74)

        def reject_disabled():
            hooks = g._hook_snapshot((raw,))
            anchor = getattr(raw.qm_refiner, "_g65_sink_anchor", None)
            for option in (None, False):
                with pytest.raises(ValueError, match="student has registered absent_null_sink; pass qm_absent_null_sink=True"):
                    g.install_g65_stage3_train_accel(ProbeTeacher(), student, qm_absent_null_sink=option,
                                                     gdn2_l5_soft_occ_freeze=True)
                assert g._hook_snapshot((raw,)) == hooks
                assert getattr(raw.qm_refiner, "_g65_sink_anchor", None) is anchor
                assert raw.qm_refiner.absent_null_sink is sink
                assert not raw.blocks[5].mixer.use_occ_freeze and not hasattr(raw, "_g65_ablations")

        reject_disabled()

        def backward():
            student.zero_grad(set_to_none=True)
            result = student(x, prompt, return_aux=False)
            sum(v.sum() for v in result.values() if torch.is_tensor(v) and v.requires_grad).backward()
            assert all(param.grad is not None for param in params)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, **flags):
            assert sink._lr_scale == 25.
            if freeze:
                assert block.mixer.occ_freeze_bias is params[-1] and params[-1].item() == bias
            backward()
        assert raw._g65_prepared_sink and raw.qm_refiner.absent_null_sink is sink
        assert "_cross_attn" not in vars(raw.qm_refiner)
        assert len(list(student.parameters())) == 324 + 2 * freeze
        for _ in range(2):
            backward()
            assert all(not param.grad.count_nonzero() for param in params)
        reject_disabled()
        with g.install_g65_stage3_train_accel(ProbeTeacher(), student, **flags, gdn2_l5_occ_freeze_init_bias=bias,
                                              qm_absent_null_sink_lr_scale=25.) as bridge:
            assert not bridge._has_user_hooks()
            bridge.load_state_dict_with_aux(bridge.state_dict_with_aux())
            assert not hasattr(raw.qm_refiner, "_g65_sink_anchor")
            assert raw.qm_refiner.absent_null_sink is sink
        assert list(raw.qm_refiner._forward_hooks.values()).count(g._anchor_prepared_sink) == 1
        if freeze:
            assert list(block._forward_hooks.values()).count(g._anchor_prepared_soft_freeze) == 1
            assert block.mixer.occ_freeze_scale is params[1] and block.mixer.occ_freeze_bias is params[2]
    finally:
        dist.destroy_process_group()


def test_lease_checkpoint_ablation_topology_and_metadata():
    raw = g._student(torch.device("cpu"), 64)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags) as bridge:
        state = bridge.state_dict_with_aux()
        for key in g._ABLATION_KEYS:
            with pytest.raises(ValueError, match="checkpoint ablation topology"):
                bridge.load_state_dict_with_aux({k: v for k, v in state.items() if k != "student." + key},
                                                strict=False)
        bridge.load_state_dict_with_aux(state)
        assert raw._g65_ablations == flags
    assert not hasattr(raw, "_g65_ablations")
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge:
        assert not bridge.qm_absent_null_sink and not bridge.gdn2_l5_soft_occ_freeze
        with pytest.raises(ValueError, match="checkpoint ablation topology"):
            bridge.load_state_dict_with_aux(state)
        assert not hasattr(raw.qm_refiner, "absent_null_sink")


def test_certify_restored_soft_freeze_requires_qkv_dispatch(tmp_path):
    reference = g._student(torch.device("cpu"), 64)
    g._soft_freeze(reference)
    clean = g._student(torch.device("cpu"), 64)
    clean.load_state_dict(reference.state_dict(), strict=True)
    view = g.g62.procedural_batch(1, 64, 2, seed=74)
    for model in (reference, clean):
        assert model.blocks[5]._gdn2_qkv_accepts_occ_freeze
        with patch.object(model.blocks[5], "_gdn2_qkv_accepts_occ_freeze", False), pytest.raises(
                RuntimeError, match="inactive occupancy QKV dispatch"):
            g._certify_student_export(reference, clean, view.frames, view.prompt, tmp_path)


def test_ablation_restore_schema():
    raw = g._student(torch.device("cpu"), 64)
    sink, scale, bias = g._ABLATION_KEYS
    tensors = {sink: torch.randn(raw.qm_refiner.d_q, dtype=torch.float16),
               scale: torch.tensor([1.0000000001], dtype=torch.float64),
               bias: torch.tensor([-.2], dtype=torch.float64)}
    for key, invalid in ((sink, torch.zeros(1)), (scale, torch.ones(2)), (bias, torch.tensor(1)),
                         (bias, torch.tensor(float("nan"))), (scale, torch.tensor(1e60, dtype=torch.float64))):
        with pytest.raises(ValueError):
            raw.load_state_dict({**tensors, key: invalid}, strict=False)
    raw.load_state_dict({**raw.state_dict(), **tensors}, strict=True)
    for key, value in tensors.items():
        assert g.g63b._bitwise(value, raw.state_dict()[key])


def test_commit_gated_only_synchronous_fallback(muon):
    from types import SimpleNamespace
    calls = []
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), ema_callback=SimpleNamespace(
            step_if=calls.append)) as b:
        opt = muon.build_muon_optimizer(b.trainable)
        p = opt.param_groups[0]["params"][0]
        for norm in (1., 1e10):
            p.grad = torch.ones_like(p)
            b._commit(opt, torch.ones(1), torch.tensor(norm))
        assert [v.item() for v in calls] == [True, False]
        assert all(v.dtype == torch.bool and v.device == b._device for v in calls)
        b.ema_callback = object()
        p.grad = torch.ones_like(p)
        before = _optimizer_bits(opt)
        with pytest.raises(TypeError, match="ema_callback"):
            b._commit(opt, torch.ones(1), torch.tensor(1.))
        _assert_optimizer_bits(opt, before)


@pytest.mark.parametrize("precond", ["none", "aol", "specnorm"])
@pytest.mark.parametrize("dtype,scale", [(torch.float32, 1e20), (torch.bfloat16, 1e20), (torch.float64, 1e60)])
def test_muon_scale_safe_autocast(muon, precond, dtype, scale):
    ns = muon.zeropower_via_newtonschulz5
    eye = torch.eye(2, dtype=dtype)
    batch = torch.stack([eye * scale, eye, eye * 1e-10, eye * 0])
    expected = ns(batch, ns_precond=precond)
    assert expected.isfinite().all() and not expected[-1].count_nonzero()
    assert torch.equal(expected[0], expected[1]) and expected[0].count_nonzero()
    if precond == "none":
        assert 0 < expected[2].float().norm() < expected[1].float().norm()
    with torch.autocast("cpu", dtype=torch.float16):
        for x in (batch, batch[0]):
            actual = ns(x, ns_precond=precond)
            assert actual.dtype == torch.bfloat16
            assert torch.equal(actual, expected if x.ndim == 3 else expected[0])
    for eps in (0., -1., float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            ns(batch, eps=eps, ns_precond=precond)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_muon_zero_lr_no_writes(muon, dtype):
    p = torch.nn.Parameter(torch.full((8, 8), -0., dtype=dtype))
    opt = muon.MuonWithAuxAdamW([p], lr=0.)
    version = p._version
    for value in (1., float("nan")):
        p.grad = torch.full_like(p, value)
        opt.step()
        assert p._version == version and not p.count_nonzero() and p.signbit().all()
        buf = opt.state[p]["momentum_buffer"]
        assert buf.isnan().all() if math.isnan(value) else buf.count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_muon_resume_hooks_and_no_alias(muon, dtype):
    p = torch.nn.Parameter(torch.randn(8, 8, dtype=dtype))
    opt = muon.MuonWithAuxAdamW([p])
    p.grad = torch.ones_like(p)
    opt.step()
    checkpoint = copy.deepcopy(opt.state_dict())
    original = checkpoint["state"][0]["momentum_buffer"]
    original.fill_(1.0000123)
    saved = original.clone()
    opt.load_state_dict(checkpoint)
    assert opt.state[p]["momentum_buffer"].data_ptr() != original.data_ptr()
    assert torch.equal(opt.state[p]["momentum_buffer"], saved)
    opt.step()
    assert torch.equal(original, saved)
    replacement = copy.deepcopy(checkpoint)
    transformed = replacement["state"][0]["momentum_buffer"]
    transformed.fill_(2.0000123)
    def reset(optimizer):
        buf = optimizer.state[p]["momentum_buffer"]
        assert buf.dtype == torch.float32 and torch.equal(buf, transformed)
        buf.zero_()
    with opt.register_load_state_dict_pre_hook(lambda *_: replacement), \
            opt.register_load_state_dict_post_hook(reset, prepend=True):
        opt.load_state_dict(checkpoint)
        assert not opt.state[p]["momentum_buffer"].count_nonzero()
        assert transformed.count_nonzero() and torch.equal(original, saved)
    with pytest.raises(ValueError):
        opt.load_state_dict(dict(state={}, param_groups=[]))
    assert not opt._optimizer_load_state_dict_pre_hooks and not opt._optimizer_load_state_dict_post_hooks


def test_muon_resume_untagged_native_adamw(muon):
    source = torch.nn.Parameter(torch.ones(3))
    native = torch.optim.AdamW([source], foreach=True)
    source.grad = torch.ones_like(source)
    native.step()
    checkpoint = native.state_dict()
    saved = checkpoint["param_groups"][0]
    assert "use_muon" not in saved

    p = torch.nn.Parameter(source.detach().clone())
    opt = muon.MuonWithAuxAdamW([dict(params=[p], use_muon=False)])
    opt.load_state_dict(checkpoint)
    assert opt.param_groups[0]["use_muon"] is False
    assert opt.param_groups[0].keys() == saved.keys() | opt.defaults.keys()
    assert "use_muon" not in saved
    p.grad = source.grad = torch.full_like(p, -2.)
    native.step()
    opt.step()
    assert opt.state[p]["step"].item() == 2
    assert torch.equal(p, source)
    for name in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(opt.state[p][name], native.state[source][name])


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("field", ["lr", "weight_decay"])
def test_muon_checkpoint_fills_missing_defaults(muon, index, field):
    params, opt = _mixed_muon(muon, "cpu", lr=.002, weight_decay=.03)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    checkpoint = copy.deepcopy(opt.state_dict())
    saved = checkpoint["param_groups"][index]
    del saved[field]
    opt.param_groups[index][field] = .25
    if index == 1:
        del saved["use_muon"], saved["cautious"]
        opt.param_groups[index]["cautious"] = True

    opt.load_state_dict(checkpoint)
    group = opt.param_groups[index]
    assert group[field] == opt.defaults[field] and field not in saved
    assert group["use_muon"] is (index == 0)
    if index == 1:
        assert group["cautious"] is True
    opt.step()
    assert opt.state[params[-1]]["step"].item() == 2


@pytest.mark.parametrize("field,defect", [
    *((name, defect) for name in ("momentum_buffer", "exp_avg", "exp_avg_sq")
      for defect in ("missing", "shape", "sparse", "integer")),
    ("step", "missing"), ("step", "sparse"),
])
def test_muon_incomplete_checkpoint_never_installed(muon, field, defect):
    params, opt = _mixed_muon(muon, "cpu")
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    groups, state = opt.param_groups, opt.state
    before = _optimizer_bits(opt)
    checkpoint = copy.deepcopy(opt.state_dict())
    checkpoint["param_groups"][0]["lr"] = .25
    index = 0 if field == "momentum_buffer" else 1
    key = checkpoint["param_groups"][index]["params"][-1]
    saved = checkpoint["state"][key]
    if defect == "missing":
        # Keep the state non-empty to distinguish it from lazy initialization.
        saved["extra"] = torch.tensor(42.)
        del saved[field]
    elif defect == "shape":
        saved[field] = saved[field].unsqueeze(0)
    elif defect == "sparse":
        saved[field] = saved[field].to_sparse()
    else:
        saved[field] = saved[field].long()
    with pytest.raises(ValueError, match=field):
        opt.load_state_dict(checkpoint)
    assert opt.param_groups is groups and opt.state is state
    assert opt.param_groups[0]["lr"] != .25
    _assert_optimizer_bits(opt, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int64])
def test_muon_aux_resumed_counter(muon, dtype):
    p = torch.nn.Parameter(torch.ones(2))
    opt = muon.MuonWithAuxAdamW([dict(params=[p], use_muon=False)])
    p.grad = torch.ones_like(p)
    opt.step()
    opt.state[p]["step"] = torch.tensor(256, dtype=dtype)
    opt.step()
    step = opt.state[p]["step"]
    assert step.dtype == torch.float32 and step.item() == 257
    for bad in (torch.ones(2), torch.tensor(float("inf"))):
        opt.state[p]["step"] = bad
        with pytest.raises(ValueError, match="step"):
            opt.step()


def test_muon_first_veto_and_large_step_rollback(muon, muon_device):
    params, opt = _mixed_muon(muon, muon_device)
    for p in params:
        p.grad = torch.full_like(p, float("nan"))
    before = _optimizer_bits(opt)
    opt.found_inf = torch.ones((), device=muon_device)
    # CPU fused AdamW exposes the same increment/subtract rollback as CUDA.
    with patch.object(muon, "_uses_device_predicate", return_value=True):
        with _no_cuda_sync(muon_device):
            opt.step()
        assert all(torch.equal(_optimizer_bits(opt)[k], v) for k, v in before.items())
        for i, p in enumerate(params):
            assert set(opt.state[p]) == ({"momentum_buffer"} if i < 3 else {"step", "exp_avg", "exp_avg_sq"})
            assert all(not v.reshape(-1).view(torch.uint8).count_nonzero() for v in opt.state[p].values())
            if i >= 3:
                opt.state[p]["step"].fill_(2**24)
        snapshot = _optimizer_bits(opt)
        with _no_cuda_sync(muon_device):
            opt.step()
        _assert_optimizer_bits(opt, snapshot)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int64, torch.float32])
def test_muon_aux_checkpoint_is_independent_before_post_hooks(muon, dtype):
    p = torch.nn.Parameter(torch.ones(3))
    opt = muon.MuonWithAuxAdamW([dict(params=[p], use_muon=False)])
    p.grad = torch.ones_like(p)
    opt.step()
    checkpoint = copy.deepcopy(opt.state_dict())
    saved = checkpoint["state"][0]
    saved["step"] = torch.tensor([256], dtype=dtype)
    original = copy.deepcopy(saved)

    def check(optimizer):
        state = optimizer.state[p]
        assert state["step"].dtype == torch.float32 and state["step"].ndim == 0
        assert state["step"].item() == 256
        for key in saved:
            assert state[key].data_ptr() != saved[key].data_ptr()

    with opt.register_load_state_dict_post_hook(check, prepend=True):
        opt.load_state_dict(checkpoint)
    opt.step()
    assert opt.state[p]["step"].item() == 257
    for key in saved:
        torch.testing.assert_close(saved[key], original[key], atol=0, rtol=0)


@pytest.mark.parametrize("counter", [torch.tensor(2**24 + 1), torch.tensor(2**24 + 1, dtype=torch.float64),
                                     torch.tensor(-1.), torch.tensor(float("nan")), torch.tensor(float("inf"))])
def test_muon_aux_rejects_invalid_counters_before_update(muon, counter):
    params, opt = _mixed_muon(muon, "cpu")
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    opt.state[params[-1]]["step"] = counter
    before = _optimizer_bits(opt)
    with pytest.raises(ValueError, match="step"):
        opt.step()
    _assert_optimizer_bits(opt, before)
    with pytest.raises(ValueError, match="step"):
        opt.load_state_dict(copy.deepcopy(opt.state_dict()))


@pytest.mark.parametrize("eps", [0., -1., float("nan"), float("inf")])
def test_muon_invalid_eps_never_writes(muon, eps):
    params, opt = _mixed_muon(muon, "cpu")
    with pytest.raises(ValueError, match="eps"):
        muon.MuonWithAuxAdamW([params[0]], eps=eps)
    for p in params:
        p.grad = torch.ones_like(p)
    for group in opt.param_groups:
        before = _optimizer_bits(opt)
        with patch.dict(group, eps=eps), pytest.raises(ValueError, match="eps"):
            opt.step()
        _assert_optimizer_bits(opt, before)


@pytest.mark.parametrize("index,key,bad", [
    *((i, "eps", eps) for i in (0, 1) for eps in (0., -1., float("nan"), float("inf"))),
    (0, "ns_steps", 0), (0, "nesterov_alpha", float("inf")), (1, "betas", (1., .9)),
    (0, "nesterov_alpha", 1e300),
])
def test_muon_invalid_checkpoint_group_never_installed(muon, index, key, bad):
    params, opt = _mixed_muon(muon, "cpu")
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    before = _optimizer_bits(opt)
    groups = copy.deepcopy(opt.state_dict()["param_groups"])
    checkpoint = copy.deepcopy(opt.state_dict())
    for state in checkpoint["state"].values():
        for value in state.values():
            value.fill_(42)
    checkpoint["param_groups"][index][key] = bad
    with pytest.raises(ValueError, match=key):
        opt.load_state_dict(checkpoint)
    assert opt.state_dict()["param_groups"] == groups
    _assert_optimizer_bits(opt, before)


def test_muon_preflight_all_groups(muon):
    params, opt = _mixed_muon(muon, "cpu")
    with pytest.raises(ValueError, match="nesterov_alpha"):
        muon.MuonWithAuxAdamW([params[0]], nesterov_alpha=1e300)
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    before = _optimizer_bits(opt)
    for key, bad in (("ns_steps", 0), ("ns_precond", "bad"), ("scale_mode", "bad"), ("mup_d_ref", -1),
                     ("momentum", 1.), ("nesterov_alpha", float("inf")), ("rms_scale", -1.),
                     ("nesterov_alpha", 1e300),
                     ("betas", (1., .9)), ("lr", float("nan")), ("weight_decay", -1.)):
        group = opt.param_groups[int(key in ("betas", "lr", "weight_decay"))]
        with patch.dict(group, {key: bad}), pytest.raises(ValueError):
            opt.step()
        _assert_optimizer_bits(opt, before)
    params[-1].grad = params[-1].grad.to_sparse()
    with pytest.raises(RuntimeError, match="sparse"):
        opt.step()
    _assert_optimizer_bits(opt, before)
    params[-1].grad = torch.ones_like(params[-1])
    opt.add_param_group(dict(params=[torch.nn.Parameter(torch.ones(3))]))
    before = _optimizer_bits(opt)
    with pytest.raises(ValueError, match="Muon parameter"):
        opt.step()
    _assert_optimizer_bits(opt, before)


@pytest.mark.parametrize("predicate", [False, True])
def test_muon_scale_safe_nesterov_lookahead(muon, predicate):
    p = torch.nn.Parameter(torch.eye(4))
    opt = muon.MuonWithAuxAdamW([p], momentum=.1, nesterov_alpha=1.2)
    p.grad = 3e38 * torch.eye(4)
    if predicate:
        opt.found_inf = torch.zeros(())
    with patch.object(muon, "_uses_device_predicate", return_value=predicate), \
            patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as ns:
        opt.step()
    assert torch.equal(ns.call_args.args[0][0], .5 * torch.eye(4))
    assert p.isfinite().all() and not torch.equal(p, torch.eye(4))
    buf = opt.state[p]["momentum_buffer"]
    assert buf.isfinite().all() and buf.count_nonzero()


@pytest.mark.parametrize("predicate", [False, True])
@pytest.mark.parametrize("precond,magnitude", [("aol", 1e-13), ("specnorm", 1e-17)])
def test_muon_lookahead_preserves_preconditioner_epsilon(muon, predicate, precond, magnitude):
    p = torch.nn.Parameter(torch.zeros(4, 4))
    opt = muon.MuonWithAuxAdamW([p], momentum=.1, nesterov_alpha=1.2, ns_precond=precond)
    p.grad = magnitude * torch.eye(4)
    if predicate:
        opt.found_inf = torch.zeros(())
    with patch.object(muon, "_uses_device_predicate", return_value=predicate):
        opt.step()
    # First step from zero momentum, using the original epsilon throughout.
    lookahead = p.grad.double() * (1.2 * .9 + .1 * .9)
    ref = muon.zeropower_via_newtonschulz5(lookahead, eps=1e-8, ns_precond=precond)
    expected = torch.zeros_like(p).add_(ref.float(), alpha=-5e-4 * .4)
    assert torch.equal(p, expected)


@pytest.mark.parametrize("predicate", [False, True])
def test_muon_lookahead_preserves_tiny_fp64_gradient(muon, predicate):
    eye = torch.eye(4, dtype=torch.float64)
    p = torch.nn.Parameter(torch.zeros_like(eye))
    opt = muon.MuonWithAuxAdamW([p], momentum=.1, nesterov_alpha=1e38)
    grad = 1e-46 * eye
    p.grad = grad.clone()
    if predicate:
        opt.found_inf = torch.zeros(())
    with patch.object(muon, "_uses_device_predicate", return_value=predicate), \
            patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as ns:
        opt.step()
    assert torch.equal(p.grad, grad)
    assert torch.equal(ns.call_args.args[0][0], .5 * eye)
    # The FP32 momentum rounds to zero, but the FP64 gradient term survives.
    ref = muon.zeropower_via_newtonschulz5(grad * (.9 * 1e38), eps=1e-8)
    assert torch.equal(p, ref.double() * (-5e-4 * .4))


@pytest.mark.parametrize("predicate", [False, True])
def test_muon_lookahead_preserves_small_momentum(muon, predicate):
    p = torch.nn.Parameter(torch.zeros(4, 4))
    opt = muon.MuonWithAuxAdamW([p], momentum=.1, nesterov_alpha=1e38, weight_decay=0.)
    p.grad = 2e-6 * torch.eye(4)
    if predicate:
        opt.found_inf = torch.zeros(())
    with patch.object(muon, "_uses_device_predicate", return_value=predicate):
        opt.step()
        before = p.detach().clone()
        p.grad.zero_()
        with patch.object(muon, "_newton_schulz", wraps=muon._newton_schulz) as ns:
            opt.step()
    ref_buf = torch.zeros(4, 4).lerp_(2e-6 * torch.eye(4), .9).lerp_(torch.zeros(4, 4), .9)
    assert torch.equal(opt.state[p]["momentum_buffer"], ref_buf)
    assert torch.equal(ns.call_args.args[0][0], .5 * torch.eye(4))
    assert before.count_nonzero() and torch.equal(p, 2 * before)


def test_muon_extreme_gradients_and_epsilon(muon):
    p = torch.nn.Parameter(torch.eye(4))
    opt = muon.MuonWithAuxAdamW([p], eps=1e60, ns_precond="aol", momentum=.1)
    p.grad = torch.eye(4)
    opt.step()
    assert p.isfinite().all()
    opt.param_groups[0]["eps"] = 1e-7
    for predicate in (False, True):
        if predicate:
            opt.found_inf = torch.zeros(())
        with patch.object(muon, "_uses_device_predicate", return_value=predicate):
            for sign in [1, -1] * 3:
                p.grad = torch.eye(4) * (sign * 3e38)
                opt.step()
                assert p.isfinite().all() and opt.state[p]["momentum_buffer"].isfinite().all()

    q = torch.nn.Parameter(torch.eye(4, dtype=torch.float64))
    q.grad = 1e60 * torch.eye(4, dtype=torch.float64)
    opt.add_param_group(dict(params=[q]))
    before = _optimizer_bits(opt)
    with pytest.raises(ValueError, match="FP64 gradient magnitude exceeds FP32 momentum_buffer range"):
        opt.step()
    _assert_optimizer_bits(opt, before)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("grad", [-1., float("nan")])
def test_muon_aux_zero_lr_state_only(muon, muon_device, fused, grad):
    p = torch.nn.Parameter(torch.full((3,), -0., device=muon_device))
    opt = muon.MuonWithAuxAdamW([dict(params=[p], use_muon=False)], lr=0., fused_adamw=fused)
    p.grad = torch.full_like(p, grad)
    version = p._version
    with patch.object(muon, "_uses_device_predicate", return_value=fused or muon_device.type == "cuda"):
        opt.step()
        state = opt.state[p]
        assert state["step"].item() == 1
        for name, value in (("exp_avg", .1 * grad), ("exp_avg_sq", .001 * grad**2)):
            torch.testing.assert_close(state[name], torch.full_like(p, value), equal_nan=True)
        for veto in (2., 0.):
            before = _optimizer_bits(opt)
            opt.found_inf = torch.tensor(veto, device=muon_device)
            with _no_cuda_sync(muon_device):
                opt.step()
            if veto:
                _assert_optimizer_bits(opt, before)
            else:
                assert state["step"].item() == 2
            assert p._version == version and p.signbit().all() and not p.count_nonzero()


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_trainable_freeze_warm_start_and_sink_growth(muon, optimizer):
    raw = g._student(torch.device("cpu"), 64)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with g.build_g65_stage3_train_accel_bridge(
            ProbeTeacher(), raw, **flags, gdn2_l5_occ_freeze_init_bias=3.5,
            qm_absent_null_sink_lr_scale=25.) as bridge:
        mixer = raw.blocks[5].mixer
        scale, bias = mixer.occ_freeze_scale, mixer.occ_freeze_bias
        qm = raw.qm_refiner
        sink = qm.absent_null_sink
        assert all(isinstance(p, torch.nn.Parameter) and p.requires_grad and p._no_weight_decay
                   for p in (scale, bias, sink))
        assert scale.item() == 1. and bias.item() == 3.5
        assert sink._lr_scale == 25. and not sink.count_nonzero()
        lr = 2.2e-5
        if optimizer == "adamw":
            opt = bridge.make_optimizer(lr=lr, weight_decay=.1)
        else:
            opt = muon.build_muon_optimizer(raw, lr=lr, weight_decay=.1)
        groups = {id(p): group for group in opt.param_groups for p in group["params"]}
        for p in (scale, bias, sink):
            group = groups[id(p)]
            assert not group.get("use_muon") and group["weight_decay"] == 0.
            assert group["lr"] == group["base_lr"] == (25. * lr if p is sink else lr)

        coeff = torch.ones(1, 5, 1, 1)
        logits = torch.tensor([[-10., 0., 1., -5.1, -10.]])
        _, _, write, _ = mixer._apply_occ_freeze(coeff, coeff, coeff, logits, 1, 5)
        gate = write.flatten()
        assert gate[0] == 1. and (gate[1:3] >= .97).all()
        assert gate[3] < .17 and gate[4] < .002
        queries = torch.randn(1, 16, qm.d_q)
        kv = torch.randn(1, 32, qm.d_q)
        coarse = torch.zeros(1, 1, 32)
        native = type(qm)._cross_attn(qm, queries, kv, kv, coarse)
        actual = qm._cross_attn(queries, kv, kv, coarse)
        assert g.g63b._bitwise(actual, native)
        (gate.sum() + actual.sum()).backward()
        for param in (scale, bias, sink):
            assert param.grad.isfinite().all() and param.grad.count_nonzero()
        reference = torch.nn.Parameter(torch.zeros_like(sink))
        reference.grad = sink.grad.clone()
        torch.optim.AdamW([reference], lr=lr, weight_decay=0.).step()
        opt.step()
        torch.testing.assert_close(sink.norm(), reference.norm() * 25, rtol=1e-5, atol=0.)
        assert scale.item() != 1. and bias.item() != 3.5
    assert mixer.occ_freeze_scale is mixer.occ_freeze_bias is None
    clean = bridge.export_clean_student()
    for param, name in zip((sink, scale, bias), g._ABLATION_KEYS, strict=True):
        assert torch.equal(clean.get_parameter(name), param)
    assert clean.qm_refiner.absent_null_sink._lr_scale == 25.
    with g.install_g65_stage3_train_accel(ProbeTeacher(), clean.train(), gdn2_l5_occ_freeze_init_bias=3.5):
        assert torch.equal(clean.blocks[5].mixer.occ_freeze_bias, bias)
        assert clean.qm_refiner.absent_null_sink._lr_scale == 25.


def test_legacy_freeze_buffer_promotion_and_restoration():
    raw = g._student(torch.device("cpu"), 64)
    mixer = raw.blocks[5].mixer
    original = dict(occ_freeze_scale=torch.tensor([2.], dtype=torch.float64),
                    occ_freeze_bias=torch.tensor(-.75))
    for key, value in original.items():
        delattr(mixer, key)
        mixer.register_buffer(key, value)
    with ExitStack() as stack:
        g._soft_freeze(raw, stack, init_bias=3.5)
        for key, value in original.items():
            p = mixer.get_parameter(key)
            assert p._no_weight_decay and p.requires_grad and g.g63b._bitwise(p, value)
            with torch.no_grad():
                p.add_(1.)
    assert mixer.occ_freeze_bias.item() == -.75
    assert all(mixer.get_buffer(key) is value for key, value in original.items())
    g._register_soft_freeze(raw)
    bias = mixer.occ_freeze_bias
    g._register_soft_freeze(raw, tensors={g._ABLATION_KEYS[1]: torch.tensor([1.]),
                                          g._ABLATION_KEYS[2]: torch.tensor(2.5)})
    assert mixer.occ_freeze_bias is bias and bias.item() == 2.5


def test_ablation_group_options():
    ordinary, scaled, exempt = [torch.nn.Parameter(torch.ones(())) for _ in range(3)]
    group = dict(params=[ordinary], lr=.02, base_lr=.04, weight_decay=.1,
                 use_muon=False, betas=(.9, .95), eps=1e-7)
    assert g.apply_g65_ablation_lr_scales([group])[0] is group
    scaled._lr_scale = 2.
    exempt._g65_ablation_param = exempt._no_weight_decay = True
    split = g.apply_g65_ablation_lr_scales([dict(group, params=[ordinary, scaled, exempt])])
    assert split == [group, dict(group, params=[scaled], lr=.04, base_lr=.08, _lr_scale_applied=True),
                     dict(group, params=[exempt], weight_decay=0., _lr_scale_applied=True)]


def test_ablation_config_validation():
    raw = tiny()
    for key in ("gdn2_l5_soft_occ_freeze", "qm_absent_null_sink"):
        with pytest.raises(TypeError, match="bool"):
            g.prepare_g65_student_for_ddp(raw, **{key: 1})
    for key, invalid in (("gdn2_l5_occ_freeze_init_bias", [3.5]),
                         ("qm_absent_null_sink_lr_scale", [25., 0., -1.])):
        for value in [*invalid, float("inf"), float("nan"), True, "1"]:
            with pytest.raises(ValueError, match=key):
                g.prepare_g65_student_for_ddp(raw, **{key: value})
            with pytest.raises(ValueError, match=key):
                g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **{key: value})


def test_ablation_rollout_cli_and_ddp_consistency():
    parser = g.argparse.ArgumentParser()
    parser.set_defaults(bench=True)
    g._rollout_arguments(parser)
    assert g._rollout_options(parser, parser.parse_args([])) == {}
    args = parser.parse_args(["--gdn2-l5-soft-occ-freeze", "--qm-absent-null-sink",
                              "--gdn2-l5-occ-freeze-init-bias", "3.5", "--qm-absent-null-sink-lr-scale", "25"])
    options = g._rollout_options(parser, args)
    assert options == dict(gdn2_l5_soft_occ_freeze=True, qm_absent_null_sink=True,
                           gdn2_l5_occ_freeze_init_bias=3.5, qm_absent_null_sink_lr_scale=25.)
    for key in ("qm_absent_null_sink_lr_scale", "gdn2_l5_occ_freeze_init_bias"):
        def drift(local):
            peer = copy.deepcopy(local)
            peer[3][key] += 1.
            return [local, peer]

        with patch.object(g, "_gather", drift), pytest.raises(RuntimeError, match="differ"):
            g._verify_ddp_config({}, False, options, warmup=3, iters=1)


@pytest.fixture
def ablation_process_group():
    if dist.is_initialized():
        pytest.skip("requires a private reducer")
    from torch.testing._internal.distributed import multi_threaded_pg  # noqa: F401
    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def test_ablation_post_ddp_load_rejected(ablation_process_group):
    raw = g._student(torch.device("cpu"), 64)
    wrapped = g.DDP(raw, static_graph=True)
    state = raw.state_dict()
    state.update(zip(g._ABLATION_KEYS, (torch.ones(raw.qm_refiner.d_q), torch.ones(()), torch.tensor(3.49))))
    raw.load_state_dict(state, strict=True)
    owned = {id(p) for b in wrapped.reducer._get_zeros_like_grad_buckets() for p in b.parameters()}
    assert len(owned) == 323 and len(list(raw.parameters())) == 326
    assert all(id(raw.get_parameter(k)) not in owned for k in g._ABLATION_KEYS)
    with pytest.raises(ValueError, match="DDP reducer.*before wrapping"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), wrapped)


def test_ablation_restored_ddp_trainability_and_cleanup(ablation_process_group):
    raw = g._student(torch.device("cpu"), 64)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    g._install_sink(raw, lr_scale=25.)
    g._soft_freeze(raw, init_bias=3.49)
    raw.load_state_dict(raw.state_dict(), strict=True)
    g.prepare_g65_student_for_ddp(raw)
    assert raw.qm_refiner.absent_null_sink._lr_scale == 25.
    params = [raw.get_parameter(k).requires_grad_(False) for k in g._ABLATION_KEYS]
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, gdn2_l5_occ_freeze_init_bias=3.5):
        assert all(p.requires_grad for p in params)
    assert not any(p.requires_grad for p in params)
    g.prepare_g65_student_for_ddp(raw, **flags, gdn2_l5_occ_freeze_init_bias=3.5)
    assert all(p.requires_grad for p in params)
    assert params[0]._lr_scale == 25. and params[-1].item() == pytest.approx(3.49)
    assert not hasattr(raw, "_g65_prepared_soft_freeze") and not hasattr(raw, "_g65_prepared_sink")
    wrapped = g.DDP(raw, static_graph=True)
    for p in params:
        p.requires_grad_(False)
        with pytest.raises(ValueError, match="frozen"):
            g.install_g65_stage3_train_accel(ProbeTeacher(), wrapped)
        p.requires_grad_(True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), wrapped, gdn2_l5_occ_freeze_init_bias=3.5,
                                          qm_absent_null_sink_lr_scale=7.):
        assert params[0]._lr_scale == 7. and params[-1].item() == pytest.approx(3.49)
    assert g.g63b._sink_lr_scale(raw.qm_refiner) == params[0]._lr_scale == params[0]._muon_lr_scale == 25.
    assert not g.g63b._provider()._model_has_any_hooks(raw)


def test_ablation_stock_adamw_resume_and_prepared_cleanup():
    raw = g._student(torch.device("cpu"), 64)
    keys = set(raw.state_dict())
    assert len(keys) == 323
    assert len(g.build_g65_ablation_adamw_param_groups(raw, lr=.001)) == 1
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw) as bridge:
        legacy = torch.optim.AdamW(bridge.trainable_parameters(), lr=.001)
        opt = bridge.make_optimizer()
        assert len(opt.param_groups) == 1
        opt.load_state_dict(legacy.state_dict())
        assert opt.param_groups[0]["lr"] == .001
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    g.prepare_g65_student_for_ddp(raw, **flags, qm_absent_null_sink_lr_scale=25.)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags) as bridge:
        stock, *groups = bridge.make_optimizer(lr=.001, weight_decay=.2).param_groups
        assert len(stock["params"]) == 330 and stock["weight_decay"] == .2
        assert len(groups) == 3 and all(group["weight_decay"] == 0. for group in groups)
        assert {id(p): group["lr"] for group in groups for p in group["params"]} == {
            id(raw.get_parameter(k)): (.025 if i == 0 else .001) for i, k in enumerate(g._ABLATION_KEYS)}
    assert set(raw.state_dict()) == keys
    assert g.g63b._model_ablations(raw) == g.g63b._checkpoint_ablations(raw.state_dict())
    assert not any(key.startswith("_g65_prepared") or key.endswith("_slots") for key in vars(raw))
    assert all(raw.blocks[5].mixer._parameters[k] is None for k in g._FREEZE_NAMES)


@pytest.mark.parametrize("prepared", [False, True])
def test_ablation_legacy_buffer_identity(prepared):
    raw = g._student(torch.device("cpu"), 64)
    qm, mixer = raw.qm_refiner, raw.blocks[5].mixer
    sink = torch.ones(qm.d_q)
    bias = torch.tensor(-.5)
    qm.register_buffer("absent_null_sink", sink, persistent=prepared)
    for key in g._FREEZE_NAMES:
        delattr(mixer, key)
    mixer.register_buffer("occ_freeze_bias", bias, persistent=False)
    for owner in (qm, mixer):
        owner.register_buffer("after_legacy", torch.ones(()))
    order = [(tuple(m._parameters), tuple(m._buffers)) for m in (qm, mixer)]
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    if prepared:
        g.prepare_g65_student_for_ddp(raw, **flags)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags), torch.no_grad():
        qm.absent_null_sink.add_(1.)
        mixer.occ_freeze_bias.add_(1.)
    assert order == [(tuple(m._parameters), tuple(m._buffers)) for m in (qm, mixer)]
    assert qm._buffers["absent_null_sink"] is sink and torch.all(sink == 1.)
    assert ("absent_null_sink" in qm.state_dict()) == prepared
    assert mixer._buffers["occ_freeze_bias"] is bias and bias.item() == -.5
    assert "occ_freeze_bias" not in mixer.state_dict() and not hasattr(mixer, "occ_freeze_scale")


@pytest.mark.parametrize("dtype,value", [(torch.float32, 2e38), (torch.bfloat16, 2e38), (torch.float16, 40000.)])
def test_ablation_anchors_large_finite(dtype, value):
    class QM(torch.nn.Module):
        def _cross_attn(self):
            pass

    qm = QM()
    qm.absent_null_sink = torch.nn.Parameter(torch.full((3,), value, dtype=dtype))
    block = torch.nn.Module()
    block.mixer = torch.nn.Module()
    block.mixer.use_occ_freeze = False
    for key in g._FREEZE_NAMES:
        setattr(block.mixer, key, torch.nn.Parameter(torch.tensor(value, dtype=dtype)))
    x = torch.ones(1, dtype=dtype)
    out, = g._anchor_prepared_sink(qm, (), (x,))
    out = g._anchor_prepared_soft_freeze(block, (), out)
    assert torch.equal(out, x)
    out.sum().backward()
    for p in (*qm.parameters(), *block.parameters()):
        assert p.grad is not None and not p.grad.count_nonzero()


def test_ablation_lambda_scheduler_names_and_muon_composition(muon):
    model = torch.nn.Linear(32, 32)
    model.bias._lr_scale = model.bias._muon_lr_scale = 25.
    group = dict(params=list(model.parameters()), param_names=["weight", "bias"], lr=.001, initial_lr=.001)
    groups = g.apply_g65_ablation_lr_scales([group])
    assert [item["param_names"] for item in groups] == [["weight"], ["bias"]]
    opt = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: .5)
    opt.step()
    scheduler.step()
    assert opt.param_groups[1]["lr"] == 25 * opt.param_groups[0]["lr"]
    for source, expected in ((groups, .0125), (muon.build_muon_param_groups(model, lr=.001), .025)):
        again = g.apply_g65_ablation_lr_scales(source)
        assert len(again) == len(source)
        assert next(group for group in again if group["params"][0] is model.bias)["lr"] == expected
        assert all(a is b for a, b in zip(source, again, strict=True))


def test_ddp_load_after_bridge_installation(ablation_process_group):
    raw = g.prepare_g65_student_for_ddp(g._student(torch.device("cpu"), 64))
    ddp = g.DDP(raw, static_graph=True)
    hooks = tuple(raw._load_state_dict_pre_hooks)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), ddp) as bridge:
        state = ddp.state_dict()
        state.update(zip(("module." + k for k in g._ABLATION_KEYS),
                         (torch.full((256,), .01), torch.ones(()), torch.tensor(3.49)), strict=True))
        with pytest.raises(ValueError, match="ablation topology"):
            ddp.load_state_dict(state, strict=True)
        assert len(list(raw.parameters())) == 323 and not any(g.g63b._model_ablations(raw).values())
        assert not hasattr(raw, "_g65_ablations")
        with pytest.raises(ValueError, match="assign=True"):
            ddp.load_state_dict(ddp.state_dict(), assign=True)
        x, prompt, y = g.g62.procedural_batch(1, 64, 2, seed=76)
        opt = bridge.make_optimizer()
        raw.qm_refiner.absent_null_sink = torch.nn.Parameter(torch.ones(256))
        with pytest.raises(ValueError, match="DDP reducer"):
            bridge.forward(x, prompt, target_masks=y)
        with pytest.raises(ValueError, match="DDP reducer"):
            bridge.train_step(x, prompt, target_masks=y, optimizer=opt, hard_gt_only=True)
        del raw.qm_refiner.absent_null_sink
    assert tuple(raw._load_state_dict_pre_hooks) == hooks
    with pytest.raises(RuntimeError, match="policy- or ablation-changing load"):
        ddp.load_state_dict(state, strict=True)
    raw.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    assert len(list(raw.parameters())) == 326


def test_ddp_ablation_replacement_rejected(ablation_process_group):
    raw = g.prepare_g65_student_for_ddp(g._student(torch.device("cpu"), 64), qm_absent_null_sink=True)
    ddp = g.DDP(raw, static_graph=True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), ddp, qm_absent_null_sink=True) as bridge:
        ddp.load_state_dict(ddp.state_dict(), strict=True)
        with patch.object(raw.qm_refiner, "absent_null_sink", torch.nn.Parameter(torch.ones(256))):
            with pytest.raises(ValueError, match="DDP reducer"):
                bridge._check_live_ddp_ablations()


def test_ablation_reopen_preserves_muon_resume(muon):
    raw = g._student(torch.device("cpu"), 64)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True, qm_absent_null_sink_lr_scale=25.)
    slots = tuple(raw.blocks[5].mixer._parameters)
    for iteration in range(2):
        g.prepare_g65_student_for_ddp(raw, **flags)
        with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags):
            opt = muon.build_muon_optimizer(raw, lr=.001, fused_adamw=False)
            names = [name for name, _ in raw.named_parameters()]
            assert [len(group["params"]) for group in opt.param_groups] == [75, 199, 51, 1]
            assert opt.param_groups[-1]["lr"] == .025
            if not iteration:
                order = names
                for key in g._ABLATION_KEYS:
                    p = raw.get_parameter(key)
                    p.grad = torch.ones_like(p)
                opt.step()
                checkpoint = raw.state_dict()
                moments = opt.state_dict()
                assert len(moments["state"]) == 3
            else:
                assert names == order
                raw.load_state_dict(checkpoint, strict=True)
                opt.load_state_dict(moments)
                assert all(opt.state[raw.get_parameter(key)]["exp_avg"].count_nonzero() for key in g._ABLATION_KEYS)
        assert tuple(raw.blocks[5].mixer._parameters) == slots


@pytest.mark.parametrize("constructor", ["g65", "g63b", "export"])
def test_sink_aux_metadata_all_students(constructor):
    cpu = torch.device("cpu")
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), g._student(cpu, 64), **flags,
                                          qm_absent_null_sink_lr_scale=25.) as source:
        state = source.state_dict_with_aux()
    raw = (g.g63b._student if constructor == "g63b" else g._student)(cpu, 64)
    if constructor == "export":
        with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags) as first:
            raw = first.export_clean_student().train()
        assert not g.g63b._provider()._model_has_any_hooks(raw)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags) as bridge:
        bridge.load_state_dict_with_aux(state)
        sink = raw.qm_refiner.absent_null_sink
        assert sink._lr_scale == sink._muon_lr_scale == 25.
        assert bridge.state_dict_with_aux()._metadata["student"]["qm_absent_null_sink_lr_scale"] == 25.
        opt = bridge.make_optimizer(lr=.001)
        assert next(group["lr"] for group in opt.param_groups if group["params"][0] is sink) == .025


def test_sink_assign_and_deepcopy_metadata():
    cpu = torch.device("cpu")
    with g.install_g65_stage3_train_accel(ProbeTeacher(), g._student(cpu, 64), qm_absent_null_sink=True,
                                          qm_absent_null_sink_lr_scale=25.) as source:
        clean = source.export_clean_student()
    clone = copy.deepcopy(clean)
    state = clone.state_dict()
    assert state._metadata[""]["qm_absent_null_sink_lr_scale"] == 25.
    raw = g._student(cpu, 64)
    raw.load_state_dict(state, strict=True, assign=True)
    sink = raw.qm_refiner.absent_null_sink
    assert sink._lr_scale == sink._muon_lr_scale == 25. and sink._no_weight_decay and sink._g65_ablation_param
    with g.install_g65_stage3_train_accel(ProbeTeacher(), clone.train()):
        assert clone.qm_refiner.absent_null_sink._muon_lr_scale == 25.


@pytest.mark.parametrize("override", [7., None])
def test_sink_aux_conflict_is_atomic(override):
    raw = g._student(torch.device("cpu"), 64)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, qm_absent_null_sink=True,
                                          qm_absent_null_sink_lr_scale=override) as bridge:
        opt = None if override else bridge.make_optimizer(lr=.001)
        state = bridge.state_dict_with_aux()
        state._metadata["student"]["qm_absent_null_sink_lr_scale"] = 25.
        state["student." + g._ABLATION_KEYS[0]] = torch.ones(256)
        with pytest.raises(ValueError, match="explicit" if override else "fresh optimizer"):
            bridge.load_state_dict_with_aux(state)
        sink = raw.qm_refiner.absent_null_sink
        assert not sink.count_nonzero() and sink._lr_scale == sink._muon_lr_scale == (override or 1.)
        if opt:
            assert next(gr["lr"] for gr in opt.param_groups if gr["params"][0] is sink) == .001


def test_invalid_ablation_metadata_preserves_stock():
    raw = g._student(torch.device("cpu"), 64)
    stock = tuple(raw.state_dict())
    assert len(stock) == 323
    state = raw.state_dict()
    state.update(zip(g._ABLATION_KEYS, (torch.ones(256), torch.ones(()), torch.zeros(())), strict=True))
    for bad in (0, -1, False, float("nan"), float("inf"), "25"):
        state._metadata[""]["qm_absent_null_sink_lr_scale"] = bad
        with pytest.raises(ValueError, match="lr_scale"):
            raw.load_state_dict(state, strict=True)
        assert tuple(raw.state_dict()) == stock and not hasattr(raw, "_g65_ablations")
        assert not any(g.g63b._model_ablations(raw).values())


def test_live_ablation_validation_before_promotion():
    raw = g._student(torch.device("cpu"), 64)
    flags = dict(qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
    with pytest.raises(ValueError, match="finite"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags, gdn2_l5_occ_freeze_init_bias=1e39)
    with pytest.raises(ValueError, match="finite"):
        g._register_soft_freeze(raw, init_bias=1e39)
    assert len(raw.state_dict()) == 323
    mixer = raw.blocks[5].mixer
    del mixer.occ_freeze_bias
    for bad in (torch.ones(2), torch.tensor(1), torch.tensor(float("inf")),
                torch.tensor(1e39, dtype=torch.float64), torch.ones((), device="meta")):
        mixer.register_buffer("occ_freeze_bias", bad)
        with pytest.raises(ValueError):
            g._register_soft_freeze(raw)
        with pytest.raises(ValueError):
            g.prepare_g65_student_for_ddp(raw, **flags)
        assert mixer.occ_freeze_bias is bad and mixer.occ_freeze_scale is None
        assert not hasattr(raw, "_g65_prepared_soft_freeze")
    del mixer.occ_freeze_bias
    raw.qm_refiner.register_buffer("absent_null_sink", torch.ones(255))
    with pytest.raises(ValueError, match="absent_null_sink"):
        g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **flags)
    assert mixer.occ_freeze_scale is None and not mixer.use_occ_freeze


def test_native_sink_score_saturation_and_opposite_sign():
    from second_opt.vos.sm103_speedups.query_mask_k2_sm103 import QueryMaskRefinerLoop

    class QM:
        _cross_attn = QueryMaskRefinerLoop._cross_attn
        n_fg = n_bg = 8
        num_heads, head_dim, d_q = 4, 64, 256
        ca_q = ca_o = torch.nn.Identity()
        mask_attn_bias_scale = torch.ones(2)
        absent_null_sink = torch.full((256,), 1e17)

    qm = QM()
    q = torch.full((1, 16, 256), 2e20)
    kv = torch.zeros(1, 4, 256)
    for logit, expected in ((20., 0.), (0., 1e17)):
        actual = g._sink_attention(qm, q, kv, kv, torch.full((1, 1, 4), logit))
        assert (actual == expected).all()

    class ScalarQM:
        ca_q = torch.nn.Identity()

        def _cross_attn(self, queries, keys, values, coarse):
            return values

    coarse = torch.full((1, 1, 4096), 20.)
    coarse[..., :1025] = 16.
    qm = ScalarQM()
    for dtype, value in ((torch.float16, 40000.), (torch.float32, 2e38), (torch.bfloat16, 2e38)):
        qm.absent_null_sink = torch.tensor([value], dtype=dtype)
        spatial = -qm.absent_null_sink.view(1, 1, 1)
        out = g._sink_attention(qm, torch.ones_like(spatial), None, spatial, coarse)
        assert out.item() == (-39904. if dtype == torch.float16 else qm.absent_null_sink.item())


@pytest.mark.skipif(not _GPU, reason="requires CUDA")
def test_warm_g29_fft128_cold_cufft_plan_cache():
    """Cold cuFFT 2D plan cache must survive G29 build_kf_hat_general inside CUDA graph capture."""
    from types import SimpleNamespace

    device, _ = g._gpu1()
    torch.cuda.set_device(device)
    g29 = g.g63a._providers().g29

    class _StubMixer:
        d_model = 2048
        kernel_channels = 256
        kernel_gen = object()

    class _StubTeacher:
        blocks = [SimpleNamespace(mixer=_StubMixer())]

    with g29._LOCK:
        g29._drain_dead_eval_kf_locked()
        side_before = len(g29._EVAL_KF_TC_SIDE)
        stat_before = g29.G29_STATS.get("tc_fft_n128_eval", 0)

    torch.backends.cuda.cufft_plan_cache[device.index].clear()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        pins = g._warm_g29_fft128(_StubTeacher(), device)
        assert pins and all(torch.is_tensor(t) for t in pins)
        assert torch.backends.cuda.cufft_plan_cache[device.index].size > 0
        k_in = torch.randn((1, 256, 127, 127), device=device, dtype=torch.bfloat16)
        x_in = torch.randn((1, 1, 2048, 64, 64), device=device, dtype=torch.bfloat16)
        sc_in = torch.ones((2048,), device=device, dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            kfh, sg = g29.build_kf_hat_general(k_in, 63, 63, 128)
            y = g29.g29_hyena_tc_fft_eval_fwd_op(x_in, kfh, sg, sc_in, 128)
        graph.replay()
        torch.cuda.synchronize(device)
        assert y.isfinite().all()

    with g29._LOCK:
        g29._drain_dead_eval_kf_locked()
        assert len(g29._EVAL_KF_TC_SIDE) == side_before
        g29.G29_STATS["tc_fft_n128_eval"] = stat_before


_G79_OPTIONS = dict(teacher_window=24, u1_ref_hw=(64, 64), dustbin_ref_tokens=4096,
                    qm_absent_null_sink=True, gdn2_l5_soft_occ_freeze=True)
_G79_BANKS = [("pos_drm_presence", True), ("decoder_compic2", True), ("decoder_compic2", False)]


@pytest.mark.parametrize("value,expected", [
    ("auto", (3, 4)), ((3, 4), (3, 4)), ([4, 3], (3, 4)), ((3,), 3), ([4], 4), (1, 1), (3, 3), (4, 4)])
def test_g79_rollout_options(value, expected):
    with g.build_g65_stage3_train_accel_bridge(ProbeTeacher(), tiny(), rollout_chunks=value) as b:
        assert b.rollout_chunks == b._prepare_chunk.keywords["rollout_chunks"] == expected
        assert b._is_rollout_mode == (expected != 1)
        assert b._allowed_rollout_chunks == ((expected,) if type(expected) is int else expected)
        if type(expected) is tuple:
            for shape in ((1, 16, 3, 4, 4), (1, 49, 3, 4, 4), (1, 64, 3, 4)):
                x = torch.empty(shape)
                for fn in (b._batch_chunks, lambda f: b._prepare_chunk(f, None)):
                    with pytest.raises(ValueError, match="expected frames"):
                        fn(x)
            with pytest.raises(ValueError, match="chunk"):
                b._advance_lovasz_seed()
            b._rollout_chunks = 1
            assert not b._is_rollout_mode and b._batch_chunks(None) == 1


@pytest.mark.parametrize("value", [(), [], (1, 3), (2,), (2, 4), [True], [3, 3], (4, 3.), "3", "AUTO"])
def test_g79_bad_rollout_options(value):
    with pytest.raises(ValueError) as exc:
        g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=value)
    assert str(exc.value) == g._CHUNK_ERROR


def test_g79_rollout_vote_layout():
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks="auto") as b:
        b.student.require_backward_grad_sync = True
        for chunks in (3, 4):
            with patch.object(dist, "all_reduce") as reduce:
                b._vote_layout("cpu", False, chunks=chunks)
            peer = reduce.call_args.args[0].clone()

            def combine(packet, *, op, group):
                assert op == dist.ReduceOp.MAX
                torch.maximum(packet, peer, out=packet)

            with patch.object(dist, "all_reduce", combine):
                b._vote_layout("cpu", False, chunks=chunks)
                with pytest.raises(RuntimeError, match="layout mismatch"):
                    b._vote_layout("cpu", False, chunks=7-chunks)


def _g79_batch(size, chunks, device="cpu", batch=1, k=2):
    x, p, y = g.g62.procedural_batch(batch, size, k, seed=79, device=torch.device(device))
    return g._TrainBatch(x.repeat(1, chunks, 1, 1, 1), p, y.repeat(1, chunks, 1, 1, 1))


def _g79_cpu_student():
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm

    raw = models.build_vos_model(
        g.g63b._PRESET, d_model=128, d_ff=256, kernel_groups=16, img_size=64, t_len=16,
        causal_temporal=True, spatial_temporal_mode="2d_plus_1d_causal", num_registers=0,
        delta_num_anchors=0, mfbank_causal_best=True, ic2_causal_proto=True,
        hyena_backend="pytorch", grad_checkpoint=False).train()
    qm.patch_walnut_h4k4_query_mask_k2(raw, strict_pattern=False, iter1_aux=False)
    return raw


def test_g79_dual_res_cpu(deterministic_rollout, g79_cpu_convolutions):
    def make(chunks):
        torch.random.default_generator.manual_seed(79)
        raw = _g79_cpu_student()
        return g.install_g65_stage3_train_accel(ProbeTeacher(), raw, rollout_chunks=chunks, **_G79_OPTIONS)

    def step(b, batch):
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        before = dict(b.stats)
        metrics = b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt)
        assert not metrics["step_vetoed"]
        grads = {n: p.grad for n, p in b.trainable.named_parameters() if p.grad is not None}
        assert all("student." + key in grads for key in g._ABLATION_KEYS)
        delta = {k: v-before.get(k, 0) for k, v in b.stats.items() if type(v) is int and v != before.get(k, 0)}
        return metrics, grads, delta

    with make("auto") as dual:
        dual.q4.set_lovasz_seed(79, fixed=False)
        dual.q4.set_lovasz_weight(.35)
        for chunks, size in ((4, 96), (3, 64), (4, 96)):
            batch = _g79_batch(size, chunks)
            seed = dual.q4._py_lov_seed
            with make(chunks) as fixed:
                fixed.q4.set_lovasz_seed(seed, fixed=False)
                fixed.q4.set_lovasz_weight(.35)
                actual = step(dual, batch)
                reference = step(fixed, batch)
                assert dual.q4._py_lov_seed == fixed.q4._py_lov_seed == seed + chunks
                assert actual[2]["rollout_chunks"] == chunks
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("k", [2, pytest.param(3, id="g80-k3")])
def test_g79_dual_res_lazy_capture_tables(simulated_capture, g79_cpu_convolutions, k):
    batches = [_g79_batch(64, 4, k=k), _g79_batch(96, 3, k=k)]
    class Teacher(ProbeTeacher):
        def forward(self, x, *args, **kwargs):
            key = tuple(x.shape[1:])
            cache = self._eval_filter_cache
            if key not in cache:
                if len(cache) >= 8:
                    cache.pop(next(iter(cache)))
                cache[key] = torch.ones(1)
            return super().forward(x, *args, **kwargs)

    teacher = Teacher()
    teacher._grid_cache = {}
    teacher._eval_filter_cache = original = {i: torch.ones(1) for i in range(8)}
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks="auto", max_graph_shapes=2) as b, \
            patch.object(b, "_can_capture", return_value=True):
        b._rollout_graph = True
        b._train_stream = torch.cuda.current_stream()
        opt = torch.optim.SGD(b.trainable_parameters(), lr=0.)
        rollout = b._rollout

        def record(batch, *args, **kwargs):
            teacher._grid_cache.setdefault((batch.frames.size(-1), kwargs.get("pins") is not None), torch.ones(1))
            return rollout(batch, *args, **kwargs)

        def step(batch):
            b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt)
            assert b._training_key == b._training_signature(batch)

        plans = []
        with patch.object(b, "_rollout", record):
            for batch in batches:
                for _ in range(g._SINGLE_WARMUP + 1):
                    step(batch)
                plans.append(b._training_plan)
                assert teacher._eval_filter_cache is original and list(original) == list(range(8))
                assert all(key[-1] == batch.frames.size(-1) for key in b._current.teacher_filters[teacher])
        assert len(b._training_plans) == 2 and all(plan is not None for plan in plans)
        warm = b._warm
        with torch.no_grad():
            b(*batches[0][:2], target_masks=batches[0].target_masks)
        assert list(original) == list(range(8)) and teacher._eval_filter_cache is original
        original[0] = torch.zeros(1)  # Unrelated external LRU churn is harmless too.
        for batch, plan in zip(batches*2, plans*2, strict=True):
            assert not b._stale_rollouts(b._training_signature(batch, for_capture=True))
            step(batch)
            assert len(b._training_plans) == 2 and b._warm == warm
            assert b._training_plan is plan
        assert b.stats["train_captures"] == 2


@torch.no_grad()
def _g79_nonzero_heads(teacher):
    head = teacher.decoder.objbank_dec
    head.zero_residual = False
    outputs = (head.pres_occ_out,) if hasattr(head, "pres_occ_out") else (head.w_mask_out, head.w_occ_out)
    for layer in outputs:
        w = layer.weight
        w.copy_(torch.linspace(-.01, .01, w.numel(), device=w.device).reshape_as(w))


def _g79_teacher(mode, causal):
    from second_opt.vos import models

    cfg = replace(tiny(False).config, delta_num_anchors=4, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
                  objbank_v11_gates=True, ic2_causal_proto=causal, vis_pre_head=True)
    teacher = models.CorrHyena4DV3(cfg)
    _g79_nonzero_heads(teacher)
    return teacher


@pytest.fixture
def g79_cpu_convolutions():
    # Match G63A's CPU setup. Single-threaded convolutions can use different
    # reduction orders for a suffix and a full window even with identical inputs.
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("mode,causal", _G79_BANKS)
def test_g79_banked_teacher(mode, causal, g79_cpu_convolutions):
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as ext

    teacher, student = _g79_teacher(mode, causal), tiny()
    mid = teacher.mid_corr_block
    mid._pre_occ_last = sentinel = torch.zeros(2, 24, 1)
    config = teacher.config
    before = g._hook_snapshot((teacher,))
    x, p, _ = _g79_batch(64, 3)[:3]
    with g.install_g65_stage3_train_accel(teacher, student, rollout_chunks=3, teacher_window=24) as b:
        assert b._lease._teacher_single_object and b._lease.mode == "none" and not b._lease.fast
        assert not teacher.training and not any(t.requires_grad for t in teacher.parameters())
        with g.install_g65_stage3_train_accel(teacher, student, rollout_chunks=3, teacher_window=24) as other:
            assert other._lease._box is b._lease._box
        with patch.object(ext, "install_g71c_g1_streaming", wraps=ext.install_g71c_g1_streaming) as install:
            rows = list(b._targets(x[:, :16], p, None))
            assert mid._pre_occ_last is sentinel
            rows.extend(b._window_targets(x, p, None, 16))
            rows.extend(b._window_targets(x, p, None, 32))
            assert install.called == (mode == "pos_drm_presence" or causal)
            with patch.object(b, "_rollout_fp8", return_value=True), patch.object(g.g63a, "_engines"):
                cached = b._cached_rollout_targets(x, p, None, None)
        assert not b._has_user_hooks() and "forward" not in vars(teacher)
        assert mid._pre_occ_last is sentinel and teacher.config is config and config.objbank_mode == mode
        with torch.no_grad(), g.g63a._preserve_teacher_diagnostics(teacher):
            for i, (mask, occ) in enumerate(rows):
                end = (i+1)*8
                clip = x[:, :end] if end <= 24 else torch.cat((x[:, :1], x[:, end-23:end]), 1)
                ref = teacher(clip.repeat_interleave(2, 0), p.flatten(0, 1)[:, None], query_only_last_n=1)
                tol = 1e-4 if causal else 0.
                torch.testing.assert_close(mask, ref["mask_logits"].reshape_as(mask), atol=tol, rtol=tol)
                torch.testing.assert_close(occ, ref["occ_logits"].reshape_as(occ), atol=tol, rtol=tol)
                torch.testing.assert_close(cached[i//2][i%2], (mask, occ), atol=tol, rtol=tol)
    assert teacher.training and teacher.config.objbank_mode == mode
    assert mid._pre_occ_last is sentinel and g._hook_snapshot((teacher,)) == before


@pytest.mark.parametrize("mode,causal", [("pos_bank", False), ("decoder_compic2", True), ("none", True)])
def test_g79_reject_teacher(mode, causal):
    teacher = ProbeTeacher()
    teacher.config.objbank_mode, teacher.config.causal_temporal = mode, causal
    with pytest.raises(ValueError, match="non-causal"):
        g.install_g65_stage3_train_accel(teacher, tiny())


@pytest.mark.parametrize("mode,causal", _G79_BANKS)
def test_g79_banked_checkpoint(tmp_path, monkeypatch, mode, causal):
    from dataclasses import asdict
    from second_opt.vos import models

    teacher = _g79_teacher(mode, causal)
    monkeypatch.setattr(models, "build_vos_model", lambda preset, **kw: models.CorrHyena4DV3(models.VOSModelConfig(**kw)))
    ckpt = dict(model_config=asdict(teacher.config), model_preset="probe", rgb_norm=g.g62.RGB_NORM,
                router_rev=g.g62.ROUTER_REV, ema_state_dict=teacher.state_dict())
    path = tmp_path / "soup.pt"
    torch.save(ckpt, path)
    with g.build_g65_stage3_train_accel_bridge(checkpoint=path, student=tiny()) as b:
        assert b.teacher.config.objbank_mode == mode and not b.teacher.training
        torch.testing.assert_close(b.teacher.state_dict(), teacher.state_dict(), rtol=0, atol=0)
    ckpt["ema_state_dict"].popitem()
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="model keys"):
        g.build_g65_stage3_train_accel_bridge(checkpoint=path, student=tiny())


@contextmanager
def _g79_sync_free():
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with g._CaptureDispatch():
            yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _g79_side():
    g29 = g.g63a._providers().g29
    gc.collect()
    with g29._LOCK:
        g29._drain_dead_eval_kf_locked()
        return set(g29._EVAL_KF_TC_SIDE)


@pytest.mark.skipif(not _GPU, reason="GB300 required")
@pytest.mark.parametrize("large_batch", [1, 2])
def test_g79_dual_res_sm103(large_batch):
    device, _ = g._gpu1()
    baseline = _g79_side()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    with g._make(teacher, 1024, "fp8_fast", False, student_ckpt=g._S2_STUDENT,
                 rollout_chunks="auto", max_graph_shapes=2, **_G79_OPTIONS) as b:
        opt = b.make_optimizer()
        batches = [_g79_batch(1024, 4, device, large_batch), _g79_batch(512, 3, device, 4)]

        def step(batch):
            return b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt)

        pool = b._shared_pool()
        plans = []
        for batch in batches:
            for _ in range(g._SINGLE_WARMUP + 1):
                assert not step(batch)["step_vetoed"]
            plans.append(b._training_plan)
            assert b._shared_pool() is pool and isinstance(plans[-1], g._StaticRollout)
            assert _g79_side() - baseline
        assert [p.chunks for p in plans] == [4, 3]
        replays = b.stats["train_replays"]
        for batch, plan in zip(batches*2, plans*2, strict=True):
            with _g79_sync_free():
                row = step(batch)
            assert not row["step_vetoed"] and g._training_values(row).isfinite().all()
            assert b._training_plan is plan and len(b._training_plans) == 2
        assert b.stats["train_replays"] == replays + 4 and b.stats["train_captures"] == 2
        assert torch.cuda.max_memory_reserved(device) <= 235 * 2**30
    assert all(not plan.pins for plan in plans) and _g79_side() == baseline
    del plan, plans, pool, opt
    gc.collect()
    torch.cuda.empty_cache()
    with g.install_g65_stage3_train_accel(teacher, b.student, cuda_graph=False, rollout_chunks="auto",
                                          **_G79_OPTIONS) as eager:
        x, p, y = batches[-1][:3]
        row = eager.train_step(x, p, target_masks=y, optimizer=eager.make_optimizer())
        assert not row["step_vetoed"] and not eager._training_plans
    assert _g79_side() == baseline


@torch.no_grad()
def _g79_native_endpoints(teacher, batch):
    # Full native decoder, unshared RGB and no G26/FP8/G29 substitutions.
    x, p = batch[:2]
    rows = []
    with (torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=x.is_cuda),
          g.g63a._preserve_teacher_diagnostics(teacher), g._native_teacher_fft()):
        for end in range(8, x.size(1)+1, 8):
            window = x[:, :end] if end <= 24 else torch.cat((x[:, :1], x[:, end-23:end]), 1)
            out = teacher(window.repeat_interleave(p.size(1), 0), p.flatten(0, 1)[:, None], query_only_last_n=1)
            rows.append((out["mask_logits"].reshape_as(p).float().clone(),
                         out["occ_logits"].reshape(p.shape[:2]).float().clone()))
            del out
    return rows


@pytest.mark.skipif(not _GPU, reason="GB300 required")
@pytest.mark.parametrize("mode,causal", _G79_BANKS)
@pytest.mark.parametrize("precision", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("size,chunks", [(512, 1), (1024, 1), (512, 3), (1024, 4)])
def test_g79_banked_soup7_sm103(mode, causal, precision, size, chunks, monkeypatch):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g63a_pr2i_w24_soup7_streaming_eval_accel_sm103 import (
        _soup_suffix_teacher,
    )

    device, _ = g._gpu1()
    baseline = _g79_side()
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    _soup_suffix_teacher((None, teacher), monkeypatch, mode)
    teacher.decoder.iter_corr.ic2_causal_proto = causal
    teacher.requires_grad_(False)
    batch = _g79_batch(size, chunks, device)
    _g79_nonzero_heads(teacher)
    expected = _g79_native_endpoints(teacher, batch)
    assert _g79_side() == baseline
    with g._make(teacher, size, precision, False, student_ckpt=g._S2_STUDENT,
                 rollout_chunks=chunks, teacher_window=24) as b:
        if chunks == 1:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                first = list(b._targets(*batch[:2], None))
                with _g79_sync_free():
                    actual = list(b._targets(*batch[:2], None))
            torch.testing.assert_close(actual, first, rtol=0, atol=0)
            assert b.stats["captures"] == 1 and b.stats["replays"] == 2
            assert b._manual.teacher.calls["g26_qkv"] == 8
            if precision == "fp8_fast":
                assert b._manual.teacher.calls["fp8_sdpa"] == 8
                if size == 1024:
                    assert b._manual.teacher.calls["g29_fft"] == 8
        else:
            opt = b.make_optimizer()
            actual = []
            loss = b._chunk_loss

            def observe(chunk, mask, occ, features, targets, *args, **kwargs):
                if torch.cuda.is_current_stream_capturing():
                    actual.extend(tuple(t.clone() for t in row) for row in targets)
                return loss(chunk, mask, occ, features, targets, *args, **kwargs)

            def step():
                return b.train_step(*batch[:2], target_masks=batch.target_masks, optimizer=opt)

            with patch.object(b, "_chunk_loss", observe):
                for _ in range(g._SINGLE_WARMUP + 1):
                    step()
                with _g79_sync_free():
                    row = step()
            assert not row["step_vetoed"] and b.stats["train_captures"] == 1 and b.stats["train_replays"] == 2
        assert not b._has_user_hooks() and teacher.config.objbank_mode == mode
        # Packing, sharing the RGB stem and suffix decoding change BF16
        # accumulation order. Check scale and decisions as well as direction.
        exact = precision == "bf16_exact"
        for got, ref in zip(actual, expected, strict=True):
            for a, e in zip(got, ref, strict=True):
                assert a.shape == e.shape and torch.isfinite(a).all() and torch.isfinite(e).all()
            mask, occ = got
            target, presence = ref
            cosine = torch.nn.functional.cosine_similarity(mask.flatten(), target.flatten(), dim=0)
            relative = (mask - target).norm() / target.norm().clamp_min(1e-8)
            agreement = ((mask > 0) == (target > 0)).float().mean()
            assert cosine >= (.999 if exact else .99)
            assert relative <= (.03 if exact else .10)
            assert agreement >= (.99 if exact else .97)
            assert (occ - presence).abs().max() <= (.5 if exact else 1.)
            if exact:
                assert (occ - presence).norm() <= .03 * presence.norm().clamp_min(1.)
    assert _g79_side() == baseline


@pytest.mark.parametrize("mode,causal", _G79_BANKS)
@pytest.mark.parametrize("batch,k", [(1, 1), (1, 2), (2, 1), (2, 2)])
@torch.no_grad()
def test_g79_banked_nonzero_residuals(mode, causal, batch, k, g79_cpu_convolutions):
    teacher = _g79_teacher(mode, causal).eval()
    x, p, _ = g.g62.procedural_batch(batch, 64, k, seed=79)
    expected = _g79_native_endpoints(teacher, (x, p))
    actual = list(g._pair(teacher, x, p, None))
    tol = 1e-4 if causal else 0.
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    teacher.decoder.objbank_dec.zero_residual = True
    disabled = _g79_native_endpoints(teacher, (x, p))
    assert any(not torch.equal(a[1], b[1]) for a, b in zip(expected, disabled, strict=True))


def test_g79_banked_owner_isolation(g79_cpu_convolutions):
    from second_opt.vos.object_bank_v1 import ObjectBankState

    teacher, student = _g79_teacher("pos_drm_presence", True), tiny()
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=79)
    options = dict(writer_aux_weight=g.g59.WRITER_WEIGHT, fast=False, fused_writer=False)
    with g.install_g65_stage3_train_accel(teacher, student) as b:
        assert isinstance(b._lease, g._EndpointCapture)
        assert not isinstance(b._lease, (g.g61._Capture, g.g61.g57._Capture))
        # Bind G57 to the current source pin without changing its capture class.
        g57_build = g.g62._bind(g.g61.g57.build_pr2h_stage3_bridge,
                                verify_walnut_upstream_hashes=g.g61.verify_pr2i_upstream_hashes)
        for build in (g.g61.build_pr2i_stage3_bridge, g57_build):
            with pytest.raises(RuntimeError, match="close the active Stage-3 bridge"):
                build(teacher, student, **options)
        assert b._lease.teacher_chunk(x, p)[1] is None
    with g.g61.build_pr2i_stage3_bridge(teacher, student, **options) as stateful:
        with pytest.raises(RuntimeError, match="close the active Stage-3 bridge"):
            g.install_g65_stage3_train_accel(teacher, student)
        assert isinstance(stateful.teacher_chunk(x, p)[1], ObjectBankState)
    with g.install_g65_stage3_train_accel(teacher, student) as b:
        assert b._lease.teacher_chunk(x, p)[1] is None


@pytest.mark.parametrize("suffix", [True, False])
def test_g79_preinstalled_g71c(suffix, g79_cpu_convolutions):
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as ext

    teacher = _g79_teacher("decoder_compic2", True)
    x, p, _ = g.g62.procedural_batch(1, 64, 2, seed=79)
    with g.install_g65_stage3_train_accel(teacher, tiny()) as b:
        expected = _g79_native_endpoints(teacher, (x, p))
        with ext.install_g71c_g1_streaming(teacher, objbank_suffix=suffix):
            installed = teacher.forward
            with g._endpoint_suffix(teacher, (8, 16)) as active:
                assert active is suffix
            with patch.object(ext, "install_g71c_g1_streaming", side_effect=AssertionError):
                actual = list(b._targets(x, p, None))
            assert teacher.forward is installed
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_g79_banked_concurrent_targets(g79_cpu_convolutions):
    teacher, student = _g79_teacher("pos_drm_presence", True), tiny()
    x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=79)
    start = threading.Barrier(2)

    def run(bridge):
        start.wait(timeout=10)
        return bridge._targets(x, p, None)

    with (g.install_g65_stage3_train_accel(teacher, student) as first,
          g.install_g65_stage3_train_accel(teacher, student) as second,
          ThreadPoolExecutor(2) as workers):
        assert first._lease._lock is second._lease._lock
        a, b = workers.map(run, [first, second])
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert "forward" not in vars(teacher)


def test_g79_dynamic_ddp_single_writer():
    wrappers = []

    class Wrapper(torch.nn.Module):
        find_unused_parameters = False
        require_backward_grad_sync = True

        def __init__(self, module, *, process_group=None, static_graph=False):
            super().__init__()
            self.module = module
            self.process_group = process_group
            self.static_graph = static_graph
            wrappers.append(module)

    teacher, student = _g79_teacher("decoder_compic2", True), Wrapper(tiny())
    with patch.object(g, "DDP", Wrapper), patch.object(dist, "get_world_size", return_value=1):
        with g.install_g65_stage3_train_accel(teacher, student) as b:
            with pytest.raises(RuntimeError, match="dynamic DDP"):
                g.install_g65_stage3_train_accel(teacher, student)
            assert wrappers == [student.module, b.writer_aux.module]
        with g.install_g65_stage3_train_accel(teacher, student):
            assert len(wrappers) == 3


@pytest.mark.parametrize("setting", ["auto", 3, 4, 1])
def test_g79_invalid_layout_vote(setting):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=setting) as b:
        b.student.require_backward_grad_sync = True
        if setting == "auto":
            for invalid in (None, 0):
                with pytest.raises(ValueError, match="rollout_chunks"):
                    b._vote_layout("cpu", False, chunks=invalid)
        chunks = b._allowed_rollout_chunks[0]
        x, p, y = _g79_batch(64, chunks)[:3]
        invalid = x[:, :-1] if setting != "auto" else torch.cat((x, x[:, :1]), 1)
        with patch.object(g, "DDP", type(b.student)), patch.object(b, "_can_capture", return_value=False):
            with patch.object(dist, "all_reduce") as vote, pytest.raises(ValueError, match="expected frames"):
                b.train_step(invalid, p, target_masks=y, optimizer=None)
            vote.assert_called_once()
            packet = vote.call_args.args[0]
            assert packet[2] == 2

            def combine(local, **kw):
                torch.maximum(local, packet, out=local)

            with patch.object(dist, "all_reduce", combine), pytest.raises(ValueError, match="expected frames"):
                b.train_step(x, p, target_masks=y, optimizer=None)


def test_g79_dual_res_frozen_signature(simulated_capture, g79_cpu_convolutions):
    teacher = _g79_teacher("decoder_compic2", True)
    teacher.register_buffer("probe_buffer", torch.ones(2))
    head, corr = teacher.decoder.objbank_dec, teacher.decoder.iter_corr
    layer = head.w_mask_out
    batches = [_g79_batch(64, 3), _g79_batch(96, 4)]
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks="auto") as b:
        b._rollout_graph = True

        def signature(batch):
            return b._training_signature(batch, for_capture=True)

        def check(mutate):
            keys = list(map(signature, batches))
            assert all(keys)
            pairs = []
            for key in keys:
                b._select_graph(key)
                b._current.training = object()
                pairs.append(b._current)
            mutate()
            for batch, old in zip(batches, keys, strict=True):
                new = signature(batch)
                assert new and old != new and b._stale_rollouts(new)
            with patch.object(b, "_can_capture", return_value=True), patch.object(
                    b, "_update", return_value=(torch.zeros(len(g._FIELDS)), None)):
                b.train_step(*batches[0][:2], target_masks=batches[0].target_masks, optimizer=None)
            assert not b._training_plans and all(pair.training is None for pair in pairs)

        check(lambda: layer.weight.copy_(layer.weight + 1))
        check(lambda: setattr(layer, "weight", torch.nn.Parameter(layer.weight.clone(), requires_grad=False)))
        check(lambda: teacher.load_state_dict(teacher.state_dict()))
        check(lambda: teacher.probe_buffer.add_(1))
        check(lambda: setattr(head, "zero_residual", not head.zero_residual))
        check(lambda: setattr(corr, "ic2_causal_proto", not corr.ic2_causal_proto))
        check(lambda: setattr(teacher.config, "dustbin_ref_tokens", 301))
        key = signature(batches[0])
        teacher._last_mid_tap = teacher.mid_corr_block._pre_occ_last = torch.rand(2)
        assert key == signature(batches[0])
        with torch.inference_mode():
            teacher.probe_buffer = torch.ones(2)
        assert signature(batches[0]) is None


@pytest.mark.parametrize("fail", [False, True])
def test_g79_plan_table_lifetime_and_failure_cleanup(fail, simulated_capture, monkeypatch, g79_cpu_convolutions):
    from second_opt.vos import hyena_nd as hyena

    for name in ("_W10_DFT1D_TABLE_CACHE", "_W10_PHASE_TABLE_CACHE"):
        monkeypatch.setattr(hyena, name, {})
    device = torch.device("cpu")
    g29 = g.g63a._providers().g29
    baseline = _g79_side()
    refs = []
    kernel = torch.rand(3)
    counts = None

    @contextmanager
    def engines(model, size, stages, pins, calls):
        nonlocal counts
        counts = calls
        if fail:
            g29._register_eval_kf_side(kernel, torch.ones(1), torch.ones(1), 64)
            pins.append({"filters": (kernel,)})
        yield

    def record(*args):
        table = hyena._w10_get_1d_dft_tables(8, 1, 16, 0, device)
        refs.append(weakref.ref(next(iter(table.values()))))
        counts["g26_qkv"] += 0 if fail else 8
        return ()

    with (g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b,
          patch.object(torch.cuda, "default_stream"), patch.object(torch.cuda, "stream"),
          patch.object(torch, "autocast"), patch.object(g, "_capture_graph"),
          patch.object(g, "_teacher_engines_eligible", return_value=True),
          patch.object(g.g63a, "_engines", engines), patch.object(g, "_pair", record)):
        def build():
            return g._Plan(tiny(False).eval(), (torch.rand(1, 512),), "bf16_exact", pool=b._shared_pool())

        if fail:
            with pytest.raises(RuntimeError, match="incomplete teacher engines") as error:
                build()
            assert error.value.__traceback__ and set(g29._EVAL_KF_TC_SIDE) == baseline
            return
        b._manual.teacher = plan = build()
        _churn_hyena_tables(hyena, device)
        assert len(refs) == 2 and refs[0]() is refs[1]() and refs[0]() is not None
        assert any(refs[0]() is t for t in plan.pins)
        b._drop_graph()
        assert not plan.pins and refs[0]() is None


def test_g79_bf16_exact_suppresses_global_student_fft(monkeypatch):
    g29 = g.g63a._providers().g29
    monkeypatch.setattr(g29, "_HYENA_GLOBAL_REFS", [1])
    previous = g29._hyena_caller_in_scope
    teacher = ProbeTeacher()
    seen = []

    def observe(*args):
        seen.append((g29._TLS.active_g29_teacher_v2.enable_hyena_tc_fft_eval, g29._hyena_caller_in_scope()))

    with g.install_g65_stage3_train_accel(teacher, tiny()) as b, teacher.register_forward_pre_hook(observe):
        x, p, _ = g.g62.procedural_batch(1, 64, 1, seed=79)
        b._targets(x, p, None)
    assert seen == [(False, False)] * 2
    assert g29._hyena_caller_in_scope is previous and previous()


def _g79_engine_teacher():
    from second_opt.vos import models

    with torch.device("meta"):
        config = replace(tiny(False).config, layer_pattern=tuple("HHAAHHAA"), n_layers=8,
                         d_model=2048, head_dim=128, asym_kv_pool=True, kernel_groups=16,
                         num_registers=4, delta_num_anchors=4, spatial_temporal_mode="2d_plus_1d_bidir")
        return models.CorrHyena4DV3(config).eval()


def test_g79_teacher_engine_prerequisites():
    teacher = _g79_engine_teacher()
    h, a = teacher.blocks[0].mixer, teacher.blocks[2].mixer
    assert g._teacher_engines_eligible(teacher)
    for obj, name, bad in (
        (teacher.blocks[1], "causal_temporal", True), (h, "_eval_filter_cache_enabled", False),
        (h, "film_mode", "other"), (a, "asym_kv_pool", False), (a, "asym_kv_stride", 1),
        (a, "asym_kv_topk_k", 4), (a, "enable_gqa", True), (a, "head_dim", 64),
        (a, "is_causal", True), (a, "_sdpa_override", object()), (a, "_run_sdpa", object()),
        (teacher.blocks[2], "_run_norm1_qkv_pending", object()),
    ):
        with patch.object(obj, name, bad, create=True):
            assert not g._teacher_engines_eligible(teacher), name
    for layer in (a.wq, a.wk, a.wv):
        with patch.object(layer, "bias", torch.nn.Parameter(torch.ones(1))):
            assert not g._teacher_engines_eligible(teacher)
    with patch.object(a, "use_fp8_sdpa", True), patch.object(a, "_frozen_teacher_fp8_eval", True, create=True):
        assert not g._teacher_engines_eligible(teacher)


def test_g79_bank_free_single_load(tmp_path):
    from second_opt.vos import models, self_kd

    teacher = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(1)) for _ in range(366))
    state = {"module." + k: torch.ones_like(v) for k, v in teacher.state_dict().items()}
    ckpt = dict(model_preset="test", model_config={}, ema_state_dict=state,
                rgb_norm=g.g62.RGB_NORM, router_rev=g.g62.ROUTER_REV)
    with (patch.object(torch, "load", return_value=ckpt) as load,
          patch.object(self_kd, "validate_cleanroom_teacher_source",
                       wraps=self_kd.validate_cleanroom_teacher_source) as validate,
          patch.object(models, "build_vos_model", return_value=teacher)):
        path = tmp_path / "soup.pt"
        assert g._load_frozen_teacher(path, "cpu", allow_live_repo=True) is teacher
        load.assert_called_once_with(path, map_location="cpu", weights_only=True, mmap=True)
        assert [call.args for call in validate.call_args_list] == [(path,), (path, ckpt)]
        assert not teacher.training and all(not p.requires_grad and p.item() == 1 for p in teacher)
        state.popitem()
        with pytest.raises(ValueError, match="366"):
            g._load_frozen_teacher(path, "cpu", allow_live_repo=True)


@pytest.mark.parametrize("precision", ["bf16_exact", "fp8_fast"])
def test_g79_unsupported_teacher_runs_eager(precision):
    teacher = _RolloutTeacher()  # Width alone must never authorize Soup7 engines.
    frames = torch.zeros(1).expand(1, 48, 3, 512, 512)
    prompt = torch.ones(1, 1, 512, 512)
    with (g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=3, teacher_mode=precision) as b,
          patch.object(g, "_sm103", return_value=True),
          patch.object(torch, "is_autocast_enabled", return_value=True),
          patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16),
          patch.object(g.g63a, "_engines", side_effect=AssertionError),
          patch.object(g, "_Plan", side_effect=AssertionError)):
        b.accelerated = b.cuda_graph = True
        assert not b._can_capture(frames, True, True, 1.)
        assert not b._rollout_fp8(frames)
        windows = b._cached_rollout_targets(frames, prompt, None, [])
        assert len(windows) == 3 and b.stats["prefix_calls"] == 6
        assert b.stats["captures"] == b.stats["replays"] == 0


@pytest.mark.skipif(not g.SOUP7.is_file(), reason="requires the real Soup7 checkpoint")
def test_g79_soup7_private_rng_and_all_buffers(g79_cpu_convolutions):
    from second_opt.vos import models

    reference = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, "cpu")
    build = models.build_vos_model
    expected_rng = torch.Generator().set_state(torch.get_rng_state())
    expected = torch.rand(3, generator=expected_rng)
    with ThreadPoolExecutor(max_workers=1) as worker:
        def construct(*args, **kwargs):
            # A fork_rng around construction would undo exactly this draw.
            drawn = worker.submit(torch.rand, 3).result(timeout=10)
            assert torch.equal(drawn, expected)
            return build(*args, **kwargs)

        with patch.object(models, "build_vos_model", construct):
            teacher = g._load_frozen_teacher(g.SOUP7, "cpu", allow_live_repo=True)
    assert torch.equal(torch.get_rng_state(), expected_rng.get_state())
    for method in ("named_parameters", "named_buffers"):
        actual = dict(getattr(teacher, method)())
        native = dict(getattr(reference, method)())
        assert actual.keys() == native.keys()
        for name, value in native.items():
            assert actual[name].dtype == value.dtype and torch.equal(actual[name], value), name
    assert g._teacher_engines_eligible(teacher, size=512)


@pytest.mark.parametrize("method", ["forward", "__call__", "_call_impl"])
def test_g79_preimport_teacher_dispatch_override(method):
    script = """
from functools import wraps
import sys
import torch.nn as nn

name = sys.argv[1]
cls = nn.Linear if name == "forward" else nn.Module
original = getattr(cls, name)

@wraps(original)
def override(self, *args, **kwargs):
    result = original(self, *args, **kwargs)
    return -result if type(self) is nn.Linear else result

setattr(cls, name, override)
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g65_pr2i_g62_stage3_train_accel_sm103 import (
    g, _g79_engine_teacher, ProbeTeacher, tiny,
)
assert override in (g._NATIVE_LINEAR_FORWARD, g._NATIVE_MODULE_CALL, g._NATIVE_CALL_IMPL)
assert not g._teacher_engines_eligible(_g79_engine_teacher())
with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge:
    assert bridge._module_signature(teacher_only=True, for_capture=True) is None
"""
    subprocess.run([sys.executable, "-c", script, method], check=True, timeout=90,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                            PYTHONPATH=os.pathsep.join([str(_SRC), *sys.path])))


@pytest.mark.parametrize("method", ["forward", "__call__", "_call_impl"])
def test_g79_teacher_dispatch_descriptor(method):
    teacher = _g79_engine_teacher()
    cls = torch.nn.Linear if method == "forward" else torch.nn.Module
    original = inspect.getattr_static(cls, method)
    projection = torch.nn.Linear(2, 1)
    x = torch.ones(1, 2)
    expected = projection(x)

    class Override:
        def __get__(self, obj, owner):
            if obj is None:
                return original

            def wrapped(*args, **kwargs):
                result = original(obj, *args, **kwargs)
                return -result if obj is projection else result

            return wrapped

    with (g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as bridge,
          patch.object(bridge, "teacher", teacher)):
        assert g._teacher_engines_eligible(teacher)
        signature = bridge._module_signature(teacher_only=True, for_capture=True)
        assert signature is not None
        with patch.object(cls, method, Override()):
            assert getattr(cls, method) is original
            assert torch.equal(projection(x), -expected)
            assert not g._teacher_engines_eligible(teacher)
            assert bridge._module_signature(teacher_only=True) != signature
            assert bridge._module_signature(teacher_only=True, for_capture=True) is None
        assert bridge._module_signature(teacher_only=True, for_capture=True) == signature


def test_g79_engine_geometry_and_overrides():
    from second_opt.vos.attention_3d import FlashAttention3D

    teacher = _g79_engine_teacher()
    block = teacher.blocks[2]
    mx = block.mixer
    assert g._teacher_engines_eligible(teacher, size=512)
    with torch.device("meta"):
        narrow = FlashAttention3D(2048, n_heads=8, head_dim=128, asym_kv_pool=True)
    assert narrow.wq.out_features == 1024
    with patch.object(block, "mixer", narrow):
        assert not g._teacher_engines_eligible(teacher)
    with patch.object(mx, "asym_kv_min_hw", 64):
        assert not g._teacher_engines_eligible(teacher, size=512)
        assert g._teacher_engines_eligible(teacher, size=1024)
    assert not g._teacher_engines_eligible(teacher, size=512, t_len=1)
    with patch.object(teacher, "registers", None):
        assert not g._teacher_engines_eligible(teacher)
    for layer in (mx.wq, mx.wk, mx.wv, mx.wo):
        for name in ("in_features", "out_features"):
            with patch.object(layer, name, 1024):
                assert not g._teacher_engines_eligible(teacher)
    for cls in (torch.nn.Linear, type(block), type(mx)):
        for name in ("__call__", "_call_impl"):
            with patch.object(cls, name, lambda *args: None):
                assert not g._teacher_engines_eligible(teacher)
    with patch.object(torch.nn.Linear, "forward", lambda *args: None):
        assert not g._teacher_engines_eligible(teacher)
    for module in (block, mx, teacher.blocks[0].mixer, mx.wq):
        for name in ("forward", "_call_impl"):
            with patch.object(module, name, lambda *args: None):
                assert not g._teacher_engines_eligible(teacher)
        for register in (module.register_forward_pre_hook, module.register_full_backward_hook,
                         module.register_full_backward_pre_hook):
            with register(lambda *args: None):
                assert not g._teacher_engines_eligible(teacher)


@pytest.mark.parametrize("concurrent", [False, True])
def test_g79_plan_private_rope_lifetime(concurrent, simulated_capture, g79_cpu_convolutions):
    teacher = _g79_engine_teacher()
    mixers = [block.mixer for block in teacher.blocks if block.kind == "A"]
    source = [(mx._rope_tables, mx._asym_rope_tables) for mx in mixers]
    coords = teacher.anchor_cv_in._coord_cache
    refs, coord_refs = [], []
    counts = None
    native_engines = g.g63a._engines

    @contextmanager
    def engines(model, size, stages, pins, calls):
        nonlocal counts
        counts = calls
        with native_engines(model, size, stages, pins, calls):
            yield

    def refresh():
        from second_opt.vos.attention_3d import set_fov_norm_rope

        mx = mixers[0]
        assert set_fov_norm_rope(teacher, mx._fov_norm_rope, mx._rope_ref_hw) >= len(mixers)
        for mx, (regular, asym) in zip(mixers, source, strict=True):
            assert mx._rope_tables is regular and mx._asym_rope_tables is asym

    @contextmanager
    def capture(*args, **kwargs):
        yield
        if concurrent:
            # Overlap the exit of the capture context, while engines are installed.
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(refresh).result(timeout=10)
            assert all(ref() is not None for ref in refs + coord_refs)

    def record(model, frames):
        for block in model.blocks:
            if block.kind == "A":
                mx = block.mixer
                for get in (mx._get_rope, mx._get_asym_kv_rope):
                    refs.extend(weakref.ref(t) for t in get((2, 4, 4), frames.device))
        coord_refs.append(weakref.ref(model.anchor_cv_in._get_coords(4, 4, frames.device)))
        counts["g26_qkv"] += 8
        return ()

    with (g.install_g65_stage3_train_accel(ProbeTeacher(), tiny()) as b,
          patch.object(torch.cuda, "default_stream"), patch.object(torch.cuda, "stream"),
          patch.object(torch, "autocast"), patch.object(g, "_capture_graph", capture),
          patch.object(g.g63a, "_engines", engines), patch.object(g, "_pair", record)):
        b._manual.teacher = plan = g._Plan(teacher, (torch.rand(1, 512),), "bf16_exact", pool=b._shared_pool())
        assert teacher.anchor_cv_in._coord_cache is coords and not coords
        assert plan.packed.anchor_cv_in._coord_cache
        assert plan.packed.blocks[2].mixer.wq.weight is mixers[0].wq.weight
        assert len(coord_refs) == 2
        assert len(refs) == 2 * len(mixers) * 4
        assert len({id(ref()) for ref in refs}) == 16
        for path, module in teacher.named_modules():
            for name in g._RUNTIME_CACHE_DICTS:
                if isinstance(vars(module).get(name), dict):
                    assert getattr(plan.packed.get_submodule(path), name) is not getattr(module, name)
        for mx, (regular, asym) in zip(mixers, source, strict=True):
            assert mx._rope_tables is regular and mx._asym_rope_tables is asym
            assert not regular and not asym
            mx._get_asym_kv_rope((2, 4, 4), torch.device("cpu"))
            mx.set_fov_norm_rope(mx._fov_norm_rope, mx._rope_ref_hw)
            assert not asym
        if concurrent:
            # Even clearing the private dictionaries must not release the leaves.
            for block in plan.packed.blocks:
                if block.kind == "A":
                    assert block.mixer._rope_tables and block.mixer._asym_rope_tables
                    block.mixer._rope_tables.clear()
                    block.mixer._asym_rope_tables.clear()
            plan.packed.anchor_cv_in._coord_cache.clear()
        gc.collect()
        assert all(ref() is not None for ref in refs + coord_refs)
        b._drop_graph()
        assert not plan.pins and all(ref() is None for ref in refs + coord_refs)


@pytest.mark.parametrize("dispatch", ["hook", "class_call"])
def test_g79_eager_projection_hook_matches_native(dispatch, g79_cpu_convolutions):
    from second_opt.vos.attention_3d import FlashAttention3D

    teacher = _g79_engine_teacher()
    mx = FlashAttention3D(2048, asym_kv_pool=True, asym_kv_min_hw=4, default_grid_thw=None).eval()
    teacher.blocks[2].mixer = mx
    tokens = torch.randn(1, 136, 2048)
    calls = []

    def change_query(module, inputs, output):
        calls.append(module)
        return -output

    native_call = torch.nn.Linear.__call__

    def override(module, *args, **kwargs):
        output = native_call(module, *args, **kwargs)
        return change_query(module, args, output) if module is mx.wq else output

    def pair(model, *inputs):
        output = model.blocks[2].mixer(tokens, grid_thw=(2, 8, 8), n_prefix_tokens=8)
        return ((output, output.mean(-1)),) * 2

    frames = torch.zeros(1).expand(1, 16, 3, 512, 512)
    prompt = torch.ones(1, 1, 512, 512)
    assert g._teacher_engines_eligible(teacher, size=512)
    with (g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), teacher_mode="fp8_fast") as b,
          patch.object(b, "teacher", teacher), torch.no_grad(), patch.object(g, "_pair", pair),
          patch.object(g, "_sm103", return_value=True),
          patch.object(g.g63a, "_engines", side_effect=AssertionError("bypassed projection hook")),
          patch.object(torch, "is_autocast_enabled", return_value=True),
          patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16)):
        b.accelerated, b.cuda_graph = True, False
        unhooked = pair(teacher)
        assert b._rollout_fp8(frames)
        signature = b._module_signature(teacher_only=True)
        with (mx.wq.register_forward_hook(change_query) if dispatch == "hook"
              else patch.object(torch.nn.Linear, "__call__", override)):
            assert b._module_signature(teacher_only=True) != signature
            assert not g._teacher_engines_eligible(teacher, size=512)
            assert not b._rollout_fp8(frames)
            expected = pair(teacher)
            assert calls == [mx.wq] and not torch.equal(expected[0][0], unhooked[0][0])
            calls.clear()
            actual = b._targets(frames, prompt, None)
            assert calls == [mx.wq]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("squeeze", [True, False])
def test_g79_single_object_train_step(squeeze, g79_cpu_convolutions):
    x, prompt, target = g.g62.procedural_batch(1, 64, 1, seed=79)
    x, target = (value.repeat(1, 3, 1, 1, 1) for value in (x, target))
    objects = torch.ones(1, dtype=torch.bool)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks="auto") as bridge:
        opt = torch.optim.SGD(bridge.trainable_parameters(), lr=0.)
        result = bridge.train_step(x, prompt[:, 0] if squeeze else prompt, target_masks=target,
                                   valid_objects=objects, optimizer=opt)
        assert torch.isfinite(result["loss"]) and not result["step_vetoed"]
        assert bridge.stats["rollout_chunks"] == 3


@pytest.mark.parametrize("chunks", [1, 3])
def test_g79_numeric_mask_train_step(chunks, g79_cpu_convolutions):
    x, prompt, target = _g79_batch(64, chunks)[:3]
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    valid[:, 3::8] = False
    void = torch.tensor([[.25, .5, .75, math.nan]]).repeat(1, 4 * chunks)
    vanished = torch.zeros_like(valid)
    vanished[:, 5::8] = True
    canonical = dict(prompt=prompt.float(), valid_objects=torch.tensor([[True, False]]),
                     target_masks=target, valid_frame_mask=valid, target_vanished=vanished,
                     unknown_void_frames=~void.isfinite() | (void > .5))
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks=chunks) as bridge:
        opt = torch.optim.SGD(bridge.trainable_parameters(), lr=0.)
        rng = torch.get_rng_state()

        def loss(**changes):
            torch.set_rng_state(rng)
            result = bridge.train_step(x, optimizer=opt, **(canonical | changes))
            assert torch.isfinite(result["loss"]) and not result["step_vetoed"]
            return result["loss"]

        expected = loss()
        for name in ("prompt", "valid_objects", "valid_frame_mask", "unknown_void_frames"):
            numeric = void if name == "unknown_void_frames" else canonical[name].byte()
            torch.testing.assert_close(loss(**{name: numeric}), expected, rtol=0, atol=0)
        fp64 = {name: value.double() for name, value in canonical.items()}
        fp64.update(unknown_void_frames=void.double(), context_frame_mask=torch.ones_like(valid).double(),
                    label_valid_mask=valid.double(), supervise_frame_mask=valid.double())
        torch.testing.assert_close(loss(**fp64), expected, rtol=0, atol=0)


_G79_FRAME_MASKS = ("valid_frame_mask", "context_frame_mask", "label_valid_mask",
                    "supervise_frame_mask", "unknown_void_frames", "target_vanished")


def _g79_layout_batch(size):
    frames = torch.randn(1, 48, 3, size, size, generator=torch.Generator().manual_seed(79))
    target = (frames[:, :, :2] > 0).transpose(1, 2).contiguous()
    return dict(frames=frames, prompt=target[:, :, 0].float(), target_masks=target,
                valid_objects=torch.ones(1, 2, dtype=torch.bool),
                valid_frame_mask=torch.ones(1, 48, dtype=torch.bool))


def test_g79_minimum_layout_train_step(g79_cpu_convolutions):
    with g.install_g65_stage3_train_accel(ProbeTeacher(), tiny(), rollout_chunks="auto") as bridge:
        opt = torch.optim.SGD(bridge.trainable_parameters(), lr=0.)
        result = bridge.train_step(**_g79_layout_batch(16), optimizer=opt)
        assert torch.isfinite(result["loss"]) and not result["step_vetoed"]


@pytest.mark.parametrize("defect", [
    "channels", "prompt", "time", "integer", "objects", "non_tensor", *_G79_FRAME_MASKS,
    "integer_void", "prompt_device", "sparse_rgb", "frames_device", "target_device", "objects_device",
    "sparse_prompt", "sparse_objects", "sparse_target", "mask_device", "mask_dtype", "non_tensor_mask",
    "ignore", "distractor", "weights", "hard", "fp64_rgb", "fp8_rgb", "fp8_prompt",
    "uint16_targets", "fp8_targets", "fp16_cpu_rgb", "bf16_cpu_rgb",
    "float4_weights", "uint4_weights", "fp8_weights", "uint16_weights", "complex_weights", "size8", "size15",
])
def test_g79_two_rank_invalid_layout(defect):
    from torch.testing._internal.distributed.multi_threaded_pg import ProcessLocalGroup

    class Group(ProcessLocalGroup):
        pg_name = "g79_layout"

        def allreduce(self, tensors, opts):
            self.local_dirty = int(tensors[0][2])
            result = super().allreduce(tensors, opts)
            self.collective_dirty = int(tensors[0][2])
            return result

    valid = _g79_layout_batch(16)
    frames, prompt = valid["frames"], valid["prompt"]
    target, objects = valid["target_masks"], valid["valid_objects"]
    invalid = dict(channels=dict(frames=frames[:, :, :2]), prompt=dict(prompt=prompt[..., :-1]),
                   time=dict(target_masks=target[:, :, :-1]), integer=dict(frames=frames.int()),
                   objects=dict(valid_objects=objects.long()), non_tensor=dict(frames=None),
                   fp64_rgb=dict(frames=frames.double()), fp8_rgb=dict(frames=frames.to(torch.float8_e4m3fn)),
                   fp16_cpu_rgb=dict(frames=frames.half()), bf16_cpu_rgb=dict(frames=frames.bfloat16()),
                   fp8_prompt=dict(prompt=prompt.to(torch.float8_e4m3fn)),
                   uint16_targets=dict(target_masks=target.to(torch.uint16)),
                   fp8_targets=dict(target_masks=target.to(torch.float8_e4m3fn)),
                   size8=_g79_layout_batch(8), size15=_g79_layout_batch(15),
                   float4_weights=dict(sample_weights=torch.empty(1, dtype=torch.float4_e2m1fn_x2)),
                   uint4_weights=dict(sample_weights=torch.empty(1, dtype=torch.uint4)),
                   fp8_weights=dict(sample_weights=torch.empty(1, dtype=torch.float8_e4m3fn)),
                   uint16_weights=dict(sample_weights=torch.empty(1, dtype=torch.uint16)),
                   complex_weights=dict(sample_weights=torch.empty(1, dtype=torch.complex64)),
                   integer_void=dict(unknown_void_frames=torch.zeros(1, 48, dtype=torch.int64)),
                   prompt_device=dict(prompt=prompt.to("meta")), sparse_rgb=dict(frames=frames.to_sparse()),
                   frames_device={name: x.to("meta") for name, x in valid.items()},
                   target_device=dict(target_masks=target.to("meta")),
                   objects_device=dict(valid_objects=objects.to("meta")),
                   sparse_prompt=dict(prompt=prompt[:, 0].to_sparse()),
                   sparse_objects=dict(valid_objects=objects.to_sparse()),
                   sparse_target=dict(target_masks=target.to_sparse()),
                   mask_device=dict(valid_frame_mask=torch.ones(1, 48, device="meta", dtype=torch.bool)),
                   mask_dtype=dict(context_frame_mask=torch.ones(1, 48, dtype=torch.int32)),
                   non_tensor_mask=dict(label_valid_mask=[]),
                   ignore=dict(ignore_pixel_mask=target[:, :-1]), distractor=dict(distractor_mask=target[:, :-1]),
                   weights=dict(sample_weights=torch.ones(2)), hard=dict(hard_gt_only=torch.ones(1)))
    invalid.update({name: {name: torch.ones(1, 47, dtype=torch.bool)} for name in _G79_FRAME_MASKS})

    def run(rank):
        bridge = bridges[rank]
        bridge._group = Group(rank, 2)
        batch = valid if rank == 0 else dict(valid, **invalid[defect])
        with patch.object(bridge, "_vote_layout", wraps=bridge._vote_layout) as vote:
            with pytest.raises(ValueError, match="every rank"):
                bridge.train_step(**batch, optimizer=None)
            vote.assert_called_once()
            assert bool(vote.call_args.kwargs["layout_error"]) == bool(rank)
            assert bridge._group.local_dirty == 2 * rank
            assert bridge._group.collective_dirty == 2

    with ExitStack() as stack:
        bridges = [stack.enter_context(g.install_g65_stage3_train_accel(
            ProbeTeacher(), tiny(), rollout_chunks="auto")) for _ in range(2)]
        for bridge in bridges:
            bridge.student.require_backward_grad_sync = True
            stack.enter_context(patch.object(bridge, "_rollout_step", side_effect=AssertionError("advanced")))
        stack.enter_context(patch.object(g, "DDP", type(bridges[0].student)))
        stack.enter_context(patch.object(g._TrainBatch, "__new__", side_effect=AssertionError("built before vote")))
        stack.callback(ProcessLocalGroup.reset)
        with ThreadPoolExecutor(max_workers=2) as workers:
            results = [workers.submit(run, rank) for rank in range(2)]
            try:
                for future in results:
                    future.result(timeout=10)
            except BaseException as error:
                ProcessLocalGroup.exception_handle(error)
                raise


def test_g79_frame_guards_before_capture_and_fp8():
    with (g.install_g65_stage3_train_accel(_RolloutTeacher(), tiny(), rollout_chunks=3,
                                          teacher_mode="fp8_fast") as b,
          patch.object(g, "_teacher_engines_eligible", return_value=True),
          patch.object(g, "_sm103", return_value=True),
          patch.object(torch, "is_autocast_enabled", return_value=True),
          patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16)):
        b.cuda_graph = b._rollout_graph = True
        frames = torch.empty(1, 48, 3, 512, 512, device="meta")
        assert b._can_capture(frames, True, True, 1.) and b._rollout_fp8(frames)
        for bad in (None, frames[:0], frames.int(), frames[:, :, :2], frames[:, :-1], frames[..., :-1]):
            assert not b._can_capture(bad, True, True, 1.)
            assert not b._rollout_fp8(bad)


_G80_VALID = torch.tensor([[True, True, True], [True, True, False],
                           [True, False, False], [False, False, False]])


@pytest.mark.parametrize("chunks", [1, 3, 4])
def test_g80_k3_prepare_chunk(chunks):
    frames = torch.zeros(4, 16*chunks, 3, 6, 8)
    frames[1, -2, 0, 0, 0] = math.nan
    prompt = torch.zeros(4, 3, 6, 8)
    for k in range(3):
        prompt[:, k, :, k] = 1.
    ignore = torch.zeros(4, 16*chunks, 3, 6, 8, dtype=torch.bool)
    ignore[1, 0, 2] = True
    x, p, valid, context = g._prepare_chunk(
        frames, prompt, valid_objects=_G80_VALID, ignore_pixel_mask=ignore,
        rollout_chunks=1 if chunks == 1 else (3, 4))
    assert torch.equal(valid, _G80_VALID)
    assert torch.equal(p, prompt * valid[..., None, None])
    assert x.isfinite().all() and (~context).nonzero().tolist() == [[1, 16*chunks-2], [1, 16*chunks-1]]


@pytest.mark.parametrize("mode", ["none", "pos_drm_presence", "decoder_compic2"])
@pytest.mark.parametrize("chunks", [1, 3], ids=["T16", "T48"])
def test_g80_k3_teacher_padding_parity(mode, chunks, g79_cpu_convolutions):
    from second_opt.vos.models import CorrHyena4DV3

    cfg = replace(tiny(False).config, use_multi_obj_idbank=True, multi_obj_k_train=3,
                  num_registers=4, delta_num_anchors=4, objbank_mode=mode,
                  objbank_dim=16, objbank_num_parts=2, objbank_v11_gates=True, vis_pre_head=True)
    teacher = CorrHyena4DV3(cfg)
    x = torch.randn(1, 16*chunks, 3, 64, 64)
    prompt = torch.zeros(1, 3, 64, 64)
    prompt[:, 0, 12:36, 16:40] = 1.
    valid = torch.tensor([[True, False, False]])
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks) as b:
        assert not b._lease._teacher_single_object
        for start in range(0, x.size(1), 16):
            # The first chunk uses _targets, continuations use _window_rows.
            ref = b._window_targets(x, prompt[:, :1], valid[:, :1], start)
            padded = b._window_targets(x, prompt, valid, start)
            assert len(ref) == len(padded) == 2
            for (mask, occ), (ref_mask, ref_occ) in zip(padded, ref):
                torch.testing.assert_close(mask[:, 0], ref_mask[:, 0], atol=1e-6, rtol=0.)
                torch.testing.assert_close(occ[:, 0], ref_occ[:, 0], atol=1e-6, rtol=0.)


def test_g80_k3_single_object_teacher_padding(g79_cpu_convolutions):
    teacher = ProbeTeacher()
    x = torch.randn(1, 48, 3, 64, 64)
    prompt = torch.zeros(1, 3, 64, 64)
    prompt[:, 0, 12:36, 16:40] = 1.
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=3) as b:
        assert b._lease._teacher_single_object
        b._cached_rollout_targets(x, prompt, torch.tensor([[True, False, False]]), pins=None)
        assert teacher.objects == [None] * 6
        for rgb, _ in teacher.calls:
            assert torch.equal(rgb, rgb[:1].expand_as(rgb))


def test_g80_k3_soft_freeze_mid_occ():
    values = torch.arange(48.).view(12, 4).requires_grad_()

    class Mid(torch.nn.Module):
        def forward(self, x, prompt_mask, *, valid_objects=None):
            return {"occ_logit_mid": values}

    mid = g.types.MethodType(g._mid_occ_reduce_forward, Mid())
    x, p = torch.zeros(4, 4, 2, 2, 8), torch.zeros(4, 3, 2, 2)
    assert torch.equal(mid(x, p)["occ_logit_mid"], values[1::3])
    actual = mid(x, p, valid_objects=_G80_VALID)["occ_logit_mid"]
    expected = torch.stack((values[1], (values[3]+values[4])/2, values[6], torch.zeros(4)))
    assert torch.equal(actual, expected)
    actual.sum().backward()
    weights = _G80_VALID / _G80_VALID.sum(1, keepdim=True).clamp_min(1)
    assert torch.equal(values.grad, weights.flatten()[:, None].expand_as(values))


def test_g80_k3_endpoint_padding_and_void():
    mask = torch.zeros(4, 16, 3, 4, 4, requires_grad=True)
    occ = torch.zeros(4, 16, 3, requires_grad=True)
    tm = torch.full_like(mask[:, 7::8], 6.)
    tm[:, 1] = -6.
    labels = torch.ones(4, 16, dtype=torch.bool)
    labels[:, 7] = False
    ignore = (~_G80_VALID)[:, None, :, None, None].expand_as(mask).clone()
    ignore[0, 7, 2, 0, 0] = True  # A real sibling void vetoes the whole sparse endpoint.
    kd = g._endpoint_kd(mask, occ, tm, tm[..., 0, 0], torch.zeros_like(mask),
                        valid_objects=_G80_VALID, label_valid_mask=labels, ignore_pixel_mask=ignore,
                        unlabeled_kd_gate=True, absent_mask_kl_weight=.4)
    expected = _G80_VALID[:, None].expand(-1, 2, -1).clone()
    expected[0, 0] = False
    assert torch.equal(kd.mask_gate, expected) and torch.equal(kd.occ_gate, expected)
    ds, do = torch.autograd.grad(kd.loss, (mask, occ))
    assert torch.equal(ds[:, 7::8].ne(0).any((-2, -1)), expected)
    assert torch.equal(do[:, 7::8].ne(0), expected)


def test_g80_k3_trainable_ablations_and_competition(g79_cpu_convolutions):
    raw = _g79_cpu_student()
    # Open the zero-initialized refiner gates so the sink receives a gradient.
    with torch.no_grad():
        raw.qm_refiner.out_gate.fill_(.1)
        raw.qm_refiner.delta_gates.fill_(.1)
    x = torch.randn(2, 16, 3, 64, 64)
    y = torch.zeros_like(x, dtype=torch.bool)
    for k in range(3):
        y[:, :, k, 12:36, 16*k:16*k+12] = True
    valid = _G80_VALID[:2]
    y[:, 15] = False
    dist = torch.ones_like(y[:, :, :1])
    negative = (torch.full((2, 3, 64, 64), -6.), torch.full((2, 3), -6.))
    targets = ((y[:, 7].float()*12-6, -negative[1]), negative)
    with g.install_g65_stage3_train_accel(ProbeTeacher(), raw, **_G79_OPTIONS,
            absent_mask_kl_weight=.4, distractor_compete_weight=.25) as b:
        assert g.g63b._dustbin_policy(raw) == dict(scale_norm_dustbin=True, dustbin_ref_tokens=4096)
        assert b.q4.mo_compete_weight > 0
        out = g._Call(b, targets)(x, y[:, 0].float(), target_masks=y, valid_objects=valid, distractor_mask=dist)
        assert out.loss.isfinite() and out.kd_loss > 0
        assert torch.equal(out.endpoints.mask_gate, valid[:, None].expand(-1, 2, -1))
        out.mask_logits.retain_grad()
        out.occ_logits.retain_grad()
        out.loss.backward()
        for logits in (out.mask_logits, out.occ_logits):
            grad = logits.grad.transpose(1, 2).flatten(2)
            assert grad.isfinite().all() and torch.equal(grad.ne(0).any(-1), valid)
        for name in g._ABLATION_KEYS:
            parameter = raw.get_parameter(name)
            assert parameter.requires_grad and parameter.grad.isfinite().all() and parameter.grad.any()


@pytest.mark.parametrize("batch,chunks", [(1, 4), (2, 3), (3, 3)])
def test_g80_k3_teacher_expansion(batch, chunks):
    t = chunks * 16
    x = torch.arange(batch*t).float().view(batch, t, 1, 1, 1).expand(-1, -1, 3, 4, 4)
    prompt = torch.eye(4)[:3, None].expand(3, 4, 4).repeat(batch, 1, 1, 1)
    valid = _G80_VALID[:batch]
    prepared = prompt * valid[..., None, None]

    class Teacher(_RolloutTeacher):
        def forward(self, x, prompt, *, query_only_last_n, cached_rgb_stem=None):
            assert torch.equal(cached_rgb_stem["f2_rgb"], x[:, -1:, :1, :1, :1])
            assert torch.equal(prompt, prepared.flatten(0, 1)[:, None])
            return super().forward(x, prompt, query_only_last_n=query_only_last_n)

    teacher = Teacher()
    stems = teacher.encode_rgb_stem_2d(x)
    suffix = {"f2_rgb": stems["f2_rgb"][:, 7::8]}
    with g.install_g65_stage3_train_accel(teacher, tiny(), teacher_window=24, rollout_chunks="auto") as b:
        pairs = [g._prefix_pair(teacher, x[:, :16], prompt, valid, True)]
        for start in range(16, t, 16):
            pairs.append(b._window_rows(x, prepared, valid, start, suffix, True))
        for i, (mask, occ) in enumerate(pair for chunk in pairs for pair in chunk):
            expected = x[:, 8*i+7, :1] + prepared
            assert torch.equal(mask, expected) and torch.equal(occ, expected.amax((-2, -1)))


@pytest.mark.parametrize("policy,shapes", [
    (1, ((1024, 2, 1), (512, 4, 1))),
    ("auto", ((1024, 1, 4), (512, 2, 3))),
])
def test_g80_k3_dual_resolution_residency(policy, shapes, simulated_capture):
    # Exercise real layout keys and LRU transitions at production geometry
    # without allocating full clips or recording a device graph.
    def layout(size, batch, chunks, k=3):
        t = 16 * chunks
        return g._TrainBatch(torch.empty(batch, t, 3, size, size, device="meta"),
                             torch.empty(batch, k, size, size, device="meta"),
                             torch.empty(batch, t, k, size, size, dtype=torch.bool, device="meta"),
                             torch.ones(batch, k, dtype=torch.bool))

    def capture(*args):
        return g.types.SimpleNamespace(step=lambda *args: None)

    with (g.install_g65_stage3_train_accel(ProbeTeacher(), _g79_cpu_student(), **_G79_OPTIONS,
            rollout_chunks=policy, max_graph_shapes=2) as b,
          patch.object(g, "_StaticRollout", side_effect=capture),
          patch.object(g, "_StaticTrainStep", side_effect=capture),
          patch.object(b, "_training_targets", return_value=()),
          patch.object(torch.cuda, "empty_cache")):
        b._rollout_graph = policy == "auto"
        plans = {}
        for shape in shapes * 3:
            batch = layout(*shape)
            assert not g._use_checkpoint(b.checkpoint_large_blocks, shape[0], shape[1])
            key = b._training_signature(batch)
            assert key != b._training_signature(layout(*shape, k=2))
            batch.valid_objects[-1, -1] = False
            assert b._training_signature(batch) == key and not b._stale_rollouts(key)
            b._select_graph(key)
            b._current.warm = g._SINGLE_WARMUP
            b._update_on_stream(None, batch, None)
            assert plans.setdefault(shape, b._training_plan) is b._training_plan
        assert len(b._training_plans) == b.stats["train_captures"] == 2
        # A third shape evicts the least recently used entry only.
        third = layout(512, 3, 3 if policy == "auto" else 1)
        b._select_graph(b._training_signature(third))
        assert b._lookup_graph(b._training_signature(layout(*shapes[0]))) is None
        assert b._lookup_graph(b._training_signature(layout(*shapes[1]))).training is plans[shapes[1]]


class _G81Teacher(_RolloutTeacher):
    """Left-edge RGB and prompt samples make both outputs orientation dependent."""

    def encode_rgb_stem_2d(self, x):
        return {"f2_rgb": x[:, :, :1], "rgb": x[:, :, 1:2, :1, :1]}

    def forward(self, x, prompt, *, query_only_last_n, cached_rgb_stem=None):
        assert not torch.is_grad_enabled() and query_only_last_n == 1
        self.calls.append((x, prompt))
        if cached_rgb_stem is not None:
            assert torch.equal(cached_rgb_stem["f2_rgb"], x[:, -1:, :1])
            assert torch.equal(cached_rgb_stem["rgb"], x[:, :, 1:2, :1, :1])
        mask = x[:, -1:, :1] + prompt[:, None] * 3 + x[:, :1, 1:2, :, :1]
        return dict(mask_logits=mask, occ_logits=mask[..., 0, 0])


def _g81_average(orig, flipped):
    return [((m + fm.flip(-1)) / 2, (o + fo) / 2)
            for (m, o), (fm, fo) in zip(orig, flipped, strict=True)]


def _g81_rows(bridge, x, p, valid):
    return [row for chunk in bridge._cached_rollout_targets(x, p, valid, pins=None) for row in chunk]


@pytest.mark.parametrize("bad", [1, "true", None])
def test_g81_strict_config(bad):
    with pytest.raises(TypeError, match="teacher_hflip_tta"):
        g.build_g65_stage3_train_accel_bridge(ProbeTeacher(), tiny(), teacher_hflip_tta=bad)


def test_g81_cli():
    parser = g.argparse.ArgumentParser()
    parser.set_defaults(bench=True)
    g._rollout_arguments(parser)
    args = parser.parse_args([])
    assert args.teacher_hflip_tta is False and g._rollout_options(parser, args) == {}
    args = parser.parse_args(["--teacher-hflip-tta"])
    assert g._rollout_options(parser, args) == {"teacher_hflip_tta": True}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_g81_endpoint_dtype_and_layout(dtype):
    # Half-precision addition before scaling would overflow.
    m = torch.full((1, 3, 4, 5), 60000., dtype=dtype).transpose(-1, -2)
    o = torch.tensor([[60000., -60000., 7.]], dtype=dtype)
    fm = m.clone()
    fm[..., 0] = 0
    mask, occ = g._avg_hflip_endpoint((m, o), (fm, o))
    assert mask.is_contiguous() and occ.is_contiguous()
    torch.testing.assert_close(mask, ((m.float() + fm.float().flip(-1)) / 2).to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(occ, o, rtol=0, atol=0)


@pytest.mark.parametrize("chunks,k", [(1, 1), (1, 2), (1, 3), (3, 2), (3, 3)])
def test_g81_eager_hflip_parity(chunks, k):
    x = torch.randn(1, 16*chunks, 3, 8, 12)
    p = torch.rand(1, k, 8, 12)
    valid = torch.tensor([[True, True, False]])[:, :k]
    p[:, 2:] = 0
    teacher = _G81Teacher()
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks) as b:
        assert b.teacher_hflip_tta is False
        with pytest.raises(AttributeError, match="teacher_hflip_tta"):
            b.teacher_hflip_tta = True
        orig = _g81_rows(b, x, p, valid)
        assert len(teacher.calls) == 2*chunks and "teacher_hflip_tta_calls" not in b.stats
        flipped = _g81_rows(b, x.flip(-1), p.flip(-1), valid)
    expected = _g81_average(orig, flipped)
    for (m, o), (avg_m, avg_o) in zip(orig, expected, strict=True):
        assert not torch.equal(m, avg_m) and not torch.equal(o, avg_o)
    for enabled in (False, True):
        teacher.calls.clear()
        with g.build_g65_stage3_train_accel_bridge(teacher, tiny(), rollout_chunks=chunks,
                                                   teacher_hflip_tta=enabled) as b:
            actual = _g81_rows(b, x, p, valid)
            torch.testing.assert_close(actual, expected if enabled else orig, atol=0, rtol=0)
            assert len(teacher.calls) == b.stats["prefix_calls"] == 2*chunks*(1 + enabled)
            assert b.stats["stem_calls"] == (2*chunks-1)*(1 + enabled)
            assert b.stats["teacher_hflip_tta_calls"] == chunks*enabled


@pytest.mark.parametrize("chunks", [1, 3])
def test_g81_multi_object_teacher(chunks, g79_cpu_convolutions):
    from second_opt.vos.models import CorrHyena4DV3

    teacher = CorrHyena4DV3(replace(tiny(False).config, use_multi_obj_idbank=True, multi_obj_k_train=3,
                                    num_registers=4, delta_num_anchors=4))
    x = torch.randn(1, 16*chunks, 3, 64, 64)
    p = torch.zeros(1, 3, 64, 64)
    p[:, 0, 12:36, 16:40] = 1
    p[:, 1, 32:48, 40:56] = 1
    valid = torch.tensor([[True, True, False]])
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks) as b:
        assert not b._lease._teacher_single_object
        expected = _g81_average(_g81_rows(b, x, p, valid), _g81_rows(b, x.flip(-1), p.flip(-1), valid))
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks, teacher_hflip_tta=True) as b, \
            patch.object(b, "_teacher_endpoint", wraps=b._teacher_endpoint) as endpoint:
        actual = _g81_rows(b, x, p, valid)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert endpoint.call_count == 4*chunks and b.stats["teacher_hflip_tta_calls"] == chunks
        assert all(call.kwargs["valid_objects"] is valid for call in endpoint.call_args_list)


@pytest.mark.parametrize("enabled", [False, True])
def test_g81_fp8_cache_reused_across_views(enabled):
    x = torch.randn(1, 48, 3, 8, 12)
    p = torch.rand(1, 2, 8, 12)
    valid = torch.ones(1, 2, dtype=torch.bool)
    with g.install_g65_stage3_train_accel(_G81Teacher(), tiny(), rollout_chunks=3, teacher_window=24) as ref:
        expected = _g81_rows(ref, x, p, valid)
        if enabled:
            expected = _g81_average(expected, _g81_rows(ref, x.flip(-1), p.flip(-1), valid))
    with (g.install_g65_stage3_train_accel(_G81Teacher(), tiny(), teacher_mode="fp8_fast", rollout_chunks=3,
                                           teacher_window=24, teacher_hflip_tta=enabled) as b,
          patch.object(b, "_rollout_fp8", return_value=True),
          patch.object(g.g63a, "_engines") as engines,
          patch.object(g, "_endpoint_suffix", wraps=g._endpoint_suffix) as suffix):
        buffers = []
        window = b._window_targets

        def record(*args, rgb_cache, **kwargs):
            buffers.append(tuple(rgb_cache.values()))
            return window(*args, rgb_cache=rgb_cache, **kwargs)

        with patch.object(b, "_window_targets", record):
            actual = _g81_rows(b, x, p, valid)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        engines.assert_called_once()
        suffix.assert_called_once()
        assert b.stats["cached_rollout_steps"] == 1 and b.stats["teacher_hflip_tta_calls"] == int(enabled)
        assert b.stats["stem_calls"] == len(buffers) == 3*(1 + enabled)
        assert b.stats["prefix_calls"] == 6*(1 + enabled)
        assert all(x is y for current in buffers for x, y in zip(current, buffers[0], strict=True))


@pytest.mark.parametrize("chunks", [1, 3])
@pytest.mark.parametrize("hard", [False, True])
@torch.no_grad()
def test_g81_teacher_bypass(chunks, hard):
    x, p, y = _g79_batch(64, chunks, k=1)[:3]
    teacher = _G81Teacher()
    rows = [(torch.full_like(p.float(), i+1), torch.full(p.shape[:2], -1.-i)) for i in range(2*chunks)]
    targets = rows if chunks == 1 else [rows[i:i+2] for i in range(0, len(rows), 2)]
    with g.install_g65_stage3_train_accel(teacher, tiny(), rollout_chunks=chunks, hard_gt_only=hard,
                                         teacher_hflip_tta=True) as b:
        out = b(x, p, target_masks=y, targets=None if hard else targets)
        assert not teacher.calls and not b.stats["stem_calls"] and not b.stats["teacher_hflip_tta_calls"]
        assert torch.isfinite(out.loss)
        if hard:
            assert out.kd_loss == 0
        else:
            for name, values in zip(g._LOGITS, zip(*rows, strict=True), strict=True):
                torch.testing.assert_close(getattr(out, name), torch.stack(values, 1), atol=0, rtol=0)


def _sm103_available():
    return (_GPU and os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
            and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and g._sm103(torch.device("cuda", 0)))


@torch.no_grad()
def _g81_eager_gpu_view(bridge, x, p, valid):
    """Match capture's convolution packing and FFT kernels without recording a graph."""
    from collections import defaultdict

    size = x.size(-1)
    single = bridge.rollout_chunks == 1
    teacher = bridge.teacher
    if single:
        teacher = g.g63b._pack_convolutions(g._private_plan_model(teacher))
    pins, counts = [], defaultdict(int)
    with ExitStack() as stack:
        stack.callback(g._release_rollout_pins, pins)
        stack.enter_context(g.g63a._preserve_teacher_diagnostics(teacher))
        if bridge.teacher_mode == "bf16_exact":
            stack.enter_context(g._native_teacher_fft())
        if single or bridge.teacher_mode == "fp8_fast":
            # eager_cache selects the same G29 consumer as capture at 1024.
            stack.enter_context(g.g63a._engines(teacher, size, g.g63a._MODES[bridge.teacher_mode],
                                               pins, counts, eager_cache={}))
        if single:
            rows = list(g._pair(teacher, x, p, valid))
        elif bridge.teacher_mode == "fp8_fast":
            cache = {}
            for clip in x.split(16, dim=1):
                for key, value in teacher.encode_rgb_stem_2d(clip).items():
                    cache.setdefault(key, []).append(value[:, 7::8].clone() if key == "f2_rgb" else value)
            cache = {key: torch.cat(parts, 1) for key, parts in cache.items()}
            rows = [row for start in range(0, x.size(1), 16)
                    for row in bridge._window_rows(x, p, valid, start, cache, True)]
        else:
            rows = list(g._pair(teacher, x[:, :16], p, valid))
            for start in range(16, x.size(1), 16):
                rows.extend(bridge._window_rows(x, p, valid, start, None, True))
        if bridge.teacher_mode == "fp8_fast":
            assert counts["g29_fft"] > 0
        return rows


@pytest.mark.skipif(not _sm103_available(), reason="guarded SM103 GPU1 required")
@pytest.mark.parametrize("precision", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("chunks", [1, 3])
def test_g81_sm103_hflip_replay(precision, chunks):
    device, _ = g._gpu1()
    baseline = _g79_side()
    size = 1024 if precision == "fp8_fast" else 512
    teacher = g.g62.load_pr2i_frozen_soup_teacher(g.SOUP7, device)
    batch = _g79_batch(size, chunks, device)
    with g._make(teacher, size, precision, False, student_ckpt=g._S2_STUDENT,
                 rollout_chunks=chunks, teacher_hflip_tta=True) as b:
        x, p, valid, _ = batch.prepare(b)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            orig = _g81_eager_gpu_view(b, x, p, valid)
            flipped = _g81_eager_gpu_view(b, x.flip(-1).contiguous(), p.flip(-1).contiguous(), valid)
            expected = _g81_average(orig, flipped)
        assert _g79_side() == baseline
        if chunks == 1:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                b._targets(x.roll(1, -1), p, valid)
                plan = b._manual.teacher
                actual = list(b._targets(x, p, valid))
            assert b._manual.teacher is plan and b.stats["captures"] == 1
            assert b.stats["replays"] == 4 and b.stats["teacher_hflip_tta_calls"] == 2
        else:
            opt = b.make_optimizer()
            actual = []
            loss = b._chunk_loss

            def observe(chunk, mask, occ, features, targets, *args, **kwargs):
                if torch.cuda.is_current_stream_capturing():
                    actual.extend(tuple(t.clone() for t in row) for row in targets)
                return loss(chunk, mask, occ, features, targets, *args, **kwargs)

            with patch.object(b, "_chunk_loss", observe):
                shifted = x.roll(1, -1)
                for _ in range(g._SINGLE_WARMUP + 1):
                    b.train_step(shifted, p, target_masks=batch.target_masks, optimizer=opt)
                plan = b._training_plan
                row = b.train_step(x, p, target_masks=batch.target_masks, optimizer=opt)
            assert not row["step_vetoed"] and isinstance(plan, g._StaticRollout)
            assert b._training_plan is plan and b.stats["train_captures"] == 1 and b.stats["train_replays"] == 2
            assert plan.counts["teacher_hflip_tta_calls"] == (1 if precision == "fp8_fast" else chunks)
        if precision == "fp8_fast":
            assert b.stats["g29_fft"] > 0 and _g79_side() - baseline
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not plan.pins and _g79_side() == baseline


def test_g81_split_batch_reuses_single_plan(simulated_capture):
    # Force a cap of one on CPU. Return the same buffers on every replay so
    # missing copy-outs and a second application of TTA inside recursion both fail.
    x = torch.randn(2, 1, 1, 1, 512).expand(2, 16, 3, 512, 512)
    p = torch.rand(2, 1, 512, 512)
    valid = torch.ones(2, 1, dtype=torch.bool)
    mask, occ = torch.empty_like(p[:1]), torch.empty(1, 1)

    def replay(inputs):
        rgb, prompt, objects = inputs
        assert objects.shape == (1, 1)
        mask.copy_(rgb[:, -1, :1] + prompt)
        occ.copy_(mask[..., 0, 0])
        return ((mask, occ), (mask, occ))

    with (g.install_g65_stage3_train_accel(_G81Teacher(), tiny(), teacher_hflip_tta=True) as b,
          patch.object(g, "_teacher_cap", return_value=1),
          patch.object(g, "_teacher_engines_eligible", return_value=True),
          patch.object(torch, "is_autocast_enabled", return_value=True),
          patch.object(torch, "get_autocast_dtype", return_value=torch.bfloat16),
          patch.object(torch.cuda, "device"), patch.object(b, "_module_signature", return_value=()),
          patch.object(g.g63a._RGBWindows, "_signature", return_value=()),
          patch.object(g, "_Plan") as plan):
        b.accelerated = b.cuda_graph = True
        b._window = None
        plan.return_value.calls = {}
        plan.return_value.replay.side_effect = replay
        actual = b._targets(x, p, valid)
        plan.assert_called_once()
        assert b.stats["captures"] == b.stats["teacher_hflip_tta_calls"] == 1
        assert b.stats["replays"] == plan.return_value.replay.call_count == 4
        expected = x[:, -1, :1] + p
        corners = (expected[..., 0, 0] + expected[..., 0, -1]) / 2
        torch.testing.assert_close(actual, ((expected, corners),)*2, atol=0, rtol=0)
