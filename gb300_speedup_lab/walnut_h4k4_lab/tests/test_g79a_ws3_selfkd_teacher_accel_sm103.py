"""G79-A1 CPU contract checks and live SM103 Soup7 certification."""
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial, wraps
import gc
import hashlib
from pathlib import Path
import pickle
import subprocess
import sys
from textwrap import dedent
import threading
from types import SimpleNamespace
import weakref

import pytest
import torch
from torch import nn

from second_opt.vos.self_kd import SelfKDConfig, SelfKDTeacherHandle, _DecoderTapCapture
from gb300_speedup_lab.walnut_h4k4_lab import g79a_ws3_selfkd_teacher_accel_sm103 as g

install = g.install_g79a_ws3_selfkd_teacher_accel


def _is_sm103():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


sm103 = pytest.mark.skipif(not _is_sm103(), reason="requires live SM103")


class Decoder(nn.Module):
    def forward(self, taps):
        return taps[-1] + 1


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.))
        self.register_buffer("offset", torch.tensor(0.5), persistent=False)
        self.decoder = Decoder()
        self.seen = []
        self.occ = True

    def forward(self, frames, prompt, *, return_aux, **kwargs):
        assert not return_aux and not torch.is_grad_enabled() and not self.training
        self.seen.append((frames.dtype, prompt.dtype, kwargs))
        feat = frames[:, :, :1] * self.scale + self.offset
        mask = self.decoder([frames, feat]) + prompt[:, None]
        if "valid_objects" in kwargs:
            mask = mask * kwargs["valid_objects"][:, None, :, None, None]
        return dict(mask_logits=mask, occ_logits=mask.mean((-1, -2)) if self.occ else None, ignored=frames)


def _tap(handle, enabled):
    if handle.teacher_tap_capture is not None:
        handle.teacher_tap_capture.close()
    handle.cfg.feat_weight = 0.1 if enabled else 0.
    handle.teacher_tap_capture = _DecoderTapCapture(handle.model, require_grad_enabled=False) if enabled else None


def _handle():
    return SelfKDTeacherHandle(SelfKDConfig(weight=1.), Teacher().eval(), {"accepts_valid_objects": True})


def _inputs(batch):
    frames = torch.arange(batch * 3 * 3 * 4 * 4, dtype=torch.float32).reshape(batch, 3, 3, 4, 4)
    prompt = torch.arange(batch * 2 * 4 * 4, dtype=torch.float32).reshape(batch, 2, 4, 4)
    return frames.requires_grad_(), prompt.requires_grad_(), torch.tensor([[True, False]] * batch)


def test_sources():
    module, test = Path(g.__file__), Path(__file__)
    source = module.read_text()
    for forbidden in ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack"):
        assert forbidden not in source
    hashes = g.files_sha256()
    for name, path in (("module", module), ("tests", test),
                       ("g62", module.with_name("g62_pr2i_stage3_realsoup_repin_sm103.py")),
                       ("g28a", module.with_name("g28_flagship_v3_compat_fast_teacher_sm103.py")),
                       ("g26c", module.with_name("g26_1024_gmoe_dau_swiglu_router_sm103.py")),
                       ("g65", module.with_name("g65_pr2i_g62_stage3_train_accel_sm103.py")),
                       ("g67", module.with_name("g67_pr2i_g65_async_prefetch_triton_aug_sm103.py")),
                       ("grouped_mm", module.with_name("fp8_nvfp4_grouped_mm_sm103.py"))):
        assert hashes[name] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert module.stat().st_mtime_ns < test.stat().st_mtime_ns


@pytest.mark.parametrize("factory", [install, g.WS3SelfKDTeacherAccel])
@pytest.mark.parametrize("name,bad", [
    ("mode", ["fast", False, None, []]),
    ("cuda_graph", [0, "yes", None]),
    ("compile_vision", [1, "no", None]),
    ("allow_live_repo", [0, 1, None]),
    ("max_graphs", [True, False, 0, -2, 1., "1", None]),
    ("batch_cap", [True, False, 0, -1, "1", "AUTO", 2., []]),
])
def test_invalid(factory, name, bad):
    h = _handle()
    for value in bad:
        with pytest.raises((TypeError, ValueError), match=name):
            factory(h, **{name: value})
        assert "forward_teacher" not in vars(h)


@pytest.mark.parametrize("mode", ["bf16_exact", "bf16_hyena", "fp8_fast"])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_native_lifecycle(mode, dtype):
    h = _handle()
    h.cfg.teacher_dtype = dtype
    original = (h.forward_teacher, h.close, h.retire)
    frames, prompt, valid = _inputs(2)
    accel = install(h, mode=mode, compile_vision=False, cuda_graph=False, allow_live_repo=False)
    assert accel.active and accel.mode == mode and not accel.graph_count
    with pytest.raises(RuntimeError, match="already"):
        install(h)
    for tap in (False, True, False):
        _tap(h, tap)
        for accepts in (True, False):
            h.meta["accepts_valid_objects"] = accepts
            h.model.occ = accepts
            reference = original[0](frames, prompt, amp_ctx_factory=nullcontext, valid_objects=valid)
            h.model.train()
            call = h.forward_teacher if accepts else accel.forward_teacher
            out, feat = call(frames, prompt, amp_ctx_factory=nullcontext, valid_objects=valid)
            torch.testing.assert_close((out, feat), reference)
            assert set(out) == ({"mask_logits", "occ_logits"} if accepts else {"mask_logits"})
            assert all(not t.requires_grad for t in out.values())
            assert (feat is not None) == tap
            if tap:
                assert not feat.requires_grad
                assert not h.teacher_tap_capture._active and h.teacher_tap_capture.holder == [None]
            expected = torch.bfloat16 if dtype == "bf16" else torch.float32
            fd, pd, kwargs = h.model.seen[-1]
            assert fd == pd == expected
            assert kwargs.get("valid_objects") is (valid if accepts else None)
    assert accel.stats["eager_fallbacks"] == 6
    accel.evict_graphs()
    accel.close()
    accel.restore()
    accel.uninstall()
    assert not accel.active
    assert (h.forward_teacher, h.close, h.retire) == original
    assert not set(g._METHODS).intersection(vars(h))
    h.forward_teacher(frames, prompt, amp_ctx_factory=nullcontext)
    accel = install(h)
    assert h.retire() and not h.retire()
    assert not accel.active and h.model is None and h.retired and h.meta["retired"]
    for call in (accel.forward_teacher, h.forward_teacher):
        with pytest.raises(RuntimeError, match=g._RETIRED.replace("()", r"\(\)")):
            call(frames, prompt, amp_ctx_factory=nullcontext)
    with pytest.raises(RuntimeError, match="retired"):
        install(h)


def test_exception_and_handle_close_restore_overrides():
    h = _handle()
    _tap(h, True)
    override = h.forward_teacher
    h.forward_teacher = override
    with pytest.raises(LookupError):
        with install(h) as accel:
            raise LookupError
    assert not accel.active and h.forward_teacher is override
    assert h.teacher_tap_capture is not None
    accel = install(h)
    h.close()
    assert not accel.active and not h.retired and h.model is not None
    assert h.forward_teacher is override and h.teacher_tap_capture is None
    assert not h.model.decoder._forward_pre_hooks


def _small_hyena_teacher(**kwargs):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig

    cfg = VOSModelConfig(family="corr_4d_v3", d_model=64, d_ff=128, head_dim=32, n_layers=4,
                         layer_pattern=tuple("HHHH"), spatial_temporal_mode="2d_plus_1d_bidir",
                         hyena_backend="pytorch", film_mode="none", stem_c2=16, stem_c4=32, dec_dim=64, **kwargs)
    model = CorrHyena4DV3(cfg).eval().requires_grad_(False)
    return SelfKDTeacherHandle(SelfKDConfig(weight=1., teacher_dtype="fp32"), model, {})


@torch.no_grad()
def test_packed_hyena_teacher_preserves_geometry(monkeypatch):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        h = _small_hyena_teacher()
        mx = h.model.blocks[0].mixer
        baseline = g._dependency_signature(h)
        assert baseline.safe
        for obj, name, value in ((mx, "l_cache", (4, 32, 32)), (mx.kernel_gen, "l_cache", (1, 16, 16)),
                                 (mx, "save_fft_cache", False)):
            with monkeypatch.context() as mp:
                mp.setattr(obj, name, value)
                assert g._dependency_signature(h) != baseline
            assert g._dependency_signature(h) == baseline

        inputs = torch.randn(1, 2, 3, 64, 64), torch.ones(1, 1, 64, 64), None
        expected = h.forward_teacher(*inputs[:2], amp_ctx_factory=nullcontext)
        with install(h, mode="bf16_exact", cuda_graph=False, compile_vision=False) as accel:
            actual = accel._build(inputs, False, None)
            packed = accel._owner.model.blocks[0].mixer
            assert packed is not mx and packed.l_cache == mx.l_cache == (8, 32, 32)
            assert packed.kernel_gen.l_cache == mx.kernel_gen.l_cache == (1, 32, 32)
            assert packed.save_fft_cache is mx.save_fft_cache is True
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    finally:
        torch.set_num_threads(threads)


def test_cold_two_shape_coord_cache(monkeypatch):
    def capture(plan, inputs, stream, forward, stack, counts):
        plan.inputs = inputs
        plan.outputs = forward(inputs)
        plan.graph = SimpleNamespace(replay=lambda: None)

    def accelerate(frames, prompt, valid, want_tap, signature):
        if accel._signature is None:
            accel._signature = signature
        return accel._run((frames, prompt, valid), want_tap=want_tap)

    monkeypatch.setattr(g, "_eligible", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
    monkeypatch.setattr(g._Plan, "capture", capture)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        h = _small_hyena_teacher(delta_num_anchors=4)
        source = h.model.anchor_cv_in._coord_cache
        assert not source
        with install(h, mode="bf16_exact", compile_vision=False, max_graphs=2) as accel:
            monkeypatch.setattr(accel, "_accelerate", accelerate)
            for hw in (64, 64, 128, 64, 128):
                h.forward_teacher(torch.randn(1, 2, 3, hw, hw), torch.ones(1, 1, hw, hw),
                                  amp_ctx_factory=nullcontext)
            assert accel.stats["packs"] == 1 and accel.stats["invalidations"] == 0
            assert accel.stats["captures"] == 2 and accel.stats["graph_hits"] == 3
            for hw, plan in zip((64, 128), accel._graphs.values(), strict=True):
                assert any((hw // 16, hw // 16, "cpu", None) in table for table in plan.tables)
        assert h.model.anchor_cv_in._coord_cache is source and not source
    finally:
        torch.set_num_threads(threads)


def test_plain_tensor_dependencies():
    h = _handle()
    layer = h.model.decoder
    layer._w1_bf16_shadow = torch.zeros(3, 4, dtype=torch.bfloat16).T
    layer._w2_bf16_shadow = torch.ones(2, dtype=torch.bfloat16)
    view = g._private_view(h.model, {})
    assert view.decoder._w1_bf16_shadow is layer._w1_bf16_shadow
    assert view.decoder._w2_bf16_shadow is layer._w2_bf16_shadow
    baseline = g._dependency_signature(h, torch.device("cpu"))
    assert baseline.safe
    layer._w1_bf16_shadow.add_(1)
    changed = g._dependency_signature(h)
    assert changed.safe and changed != baseline
    layer._w2_bf16_shadow = layer._w2_bf16_shadow.clone()
    replaced = g._dependency_signature(h)
    assert replaced.safe and replaced != changed
    with torch.inference_mode():
        layer._w1_bf16_shadow = torch.ones(1)
    assert not g._dependency_signature(h).safe
    layer._w1_bf16_shadow = torch.ones(1).to_sparse()
    assert not g._dependency_signature(h).safe
    layer._w1_bf16_shadow = torch.ones(1, device="meta")
    assert not g._dependency_signature(h, torch.device("cpu")).safe


def test_signature_and_hooks():
    h = _handle()
    sig = lambda: g._dependency_signature(h)
    baseline = sig()
    _tap(h, True)
    assert sig() == baseline and baseline.safe
    view = g._private_view(h.model, {})
    view.decoder._forward_pre_hooks.clear()
    assert len(h.model.decoder._forward_pre_hooks) == 1 and sig() == baseline
    for register in (
        lambda: h.model.decoder.register_forward_pre_hook(lambda *a: None),
        lambda: h.model.register_forward_hook(lambda *a: None),
        lambda: h.model.scale.register_hook(lambda grad: grad),
        lambda: nn.modules.module.register_module_forward_hook(lambda *a: None),
    ):
        with register():
            assert sig() != baseline and not sig().safe
        assert sig() == baseline
    with torch.no_grad():
        h.model.scale.add_(1)
        assert sig() != baseline
        baseline = sig()
        h.model.offset.add_(1)
        assert sig() != baseline
        baseline = sig()
        h.model.scale = nn.Parameter(h.model.scale.detach())
        assert sig() != baseline
        baseline = sig()
        h.model.scale.data = h.model.scale.detach().clone()
        assert sig() != baseline
    baseline = sig()
    h.model.decoder.train()
    assert sig() != baseline and not sig().safe
    h.model.eval()
    h.cfg.teacher_dtype = "bf16"
    assert sig() != baseline
    baseline = sig()
    h.meta["accepts_valid_objects"] = False
    assert sig() != baseline
    with torch.inference_mode():
        h.model.offset = h.model.offset.clone()
    assert not sig().safe


@pytest.mark.parametrize("batch,cap,size,graph,step", [
    (2, "auto", 1024, True, 1), (3, "auto", 512, True, 3), (4, "auto", 1024, False, 4),
    (2, None, 1024, True, 2), (4, 1, 512, False, 1), (3, 2, 1024, True, 1),
    (4, 2, 1024, True, 2), (4, 3, 512, True, 1), (2, 5, 1024, True, 2),
])
@torch.no_grad()
def test_chunks(batch, cap, size, graph, step):
    assert g._batch_step(batch, size, cap, graph) == step
    inputs = _inputs(batch)
    h = _handle()
    _tap(h, True)
    ref = h.forward_teacher(*inputs[:2], amp_ctx_factory=nullcontext, valid_objects=inputs[2])
    view = g._private_view(h.model, {})
    view.decoder._forward_pre_hooks.clear()
    tap = _DecoderTapCapture(view, require_grad_enabled=False)
    seen = []

    def run(chunk):
        seen.append(chunk[0].shape)
        assert chunk[1].shape == (step, 2, 4, 4) and chunk[2].shape == (step, 2)
        return g._forward(view, chunk, tap)

    torch.testing.assert_close(g._chunked(run, inputs, step), ref)
    assert seen == [(step, 3, 3, 4, 4)] * (batch // step)
    assert not tap._active and tap.holder == [None]
    tap.close()


# G80-A: keep all K prompts together through the shared trunk and decoder tap.
@pytest.fixture
def k3_teacher():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(8001)
            h = _small_hyena_teacher(use_multi_obj_idbank=True, multi_obj_k_train=3, delta_num_anchors=4)
            h.meta["accepts_valid_objects"] = True
            frames = torch.randn(2, 2, 3, 64, 64)
            prompt = (torch.rand(2, 3, 64, 64) > 0.7).float()
            yield h, frames, prompt
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def test_g80a_k3_chunked_tap(k3_teacher):
    h, frames, prompt = k3_teacher
    valid = torch.tensor([[True, True, False], [True, True, True]])
    _tap(h, True)
    inputs = frames, prompt, valid
    expected = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
    step = g._batch_step(2, 1024, cap="auto", cuda_graph=True)
    assert step == g._batch_step(1, 1024, cap="auto", cuda_graph=True) == 1
    seen = []

    def run(chunk):
        i = len(seen)
        torch.testing.assert_close(chunk, tuple(x[i:i + 1] for x in inputs), rtol=0, atol=0)
        seen.append(chunk[1].shape)
        return g._forward(h.model, chunk, h.teacher_tap_capture)

    try:
        out, feat = g._chunked(run, inputs, step)
        assert seen == [(1, 3, 64, 64)] * 2
        assert out["mask_logits"].shape == (2, 2, 3, 64, 64)
        assert out["occ_logits"].shape == (2, 2, 3)
        assert feat.shape == (2, 2, 4, 4, 64)
        torch.testing.assert_close((out, feat), expected, rtol=1e-4, atol=1e-4)
        assert not h.teacher_tap_capture._active and h.teacher_tap_capture.holder == [None]
    finally:
        h.close()


@torch.no_grad()
def test_g80a_id_bank_eval_and_dependencies(k3_teacher, monkeypatch):
    h, frames, _ = k3_teacher
    bank = h.model.id_bank
    baseline = g._dependency_signature(h, frames.device)
    assert baseline.safe
    private = g._private_view(h.model, {}).id_bank
    assert private is not bank and not list(bank.buffers())
    assert all(private.get_parameter(name) is p for name, p in bank.named_parameters())
    rng = torch.get_rng_state()
    for k in (1, 3, bank.k_bank + 1):
        valid = torch.arange(k)[None, :] < torch.tensor([[k], [0]])
        canonical = torch.arange(k).expand(2, k) % bank.k_bank
        for source in (bank, private):
            for mask in (valid, None):
                perm, actual = source.sample_perm_and_valid(2, k, mask, frames.device, training=False)
                assert torch.equal(perm, canonical)
                assert torch.equal(actual, valid if mask is not None else torch.ones_like(valid))
                source.gather_embeddings(perm, frames.dtype)
    assert torch.equal(torch.get_rng_state(), rng)
    assert g._dependency_signature(h) == baseline
    with monkeypatch.context() as mp:
        mp.setattr(bank, "k_bank", bank.k_bank - 1)
        assert g._dependency_signature(h) != baseline
    assert g._dependency_signature(h) == baseline
    bank.e_mid.add_(1)
    assert g._dependency_signature(h) != baseline


def _k3_input_views(batch, t=24):
    return torch.empty(1).expand(batch, t, 3, 1024, 1024), torch.empty(1).expand(batch, 3, 1024, 1024)


@pytest.mark.parametrize("batch,t,graph,cap,step", [
    (1, 32, False, "auto", 1),
    (2, 24, False, "auto", 2), (2, 24, False, 1, 1),
    (2, 24, True, "auto", 1), (2, 24, True, 1, 1),
])
@torch.no_grad()
def test_g81a_k3_clips(k3_teacher, batch, t, graph, cap, step):
    h, frames, prompt = k3_teacher
    _tap(h, True)
    valid = torch.tensor([[True, True, False], [True, False, True]])[:batch]
    x, p = _k3_input_views(batch, t)
    assert g._supported_inputs(x, p, valid)
    assert g._batch_step(batch, x.size(-1), cap, graph) == step
    # Exercise the full temporal extent and K on the small CPU teacher.
    frames = frames[:batch].repeat(1, t // 2, 1, 1, 1)
    prompt = prompt[:batch]
    expected = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
    signature = g._dependency_signature(h, frames.device)
    assert signature.safe
    packed = g._pack(h.model, compile_vision=False)
    tap = _DecoderTapCapture(packed, require_grad_enabled=False)
    seen = []

    def run(chunk):
        f, pm, v = chunk
        assert f.shape[:2] == (step, t) and pm.shape[:2] == v.shape == (step, 3)
        seen.append(v)
        return g._forward(packed, chunk, tap)

    try:
        actual = g._chunked(run, (frames, prompt, valid), step)
        assert len(seen) == batch // step and torch.equal(torch.cat(seen), valid)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        assert g._dependency_signature(h, frames.device) == signature
        h.model.id_bank.e_mid.add_(1)
        assert g._dependency_signature(h, frames.device) != signature
    finally:
        tap.close()
        h.close()


@pytest.mark.parametrize("batch", [1, 2])
def test_g80a_k3_input_guards(batch):
    x, p = _k3_input_views(batch)
    valid = torch.ones(batch, 6, dtype=torch.bool)[:, ::2]
    assert g._supported_inputs(x, p, None)
    assert g._supported_inputs(x, p, valid)
    for bad in (valid[:, :2], valid[0], valid.float(), valid.to("meta"), valid.to_sparse()):
        assert not g._supported_inputs(x, p, bad)
    assert not g._supported_inputs(x, torch.empty(p.shape, layout=torch.sparse_coo), valid)
    assert not g._supported_inputs(torch.empty(x.shape, layout=torch.sparse_coo), p, valid)


@pytest.mark.parametrize("accepts", [True, False])
def test_g80a_k3_plan_replay_and_fallback(k3_teacher, monkeypatch, accepts):
    h, frames, prompt = k3_teacher
    h.meta["accepts_valid_objects"] = accepts
    # Validate at pilot resolution while running the real packed teacher at 64px.
    x, p = _k3_input_views(2)
    monkeypatch.setattr(g, "_eligible", lambda model, f, pm, v: g._supported_inputs(x, p, v))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)

    def capture(plan, inputs, stream, forward, stack, counts):
        # Only the static buffers are visible to replay. _Plan.replay must refresh them.
        plan.inputs = tuple(t.clone() if t is not None else None for t in inputs)

        def replay():
            plan.outputs = forward(plan.inputs)

        plan.graph = SimpleNamespace(replay=replay)

    def accelerate(f, pm, v, want_tap, signature):
        accel._signature = signature
        return accel._run((f, pm, v), want_tap=want_tap)

    monkeypatch.setattr(g._Plan, "capture", capture)
    native = h.forward_teacher
    with install(h, mode="bf16_exact", compile_vision=False) as accel:
        monkeypatch.setattr(accel, "_accelerate", accelerate)

        def check(mask):
            kwargs = dict(valid_objects=mask, amp_ctx_factory=nullcontext)
            expected = native(frames, prompt, **kwargs)
            actual = h.forward_teacher(frames, prompt, **kwargs)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
            return actual[0]["mask_logits"]

        masks = []
        for count in (3, 2, 1, 0):
            valid = torch.arange(3).expand(2, 3) < count
            masks.append(check(valid))
            assert accel.graph_count == accel.stats["captures"] == 1
            static = next(iter(accel._graphs.values())).inputs[2]
            if accepts:
                assert torch.equal(static, valid) and static.data_ptr() != valid.data_ptr()
            else:
                assert static is None
        assert accel.stats["graph_hits"] == 3
        if accepts:
            assert all(not torch.equal(prev, curr) for prev, curr in zip(masks, masks[1:]))
        else:
            assert all(torch.equal(masks[0], other) for other in masks[1:])
        torch.testing.assert_close(check(None), masks[0])
        assert accel.graph_count == accel.stats["captures"] == (2 if accepts else 1)
        assert not accel.stats["eager_fallbacks"]
        resident = tuple(accel._graphs.values())
        if accepts:
            assert resident[0].inputs[2] is not None and resident[1].inputs[2] is None
            check(valid[0])
            check(valid.float())
            for bad in (valid[:, :2], valid.to("meta"), valid.to_sparse()):
                kwargs = dict(valid_objects=bad, amp_ctx_factory=nullcontext)
                with pytest.raises(RuntimeError) as native_error:
                    native(frames, prompt, **kwargs)
                with pytest.raises(type(native_error.value)) as error:
                    h.forward_teacher(frames, prompt, **kwargs)
                assert str(error.value) == str(native_error.value)
            assert accel.stats["eager_fallbacks"] == 5
            assert tuple(accel._graphs.values()) == resident
            check(valid)
            assert accel.stats["captures"] == 2 and accel.stats["graph_hits"] == 4
        assert not accel.stats["invalidations"] and not accel.stats["evictions"]


@pytest.mark.parametrize("rows", [127, 128, 98312, 196624])
def test_dense_prefix_padding(monkeypatch, rows):
    from second_opt.vos import fp8_linear

    layer = nn.Linear(1, 1, bias=False)
    counts = Counter()

    def quant(mat, *args):
        assert args == (False, True, False) and mat.dtype == torch.bfloat16
        return nn.functional.pad(mat, (0, 0, 0, -rows % 32)), None, None, None

    def mm(q, *args, **kwargs):
        assert q.size(0) % 32 == 0 and kwargs["output_dtype"] == torch.bfloat16
        return q

    monkeypatch.setattr(fp8_linear, "_exec_mxfp8_quant_swizzled", quant)
    monkeypatch.setattr(fp8_linear, "_mxfp8_scaled_mm_fast", mm)
    x = torch.ones(1, rows, 1)
    got = g._dense_forward(layer, (None, None), counts, x)
    torch.testing.assert_close(got, x.bfloat16() if rows >= 128 else layer(x))
    assert counts["mxfp8_dense"] == int(rows >= 128)


def test_hyena_shared_quant_lifetime(monkeypatch):
    from second_opt.vos import fp8_linear

    layer = nn.Linear(1, 1, bias=False)
    counts, slot = Counter(), []
    monkeypatch.setattr(fp8_linear, "_exec_mxfp8_quant_swizzled", lambda x, *a: (x, None, None, None))
    monkeypatch.setattr(fp8_linear, "_mxfp8_scaled_mm_fast", lambda q, *a, **kw: q)

    def project(x, role):
        got = g._dense_forward(layer, (None, None), counts, x, role=role, slot=slot)
        torch.testing.assert_close(got, x.bfloat16())

    x = torch.ones(128, 1)
    for role in ("wq", "wk", "wv"):
        project(x, role)
    assert not slot and counts["shared_hyena_quant"] == 2
    project(x, "wq")
    x.add_(1)
    project(x, "wk")
    project(x.clone(), "wv")
    assert not slot and counts["shared_hyena_quant"] == 2
    project(x, "wq")
    with pytest.raises(LookupError):
        g._forward(lambda *a, **kw: {}, _inputs(1), None, slot)
    assert not slot


def test_capture_gc_restore(monkeypatch):
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    plan = g._Plan()
    plan.pool = SimpleNamespace(id=1)
    enabled = gc.isenabled()
    with pytest.raises(LookupError), g._capture_graph(plan, None):
        assert plan.capturing and not gc.isenabled()
        raise LookupError
    assert not plan.capturing and gc.isenabled() == enabled


def test_plan_ownership_and_side_table():
    plan = g._Plan()
    plan.inputs = (torch.zeros(1), None)
    plan.graph = SimpleNamespace(replay=lambda: None)
    t = torch.ones(1, requires_grad=True)
    plan.outputs = ({"mask_logits": t, "occ_logits": t}, t)
    out, feat = plan.replay((torch.ones(1), None))
    t.detach().zero_()
    for tensor in (*out.values(), feat):
        assert not tensor.requires_grad and tensor.item() == 1
    unrelated = torch.ones(1)
    table = {id(x): (weakref.ref(x),) for x in (t, unrelated)}
    fake = SimpleNamespace(_LOCK=threading.Lock(), _EVAL_KF_TC_SIDE=table, _drain_dead_eval_kf_locked=lambda: None)
    plan.pins.extend([{"key": (None, [t])}, unrelated])
    plan.close(fake)
    assert not plan.pins and set(table) == {id(unrelated)}


def test_release_pins_removes_live_spatial_filter_spectrum():
    g29 = g.g63a._providers().g29
    filters = g.g63a._SpatialFilters(nn.Identity(), None, Counter())
    kf = torch.ones(1)
    filters["spectrum"] = (None, [{"kf": kf}])
    pins = [filters]
    g29._register_eval_kf_side(kf, torch.ones(1), torch.ones(1), 128)
    assert g29._EVAL_KF_TC_SIDE[id(kf)][0]() is kf

    g._release_pins(g29, pins)

    assert id(kf) not in g29._EVAL_KF_TC_SIDE
    assert not filters and not pins


def test_scoped_owner_cleanup_on_error():
    fake = SimpleNamespace(_TLS=threading.local(), _LOCK=threading.Lock(),
                           _G29_TEACHER_GMOE_OWNERS={}, _G29TeacherMoECache=dict,
                           _exec_teacher_v2_gmoe_forward=lambda *args: None)
    previous = fake._TLS.active_g29_teacher_v2 = object()
    owner = g._Owner(Teacher(), {"fft"}, fake)
    gm = nn.Identity()
    owner.experts = [gm]
    with pytest.raises(LookupError), owner.activate(fake, Counter()):
        assert fake._TLS.active_g29_teacher_v2 is owner
        assert fake._G29_TEACHER_GMOE_OWNERS[id(gm)]() is owner
        raise LookupError
    assert fake._TLS.active_g29_teacher_v2 is previous
    assert not fake._G29_TEACHER_GMOE_OWNERS and "forward" not in vars(gm)


@pytest.fixture(scope="module")
def soup7():
    from second_opt.vos.self_kd import load_self_kd_teacher

    cfg = SelfKDConfig(weight=1., teacher_ckpt=str(g.g63a.SOUP7))
    handle = load_self_kd_teacher(cfg, device="cuda", is_main=False)
    assert handle.meta["params"] == 964641807
    yield handle
    handle.retire()


@pytest.fixture(scope="module")
def multi_soup7(soup7):
    # The shipped checkpoint predates the ID bank. Initialize only the new
    # multi-object paths from a fixed seed and reuse every Soup7 tensor.
    base = soup7.model
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7901)
        model = type(base)(replace(base.config, use_multi_obj_idbank=True))
    missing, extra = model.load_state_dict(base.state_dict(), strict=False, assign=True)
    assert not extra and missing
    assert all(n.startswith(("id_bank.", "decoder.mo_", "mid_corr_block.mid_readout_proj.")) for n in missing)
    return model.cuda().eval().requires_grad_(False)


def _amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _clip(size, batch, k, *, t=None):
    if t is None:
        t = 16 if size == 512 else 24
    generator = torch.Generator(device="cuda").manual_seed(7901)
    frames = torch.rand((batch, t, 3, size, size), device="cuda", generator=generator).mul_(2).sub_(1)
    prompt = torch.zeros((batch, k, size, size), device="cuda")
    for j in range(k):
        start = (j + 1) * size // 4
        prompt[:, j, size // 4:3 * size // 4, start:start + size // 4] = 1
    valid = torch.ones((batch, k), device="cuda", dtype=torch.bool) if k > 1 else None
    return frames, prompt, valid


def _tables():
    g29 = g.g63a._providers().g29
    with g29._LOCK:
        g29._drain_dead_eval_kf_locked()
        return set(g29._EVAL_KF_TC_SIDE), set(g29._G29_TEACHER_GMOE_OWNERS)


def _parity(got, ref, mode, *, scalar_head=False):
    assert got.shape == ref.shape and got.dtype == ref.dtype and not got.requires_grad
    assert torch.isfinite(got).all()
    # Reduce in chunks so a full 1024 tap needs no second FP32 clip-sized buffer.
    terms, peaks = [], []
    for x, y in zip(got.flatten().split(1 << 22), ref.flatten().split(1 << 22), strict=True):
        x, y = x.float(), y.float()
        delta = x - y
        terms.append(torch.stack((x @ y, x @ x, y @ y, delta @ delta)))
        peaks.append(torch.stack((delta.abs().amax(), y.abs().amax())))
    xy, xx, yy, dd = torch.stack(terms).double().sum(0)
    max_abs, peak = torch.stack(peaks).amax(0).tolist()
    if yy.item() == 0:
        assert max_abs == 0
        return
    fast = mode == "fp8_fast"
    assert (xy / (xx * yy).sqrt()).item() > (0.95 if fast else 0.995)
    lo, hi = ((0.85, 1.15) if scalar_head else (0.90, 1.10)) if fast else (0.97, 1.03)
    assert lo <= (xx / yy).sqrt().item() <= hi
    assert (dd / yy).sqrt().item() <= (0.30 if fast else 0.10)
    assert max_abs <= 0.01 + peak * (0.65 if fast else 0.40)


@contextmanager
def _no_sync():
    previous = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


@sm103
@pytest.mark.parametrize("mode", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("size,batch,k,cap", [
    (512, 1, 1, "auto"), (1024, 2, 1, 1), (1024, 2, 1, None), (1024, 1, 2, "auto"),
])
@pytest.mark.parametrize("tap", [False, True])
def test_soup7_graph(request, soup7, mode, size, batch, k, cap, tap):
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    model = request.getfixturevalue("multi_soup7") if k == 2 else soup7.model
    h = SelfKDTeacherHandle(replace(soup7.cfg), model, dict(soup7.meta))
    _tap(h, tap)
    try:
        frames, prompt, valid = _clip(size, batch, k)
        kwargs = dict(amp_ctx_factory=_amp, valid_objects=valid)
        reference, ref_feat = h.forward_teacher(frames, prompt, **kwargs)
        before = g._dependency_signature(h)
        assert before.safe and len(g._targets(model)[0]) == 28
        tables = _tables()
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        with install(h, mode=mode, batch_cap=cap) as accel:
            with gmoe_aux_z_loss_scope() as aux:
                out, feat = h.forward_teacher(frames, prompt, **kwargs)
                assert aux.count == 0
            assert torch.equal(rng[0], torch.get_rng_state()) and torch.equal(rng[1], torch.cuda.get_rng_state())
            assert before == g._dependency_signature(h)
            assert accel.graph_count == accel.stats["captures"] == 1
            assert accel.stats["replays"] == (2 if cap == 1 else 1)
            assert not accel.stats["eager_fallbacks"] and accel.stats["g26_qkv"] == 4
            if mode == "fp8_fast":
                assert accel.stats["fp8_sdpa"] == 4
                assert accel.stats["mxfp8_dense"] == 28
                assert accel.stats["shared_hyena_quant"] == 8
                assert accel.stats["static_weights"] == 28 + 4 * 5
                if size == 1024:
                    assert accel.stats["g29_fft"] == 4
            assert set(out) == set(reference) == {"mask_logits", "occ_logits"}
            for name in reference:
                _parity(out[name], reference[name], mode)
            if tap:
                _parity(feat, ref_feat, mode)
                assert not h.teacher_tap_capture._active and h.teacher_tap_capture.holder == [None]
            else:
                assert ref_feat is feat is None
            saved = g._owned((out, feat))
            changed = frames.neg()
            if valid is not None:
                valid[:, -1] = False
            with _no_sync():
                next_out, next_feat = accel.forward_teacher(changed, prompt, **kwargs)
            assert accel.stats["captures"] == 1 and not accel.stats["eager_fallbacks"]
            torch.testing.assert_close((out, feat), saved, rtol=0, atol=0)
            assert not torch.equal(out["mask_logits"], next_out["mask_logits"])
            if tap:
                assert feat.data_ptr() != next_feat.data_ptr()
            del saved, reference, ref_feat, out, feat
            expected, expected_feat = accel._original["forward_teacher"](changed, prompt, **kwargs)
            assert set(expected) == set(next_out) == {"mask_logits", "occ_logits"}
            for name in expected:
                _parity(next_out[name], expected[name], mode)
            if tap:
                _parity(next_feat, expected_feat, mode)
            else:
                assert next_feat is expected_feat is None
            if tap:
                assert h.retire() and not accel.active and h.model is None
        assert accel.graph_count == 0 and not accel.active
        assert _tables() == tables
    finally:
        _tap(h, False)
        h.close()


@pytest.mark.skipif(not _is_sm103(), reason="requires live SM103")
@pytest.mark.parametrize("mode", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("compile_vision", [False, True])
def test_g80a_k3_soup7_graph(soup7, multi_soup7, mode, compile_vision):
    cfg = multi_soup7.config
    assert cfg.use_multi_obj_idbank and cfg.multi_obj_k_train == 3 and cfg.objbank_mode == "none"
    h = SelfKDTeacherHandle(replace(soup7.cfg), multi_soup7, dict(soup7.meta))
    assert h.meta["accepts_valid_objects"]
    _tap(h, True)
    native = h.forward_teacher
    frames, prompt, valid = _clip(1024, 2, 3)
    tables = _tables()
    try:
        with install(h, mode=mode, compile_vision=compile_vision, cuda_graph=True, batch_cap="auto") as accel:
            # Identical clips, changing validity. m2 also changes the mask between its two replays.
            for batch in (1, 2):
                for last in (False, True):
                    valid[0, 2], valid[1, 2] = last, not last
                    args = frames[:batch], prompt[:batch]
                    kwargs = dict(valid_objects=valid[:batch], amp_ctx_factory=_amp)
                    expected, ref_feat = native(*args, **kwargs)
                    with _no_sync() if accel.graph_count else nullcontext():
                        out, feat = h.forward_teacher(*args, **kwargs)
                    assert accel.stats["captures"] == accel.graph_count == 1
                    assert not accel.stats["eager_fallbacks"] and not accel.stats["invalidations"]
                    plan = next(iter(accel._graphs.values()))
                    assert plan.inputs[1].shape == (1, 3, 1024, 1024)
                    assert torch.equal(plan.inputs[2], valid[batch - 1:batch])
                    assert out["mask_logits"].shape == (batch, 24, 3, 1024, 1024)
                    assert out["occ_logits"].shape == (batch, 24, 3)
                    assert feat.shape == (batch, 24, 64, 64, 2048)
                    for name in expected:
                        _parity(out[name], expected[name], mode, scalar_head=(name == "occ_logits"))
                    _parity(feat, ref_feat, mode)
                    assert not h.teacher_tap_capture._active and h.teacher_tap_capture.holder == [None]
                    del out, feat, expected, ref_feat
            assert accel.stats["replays"] == 6 and accel.stats["graph_hits"] == 5
        assert not accel.graph_count and _tables() == tables
    finally:
        h.close()


@sm103
@pytest.mark.parametrize("mode", ["bf16_exact", "fp8_fast"])
@pytest.mark.parametrize("batch,t,graph", [(1, 32, False), (2, 24, True)])
def test_g81a_k3_soup7_streams(soup7, multi_soup7, mode, batch, t, graph):
    h = SelfKDTeacherHandle(replace(soup7.cfg), multi_soup7, dict(soup7.meta))
    _tap(h, True)
    frames, prompt, valid = _clip(1024, batch, 3, t=t)
    if batch == 2:
        valid[1, -1] = False
    kwargs = dict(valid_objects=valid, amp_ctx_factory=_amp)
    tables = _tables()
    try:
        expected, ref_feat = h.forward_teacher(frames, prompt, **kwargs)
        signature = g._dependency_signature(h, frames.device)
        caller = torch.cuda.current_stream(frames.device)
        with install(h, mode=mode, cuda_graph=graph, compile_vision=True, batch_cap="auto") as accel:
            out, feat = h.forward_teacher(frames, prompt, **kwargs)
            assert accel._resources.device == frames.device and accel._signature == signature
            assert not accel.stats["eager_fallbacks"] and not accel.stats["invalidations"]
            if graph:
                assert accel._stream is not None and accel._stream != caller
                assert accel._eager_stream_id is None
                assert accel.graph_count == accel.stats["captures"] == 1
                assert accel.stats["replays"] == 2 and accel.stats["graph_hits"] == 1
                assert next(iter(accel._graphs.values())).inputs[1].shape == (1, 3, 1024, 1024)
            else:
                assert accel._stream is None and accel._eager_stream_id == caller.cuda_stream
                assert accel.stats["accelerated_eager"] == 1
                assert accel.graph_count == accel.stats["captures"] == accel.stats["replays"] == 0
            if mode == "fp8_fast":
                assert accel.stats["g29_fft"] == 4
            assert set(out) == set(expected) == {"mask_logits", "occ_logits"}
            assert out["mask_logits"].shape == (batch, t, 3, 1024, 1024)
            assert out["occ_logits"].shape == (batch, t, 3)
            for name in expected:
                _parity(out[name], expected[name], mode, scalar_head=(name == "occ_logits"))
            _parity(feat, ref_feat, mode)
        assert accel._stream is accel._resources.device is accel._eager_stream_id is None
        assert not accel.graph_count and _tables() == tables
    finally:
        h.close()


@sm103
def test_soup7_mutation_dynamic_taps_and_lru(soup7):
    h = SelfKDTeacherHandle(replace(soup7.cfg), soup7.model, dict(soup7.meta))
    frames, prompt, _ = _clip(512, 1, 1)
    head = h.model.decoder.occ_head[-1]
    old = head.bias
    head.bias = nn.Parameter(old.detach().clone(), requires_grad=False)
    tables = _tables()
    try:
        with install(h, compile_vision=False, max_graphs=2) as accel:
            def run():
                return h.forward_teacher(frames, prompt, amp_ctx_factory=_amp)

            out, feat = run()
            assert feat is None
            _tap(h, True)
            assert run()[1] is not None
            _tap(h, False)
            assert run()[1] is None
            assert accel.graph_count == accel.stats["captures"] == 2
            h.forward_teacher(frames, prompt, amp_ctx_factory=_amp,
                              valid_objects=torch.ones(1, 1, device="cuda", dtype=torch.bool))
            assert accel.graph_count == 2 and accel.stats["evictions"] == 1
            head.bias.add_(4.)
            changed, _ = run()
            assert not torch.equal(changed["occ_logits"], out["occ_logits"])
            assert accel.stats["invalidations"] == 1 and accel.stats["packs"] == 2
            assert accel.graph_count == 1 and accel.stats["captures"] == 4
            with head.register_forward_hook(lambda *args: None):
                run()
            assert not accel.graph_count and accel.stats["eager_fallbacks"] == 1
            run()
            accel.evict_graphs()
            assert accel.graph_count == 0
            h.close()
            assert not accel.active
    finally:
        head.bias = old
        h.close()
    assert _tables() == tables


@sm103
def test_hyena_eager(soup7):
    frames, prompt, _ = _clip(1024, 1, 1)
    tables = _tables()
    with install(soup7, mode="bf16_hyena", cuda_graph=False, compile_vision=False) as accel:
        out, _ = accel.forward_teacher(frames, prompt, amp_ctx_factory=_amp)
        assert torch.isfinite(out["mask_logits"]).all()
        assert not accel.graph_count and accel.stats["g29_fft"] == 4
        cached = [next(iter(filters.values())) for filters in accel._owner.eager_cache.values()]
        assert len(cached) == 4
        pinned = _tables()
        second, _ = accel.forward_teacher(frames, prompt, amp_ctx_factory=_amp)
        assert accel.stats["g29_fft"] == 8 and _tables() == pinned
        for filters, previous in zip(accel._owner.eager_cache.values(), cached, strict=True):
            assert next(iter(filters.values())) is previous
        torch.testing.assert_close(second, out)
    assert _tables() == tables


def test_fullgraph_installed_and_copy():
    h = _handle()
    args = _inputs(1)[:2]
    expected = h.forward_teacher(*args, amp_ctx_factory=nullcontext)
    with install(h) as accel:
        compiled = torch.compile(h.forward_teacher, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(*args, amp_ctx_factory=nullcontext), expected)
        assert not accel.stats
        for clone in (deepcopy(h), pickle.loads(pickle.dumps(h))):
            for name in g._METHODS:
                method = getattr(clone, name)
                assert method.__self__ is clone and method.__func__ is getattr(type(h), name)
            torch.testing.assert_close(clone.forward_teacher(*args, amp_ctx_factory=nullcontext), expected)
            assert clone.retire() and accel.active and not h.retired


def _function_override(frames, prompt_in, *, amp_ctx_factory):
    with amp_ctx_factory():
        return frames + prompt_in


def test_function_override_pickle():
    h = _handle()
    h.forward_teacher = _function_override
    with install(h) as accel:
        assert h.forward_teacher(3, 4, amp_ctx_factory=nullcontext) == 7
        assert accel.forward_teacher(3, 4, amp_ctx_factory=nullcontext) == 7
        with pytest.raises(TypeError, match="valid_objects"):
            accel.forward_teacher(3, 4, amp_ctx_factory=nullcontext, valid_objects=None)
        clone = pickle.loads(pickle.dumps(h))
        assert clone.forward_teacher is _function_override
        assert clone.forward_teacher(3, 4, amp_ctx_factory=nullcontext) == 7


def test_callable_override_preserves_omitted_keyword():
    class Defaulted:
        def __call__(self, frames, prompt_in, *, amp_ctx_factory):
            return frames, prompt_in, amp_ctx_factory

    h = _handle()
    h.forward_teacher = Defaulted()
    with install(h):
        call = h.forward_teacher
        assert call(1, 2, amp_ctx_factory=nullcontext) == (1, 2, nullcontext)
    assert call(3, prompt_in=4, amp_ctx_factory=nullcontext) == (3, 4, nullcontext)


def test_instance_override_preserved(monkeypatch):
    h = _handle()
    orig = h.forward_teacher

    def zero(*args, **kwargs):
        out, feat = orig(*args, **kwargs)
        out["mask_logits"].zero_()
        return out, feat

    h.forward_teacher = zero
    monkeypatch.setattr(g, "_eligible", lambda *args: pytest.fail("custom forward bypassed"))
    with install(h):
        out, _ = h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
        assert not out["mask_logits"].any()
    assert h.forward_teacher is zero


def _check_class_override(h, accel, calls):
    assert not g._native_forward(h, h.__class__.forward_teacher.__get__(h))
    for i, call in enumerate((h.forward_teacher, accel.forward_teacher), 1):
        out, _ = call(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
        assert calls == [h] * i
        assert out["mask_logits"].abs().max().item() == 0.0


@pytest.mark.parametrize("when", ["before_install", "after_install"])
def test_class_forward_override(monkeypatch, when):
    h = _handle()
    native = SelfKDTeacherHandle.forward_teacher
    calls = []

    @wraps(native)
    def zero(self, *args, **kwargs):
        calls.append(self)
        out, feat = native(self, *args, **kwargs)
        out["mask_logits"].zero_()
        return out, feat

    monkeypatch.setattr(g, "_eligible", lambda *args: pytest.fail("class override bypassed"))
    if when == "before_install":
        monkeypatch.setattr(SelfKDTeacherHandle, "forward_teacher", zero)
    with install(h) as accel:
        assert accel._native == (when == "after_install")
        if when == "after_install":
            monkeypatch.setattr(SelfKDTeacherHandle, "forward_teacher", zero)
        _check_class_override(h, accel, calls)


class _DispatchOverride:
    """Expose the original function on the class and a replacement on instances."""

    def __init__(self, native, replacement):
        self.native = native
        self.replacement = replacement

    def __get__(self, obj, owner):
        return self.native if obj is None else self.replacement.__get__(obj, owner)


@pytest.mark.parametrize("when", ["before_install", "after_install"])
@pytest.mark.parametrize("kind", ["descriptor", "staticmethod"])
def test_class_forward_descriptor(monkeypatch, when, kind):
    h = _handle()
    original = h.forward_teacher
    calls = []

    def custom(frames, prompt_in, *, amp_ctx_factory):
        calls.append((frames, prompt_in, amp_ctx_factory))
        return frames + prompt_in

    def bound(self, *args, **kwargs):
        assert self is h
        return custom(*args, **kwargs)

    override = (_DispatchOverride(original.__func__, bound) if kind == "descriptor"
                else staticmethod(custom))
    if when == "before_install":
        monkeypatch.setattr(SelfKDTeacherHandle, "forward_teacher", override)
    with install(h) as accel:
        assert accel._native == (when == "after_install")
        if when == "after_install":
            monkeypatch.setattr(SelfKDTeacherHandle, "forward_teacher", override)
        assert not g._native_forward(h, original)
        for call in (h.forward_teacher, accel.forward_teacher):
            assert call(3, 4, amp_ctx_factory=nullcontext) == 7
        assert calls == [(3, 4, nullcontext)] * 2


def test_preimport_class_forward_override():
    subprocess.run([sys.executable, "-c", dedent("""
        import sys
        from functools import wraps
        from second_opt.vos.self_kd import SelfKDTeacherHandle
        native = SelfKDTeacherHandle.forward_teacher
        calls = []

        @wraps(native)
        def zero(self, *args, **kwargs):
            calls.append(self)
            out, feat = native(self, *args, **kwargs)
            out["mask_logits"].zero_()
            return out, feat

        assert "gb300_speedup_lab.walnut_h4k4_lab.g79a_ws3_selfkd_teacher_accel_sm103" not in sys.modules
        SelfKDTeacherHandle.forward_teacher = zero
        from gb300_speedup_lab.walnut_h4k4_lab.tests import test_g79a_ws3_selfkd_teacher_accel_sm103 as cases
        h = cases._handle()
        with cases.install(h) as accel:
            assert not accel._native
            cases._check_class_override(h, accel, calls)
    """)], check=True)


@pytest.fixture
def simulated(monkeypatch):
    monkeypatch.setattr(g, "_eligible", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: True)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
    h = _handle()
    _tap(h, True)
    with install(h) as accel:
        monkeypatch.setattr(accel, "_accelerate", lambda *args: pytest.fail("unsafe acceleration"))
        yield h, accel
    h.close()


@pytest.mark.parametrize("change", ["close", "hook", "policy", "replace", "factory_error", "entry_error"])
def test_amp_revalidation(simulated, change):
    h, accel = simulated
    tap = h.teacher_tap_capture
    calls = []

    @contextmanager
    def enter():
        assert tap._active
        if change == "close":
            accel.close()
        if change == "hook":
            h.model.register_forward_hook(lambda *args: calls.append("hook"))
        if change == "policy":
            h.model.occ = False
        if change == "replace":
            h.model = Teacher().eval()
        if change == "entry_error":
            raise LookupError
        yield

    def factory():
        calls.append("factory")
        if change == "factory_error":
            raise LookupError
        return enter()

    tap.activate()
    tap.holder[0] = torch.ones(1)
    if change.endswith("error"):
        with pytest.raises(LookupError):
            h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=factory)
    else:
        out, feat = h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=factory)
        assert ("occ_logits" in out) == (change != "policy")
        assert (feat is None) == (change == "replace")
        assert accel.active == (change != "close") and accel._owner is None
    assert calls == (["factory", "hook"] if change == "hook" else ["factory"])
    assert not tap._active and tap.holder == [None]


@pytest.mark.parametrize("change", ["nested", "reset", "valid"])
def test_amp_reentry_matches_native(simulated, monkeypatch, change):
    h, accel = simulated
    frames, prompt, valid = _inputs(1)
    requests = []

    def accelerate(x, p, v, want_tap, signature):
        requests.append(want_tap)
        packed = _handle()
        _tap(packed, want_tap)
        return packed.forward_teacher(x, p, valid_objects=v, amp_ctx_factory=nullcontext)

    monkeypatch.setattr(accel, "_accelerate", accelerate)

    def run(handle):
        tap = handle.teacher_tap_capture
        entries = []

        @contextmanager
        def enter():
            entries.append(True)
            assert tap._active and tap.holder == [None]
            if change == "nested":
                _, inner = handle.forward_teacher(frames, prompt, amp_ctx_factory=nullcontext)
                assert inner is not None and not tap._active
            elif change == "reset":
                tap.reset()
            else:
                handle.meta["accepts_valid_objects"] = False
            yield

        result = handle.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=enter)
        assert entries == [True] and not tap._active and tap.holder == [None]
        return result

    native = _handle()
    _tap(native, True)
    expected = run(native)
    actual = run(h)
    torch.testing.assert_close(actual, expected)
    assert (actual[1] is None) == (change != "valid")
    assert not actual[0]["mask_logits"][:, :, 1].any()
    assert requests == {"nested": [True, False], "reset": [False], "valid": []}[change]
    if change == "valid":
        assert h.model.seen[-1][2]["valid_objects"] is valid


@pytest.mark.parametrize("state", ["closed", "grad", "other", "removed", "custom"])
def test_tap_state(simulated, state, monkeypatch):
    h, accel = simulated
    tap = h.teacher_tap_capture
    if state == "closed":
        tap.close()
        monkeypatch.setattr(accel, "_accelerate", lambda x, p, v, want, sig: ({}, want or None))
    elif state == "grad":
        tap._require_grad_enabled = True
    elif state == "other":
        tap.close()
        other = Teacher()
        h.teacher_tap_capture = _DecoderTapCapture(other, require_grad_enabled=False)
    elif state == "removed":
        tap._handle.remove()
    else:
        tap.extra = True
    _, feat = h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
    assert (feat is not None) == (state == "custom")
    assert accel.stats["eager_fallbacks"] == int(state != "closed")


def test_signature_policy_and_invalidation(monkeypatch):
    from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as nv

    h = _handle()
    h.model.config = SimpleNamespace(route={"modes": [("a", int)]})
    sig = lambda: g._dependency_signature(h)
    baseline = sig()
    assert baseline.safe
    h.model.config.route["modes"].append("b")
    assert sig() != baseline
    baseline = sig()
    for key in ("zero_residual", "ic2_causal_proto", "scale_norm_dustbin", "dustbin_ref_tokens",
                "_fov_norm_rope", "_rope_ref_hw", "use_fp8_sdpa", "_frozen_teacher_fp8_eval",
                "asym_kv_pool", "asym_kv_stride", "asym_kv_topk_k", "asym_kv_min_hw", "enable_gqa",
                "causal_temporal", "is_causal"):
        with monkeypatch.context() as mp:
            mp.setattr(h.model.decoder, key, 1, raising=False)
            assert sig() != baseline and sig().safe
    with monkeypatch.context() as mp:
        mp.setattr(nv, "_NVSUBQ_ENABLED", not nv.is_nvsubq_enabled())
        assert sig() != baseline
    with monkeypatch.context() as mp:
        mp.setattr(g.g63a._providers().g29, "_HYENA_GLOBAL_REFS", [77])
        assert sig() != baseline
    h.model.config.extra = object()
    assert not sig().safe
    del h.model.config.extra
    h.model._pre_trunk_wait_fn = lambda: None
    assert not sig().safe
    del h.model._pre_trunk_wait_fn
    with install(h, mode="bf16_exact") as accel:
        accel._signature = baseline
        owner = accel._owner = g._Owner(Teacher(), set(), g.g63a._providers().g29)
        accel._resources.pins = owner.pins
        accel._graphs.update({1: g._Plan(), 2: g._Plan()})
        h.model.decoder.zero_residual = True
        assert accel._check_dependencies(None) != baseline
        assert accel._owner is None and owner._closed and not accel.graph_count
        assert accel.stats["invalidations"] == 1


def test_input_guards_and_fallback():
    x = torch.empty(2, 1, 3, 512, 512, device="meta")
    p = torch.empty(2, 2, 512, 512, device="meta")
    v = torch.ones(2, 2, dtype=torch.bool, device="meta")
    assert g._supported_inputs(x, p.bool(), v)
    assert g._supported_inputs(x, p[:, 0], v[:, :1])
    for bad in (None, x.int(), x[:0], x[:, :0], x[:, :, :2], x[..., :20], x[0]):
        assert not g._supported_inputs(bad, p, v)
    for bad in (None, p.int(), p[:, :0], p[:1], p[..., :20], p[0, 0], p[:, None]):
        assert not g._supported_inputs(x, bad, v)
    for bad in (1, v.float(), v[:1], v[:, 0], v[:, :1], torch.ones(2, 2, dtype=torch.bool)):
        assert not g._supported_inputs(x, p, bad)
    h = _handle()
    with install(h) as accel:
        accel._graphs[1] = g._Plan()
        h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
        assert accel.graph_count == 1 and accel.stats["eager_fallbacks"] == 1


@pytest.fixture
def meta_model():
    return _make_meta_model()


def _make_meta_model(**kwargs):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig

    cfg = VOSModelConfig(family="corr_4d_v3", d_model=2048, n_layers=8, head_dim=128,
                         layer_pattern=tuple("HHAAHHAA"), asym_kv_pool=True, hyena_backend="pytorch",
                         num_registers=4, delta_num_anchors=4, **kwargs)
    with torch.device("meta"):
        return CorrHyena4DV3(cfg).eval()


def test_g80a_k3_geometry(monkeypatch):
    model = _make_meta_model(use_multi_obj_idbank=True, multi_obj_k_train=3, objbank_mode="none")
    h = SelfKDTeacherHandle(SelfKDConfig(weight=1.), model, {"accepts_valid_objects": True})
    _tap(h, True)
    try:
        assert model.id_bank is not None and g._dependency_signature(h).safe
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t.is_meta))
        for batch, t in ((1, 24), (1, 32), (2, 24)):
            frames = torch.empty(batch, t, 3, 1024, 1024, device="meta")
            prompt = torch.empty(batch, 3, 1024, 1024, device="meta")
            valid = torch.ones(batch, 3, dtype=torch.bool, device="meta")
            assert g._supported_model(model, frames)
            assert g._eligible(model, frames, prompt, valid)
    finally:
        h.close()


def test_meta_model_guards(meta_model, monkeypatch):
    model = meta_model
    cfg = model.config
    assert g._supported_model(model)
    handle = SelfKDTeacherHandle(SelfKDConfig(weight=1.), model, {})
    assert g._dependency_signature(handle).safe
    h, a = model.blocks[0].mixer, model.blocks[2].mixer
    for obj, name, value in (
        (cfg, "objbank_mode", "unknown"), (model, "_pre_trunk_wait_fn", lambda: None),
        (cfg, "causal_temporal", True), (model, "registers", None),
        (model, "registers", nn.Parameter(torch.empty(4, 2048, device="meta"))),
        (model.anchor_tok, "num_anchors", 3), (a, "n_kv_heads", 8),
        (model.blocks[0], "causal_temporal", True), (model.blocks[2], "causal_temporal", True),
        (model.blocks[0], "mixer", nn.Identity()), (model.blocks[2], "mixer", nn.Identity()),
        (h, "_eval_filter_cache_enabled", False), (h, "film_mode", "custom"),
        (h, "is_causal", True), (a, "is_causal", True), (a, "causal_temporal", True),
        (a, "asym_kv_pool", False), (a, "asym_kv_stride", 1), (a, "asym_kv_topk_k", 2),
        (a, "enable_gqa", True), (a, "head_dim", 64), (a, "n_heads", 8), (a, "num_heads", 8),
        (a, "_sdpa_override", lambda: None),
        (a, "_run_sdpa", lambda: None), (model.blocks[2], "_run_norm1_qkv_pending", lambda: None),
        (a, "wo", None), (a.wk, "bias", nn.Parameter(torch.empty(1))),
    ):
        with monkeypatch.context() as mp:
            state = vars(obj)
            for table in ("_modules", "_parameters"):
                if name in state.get(table, {}):
                    state = state[table]
                    break
            mp.setitem(state, name, value)
            assert not g._supported_model(model), name
        assert g._supported_model(model), name
    a.use_fp8_sdpa = a._frozen_teacher_fp8_eval = True
    assert not g._supported_model(model)


def test_attention_projection_geometry(meta_model, monkeypatch):
    from second_opt.vos.attention_3d import FlashAttention3D

    block = meta_model.blocks[-1]
    assert g._supported_model(meta_model)
    for name in ("wq", "wk", "wv", "wo"):
        for weight in (None, nn.Parameter(torch.empty(1024, 2048, device="meta"))):
            with monkeypatch.context() as mp:
                mp.setitem(getattr(block.mixer, name)._parameters, "weight", weight)
                assert not g._supported_model(meta_model)
        for dim in ("in_features", "out_features"):
            with monkeypatch.context() as mp:
                mp.setattr(getattr(block.mixer, name), dim, 1024)
                assert not g._supported_model(meta_model)
    with torch.device("meta"):
        block.mixer = FlashAttention3D(2048, n_heads=8, head_dim=128, asym_kv_pool=True).eval()
    assert all(layer.out_features == 1024 for layer in (block.mixer.wq, block.mixer.wk, block.mixer.wv))
    assert not g._supported_model(meta_model)


@pytest.mark.parametrize("method", ["forward", "__call__", "_call_impl"])
def test_preimport_projection_dispatch(method):
    subprocess.run([sys.executable, "-c", dedent("""
        import sys
        from contextlib import nullcontext
        from functools import wraps
        from unittest.mock import patch
        import torch
        from torch import nn
        method = sys.argv[1]
        cls = nn.Linear if method == "forward" else nn.Module
        native = getattr(cls, method)
        projection = nn.Linear(4, 4)
        calls = []

        @wraps(native)
        def replaced(self, *args, **kwargs):
            result = native(self, *args, **kwargs)
            if self is projection:
                calls.append(self)
                return -result
            return result

        assert "gb300_speedup_lab.walnut_h4k4_lab.g79a_ws3_selfkd_teacher_accel_sm103" not in sys.modules
        setattr(cls, method, replaced)
        from gb300_speedup_lab.walnut_h4k4_lab.tests import test_g79a_ws3_selfkd_teacher_accel_sm103 as cases
        g = cases.g
        h = cases._handle()
        h.model = cases._make_meta_model()
        assert not g._supported_model(h.model)
        assert not g._dependency_signature(h).safe
        h = cases._handle()
        h.cfg.teacher_dtype = "fp32"
        h.model.decoder = nn.Sequential(h.model.decoder, projection).eval()
        with cases.install(h) as accel, patch.object(g, "_eligible", return_value=True), \\
                patch.object(torch.cuda, "device", return_value=nullcontext()), \\
                patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            assert accel._native and not g._dependency_signature(h).safe
            h.forward_teacher(*cases._inputs(1)[:2], amp_ctx_factory=nullcontext)
            assert calls == [projection] and accel.stats["eager_fallbacks"] == 1
    """), method], check=True)


@pytest.mark.parametrize("method", ["forward", "__call__", "_call_impl"])
def test_projection_dispatch_descriptor(meta_model, monkeypatch, method):
    h = SelfKDTeacherHandle(SelfKDConfig(weight=1.), meta_model, {})
    baseline = g._dependency_signature(h)
    assert baseline.safe and g._supported_model(meta_model)
    cls = nn.Linear if method == "forward" else nn.Module
    native = getattr(cls, method)

    def replaced(self, *args, **kwargs):
        return -native(self, *args, **kwargs)

    monkeypatch.setattr(cls, method, _DispatchOverride(native, replaced))
    assert getattr(nn.Linear, method) is native
    assert not g._supported_model(meta_model)
    changed = g._dependency_signature(h)
    assert not changed.safe
    assert changed.settings != baseline.settings and changed.modules != baseline.modules


@pytest.mark.parametrize("method", ["__call__", "forward", "_call_impl"])
def test_linear_class_dispatch_invalidates_and_falls_back(meta_model, simulated, monkeypatch, method):
    h, accel = simulated
    _tap(h, False)
    h.cfg.teacher_dtype = "fp32"
    projection = nn.Linear(4, 4)
    h.model.decoder = nn.Sequential(h.model.decoder, projection).eval()
    baseline = accel._signature = g._dependency_signature(h)
    assert baseline.safe and g._supported_model(meta_model)
    native = getattr(nn.Linear, method)
    calls = []

    def replaced(self, *args, **kwargs):
        result = native(self, *args, **kwargs)
        if self is projection:
            calls.append(self)
            return -result
        return result

    monkeypatch.setattr(nn.Linear, method, replaced)
    assert not g._supported_model(meta_model)
    changed = g._dependency_signature(h)
    assert changed.settings != baseline.settings and changed.modules != baseline.modules and not changed.safe
    h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
    assert calls == [projection] and len(h.model.seen) == 1
    assert accel.stats["invalidations"] == accel.stats["eager_fallbacks"] == 1


@pytest.mark.parametrize("method", ["__call__", "_call_impl"])
def test_mixer_class_dispatch(meta_model, monkeypatch, method):
    h = SelfKDTeacherHandle(SelfKDConfig(weight=1.), meta_model, {})
    baseline = g._dependency_signature(h)
    cls = type(meta_model.blocks[2].mixer)
    native = getattr(cls, method)
    monkeypatch.setattr(cls, method, lambda *a, **kw: native(*a, **kw))
    changed = g._dependency_signature(h)
    assert changed.modules != baseline.modules and not changed.safe
    assert not g._supported_model(meta_model)


def test_attention_pooling_geometry(meta_model):
    small = torch.empty(1, 16, 3, 512, 512, device="meta")
    large = torch.empty(1, 24, 3, 1024, 1024, device="meta")
    assert g._supported_model(meta_model, small)
    meta_model.blocks[-1].mixer.asym_kv_min_hw = 64
    assert not g._supported_model(meta_model, small)
    assert g._supported_model(meta_model, large)
    assert not g._supported_model(meta_model, large[:, :1])


@pytest.mark.parametrize("during_entry", [False, True])
def test_exact_native_fallback_disables_global_fft(monkeypatch, during_entry):
    g29 = g.g63a._providers().g29
    monkeypatch.setattr(g29, "_HYENA_GLOBAL_REFS", [1])
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", None, raising=False)
    h = _handle()
    seen = []

    def observe(*args):
        seen.append(g29._hyena_caller_in_scope())

    @contextmanager
    def enter():
        with h.model.register_forward_pre_hook(observe):
            yield

    if during_entry:
        monkeypatch.setattr(g, "_eligible", lambda *args: True)
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    else:
        h.model.register_forward_pre_hook(observe)
    with install(h, mode="bf16_exact") as accel:
        h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=enter if during_entry else nullcontext)
        assert accel.stats["eager_fallbacks"] == 1
        assert seen == [False]
        assert g29._TLS.active_g29_teacher_v2 is None and g29._hyena_caller_in_scope()


@pytest.mark.parametrize("route", ["eager", "fullgraph", "installed_override", "direct_override"])
def test_exact_fft_scope_in_output(monkeypatch, route):
    g29 = g.g63a._providers().g29
    monkeypatch.setattr(g29, "_HYENA_GLOBAL_REFS", [1])
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", None, raising=False)
    h = _handle()
    native = h.forward_teacher

    def delegate(*args, **kwargs):
        return native(*args, **kwargs)

    def encode_scope(module, args, output):
        output["mask_logits"] = torch.full_like(output["mask_logits"], float(g29._hyena_caller_in_scope()))

    if route.endswith("_override"):
        h.forward_teacher = delegate
    args = _inputs(1)[:2]
    with h.model.register_forward_hook(encode_scope), install(h, mode="bf16_exact") as accel:
        assert native(*args, amp_ctx_factory=nullcontext)[0]["mask_logits"].all()
        call = accel.forward_teacher if route == "direct_override" else h.forward_teacher
        if route == "fullgraph":
            call = torch.compile(h.forward_teacher, backend="eager", fullgraph=True)
        for _ in range(2):
            out, _ = call(*args, amp_ctx_factory=nullcontext)
            assert not out["mask_logits"].any()
            assert g29._TLS.active_g29_teacher_v2 is None and g29._hyena_caller_in_scope()


def test_exact_fft_scalar_override(monkeypatch):
    g29 = g.g63a._providers().g29
    previous = SimpleNamespace(enable_hyena_tc_fft_eval=True)
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", previous, raising=False)
    h = _handle()

    def scalar(frames, prompt_in, *, amp_ctx_factory):
        return int(g29._hyena_caller_in_scope())

    h.forward_teacher = scalar
    with install(h, mode="bf16_exact"):
        call = torch.compile(h.forward_teacher, backend="eager", fullgraph=True, isolate_recompiles=True)
        for frames in (torch.ones(1), 1):
            assert call(frames=frames, prompt_in=None, amp_ctx_factory=nullcontext) == 0
            assert g29._TLS.active_g29_teacher_v2 is previous
            assert not getattr(g29._TLS, "_exact_fft_stack", ())


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_exact_fft_compiled_input_aliasing(backend):
    h = _handle()
    h.cfg.teacher_dtype = "fp32"
    native = h.forward_teacher

    def mutate(frames, prompt_in, *, amp_ctx_factory):
        frames.sub_(0.5)
        return native(frames, prompt_in, amp_ctx_factory=amp_ctx_factory)

    def run(call):
        frames = torch.ones(1, 3, 3, 4, 4)
        prompt = frames[:, 0, :2]
        results = []
        for _ in range(2):
            out, _ = call(frames, prompt, amp_ctx_factory=nullcontext)
            results.append((out, frames.clone(), prompt.clone()))
        return results

    def check_compiled(call):
        compiled = torch.compile(call, backend=backend, fullgraph=True, isolate_recompiles=True)
        torch.testing.assert_close(run(compiled), expected, rtol=0, atol=0)

    h.forward_teacher = mutate
    expected = run(h.forward_teacher)
    check_compiled(h.forward_teacher)
    with install(h, mode="bf16_exact") as accel:
        check_compiled(h.forward_teacher)
        check_compiled(accel.forward_teacher)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("case", ["prompt_only", "keywords", "no_frames", "aliased"])
def test_exact_fft_compiled_buffer_write(monkeypatch, backend, case):
    g29 = g.g63a._providers().g29
    previous = SimpleNamespace(enable_hyena_tc_fft_eval=True)
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", previous, raising=False)
    h = _handle()
    seen = []
    fail = False
    buffer = torch.zeros(3)

    @torch.library.custom_op(f"g79a_test::write_{backend}_{case}", mutates_args=("out",))
    def write(prompt: torch.Tensor, out: torch.Tensor) -> None:
        seen.append(g29._hyena_caller_in_scope())
        if fail:
            raise RuntimeError("runtime buffer error")
        out.copy_(prompt)

    @write.register_fake
    def fake(prompt, out):
        pass

    def delegate(frames, prompt_in, *, amp_ctx_factory):
        if case == "aliased":
            frames.sub_(0.5)
        write(prompt_in, buffer)
        return 7

    def renamed(clip, prompt, *, amp_ctx_factory):
        write(prompt, buffer)
        return {}, None

    def restored():
        assert g29._TLS.active_g29_teacher_v2 is previous
        assert not getattr(g29._TLS, "_exact_fft_stack", ())

    frames = None if case == "no_frames" else torch.ones(2)
    prompt = torch.ones_like(buffer)
    if case == "aliased":
        frames = prompt.view(1, 3)
    if case == "keywords":
        h.forward_teacher = renamed
        kwargs = dict(clip=frames, prompt=prompt)
        expected = ({}, None)
    else:
        h.forward_teacher = delegate
        kwargs = dict(frames=frames, prompt_in=prompt)
        expected = 7
    with install(h, mode="bf16_exact") as accel:
        calls = (h.forward_teacher,) if case == "keywords" else (h.forward_teacher, accel.forward_teacher)
        for call in calls:
            compiled = torch.compile(call, backend=backend, fullgraph=True, isolate_recompiles=True)
            seen.clear()
            for i in range(2):
                prompt.add_(1)
                assert compiled(**kwargs, amp_ctx_factory=nullcontext) == expected
                assert seen == [False] * (i + 1)
                assert torch.equal(buffer, prompt)
                restored()
            fail = True
            with pytest.raises(RuntimeError, match="runtime buffer error"):
                compiled(**kwargs, amp_ctx_factory=nullcontext)
            assert seen == [False] * 3
            restored()
            fail = False


@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_exact_fft_compiled_backward(backend):
    h = _handle()

    def differentiable(frames, prompt_in, *, amp_ctx_factory):
        return (frames.square() * prompt_in).sum()

    h.forward_teacher = differentiable
    with install(h, mode="bf16_exact") as accel:
        for call in (h.forward_teacher, accel.forward_teacher):
            compiled = torch.compile(call, backend=backend, fullgraph=True, isolate_recompiles=True)
            frames = torch.arange(4., requires_grad=True)
            prompt = torch.arange(1., 5.)
            compiled(frames, prompt, amp_ctx_factory=nullcontext).backward()
            assert torch.equal(frames.grad, 2 * frames * prompt)


@pytest.mark.parametrize("backend", ["eager", "inductor"])
@pytest.mark.parametrize("override", [True, False])
def test_exact_fft_fullgraph_runtime(monkeypatch, backend, override):
    g29 = g.g63a._providers().g29
    tls = g29._TLS
    monkeypatch.setattr(tls, "active_g29_teacher_v2", None, raising=False)
    inner, h = _handle(), _handle()
    inner.cfg.teacher_dtype = h.cfg.teacher_dtype = "fp32"
    seen = []
    fail = False

    def observe(*args):
        seen.append(g29._hyena_caller_in_scope())
        if fail:
            raise RuntimeError("runtime teacher error")

    name = f"g79a_test::teacher_{backend}_{int(override)}"

    @torch.library.custom_op(name, mutates_args=())
    def opaque(frames: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        out, _ = inner.forward_teacher(frames, prompt, amp_ctx_factory=nullcontext)
        return out["mask_logits"]

    @opaque.register_fake
    def fake(frames, prompt):
        return frames.new_empty((frames.size(0), frames.size(1), *prompt.shape[1:]))

    def run(frames, prompt):
        mask = opaque(frames, prompt)
        traced = torch.full_like(mask, float(g29._hyena_caller_in_scope()))
        return {"mask_logits": mask, "occ_logits": traced}

    def delegate(frames, prompt_in, *, amp_ctx_factory):
        with torch.no_grad(), amp_ctx_factory():
            return run(frames, prompt_in), None

    class RuntimeTeacher(nn.Module):
        def forward(self, frames, prompt, *, return_aux):
            return run(frames, prompt)

    if override:
        h.forward_teacher = delegate
    else:
        h.model = RuntimeTeacher().eval()
    args = _inputs(1)[:2]
    expected = inner.forward_teacher(*args, amp_ctx_factory=nullcontext)[0]["mask_logits"]

    def restored():
        assert tls.active_g29_teacher_v2 is None and g29._hyena_caller_in_scope()
        assert not getattr(tls, "_exact_fft_stack", ())

    g29.patch_g29_hyena_tc_fft_btchw()
    try:
        with inner.model.register_forward_hook(observe), install(h, mode="bf16_exact") as accel:
            assert accel._native != override
            for call in (h.forward_teacher, accel.forward_teacher):
                compiled = torch.compile(call, backend=backend, fullgraph=True, isolate_recompiles=True)
                restored()
                for _ in range(2):
                    seen.clear()
                    out, _ = compiled(*args, amp_ctx_factory=nullcontext)
                    torch.testing.assert_close(out["mask_logits"], expected)
                    assert not out["occ_logits"].any() and seen == [False]
                    restored()
                fail = True
                for invoke in (call, compiled):
                    seen.clear()
                    with pytest.raises(RuntimeError, match="runtime teacher error"):
                        invoke(*args, amp_ctx_factory=nullcontext)
                    assert seen == [False]
                    restored()
                fail = False
    finally:
        g29.unpatch_g29_hyena_tc_fft_btchw()


def test_exact_owns_g29_scope_and_preserves_concurrent_rng(monkeypatch):
    g29 = g.g63a._providers().g29
    monkeypatch.setattr(g29, "_HYENA_GLOBAL_REFS", [1])
    monkeypatch.setattr(g29._TLS, "active_g29_teacher_v2", None, raising=False)
    monkeypatch.setattr(g, "_pack", lambda model, compile: Teacher().eval())
    monkeypatch.setattr(g.g63a, "_engines", lambda *a, **kw: nullcontext())
    h = _handle()

    def forward(*args, **kwargs):
        assert not g29._hyena_caller_in_scope()
        thread = threading.Thread(target=torch.rand, args=(1,))
        thread.start()
        thread.join()
        return {}, None

    monkeypatch.setattr(g, "_forward", forward)
    with install(h, mode="bf16_exact", cuda_graph=False) as accel:
        reference = torch.Generator().set_state(torch.get_rng_state())
        torch.rand(1, generator=reference)
        accel._build(_inputs(1), False, None)
        assert torch.equal(reference.get_state(), torch.get_rng_state())
        assert g29._hyena_caller_in_scope()


def test_cache_names_only_discard_runtime_dicts():
    h = _handle()
    h.model.decoder._rope_cache = (1, 2)
    h.model.decoder.custom_cache = {"policy": True}
    view = g._private_view(h.model, {})
    assert view.decoder._rope_cache == (1, 2)
    assert view.decoder.custom_cache == {"policy": True}
    baseline = g._dependency_signature(h)
    h.model.decoder._rope_cache = (3, 4)
    assert g._dependency_signature(h) != baseline
    h.model.decoder._rope_cache = (1, 2)
    h.model.decoder.custom_cache["policy"] = False
    assert g._dependency_signature(h) != baseline


def test_bounded_private_tables(monkeypatch):
    h = _handle()
    names = ("_rope_cache", "_cached_rope", "_rope_tables", "_asym_rope_tables", "_eval_filter_cache",
             "_coord_cache", "_grid_cache", "_scan_mask_cache", "_ptr_grid_cache", "_causal_mask_cache")
    diagnostics = ("_last_mid_tap", "_last_mid_delta_x", "_pre_occ_last")
    for name in names:
        setattr(h.model.decoder, name, {0: torch.ones(1)})
    for name in diagnostics:
        setattr(h.model.decoder, name, torch.ones(1))
    view = g._private_view(h.model, {})
    for name in names:
        assert not getattr(view.decoder, name) and getattr(h.model.decoder, name)
    for name in diagnostics:
        assert getattr(view.decoder, name) is None and getattr(h.model.decoder, name) is not None
    monkeypatch.setattr(g, "_pack", lambda *args: view)
    monkeypatch.setattr(g.g63a, "_engines", lambda *args, **kwargs: nullcontext())
    refs = []

    def capture(plan, inputs, *args):
        n = inputs[0].size(1)
        table = torch.ones(n)
        refs.append(weakref.ref(table))
        for name in names:
            getattr(view.decoder, name)[n] = table

    monkeypatch.setattr(g._Plan, "capture", capture)
    with install(h, mode="bf16_exact", max_graphs=2) as accel:
        accel._resources.stream = SimpleNamespace(synchronize=lambda: None)
        for n in range(1, 9):
            accel._build((torch.empty(1, n), None, None), False, n)
            assert accel.graph_count == min(n, 2)
            assert all(not getattr(view.decoder, name) for name in names)
            assert [ref() is not None for ref in refs] == [False] * (n - 2) + [True] * min(n, 2)
        assert accel.stats["evictions"] == 6
        accel.evict_graphs()
        assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("on_experts", [False, True])
@torch.no_grad()
def test_checkpoint_hook_does_not_retain_abandoned_accelerator(on_experts):
    from second_opt.vos.gmoe.layers import RoutedExperts

    g29 = g.g63a._providers().g29

    def abandon():
        h = _handle()
        # Exercise the real private packing path with a small CPU trunk.
        for name in ("stem", "patch_embed", "corr_enc", "mid_corr_block"):
            setattr(h.model, name, nn.Identity())
        h.model.blocks = nn.ModuleList(nn.Module() for _ in range(5))
        for block in h.model.blocks:
            block.kind = "H"
            block.mixer = nn.Identity()
            block.mixer._eval_filter_cache = {}
            block.mlp = nn.Module()
        target = h.model.decoder
        if on_experts:
            target = h.model.blocks[4].mlp.experts = RoutedExperts(2, 8, 16)
            assert target.w1._gmoe_owner_experts is target
        h.model.eval()

        def load_hook(*args):
            return h.model

        target.register_load_state_dict_pre_hook(load_hook)
        assert g._dependency_signature(h).safe
        accel = install(h, mode="bf16_hyena", cuda_graph=False, compile_vision=False)
        accel._build(_inputs(1), False, None)
        view = accel._owner.model
        if on_experts:
            packed = view.blocks[4].mlp.experts
            assert packed is not target and packed.w1 is target.w1
            assert not packed._load_state_dict_pre_hooks
        src, aux = torch.ones(1), torch.ones(1)
        accel._owner.eager_pins[0]["spectrum"] = src
        g29._register_eval_kf_side(src, aux, torch.ones(1), 128)
        assert id(src) in g29._EVAL_KF_TC_SIDE and target._load_state_dict_pre_hooks
        return weakref.ref(h), weakref.ref(accel), weakref.ref(view), weakref.ref(aux), id(src), accel._finalizer

    h_ref, accel_ref, view_ref, aux_ref, key, finalizer = abandon()
    gc.collect()
    gc.collect()
    assert h_ref() is accel_ref() is view_ref() is aux_ref() is None
    assert not finalizer.alive
    assert key not in g29._EVAL_KF_TC_SIDE


@pytest.mark.parametrize("release", ["evict", "close"])
def test_g81a_eager_caller_stream(monkeypatch, release):
    g29 = g.g63a._providers().g29
    before = _tables()
    h = _handle()
    h.cfg.teacher_dtype = "fp32"
    h.model.decoder._rope_tables = {}
    h.model.decoder._coord_cache = {}
    view = g._private_view(h.model, {})
    tables = (view.decoder._rope_tables, view.decoder._coord_cache)
    frames, prompt = _k3_input_views(1, 32)
    valid = torch.ones(1, 3, dtype=torch.bool)
    signature = g._dependency_signature(h, frames.device)
    caller = SimpleNamespace(cuda_stream=0)
    syncs, spectra = [], []

    def current(device):
        assert device == frames.device
        return caller

    @contextmanager
    def on_stream(stream):
        assert stream is caller
        yield

    def synchronize(device):
        # The previous spectrum and runtime tables must survive until work drains.
        assert id(spectra[-1]) in g29._EVAL_KF_TC_SIDE
        assert all(tables)
        syncs.append(device)

    monkeypatch.setattr(torch.cuda, "current_stream", current)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: pytest.fail("allocated a side stream"))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *a: pytest.fail("recorded a stream"))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    with install(h, mode="bf16_hyena", cuda_graph=False) as accel:
        owner = accel._owner = g._Owner(view, accel._stages, g29)
        accel._resources.pins = owner.pins

        def run(inputs, *, want_tap):
            assert accel._stream is None and accel._resources.device == frames.device
            assert accel._eager_stream_id == caller.cuda_stream
            if not owner.eager_cache:
                assert not owner.eager_pins and _tables() == before
                src = torch.ones(1)
                spectra.append(src)  # Keep old tensors alive to detect stale side entries.
                filters = owner.eager_cache[view.decoder] = {"spectrum": src}
                owner.eager_pins.append(filters)
                g29._register_eval_kf_side(src, torch.ones(1), torch.ones(1), 128)
                for table in tables:
                    assert not table
                    table[caller.cuda_stream] = torch.ones(1)
            return {"mask_logits": spectra[-1]}, None

        monkeypatch.setattr(accel, "_run", run)
        for sid in (0, 0, 17, 17):
            caller = SimpleNamespace(cuda_stream=sid)
            accel._accelerate(frames, prompt, valid, False, signature)
            assert accel._signature is signature and accel._owner is owner
            assert all(set(table) == {sid} for table in tables)
            assert len(spectra) == (1 if sid == 0 else 2)
            assert syncs == ([] if sid == 0 else [frames.device])
        assert id(spectra[0]) not in g29._EVAL_KF_TC_SIDE
        assert len(owner.eager_cache) == len(owner.eager_pins) == 1
        if release == "evict":
            accel.evict_graphs()
        else:
            accel.close()
        assert owner._closed and not owner.eager_cache and not owner.eager_pins
        assert accel._stream is accel._resources.device is accel._eager_stream_id is None
        assert accel._signature is None and _tables() == before
    assert syncs == [frames.device] * 2


def test_g81a_eager_fallback_invalidates_on_resident_device(monkeypatch):
    h = _handle()
    resident = h.model.offset.device
    frames = torch.empty(1, 32, 3, 1024, 1024, device="meta")
    prompt = torch.empty(1, 3, 1024, 1024, device="meta")
    valid = torch.ones(1, 3, dtype=torch.bool, device="meta")
    syncs, checks = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", syncs.append)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with install(h, cuda_graph=False) as accel:
        accel._resources.device = resident
        accel._eager_stream_id = 0
        accel._signature = g._dependency_signature(h, resident)
        check = accel._check_dependencies

        def check_device(device):
            checks.append(device)
            return check(device)

        monkeypatch.setattr(accel, "_check_dependencies", check_device)
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: t is frames))
        monkeypatch.setattr(accel, "_call_original", lambda *args: None)
        for changed in (False, True):
            if changed:
                h.model.offset.add_(1)
            h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
            assert accel._stream is None and accel.stats["invalidations"] == int(changed)
            assert (accel._resources.device is None) == changed
        assert accel.stats["eager_fallbacks"] == 2
        assert checks == [resident, resident] and syncs == [resident]


def test_g81a_graph_device_change(monkeypatch):
    h = _handle()
    h.cfg.teacher_dtype = "fp32"
    waits, recorded, synced = [], [], []
    caller = SimpleNamespace(wait_stream=lambda stream: waits.append((caller, stream)))

    def side_stream(device):
        side = SimpleNamespace(device=device, wait_stream=lambda stream: waits.append((side, stream)),
                               synchronize=lambda: synced.append(device))
        return side

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", side_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("graph device sync"))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: recorded.append(stream))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    with install(h, cuda_graph=True) as accel:
        monkeypatch.setattr(accel, "_run", lambda inputs, **kw: ({"mask_logits": inputs[0]}, None))
        for device in (torch.device("cpu"), torch.device("meta")):
            frames = torch.empty(1, 32, 3, 1, 1, device=device)
            accel._accelerate(frames, None, None, False, device)
            side = accel._stream
            assert side is not caller and side.device == accel._resources.device == device
            assert accel._signature == device and accel._eager_stream_id is None
            assert waits[-2:] == [(side, caller), (caller, side)]
            assert not accel.graph_count
            accel._graphs[device] = g._Plan()
        assert synced == [torch.device("cpu")] and recorded == [caller, caller]
    assert synced == [torch.device("cpu"), torch.device("meta")]
    assert accel._resources.device is accel._stream is None and not accel.graph_count


@pytest.mark.parametrize("release", ["close", "evict", "invalidate", "abandon"])
def test_eager_spectra_and_gc(monkeypatch, release):
    g29 = g.g63a._providers().g29
    before = _tables()
    view = Teacher().eval()
    mixer = nn.Identity()
    mixer._eval_filter_cache = {}
    view.blocks = [SimpleNamespace(kind="H", mixer=mixer)]
    monkeypatch.setattr(g, "_pack", lambda *args: view)
    builds = []

    def forward(*args, **kwargs):
        filters = mixer._eval_filter_cache
        if "spectrum" not in filters:
            src = filters["spectrum"] = torch.ones(1)
            g29._register_eval_kf_side(src, torch.ones(1), torch.ones(1), 128)
            builds.append(id(src))
        return {}, None

    monkeypatch.setattr(g, "_forward", forward)
    h = _handle()
    accel = install(h, mode="bf16_hyena", cuda_graph=False)
    accel._signature = g._dependency_signature(h)
    for _ in range(12):
        accel._build(_inputs(1), False, None)
    owner = accel._owner
    assert len(builds) == len(owner.eager_cache) == len(owner.eager_pins) == 1
    assert builds[0] in g29._EVAL_KF_TC_SIDE
    assert not mixer._eval_filter_cache
    if release == "abandon":
        plan = accel._graphs[0] = g._Plan()
        src = torch.zeros(1)
        plan.pins.append({"spectrum": src})
        g29._register_eval_kf_side(src, torch.ones(1), torch.ones(1), 128)
        h_ref, a_ref = weakref.ref(h), weakref.ref(accel)
        del h, accel
        gc.collect()
        assert h_ref() is a_ref() is None
        assert not plan.pins and id(src) not in g29._EVAL_KF_TC_SIDE
    else:
        if release == "invalidate":
            h.model.decoder.zero_residual = True
            accel._check_dependencies(None)
        elif release == "evict":
            accel.evict_graphs()
        else:
            accel.close()
        assert accel._owner is None
        accel.close()
    assert owner._closed and not owner.eager_cache and not owner.eager_pins
    assert builds[0] not in g29._EVAL_KF_TC_SIDE and _tables() == before


def test_parity_rejects_scale_and_outliers():
    ref = torch.ones(1024)
    for mode, scale in (("bf16_exact", 1.04), ("fp8_fast", 1.12)):
        _parity(ref, ref, mode)
        with pytest.raises(AssertionError):
            _parity(ref * scale, ref, mode)
        outlier = ref.clone()
        outlier[0] += 1
        with pytest.raises(AssertionError):
            _parity(outlier, ref, mode)


@pytest.mark.parametrize("factory", [install, g.WS3SelfKDTeacherAccel])
def test_g83c_opt_in_guards(factory):
    h = _handle()
    with factory(h) as a:
        assert (a._cap, a._limit, a._low_vram, a._resident_hw_t) == ("auto", 2, False, None)
    for kwargs in (dict(low_vram=1), dict(low_vram=None), dict(low_vram=True),
                   dict(low_vram=True, max_graphs=1), dict(low_vram=True, batch_cap=1),
                   dict(resident_hw_t=(512, 1)), dict(low_vram=True, batch_cap=1, max_graphs=1,
                                                      cuda_graph=False, resident_hw_t=(1024, 24))):
        with pytest.raises((ValueError, TypeError)):
            factory(h, **kwargs)
        assert not set(g._METHODS).intersection(vars(h))
    for bad in ([512, 24], (512,), (1024, 24, 1), (512., 1), (640, 8), (512, True),
                (512, 8.), (512, 0), (512, -1), "1024:24", None):
        with pytest.raises(ValueError, match="resident_hw_t"):
            g.install_g83c_teacher(h, policy="resident", resident_hw_t=bad)
    for policy in ("off", [], None, "invalid", "single", "caller"):
        with pytest.raises(ValueError):
            g.install_g83c_teacher(h, policy=policy, resident_hw_t=(512, 24))
    assert not set(g._METHODS).intersection(vars(h))


@pytest.mark.parametrize("mode", [None, "thread_local"])
@pytest.mark.parametrize("enabled", [True, False])
def test_g83c_capture_kwargs_and_gc(monkeypatch, mode, enabled):
    seen = []
    plan = g._Plan(capture_error_mode=mode)
    plan.pool = SimpleNamespace(id=5)
    monkeypatch.setattr(torch.cuda, "graph", lambda graph, **kw: seen.append(kw) or nullcontext())
    previous = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError), g._capture_graph(plan, 7):
            assert plan.capturing and not gc.isenabled()
            raise RuntimeError
        assert not plan.capturing and gc.isenabled() == enabled
        kwargs = dict(pool=5, stream=7)
        if mode is not None:
            kwargs["capture_error_mode"] = mode
        assert seen == [kwargs]
    finally:
        (gc.enable if previous else gc.disable)()


@pytest.fixture
def low_device(monkeypatch):
    with _fake_low_device(monkeypatch) as device:
        yield device


@contextmanager
def _fake_low_device(monkeypatch):
    """Run real pack ownership, engine scoping, warmup and chunking with fake CUDA handles."""
    before = _tables()
    events, pools, spectra = [], [], []
    g29 = g.g63a._providers().g29
    original_tls = getattr(g29._TLS, "active_g29_teacher_v2", None)
    caller = SimpleNamespace(cuda_stream=1, wait_stream=lambda s: events.append("reverse"))
    side = SimpleNamespace(cuda_stream=2, wait_stream=lambda s: events.append("wait"),
                           synchronize=lambda: events.append("sync"))
    state = SimpleNamespace(events=events, caller=caller, side=side, pools=pools, spectra=spectra,
                            fail=None, chunks=[], eager=[], taps=[])

    def inject(where):
        if state.fail == where:
            state.fail = None
            raise torch.cuda.OutOfMemoryError(where)

    class Pool:
        id = 11

        def __init__(self):
            assert not any(ref() is not None for ref in pools), "two simultaneous pools"
            events.append("pool")
            pools.append(weakref.ref(self))
            inject("allocation")

    class Graph:
        def replay(self):
            inject("replay")
            events.append("replay")

    @contextmanager
    def capture(graph, *, stream, pool, capture_error_mode):
        assert stream is side and pool == 11 and capture_error_mode == "thread_local"
        assert not gc.isenabled()
        inject("begin")
        events.append("capture")
        yield
        inject("end")

    def pack(model, compile_vision, **kwargs):
        if compile_vision:
            assert kwargs == dict(disable_graphs=True)
        inject("pack")
        view = Teacher().eval()
        view._coord_cache = {}
        return view

    @contextmanager
    def engines(model, hw, stages, pins, counts, *, eager_cache):
        eager = eager_cache is not None
        state.eager.append(eager)
        if not eager:
            assert not model._coord_cache and all(id(s) not in g29._EVAL_KF_TC_SIDE for s in spectra)
        filters = {} if not eager else eager_cache.setdefault(model.decoder, {})
        if not filters:
            src = torch.ones(1)
            spectra.append(src)
            filters[0] = [(src,)]
            g29._register_eval_kf_side(src, torch.ones(1), torch.ones(1), 128)
        pins.append(filters)
        yield

    original_forward = g._forward

    def forward(model, inputs, tap, slot):
        state.chunks.append((inputs[0].shape, inputs[2] is not None))
        state.taps.append(tap is not None)
        assert g29._TLS.active_g29_teacher_v2.model is model
        model._coord_cache[inputs[0].shape] = 1
        if state.fail == "invalid":
            raise LookupError("invalid")
        inject("warmup" if gc.isenabled() else "body")
        return original_forward(model, inputs, tap, slot)

    close = g._Plan.close

    def traced_close(plan, provider):
        assert not plan.capturing and events[-1] == "sync"
        events.append("close")
        close(plan, provider)

    monkeypatch.setattr(g._Plan, "close", traced_close)
    monkeypatch.setattr(g, "_forward", forward)
    monkeypatch.setattr(g, "_pack", pack)
    monkeypatch.setattr(g.g63a, "_engines", engines)
    monkeypatch.setattr(g.g63a, "_pin_hyena_tables", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "MemPool", Pool)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: side)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("device_sync"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: events.append(("record", s.cuda_stream)))
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    with torch.no_grad():
        yield state
    assert getattr(g29._TLS, "active_g29_teacher_v2", None) is original_tls
    assert _tables() == before
    assert all(ref() is None for ref in pools)


def _low_call(accel, hw=1024, t=24, *, batch=1, tap=False, valid=False):
    frames = torch.ones(batch, t, 3, 1, hw)
    prompt = torch.ones(batch, 1, 1, hw)
    mask = torch.ones(batch, 1, dtype=torch.bool) if valid else None
    return accel._accelerate(frames, prompt, mask, tap, "signature")


def test_g83c_single_pre_evict_and_owned(low_device, monkeypatch):
    d = low_device
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda x: x.ndim >= 2))
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as a:
        out, feat = _low_call(a, tap=True, valid=True)
        assert d.events.count(("record", 2)) == 3
        assert d.events.count(("record", 1)) == 3
        plan = next(iter(a._graphs.values()))
        saved = out["mask_logits"].clone(), feat.clone()
        plan.outputs[0]["mask_logits"].zero_()
        plan.outputs[1].zero_()
        for h, t in ((1024, 24), (512, 24), (1024, 24), (1024, 8), (1024, 24)):
            _low_call(a, h, t, tap=True, valid=True)
            assert a.graph_count == 1 and a._resources._pending_plan is None
        assert (a.stats["captures"], a.stats["evictions"], a.stats["graph_hits"]) == (5, 4, 1)
        assert a.stats["replays"] == 6 and a.stats["packs"] == 1
        assert [x for x in d.events if x in ("pool", "close")] == ["pool", "close"] * 4 + ["pool"]
        assert plan.pool is None and not plan.pins
    assert torch.equal(out["mask_logits"], saved[0]) and torch.equal(feat, saved[1])


def test_g83c_resident_first_complete_key_and_cache_isolation(low_device):
    d = low_device
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="resident", resident_hw_t=(1024, 24)) as a:
        _low_call(a, 512, 24)
        owner = a._owner
        assert a.graph_count == 0 and owner.eager_pins and owner.eager_cache
        _low_call(a, batch=2)
        assert owner is a._owner and not owner.eager_pins and not owner.eager_cache
        key, plan = next(iter(a._graphs.items()))
        table, = plan.tables
        snapshot = table.copy()
        for kwargs in [dict(hw=512), dict(t=8), dict(tap=True), dict(valid=True)]:
            result, feat = _low_call(a, **kwargs)
            assert result["mask_logits"].shape[1] == kwargs.get("t", 24)
            assert (feat is not None) == kwargs.get("tap", False)
            assert a._graphs[key] is plan and plan.tables[0] is table and table == snapshot
            _low_call(a)
        assert a.stats["captures"] == 1 and a.stats["resident_hits"] == a.stats["graph_hits"] == 5
        assert a.stats["accelerated_eager"] == a.stats["eager_bypasses"] == 5 and not a.stats["evictions"]
        assert a.stats["packs"] == 1 and d.events.count("pool") == 1
        assert not a.stats["eager_fallbacks"] and len(owner.eager_pins) == 1
        a.evict_graphs()
        assert owner._closed and not owner.eager_pins and not plan.tables and not a.graph_count
        _low_call(a, valid=True)
        assert a.stats["captures"] == 2 and key not in a._graphs


def test_g83c_caller_stream_chunks(low_device):
    d = low_device
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="caller") as a:
        out, feat = _low_call(a, batch=2, tap=True, valid=True)
        assert feat.shape[0] == out["mask_logits"].shape[0] == 2
        assert d.eager == [True, True] and a.stats["accelerated_eager"] == 2
        d.caller.cuda_stream = 3
        _low_call(a)
        assert a._stream is None and not d.pools and d.events == ["device_sync"]
        assert a._eager_stream_id == 3 and all(shape[0] == 1 for shape, _ in d.chunks)


@pytest.mark.parametrize("phase", ["allocation", "warmup", "pack"])
def test_g83c_retry_once_full_batch_and_sticky_demotion(low_device, phase):
    d = low_device
    d.fail = phase
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as a:
        out, feat = _low_call(a, batch=2, tap=True, valid=True)
        assert out["mask_logits"].shape[0] == feat.shape[0] == 2
        assert a._demoted and a._graph and not a.graph_count and a._stream is None
        assert a._resources._pending_plan is None
        assert a.stats["failed_builds"] == a.stats["oom_recoveries"] == 1
        assert a.stats["accelerated_eager"] == 2 and not a.stats["captures"]
        assert "reverse" not in d.events and d.events.count("sync") == d.events.count("close") == 1
        assert all(d.taps) and all(shape[0] == 1 and valid for shape, valid in d.chunks)
        assert not any(ref() is not None for ref in d.pools)
        a.evict_graphs()
        _low_call(a, hw=512)
        assert a.stats["accelerated_eager"] == 3 and not a.graph_count


@pytest.mark.parametrize("phase", ["invalid", "begin", "body", "end", "replay"])
def test_g83c_never_retry_unsafe_failures(low_device, phase):
    low_device.fail = phase
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as a:
        with pytest.raises(LookupError if phase == "invalid" else torch.cuda.OutOfMemoryError):
            _low_call(a, tap=True)
        assert gc.isenabled() and not a._demoted and a._resources._pending_plan is None
        assert not a.graph_count and a._owner is a._stream is None
        assert not a.stats["oom_recoveries"] and not a.stats["accelerated_eager"]


def test_g83c_second_failure_propagates(low_device, monkeypatch):
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("injected")

    monkeypatch.setattr(g, "_forward", fail)
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as a:
        with pytest.raises(torch.cuda.OutOfMemoryError, match="injected"):
            _low_call(a)
        assert a.stats["oom_recoveries"] == 1 and a.stats["failed_builds"] == 2
        assert a._resources._pending_plan is None and a._owner is None


def test_g83c_abandoned_resident_and_eager_pins(low_device):
    h = _handle()
    a = g.install_g83c_teacher(h, policy="resident", mode="bf16_exact", resident_hw_t=(1024, 24))
    _low_call(a)
    _low_call(a, hw=512)
    refs = [weakref.ref(x) for x in (h, a, a._owner, a._owner.model)]
    finalizer = a._finalizer
    del h, a
    gc.collect()
    assert not finalizer.alive and all(ref() is None for ref in refs)


def test_g83c_failed_stream_drain_prevents_retry(low_device):
    def fail_sync():
        low_device.events.append("sync")
        raise RuntimeError("unhealthy stream")

    sync = low_device.side.synchronize
    low_device.side.synchronize = fail_sync
    low_device.fail = "warmup"
    h, votes = _handle(), []
    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as a:
        a._retry_vote = lambda status: votes.append(status) or status
        with pytest.raises(RuntimeError, match="unhealthy stream"):
            _low_call(a)
        assert votes == [g._FATAL] and not a.stats["oom_recoveries"]
        plan, owner = a._resources._pending_plan, a._owner
        assert plan.pool is not None and plan.pins and not owner._closed
        assert a._resources._quarantined and "close" not in low_device.events
        with pytest.raises(RuntimeError, match="quarantined"):
            _low_call(a)
        a._retry_vote = None
        with pytest.raises(RuntimeError, match="quarantined"):
            h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
        with pytest.raises(RuntimeError, match="unhealthy stream"):
            a.close()
        assert a.active and a._finalizer.alive and a._owner is owner
        assert a._resources._pending_plan is plan and not owner._closed
        low_device.side.synchronize = sync
        a.evict_graphs()
        assert owner._closed and a._owner is None and plan.pool is None and not plan.pins
        assert a._resources._pending_plan is None and not a._resources._quarantined
        _low_call(a)
        assert a.graph_count == 1


@pytest.mark.parametrize("local_failure", [False, True])
def test_g83c_rank_vote_restarts_whole_call_once(low_device, local_failure):
    import sys

    votes = []

    def vote(status):
        assert sys.exception() is None and gc.isenabled()
        votes.append(status)
        return g._RETRY if len(votes) == 1 else status

    if local_failure:
        low_device.fail = "warmup"
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as a:
        a._retry_vote = vote
        out, _ = _low_call(a, batch=2)
        assert votes == [g._RETRY if local_failure else g._OK, g._OK] and not a.graph_count
        assert out["mask_logits"].shape[0] == 2 and a.stats["accelerated_eager"] == 2
        assert a.stats["replays"] == (0 if local_failure else 2)
        _low_call(a)
        assert votes[2:] == [g._OK] and a.stats["oom_recoveries"] == 1


def test_g83c_close_restores_two_native_steps_bitwise():
    h = _handle()
    _tap(h, True)
    frames, prompt, valid = _inputs(1)
    call = partial(h.forward_teacher, frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
    expected = call()
    for policy in ("caller", "single", "resident"):
        shape = (1024, 24) if policy == "resident" else None
        with g.install_g83c_teacher(h, policy=policy, resident_hw_t=shape) as lease:
            actual = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
            assert lease.stats == Counter(eager_fallbacks=1)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for _ in range(2):
            actual = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    h.close()


def test_g83c_public_retry_preserves_amp_tap_and_valid(low_device, monkeypatch):
    h = _handle()
    _tap(h, True)
    frames, prompt, valid = _inputs(2)
    expected = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=nullcontext)
    monkeypatch.setattr(g, "_eligible", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
    low_device.fail = "warmup"
    entries = []

    @contextmanager
    def amp():
        entries.append("enter")
        yield
        entries.append("exit")

    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as lease:
        actual = h.forward_teacher(frames, prompt, valid_objects=valid, amp_ctx_factory=amp)
        assert entries == ["enter", "exit"]
        assert lease.stats["oom_recoveries"] == 1 and not lease.stats["eager_fallbacks"]
        assert h.teacher_tap_capture.holder == [None] and not h.teacher_tap_capture._active
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    h.close()


@pytest.mark.parametrize("phase", ["stream", "wait", "conversion"])
def test_g83c_pre_capture_setup_oom(low_device, monkeypatch, phase):
    votes = []
    h = _handle()
    h.cfg.teacher_dtype = "bf16"

    def fail_wait(stream):
        low_device.events.append("wait" if stream is low_device.caller else "reverse")
        raise torch.cuda.OutOfMemoryError("event allocation")

    low_device.caller.wait_stream = fail_wait
    if phase == "stream":
        def fail(device):
            raise torch.cuda.OutOfMemoryError("stream allocation")

        monkeypatch.setattr(torch.cuda, "Stream", fail)
    elif phase == "wait":
        low_device.side.wait_stream = fail_wait
    else:
        convert = torch.Tensor.bfloat16
        calls = []

        def convert_input(tensor):
            calls.append(tensor.shape)
            if len(calls) == 2:
                raise torch.cuda.OutOfMemoryError("prompt conversion")
            return convert(tensor)

        monkeypatch.setattr(torch.Tensor, "bfloat16", convert_input)
    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as lease:
        lease._retry_vote = lambda status: votes.append(status) or status
        out, _ = _low_call(lease, batch=2)
        assert votes == [g._RETRY, g._OK]
        assert lease._demoted and lease._stream is None and not lease.graph_count
        assert lease.stats["oom_recoveries"] == 1 and lease.stats["accelerated_eager"] == 2
        assert out["mask_logits"].size(0) == 2
        assert low_device.events.count("wait") == low_device.events.count("sync") == int(phase != "stream")
        assert "reverse" not in low_device.events


@pytest.mark.parametrize("failed_sync", [False, True])
def test_g83c_unsafe_stream_failure_is_fatal(low_device, failed_sync):
    def fail(*args):
        raise torch.cuda.OutOfMemoryError("unsafe stream")

    votes = []
    with g.install_g83c_teacher(_handle(), mode="bf16_exact", policy="single") as lease:
        lease._retry_vote = lambda status: votes.append(status) or status
        sync = low_device.side.synchronize
        if failed_sync:
            low_device.side.wait_stream = low_device.side.synchronize = fail
        else:
            low_device.caller.wait_stream = fail
        with pytest.raises(torch.cuda.OutOfMemoryError, match="unsafe stream"):
            _low_call(lease)
        low_device.side.synchronize = sync
        assert votes == [g._FATAL] and not lease._demoted
        assert lease._resources._quarantined == failed_sync


def test_g83c_close_quarantines_live_capture_and_retries(low_device, monkeypatch):
    h = _handle()
    lease = g.install_g83c_teacher(h, mode="bf16_exact", policy="single")
    resources = lease._resources
    resources.device, resources.stream = torch.device("cuda"), low_device.side
    resources._pending_plan = plan = g._Plan()
    capturing = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    with pytest.raises(RuntimeError, match="still capturing"):
        lease.close()
    assert lease.active and lease._finalizer.alive and h.forward_teacher is lease._binding
    assert resources._pending_plan is plan and not low_device.events
    with pytest.raises(RuntimeError, match="quarantined"):
        _low_call(lease)
    with pytest.raises(RuntimeError, match="quarantined"):
        h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
    capturing = False
    lease.close()
    assert not lease.active and not lease._finalizer.alive and resources._pending_plan is None
    assert low_device.events == ["sync", "close"] and "forward_teacher" not in vars(h)


@pytest.mark.parametrize("failure", ["capture", "sync"])
def test_g83c_abandoned_quarantine_retries_on_later_close(low_device, monkeypatch, failure):
    h = _handle()
    lease = g.install_g83c_teacher(h, mode="bf16_exact", policy="single")
    _low_call(lease)
    resources = lease._resources
    # Keep the simulated graph, pool and pins on the provisional plan at abandonment.
    resources._pending_plan = plan = lease._graphs.popitem()[1]
    resources.device = torch.device("cuda")
    owner_id = id(lease._owner)
    blocked = True
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: blocked and failure == "capture")

    def sync():
        if blocked and failure == "sync":
            raise RuntimeError("unhealthy stream")
        low_device.events.append("sync")

    low_device.side.synchronize = sync
    ref, finalizer = weakref.ref(resources), lease._finalizer
    del h, lease, resources
    gc.collect()
    assert not finalizer.alive and ref() in g._QUARANTINED_RESOURCES
    assert id(ref()._abandoned_owner) == owner_id and ref()._quarantined
    # A second failed attempt must keep ownership, even across unrelated leases.
    install(_handle()).close()
    assert ref() in g._QUARANTINED_RESOURCES and ref()._pending_plan is plan
    assert plan.pool is not None and plan.pins and "close" not in low_device.events
    blocked = False
    install(_handle()).close()
    gc.collect()
    assert ref() is None and not g._QUARANTINED_RESOURCES
    assert plan.pool is None and not plan.pins and low_device.events[-2:] == ["sync", "close"]


def test_g83c_interrupted_quarantine_retry_preserves_both_plans(monkeypatch):
    abandoned = {g._Resources(), g._Resources()}
    monkeypatch.setattr(g, "_QUARANTINED_RESOURCES", abandoned.copy())
    attempts = []

    def synchronize(resource):
        attempts.append(resource)
        if len(attempts) == 1:
            raise KeyboardInterrupt

    for resource in abandoned:
        resource._quarantined = True
        resource._pending_plan = g._Plan()
        resource.stream = SimpleNamespace(synchronize=partial(synchronize, resource))

    with pytest.raises(KeyboardInterrupt):
        g._Resources().release()
    assert len(attempts) == 1 and g._QUARANTINED_RESOURCES == abandoned
    assert all(r._pending_plan is not None and r._quarantined for r in abandoned)
    g._Resources().release()
    assert set(attempts[1:]) == abandoned and not g._QUARANTINED_RESOURCES
    assert all(r._pending_plan is None and not r._quarantined for r in abandoned)


@pytest.mark.parametrize("cleanup", ["drain_g29_gc", "_drain_dead_eval_kf_locked"])
def test_g83c_cleanup_failure_retires_owner_before_next_forward(low_device, monkeypatch, cleanup):
    h = _handle()
    frames, prompt, _ = _inputs(1)
    monkeypatch.setattr(g, "_eligible", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)

    def fail():
        raise RuntimeError("G29 cleanup failed")

    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as lease:
        call = partial(h.forward_teacher, frames, prompt, amp_ctx_factory=nullcontext)
        call()
        owner, resources = lease._owner, lease._resources
        plan, = lease._graphs.values()
        owner.eager_cache[owner.model.decoder] = {0: torch.ones(1)}
        with monkeypatch.context() as inject:
            inject.setattr(owner.g29, cleanup, fail)
            with pytest.raises(RuntimeError, match="G29 cleanup failed"):
                lease.evict_graphs()
            assert owner._closed and not owner.eager_cache
            assert lease._owner is lease._signature is lease._eager_stream_id is None
            assert resources.pins is resources.stream is resources.device is resources._pending_plan is None
            assert not lease.graph_count and plan.pool is None and not plan.pins
            assert resources._quarantined
            with pytest.raises(RuntimeError, match="quarantined"):
                call()
            assert lease.stats["packs"] == lease.stats["captures"] == 1
        lease.evict_graphs()
        call()
        assert lease._owner is not owner and not lease._owner._closed
        assert lease.stats["packs"] == lease.stats["captures"] == 2


def test_g83c_concurrent_forward_waits_for_healthy_build(low_device, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    h = _handle()
    frames, prompt, _ = _inputs(1)

    def call():
        return h.forward_teacher(frames, prompt, amp_ctx_factory=nullcontext)

    monkeypatch.setattr(g, "_eligible", lambda *args: True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
    building, waiting, resume = (threading.Event() for _ in range(3))
    capture = g._Plan.capture

    def pause(plan, *args):
        assert lease._resources._pending_plan is plan
        building.set()
        assert resume.wait(20)
        capture(plan, *args)

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                waiting.set()
                lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    monkeypatch.setattr(g._Plan, "capture", pause)
    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as lease:
        lock = lease._lock
        lease._lock = ObservedLock()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(call)
            try:
                assert building.wait(10)
                second = pool.submit(call)
                assert waiting.wait(10) and not second.done()
            finally:
                resume.set()
            torch.testing.assert_close(first.result(), second.result())
        assert lease.stats["captures"] == lease.stats["graph_hits"] == 1
        assert lease.stats["replays"] == 2 and not lease._resources._quarantined


@pytest.mark.parametrize("phase", ["invalid", "begin", "body", "end", "replay", "ineligible"])
def test_g83c_fatal_vote_including_public_rejection(low_device, phase):
    votes = []
    h = _handle()
    with g.install_g83c_teacher(h, mode="bf16_exact", policy="single") as lease:
        lease._retry_vote = lambda status: votes.append(status) or status
        low_device.fail = phase
        if phase == "ineligible":
            with pytest.raises(RuntimeError, match="ineligible"):
                h.forward_teacher(*_inputs(1)[:2], amp_ctx_factory=nullcontext)
        else:
            with pytest.raises((LookupError, torch.cuda.OutOfMemoryError)):
                _low_call(lease)
        assert votes == [g._FATAL] and not lease._demoted


def _g83c_gloo_worker(rank, url):
    from datetime import timedelta
    from gb300_speedup_lab.walnut_h4k4_lab import g83c_endpoint_preserving_t64_sampler as sampler

    dist = torch.distributed
    with ExitStack() as stack:
        dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        stack.callback(dist.destroy_process_group)
        # Exercise the production MAX collective and the full simulated graph path.
        patcher = stack.enter_context(pytest.MonkeyPatch.context())
        patcher.setattr(dist, "new_group", partial(dist.new_group, timeout=timedelta(seconds=30)))
        device = stack.enter_context(_fake_low_device(patcher))
        patcher.setattr(g, "_eligible", lambda *args: True)
        patcher.setattr(torch.cuda, "device", lambda device: nullcontext())
        patcher.setattr(torch, "is_autocast_enabled", lambda *args: args == ("cuda",))
        patcher.setattr(torch, "get_autocast_dtype", lambda *args: torch.bfloat16)
        h = _handle()
        lease = stack.enter_context(g.install_g83c_teacher(h, policy="single", mode="bf16_exact"))
        lease._retry_vote = sampler._retry_vote(stack)
        frames, prompt, _ = _inputs(1)
        call = partial(h.forward_teacher, frames, prompt, amp_ctx_factory=nullcontext)
        call()
        if rank == 0:
            device.fail = "replay"
        with pytest.raises(RuntimeError, match="replay" if rank == 0 else "another rank"):
            call()
        assert not lease._demoted and lease.stats["replays"] == 1 + rank
        # A fatal vote also wins over a safe pre-capture OOM.
        lease.evict_graphs()
        device.fail = "warmup" if rank else "replay"
        with pytest.raises(RuntimeError, match="replay" if rank == 0 else "another rank"):
            call()
        assert not lease._demoted and not lease.stats["oom_recoveries"]
        if rank:
            device.fail = "warmup"
        call()
        assert lease._demoted and lease.stats["oom_recoveries"] == 1


def test_g83c_gloo_fatal_replay_on_one_rank(tmp_path):
    torch.multiprocessing.spawn(_g83c_gloo_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)
