"""Run G32 against either walnut_pr2b_src/src or walnut_pr2c_src/src on PYTHONPATH."""

import importlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch._functorch import config
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import (
    g32_pr2b_tbank1_amp_vram_and_stack_sm103 as g,
)
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import (
    DEVICES,
    NoReadback,
    _case,
    _check_drm_kernel,
    exact,
    graft_harness,
    ob,
    requires_ob,
    same_state,
)


PR2C = hasattr(ob, "_valid_descriptor")


@pytest.fixture(autouse=True)
def clean_install():
    torch.manual_seed(123)
    try:
        yield
    finally:
        g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()


@requires_ob
def test_full_window_occupancy_at_admission_threshold():
    kw = _case("a1b", n=1)
    # The scalar and vector sigmoid paths can straddle 0.48 at this logit.
    kw["occ_logits"].fill_(-0.08004269003868103)
    kw["occ_logits"][0, -1, 1] = torch.nan
    _check_write(kw)


def _check_write(kw):
    expected = ob.update_object_bank_post_chunk(**kw)
    with NoReadback():
        actual = g.update_object_bank_post_chunk(**kw)
    same_state(actual, expected)
    return actual


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1d", "a2"])
def test_prompt_and_part_recovery(mode):
    kw = _case(mode, n=0)
    out = kw["dec_out"] or kw["mid_out"]
    prompt = out["live_prompt_proto"] = out["live_prompt_proto"].clone()
    prompt[0].zero_()
    parts = out["live_part_protos"] = out["live_part_protos"].clone()
    parts[1, 0].zero_()
    state = kw["incoming_state"] = _check_write(kw)
    valid = state.dec_fg_valid if mode == "a2" else state.prompt_valid
    assert valid[0, 0].item() == (not PR2C)
    if PR2C and mode != "a2":
        assert not state.part_valid[0].any()
        assert state.part_valid[1].tolist() == [False, True]

    # Retry missing slots without overwriting already valid immutable ones.
    prompt[0].copy_(prompt[2])
    parts[1, 0, 0] = 1.0
    parts[1, 1] = parts[1, 1].roll(1)
    recovered = _check_write(kw)
    if PR2C:
        active = recovered.dec_fg_proto if mode == "a2" else recovered.prompt_proto
        exact(active[0], prompt[0])
    if mode != "a2":
        assert recovered.part_valid[:3].all()
        exact(recovered.immutable_part_protos[1, 1], state.immutable_part_protos[1, 1])


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1c", "a1d", "a2"])
def test_invalid_evidence_and_suffix_clock(mode):
    kw = _case(mode, n=2)
    out = kw["dec_out"] or kw["mid_out"]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        seed = kw["incoming_state"] = _check_write(kw)
        kw["occ_logits"][0, -2, 0] = torch.nan
        kw["pred_iou"] = torch.ones_like(kw["occ_logits"])
        kw["pred_iou"][0, -1, 0] = torch.inf
        out["admit_prob"] = out["admit_prob"].clone()
        out["admit_prob"][1, -2] = -torch.inf
        out["writer_tok"][1, -1].zero_()
        out["writer_tok"][2, -1, ..., 1] = torch.nan
        after = _check_write(kw)
    exact(after.global_frame_step, seed.global_frame_step + 2)
    if PR2C:
        exact(after.occ_streak[:2], seed.occ_streak[:2])
        exact(after.recent_step[:2], seed.recent_step[:2])
        if mode == "a2":
            exact(after.dec_comp_valid[:2], seed.dec_comp_valid[:2])
        elif mode in ("a1c", "a1d"):
            assert after.drm_age[0, 0] == seed.drm_age[0, 0] + 2


@requires_ob
@pytest.mark.parametrize("confirmed", [False, True])
def test_normalized_negative_blend_cap(confirmed):
    # Both descriptors pass the cap independently. Their normalized blend
    # crosses it on either reinforcement or promotion.
    kw = _case("a1d", n=2 if confirmed else 1)
    kw["mask_logits"].fill_(-12.0)
    writer = kw["mid_out"]["writer_tok"]
    writer.zero_()
    writer[..., 0] = 0.795
    writer[..., 1] = (1 - 0.795**2) ** 0.5
    seed = kw["incoming_state"] = _check_write(kw)
    assert seed.drm_valid[0, 0].item() == confirmed
    kw["objbank_update_last_n"] = 1
    writer[..., 1] = 0.4
    writer[..., 2] = (1 - 0.795**2 - 0.4**2) ** 0.5
    after = _check_write(kw)
    if PR2C:
        exact(after.drm_protos, seed.drm_protos)
        exact(after.prov_neg_protos, seed.prov_neg_protos)
        exact(after.prov_neg_count, seed.prov_neg_count)
    else:
        assert after.drm_protos[0, 0, 0] > 0.8


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1d", "a2"])
def test_native_mass_reductions(mode):
    # Small CPU inputs can produce identical sums with different reduction
    # shapes. Compare the actual spatial reductions with the upstream writer.
    kw = _case(mode, n=3)
    pixels = kw["mask_logits"].shape[-2:].numel()

    class RecordMass(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.reductions = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (
                torch.ops.aten.sum.default,
                torch.ops.aten.sum.dim_IntList,
            ) and args[0].shape[-1:] == (pixels,):
                self.reductions.append((func, args[0].shape, args[0].stride(), args[1:]))
            return func(*args, **(kwargs or {}))

    with RecordMass() as native:
        expected = ob.update_object_bank_post_chunk(**kw)
    with NoReadback(), RecordMass() as fast:
        actual = g.update_object_bank_post_chunk(**kw)
    assert native.reductions and fast.reductions == native.reductions
    same_state(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
def test_peak_nan_maximum(device, weighted):
    x = torch.tensor([[[torch.nan, 0.25, 0.0]]], device=device, requires_grad=True)
    valid = torch.tensor([[True, True, False]], device=device)
    w = torch.ones_like(valid, dtype=torch.float32, requires_grad=True) if weighted else None
    inputs = (x, w) if weighted else (x,)
    expected = torch.autograd.grad(g._peak_torch(x, valid, w).sum(), inputs)
    actual = torch.autograd.grad(g._peak(x, valid, w).sum(), inputs)
    exact(expected[0], x.new_tensor([[[0.0, torch.nan, 0.0]]]))
    exact(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_opcheck(device):
    x = torch.randn(2, 5, 7, device=device).transpose(1, 2).requires_grad_()
    w = torch.rand(2, 5, device=device, requires_grad=True)
    v = w > 0.25
    y = g._peak(x, v, w).detach()
    low = x.detach().bfloat16()
    # Backward needs the maximum from the matching forward. A different
    # dtype or weighting can leave no ties and correctly produce NaNs.
    low_y = g._peak(low, v, w.detach())
    unweighted_y = g._peak(x.detach(), v, None)
    cases = [
        ("peak", (x, v, w)),
        ("peak", (x, v, None)),
        ("peak", (low, v, w)),
        ("peak_grad", (x.detach(), v, w.detach(), y, torch.randn_like(y))),
        ("peak_grad", (low, v, w.detach(), low_y, y.bfloat16())),
        ("peak_grad", (x.detach(), v, None, unweighted_y, y.bfloat16())),
        ("clean", (x, True)),
        ("clean", (x.to(torch.bfloat16), False)),
        (
            "refine",
            (
                x[:, None],
                x[:, None].clone(),
                torch.rand(2, 7, 7, 5, device=device, requires_grad=True),
            ),
        ),
        ("refine", (low[:, None], x[:, None], torch.rand(2, 7, 7, 5, device=device))),
        ("spatial_peak", (x[:, None],)),
        ("dots", (x.detach(), w.detach()[:, None])),
        ("attention_mask", (x[:, None], v, 0.25, False)),
        ("iou_terms", (x.detach(), torch.rand_like(x), torch.ones_like(x))),
        ("iou_terms", (low, torch.rand_like(x), torch.ones_like(low))),
    ]
    for name, args in cases:
        namespace = "g32_tbank1" if name in ("peak", "peak_grad", "dots") else "g31_tbank1"
        op = getattr(getattr(torch.ops, namespace), name).default
        for key in ("AutocastCUDA", "AutocastCPU", "Meta"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(namespace + "::" + name, key)
        result = torch.library.opcheck(
            op,
            args,
            test_utils=(
                "test_schema",
                "test_autograd_registration",
                "test_faketensor",
                "test_aot_dispatch_dynamic",
            ),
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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fullgraph_training(device, dtype):
    module = ob.RevisedTBank1MidBranch(8, d_bank=8, num_parts=2).to(device)
    x = torch.randn(2, 3, 2, 3, 8, device=device, dtype=dtype, requires_grad=True)
    y = torch.rand(2, 3, 1, 4, 6, device=device)

    def train(x, y):
        mid = module(x, y[:, 0])
        loss, _ = ob.compute_objbank_writer_aux_loss({"mid": mid}, mask_logits=y, target_masks=y)
        return loss + mid["hidden_bank"].mean() + (x + mid["delta_x_bk"]).float().square().mean()

    def run(fn):
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = fn(x, y)
        return loss, torch.autograd.grad(loss, (x, *module.parameters()), allow_unused=True)

    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    expected = run(train)
    with config.patch(backward_pass_autocast="off"):
        exact(run(torch.compile(train, fullgraph=True, backend="aot_eager")), expected)


@pytest.fixture
def static_ddp():
    if dist.is_initialized():
        pytest.skip("requires an isolated process group")
    # The fake transport runs the real DDP reducer without binding a TCP socket.
    backend = os.environ.get("G32_DDP_BACKEND", "fake")
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        yield lambda module: _wrap_ddp(module, backend)
    finally:
        dist.destroy_process_group()


def _wrap_ddp(module, backend):
    ddp = torch.nn.parallel.DistributedDataParallel(module, static_graph=True)
    if backend == "fake":

        def identity(state, bucket):
            done = torch.futures.Future()
            done.set_result(bucket.buffer())
            return done

        ddp.register_comm_hook(None, identity)
    return ddp


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d"])
def test_ddp_static_graph(mode, static_ddp):
    module = ob.RevisedTBank1MidBranch(8, mode=mode, d_bank=8, num_parts=2)
    g.install_g32_pr2b_tbank1_amp_vram_and_stack(module)
    ddp = static_ddp(module)
    x = torch.randn(2, 3, 2, 3, 8)
    roles = [module.role_pos, module.role_neg] if module.enable_drm_bank else [module.role_pos]
    state = None
    for value in (0.0, 1.0, 0.0):
        ddp.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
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
    tap = torch.randn(1, t, 2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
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
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = fn(**params)
            total = sum(v.square().mean() for v in out.values() if v.requires_grad)
        return out, torch.autograd.grad(total, (x, tap, *head.parameters()), allow_unused=True)

    g.install_g32_pr2b_tbank1_amp_vram_and_stack(head)
    expected = run(head)
    with config.patch(backward_pass_autocast="off"):
        actual = run(torch.compile(head, fullgraph=True, backend="aot_eager"))
    exact(actual[0], expected[0])
    # AOT decomposes the GroupNorm parameter-gradient reductions.
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-6, atol=1e-7)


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
    # Exercise the fractional DRM cap through the kernel itself. A one-ULP
    # change in this dot product can flip the double-precision comparison.
    candidate = torch.tensor([5.0, 1, 2, 3, 1, 3, 1, 0])
    candidate = candidate / candidate.norm()
    prompt = torch.full_like(candidate, 8**-0.5)
    score = g._launch_dots(candidate, prompt)
    expected = torch.dot(candidate, prompt)
    exact(score, expected)
    assert (score.item() <= 0.80) == (expected.item() <= 0.80)
    for width in (8, 48, 128, 157):
        a = torch.randint(-4, 5, (2, 3, 4, width * 2)).float()[..., ::2]
        b = torch.randint(-4, 5, (2, 1, 4, width)).float()
        exact(g._launch_dots(*torch.broadcast_tensors(a, b)), g._dots(a, b))
        exact(
            g._launch_dots(*torch.broadcast_tensors(a[:, :, 0], b[:, :, 0])),
            g._dots(a[:, :, 0], b[:, :, 0]),
        )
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
    x[1, 0, 2] = 0.25
    x[1, 2, :3] = torch.tensor([0.75, 0.0, -0.5])
    for weighted in (True, False):
        weights = w if weighted else None
        for backward in (False, True):
            g._peak_kernel[(2, 3)](x, v, w, y, dy, dx, 13, 19, weighted, backward, 32, num_warps=1)
        exact(y, g._peak(x, v, weights))
        exact(dx, g._peak_grad(x, v, weights, y, dy))
        assert dx[1, 0, 2].isnan()


def test_stack_and_reverse_restore(monkeypatch):
    if g.triton is None:
        pytest.skip("trunk waves require Triton")
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g28c_flagship_v3_orthogonal_sm103 as g28,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_400m_sub900_hyena_conv_attn_sm103 as g29,
    )
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g30_400m_sub1000_sm103 as g30,
    )

    attention = importlib.import_module(g30._A3D)
    hyena = importlib.import_module(g30._HYENA)
    grouped = importlib.import_module(g28._TG_MOD)

    def providers():
        return (
            getattr(grouped, "wgrad_exact", None),
            getattr(grouped, "gather_dau_dswiglu_fast", None),
            attention._s15_fast_triton_launch,
            hyena._w10_fast_triton_launch,
            hyena._hyena640_fftconv2d_fwd_op,
        )

    original = providers()
    model = torch.nn.Linear(8, 8) if ob is None else ob.DecoderCompIC2Branch(8, 8)
    params, keys = tuple(model.parameters()), list(model.state_dict())
    with ExitStack() as stack:
        c1 = stack.enter_context(g28.install_g28c1(model))
        stack.enter_context(g29.install_g29_400m_sub900(model))
        stack.enter_context(g30.install_g30_400m_sub1000(model))
        if c1.active:
            assert all(a is not b for a, b in zip(original[:2], providers()[:2]))
        else:
            # b300_400m_scratch predates the two G28-C1 providers.
            assert original[:2] == providers()[:2] == (None, None)
        if ob is not None:
            assert c1.active
            g.base.install_g31_pr2b_tbank1_fastpath(model)
            stack.callback(g.base.uninstall_g31_pr2b_tbank1_fastpath)
            old = ob.update_object_bank_post_chunk, type(model).forward
        before = providers(), g29.g29_status(), g30.g30_status()
        assert all(a is not b for a, b in zip(original[2:], before[0][2:]))
        status = g.install_g32_pr2b_tbank1_amp_vram_and_stack(model)
        stack.callback(g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
        if ob is None:
            assert not status["installed"] and "unavailable" in status["reason"]
        else:
            assert status["active"] and status == g.install_g32_pr2b_tbank1_amp_vram_and_stack()
            assert model.amp_projections and model.checkpoint_refine
            assert ob.update_object_bank_post_chunk is g.update_object_bank_post_chunk
            assert type(model).forward is g._decoder
            assert ob.compute_objbank_writer_aux_loss is g.compute_objbank_writer_aux_loss
            assert g.base.g31_pr2b_status()["active"]
            with monkeypatch.context() as change:
                change.setattr(attention, "_s15_fast_triton_launch", object())
                assert not g.g32_status()["active"]
        assert before == (providers(), g29.g29_status(), g30.g30_status())
        assert params == tuple(model.parameters()) and keys == list(model.state_dict())
        assert not g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()["installed"]
        if ob is not None:
            assert g.base.g31_pr2b_status()["active"]
            assert old == (ob.update_object_bank_post_chunk, type(model).forward)
            assert not hasattr(model, "amp_projections") and not hasattr(model, "checkpoint_refine")
    assert providers() == original


@requires_ob
def test_full_stack_alias():
    assert g.install_g32_pr2b_full_stack is g.install_g32_pr2b_tbank1_amp_vram_and_stack
    assert g.install_g32_pr2b_full_stack()["active"]


@requires_ob
def test_stack_detects_provider_drift(monkeypatch):
    if g.triton is None:
        pytest.skip("trunk waves require Triton")
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g28c_flagship_v3_orthogonal_sm103 as g28,
        g30_400m_sub1000_sm103 as g30,
    )

    status = g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    assert status["active"] and "G30-Attention" in status["stack"]
    for module, key in (
        (g28._TG_MOD, "wgrad_exact"),
        (g28._TG_MOD, "gather_dau_dswiglu_fast"),
        (g30._HYENA, "_w10_fast_triton_launch"),
        (g30._A3D, "_s15_fast_triton_launch"),
    ):
        with monkeypatch.context() as change:
            change.setattr(importlib.import_module(module), key, object())
            assert not g.g32_status()["active"]
            with pytest.raises(RuntimeError, match="provider changed"):
                g.install_g32_pr2b_tbank1_amp_vram_and_stack()
        assert g.g32_status()["active"]

    with monkeypatch.context() as change:
        change.setattr(g.base, "g31_pr2b_status", lambda: {"installed": True, "active": False})
        assert not g.g32_status()["active"]


@requires_ob
def test_parent_removed_before_g32():
    original = ob.compute_objbank_writer_aux_loss, ob.DecoderCompIC2Branch.forward
    assert g.install_g32_pr2b_tbank1_amp_vram_and_stack()["active"]
    g.base.uninstall_g31_pr2b_tbank1_fastpath()
    assert not g.g32_status()["active"]
    g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
    assert original == (ob.compute_objbank_writer_aux_loss, ob.DecoderCompIC2Branch.forward)


@requires_ob
def test_standalone_stack_recomputes_hyena_spectra():
    if g.triton is None:
        pytest.skip("trunk waves require Triton")
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_400m_sub900_hyena_conv_attn_sm103 as g29,
        g30_400m_sub1000_sm103 as g30,
    )

    attention = importlib.import_module(g30._A3D)
    hyena = importlib.import_module(g30._HYENA)
    original = hyena._hyena640_fftconv2d_fwd_op
    with g29.install_g29_400m_sub900():
        launch = attention._s15_fast_triton_launch
        status = g.install_g32_pr2b_tbank1_amp_vram_and_stack()
        try:
            assert "G30-Attention" in status["stack"]
            assert attention._s15_fast_triton_launch is not launch
            assert hyena._hyena640_fftconv2d_fwd_op is original
            assert not g30.g30_status()["installed"]
        finally:
            g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
        assert attention._s15_fast_triton_launch is launch


@requires_ob
def test_standalone_install_and_owner_drift():
    mid = ob.RevisedTBank1MidBranch
    old = mid.forward, mid.__init__, ob.compute_finite_spherical_margin
    assert g.install_g32_pr2b_tbank1_amp_vram_and_stack()["active"]
    model = mid(8, d_bank=8, amp_projections=False)
    head = ob.DecoderCompIC2Branch(8, 8, amp_projections=True, checkpoint_refine=False)
    assert not model.amp_projections
    assert head.amp_projections and not head.checkpoint_refine
    foreign = lambda self: None
    try:
        mid.forward = foreign
        assert not g.g32_status()["active"]
        with pytest.raises(RuntimeError, match="changed"):
            g.install_g32_pr2b_tbank1_amp_vram_and_stack()
        g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
        assert mid.forward is foreign
    finally:
        mid.forward = old[0]
    assert old == (mid.forward, mid.__init__, ob.compute_finite_spherical_margin)
    assert not g.base.g31_pr2b_status()["installed"]


@requires_ob
def test_installed_writer_loss_and_normalization():
    original = ob.compute_objbank_writer_aux_loss, ob._safe_l2_norm_fp32
    z = torch.tensor([[[0., 0.], [1., torch.inf], [1e-7, 0.], [1., 2.]]], requires_grad=True)
    valid = torch.ones(1, 1, dtype=torch.bool)
    anchor = torch.tensor([[[1., 0.]]])
    logits = torch.randn(2, 3, 1, 2, 2)
    admit = torch.randn(2, 3, requires_grad=True)
    kwargs = dict(mask_logits=logits, target_masks=logits > 0, ignore_pixel_mask=logits > 1)
    if PR2C:
        kwargs.update(occ_void_absent_guard=True, sample_weights=torch.tensor([0.5, 0.]), sync_ddp_denoms=True)
        with torch.no_grad():
            admit[1].fill_(torch.nan)

    def run():
        scores = ob.compute_finite_spherical_margin(z, anchor, valid)
        loss, metrics = ob.compute_objbank_writer_aux_loss({"mid": {"admit_logit": admit}}, **kwargs)
        grads = torch.autograd.grad(scores[0].sum() + loss, (z, admit))
        return scores, loss, metrics, grads

    expected = run()
    g.base.install_g31_pr2b_tbank1_fastpath()
    try:
        parent = ob.compute_objbank_writer_aux_loss, ob._safe_l2_norm_fp32
        g.install_g32_pr2b_tbank1_amp_vram_and_stack()
        actual = run()
        exact(actual, expected)
        if PR2C:
            assert torch.isfinite(actual[1])
            assert not actual[-1][0][:, :3].count_nonzero()
            assert not actual[-1][1][1].count_nonzero()
        g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
        assert parent == (ob.compute_objbank_writer_aux_loss, ob._safe_l2_norm_fp32)
    finally:
        g.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
        g.base.uninstall_g31_pr2b_tbank1_fastpath()
    assert original == (ob.compute_objbank_writer_aux_loss, ob._safe_l2_norm_fp32)


def _head_inputs(device="cpu"):
    def feat(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, requires_grad=True)

    return {
        "taps": [feat(1, 3, 2, 3, 16)],
        "f4": feat(3, 16, 4, 6),
        "f8": feat(3, 8, 2, 3),
        "logits_full": feat(3, 1, 8, 12),
        "occ_logits": feat(1, 3, 1),
        "prompt_mask": torch.rand(1, 1, 8, 12, device=device),
        "B": 1,
        "K": 1,
        "T": 3,
        "out_hw": (8, 12),
    }


@requires_ob
@pytest.mark.parametrize("kind", ["a1d", "a2"])
def test_ddp_heads(kind, static_ddp):
    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    head = ob.DecoupledPresenceHead(16, hidden_dim=8) if kind == "a1d" else ob.DecoderCompIC2Branch(16, 8)
    ddp = static_ddp(head)
    for _ in range(3):
        ddp.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = ddp(**_head_inputs())
            loss = sum(x.float().mean() for x in out.values() if x.requires_grad)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())


@requires_ob
@torch.no_grad()
def test_decoder_opt_out_rounds_delta_before_bf16_add():
    head = ob.DecoderCompIC2Branch(16, 8, hidden_dim=8)
    args = _head_inputs()
    # Both biases round to -1 in BF16. An FP32 add leaves a nonzero residual.
    head.w_mask_out.bias.fill_(-1.001)
    head.w_occ_out.bias.fill_(-1.001)
    args["logits_full"].fill_(1)
    args["occ_logits"].fill_(1)
    expected = head(**args)
    g.install_g32_pr2b_tbank1_amp_vram_and_stack(head)
    head.amp_projections = False
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(**args)
    for key in ("logits_full", "occ_logits"):
        exact(expected[key], torch.zeros_like(args[key]))
        exact(actual[key], expected[key])


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
def test_amp_projection_dtypes_and_zero_init(device):
    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    mid = ob.RevisedTBank1MidBranch(16, d_bank=8, num_parts=2).to(device)
    presence = ob.DecoupledPresenceHead(16, hidden_dim=8).to(device)
    decoder = ob.DecoderCompIC2Branch(16, 8).to(device)
    inputs = _head_inputs(device)
    x = inputs["taps"][0]
    with torch.no_grad():
        x[0, 0, 0, 0, :3] = x.new_tensor([torch.nan, torch.inf, -torch.inf])
    seen = {}

    def observe(layer, args, output):
        seen[layer] = (args[0], output.dtype)

    with ExitStack() as hooks, torch.autocast(device, dtype=torch.bfloat16):
        qkv = (mid.read_q_proj, mid.read_k_proj, mid.read_v_proj)
        projected = (
            *(qkv if PR2C else ()),
            mid.encoder_proj,
            mid.writer_proj,
            mid.read_fuse,
            mid.w_out,
            presence.tap_proj,
            decoder.s4_proj,
            decoder.s8_proj,
            decoder.writer_s4_proj,
            decoder.conv1,
            decoder.conv2,
        )
        fp32 = (
            *(() if PR2C else qkv),
            mid.read_norm,
            decoder.gn1,
            decoder.gn2,
        )
        for layer in (*projected, *fp32):
            hooks.enter_context(layer.register_forward_hook(observe))
        m = mid(x, inputs["prompt_mask"])
        p = presence(**inputs, objbank_mid_out=m)
        d = decoder(**inputs)
    assert all(seen[layer][1] == torch.bfloat16 for layer in projected)
    assert all(seen[layer][1] == torch.float32 for layer in fp32)
    for layer in (
        mid.encoder_proj,
        mid.writer_proj,
        presence.tap_proj,
        decoder.s4_proj,
        decoder.s8_proj,
    ):
        assert seen[layer][0].dtype == torch.bfloat16 and seen[layer][0].isfinite().all()
    assert seen[mid.encoder_proj][0] is seen[mid.writer_proj][0]
    assert seen[decoder.s4_proj][0] is seen[decoder.writer_s4_proj][0]
    for out in (m, d):
        for key in (
            "writer_tok",
            "reid_margin_map",
            "s_pos_map",
            "s_neg_map",
            "live_prompt_proto",
        ):
            assert out[key].dtype == torch.float32 and out[key].isfinite().all()
        torch.testing.assert_close(out["writer_tok"].norm(dim=-1), torch.ones_like(out["s_pos_map"]))
    exact(m["delta_x_bk"], torch.zeros_like(x))
    for head in (p, d):
        exact(head["occ_logits"], inputs["occ_logits"])
        exact(head["logits_full"], inputs["logits_full"])
    loss = m["delta_x_bk"].sum() + p["occ_logits"].float().sum() + d["logits_full"].float().sum()
    loss.backward()
    for layer in (mid.w_out, presence.pres_occ_out, decoder.w_mask_out):
        grad = layer.weight.grad
        assert grad.isfinite().all() and grad.count_nonzero()


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d"])
def test_mid_trunk_residual(mode):
    from second_opt.vos.models import MidTrunkDualCorrBlockV3

    block = MidTrunkDualCorrBlockV3(
        16,
        c_mid=16,
        use_adj=False,
        use_mf_bank=False,
        use_motion_gate=False,
        objbank_mode=mode,
        objbank_kwargs=dict(d_bank=8, num_parts=2),
    )
    x = torch.randn(2, 3, 4, 4, 16, dtype=torch.bfloat16, requires_grad=True)
    prompt = torch.rand(2, 1, 64, 64)

    def run():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = block(x, prompt)
            assert out["objbank_mid_out"]["delta_x_bk"].dtype == out["delta_x"].dtype == x.dtype
            return x + out["delta_x"]

    reference = run()
    g.install_g32_pr2b_tbank1_amp_vram_and_stack(block)
    exact(run(), reference)
    with torch.no_grad():
        block.objbank_mid.w_out.weight.normal_(std=0.02)
    trunk = run()
    assert trunk.dtype == x.dtype
    trunk.float().square().mean().backward()
    for layer in (block.objbank_mid.w_out, block.objbank_mid.encoder_proj, block.objbank_mid.writer_proj):
        grad = layer.weight.grad
        assert grad.isfinite().all() and grad.count_nonzero()


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d"])
def test_tap_checkpoint_gradients(mode):
    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    mid = ob.RevisedTBank1MidBranch(16, mode=mode, d_bank=8, num_parts=2)
    head = ob.DecoupledPresenceHead(16, hidden_dim=8) if mode == "a1d" else None
    modules = torch.nn.ModuleList([mid] if head is None else [mid, head])
    inputs = _head_inputs()
    tap = inputs["taps"][0]
    x = torch.randn_like(tap, requires_grad=True)
    with torch.no_grad():
        mid.w_out.weight.normal_(std=0.02)
        if head:
            head.pres_occ_out.weight.normal_(std=0.02)

    def run(training):
        # These branches have no stochastic layers. Eval selects the same
        # arithmetic with autograd enabled and projection checkpointing off.
        modules.train(training)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = mid(x, inputs["prompt_mask"])
            loss = out["delta_x_bk"].float().square().mean()
            if head:
                pres = head(**inputs, objbank_mid_out=out)
                occ = inputs["occ_logits"]
                exact(pres["occ_logits"], occ + pres["delta_occ_pres"].to(occ.dtype))
                loss = loss + pres["occ_logits"].float().square().mean()
        return loss, torch.autograd.grad(loss, (x, tap, *modules.parameters()), allow_unused=True)

    exact(run(True), run(False))


@requires_ob
@pytest.mark.parametrize("device", DEVICES)
def test_checkpoint_replay_and_saved_activations(device):
    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    model = ob.DecoderCompIC2Branch(16, 8, hidden_dim=16).to(device)
    inputs = _head_inputs(device)
    with torch.no_grad():
        model.w_mask_out.weight.normal_(std=0.02)
        model.w_occ_out.weight.normal_(std=0.02)

    def run(enabled):
        model.checkpoint_refine = enabled
        saved, calls = [], []

        def pack(x):
            saved.append(x.numel() * x.element_size())
            return x

        with model.conv1.register_forward_pre_hook(lambda *_: calls.append(1)):
            with (
                torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x),
                torch.autocast(device, dtype=torch.bfloat16),
            ):
                out = model(**inputs)
                total = sum(x.float().square().mean() for x in out.values() if x.requires_grad)
            grads = torch.autograd.grad(total, (inputs["f4"], inputs["f8"], *model.parameters()))
        assert len(calls) == 1 + int(enabled)
        return (out, grads), sum(saved)

    eager, before = run(False)
    replay, after = run(True)
    exact(eager, replay)
    assert after < before


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
def test_fp32_reference_and_opt_out(mode):
    models = []
    if mode != "a2":
        models.append(ob.RevisedTBank1MidBranch(16, d_bank=8, mode=mode, num_parts=2))
    if mode == "a1d":
        models.append(ob.DecoupledPresenceHead(16, hidden_dim=8))
    if mode == "a2":
        models.append(ob.DecoderCompIC2Branch(16, 8, hidden_dim=8))
    modules = torch.nn.ModuleList(models)
    with torch.no_grad():
        for name, param in modules.named_parameters():
            if "out.weight" in name:
                param.normal_(std=0.02)
    args = _head_inputs()
    x = args["taps"][0].float().requires_grad_()
    args["taps"] = [x]
    for name in ("f4", "f8", "logits_full", "occ_logits"):
        args[name] = args[name].float().requires_grad_()
    state = ob.make_empty_object_bank_state(1, mode=mode, d_bank=8, num_parts=2, device="cpu")
    state.occ_streak.fill_(3)
    state.drm_valid[:, 0] = True
    state.drm_protos[:, 0].normal_()
    state.drm_strength[:, 0] = 0.7
    args["bank_state"] = state

    def run(amp=False):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            mid = (
                None
                if mode == "a2"
                else models[0](
                    x,
                    args["prompt_mask"],
                    p_mid=x[..., 0].sigmoid(),
                    log_g=x[..., 1],
                    conf=x[..., 0].mean((2, 3)),
                    bank_state=state,
                )
            )
            dec = None if mode == "a1b" else models[-1](objbank_mid_out=mid, **args)
            loss = sum(t.square().mean() for group in (mid, dec) for t in (group or {}).values() if t.requires_grad)
        grads = torch.autograd.grad(loss, (x, args["f4"], args["f8"], *modules.parameters()), allow_unused=True)
        return mid, dec, grads

    expected = run()
    g.install_g32_pr2b_tbank1_amp_vram_and_stack(modules)
    exact(run(), expected)
    for branch in models:
        branch.amp_projections = False
    exact(run(amp=True), expected)


@requires_ob
@pytest.mark.parametrize("fast", [False, True])
def test_bench_worker_stack_order(monkeypatch, capsys, fast):
    if g.triton is None:
        pytest.skip("trunk waves require Triton")
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut

    model = torch.nn.Linear(2, 2)
    handle = object()
    events = []

    def apply_walnut(model):
        assert not g.g32_status()["installed"]
        events.append("walnut")
        return handle

    def fast_stack(model, cfg):
        result = walnut.apply_walnut_fast_stack_v1(model)
        # Regional compile captures the providers visible at this point.
        events.append(("compile", g.g32_status()["active"]))
        return result

    def run_arm(arm, check):
        assert not check and not g.g32_status()["installed"]
        assert harness.fast_stack(model, {}) is handle
        events.append(("run", g.g32_status()["active"]))
        return {}

    harness = SimpleNamespace(run_arm=run_arm, fast_stack=fast_stack)
    loader = SimpleNamespace(create_module=lambda spec: harness, exec_module=lambda module: None)
    spec = importlib.util.spec_from_loader("phase_one_pr2b", loader)
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda name, path: spec)
    monkeypatch.setattr(walnut, "apply_walnut_fast_stack_v1", apply_walnut)
    g._bench_worker(SimpleNamespace(harness=__file__, iters=2, warmup=1, worker=g._ARMS[0], fast=fast))
    assert events == ["walnut", ("compile", fast), ("run", fast)]
    assert ("G32-TBank1-Stacked-AMP" in capsys.readouterr().out) == fast
    assert harness.fast_stack is fast_stack and walnut.apply_walnut_fast_stack_v1 is apply_walnut
    assert not g.g32_status()["installed"]


def test_bench_pairs(monkeypatch, capsys):
    calls = []

    def worker(cmd, **kwargs):
        arm = cmd[cmd.index("--worker") + 1]
        fast = "--fast" in cmd
        calls.append((arm, fast))
        assert "-B" in cmd
        assert cmd[cmd.index("--iters") + 1] == "7"
        assert cmd[cmd.index("--warmup") + 1] == "3"
        data = {"ms_per_step": 4 if fast else 5, "peak_alloc_GiB": 8 if fast else 11}
        return nullcontext(SimpleNamespace(stdout=["G32_RESULT " + json.dumps(data)], wait=lambda: 0))

    monkeypatch.setattr(g.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(g.subprocess, "Popen", worker)
    monkeypatch.setattr(sys, "argv", [__file__, "--bench", "--iters", "7", "--warmup", "3", "--harness", __file__])
    g.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["arm"] for row in rows] == ["a1b_pos_bank", "a1d_pos_drm_presence", "a2_decoder_compic2"]
    assert calls == [(row["arm"], fast) for row in rows for fast in (False, True)]
    assert all(row["speedup"] == 1.25 and row["saved_GiB"] == 3 for row in rows)


@requires_ob
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1c", "a1d", "a2"])
@pytest.mark.parametrize("amp", [False, True])
def test_repeated_suffix(mode, amp):
    kw = _case(mode)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        for n in (0, 1, None, 3):
            kw["objbank_update_last_n"] = n
            actual = kw["incoming_state"] = _check_write(kw)
    if mode in ("a1c", "a1d"):
        assert actual.drm_valid[0, 0]
    if mode in ("a1b", "a1c", "a1d"):
        assert actual.prov_pos_valid.any().item() == (not PR2C)
    if mode == "a2":
        assert actual.dec_comp_valid[0].all()


def test_margin_stays_fp32_under_autocast():
    z, p = torch.randn(2, 17, 8), torch.randn(2, 5, 8)
    valid = torch.rand(2, 5) > 0.5
    weights = torch.rand(2, 5)
    expected = g.compute_finite_spherical_margin(z, p, valid, p, valid, weights)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = g.compute_finite_spherical_margin(z, p, valid, p, valid, weights)
    assert all(x.dtype == torch.float32 for x in actual)
    exact(actual, expected)


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
def test_phase_one_saved_storage(mode):
    """Count unique autograd saves at 1024:16 without allocating a production clip.

    This measures branch saves only. The paired CUDA CLI measures actual peak allocation.
    """
    from torch._subclasses.fake_tensor import FakeTensorMode

    def feature(*shape):
        return torch.empty(*shape, dtype=torch.bfloat16, requires_grad=True)

    def measure():
        with FakeTensorMode():
            mid = ob.build_mid_object_bank(2048, mode=mode)
            dec = ob.build_decoder_object_bank(d_model=2048, dec_dim=256, d4=128, mode=mode)
            prompt = torch.rand(2, 1, 1024, 1024)
            saved = {}

            def pack(x):
                storage = x.untyped_storage()
                # Keep storage alive and count views of shared encoder/writer inputs once.
                saved[storage._cdata] = (storage, x.dtype)
                return x

            with (
                torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x),
                torch.autocast("cpu", dtype=torch.bfloat16),
            ):
                out = None
                taps = []
                if mid:
                    x = feature(2, 16, 64, 64, 2048)
                    taps.append(x)
                    out = mid(x, prompt)
                    # Output residuals can widen downstream layers without
                    # appearing in this branch's saved_tensors_hooks.
                    assert out["delta_x_bk"].dtype == x.dtype
                if dec:
                    last = feature(2, 16, 64, 64, 2048)
                    taps.append(last)
                    dec(
                        taps=[last],
                        f4=feature(32, 128, 256, 256),
                        f8=feature(32, 256, 128, 128),
                        logits_full=feature(32, 1, 1024, 1024),
                        occ_logits=feature(2, 16, 1),
                        prompt_mask=prompt,
                        objbank_mid_out=out,
                        B=2,
                        K=1,
                        T=16,
                        out_hw=(1024, 1024),
                    )
            total = sum(storage.nbytes() for storage, _ in saved.values())
            large = sum(storage.nbytes() >= 2**30 and dtype == torch.float32 for storage, dtype in saved.values())
            if mid and g.g32_status()["installed"]:
                # Only the original BF16 taps should be retained at trunk width.
                full = {key for key, (storage, _) in saved.items() if storage.nbytes() >= x.nbytes}
                assert full == {tap.untyped_storage()._cdata for tap in taps}
            return total, large

    upstream, original = measure()
    g.install_g32_pr2b_tbank1_amp_vram_and_stack()
    fast, remaining = measure()
    # PR-2C already avoids widening trunk taps and decoder inputs under AMP.
    if PR2C:
        assert original == 0
    else:
        assert original > 0
    assert remaining == 0
    assert fast < upstream
