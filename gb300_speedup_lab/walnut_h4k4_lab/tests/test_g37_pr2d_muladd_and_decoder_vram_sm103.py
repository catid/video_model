"""G37 operator, activation lifetime, integration and paired benchmark contracts."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import (
    g37_pr2d_muladd_and_decoder_vram_sm103 as g,
)

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
pr = pytest.mark.skipif(not g.g35.g32._PR2C, reason="PR-2C / PR-2D only")
bf = torch.bfloat16


@pytest.fixture(autouse=True)
def cleanup():
    torch.manual_seed(37)
    try:
        yield
    finally:
        g.uninstall_g37_pr2d_muladd_and_decoder_vram()


class OpTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = set()
        self.readbacks = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (
            torch.ops.aten._local_scalar_dense.default,
            torch.ops.aten.nonzero.default,
            torch.ops.aten.masked_select.default,
        ):
            self.readbacks.append(str(func))
        self.ops.add(str(func))
        return func(*args, **(kwargs or {}))


def reference(x, inv):
    scale = torch.rsqrt(1.0 + x.float().pow(2).mean(-1, keepdim=True) * inv)
    return x * scale.to(x.dtype)


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("inv", [1 / 144, 0.5, 3.0])
def test_cap(device, strided, inv):
    x = torch.randn(9, 3, 512, device=device, dtype=bf)
    if strided:
        x = x.transpose(0, 1)
    x.requires_grad_()
    dy = torch.randn_like(x)
    ref = reference(x, inv)
    (dx,) = torch.autograd.grad(ref, x, dy)
    saved = []
    with (
        OpTrace() as calls,
        torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t),
    ):
        y, scale = g._cap(x, inv)
        (grad,) = torch.autograd.grad(y, x, dy)
    assert not calls.readbacks
    exact(y, ref)
    exact(grad, dx)
    assert not scale.requires_grad
    assert [(t.dtype, t.numel()) for t in saved] == [
        (bf, x.numel()),
        (torch.float32, x.numel() // 512),
    ]


@pytest.mark.parametrize("device", devices)
def test_opcheck(device):
    x = torch.randn(5, 3, 512, device=device, dtype=bf, requires_grad=True)
    scale = torch.randn(5, 1, 1, device=device, dtype=bf, requires_grad=True)
    _, s = g._cap(x, 0.25)
    for op, args in [
        (g._cap, (x, 0.25)),
        (g._cap_grad, (x.detach(), s, torch.randn_like(x), 0.25)),
        (g._batch_scale, (x, scale)),
        (g._scale_grad, (x.detach(), torch.randn_like(x))),
    ]:
        for key in ("Meta", "AutocastCPU", "AutocastCUDA"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(op._qualname, key)
        assert set(torch.library.opcheck(op, args).values()) == {"SUCCESS"}


@pytest.mark.parametrize("device", devices)
def test_fullgraph(device):
    def fused(x, scale):
        return g._batch_scale(g._cap(x, 1 / 144)[0], scale)

    compiled = torch.compile(fused, fullgraph=True)
    x = torch.randn(3, 2, 512, device=device, dtype=bf, requires_grad=True)
    scale = torch.randn(3, 1, 1, device=device, dtype=bf, requires_grad=True)
    dy = torch.randn_like(x)
    ref = reference(x, 1 / 144) * scale
    got = compiled(x, scale)
    exact(got, ref)
    exact(
        torch.autograd.grad(got, (x, scale), dy),
        torch.autograd.grad(ref, (x, scale), dy),
    )


@pytest.mark.parametrize("device", devices)
def test_static_graph_ddp(device):
    if device == "cpu":
        from torch.testing._internal.distributed import multi_threaded_pg  # noqa: F401

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(5, 4, 512, device=device, dtype=bf))

        def forward(self, mask):
            return g._batch_scale(g._cap(self.weight, 0.25)[0], mask)

    dist.init_process_group(
        "threaded" if device == "cpu" else "nccl",
        store=dist.HashStore(),
        world_size=1,
        rank=0,
    )
    try:
        m = Layer()
        ddp = nn.parallel.DistributedDataParallel(m, static_graph=True)
        for _ in range(3):
            ddp.zero_grad(set_to_none=True)
            scale = torch.randn(5, 1, 1, device=device, dtype=bf)
            dy = torch.randn_like(m.weight)
            weight = m.weight.detach().requires_grad_()
            ref = reference(weight, 0.25) * scale
            ref.backward(dy)
            out = ddp(scale)
            out.backward(dy)
            exact(out, ref)
            exact(m.weight.grad, weight.grad)
    finally:
        dist.destroy_process_group()


def test_validation_and_empty():
    x = torch.empty(0, 512, dtype=bf)
    assert g._cap(x, 1.0)[0].shape == x.shape
    assert g._batch_scale(x, torch.empty(0, 1, dtype=bf)).shape == x.shape
    with pytest.raises(ValueError):
        g._cap(x.float(), 1.0)
    with pytest.raises(ValueError):
        g._cap(x[:, :128], 1.0)
    with pytest.raises(ValueError):
        g._batch_scale(x, x)


def test_interpreter():
    if g.triton is None:
        pytest.skip("requires Triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-q",
                f"{__file__}::test_interpreter",
            ],
            check=True,
            env=dict(
                os.environ,
                TRITON_INTERPRET="1",
                CUDA_VISIBLE_DEVICES="",
                PYTHONDONTWRITEBYTECODE="1",
            ),
        )
        return
    # Triton 3.9's CPU interpreter truncates FP32->BF16. Use representable
    # intermediate values here and test arbitrary rounding on the device.
    x = torch.randint(-5, 6, (3, 1027)).bfloat16()
    scale = torch.tensor([[0.0], [0.5], [2.0]], dtype=bf)
    exact(g._launch_scale(x, scale), x * scale)
    x = torch.ones(5, 1, 512, dtype=bf)
    x[1::2].neg_()
    x.requires_grad_()
    dy = torch.ones_like(x)
    dy[..., ::2] = 0
    ref = reference(x, 3.0)
    y, s = g._launch_cap(x.detach(), 3.0)
    exact(y, ref)
    exact(g._launch_cap_grad(x.detach(), s, dy, 3.0), torch.autograd.grad(ref, x, dy)[0])


def test_audit():
    if g.triton is None or os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("needs Triton compiler")
    rows = g.audit_sm103a()
    assert len(rows) == 8
    assert {r["aligned"] for r in rows} == {True, False}
    for row in rows:
        assert set(row["registers_by_mode"]) == {"O3", "RA2", "RUL2"}
        assert row["spill_bytes_by_mode"] == {"O3": 0, "RA2": 0, "RUL2": 0}
        assert row["stack"] == row["spill_loads"] == row["spill_stores"] == 0
        assert row["atomics"] == row["div64"] == row["pred_barriers"] == 0


@pr
@pytest.mark.parametrize("device", devices)
def test_moe_routing_and_drop_path(device):
    from second_opt.vos import models
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    m = VideoGroupedMoE(1024, 2, 4, 2, 64, 64, stabilize_v2=True, score="sigmoid").to(device)
    x = torch.randn(2, 7, 1024, device=device, dtype=bf, requires_grad=True)
    params = (x, *(p for p in m.parameters() if p.requires_grad))
    dy = torch.randn_like(x)

    def run():
        torch.manual_seed(37)
        with torch.autocast(device, dtype=bf):
            out, aux = m(x, return_aux=True)
            assert m.last_aux_loss is None
            dropped = models._drop_path(out, 0.24, True)
        grads = torch.autograd.grad((dropped, aux), params, (dy, torch.ones_like(aux)), allow_unused=True)
        return dropped, aux, m.last_counts.clone(), grads

    g.g35.install_g35_pr2c_full_stack()
    try:
        with OpTrace() as baseline:
            ref = run()
        assert g.install_g37_pr2d_full_stack(m)["active"]
        with OpTrace() as calls:
            got = run()
        # The CPU expert_ffn_reference uses bool(mask.any()) per expert.
        assert calls.readbacks == (baseline.readbacks if device == "cpu" else [])
        exact(got, ref)
        assert {
            "g37_pr2d.cap.default",
            "g37_pr2d.cap_grad.default",
            "g37_pr2d.batch_scale.default",
        } <= calls.ops
        assert models._drop_path(x, 0.2, False) is x
        assert models._drop_path(x, 0.0, True) is x
        assert g.install_g37_pr2d_full_stack(m)["active"]
        g.uninstall_g37_pr2d_muladd_and_decoder_vram()
        assert g.g35.g35_status()["active"]
    finally:
        g.uninstall_g37_pr2d_muladd_and_decoder_vram()
        g.g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()


@pr
def test_checkpoint_lifetimes():
    from second_opt.vos import models, pre_mem_vis

    m = nn.Module()
    m.mid_corr_block = nn.Module()
    m.mid_corr_block.vis_pre_head = pre_mem_vis.PreMemVisHead(32)
    dec = m.decoder = nn.Module()
    dec.fuse_s4 = nn.Sequential(nn.Identity(), models.ConvNeXtBlock2D(32))
    dec.iter_corr = nn.Module()
    dec.iter_corr.iter_fb_s4 = nn.Sequential(nn.Identity(), models.ConvNeXtBlock2D(32))
    dec.fuse_s2 = nn.Sequential(models.FastUpsampleFuse2x(32, 16, 16))
    for leaf in dec.modules():
        leaf._use_fused_gn_gelu = False
    ids = [id(p) for p in m.parameters()]
    args = {
        "mid_corr_block.vis_pre_head": (
            torch.randn(1, 2, 4, 4, 32),
            torch.ones(1, 1, 32, 32),
        ),
        "decoder.fuse_s4.1": (torch.randn(2, 32, 8, 8),),
        "decoder.iter_corr.iter_fb_s4.1": (torch.randn(2, 32, 8, 8),),
        "decoder.fuse_s2.0": (torch.randn(2, 32, 8, 8), torch.randn(2, 16, 16, 16)),
    }
    for inputs in args.values():
        inputs[0].requires_grad_()

    def run(name, compiled=False):
        leaf = m.get_submodule(name)
        fn = torch.compile(leaf, backend="aot_eager", fullgraph=True) if compiled else leaf
        inputs = args[name]
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.nbytes) or t, lambda t: t):
            y = fn(*inputs)
        grads = torch.autograd.grad(y.square().sum(), (inputs[0], *leaf.parameters()))
        return (y, grads), sum(saved)

    before = {k: run(k) for k in args}
    status = g.install_g37_pr2d_full_stack(m)
    assert status["active"] and set(args) <= set(status["patches"])
    assert ids == [id(p) for p in m.parameters()]
    for k, (ref, saved) in before.items():
        got, after = run(k)
        exact(got, ref)
        assert after < saved
        exact(run(k, compiled=True)[0], ref)
    g.uninstall_g37_pr2d_muladd_and_decoder_vram()
    assert all("forward" not in vars(m.get_submodule(k)) for k in args)
    assert not g.g35.g35_status()["installed"]


@pr
def test_provider_drift(monkeypatch):
    from second_opt.vos import models

    status = g.install_g37_pr2d_full_stack()
    assert status["active"] and status["stack"][-2:] == (g.g35._WAVE, g._WAVE)
    old = models._drop_path.__wrapped__
    with monkeypatch.context() as patch:
        other = lambda *a: None
        patch.setattr(models, "_drop_path", other)
        assert not g.g37_status()["active"]
        with pytest.raises(RuntimeError):
            g.install_g37_pr2d_full_stack()
        g.uninstall_g37_pr2d_muladd_and_decoder_vram()
        assert models._drop_path is other
    models._drop_path = old


def test_compatibility():
    status = g.install_g37_pr2d_full_stack()
    assert status["active"] == g.g35.g32._PR2C
    with pytest.raises(TypeError):
        g.install_g37_pr2d_full_stack(object())


@pytest.mark.skipif(not g.g35._PR2D, reason="requires exact PR-2D harness")
def test_paired_matrix(monkeypatch):
    calls = []

    def run(arm, variant, args):
        calls.append((arm, variant))
        return {
            "seed": 1414,
            "mode": arm.split("_", 1)[1],
            "parameters": 42,
            "graft_tensors": 2,
            "chunk_carry_len": 3,
            "median_ms_per_step": 20 if variant == "g35" else 18,
            "peak_alloc_GiB": 10 if variant == "g35" else 8,
            "preset": "model",
            "fast_stack": ["walnut"],
            "optimizer": "opt",
            "model_ref_img_size": 512,
            "writer_aux_weight": 0.1,
            "waves": [g.g35._WAVE] + ([g._WAVE] if variant == "g37" else []),
            "warmup_and_measured_losses": [0.9, 0.8, 0.7],
        }

    g._verify()
    h = g.g35._load_harness(g.g35._HARNESS)
    assert (h.HW, h.T, h.MBS, h.GA) == (1024, 16, 2, 2)
    monkeypatch.setattr(g, "_gpu", lambda: "NVIDIA GB300")
    monkeypatch.setattr(g, "_run", run)
    monkeypatch.setattr(g, "audit_sm103a", list)
    report = g._bench(SimpleNamespace(warmup=4, iters=3))
    assert calls == [(a, v) for a in g._ARMS for v in ("g35", "g37")]
    assert report["version"] == "v1" and report["stale_sections"] == []
    for arm, row in report["arms"].items():
        assert row["saved_GiB"] == 2 and row["delta_ms_median"] == -2
        with pytest.raises(RuntimeError):
            g._compare(arm, row["g35"], dict(row["g37"], seed=5))


@pr
@pytest.mark.parametrize("arm", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("device", devices)
def test_no_scalar_sync(arm, device):
    from second_opt.vos import models

    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import _case

    args = _case(arm, device=device, n=3)
    assert g.install_g37_pr2d_full_stack()["active"]
    x = torch.randn(2, 5, 512, dtype=bf, device=device, requires_grad=True)
    with OpTrace() as calls, torch.autocast(device, dtype=bf):
        y = models._drop_path(g._cap(x, 1 / 144)[0], 0.03, True)
        torch.autograd.grad(y, x, torch.ones_like(y))
        for _ in range(3):
            args["incoming_state"] = g.g35.bank.update_object_bank_post_chunk(**args)
    assert not calls.readbacks


@pr
@pytest.mark.parametrize("arm", g._ARMS)
def test_training_step_against_g35(arm):
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1

    mode = arm.split("_", 1)[1]
    model = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        img_size=32,
        t_len=4,
        hyena_backend="pytorch",
        use_gluon_gdn2=False,
        use_fp8_sdpa=False,
        grad_checkpoint=False,
        vis_pre_head=True,
        vis_pre_into_mfbank=True,
        use_occ_head_v2=True,
        use_s4_occ_iou_head=True,
        gmoe_layer_indices=(2, 3),
        gmoe_stabilize_v2=True,
        objbank_mode=mode,
        objbank_dim=32,
    ).train()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "objbank_" in name and "out.weight" in name:
                p.normal_(std=0.02)
    frames = torch.rand(1, 4, 3, 32, 32)
    prompt = (frames[:, 0, :1] > 0.5).float()

    def run():
        model.zero_grad(set_to_none=True)
        torch.manual_seed(137)
        x = frames.detach().requires_grad_()
        sizes = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: sizes.append(t.nbytes) or t, lambda t: t):
            out = model(x, prompt, return_aux=True, update_objbank_state=True)
        loss = out["mask_logits"].square().mean() + out["occ_logits"].square().mean()
        loss.backward()
        state = vars(out["objbank_next_state"]).copy()
        assert state.pop("mode") == mode
        return (loss.detach(), x.grad, state, [p.grad for p in model.parameters()]), sum(sizes)

    g1.patch_walnut_h4k4_g1_fusions(model)
    try:
        g.g35.install_g35_pr2c_full_stack(model)
        ref, before = run()
        assert g.install_g37_pr2d_full_stack(model)["active"]
        got, after = run()
        exact(got, ref)
        assert after < before
    finally:
        g.uninstall_g37_pr2d_muladd_and_decoder_vram()
        g.g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
        g1.unpatch_walnut_h4k4_g1_fusions(model)
