"""G60 v3 qualification on the live PR-2H source. No dataset or checkpoint needed."""
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist, nn
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import g60_stride4_f4_smallobj_writer_aux_and_i12_sm103 as g

DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and torch.cuda.is_available() else "cpu"
HEADS = ("mask_logits", "occ_logits", "pred_iou", "pre_occ_logits", "pass1_mask_logits_s4", "unc_logits")


def record(name, **data):
    print("G60_CHECK", json.dumps({name: data}, allow_nan=False), flush=True)


@pytest.fixture(scope="session", autouse=True)
def live():
    g._verify()
    assert g.g57._source() == g._SRC
    if DEVICE == "cuda":
        g.g57._providers()[0].g42._gpu()
    torch.set_num_threads(2)
    yield
    assert not g.g57.pr2h_production_status()["installed"]


def tiny(mode="writer_aux_only", *, t=4, causal=False, device=DEVICE):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=t, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=causal, hyena_backend="pytorch", use_iter_corr_2pass=True,
        ic2_causal_proto=causal, mfbank_causal_best=True, objbank_v11_gates=mode == "pos_bank",
        use_s4_occ_iou_head=True, vis_pre_head=True)).to(device)


def clip(size=64, t=4, device=DEVICE):
    x = torch.randn(1, t, 3, size, size, device=device)
    target = torch.zeros_like(x[:, :, :1])
    edge = size // 32
    for i in range(t):
        left = size//4 + i * max(1, edge//2)
        target[:, i, :, edge:2*edge, left:left+edge] = 1
    return x * .35 + target, target


def bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def compare_outputs(a, b, keys=HEADS):
    for key in keys:
        assert torch.isfinite(a[key]).all()
        bits(a[key], b[key])
    for left, right in zip(a["aux_mask_logits"], b["aux_mask_logits"], strict=True):
        bits(left, right)


class NoReads(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = 0
        self.reads = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops += 1
        if func._schema.name in {"aten::_local_scalar_dense", "aten::item", "aten::nonzero",
                                 "aten::masked_select", "aten::is_nonzero"}:
            self.reads.append(str(func))
        if func._schema.name == "aten::_to_copy" and args[0].is_cuda and (kwargs or {}).get("device") == torch.device("cpu"):
            self.reads.append("cuda to cpu")
        return func(*args, **(kwargs or {}))


def test_single_pixel_fractional_coverage_weight_ratio_and_gradients():
    torch.manual_seed(60)
    head = g.Stride4SmallObjWriterAuxHead(4).to(DEVICE)
    target = torch.zeros((2, 3, 2, 64, 64), device=DEVICE)
    target[:, :, 0, 1, 1] = 1
    target[:, :, 1, :32] = 1
    target[0, 1, 0] = 0
    target[0, 1, 0, :4, :4] = 1
    target[0, 1, 1] = 0
    target[1, 0] = 1
    x = torch.full((12, 4, 16, 16), .25, device=DEVICE, requires_grad=True)
    aux = head(x, target[:, 0])
    mask = torch.tensor([[True, True, False], [False, True, True]], device=DEVICE)
    objects = torch.tensor([[True, True], [True, False]], device=DEVICE)
    void = torch.tensor([[False, False, False], [False, False, True]], device=DEVICE)
    ignore = torch.zeros_like(target, dtype=torch.bool)
    ignore[1, 1, 0, 1, 1] = True
    loss, info = head.compute_loss(aux, target, valid_frame_mask=mask, ignore_pixel_mask=ignore,
                                   valid_objects=objects, unknown_void_frames=void)
    want = torch.tensor([[[1., 1.], [1., 0.], [0., 0.]], [[0., 0.]] * 3], device=DEVICE)
    assert torch.equal(info["visible"], want.bool())
    weights = info["weights"]
    torch.testing.assert_close(weights.sum(), weights.new_tensor(3.))
    assert info["area_frac"][0, 0, 0] == 1 / 4096
    assert weights[0, 0, 0] > weights[0, 0, 1] > 0
    torch.testing.assert_close(weights[0, 0, 0] / weights[0, 0, 1], weights.new_tensor(10.))
    # Isolate actual positive score gradients from differences in object size.
    grad, = torch.autograd.grad(loss, aux["writer_tok"])
    positive = grad[..., -1].clamp_max(0).abs().sum((-1, -2)).transpose(1, 2)
    assert (positive[~want.bool()] == 0).all()
    # The one-pixel cell also contributes 15/16 background, slightly offsetting its score.
    ratio = (positive[0, 0, 0] / positive[0, 0, 1]).item()
    assert 9 < ratio <= 10
    record("weighting", gradient_ratio=ratio, weight_ratio=weights[0, 0, 0].item()/weights[0, 0, 1].item())
    area = torch.tensor([0., 1e-8, .0001, .01, .25, float("nan")], device=DEVICE)
    raw = g.inverse_sqrt_area_weights(area, torch.ones_like(area).bool(), max_weight_ratio=100.)
    expected = area.new_tensor([0., 100., 100., 10., 2., 0.])
    torch.testing.assert_close(raw, 4 * expected / 212)


@pytest.mark.parametrize("masked", ["frame", "cell"])
def test_masked_nonfinite_features_and_tokens(masked):
    torch.manual_seed(602)
    head = g.Stride4SmallObjWriterAuxHead(4).to(DEVICE)
    _, target = clip()
    valid = torch.ones(1, 4, dtype=torch.bool, device=DEVICE)
    ignore = torch.zeros_like(target, dtype=torch.bool)
    f4 = torch.randn(4, 4, 16, 16, device=DEVICE)
    if masked == "frame":
        valid[:, 1] = False
        f4[1] = float("nan")
        f4[1, 0] = float("inf")
    else:
        ignore[:, 1, :, :4, :4] = True
        f4[1, :, 0, 0] = float("nan")
        f4[1, 0, 0, 0] = -float("inf")
    aux = head(f4.requires_grad_(), target[:, 0])
    assert torch.isfinite(aux["writer_tok"]).all()
    opts = dict(valid_frame_mask=valid, ignore_pixel_mask=ignore)
    reference = head.loss(aux, target, **opts).detach()
    # Exercise the loss boundary independently of input sanitization.
    z = aux["writer_tok"].clone()
    excluded = z[:, :, 1] if masked == "frame" else z[:, :, 1, 0, 0]
    excluded.fill_(float("nan"))
    loss = head.loss(dict(aux, writer_tok=z), target, **opts)
    assert torch.isfinite(loss) and loss > 0
    torch.testing.assert_close(loss, reference)
    loss.backward()
    for p in (f4, *head.writer_proj.parameters()):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    blocked = f4.grad[1] if masked == "frame" else f4.grad[1, :, 0, 0]
    assert blocked.count_nonzero() == 0


def test_near_zero_descriptor_and_zero_prompt_anchor():
    torch.manual_seed(603)
    head = g.Stride4SmallObjWriterAuxHead(4).to(DEVICE)
    with torch.no_grad():
        head.writer_proj.bias.zero_()
    f4 = torch.randn(2, 4, 8, 8, device=DEVICE)
    f4[1] = 1e-9
    target = torch.zeros(1, 2, 32, 32, device=DEVICE)
    target[:, :, :16] = 1
    aux = head(f4, target[:, 0])
    assert aux["live_prompt_valid"].all()
    head.loss(aux, target).backward()
    peak = head.writer_proj.bias.grad.abs().max().item()
    assert peak < 1.
    f4[0].zero_()
    empty = head(f4, target[:, 0])
    assert not empty["live_prompt_valid"].any()
    assert empty["live_prompt_proto"].count_nonzero() == 0
    record("near_zero", bias_grad_max_abs=peak, live_prompt_valid=empty["live_prompt_valid"].item())
    assert all(head.to(dt)(f4, target[:, 0])["writer_tok"].dtype == dt for dt in (torch.bfloat16, torch.float16))


def test_large_prompt_rejects_near_zero_anchor():
    torch.manual_seed(606)
    head = g.Stride4SmallObjWriterAuxHead(4).to(DEVICE)
    with torch.no_grad():
        head.writer_proj.bias.zero_()
    f4 = torch.randn(2, 4, 256, 256, device=DEVICE)
    f4[0] = 1e-9
    target = torch.zeros(1, 2, 1024, 1024, device=DEVICE)
    target[:, :, :512] = 1  # 128 x 256 stride-4 cells
    aux = head(f4, target[:, 0])
    assert not aux["live_prompt_valid"].item()
    assert aux["live_prompt_proto"].count_nonzero() == 0
    head.loss(aux, target).backward()
    peak = head.writer_proj.bias.grad.abs().max().item()
    assert peak < 1e-3
    record("large_prompt", bias_grad_max_abs=peak, live_prompt_valid=aux["live_prompt_valid"].item())


@pytest.mark.parametrize("kind", ["absent", "void", "unknown", "invalid", "unsupervised", "zero_weight"])
def test_exact_differentiable_zero(kind):
    head = g.Stride4SmallObjWriterAuxHead(8, weight=0. if kind == "zero_weight" else .04).to(DEVICE)
    x = torch.zeros(6, 8, 8, 8, device=DEVICE, requires_grad=True)
    target = torch.ones(2, 3, 32, 32, device=DEVICE)
    opts = {}
    if kind == "absent":
        target.zero_()
    elif kind == "void":
        opts["ignore_pixel_mask"] = torch.ones_like(target)
    elif kind == "unknown":
        opts["unknown_void_frames"] = target[:, :, 0, 0]
    elif kind == "invalid":
        opts["valid_objects"] = target.new_zeros(2, 1)
    elif kind == "unsupervised":
        opts["supervise_frame_mask"] = target.new_zeros(2, 3)
    with NoReads() as audit:
        loss = head.loss(head(x, target[:, 0]), target, **opts)
    assert audit.ops and not audit.reads
    assert loss.item() == 0.
    loss.backward()
    for p in (x, *head.parameters()):
        assert p.grad is not None and torch.equal(p.grad, torch.zeros_like(p))


@pytest.mark.parametrize("options", [dict(weight=-1), dict(weight=float("nan")), dict(min_area_frac=0),
                                      dict(min_area_frac=1.01), dict(max_weight_ratio=.99),
                                      dict(max_weight_ratio=float("inf"))])
def test_bad_options(options):
    with pytest.raises(ValueError):
        g.Stride4SmallObjWriterAuxHead(8, **options)


def test_install_lifecycle_native_checkpoint_and_optimizer():
    from second_opt.vos import models, object_bank_v1 as bank
    torch.manual_seed(34)
    model = tiny()
    x, target = clip()
    original = model.state_dict()
    decoder = model.decoder
    hooks = (dict(decoder._forward_hooks), dict(decoder._forward_pre_hooks))
    before = torch.random.get_rng_state()
    writer = g.install_f4_smallobj_writer_aux(model)
    assert torch.equal(torch.random.get_rng_state(), before)
    with pytest.raises(RuntimeError, match="already"):
        g.install_f4_smallobj_writer_aux(model)
    graft = models.partition_vos_model(model).graft_tensors
    assert {id(p) for p in writer.head.parameters()} <= {id(p) for p in graft}
    raw = model.state_dict()
    extra = raw.keys() - original.keys()
    assert extra and all("objbank_dec" in key.split(".") for key in extra)
    sd = {"module._orig_mod." + k: v for k, v in raw.items()}
    ckpt = dict(state_dict=sd, ema_state_dict=sd, model_config={"objbank_mode": "writer_aux_only"})
    clean = g.export_bank_free_state_dict(ckpt)
    assert clean["model_config"]["objbank_mode"] == "none" and ckpt["model_config"]["objbank_mode"] != "none"
    for key in ("state_dict", "ema_state_dict"):
        assert clean[key].keys() == bank.strip_objbank_state_dict(sd).keys()
        assert not any("f4_writer_aux" in k for k in clean[key])
    assert "f4" not in model.eval()(x, target[:, 0], return_aux=True)["objbank_aux"]
    assert "f4" not in model.train()(x, target[:, 0], return_aux=False)["objbank_aux"]
    writer.restore()
    for close in ("uninstall", "close"):
        other = g.install_f4_smallobj_writer_aux(model)
        writer.close()
        assert other.active and not writer.active
        getattr(other, close)()
    assert hooks == (dict(decoder._forward_hooks), dict(decoder._forward_pre_hooks))
    assert model.state_dict().keys() == original.keys()


@torch.no_grad()
def test_train_without_prompt_skips_writer():
    model = tiny()
    frames, _ = clip()
    with g.install_f4_smallobj_writer_aux(model) as writer, patch.object(
            writer.head, "forward", side_effect=AssertionError("writer ran without a prompt")):
        out = model.train()(frames, None, return_aux=True)
        assert torch.isfinite(out["mask_logits"]).all()
        assert "f4" not in out.get("objbank_aux", {}) and "_f4" not in out


@torch.no_grad()
def test_decoder_prompt_and_per_call_feature_ownership():
    model = tiny().train()
    frames, target = clip()
    pm = target[:, 0]
    calls = []
    with model.decoder.register_forward_pre_hook(lambda m, args: calls.append(args)):
        model(frames, pm, return_aux=True)
    args, = calls
    features = {"_f4", "_f2", "_sobel_mag"}
    with g.install_f4_smallobj_writer_aux(model):
        out = model.decoder(*args, return_aux=True)
        assert "f4" not in out.get("objbank_aux", {}) and features.isdisjoint(out)
        out = model.decoder(*args, prompt_mask=pm, return_aux=True, return_feats=True)
        assert features <= out.keys() and "f4" in out["objbank_aux"]
        for name in ("roi_refiner", "pointrend_head"):
            with patch.object(model, name, nn.Identity()):
                assert features <= model.decoder(*args, prompt_mask=pm, return_aux=True).keys()
        out = model.decoder(*args, prompt_mask=pm, return_aux=True)
        assert features.isdisjoint(out) and "f4" in out["objbank_aux"]


@pytest.mark.parametrize("first", [True, False])
def test_g57_composition_and_teardown(first):
    from second_opt.vos import object_bank_v1 as bank
    torch.manual_seed(57)
    model = tiny()
    x, target = clip()
    with ExitStack() as stack:
        if first:
            h = stack.enter_context(g.install_f4_smallobj_writer_aux(model))
        master = stack.enter_context(g.g57.install_pr2h_production_stack(model, pin=g._COMMIT))
        if not first:
            h = stack.enter_context(g.install_f4_smallobj_writer_aux(model))
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            out = model(x, target[:, 0], return_aux=True, update_objbank_state=True)
            assert out["objbank_next_state"] is None and "_f4" not in out
            base, _ = bank.compute_objbank_writer_aux_loss(
                out["objbank_aux"], mask_logits=out["mask_logits"], target_masks=target)
            aux = h.loss(out, target)
        (.10 * base + aux).backward()
        for p in (h.head.writer_proj.weight, model.mid_corr_block.objbank_mid.writer_proj.weight):
            assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        assert h.active and master.active
        if first:
            h.uninstall()
            assert master.active
        else:
            master.close()
            assert h.active
    assert not g.g57.pr2h_production_status()["installed"] and not h.active


def test_fullgraph_and_readbacks():
    torch.manual_seed(61)
    head = g.Stride4SmallObjWriterAuxHead(16).to(DEVICE)
    f4 = torch.randn(4, 16, 16, 16, device=DEVICE, requires_grad=True)
    _, target = clip()
    prompt = target[:, 0]
    valid = torch.ones(1, 4, device=DEVICE, dtype=torch.bool)
    def step(x, y, m):
        return head.loss(head(x, prompt), y, supervise_frame_mask=m)
    before = f4.detach().clone()
    with NoReads() as probe:
        ref = step(f4, target, valid)
    assert probe.ops > 0 and not probe.reads
    bits(before, f4)
    variables = (f4, *head.parameters())
    grad = torch.autograd.grad(ref, variables)
    from torch._dynamo.utils import counters
    counters.clear()
    compiled = torch.compile(step, backend="inductor" if DEVICE == "cuda" else "aot_eager", fullgraph=True)
    got = compiled(f4, target, valid)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=1e-4)
    for a, b in zip(torch.autograd.grad(got, variables), grad, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-3)
    empty = compiled(f4, target, ~valid)
    assert empty.item() == 0 and all(v.count_nonzero() == 0 for v in torch.autograd.grad(empty, variables))
    graphs, breaks = counters["stats"]["unique_graphs"], sum(counters["graph_break"].values())
    assert graphs == 1 and breaks == 0
    record("compile", fullgraph=True, graphs=graphs, graph_breaks=breaks,
           scalar_syncs=len(probe.reads), ops=probe.ops, backend="inductor" if DEVICE == "cuda" else "aot_eager")


def _rank(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(601)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        model = tiny(device="cpu")
        with g.install_f4_smallobj_writer_aux(model) as writer:
            ddp = DistributedDataParallel(model, static_graph=True)
            opt = torch.optim.SGD(ddp.parameters(), lr=.01)
            x, y = clip(device="cpu")
            for i in range(4):
                opt.zero_grad(set_to_none=True)
                empty = rank == 1 or i == 2
                target = torch.zeros_like(y) if empty else y
                out = ddp(x, target[:, 0], return_aux=True)
                loss = writer.loss(out, target)
                assert (loss.item() == 0.) == empty
                # Also consume the native predictions and PR-2H writer as in training.
                from second_opt.vos.object_bank_v1 import compute_objbank_writer_aux_loss
                base, _ = compute_objbank_writer_aux_loss(out["objbank_aux"], mask_logits=out["mask_logits"],
                                                          target_masks=target)
                main = sum(out[k].square().mean() for k in HEADS) + sum(
                    v.square().mean() for v in out["aux_mask_logits"])
                (loss + .1 * base + main).backward()
                for p in writer.head.parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    peers = [torch.empty_like(p.grad) for _ in range(2)]
                    dist.all_gather(peers, p.grad)
                    bits(*peers)
                    assert bool(p.grad.count_nonzero()) == (i != 2)
                opt.step()
            assert ddp._get_ddp_logging_data()["static_graph"]
        # For a pure auxiliary objective let DDP see only the consumed
        # scalar, so static-graph reduction excludes unrelated native heads.
        class AuxiliaryOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = tiny(device="cpu")
                self.lease = g.install_f4_smallobj_writer_aux(self.model)

            def forward(self, x, y):
                return self.lease.loss(self.model(x, y[:, 0], return_aux=True), y)

        raw = AuxiliaryOnly()
        with raw.lease:
            isolated = DistributedDataParallel(raw, static_graph=True)
            for _ in range(3):
                isolated.zero_grad(set_to_none=True)
                isolated(x, torch.zeros_like(y) if rank else y).backward()
                for p in raw.lease.head.parameters():
                    peers = [torch.empty_like(p) for _ in range(2)]
                    dist.all_gather(peers, p.grad)
                    bits(*peers)
                    assert p.grad.norm() > 0
    finally:
        dist.destroy_process_group()


def test_gloo_spawn_static_graph():
    with tempfile.TemporaryDirectory(dir=g._WORK) as scratch:
        spawn(_rank, args=((Path(scratch) / "rendezvous").as_uri(),), nprocs=2, join=True)
    record("ddp", backend="gloo", world_size=2, start_method="spawn", static_graph=True,
           steps=4, empty_rank=1, all_empty_step=2)


def test_isolated_g60_head_causality():
    torch.manual_seed(604)
    head = g.Stride4SmallObjWriterAuxHead(8).to(DEVICE)
    _, target = clip()
    f4 = torch.randn(4, 8, 16, 16, device=DEVICE, requires_grad=True)
    supervise = torch.arange(4, device=DEVICE)[None] < 2
    loss = head.loss(head(f4, target[:, 0]), target, supervise_frame_mask=supervise)
    grad, = torch.autograd.grad(loss, f4)
    prefix = grad[:2].abs().max().item()
    future = grad[2:].abs().max().item()
    assert 0 < prefix < float("inf") and future == 0.
    record("isolated_g60_head", prefix_grad_max_abs=prefix, future_grad_max_abs=future)


def test_real_128m_causality_and_export():
    torch.manual_seed(600)
    builder = g.g57._providers()[1].build_student
    size, t = (1024, 16) if DEVICE == "cuda" else (64, 4)
    student = builder(DEVICE, size=size, t_len=t).train()
    assert student.config.causal_temporal is True
    x, target = clip(size, t)
    prompt = target[:, 0]
    cut = t // 2
    supervise = torch.arange(t, device=DEVICE)[None] < cut
    changed = x.clone()
    changed[:, cut:] = torch.randn_like(changed[:, cut:])
    keys = ("mask_logits", "occ_logits", "unc_logits", "pass1_mask_logits_s4", "qm_coarse_logits")
    with g.install_f4_smallobj_writer_aux(student) as h:
        def run(video):
            with torch.random.fork_rng(devices=[0] if DEVICE == "cuda" else []), torch.autocast(
                    DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                out = student(video, prompt, return_aux=True)
                z = out["objbank_aux"]["f4"]["writer_tok"]
                assert z.shape[3:5] == (size//4, size//4)
                prefix = [out[k][:, :cut].detach() for k in keys] + [z[:, :, :cut].detach()]
                return prefix, h.loss(out, target, supervise_frame_mask=supervise)
        x.requires_grad_()
        a, loss = run(x)
        grad, = torch.autograd.grad(loss, x)
        b, replay = run(changed.requires_grad_())
        bits(loss.reshape(1), replay.reshape(1))
        for left, right in zip(a, b, strict=True):
            bits(left, right)
        future = grad[:, cut:].abs().max().item()
        assert future == 0.
        signal = grad[:, :cut].abs().max().item()
        assert 0 < signal < float("inf")
        bare = builder(DEVICE, size=size, t_len=t).eval()
        bare.load_state_dict(g.export_bank_free_state_dict(student), strict=True)
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            compare_outputs(student.eval()(x, prompt, return_aux=True), bare(x, prompt, return_aux=True), keys)
        record("student", parameters=sum(p.numel() for p in bare.parameters()), size=size, frames=t,
               causal_temporal=student.config.causal_temporal, future_frame_max_abs=0.,
               future_grad_max_abs=future, prefix_grad_max_abs=signal,
               export_bitwise_max_abs=0., extra_tensors=0)


def same_state(left, right):
    if left is None or right is None:
        assert left is right
        return
    assert type(left) is type(right) and vars(left).keys() == vars(right).keys()
    for key, value in vars(left).items():
        other = getattr(right, key)
        if torch.is_tensor(value):
            assert torch.isfinite(value).all(), key
            bits(value, other)
        else:
            assert value == other, key


def compact_write(original, kw, n):
    """Independent replay after physically removing every non-prompt prefix row."""
    def compact(x):
        return torch.cat((x[:, :1], x[:, -n:]), 1)
    mid = dict(kw["mid_out"])
    for key in ("writer_tok", "admit_prob", "s_pos_map"):
        mid[key] = compact(mid[key])
    slim = dict(kw, mid_out=mid, objbank_update_last_n=None)
    for key in ("mask_logits", "occ_logits", "pred_iou"):
        slim[key] = compact(kw[key])
    return original(**slim)


@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
@pytest.mark.parametrize("tta", ["none", "hflip"])
@pytest.mark.parametrize("n", [1, 8, 15])
@torch.inference_mode()
def test_i12_persistent_suffix(mode, tta, n):
    """Cold real predictions, guaranteed writes, then an absent suffix on warm state."""
    from results_vos import eval_vos_streaming as ev
    from second_opt.vos import object_bank_v1 as bank
    assert Path(ev.__file__).resolve() == g._SRC.parent / "results_vos/eval_vos_streaming.py"
    torch.manual_seed(1200 + n)
    window = 16
    model = tiny(mode, t=window).eval()
    cfg = ev.SlidingWindowConfig(window_size=window, img_size=64, tta=tta, use_query_only_last_n=True,
                                 use_rgb_stem_cache=False, dtype="float32", objbank_persistent=True)
    views = ["512", "512_hflip"] if tta == "hflip" else ["512"]
    frames = torch.randint(256, (window, 3, 64, 64), dtype=torch.uint8)
    prompt = torch.zeros(1, 64, 64)
    prompt[:, 12:44, 3:24] = 1
    pair = [ev.SlidingWindowStreamingAdapter(model, cfg, device=DEVICE) for _ in range(2)]
    for ad in pair:
        ad.reset(frames[0], prompt)
        assert ad._supports_query_only_last_n and ad._objbank_persistent and not ad._alf_active
    original = bank.update_object_bank_post_chunk
    calls = []
    for tick in range(3):
        if tick == 2:
            frames[-n:].zero_()
        outputs, raw = [], []
        for sliced, ad in zip((False, True), pair, strict=True):
            before = {v: bank.slice_object_bank_state(s, 0) for v, s in ad._objbank_by_view.items()}
            seen, expected, local = [], {}, {}

            def inputs(module, args, kw):
                view = views[len(seen)]
                seen.append(view)
                assert kw["update_objbank_state"] is True and kw["objbank_update_last_n"] == n
                assert kw.get("query_only_last_n") == (n if sliced else None)
                same_state(kw["objbank_state"], before.get(view))
                bits(args[1][0].cpu(), prompt if view == "512" else prompt.flip(-1))

            def adversary(decoder, args, out):
                if tick == 0:
                    return
                # Hold the network's predictions fixed across both paths. Make
                # prefix logits attractive even when the entire suffix is empty.
                mid = out["objbank_aux"]["mid"]
                anchor = mid["live_prompt_proto"][:, :, None, None, :]
                assert mid["live_prompt_valid"].all()
                mid["writer_tok"] = anchor.expand_as(mid["writer_tok"]).clone()
                mid["admit_prob"] = torch.ones_like(mid["admit_prob"])
                out["mask_logits"] = torch.full_like(out["mask_logits"], 12.)
                out["occ_logits"] = torch.full_like(out["occ_logits"], 12.)
                out["pred_iou"] = torch.ones_like(out["pred_iou"])
                if tick == 2:
                    out["mask_logits"][:, -n:] = -80.
                    out["occ_logits"][:, -n:] = -80.
                    out["pred_iou"][:, -n:] = 0
                    mid["admit_prob"][:, -n:] = 0

            def audited(**kw):
                view = seen[-1]
                assert kw["objbank_update_last_n"] == n and kw["mask_logits"].size(1) == window
                oracle = compact_write(original, kw, n)
                actual = original(**kw)
                same_state(actual, oracle)
                # Poison all prefix temporal evidence, including prompt-frame
                # predictions. The separately supplied immutable anchor is retained.
                poison = dict(kw, mid_out=dict(kw["mid_out"]))
                for block, keys in ((poison, ("mask_logits", "occ_logits", "pred_iou")),
                                    (poison["mid_out"], ("admit_prob", "writer_tok", "s_pos_map"))):
                    for key in keys:
                        block[key] = block[key].clone()
                        block[key][:, :-n] = float("nan")
                same_state(original(**poison), actual)
                expected[view] = oracle
                calls.append((tick, view, sliced))
                return actual

            def capture(module, args, out):
                local[seen[-1]] = [out[k] for k in ("mask_logits", "occ_logits", "pred_iou")]
                assert all(z.size(1) == (n if sliced else window) for z in local[seen[-1]])

            with (model.register_forward_pre_hook(inputs, with_kwargs=True),
                  model.decoder.register_forward_hook(adversary), model.register_forward_hook(capture),
                  patch.object(bank, "update_object_bank_post_chunk", audited)):
                pred = ad._forward_windows_tta_batch([list(frames)], [prompt], adapters=[ad],
                                                     n_new=n, slice_to_n_new=sliced)
            assert seen == views and list(ad._pending_objbank) == views
            assert list(ad._objbank_by_view) == list(before)
            for v in views:
                same_state(ad._objbank_by_view.get(v), before.get(v))
                state = ad._pending_objbank[v]
                same_state(state, expected[v])
                prior = 0 if not tick else before[v].global_frame_step.item()
                assert state.global_frame_step.item() == prior + n
                if tick == 1:
                    assert state.recent_valid[0, -1] and state.recent_step[0, -1] == prior + n
                if tick == 2:
                    for field in ("recent_protos", "recent_step", "recent_valid", "long_protos", "long_step"):
                        bits(getattr(state, field), getattr(before[v], field))
                    assert state.occ_streak.item() == n
            assert all(z is not None and z.size(1) == (n if sliced else window) for z in pred)
            if tick == 2:
                assert pred[0][:, -n:].max() < 0
            outputs.append(pred)
            raw.append(local)
            ad._commit_chunk_outputs(list(frames[-n:]), list(range(tick*n+1, (tick+1)*n+1)), [],
                                     window, *(z[0, -n:] for z in pred))
            assert not ad._pending_objbank
            for v in views:
                same_state(ad._objbank_by_view[v], expected[v])
            if tta == "hflip":
                normal, flipped = (ad._objbank_by_view[v] for v in views)
                for key, val in vars(normal).items():
                    if torch.is_tensor(val) and val.numel():
                        assert val.data_ptr() != getattr(flipped, key).data_ptr()
                if tick == 0:
                    # A distinct clock detects even a transient read from the wrong view.
                    flipped.global_frame_step.add_(1000)
                    assert normal.global_frame_step.item() == n
        for full, suffix in zip(*outputs, strict=True):
            bits(full[:, -n:], suffix)
        for v in views:
            same_state(pair[0]._objbank_by_view[v], pair[1]._objbank_by_view[v])
            for full, suffix in zip(raw[0][v], raw[1][v], strict=True):
                bits(full[:, -n:], suffix)
    assert len(calls) == len(set(calls)) == 6*len(views)
    record(f"i12_{mode}_{tta}_{n}", updates=len(calls), window=window, n_new=n, mode=mode, tta=tta,
           suffix_max_abs=0., state_max_abs=0., poisoned_prefix=True, empty_suffix=True, view_keys=views)


def test_installed_fullgraph_and_sync_free():
    """Trace through the actual CorrHyena forward, both hooks and the loss."""
    from torch._dynamo.utils import counters
    torch.manual_seed(67)
    model = tiny()
    x, target = clip()
    with g.install_f4_smallobj_writer_aux(model) as writer:
        def objective(rgb, labels):
            out = model(rgb, labels[:, 0], return_aux=True)
            return writer.loss(out, labels)
        with NoReads() as probe:
            expected = objective(x, target)
        assert probe.ops > 0 and not probe.reads
        counters.clear()
        run = torch.compile(objective, fullgraph=True, backend="eager")
        actual = run(x, target)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert writer.head.writer_proj.weight.grad.abs().max() > 0
        assert counters["stats"]["unique_graphs"] == 1 and not sum(counters["graph_break"].values())
        record("installed", graphs=1, graph_breaks=0, scalar_syncs=len(probe.reads), ops=probe.ops)


class Trace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))


def mini_train(head, f4, target):
    """Hold an actual teacher tap fixed to isolate the optimization signal."""
    x = f4.detach().float()
    prompt = target[:, 0]
    opt = torch.optim.SGD(head.parameters(), lr=.02)
    curve = []
    for i in range(21):
        opt.zero_grad(set_to_none=True)
        loss, info = head.compute_loss(head(x, prompt), target)
        curve.append(loss.detach())
        if i < 20:
            loss.backward()
            opt.step()
    assert info["small"].all()
    values = torch.stack(curve).tolist()
    assert all(a > b > 0 for a, b in zip(values, values[1:])), values
    record("mini_train", steps=20, features=list(x.shape), optimizer="SGD", lr=.02,
           trainable="G60 head on frozen 400M decoder f4", weight=head.weight,
           max_area_frac=info["area_frac"].max().item(), losses=values)


def test_400m_export_and_small_object_mini_train():
    from second_opt.vos import object_bank_v1 as bank
    torch.manual_seed(6057)
    size, t = (1024, 16) if DEVICE == "cuda" else (64, 4)
    bare = g.g57._providers()[1].build_teacher("soup5_bank_free", DEVICE)
    model = type(bare)(replace(bare.config, objbank_mode="writer_aux_only")).to(DEVICE)
    frames, target = clip(size, t)
    prompt = target[:, 0]
    before = bank.strip_objbank_state_dict(model.state_dict())
    bare.load_state_dict(before, strict=True)
    bare.eval()
    def predict(net, aux=False):
        with torch.no_grad(), torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            return net(frames, prompt, return_aux=aux)
    predict(bare)  # Prime caches outside the operation trace.
    with Trace() as baseline:
        ref = predict(bare)
    with g.install_f4_smallobj_writer_aux(model) as h:
        taps = []
        with model.decoder.register_forward_hook(lambda m, a, out: taps.append(out["_f4"]), prepend=True):
            train_out = predict(model.train(), True)
        z = train_out["objbank_aux"]["f4"]["writer_tok"]
        assert z.shape == (1, 1, t, size//4, size//4, 9)
        assert len(taps) == 1 and taps[0].shape == (t, 128, size//4, size//4)
        del train_out, z
        mini_train(h.head, taps.pop(), target)
        clean = g.export_bank_free_state_dict(model)
        assert clean.keys() == before.keys() == bare.state_dict().keys()
        assert all(v.data_ptr() == before[k].data_ptr() for k, v in clean.items())
        assert not any(isinstance(m, g.Stride4SmallObjWriterAuxHead) for m in bare.modules())
        bare.load_state_dict(clean, strict=True)
        with Trace() as stripped:
            exported = predict(bare)
        assert baseline.ops == stripped.ops and len(baseline.ops) > 0
        assert "objbank_aux" not in exported
        for k in HEADS:
            bits(ref[k], exported[k])
        with patch.object(h.head, "forward", side_effect=AssertionError("head ran during eval")):
            source = predict(model.eval(), True)
        compare_outputs(source, predict(bare, True))
        assert "f4" not in source["objbank_aux"]
        record("export", size=size, frames=t, channels=128, bitwise_max_abs=dict.fromkeys(HEADS, 0.),
               extra_tensors=len(clean)-len(before), stripped_tensors=len(model.state_dict())-len(clean),
               bare_ops=len(baseline.ops), exported_ops=len(stripped.ops), extra_ops=0,
               overhead_ms=0., basis="identical strict-loaded bare model and execution trace, zero added operations")


def test_release_inventory():
    hashes = g.files_sha256()
    for name, path in g._paths().items():
        assert hashes[name] == g.g57._sha(path)
        assert path.is_relative_to(g._REPO) or path.is_relative_to(g._SRC.parent) or path == g.g57._HARNESS
    assert g._PINS.items() <= hashes.items()
    assert g.g57._LAB_SHA.items() <= hashes.items()
    assert hashes["models"] == g.g57.UPSTREAM_PINS[g.g57._DEFAULT_PIN]["second_opt.vos.models"]
    assert hashes["bank"] == g.g57.UPSTREAM_PINS[g.g57._DEFAULT_PIN]["second_opt.vos.object_bank_v1"]
