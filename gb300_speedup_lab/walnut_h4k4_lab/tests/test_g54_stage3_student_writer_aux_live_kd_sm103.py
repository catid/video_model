"""CPU contracts for G54 v1."""
from copy import deepcopy
import hashlib
import json

import pytest
import torch
from torch import nn
import torch.distributed as dist

from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g
from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g52_pr2g_stage3_live_kd_sm103 import (
    pr2, sample, tiny, v11,
)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(54)
        yield


@pr2
def test_compile_bridge():
    x, p = sample(k=2)
    target = x[:, :, :2] > 0
    with g.Stage3WriterAuxLiveKDBridge(tiny(), tiny(causal=True)) as bridge:
        run = torch.compile(bridge, backend="eager", fullgraph=True)
        for active in (True, False, True):
            sup = torch.full(x.shape[:2], active)
            bridge.trainable.zero_grad(set_to_none=True)
            out = run(x, p, target_masks=target, supervise_frame_mask=sup)
            out.loss.backward()
            assert (out.writer_aux_loss > 0) == active
            assert bridge._capture is None
            grads = [q.grad for q in bridge.writer_aux.parameters()]
            assert all(v is not None and v.isfinite().all() for v in grads)
            assert any(v.count_nonzero() for v in grads) == active


class NoScalarReads(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func != torch.ops.aten._local_scalar_dense.default
        return func(*args, **(kwargs or {}))


@pr2
def test_real_student():
    x, p = sample()
    target = x[:, :, :1] > 0
    student = g.build_student("cpu", size=64, t_len=4)
    assert 125_000_000 < sum(q.numel() for q in student.parameters()) < 132_000_000
    idx = len(student.blocks) // 2
    norm = student.mid_corr_block.mid_q_norm
    hooks = dict(norm._forward_hooks)
    with g.Stage3WriterAuxLiveKDBridge(tiny(), student) as bridge:
        audit = g._audit_causality(bridge, x, p, target)
        assert audit["future_frame_max_abs"] == audit["future_frame_grad_max_abs"] == 0.
        assert audit["prefix_grad_max_abs"] > 0
        with NoScalarReads():
            out = bridge(x, p, target_masks=target)
            out.writer_aux_loss.backward()
        for block in student.blocks[:idx]:
            assert any(q.grad is not None and q.grad.count_nonzero() for q in block.parameters())
        assert all(q.grad is None for block in student.blocks[idx:] for q in block.parameters())
        opt = torch.optim.SGD(bridge.trainable.parameters(), lr=.001)
        losses = []
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            with NoScalarReads():
                out = bridge(x, p, target_masks=target)
                out.loss.backward()
            opt.step()
            losses.append(out.writer_aux_loss.detach())
        losses.append(bridge(x, p, target_masks=target).writer_aux_loss.detach())
        assert all(a > b for a, b in zip(losses, losses[1:]))
    assert norm._forward_hooks == hooks
    exported = g.export_clean_student(bridge)
    assert g._check_export(student, exported, x, p) == dict(extra_tensors=0, bitwise_max_abs=0.)
    assert type(exported) is type(student)
    ref = student.state_dict()
    assert all(torch.equal(v, ref[k]) for k, v in exported.state_dict().items())


@pr2
def test_compiled_static_ddp():
    from torch.testing._internal.distributed import multi_threaded_pg  # register CPU backend

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        x, p = sample()
        raw = g.build_student("cpu", size=64, t_len=4)
        student = nn.parallel.DistributedDataParallel(raw, static_graph=True)
        with g.Stage3WriterAuxLiveKDBridge(tiny(), student) as bridge:
            student.module.compile(backend="eager", fullgraph=True)
            bridge.writer_aux.module.compile(backend="eager", fullgraph=True)
            for active in (True, False, True):
                sup = torch.full(x.shape[:2], active)
                bridge.trainable.zero_grad(set_to_none=True)
                out = bridge(x, p, supervise_frame_mask=sup)
                out.loss.backward()
                assert (out.loss > 0) == active
                for mod in (student.module.blocks[0], bridge.writer_aux):
                    grads = [q.grad for q in mod.parameters() if q.grad is not None]
                    assert grads and all(q.isfinite().all() for q in grads)
                    assert any(q.count_nonzero() for q in grads) == active
    finally:
        dist.destroy_process_group()


@pr2
def test_two_rank_global_means_and_gradients():
    from concurrent.futures import ThreadPoolExecutor
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    x, p = sample(2)
    target = x[:, :, :1] > 0
    target[0, 2:] = False
    teacher, student = tiny().eval(), tiny(causal=True).eval()
    replicas = [(deepcopy(teacher), deepcopy(student)) for _ in range(2)]
    weights = torch.tensor([.75, 2.])
    masks = [torch.tensor(rows, dtype=torch.bool) for rows in (
        [[1, 1, 1, 1], [0, 1, 0, 0]], [[0]*4, [0, 0, 1, 1]], [[0]*4]*2)]
    ddp = nn.parallel.DistributedDataParallel

    def run(bridge, sl):
        results = []
        for sup in masks:
            bridge.trainable.zero_grad(set_to_none=True)
            out = bridge(x[sl], p[sl], target_masks=target[sl], supervise_frame_mask=sup[sl],
                         sample_weights=weights[sl])
            out.loss.backward()
            grads = {k: q.grad if q.grad is not None else torch.zeros_like(q)
                     for k, q in bridge.trainable.named_parameters()}
            results.append((out.writer_aux_loss.detach(), out.metrics, grads))
        return results

    with g.Stage3WriterAuxLiveKDBridge(teacher, student, fast=False) as bridge:
        head_state = bridge.writer_aux.state_dict()
        pooled = run(bridge, slice(None))
    store = dist.HashStore()

    def worker(rank):
        try:
            dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
            a, b = replicas[rank]
            with g.Stage3WriterAuxLiveKDBridge(a, ddp(b, static_graph=True), fast=False) as local:
                local.trainable["writer_aux"].load_state_dict(head_state)
                return run(local, slice(rank, rank+1))
        except Exception as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    prior = ddp._get_active_ddp_module()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ranks = list(pool.map(worker, range(2)))
    finally:
        ddp._active_ddp_module = prior
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
    for actual in ranks:
        torch.testing.assert_close(actual, pooled, atol=2e-6, rtol=1e-4)


def test_strip_names_and_collision():
    q = torch.randn(2)
    state = {"module.student._orig_mod.blocks.0.weight": q,
             "module.writer_aux.part_seed_queries": q, "writer_aux.writer_proj.weight": q,
             "decoder.writer_auxiliary.weight": q}
    assert g.strip_writer_aux_state_dict(state) == {
        "blocks.0.weight": q, "decoder.writer_auxiliary.weight": q}
    assert len(state) == 4
    with pytest.raises(ValueError, match="duplicate"):
        g.strip_writer_aux_state_dict(dict(state, **{"blocks.0.weight": q}))


def test_input_guards():
    for w in (float("nan"), -1., float("inf")):
        with pytest.raises(ValueError, match="writer_aux_weight"):
            g.Stage3WriterAuxLiveKDBridge(None, None, writer_aux_weight=w)
    if g.bank is None:
        with pytest.raises(ValueError, match="requires PR-2"):
            g.StudentWriterAuxHead(64)
        with pytest.raises(RuntimeError, match="PR-2G"):
            g.benchmark()


@pr2
@pytest.mark.parametrize("mode", ["none", "pos_bank"])
def test_disabled_exact_g52_and_active_composition(mode):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g52_pr2g_stage3_live_kd_sm103 import same_state

    teacher, student = tiny(mode), tiny(causal=True)
    x, p = sample()
    sup = torch.tensor([[False, True, False, True]])

    def run(cls, **opts):
        student.zero_grad(set_to_none=True)
        with cls(teacher, student, **opts) as bridge:
            if opts:
                assert bridge.writer_aux is None
                assert list(bridge.trainable) == ["student"]
                assert not student.mid_corr_block.mid_q_norm._forward_hooks
            out = bridge(x, p, supervise_frame_mask=sup)
            out.loss.backward()
            return out, [q.grad for q in student.parameters()]

    ref, expected = run(g.g52.Stage3LiveKDBridge)
    zero, actual = run(g.Stage3WriterAuxLiveKDBridge, writer_aux_weight=0.)
    assert type(zero) is type(ref)
    torch.testing.assert_close((zero[:3], actual), (ref[:3], expected), atol=0, rtol=0)
    with g.Stage3WriterAuxLiveKDBridge(teacher, student, writer_aux_weight=.10) as bridge:
        active = bridge(x, p, supervise_frame_mask=sup)
        assert torch.equal(active.loss, active.kd_loss + .10 * active.writer_aux_loss)
        assert active.writer_aux_loss > 0
        torch.testing.assert_close((active.kd_loss, active.mask_logits, active.occ_logits),
                                   ref[:3], atol=0, rtol=0)
        if mode == "none":
            assert active.next_state is zero.next_state is ref.next_state is None
        else:
            same_state(active.next_state, ref.next_state)
            same_state(zero.next_state, ref.next_state)
        with pytest.raises(ValueError, match="supervise_frame_mask"):
            bridge(x, p, supervise_frame_mask=sup[:, :-1])
        with pytest.raises(TypeError, match="bool"):
            bridge(x, p, supervise_frame_mask=sup.float())
        assert bridge._capture is None
    assert teacher.training and not student.mid_corr_block.mid_q_norm._forward_hooks


@pr2
def test_head_and_native_loss_absent_hinge_no_reads():
    # Identical tokens give cosine 1, hence absent margin 1 - 0.15.
    from torch.autograd.profiler_legacy import profile

    head = g.StudentWriterAuxHead(16)
    x = torch.randn(1, 1, 1, 1, 16).expand(1, 4, 2, 2, 16).clone().requires_grad_()
    p = torch.ones(1, 1, 8, 8)
    logits = torch.full((1, 4, 1, 8, 8), torch.nan, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, 0] = 1.
    with profile() as prof:
        mid = head(x, p)
        loss, terms = g.compute_objbank_writer_aux_loss(
            {"mid": mid}, mask_logits=logits, target_masks=target)
        loss.backward()
    assert not any(e.name == "aten::_local_scalar_dense" for e in prof.function_events)
    assert mid["writer_tok"].shape == (1, 4, 2, 2, 128)
    assert mid["live_part_protos"].shape == (1, 4, 128)
    assert mid["live_part_valid"].all()
    torch.testing.assert_close(mid["writer_tok"].norm(dim=-1), torch.ones(1, 4, 2, 2))
    torch.testing.assert_close(terms["loss_margin"], torch.tensor(.85))
    assert terms["loss_contrastive"] == 0. and logits.grad is None
    assert torch.isfinite(x.grad).all()


@pr2
def test_head_per_frame_and_empty_prompt():
    head = g.StudentWriterAuxHead(16)
    x = torch.randn(2, 5, 2, 2, 16)
    p = torch.ones(2, 2, 8, 8)
    x[1] = torch.nan
    p[1] = torch.nan
    x.requires_grad_()
    out = head(x, p)
    assert not out["live_prompt_valid"][2:].any()
    assert not out["live_part_valid"][2:].any()
    assert all(v.isfinite().all() for v in out.values())
    for i in range(1, x.size(1)):
        # Current frame and fixed prompt alone reproduce the admission decision.
        pair = head(x[:, [0, i]], p)
        for key in ("admit_logit", "writer_fg_frame"):
            torch.testing.assert_close(pair[key][:, 1], out[key][:, i])
        grad, = torch.autograd.grad(out["admit_logit"][:, i].sum(), x, retain_graph=True)
        assert grad.isfinite().all() and grad[0, i].count_nonzero()
        assert not grad[:, i+1:].count_nonzero() and not grad[1].count_nonzero()


@pr2
def test_native_semantics_on_masked_multi_object_clip():
    x, p = sample(2, k=2)
    target = (x[:, :, :2] > 0).float()
    target[:, 2] = 0.
    valid = torch.tensor([[True, True, True, False], [True]*4])
    objects = torch.tensor([[True, False], [True, True]])
    sup = torch.tensor([[False, True, True, True], [False, True, True, False]])
    x[~valid] = torch.nan
    p[~objects] = torch.nan
    target[~valid] = torch.nan
    opts = dict(target_masks=target, valid_objects=objects, valid_frame_mask=valid,
                supervise_frame_mask=sup, unknown_void_frames=~valid, occ_void_absent_guard=True,
                ignore_pixel_mask=torch.rand_like(target) < .1, distractor_mask=target < .5,
                sample_weights=torch.tensor([1., .5]))
    with g.Stage3WriterAuxLiveKDBridge(tiny(), tiny(causal=True)) as bridge:
        out = bridge(x, p, **opts)
        ref, metrics = g.bank.compute_objbank_writer_aux_loss(
            {"mid": out.writer_aux}, mask_logits=out.mask_logits, **opts)
        torch.testing.assert_close((out.writer_aux_loss, out.metrics), (ref, metrics), rtol=0, atol=0)
        assert torch.equal(ref, .4 * metrics["loss_contrastive"] + .35 * metrics["loss_margin"]
                           + .25 * metrics["loss_admission"])
        assert not out.writer_aux["live_prompt_valid"][1].any()
        out.loss.backward()
        assert all(q.grad is None or q.grad.isfinite().all() for q in bridge.trainable.parameters())
        assert all(q.grad is None for q in bridge.teacher.parameters())
        bridge.trainable.zero_grad(set_to_none=True)
        with NoScalarReads():
            blank = bridge(x, p, **dict(opts, valid_objects=torch.zeros_like(objects)))
            blank.loss.backward()
        assert blank.loss == blank.writer_aux_loss == 0.
        assert all(q.grad is None or not q.grad.count_nonzero() for q in bridge.trainable.parameters())


@v11
def test_benchmark_contract(monkeypatch, tmp_path):
    calls = []

    def measure(weight, iterations, *, soup5):
        calls.append((weight, iterations, soup5))
        return dict(median_ms=1. + weight, writer_aux_weight=weight)

    monkeypatch.setattr(g, "_measure", measure)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    path = tmp_path / "bench.json"
    report = g.benchmark(path)
    assert json.loads(path.read_text()) == report
    assert calls == [(0., 3, None), (.10, 3, None)]
    assert report["version"] == "v1" and report["stale_sections"] == []
    assert report["commit"].startswith("b79454a") and report["g52_version"] == "v4"
    hashes = report["files_sha256"]
    assert hashes["g52"] == g._G52_SHA256 and all(len(h) == 64 for h in hashes.values())
    row = report["comparisons"]["soup5_bank_free"]["1024:16"]
    assert row["mbs"] == 2 and row["delta_ms"] == pytest.approx(.10)
    soup5 = tmp_path / "soup5.pt"
    soup5.write_bytes(b"original")
    assert g.files_sha256(soup5=soup5)["soup5_checkpoint"] == hashlib.sha256(b"original").hexdigest()

    def mutate(*args, **kwargs):
        soup5.write_bytes(b"changed")
        return measure(*args, **kwargs)

    monkeypatch.setattr(g, "_measure", mutate)
    with pytest.raises(RuntimeError, match="changed during benchmark"):
        g.benchmark(path, soup5=soup5)
    assert json.loads(path.read_text()) == report
