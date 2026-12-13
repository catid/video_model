"""Pure CPU contracts for G52 v4."""
from contextlib import ExitStack, closing
from copy import deepcopy

import pytest
import torch
from torch import nn
import torch.distributed as dist

from gb300_speedup_lab.walnut_h4k4_lab import g52_pr2g_stage3_live_kd_sm103 as g

pr2 = pytest.mark.skipif(g.bank is None, reason="PR-2 model guards unavailable")
v11 = pytest.mark.skipif(not g._V11, reason="v1.1 requires PR-2G")


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(52)
        yield


def tiny(mode="none", t=4, causal=False):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=t, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=causal, hyena_backend="pytorch", use_iter_corr_2pass=True,
        ic2_causal_proto=causal, mfbank_causal_best=True,
        **({"objbank_v11_gates": True} if mode != "none" and g._V11 else {})))


def sample(b=1, t=4, k=1):
    frames = torch.randn(b, t, 3, 64, 64)
    return frames, (frames[:, 0, :k] > 0).float()


@pr2
def test_bank_free_teacher_targets_and_gradients():
    teacher, student = tiny(), tiny(causal=True)
    x, p = sample()
    with g.Stage3LiveKDBridge(teacher, student) as bridge:
        targets, state = bridge.teacher_chunk(x, p)
        assert state is targets.reid_margin is None and targets.presence is targets.occ
        result = bridge(x, p)
        result.loss.backward()
        assert result.loss > 0


@pr2
@torch.no_grad()
def test_real_128m_causal_online():
    student = g.build_student("cpu", size=64, t_len=16).eval()
    assert 125_000_000 < sum(p.numel() for p in student.parameters()) < 132_000_000
    x, p = sample(t=16)
    with g.Stage3LiveKDBridge(tiny(t=16), student) as bridge:
        result = bridge(x, p)
        assert g.g34._future_leak(student, x, p) == 0.
    assert g._online_error(student, x, p) < 1e-5
    with closing(g.online_student(student, fp32=False)) as engine:
        for i, frame in enumerate(x.unbind(1)):
            out = engine.reset(frame, p) if not i else engine.step(frame)
            for key in ("mask_logits", "occ_logits"):
                assert (out[key] - getattr(result, key)[:, i:i+1]).abs().max() < 1e-5
        engine.step(x[:, 0])
        full = engine.state_breakdown()
        engine.step(x[:, 1])
        assert engine.state_breakdown() == full and full["fa3d_kv"] > 0


@pr2
def test_fullgraph_bridge_rejects_native_writer():
    with g.Stage3LiveKDBridge(tiny("pos_bank"), tiny(causal=True), fused_writer=False) as bridge:
        compiled = torch.compile(bridge, fullgraph=True, backend="eager")
        with pytest.raises(RuntimeError, match="compiled calls require fused_writer=True"):
            compiled(*sample())


@pr2
def test_fullgraph_bank_free_bridge_needs_no_writer():
    with g.Stage3LiveKDBridge(tiny(), tiny(causal=True), fused_writer=False) as bridge:
        compiled = torch.compile(bridge.teacher_chunk, fullgraph=True, backend="eager")
        targets, state = compiled(*sample())
        assert state is None and targets.mask.isfinite().all()


@pr2
def test_static_ddp_fullgraph():
    from torch.testing._internal.distributed import multi_threaded_pg  # registers threaded backend

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        student = g.build_student("cpu", size=64, t_len=4)
        ddp = nn.parallel.DistributedDataParallel(student, static_graph=True)
        x, p = sample()
        with g.Stage3LiveKDBridge(tiny(), ddp) as bridge:
            ddp.module.compile(fullgraph=True, backend="eager")
            for active in (True, False, True):
                ddp.zero_grad(set_to_none=True)
                sup = torch.full((1, 4), active)
                out = bridge(x, p, supervise_frame_mask=sup)
                out.loss.backward()
                assert (out.loss > 0) == active
                grads = [q.grad for q in student.parameters() if q.grad is not None]
                assert grads and all(torch.isfinite(x).all() for x in grads)
                assert any(x.count_nonzero() for x in grads) == active
    finally:
        dist.destroy_process_group()


def same_state(actual, expected):
    assert vars(actual).keys() == vars(expected).keys()
    for key, ref in vars(expected).items():
        value = getattr(actual, key)
        if isinstance(ref, torch.Tensor):
            assert not value.requires_grad and not value.is_inference()
            torch.testing.assert_close(value, ref, atol=1e-6 if ref.is_floating_point() else 0,
                                       rtol=0, msg=lambda msg: f"{key} {msg}")
        else:
            assert value == ref


@pr2
def test_fullgraph_bridge_masked_carry():
    x, p = sample(k=2)
    valid = torch.tensor([[True, True, False, True]])
    with g.Stage3LiveKDBridge(tiny("pos_bank"), tiny(causal=True).eval()) as bridge:
        _, state = bridge.teacher_chunk(x, p)
        x[~valid] = torch.nan
        compiled = torch.compile(bridge, fullgraph=True, backend="eager")
        for active, clocks in ((True, [4, 3]), (False, [4, 4])):
            kwargs = dict(valid_frame_mask=valid, valid_objects=torch.tensor([[active, not active]]),
                          supervise_frame_mask=torch.tensor([[False, False, True, active]]),
                          objbank_update_last_n=2)
            ref = bridge(x, p, state, **kwargs)
            got = compiled(x, p, state, **kwargs)
            torch.testing.assert_close(got.mask_logits, ref.mask_logits)
            torch.testing.assert_close(got.occ_logits, ref.occ_logits)
            torch.testing.assert_close(got.loss, ref.loss)
            assert got.loss > 0 if active else got.loss == 0
            same_state(got.next_state, ref.next_state)
            assert got.next_state.global_frame_step.tolist() == clocks
            bridge.student.zero_grad(set_to_none=True)
            got.loss.backward()
            grads = [q.grad for q in bridge.student.parameters() if q.grad is not None]
            assert grads and all(grad.isfinite().all() for grad in grads)
            assert any(grad.count_nonzero() for grad in grads) == active
            state = got.next_state


@pr2
@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
@torch.no_grad()
def test_window_carry(mode):
    video, p = sample(2, 24, 2)
    teacher = tiny(mode, t=16).eval()
    windows = list(g.sliding_windows(video))
    assert torch.equal(torch.cat([x[:, -n:] for x, _, n in windows], 1), video[:, 1:])
    if g._V11:
        assert teacher.mid_corr_block.objbank_mid.prov_neg_weight == 0.
        audit = g._audit_writer(teacher, windows, p)
        assert audit["bank_item_syncs"] == 0 and audit["native_state_max_abs"] <= 1e-6
    state = None
    native = []
    for x, _, n in windows:
        out = teacher(x, p, objbank_state=state, update_objbank_state=True, objbank_update_last_n=n)
        state = out["objbank_next_state"]
        native.append(state)
    state = None
    with g.Stage3LiveKDBridge(teacher, tiny(t=16, causal=True).eval()) as bridge:
        for (x, sup, n), ref, clock in zip(windows, native, (15, 19, 23), strict=True):
            assert torch.equal(x[:, 0], video[:, 0])
            assert sup.sum(1).tolist() == [n, n] and sup[:, -n:].all()
            result = bridge(x, p, state, supervise_frame_mask=sup, objbank_update_last_n=n)
            assert result.loss.isfinite()
            assert g.g34._future_leak(bridge.student, x, p) == 0.
            same_state(result.next_state, ref)
            assert result.next_state.global_frame_step.tolist() == [clock] * 4
            targets, masked = bridge.teacher_chunk(x, p, state, valid_frame_mask=torch.ones_like(sup),
                                                    objbank_update_last_n=n)
            same_state(masked, ref)
            assert targets.reid_margin.shape[:3] == (2, 16, 2)
            if state is not None:
                assert state.global_frame_step.tolist() == [clock - n] * 4
            state = result.next_state


def observations():
    from second_opt.vos.models import VOSModelConfig
    cfg = VOSModelConfig(family="corr_4d_v3", objbank_mode="pos_drm_presence",
                         objbank_v11_gates=True, objbank_dim=3, objbank_num_parts=1)
    a, b, c = torch.eye(3)
    anchor = a.view(1, 1, 3)
    valid = torch.ones(1, 1, dtype=torch.bool)
    z = torch.zeros(1, 2, 7, 7, 3)
    z[:, :, 3, 3] = a
    z[:, :, 1, 1] = c  # exactly inside the 5x5 halo
    z[:, :, 0, 0] = b
    scores = torch.zeros(1, 2, 7, 7)
    scores[:, :, 1, 1] = 1.
    logits = torch.full((1, 2, 1, 7, 7), -10.)
    logits[..., 3, 3] = 4.
    mid = dict(live_prompt_proto=anchor, live_part_protos=anchor, live_prompt_valid=valid,
               live_part_valid=valid, writer_tok=z, s_pos_map=scores, admit_prob=torch.ones(1, 2))
    return cfg, dict(mask_logits=logits, occ_logits=torch.full((1, 2, 1), 4.),
                     objbank_aux=dict(mid=mid))


@v11
@pytest.mark.parametrize("fallback", [False, True])
def test_fullgraph_masked_bank_write(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(g, "g51", None)
    cfg, out = observations()
    compiled = torch.compile(g._write_bank, fullgraph=True, backend="eager")

    def write(state, frames, present=True):
        objects = torch.tensor([[present]])
        valid = torch.tensor(frames).view(1, 2, 1) & objects[:, None]
        kwargs = dict(valid=valid, valid_objects=objects)
        expected = g._write_bank(cfg, out, state, 1, **kwargs)
        actual = compiled(cfg, out, state, 1, **kwargs)
        same_state(actual, expected)
        return actual

    state = write(None, [True, True])
    assert state.global_frame_step.item() == 1 and state.recent_valid.any()
    # A live positive purges a conflicting negative even on a padded query,
    # but an absent object must retain its entire incoming state.
    state.drm_valid[0, 0] = True
    state.drm_protos[0, 0] = state.recent_protos[0, -1]
    padded = write(state, [True, False])
    assert padded.global_frame_step.item() == 1 and not padded.drm_valid.any()
    same_state(write(state, [True, True], present=False), state)
    assert state.drm_valid[0, 0]


@v11
@pytest.mark.parametrize("fallback", [False, True])
def test_gates_no_scalar_reads(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(g, "g51", None)
    cfg, out = observations()
    mid = out["objbank_aux"]["mid"]

    def advance(state):
        expected = g._write_bank(cfg, out, state, 1, fused=False)
        with g.g39._BankReadbacks() as counter:
            actual = g._write_bank(cfg, out, state, 1)
        assert counter.count == 0
        same_state(actual, expected)
        return actual

    state = advance(None)
    assert not state.prov_neg_valid.any() and state.long_valid.any()
    mid["s_pos_map"][:, :, 0, 0] = 1.
    for count in (1, 2):
        state = advance(state)
        assert state.prov_neg_count[0, 0] == count and not state.drm_valid.any()
    state = advance(state)
    assert state.drm_valid.any() and not state.prov_neg_valid.any()
    mid["s_pos_map"].zero_()
    state = advance(state)
    assert state.drm_strength[0, 0] == .90
    # A weakly anchored positive must cancel the live negative, even below .45.
    mid["writer_tok"][:, :, 3, 3] = torch.tensor([.40, .84**.5, 0.])
    state = advance(state)
    assert not state.drm_valid.any()
    # The same negative cannot reappear while the new positive is live.
    mid["writer_tok"][:, :, 3, 3] = torch.tensor([1., 0., 0.])
    mid["s_pos_map"][:, :, 0, 0] = 1.
    state = advance(state)
    assert not state.prov_neg_valid.any() and not state.drm_valid.any()


@pr2
@pytest.mark.parametrize("order", [
    "standalone", "master_first", "bridge_first", "master_out_of_order", "bridge_out_of_order",
])
@torch.no_grad()
def test_unowned_suffix_and_master(order):
    from second_opt.vos.models import DecoderIterCorr2Pass
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29
    from gb300_speedup_lab.walnut_h4k4_lab import g49_pr2f_decoder_and_master_stack_sm103 as master

    def lease():
        if g.g51 is not None:
            return g.g51.install_pr2g_master_stack(tiny())
        from pathlib import Path
        pr2f = Path(g.bank.__file__).resolve().parents[2] == master._SRC
        return master.install_pr2f_master_stack(tiny(), enable_g46=pr2f)

    sibling = DecoderIterCorr2Pass(32, 32, 1, fast_v2=True).eval()
    args = torch.randn(4, 32, 8, 8), torch.rand(1, 1, 32, 32), torch.randn(1, 4)
    opts = dict(B=1, T=4, query_only_last_n=2)
    ref = sibling(*args, **opts)
    original = DecoderIterCorr2Pass.forward
    acquire = g29._acquire_causal_global_shims_locked
    release = g29._release_causal_global_shims_locked
    with ExitStack() as stack:
        if order in ("master_first", "master_out_of_order"):
            handle = stack.enter_context(lease())
        bridge = stack.enter_context(g.Stage3LiveKDBridge(tiny(), tiny(causal=True)))
        if order in ("bridge_first", "bridge_out_of_order"):
            stack.enter_context(lease())
        assert order == "standalone" or master.g49_status()["active"]
        if order == "master_out_of_order":
            with g.Stage3LiveKDBridge(tiny(), tiny(causal=True)):
                handle.close()
            assert not master.g49_status()["installed"]
        torch.testing.assert_close(sibling(*args, **opts), ref, rtol=0, atol=0)
        with pytest.raises(ValueError, match="full chunks"):
            bridge.student.decoder.iter_corr(*args, **opts)
        assert bridge(*sample()).loss.isfinite()
        if order == "bridge_out_of_order":
            bridge.close()
            assert master.g49_status()["active"]
            torch.testing.assert_close(sibling(*args, **opts), ref, rtol=0, atol=0)
    assert DecoderIterCorr2Pass.forward is original
    assert g29._acquire_causal_global_shims_locked is acquire
    assert g29._release_causal_global_shims_locked is release
    cached = g29._CAUSAL_SHIM_STATE["shims"]["IC2.forward"]
    assert cached.__wrapped__ is cached.orig
    with pytest.raises(RuntimeError, match="closed"):
        bridge(*sample())


@pytest.mark.skipif(g.g51 is None, reason="requires the PR-2G master")
@pytest.mark.parametrize("close_master_first", [False, True])
@torch.no_grad()
def test_banked_master_spans_successive_bridges(close_master_first):
    from second_opt.vos.attention_3d import FlashAttention3D

    teacher, student = tiny("pos_bank").eval(), tiny(causal=True).eval()
    x, p = sample()
    original = FlashAttention3D._forward_from_qkv
    with ExitStack() as stack:
        first = stack.enter_context(g.Stage3LiveKDBridge(teacher, student))
        expected = first(x, p).mask_logits
        master = stack.enter_context(g.g51.install_pr2g_master_stack(teacher))
        first.close()
        assert master.active
        with g.Stage3LiveKDBridge(teacher, student) as second:
            actual = second(x, p).mask_logits
            if close_master_first:
                master.close()
                torch.testing.assert_close(second(x, p).mask_logits, expected, rtol=0, atol=0)
        assert close_master_first or master.active
    assert FlashAttention3D._forward_from_qkv is original
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pr2
@pytest.mark.parametrize("master_first", [False, True])
def test_repeated_secondary_bridges_reuse_ic2(master_first):
    from second_opt.vos.models import DecoderIterCorr2Pass
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as g29
    from gb300_speedup_lab.walnut_h4k4_lab import g49_pr2f_decoder_and_master_stack_sm103 as g49

    original = DecoderIterCorr2Pass.forward
    ledger = g29._CAUSAL_SHIM_STATE["shims"]
    teacher, student = tiny(), tiny(causal=True)
    with ExitStack() as stack:
        if master_first:
            master = stack.enter_context(g49.install_pr2f_master_stack())
        primary = stack.enter_context(g.Stage3LiveKDBridge(tiny(), tiny(causal=True)))
        if not master_first:
            master = stack.enter_context(g49.install_pr2f_master_stack())
        scoped = DecoderIterCorr2Pass.forward
        for _ in range(64):
            with g.Stage3LiveKDBridge(teacher, student):
                assert DecoderIterCorr2Pass.forward is ledger["IC2.forward"] is scoped
            assert DecoderIterCorr2Pass.forward is ledger["IC2.forward"] is scoped
        master.close()
        live = ledger["IC2.forward"]
        assert DecoderIterCorr2Pass.forward is live
        assert live.__wrapped__.__wrapped__ is live.orig
        assert primary(*sample()).loss.isfinite()
    assert DecoderIterCorr2Pass.forward is original
    cached = ledger["IC2.forward"]
    assert cached.__wrapped__ is cached.orig


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("banked", [True, False])
def test_exact_kl_and_gradients(fused, banked):
    valid = torch.tensor([[True, True, False, True], [True, True, True, True]])
    sup = torch.tensor([[True, True, True, False], [True, False, False, True]])
    objects = torch.tensor([[True, True], [False, True]])
    rows = (valid & sup)[..., None] & objects[:, None]
    rows[:, 0] = False

    def data(*hw):
        x = torch.randn(*rows.shape, *hw)
        x[~rows] = torch.nan
        return x.requires_grad_()

    s, o, m, p = data(4, 4), data(), data(4, 4), data()
    z = data(2, 2) if banked else None
    labels = g.Targets(m, p, p, z)
    loss = g.live_kd_loss(s, o, labels, valid_frame_mask=valid, supervise_frame_mask=sup,
                          valid_objects=objects, fused=fused)

    def kl(x, y):
        x, y = x.double(), y.detach().double()
        return torch.nn.functional.softplus(x) - torch.nn.functional.softplus(y) + (y-x)*y.sigmoid()

    pixel = kl(s[rows], m[rows])
    if z is not None:
        prob = m[rows].detach().double().sigmoid()
        pixel += prob * (1-prob) * kl(s[rows], z[rows].repeat_interleave(2, -1).repeat_interleave(2, -2))
    ref = pixel.mean() + .1 * kl(o[rows], p[rows]).mean()
    torch.testing.assert_close(loss, ref.float())
    expected = torch.autograd.grad(ref, (s, o))
    loss.backward()
    torch.testing.assert_close((s.grad, o.grad), expected)
    assert not s.grad[~rows].count_nonzero() and not o.grad[~rows].count_nonzero()
    assert all(x is None or x.grad is None for x in labels)


@pr2
@pytest.mark.parametrize("mode", ["none", "pos_bank"])
@pytest.mark.parametrize("fast", [False, True])
def test_padding_before_forward_supervision_after(mode, fast):
    teacher, student = tiny(mode), tiny(causal=True)
    x, p = sample(2, 4, 2)
    valid = torch.tensor([[True, True, False, True], [False, True, True, True]])
    objects = torch.tensor([[True, False], [True, True]])
    sup = torch.tensor([[True, False, True, True], [True, False, False, True]])
    x[~valid] = torch.nan
    p[~(valid[:, :1] & objects)] = torch.nan
    x.requires_grad_()
    seen = []

    def record(module, args):
        seen.append(args)

    with (teacher.register_forward_pre_hook(record), student.register_forward_pre_hook(record),
          g.Stage3LiveKDBridge(teacher, student, fast=fast) as bridge):
        assert not teacher.training and not any(q.requires_grad for q in teacher.parameters())
        with pytest.raises(ValueError, match="supervise_frame_mask"):
            bridge(x, p, supervise_frame_mask=sup[:, :-1])
        with pytest.raises(ValueError, match="valid_frame_mask"):
            bridge(x, p, valid_frame_mask=valid.float().fill_(torch.nan))
        assert not seen
        kwargs = dict(valid_objects=objects, valid_frame_mask=valid)
        out = bridge(x, p, supervise_frame_mask=sup, **kwargs)
        assert len(seen) == 2
        for frames, prompt in seen:
            assert torch.equal(frames, x.nan_to_num()) and torch.equal(prompt, p.nan_to_num())
        out.loss.backward()
        assert torch.isfinite(x.grad).all() and not x.grad[~valid].count_nonzero()
        assert all(q.grad is None or torch.isfinite(q.grad).all() for q in student.parameters())
        assert all(q.grad is None for q in teacher.parameters())
        other = bridge(x, p, supervise_frame_mask=torch.zeros_like(sup), **kwargs)
        assert other.loss == 0 and out.loss > 0
        torch.testing.assert_close(other.mask_logits, out.mask_logits, rtol=0, atol=0)
        if mode == "pos_bank":
            same_state(other.next_state, out.next_state)
            assert out.next_state.global_frame_step.tolist() == [2, 0, 3, 3]
            assert not out.next_state.prompt_valid[1:].any()
    assert teacher.training and next(teacher.parameters()).requires_grad


@pr2
def test_two_rank_query_mean():
    from concurrent.futures import ThreadPoolExecutor
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    teacher, student = tiny().eval(), tiny(causal=True).eval()
    replicas = [(deepcopy(teacher), deepcopy(student)) for _ in range(2)]
    x, p = sample(2)
    masks = [torch.tensor(rows, dtype=torch.bool) for rows in (
        [[1, 1, 1, 1], [1, 0, 0, 1]], [[1, 0, 0, 0], [1, 1, 0, 1]], [[1, 0, 0, 0]]*2)]

    def run(net, sl):
        results = []
        with g.Stage3LiveKDBridge(net[0], net[1]) as bridge:
            for sup in masks:
                net[1].zero_grad(set_to_none=True)
                out = bridge(x[sl], p[sl], supervise_frame_mask=sup[sl])
                out.loss.backward()
                grads = [q.grad if q.grad is not None else torch.zeros_like(q) for q in net[1].parameters()]
                results.append((out.loss.detach(), grads))
        return results

    pooled = run((teacher, student), slice(None))
    store = dist.HashStore()
    ddp = nn.parallel.DistributedDataParallel

    def worker(rank):
        try:
            dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
            a, b = replicas[rank]
            return run((a, ddp(b, static_graph=True)), slice(rank, rank+1))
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
    for (loss, grads), (left, a), (right, b) in zip(pooled, *ranks, strict=True):
        torch.testing.assert_close((left + right) / 2, loss)
        assert grads
        for actual in (a, b):
            torch.testing.assert_close(actual, grads, atol=2e-6, rtol=1e-4)


@v11
def test_cpu_benchmark_contract(monkeypatch, tmp_path):
    import hashlib
    import json
    calls = []

    def measure(arm, fast, iterations, *, soup5):
        calls.append((arm, fast, iterations))
        return dict(median_ms=2. if fast else 3., peak_bytes=10, future_frame_max_abs=0.)

    monkeypatch.setattr(g, "_measure", measure)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    path = tmp_path / "report.json"
    report = g.benchmark(path)
    assert json.loads(path.read_text()) == report
    assert report["version"] == "v4" and not report["stale_sections"]
    assert "soup5_checkpoint" not in report["files_sha256"]
    assert report["commit"].startswith("b79454a")
    assert all(len(v) == 64 for v in report["files_sha256"].values())
    assert calls == [(arm, fast, 3) for arm in g.ARMS for fast in (False, True)]
    for arm, mode in g.ARMS.items():
        row = report["comparisons"][arm]["1024:16"]
        assert row["speedup"] == 1.5 and row["mode"] == mode and row["mbs"] == 2
        assert row["objbank_v11_gates"] == (mode != "none")

    checkpoint = tmp_path / "soup5.pt"
    checkpoint.write_bytes(b"original")
    report = g.benchmark(path, soup5=checkpoint)
    assert report["files_sha256"]["soup5_checkpoint"] == hashlib.sha256(b"original").hexdigest()

    def change_checkpoint(arm, fast, iterations, *, soup5):
        soup5.write_bytes(b"changed")
        return measure(arm, fast, iterations, soup5=soup5)

    monkeypatch.setattr(g, "_measure", change_checkpoint)
    with pytest.raises(RuntimeError, match="changed during benchmark"):
        g.benchmark(path, soup5=checkpoint)
    assert json.loads(path.read_text()) == report


@v11
def test_replay_restore_and_live_boundary():
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    cfg, out = observations()
    s = g._write_bank(cfg, out, None, 0)
    s.recent_protos[0, 0, 1] = 1.
    s.recent_valid[0, 0] = True
    for key in ("prov_neg", "drm"):
        getattr(s, key + "_valid")[0, :2] = True
        getattr(s, key + "_protos")[0, :2, 1] = torch.tensor([.72, .719])
    with suppress_carry_staging_guard():
        same_state(g._write_bank(cfg, out, s, 1), s)
        assert g._write_bank(cfg, out, None, 1) is None
    expected = g._write_bank(cfg, out, s, 0, fused=False)
    for new in (g.restore_bank(s), g._write_bank(cfg, out, s, 0)):
        same_state(new, expected)
        assert new.drm_valid[0, :2].tolist() == [False, True]
        assert new.prov_neg_valid[0, :2].tolist() == [False, True]
    assert s.drm_valid[0, 0] and s.prov_neg_valid[0, 0]


@pr2
def test_causal_guard_and_shared_weights():
    with pytest.raises(ValueError, match="causal"):
        g.Stage3LiveKDBridge(tiny(), tiny())
    student = tiny(causal=True)
    with pytest.raises(ValueError, match="disjoint"):
        g.Stage3LiveKDBridge(student, student)
