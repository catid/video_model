"""CPU contracts for the G39 PR-2E sliding-window live KD bridge."""
import importlib.util
import json
from contextlib import closing
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

try:
    HAS_BANK = importlib.util.find_spec("second_opt.vos.object_bank_v1") is not None
except ModuleNotFoundError:
    HAS_BANK = False

pytestmark = pytest.mark.skipif(not HAS_BANK, reason="requires Walnut PR-2C/D/E object_bank_v1")
if HAS_BANK:
    from second_opt.vos import object_bank_v1 as bank
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    from gb300_speedup_lab.walnut_h4k4_lab import g39_pr2e_sliding_window_live_kd_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(before)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39)
        yield


def tiny(mode="none", t=4):
    model = CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=t, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=mode == "none", hyena_backend="pytorch"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "objbank_" in name and "out.weight" in name:
                p.normal_(std=0.04)
    return model


def sample(b=1, t=4, k=1):
    x = torch.randn(b, t, 3, 64, 64)
    return x, (x[:, 0, :k] > 0).float()


def same_state(actual, expected):
    assert vars(actual).keys() == vars(expected).keys()
    for name, ref in vars(expected).items():
        value = getattr(actual, name)
        if isinstance(ref, torch.Tensor):
            assert not value.requires_grad and not value.is_inference()
            torch.testing.assert_close(value, ref, rtol=0, atol=0, msg=lambda s: f"{name}: {s}")
        else:
            assert value == ref


@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
@pytest.mark.parametrize("fast", [False, True])
@torch.no_grad()
def test_native_15_4_4_full_window_and_bank_parity(mode, fast):
    teacher, student = tiny(mode, 16).eval(), tiny(t=16).eval()
    video, prompt = sample(b=2, t=24, k=2)
    windows = list(g.sliding_windows(video))
    assert torch.equal(torch.cat([x[:, -n:] for x, _, n in windows], 1), video[:, 1:])
    audit = g._audit_writer(teacher, windows, prompt)
    assert audit["bank_item_syncs"] == 0
    assert audit["bank_item_syncs_by_case"] == dict(unmasked=0, all_valid=0, missing_prompt=0)
    assert audit["exact_native_state"] == (audit["native_state_max_abs"] == 0.)
    assert audit["native_state_atol"] == audit["native_state_rtol"] == 1e-6
    valid = torch.ones(2, 16, dtype=torch.bool)
    expected = []
    state = None
    for (x, sup, n), offset in zip(windows, (0, 4, 8), strict=True):
        assert torch.equal(x[:, 0], video[:, 0])
        assert torch.equal(x[:, 1:], video[:, offset + 1:offset + 16])
        assert sup.sum(1).tolist() == [n, n] and sup[:, -n:].all()
        raw = teacher(x, prompt, objbank_state=state, update_objbank_state=True,
                      objbank_update_last_n=n)
        state = raw["objbank_next_state"]
        expected.append(raw)

    seen = []

    def record(module, args):
        seen.append(args[0].clone())

    teacher.train()
    providers = (bank.update_object_bank_post_chunk, bank.compute_objbank_writer_aux_loss,
                 bank.DecoupledPresenceHead.forward, CorrHyena4DV3.forward)
    with (teacher.register_forward_pre_hook(record), student.register_forward_pre_hook(record),
          g.LiveKDBridge(teacher, student, fast=fast) as bridge):
        assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
        state = None
        for (x, sup, n), raw, clock in zip(windows, expected, (15, 19, 23), strict=True):
            seen.clear()
            result = bridge(x, prompt, state, valid_frame_mask=valid, supervise_frame_mask=sup,
                            objbank_update_last_n=n)
            assert len(seen) == 2 and all(torch.equal(frames, x) for frames in seen)
            assert result.next_state.global_frame_step.tolist() == [clock] * 4
            same_state(result.next_state, raw["objbank_next_state"])
            if state is not None:
                assert (state.global_frame_step == clock - n).all()
                assert result.next_state.prompt_proto.data_ptr() != state.prompt_proto.data_ptr()
            targets, carried = bridge.teacher_chunk(x, prompt, state, objbank_update_last_n=n)
            same_state(carried, result.next_state)
            aux = raw["objbank_aux"]
            presence = raw["occ_logits"] if mode == "pos_bank" else (
                aux["dec"]["aux_presence_logit"].view(2, 2, 16).transpose(1, 2))
            margin = aux["mid"]["reid_margin_map"].view(2, 2, 16, 4, 4).transpose(1, 2)
            torch.testing.assert_close(tuple(targets), (raw["mask_logits"], raw["occ_logits"], presence, margin))
            ref = g.g34.live_kd_loss(result.mask_logits, result.occ_logits, targets,
                                     sup[..., None].expand(2, 16, 2), fused=False)
            torch.testing.assert_close(result.loss, ref)
            state = result.next_state
        assert providers == (bank.update_object_bank_post_chunk, bank.compute_objbank_writer_aux_loss,
                             bank.DecoupledPresenceHead.forward, CorrHyena4DV3.forward)
    assert teacher.training and next(teacher.parameters()).requires_grad
    assert providers == (bank.update_object_bank_post_chunk, bank.compute_objbank_writer_aux_loss,
                         bank.DecoupledPresenceHead.forward, CorrHyena4DV3.forward)
    with pytest.raises(RuntimeError, match="closed"):
        bridge.teacher_chunk(x, prompt)


@pytest.mark.parametrize("fast", [False, True])
def test_supervision_independent_of_context_and_writes(fast):
    teacher, student = tiny("pos_drm_presence"), tiny()
    x, prompt = sample(b=2, k=2)
    valid = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.bool)
    objects = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
    sup = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
    x[1, 1] = torch.nan
    with g.LiveKDBridge(teacher, student, fast=fast) as bridge:
        kwargs = dict(valid_frame_mask=valid, valid_objects=objects, objbank_update_last_n=1)
        result = bridge(x, prompt, supervise_frame_mask=sup, **kwargs)
        assert result.next_state.global_frame_step.tolist() == [1, 0, 1, 1]
        assert (result.next_state.recent_step[1] == -1).all()
        assert (result.next_state.long_step[1] == -1).all()
        assert result.loss > 0
        grads = torch.autograd.grad(result.loss, (result.mask_logits, result.occ_logits))
        rows = (valid & sup)[..., None] & objects[:, None, :]
        rows[:, 0] = False
        for grad in grads:
            assert grad[rows].abs().max() > 0 and not grad[~rows].count_nonzero()
        empty = bridge(x, prompt, supervise_frame_mask=~valid, **kwargs)
        same_state(empty.next_state, result.next_state)
        assert torch.equal(empty.mask_logits, result.mask_logits)
        assert torch.equal(empty.occ_logits, result.occ_logits)
        assert empty.loss.item() == 0.0
        empty.loss.backward()
        assert all(p.grad is None or not p.grad.count_nonzero() for p in student.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        kwargs["objbank_update_last_n"] = 0
        cold = bridge(x, prompt, supervise_frame_mask=sup, **kwargs)
        assert cold.loss == result.loss and not cold.next_state.global_frame_step.any()
        assert cold.next_state.prompt_valid.dtype == cold.next_state.part_valid.dtype == torch.bool
        assert cold.next_state.prompt_valid.flatten().tolist() == [True, False, True, True]


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
def test_missing_prompt_is_empty_before_bank_read_and_kd(fast, mode):
    teacher, student = tiny(mode, 3), tiny(t=3)
    x, prompt = sample(b=2, t=3, k=2)
    valid = torch.tensor([[1, 1, 1], [0, 1, 1]], dtype=torch.bool)
    empty = prompt.clone()
    empty[1].zero_()
    x[1, 0] = torch.nan
    seen = []

    def capture(module, args, out):
        mid = out["objbank_aux"]["mid"]
        seen.append((mid["live_prompt_valid"], mid["live_part_valid"]))

    with teacher.register_forward_hook(capture), g.LiveKDBridge(teacher, student, fast=fast) as bridge:
        _, saved = bridge.teacher_chunk(x.nan_to_num(), prompt, objbank_update_last_n=0)
        for state in (None, saved):
            ref, expected = bridge.teacher_chunk(x, empty, state, valid_frame_mask=valid)
            baseline = bridge(x, empty, state, valid_frame_mask=valid)
            seen.clear()
            for dummy in (prompt, prompt.masked_fill(~valid[:, :1, None, None], torch.nan)):
                targets, new = bridge.teacher_chunk(x, dummy, state, valid_frame_mask=valid)
                torch.testing.assert_close(tuple(targets), tuple(ref), atol=0, rtol=0)
                same_state(new, expected)
                assert new.global_frame_step.tolist() == [2] * 4
                assert new.prompt_valid[2:].all().item() == (state is not None)
                result = bridge(x, dummy, state, valid_frame_mask=valid)
                same_state(result.next_state, expected)
                torch.testing.assert_close(result.mask_logits, baseline.mask_logits)
                torch.testing.assert_close(result.occ_logits, baseline.occ_logits)
                torch.testing.assert_close(result.loss, baseline.loss)
                assert result.loss.isfinite() and result.loss > 0
            assert len(seen) == 4
            for live, parts in seen:
                assert live[:2].all() and not live[2:].any() and not parts[2:].any()
        result.loss.backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in student.parameters())


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("row", [[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1], [1, 1, 0, 1]])
def test_padding_gates_anchors_and_freezes_frontier_state(fast, row):
    teacher = tiny("pos_drm_presence")
    x, prompt = sample(b=2)
    valid = torch.tensor([[1, 1, 1, 1], row], dtype=torch.bool)
    basis = torch.eye(16)

    def scripted_observations(module, args, out):
        # Even a zeroed prompt frame can produce plausible descriptors.
        mid = out["objbank_aux"]["mid"]
        mid["live_prompt_proto"] = basis[0].expand(2, 1, -1)
        mid["live_part_protos"] = basis[1:3].expand(2, -1, -1)
        mid["live_prompt_valid"] = torch.ones(2, 1, dtype=torch.bool)
        mid["live_part_valid"] = torch.ones(2, 2, dtype=torch.bool)
        mid["writer_tok"] = basis[0].expand_as(mid["writer_tok"])
        mid["s_pos_map"] = torch.zeros_like(mid["s_pos_map"])
        mid["admit_prob"] = torch.ones_like(mid["admit_prob"])
        out["mask_logits"] = torch.zeros_like(out["mask_logits"])
        out["occ_logits"] = torch.full_like(out["occ_logits"], 10.)
        out["pred_iou"] = torch.ones_like(out["occ_logits"])

    with teacher.register_forward_hook(scripted_observations), g.LiveKDBridge(teacher, tiny(), fast=fast) as bridge:
        targets, cold = bridge.teacher_chunk(x, prompt, valid_frame_mask=valid)
        assert (targets.occ == 10.).all()
        assert cold.global_frame_step.tolist() == [3, sum(row[1:])]
        assert torch.equal(cold.prompt_valid[:, 0], valid[:, 0])
        assert torch.equal(cold.part_valid, valid[:, :1].expand_as(cold.part_valid))
        for field in (cold.prompt_proto, cold.immutable_part_protos, cold.slow_part_protos):
            assert not field[~valid[:, 0]].count_nonzero()

        _, incoming = bridge.teacher_chunk(x, prompt, objbank_update_last_n=0)
        incoming.global_frame_step.fill_(7)
        incoming.part_valid[:, 0] = False
        incoming.immutable_part_protos[:, 0] = incoming.slow_part_protos[:, 0] = 0.
        incoming.drm_valid[:, 0] = True
        incoming.drm_protos[:, 0] = basis[3]
        incoming.drm_strength[:, 0] = 1.
        for n in (3, 2):
            _, new = bridge.teacher_chunk(x, prompt, incoming, valid_frame_mask=valid,
                                          objbank_update_last_n=n)
            steps = valid[:, -n:].sum(1)
            assert torch.equal(new.global_frame_step, 7 + steps)
            assert torch.equal(new.part_valid[:, 0], valid[:, 0])
            assert torch.equal(new.recent_valid.sum(1), steps)
            assert torch.equal(new.drm_age[:, 0], steps)
            torch.testing.assert_close(new.drm_strength[:, 0], 0.96 ** steps.float())
            frozen = (steps == 0) & ~valid[:, 0]
            for name, old in vars(incoming).items():
                if isinstance(old, torch.Tensor):
                    assert torch.equal(getattr(new, name)[frozen], old[frozen])
        assert (incoming.global_frame_step == 7).all() and (incoming.drm_strength[:, 0] == 1.).all()


def test_bad_axes_and_frontier_fail_before_forward():
    x, prompt = sample()
    with g.LiveKDBridge(tiny("pos_bank"), tiny()) as bridge:
        for n in (-1, 4, True, 1.0, torch.tensor(2)):
            with pytest.raises(ValueError, match="objbank_update_last_n"):
                bridge(x, prompt, objbank_update_last_n=n)
        for key in ("valid_frame_mask", "supervise_frame_mask", "valid_objects"):
            with pytest.raises(ValueError, match=key):
                bridge(x, prompt, **{key: torch.ones(1, 4, 1)})
        with pytest.raises(ValueError, match="finite"):
            bridge(x, prompt, supervise_frame_mask=torch.full((1, 4), torch.nan))


def test_kd_fullgraph_valid_intersection_and_gradients():
    mask = torch.randn(2, 5, 2, 8, 8, requires_grad=True)
    occ = torch.randn(2, 5, 2, requires_grad=True)
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 1, 1]], dtype=torch.bool)
    sup = torch.tensor([[1, 0, 1, 0, 1], [1, 0, 1, 1, 0]], dtype=torch.bool)
    obj = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    selected = (valid & sup)[..., None] & obj[:, None, :]
    selected[:, 0] = False
    targets = g.Targets(*(torch.randn(*shape).requires_grad_() for shape in
                          (mask.shape, occ.shape, occ.shape, (2, 5, 2, 2, 2))))
    with torch.no_grad():
        for x in targets:
            x[~selected] = torch.nan
    compiled = torch.compile(g.live_kd_loss, backend="aot_eager", fullgraph=True)
    for supervision in (sup, ~valid):
        loss = compiled(mask, occ, targets, valid_frame_mask=valid,
                        supervise_frame_mask=supervision, valid_objects=obj)
        expected = g.g34.live_kd_loss(mask, occ, targets, selected & supervision[..., None], fused=False)
        torch.testing.assert_close(loss, expected)
        actual = torch.autograd.grad(loss, (mask, occ))
        torch.testing.assert_close(actual, torch.autograd.grad(expected, (mask, occ)))
        if supervision is not sup:
            assert loss.item() == 0 and all(not x.count_nonzero() for x in actual)


def test_fullgraph_bridge_rejects_native_writer():
    x, prompt = sample()
    with g.LiveKDBridge(tiny("pos_bank"), tiny(), fast=True, fused_writer=False) as bridge:
        compiled = torch.compile(bridge, fullgraph=True, backend="eager")
        with pytest.raises(RuntimeError, match="fused_writer=True"):
            compiled(x, prompt)


@pytest.mark.parametrize("fast", [False, True])
def test_fullgraph_bridge_with_carry(fast):
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    x, prompt = sample(k=2)
    valid = torch.ones(1, 4, dtype=torch.bool)
    objects = torch.tensor([[True, False]])
    with g.LiveKDBridge(tiny("pos_drm_presence"), tiny(), fast=fast, fused_writer=True) as bridge:
        _, state = bridge.teacher_chunk(x, prompt)

        # Keep these fast variants off Dynamo's shared callable wrapper,
        # whose specialization budget also covers the checkpoint test.
        @torch.compile(fullgraph=True, backend="eager")
        def compiled(frames, masks, carry, **kwargs):
            return bridge(frames, masks, carry, **kwargs)

        padded = torch.tensor([[False, True, True, False]])
        for frames_valid, sup in ((valid, valid.clone()), (padded, ~valid)):
            if frames_valid is padded:
                prompt.fill_(torch.nan)
            kwargs = dict(objbank_update_last_n=2, valid_frame_mask=frames_valid, supervise_frame_mask=sup,
                          valid_objects=objects)
            ref = bridge(x, prompt, state, **kwargs)
            got = compiled(x, prompt, state, **kwargs)
            same_state(got.next_state, ref.next_state)
            torch.testing.assert_close(got.loss, ref.loss)
            got.loss.backward()
            state = got.next_state
        assert state.global_frame_step.tolist() == [6, 3]
        with suppress_carry_staging_guard():
            for forward in (bridge, compiled):
                replay = forward(x, prompt, state, **kwargs)
                same_state(replay.next_state, state)
                assert replay.next_state.prompt_proto.data_ptr() != state.prompt_proto.data_ptr()


@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
def test_first_window_replay_returns_targets_without_creating_bank(mode):
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    x, prompt = sample(k=2)
    with g.LiveKDBridge(tiny(mode), tiny()) as bridge:
        targets, state = bridge.teacher_chunk(x, prompt)
        assert state.global_frame_step.tolist() == [3, 3]
        with suppress_carry_staging_guard():
            replay, cold = bridge.teacher_chunk(x, prompt)
        assert cold is None
        torch.testing.assert_close(tuple(replay), tuple(targets))


def test_fullgraph_checkpoint_replay_keeps_incoming_bank():
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    x, prompt = sample()
    with g.LiveKDBridge(tiny("pos_drm_presence"), tiny()) as bridge:
        _, state = bridge.teacher_chunk(x, prompt)
        compiled = torch.compile(bridge, fullgraph=True, backend="eager")
        seen = []

        def forward(frames):
            result = compiled(frames, prompt, state, objbank_update_last_n=2)
            seen.append(result.next_state)
            return result.loss

        # Keep grad mode identical on both passes and observe the replay output.
        with set_checkpoint_early_stop(False):
            loss = checkpoint(forward, x.requires_grad_(), use_reentrant=False)
        loss.backward()
        assert x.grad is not None and x.grad.isfinite().all()
        assert state.global_frame_step.item() == 3
        assert [s.global_frame_step.item() for s in seen] == [5, 3]
        same_state(seen[1], state)
        assert seen[1].prompt_proto.data_ptr() != state.prompt_proto.data_ptr()
        forward(x)
        assert seen[-1].global_frame_step.item() == 5


def observations(t=5):
    eye = torch.eye(16)
    mid = dict(live_prompt_proto=eye[0].view(1, 1, -1), live_prompt_valid=torch.ones(1, 1, dtype=torch.bool),
               live_part_protos=eye[1:3].unsqueeze(0), live_part_valid=torch.ones(1, 2, dtype=torch.bool),
               writer_tok=eye[0].expand(1, t, 2, 2, -1), admit_prob=torch.ones(1, t),
               s_pos_map=torch.zeros(1, t, 2, 2))
    return dict(mask_logits=torch.zeros(1, t, 1, 4, 4), occ_logits=torch.full((1, t, 1), 10.),
                objbank_aux={"mid": mid})


@pytest.mark.parametrize("row", [[1, 1, 1], [0, 1, 1]])
def test_explicit_prompt_validity_has_no_writer_scalar_reads(row):
    cfg = tiny("pos_drm_presence", 3).config
    raw = observations(t=3)
    valid = torch.tensor(row, dtype=torch.bool).reshape(1, 3, 1)
    ref = g._write_bank(cfg, raw, None, 2, fused=False, valid=valid)
    with g._BankReadbacks() as reads:
        state = g._write_bank(cfg, raw, None, 2, fused=True, valid=valid)
    assert reads.count == 0
    assert state.global_frame_step.item() == 2 and state.prompt_valid.item() == bool(row[0])
    same_state(state, ref)


def test_dense_frontier_uses_one_writer_call(monkeypatch):
    cfg = tiny("pos_drm_presence").config
    raw = observations()
    writer = g.g36._update_object_bank_post_chunk
    counts = []

    def record(**kwargs):
        counts.append(kwargs["objbank_update_last_n"])
        return writer(**kwargs)

    monkeypatch.setattr(g.g36, "_update_object_bank_post_chunk", record)
    expected = g._write_bank(cfg, raw, None, 3, fused=True)
    valid = torch.ones_like(raw["occ_logits"], dtype=torch.bool)
    same_state(g._write_bank(cfg, raw, None, 3, fused=True, valid=valid), expected)
    assert counts == [3, 3]


@pytest.mark.parametrize("fused", [False, True])
def test_59_recovery_64_raw_logits_87_restore(fused):
    cfg = tiny("pos_drm_presence").config
    raw = observations()
    mid = raw["objbank_aux"]["mid"]
    mid["live_part_valid"][0, 1] = False
    cold = g._write_bank(cfg, raw, None, 0, fused=fused)
    for prefix in ("drm", "prov_neg"):
        getattr(cold, prefix + "_valid")[0, :4] = True
        protos = getattr(cold, prefix + "_protos")
        protos[0, :3] = torch.eye(16)[:3]
        protos[0, 1, 1] = 0.801
        protos[0, 1, 3] = (1 - 0.801**2)**0.5
        protos[0, 3, :2] = torch.tensor([0.8, 0.6])
    for field in (cold.drm_strength, cold.drm_age, cold.prov_neg_count, cold.prov_neg_age, cold.prov_neg_centroid):
        field[:, :4] = 1
    mid["live_part_valid"].fill_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        restored = g.restore_bank(cold)
        seeded = g._write_bank(cfg, raw, restored, 0, fused=fused)
    assert seeded.part_valid.all() and not cold.part_valid.all()
    assert seeded.global_frame_step.item() == 0
    for prefix in ("drm", "prov_neg"):
        assert getattr(cold, prefix + "_valid")[0, :4].all()
        assert getattr(restored, prefix + "_valid")[0, :4].tolist() == [False, False, True, True]
        assert getattr(seeded, prefix + "_valid")[0, :4].tolist() == [False, False, False, True]
        assert not getattr(seeded, prefix + "_protos")[0, :3].count_nonzero()
    assert not seeded.prov_neg_centroid[0, :3].count_nonzero()
    raw["mask_logits"][0, -3, 0, 0, 0] = torch.inf
    raw["mask_logits"][0, -2, 0, 0, 0] = -torch.inf
    result = g._write_bank(cfg, raw, seeded, 3, fused=fused)
    assert result.global_frame_step.item() == 3
    assert result.recent_step[result.recent_valid].tolist() == [3]
    assert result.long_step[result.long_valid].tolist() == [3]


@pytest.mark.parametrize("mode", ["pos_bank", "pos_provisional_drm"])
def test_restore_sanitizes_both_negative_banks(mode):
    cfg = tiny(mode).config
    state = g._write_bank(cfg, observations(), None, 0, fused=True)
    for prefix in ("drm", "prov_neg"):
        getattr(state, prefix + "_valid")[:, :2] = True
        getattr(state, prefix + "_protos")[0, :2] = torch.eye(16)[[0, 3]]
    for field in (state.drm_strength, state.drm_age, state.prov_neg_count,
                  state.prov_neg_age, state.prov_neg_centroid):
        field[:, :2] = 1
    restored = g.restore_bank(state)
    for prefix in ("drm", "prov_neg"):
        assert getattr(state, prefix + "_valid")[0, :2].all()
        assert getattr(restored, prefix + "_valid")[0, :2].tolist() == [False, True]
        assert not getattr(restored, prefix + "_protos")[0, 0].count_nonzero()
    for field in (restored.drm_strength, restored.drm_age, restored.prov_neg_count,
                  restored.prov_neg_age, restored.prov_neg_centroid):
        assert not field[0, 0].count_nonzero() and field[0, 1].all()


def test_custom_op_readbacks():
    @torch.library.custom_op("g39_test::read_scalar", mutates_args=())
    def read_scalar(x: torch.Tensor) -> torch.Tensor:
        return x + x.item()

    with g._BankReadbacks() as counter:
        read_scalar(torch.ones(()))
    assert counter.count == 1


@pytest.mark.parametrize("prompt_valid", [True, False])
def test_audit_profiles_explicit_validity(monkeypatch, prompt_valid):
    teacher = tiny("pos_bank", 16).eval()
    video, prompt = sample(t=24)
    write = g._write_bank

    def read_if_masked(*args, fused, valid=None, **kwargs):
        if fused and valid is not None:
            # Inject a read only in the requested explicit-mask case.
            if torch.equal(valid[:, 0], torch.full_like(valid[:, 0], prompt_valid)):
                valid[:, 0].all().item()
        return write(*args, fused=fused, valid=valid, **kwargs)

    monkeypatch.setattr(g, "_write_bank", read_if_masked)
    case = "all_valid" if prompt_valid else "missing_prompt"
    with pytest.raises(RuntimeError, match=f"1 scalar reads .*{case}"):
        g._audit_writer(teacher, g.sliding_windows(video), prompt)


def test_audit_reports_sub_tolerance_difference(monkeypatch):
    teacher = tiny("pos_bank", 16).eval()
    video, prompt = sample(t=24)
    write = g.g36._update_object_bank_post_chunk
    delta = 2. ** -21

    def perturb(**kwargs):
        state = write(**kwargs)
        if kwargs["incoming_state"] is None:
            state.drm_strength[0, 0] += delta
        return state

    monkeypatch.setattr(g.g36, "_update_object_bank_post_chunk", perturb)
    audit = g._audit_writer(teacher, g.sliding_windows(video), prompt)
    assert audit["native_state_max_abs"] == delta < audit["native_state_atol"]
    assert audit["exact_native_state"] is False


@pytest.mark.parametrize("field", ["prompt_proto", "recent_step", "part_valid", "initialized"])
def test_audit_detects_corrupt_fields_with_g36_installed(monkeypatch, field):
    teacher = tiny("pos_bank", 16).eval()
    video, prompt = sample(t=24)
    installed = g.g36.g36_status()["installed"]
    status = g.g36.install_g36_pr2e_master_stack()
    try:
        writer = g.g36._update_object_bank_post_chunk

        def corrupt(**kwargs):
            state = writer(**kwargs)
            value = getattr(state, field)
            if isinstance(value, bool):
                setattr(state, field, not value)
            elif value.dtype == torch.bool:
                value.logical_not_()
            else:
                value.add_(1)
            return state

        with monkeypatch.context() as patch:
            patch.setattr(g.g36, "_update_object_bank_post_chunk", corrupt)
            with pytest.raises(AssertionError, match=field):
                g._audit_writer(teacher, g.sliding_windows(video), prompt)
        assert g.g36.g36_status() == status
    finally:
        if not installed:
            g.g36.uninstall_g36_pr2e_master_stack()


def test_preinstalled_g36_and_presence_projection():
    teacher = tiny("pos_drm_presence")
    x, prompt = sample()
    projections = []

    def record(module, args, out):
        projections.append((args[0].dtype, out.dtype, torch.is_autocast_enabled("cpu")))

    initial = bank.update_object_bank_post_chunk
    installed = g.g36.g36_status()["installed"]
    status = g.g36.install_g36_pr2e_master_stack()
    try:
        assert status["active"]
        with (teacher.decoder.objbank_dec.tap_proj.register_forward_hook(record),
              g.LiveKDBridge(teacher, tiny()) as bridge, torch.autocast("cpu", dtype=torch.bfloat16)):
            _, state = bridge.teacher_chunk(x, prompt, objbank_update_last_n=2)
        assert state.global_frame_step.item() == 2
        assert projections
        if g.g36._PR2E:  # U-FV3-91
            assert projections == [(torch.float32, torch.float32, False)]
        assert g.g36.g36_status() == status
    finally:
        if not installed:
            g.g36.uninstall_g36_pr2e_master_stack()
    assert bank.update_object_bank_post_chunk is initial


def test_real_128m_reset_window_parity_future_and_bounded_state():
    torch.manual_seed(73)
    student = g.build_student("cpu", size=64, t_len=16).eval()
    assert 125_000_000 < sum(p.numel() for p in student.parameters()) < 132_000_000
    teacher = tiny("pos_drm_presence", 16)
    video, prompt = sample(t=24)
    windows = list(g.sliding_windows(video))
    x, sup, n = windows[1]
    x.requires_grad_()
    with g.LiveKDBridge(teacher, student) as bridge:
        result = bridge(x, prompt, supervise_frame_mask=sup, objbank_update_last_n=n)
        with torch.no_grad():
            for cut in (1, 8, 12, 15):
                changed = x.detach().clone()
                changed[:, cut:].normal_(std=5.)
                other = bridge(changed, prompt, supervise_frame_mask=sup, objbank_update_last_n=n)
                for name in ("mask_logits", "occ_logits"):
                    assert torch.equal(getattr(result, name)[:, :cut], getattr(other, name)[:, :cut])
                assert not torch.equal(result.mask_logits[:, cut:], other.mask_logits[:, cut:])
        prefix = result.mask_logits[:, :12].mean() + result.occ_logits[:, :12].mean()
        grad, = torch.autograd.grad(prefix, x)
        assert grad[:, :12].abs().max() > 0 and not grad[:, 12:].count_nonzero()
    with torch.no_grad(), closing(g.online_student(student, capacity=16)) as online:
        for clip, _, _ in windows:
            batch = student(clip, prompt, return_aux=False)
            outputs = [online.reset(clip[:, 0], prompt)]
            outputs.extend(online.step(frame) for frame in clip[:, 1:].unbind(1))
            for name in ("mask_logits", "occ_logits"):
                streamed = torch.cat([out[name] for out in outputs], dim=1)
                assert (streamed - batch[name]).abs().max().item() < 1e-5
                if clip is x:
                    assert (streamed - getattr(result, name)).abs().max().item() < 1e-5
        # Beyond the reset window only the storage bound is guaranteed.
        online.step(video[:, 20])
        full = online.state_breakdown()
        for i in range(21, 24):
            online.step(video[:, i])
        assert online.state_breakdown() == full and full["fa3d_kv"] > 0


@pytest.mark.parametrize("fast", [False, True])
def test_uneven_ddp_matches_pooled_queries(fast):
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    teacher, student = tiny("pos_bank").eval(), tiny().eval()
    replicas = [(deepcopy(teacher), deepcopy(student)) for _ in range(2)]
    x, prompt = sample(b=2, k=2)
    objects = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 1]], dtype=torch.bool)
    # Include the prompt in supervision to catch accidental counts of slot zero.
    masks = [torch.tensor(rows, dtype=torch.bool) for rows in (
        [[1, 1, 1, 1], [1, 1, 1, 0]],  # 6 vs 1
        [[1, 0, 0, 0], [1, 1, 1, 1]],  # 0 vs 2
        [[1, 0, 0, 0], [1, 0, 1, 0]],  # global zero
    )]
    expected = []
    with g.LiveKDBridge(teacher, student, fast=fast) as bridge:
        # Pool logits before the reference loss so convolution reductions
        # use the same batch geometry as the two independent ranks.
        outputs, targets = [], []
        for row in (slice(0, 1), slice(1, 2)):
            kwargs = dict(valid_objects=objects[row], valid_frame_mask=valid[row])
            outputs.append(bridge(x[row], prompt[row], **kwargs))
            targets.append(bridge.teacher_chunk(x[row], prompt[row], **kwargs)[0])
        mask = torch.cat([out.mask_logits for out in outputs])
        occ = torch.cat([out.occ_logits for out in outputs])
        pooled = g.Targets(*(torch.cat(pair) for pair in zip(*targets, strict=True)))
        for sup in masks:
            student.zero_grad(set_to_none=True)
            selected = (valid & sup)[..., None] & objects[:, None]
            loss = g.g34.live_kd_loss(mask, occ, pooled, selected, fused=fast)
            loss.backward(retain_graph=True)
            expected.append((loss.detach(), [p.grad for p in student.parameters() if p.grad is not None]))

    store = dist.HashStore()
    ddp = torch.nn.parallel.DistributedDataParallel

    def worker(rank):
        try:
            dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
            teacher, student = replicas[rank]
            model = ddp(student, static_graph=True)
            row = slice(rank, rank + 1)
            results = []
            with g.LiveKDBridge(teacher, model, fast=fast) as bridge:
                for sup in masks:
                    model.zero_grad(set_to_none=True)
                    result = bridge(x[row], prompt[row], valid_objects=objects[row],
                                    valid_frame_mask=valid[row], supervise_frame_mask=sup[row])
                    result.loss.backward()
                    results.append((result.loss.detach(), [p.grad for p in student.parameters() if p.grad is not None]))
            return results
        except Exception as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    active = ddp._get_active_ddp_module()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ranks = list(pool.map(worker, range(2)))
    finally:
        ddp._active_ddp_module = active
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
    for (loss, grads), (left, a), (right, b) in zip(expected, *ranks, strict=True):
        torch.testing.assert_close((left + right) / 2, loss)
        assert grads
        for actual in (a, b):
            torch.testing.assert_close(actual, grads, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("fullgraph", [False, True], ids=["eager", "fullgraph"])
def test_real_128m_ddp_static_graph_empty_and_reentry(fullgraph):
    from torch.testing._internal.distributed import multi_threaded_pg  # registers threaded backend

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        teacher = tiny("pos_drm_presence")
        student = g.build_student("cpu", size=64, t_len=4).train()
        ddp = torch.nn.parallel.DistributedDataParallel(student, static_graph=True)
        x, prompt = sample()
        valid = torch.ones(1, 4, dtype=torch.bool)
        state = None
        with g.LiveKDBridge(teacher, ddp, fast=True) as bridge:
            if fullgraph:
                ddp.module.compile(fullgraph=True, backend="eager")
            for i, n in enumerate((3, 1, 1)):
                ddp.zero_grad(set_to_none=True)
                sup = valid.clone()
                sup[:, :-n] = False
                if i == 1:
                    sup.zero_()
                result = bridge(x, prompt, state, valid_frame_mask=valid, supervise_frame_mask=sup,
                                objbank_update_last_n=n)
                result.loss.backward()
                state = result.next_state
                assert state.global_frame_step.item() == 3 + i
                grads = [p.grad for p in student.parameters() if p.grad is not None]
                assert grads and all(torch.isfinite(grad).all() for grad in grads)
                assert all(p.grad is None for p in teacher.parameters())
                if i == 1:
                    assert result.loss.item() == 0.0
                    assert all(not grad.count_nonzero() for grad in grads)
                else:
                    assert result.loss > 0 and any(grad.count_nonzero() for grad in grads)
    finally:
        dist.destroy_process_group()


def test_benchmark_matrix(monkeypatch):
    calls, payload = [], []

    def measure(arm, fast, iterations):
        calls.append((arm, fast, iterations))
        return dict(median_ms=1 if fast else 2, bank_clocks=[15, 19, 23], future_frame_max_abs=0.)

    class Sink:
        def write_text(self, text):
            payload.append(json.loads(text))

    monkeypatch.setattr(g, "_measure", measure)
    monkeypatch.setattr(g, "Path", lambda path: Sink() if path == g.BENCH_JSON else Path(path))
    monkeypatch.setattr(g.g36, "_PR2E", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    report = g.benchmark(iterations=2)
    assert g.BENCH_JSON.name == "g39_pr2e_sliding_window_live_kd_gb300_bench.json"
    assert calls == [(arm, fast, 2) for arm in ("a1b", "a1d") for fast in (False, True)]
    assert payload == [report] and report["version"] == "v4" and report["stale_sections"] == []
    hashes = report["files_sha256"]
    assert report["g39_sha256"] == hashes["module"] == g.g36._sha(g.__file__)
    assert hashes["tests"] == g.g36._sha(__file__)
    assert hashes["bank"] == g.g36._sha(bank.__file__)
    assert hashes["g34"] == g.g36._sha(g.g34.__file__)
    assert hashes["g36"] == report["g36_sha256"]
    assert {"g29", "g31", "g32", "g35", "models", "attention_3d", "graft_harness",
            "phase7", "a1b_spec", "a1d_spec"} <= hashes.keys()
    assert report["g36_sha256"] == g.g36._sha(g.g36.__file__)
    assert report["g36_version"] == "v6" and report["g36_module_version"] == g.g36._VERSION
    assert report["objbank_update_last_n"] == [15, 4, 4]
    for arm in ("a1b", "a1d"):
        assert report["comparisons"][arm]["1024:16"]["speedup"] == 2
