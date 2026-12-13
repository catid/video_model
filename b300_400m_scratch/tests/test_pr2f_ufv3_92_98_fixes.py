"""CPU regressions for U-FV3-92..98 and the router-scale rank check."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from second_opt.vos import graft_harness as gh, object_bank_v1 as ob, train_vos
from second_opt.vos.data import LongRecordingWindowSampler, SharedManifestDomainCapPool
from second_opt.vos.ema_clip import FusedGPUZClip
from test_pr2b_g1_and_streaming_objbank import _exact
from test_pr2d_ufv3_53_65_fixes import _block, _check_future
from test_pr2e_carry_and_skip import CPU, _Recording, _pool, _stream


def test_92_equal_width_wrong_packed_residual():
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (_, v) = _block(3).mixer(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    other = x.detach().reshape(1, 4, 1, 4, 16)
    consumer = _block(2).mixer
    kw = dict(is_causal=True, salience_map=other[..., 0])
    _, (_, ref) = consumer(other, return_kv=True, **kw)
    assert ref.shape == v.shape == (1, 16, 2, 8)
    with pytest.raises(ValueError, match="geometry"):
        consumer(other, v0_resid=v, **kw)


@pytest.mark.parametrize("field,value", [(1, 1), (2, 3), (3, 2)])
def test_92_packed_residual_checks_each_geometry_field(field, value):
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16)
    kw = dict(is_causal=True, salience_map=x[..., 0])
    _, (_, v) = attn(x, return_kv=True, **kw)
    geometry = list(v._topk_geometry)
    geometry[field] = value
    v._topk_geometry = tuple(geometry)
    with pytest.raises(ValueError, match="geometry"):
        attn(x, v0_resid=v, v0_layout="packed_topk", **kw)


@pytest.mark.parametrize("bias", [-1000., -100., -10., -1.])
def test_92_chronological_mask_vs_additive_bias(bias):
    attn = _block(1).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    q = torch.arange(4).repeat_interleave(4)
    k = torch.tensor([0] * 4 + [1, 1, 2, 2, 3, 3])
    mask = torch.zeros(16, 10).masked_fill(k > q[:, None], bias)
    kw = dict(attn_mask=mask, salience_map=x[..., 0])
    y, kv = attn(x, is_causal=False, return_kv=True, **kw)
    if bias <= -100:
        _check_future(y, x)
        _exact(y, attn(x, is_causal=True, **kw))
    else:
        _exact(y, attn(x, external_kv=kv, attn_mask=mask, is_causal=False))


@pytest.mark.parametrize("mask", [None, torch.ones(16, 16, dtype=torch.bool)])
def test_92_equal_width_both_external_tags_lost(mask):
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, (k, v) = attn(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert k.size(1) == v.size(1) == 16
    # PR-2G preserves layout metadata across `.clone()` safely, while genuinely untagged equal-width KV is rejected.
    _check_future(attn(x, is_causal=True, external_kv=(k.clone(), v.clone()), attn_mask=mask), x)
    _check_future(attn(x, is_causal=True, external_kv=(k.clone(), v), attn_mask=mask), x)
    k_raw = k.as_subclass(torch.Tensor).clone()
    v_raw = v.as_subclass(torch.Tensor).clone()
    with pytest.raises(ValueError, match="geometry"):
        attn(x, is_causal=True, external_kv=(k_raw, v_raw), attn_mask=mask)


def test_92_dense_fallback_can_still_share_kv():
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    ref, (k, v) = attn(x, is_causal=True, return_kv=True)
    for pair in ((k.clone(), v), (k, v.clone())):
        y = attn(x, is_causal=True, external_kv=pair)
        _exact(y, ref)
        _check_future(y, x)


def _advance(stream, step=1, batch_size=1):
    stream.begin_step(step)
    batch, _ = stream.draw(0, batch_size, CPU)
    stream.stage(0, batch.prompt_mask, {})
    stream.finish_step(False)


@pytest.mark.parametrize("ignored", ["target", "frame", "partial", "background", "padding"])
def test_93_void_occlusion_and_writer_gradient(ignored):
    class VoidRecording(_Recording):
        source_dataset = SimpleNamespace(height=32, width=29, packed_w=4)

        def read_entry_window_into(self, entry, idx, rgb, masks, valid, present, ignore, distractor_out):
            result = super().read_entry_window_into(entry, idx, rgb, masks, valid, present, ignore, distractor_out)
            ignore.fill(0)
            if ignored == "target":
                ignore[-4:] = masks[-4:]
            elif ignored == "frame":
                ignore[-4:] = 255
            elif ignored == "partial":
                ignore[-4:, 10, 1] = 1
            elif ignored == "background":
                ignore[-4:, 0, 0] = 1
            else:
                ignore[-4:, :, -1] = 0b11100000
            return result

    stream = _stream(VoidRecording())
    _advance(stream)
    stream.begin_step(2)
    original, _ = stream.draw(0, 1, CPU)
    stream.finish_step(True)
    stream.begin_step(2)
    batch, _ = stream.draw(0, 1, CPU, occ_aug_prob=1., occ_void_absent_guard=True)
    if ignored == "padding":
        assert not batch.ignore_pixel_mask.any() and not batch.present_mask.all()
        return
    for name in ("frames", "target_masks", "ignore_pixel_mask", "present_mask"):
        _exact(getattr(batch, name), getattr(original, name))
    if ignored in ("target", "frame"):
        admit = torch.zeros(1, 16, requires_grad=True)
        loss, _ = ob.compute_objbank_writer_aux_loss(
            {"mid": {"admit_logit": admit}}, mask_logits=torch.zeros_like(batch.target_masks),
            target_masks=batch.target_masks, ignore_pixel_mask=batch.ignore_pixel_mask,
            supervise_frame_mask=batch.supervise_frame_mask, occ_void_absent_guard=True,
        )
        loss.backward()
        assert admit.grad[0, 0] != 0 and not admit.grad[0, -4:].any()
        stream.finish_step(True)
        stream.begin_step(2)
        retry, _ = stream.draw(0, 1, CPU, occ_aug_prob=1.)
        _exact(retry.ignore_pixel_mask, original.ignore_pixel_mask)


class _TwoDomains(_Recording):
    dataset_names = ["sav_long", "other"]
    dataset_ids = np.array([0, 1])

    def __init__(self):
        super().__init__()
        self.entries.append(SimpleNamespace(**{**vars(self.entries[0]), "record_id": 8, "dataset_name": "other"}))

    def __len__(self):
        return 2


def _two_domain_pool(ds):
    return SharedManifestDomainCapPool(ds, total_budget_clips=5, enforce_caps_only=True,
                                       explicit_global_caps={"sav_long": 1, "other": 4})


@pytest.mark.parametrize("weights", [None, {"sav_long": 1., "other": 0.}])
def test_94_live_exhaustion_and_pending_microbatches(weights):
    ds = _TwoDomains()
    pool = _two_domain_pool(ds)
    stream = _stream(ds, quota_pool=pool, dataset_weights=weights)
    assert pool.try_consume_domain("sav_long")
    stream.begin_step(1)
    for micro in (0, 1):
        batch, _ = stream.draw(micro, 2, CPU)
        assert stream.pending[micro][2] == ["other"] * 2
        stream.stage(micro, batch.prompt_mask, {})
    with pytest.raises(RuntimeError, match="Sequential carry domain quota exhausted"):
        stream.draw(2, 1, CPU)
    stream.finish_step(False)
    assert pool._rem_cap == [0, 0]
    stream.begin_step(2)
    with pytest.raises(RuntimeError, match="Sequential carry domain quota exhausted"):
        stream.draw(0, 2, CPU)


def test_94_single_batch_spills_over_and_restarts_uniformly():
    ds = _TwoDomains()
    pool = _two_domain_pool(ds)
    stream = _stream(ds, quota_pool=pool, dataset_weights={"sav_long": 1., "other": 0.})
    _advance(stream, batch_size=2)
    assert pool._rem_cap == [0, 3]
    before = stream.samplers[0].state_dict()
    for skip in (True, False):
        stream.begin_step(2)
        batch, _ = stream.draw(0, 2, CPU)
        assert stream.pending[0][2] == ["other", "other"]
        assert all(chunk == 0 for _, _, chunk in stream.pending[0][1])
        stream.stage(0, batch.prompt_mask, {})
        stream.finish_step(skip)
        if skip:
            assert stream.samplers[0].state_dict() == before
            assert pool._rem_cap == [0, 3]
    state = stream.state_dict()
    assert len(state["carry"]["entries"]) == 2
    _stream(ds, quota_pool=pool).load_state_dict(state)


@pytest.mark.parametrize("size,prefetched", [(1, 1), (2, 1), (2, 2)])
def test_94_post_optimizer_quota_race(size, prefetched):
    # Case 1: Cap == `size`: transactional reservation blocks competing prefetch theft.
    ds = _Recording()
    pool = _pool(ds, size)
    stream = _stream(ds, quota_pool=pool)
    stream.begin_step(1)
    batch, _ = stream.draw(0, size, CPU)
    stream.stage(0, batch.prompt_mask, {})
    for _ in range(prefetched):
        assert not pool.try_consume_domain("sav_long")
    param = torch.nn.Parameter(torch.ones(()))
    param.grad = torch.ones_like(param)
    torch.optim.SGD([param], lr=1.).step()
    stream.finish_step(False)
    assert param.item() == 0 and stream.cursor == 1 and not stream.pending
    assert pool._drawn == [size] and pool._rem_cap == pool._committed_rem_cap == [0]

    # Case 2: Cap == `size + prefetched`: competing prefetch consumes extra cap while carry
    # still commits its full reserved `size` with ZERO undercharge (U-FV3-100).
    pool2 = _pool(ds, size + prefetched)
    stream2 = _stream(ds, quota_pool=pool2)
    stream2.begin_step(1)
    batch2, _ = stream2.draw(0, size, CPU)
    stream2.stage(0, batch2.prompt_mask, {})
    for _ in range(prefetched):
        assert pool2.try_consume_domain("sav_long")
    stream2.finish_step(False)
    assert stream2.cursor == 1 and not stream2.pending
    assert pool2._drawn == [size + prefetched] and pool2._rem_cap == pool2._committed_rem_cap == [0]


@pytest.mark.parametrize("clip_cls", [train_vos.GPUZClip, FusedGPUZClip])
@pytest.mark.parametrize("reason", ["loss", "peer", "finite"])
def test_95_zclip_stats_follow_rank_vote(monkeypatch, clip_cls, reason):
    model = torch.nn.Linear(2, 1, bias=False)
    z = clip_cls(CPU)
    model.weight.grad = torch.ones_like(model.weight)
    z.clip(model.parameters())
    prior = train_vos._zclip_fork_state(z)
    buffers = (z._step_buf, z._mu, z._var)
    snapshot = train_vos._snapshot_zclip_stats(z)
    model.weight.grad.fill_(4.)
    norm = z.clip(model.parameters())
    assert z._step == prior["_step"] + 1 and z._mu != prior["_mu"] and z._var != prior["_var"]
    monkeypatch.setattr(gh.dist, "all_reduce", lambda bad, op: bad.fill_(1))
    loss = torch.tensor(float("nan") if reason == "loss" else 1.)
    skip = gh.skip_training_step(None, model, loss, norm, z.clip_scale, z, False, distributed=reason == "peer")
    assert skip == (reason != "finite")
    if skip:
        train_vos._restore_zclip_stats(snapshot)
        assert all(a is b for a, b in zip(buffers, (z._step_buf, z._mu, z._var)))
        for name, value in prior.items():
            _exact(getattr(z, name), value)
    else:
        assert z._step_buf == prior["_step_buf"] + 1


def test_95_decoupled_snapshot_stays_on_device(monkeypatch):
    z = SimpleNamespace(is_g18_decoupled=True, muon=FusedGPUZClip(CPU), adamw=FusedGPUZClip(CPU))

    def host_read(*args, **kwargs):
        pytest.fail("unexpected scalar read or host copy")

    with monkeypatch.context() as patch:
        for name in ("item", "cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, name, host_read)
        snapshot = train_vos._snapshot_zclip_stats(z)
        for side in (z.muon, z.adamw):
            side._step += 1
            side._step_buf.add_(1)
            side._mu.add_(1.)
            side._var.add_(1.)
        train_vos._restore_zclip_stats(snapshot)
    for side in (z.muon, z.adamw):
        assert side._step == side._step_buf == side._mu == 0 and side._var == .25


@pytest.mark.parametrize("kind", ["invalid", "unknown", "all_ignore", "gap"])
@pytest.mark.parametrize("cut", [9, 27])
def test_96_real_index_contiguous_valid_span(kind, cut):
    # Later full queries exist even after a gap. They cannot extend this prompt's carry.
    index = LongRecordingWindowSampler.__new__(LongRecordingWindowSampler)
    index.min_frames = index.t_out = 24
    index.entries, index.entries_by_domain = [], {}
    ts = np.arange(60)
    valid = np.ones(60, dtype=np.uint8)
    present = valid.copy()
    present[:3] = 0
    ignored = np.zeros_like(valid)
    if kind == "invalid":
        valid[cut] = 0
    elif kind == "all_ignore":
        ignored[cut] = 1
    elif kind == "gap":
        ts[cut:] += 50
    index.all_reapp, index.all_absent = [], []
    index.reapp_by_domain, index.absent_by_dom = {}, {}
    index.absent_by_dom_bucket, index.absent_by_bucket = {}, {}
    index._register_entry(
        dataset_id=0, dataset_name="sav_long", recording_key="r", video="v", track_id="1",
        clip_idx=0, frame_sources=None, frame_timestamps=ts, valid_arr=valid, present_arr=present,
        unknown_void_local=frozenset([cut]) if kind == "unknown" else frozenset(),
        all_ignore_arr=ignored, weight=1.,
    )
    ds = _Recording()
    ds.entries = index.entries
    assert ds.entries[0].valid_query_indices[-1] == 59
    if cut == 9:
        # PR-2G recovers the validated post-cut contiguous run instead of collapsing LVOS 319 -> 35,
        # while strictly forbidding invalid/unknown/all_ignore frames or crossing the gap at `cut`.
        exp_start = 9 if kind == "gap" else 10
        stream = _stream(ds)
        assert stream.records[0].num_frames == 60 - exp_start
        assert stream.entry_prompts[ds.entries[0].record_id] == exp_start
        for step in (1, 2, 3):
            _advance(stream, step)
        drawn = {i for row in ds.indices for i in row}
        assert min(drawn) == exp_start and max(drawn) <= 59
        assert all(i >= exp_start for i in drawn)
        if kind != "gap":
            assert cut not in drawn
        # When no post-cut contiguous run has a visible prompt, carry MUST still reject.
        index.entries.clear()
        index.entries_by_domain.clear()
        present_prefix_only = present.copy()
        present_prefix_only[exp_start:] = 0
        index._register_entry(
            dataset_id=0, dataset_name="sav_long", recording_key="r", video="v", track_id="1",
            clip_idx=0, frame_sources=None, frame_timestamps=ts, valid_arr=valid, present_arr=present_prefix_only,
            unknown_void_local=frozenset([cut]) if kind == "unknown" else frozenset(),
            all_ignore_arr=ignored, weight=1.,
        )
        ds.entries = index.entries
        with pytest.raises(ValueError, match="No eligible recordings"):
            _stream(ds)
        return
    # cut == 27: BOTH runs `(3, 24)` and `(27|28, 33|32)` are independently valid, and
    # no sampled episode may ever cross the boundary at `cut`.
    tail_start = 27 if kind == "gap" else 28
    tail_span = 60 - tail_start
    stream = _stream(ds)
    assert stream.records[0].valid_runs == ((3, 24), (tail_start, tail_span))
    assert stream.records[0].num_frames == tail_span
    for step in (1, 2, 3):
        _advance(stream, step)
    drawn = {i for row in ds.indices for i in row}
    assert drawn == set(range(3, 27)) or (min(drawn) == tail_start and max(drawn) <= 59)
    if kind != "gap":
        assert cut not in drawn
    # Without a visible prompt in the tail, ONLY the prefix run `(3, 24)` is eligible.
    index.entries.clear()
    index.entries_by_domain.clear()
    present_prefix_only = present.copy()
    present_prefix_only[tail_start:] = 0
    index._register_entry(
        dataset_id=0, dataset_name="sav_long", recording_key="r", video="v", track_id="1",
        clip_idx=0, frame_sources=None, frame_timestamps=ts, valid_arr=valid, present_arr=present_prefix_only,
        unknown_void_local=frozenset([cut]) if kind == "unknown" else frozenset(),
        all_ignore_arr=ignored, weight=1.,
    )
    ds2 = _Recording()
    ds2.entries = index.entries
    stream2 = _stream(ds2)
    assert stream2.records[0].valid_runs == ((3, 24),)
    assert stream2.records[0].num_frames == 24
    for step in (1, 2, 3):
        _advance(stream2, step)
    assert {i for row in ds2.indices for i in row} == set(range(3, 27))


def test_96_only_full_query_endpoints_are_eligible():
    ds = _Recording(length=39, prompt=2)
    ds.entries[0].valid_query_indices = np.array([25, 26, 27])
    assert _stream(ds).records[0].num_frames == 26
    ds.entries[0].valid_query_indices = np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="No eligible recordings"):
        _stream(ds)


@pytest.mark.parametrize("continuation", [False, True])
def test_97_second_read_failure_retries_same_episode(monkeypatch, continuation):
    ds = _Recording(length=46)
    pool = _pool(ds, 6)
    stream = _stream(ds, quota_pool=pool)
    if continuation:
        _advance(stream, batch_size=2)
    stream.begin_step(2)
    sampler = stream.samplers.setdefault(0, stream._make_sampler(0, 2))
    before = sampler.state_dict()
    cap = list(pool._rem_cap)
    read = ds.read_entry_window_into
    ds.indices.clear()

    def fail_second(*args, **kwargs):
        result = read(*args, **kwargs)
        if len(ds.indices) == 2:
            raise OSError("read failed")
        return result

    monkeypatch.setattr(ds, "read_entry_window_into", fail_second)
    with pytest.raises(OSError, match="read failed"):
        stream.draw(0, 2, CPU)
    assert sampler.state_dict() == before and not stream.pending
    assert pool._rem_cap == cap and not stream.manager._staged
    batch, _ = stream.draw(0, 2, CPU)
    assert ds.indices[:2] == ds.indices[2:]
    assert all(chunk == int(continuation) for _, _, chunk in stream.pending[0][1])
    stream.stage(0, batch.prompt_mask, {})
    stream.finish_step(False)


def test_88_router_scale_alone_must_agree(monkeypatch):
    args = SimpleNamespace(graft_donor_lr_scale=.15, graft_donor_router_lr_scale=.05,
                           graft_phase1_freeze_steps=600, graft_cooldown_steps=300)
    local = train_vos._graft_schedule_signature(179817, args)
    args.graft_donor_router_lr_scale = .06
    remote = train_vos._graft_schedule_signature(179817, args)
    dist = train_vos.dist
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)

    def gather(out, sig):
        out[:] = [sig, (*sig[:-1], remote)]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="graft schedule"):
        train_vos._assert_uniform_fork_optimizer_leaves(
            SimpleNamespace(is_distributed=True, world_size=2), ["graft_opt"], [], graft_schedule=local,
        )


@pytest.mark.parametrize("opt_cls", [torch.optim.Adam, torch.optim.AdamW, gh.GraftAdamW])
@pytest.mark.parametrize("key", ["exp_avg", "exp_avg_sq", "max_exp_avg_sq"])
def test_98_expanded_adam_moment_rejected_before_load(opt_cls, key):
    model = torch.nn.Linear(3, 2, bias=False)
    opt = opt_cls([dict(params=model.parameters(), amsgrad=True)])
    manifest = gh.build_optimizer_identity_manifest(opt, model)
    saved = opt.state_dict()
    moments = {k: torch.ones_like(model.weight) for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")}
    saved["state"][0] = moments
    moments["step"] = torch.tensor(1.)

    def validate():
        gh.validate_donor_optimizer_state_dict(opt, {"root": saved}, current_manifest=manifest, donor_manifest=manifest)

    moments[key] = torch.ones(3, 2).t()
    validate()
    moments[key] = torch.ones(1, 3).expand_as(model.weight)
    with pytest.raises(ValueError, match=key):
        validate()
    assert not opt.state
