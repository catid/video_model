"""CPU regression tests for transactional carry, disjoint supervision and deferred skips."""

import argparse
from collections import Counter
from dataclasses import replace
import io
import json
from types import CellType, CodeType, FunctionType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from second_opt.vos import graft_harness as gh, models, object_bank_v1 as ob, train_vos
from second_opt.vos.data import SharedManifestDomainCapPool
from second_opt.vos.metrics import VOSLoss
from test_pr2b_g1_and_streaming_objbank import _exact, _model
from test_pr2d_ufv3_53_65_fixes import _block, _check_future


CPU = torch.device("cpu")
A1D = "pos_drm_presence"


def _flush_fixture(pending, distributed=False):
    # Bind the actual nested trainer function to CPU counters without starting training.
    code = next(c for c in train_vos.train_vos.__code__.co_consts
                if isinstance(c, CodeType) and c.co_name == "_flush_pending")
    logs, timings = [], []
    env = dict(
        pending=pending, ctx=SimpleNamespace(is_distributed=distributed, is_main=False, device=CPU),
        args=SimpleNamespace(grad_clip=1.), use_cuda=False, zclip=None, warmup_timing=0,
        running_loss_ema=2., last_train_loss=2., loss_spike_count=0, skipped_nonfinite_count=0,
        grad_clip_total=0, grad_clip_hits=0, grad_clip_dyn_hits=0, grad_clip_hard_hits=0,
        cum_train_wall_s=0., warmup_wall_s=0., cum_clips_seen=0, cum_frames_seen=0,
        recent_step_ms_by_hw={}, jit_tracker=SimpleNamespace(record_step=lambda *a, **kw: None),
        timing_stats=SimpleNamespace(add=timings.append), _append_jsonl=logs.append,
        clips_per_step=2, clip_h=32, clip_t=16, flops_per_step_per_gpu=1., update_rms_samples=[],
    )
    cells = {key: CellType(env.get(key)) for key in code.co_freevars}
    flush = FunctionType(code, vars(train_vos), closure=tuple(cells.values()))
    return flush, cells, logs, timings


def _pending(step, loss, norm, skipped=False):
    return train_vos._PendingVOSStep(
        step=step, cur_lr=.1, is_profile_allreduce=False, is_log_step=True,
        cpu_data_ms=1., data_evs=[], fwd_evs=[], bwd_evs=[], opt_evs=None, ema_evs=None, step_evs=None,
        cpu_fwd_ms=2., cpu_bwd_ms=3., cpu_opt_ms=0., cpu_ema_ms=0., cpu_step_ms=6., standalone_ar_ms=None,
        loss_tensor=torch.tensor(loss), grad_norm_tensor=torch.tensor(norm), update_rms_tensor=None,
        opt_resolver=dict, skipped_nonfinite=skipped,
    )


@pytest.mark.parametrize("distributed", [False, True])
def test_69_flush_skipped_nonfinite(monkeypatch, distributed):
    reductions = []

    def reduce(tensor, op):
        assert torch.isfinite(tensor).all()
        reductions.append(op)

    monkeypatch.setattr(train_vos.dist, "all_reduce", reduce)
    pending = [_pending(21, float("nan"), float("inf"), True), _pending(22, 3., .5),
               _pending(23, 100., float("nan"), True)]
    flush, cells, logs, timings = _flush_fixture(pending, distributed)
    flush(.018)
    assert not pending
    assert len(reductions) == (2 if distributed else 0)
    assert [r["event"] for r in logs] == ["skipped_nonfinite", "train", "skipped_nonfinite"]
    json.dumps(logs, allow_nan=False)
    assert cells["skipped_nonfinite_count"].cell_contents == 2
    assert cells["running_loss_ema"].cell_contents == pytest.approx(2.05)
    assert cells["last_train_loss"].cell_contents == 3.
    assert cells["loss_spike_count"].cell_contents == 0
    assert cells["grad_clip_total"].cell_contents == 1
    assert cells["completed_steps"].cell_contents == 23
    assert [t["step_total_ms"] for t in timings] == pytest.approx([6.] * 3)


@pytest.mark.parametrize("loss,norm", [(float("inf"), 1.), (1., float("nan"))])
def test_69_unskipped_nonfinite_still_raises(loss, norm):
    flush, *_ = _flush_fixture([_pending(21, float("nan"), 0., True), _pending(22, loss, norm)])
    with pytest.raises(RuntimeError, match="Non-finite"):
        flush(.01)


def test_69_only_skipped_without_grad_norm():
    loss = torch.tensor(float("inf"))
    skip = gh.skip_training_step(None, torch.nn.Linear(1, 1), loss, None, None, None, False, distributed=False)
    step = replace(_pending(1, loss.item(), 0., skip), grad_norm_tensor=None, is_log_step=False)
    flush, cells, logs, timings = _flush_fixture([step])
    flush(.01)
    assert cells["last_train_loss"].cell_contents == cells["running_loss_ema"].cell_contents == 2.
    assert logs[0]["event"] == "skipped_nonfinite" and timings[0]["step_total_ms"] == 10.


class _Recording:
    t_len = 16
    source_dataset = SimpleNamespace(height=32, width=32, packed_w=4)
    dataset_names = ["sav_long"]
    dataset_ids = np.array([0])

    def __init__(self, length=24, prompt=0):
        self.entries = [SimpleNamespace(
            record_id=7, dataset_name="sav_long", recording_key="r", video="v", track_id=1,
            length=length, prompt_idx=prompt, frame_timestamps=100 + 3 * np.arange(length),
        )]
        self.indices = []

    def __len__(self):
        return 1

    def dataset_counts(self):
        return Counter(e.dataset_name for e in self.entries)

    def get_long_window_sampler(self, min_frames, t_out):
        self.request = (min_frames, t_out)
        return self

    def read_entry_window_into(self, entry, idx, rgb, masks, valid, present, ignore, distractor_out):
        self.indices.append(idx.tolist())
        rgb[:] = idx[:, None, None, None]
        rgb[:, 8:24, 8:24] = 255
        masks[:, 8:24, 1:3] = 255
        ignore[:, 0, 0] = 1
        valid[:] = present[:] = 1
        return True, False, 1., 0


def _stream(ds=None, frontier=4, mode="none", **kwargs):
    return gh.SequentialTrainingChunks(ds if ds is not None else _Recording(), rank=0, seed=77,
                                       fraction=1., chunks=3, mode=mode, frontier=frontier, **kwargs)


def _pool(ds, cap):
    return SharedManifestDomainCapPool(ds, total_budget_clips=cap, enforce_caps_only=True,
                                       explicit_global_caps={"sav_long": cap})


def test_67_quota_commit_and_rollback():
    ds = _Recording()
    pool = _pool(ds, 4)
    stream = _stream(ds, quota_pool=pool)
    for step, skip in [(1, True), (2, False)]:
        assert stream.begin_step(step)
        for micro in (0, 1):
            batch, _ = stream.draw(micro, 2, CPU)
            stream.stage(micro, batch.prompt_mask, {})
        # Transactional reservation (U-FV3-100): `_rem_cap` is reserved at draw while
        # `_committed_rem_cap` stays intact until `finish_step(skipped=False)`.
        assert pool._rem_cap == [0] and pool._committed_rem_cap == [4] and pool._drawn == [4]
        stream.finish_step(skipped=skip)
        assert pool._rem_cap == pool._committed_rem_cap == ([4] if skip else [0])
        assert pool._drawn == ([0] if skip else [4])
        assert stream.cursor == int(not skip)


@pytest.mark.parametrize("first", [0, 2])
def test_67_pending_draws_share_capacity(first):
    ds = _Recording()
    pool = _pool(ds, 3)
    stream = _stream(ds, quota_pool=pool)
    stream.begin_step(1)
    if first:
        stream.draw(0, first, CPU)
    with pytest.raises(RuntimeError, match="quota exhausted"):
        stream.draw(1, 4 - first, CPU)
    stream.finish_step(True)
    assert pool._rem_cap == [3] and pool._drawn == [0]
    assert all(s.state_dict()["cursor"] == 0 for s in stream.samplers.values())


def test_67_prefetch_consumption_rechecked_before_commit():
    ds = _Recording()
    pool = _pool(ds, 2)
    stream = _stream(ds, quota_pool=pool)
    stream.begin_step(1)
    stream.draw(0, 2, CPU)
    # Transactional reservation blocks competing prefetch from stealing reserved cap (U-FV3-100).
    assert not pool.try_consume_domain("sav_long")
    # Unstaged microbatch cannot commit or advance cursor.
    with pytest.raises(RuntimeError, match="staged"):
        stream.finish_step(False)
    assert stream.cursor == 0 and pool._committed_rem_cap == [2]
    stream.finish_step(True)
    assert pool._rem_cap == pool._committed_rem_cap == [2] and pool._drawn == [0]
    assert pool.try_consume_domain("sav_long")


@pytest.mark.parametrize("weights,share", [
    ({"sav_long": .75, "davis2017": .25, "missing": 100.}, .75),
    ({"sav_long": -1., "davis2017": 0.}, .5),
    (None, 1 / 6), ({}, 1 / 6),
])
def test_domain_sampling(weights, share):
    records = [gh.VideoObjectRecord('["sav_long", "r"]', 0, 24)]
    records.extend(gh.VideoObjectRecord(str(i), i, 24, "davis2017") for i in range(1, 6))
    sampler = gh.MatchedSequentialChunkSampler(records, frontier=4, dataset_weights=weights)
    counts = Counter()
    for step in range(2000):
        rec, aug, _ = sampler._draw_episode(0, step, True)
        counts[rec.obj_id] += 1
        if not weights:
            gen = torch.Generator().manual_seed((303 * 1_000_003) ^ (step * 104_729))
            assert rec == records[int(torch.randint(0, 6, (1,), generator=gen))]
            assert aug == int(torch.randint(1, 1_000_000, (1,), generator=gen))
    assert counts[0] / 2000 == pytest.approx(share, abs=.04)
    assert all(counts[i] / 2000 == pytest.approx((1 - share) / 5, abs=.025) for i in range(1, 6))


def test_domain_weights_only_use_eligible_pool():
    ds = _Recording()
    ds.entries.append(SimpleNamespace(**{**vars(ds.entries[0]), "record_id": 8, "dataset_name": "davis2017"}))
    weights = train_vos.resolve_dataset_sampling_weights('{"sav_long":0,"davis2017":1}', ds.dataset_counts())
    stream = _stream(ds, dataset_weights=weights)
    assert [r.dataset_name for r in stream.records] == ["sav_long", "davis2017"]
    assert stream._make_sampler(0, 1)._draw_episode(0, 1, True)[0].obj_id == 8
    short = replace(stream.records[1], num_frames=16)
    sampler = gh.MatchedSequentialChunkSampler([stream.records[0], short], frontier=4, dataset_weights=weights)
    assert sampler._draw_episode(0, 1, True)[0].obj_id == 7
    assert sampler._draw_episode(0, 1, False)[0].obj_id == 8


def test_cli_defaults_and_cooldown():
    parser = argparse.ArgumentParser()
    gh.add_graft_arguments(parser)
    defaults = parser.parse_args([])
    assert (defaults.chunk_carry_frontier, defaults.chunk_carry_occ_prob) == (0, 0.)
    args = parser.parse_args(["--chunk-carry-frontier", "4", "--chunk-carry-occ-prob", ".6"])
    assert args.chunk_carry_frontier == 4
    prob = train_vos._compute_t16_occ_aug_prob_for_step
    assert [prob(args.chunk_carry_occ_prob, .2, in_aug_cd=True, remain=r)
            for r in (1., .5, 0.)] == pytest.approx([.6, .4, .2])
    assert prob(.1, .2, in_aug_cd=True, remain=0.) == .1


@pytest.mark.parametrize("frontier", [-1, 16, 17])
def test_invalid_frontier(frontier):
    with pytest.raises(ValueError, match="frontier"):
        _stream(frontier=frontier)
    with pytest.raises(ValueError, match="frontier"):
        gh.MatchedSequentialChunkSampler([gh.VideoObjectRecord("v", 1, 48)], frontier=frontier)


def test_legacy_geometry_disjoint_and_old_checkpoint():
    with pytest.raises(ValueError, match="48"):
        _stream(frontier=0)
    ds = _Recording(48)
    stream = _stream(ds, 0, A1D)
    assert stream._geometry() == (0, 77, A1D, 1., 3, 16)
    assert ds.request == (48, 48)
    for c in range(3):
        stream.begin_step(c + 1)
        batch, kw = stream.draw(0, 1, CPU)
        assert "objbank_update_last_n" not in kw and batch.supervise_frame_mask is None
        assert ds.indices[-1] == [0, *range(c * 16 + 1, c * 16 + 16)]
        stream.stage(0, batch.prompt_mask, {"objbank_next_state": ob.make_empty_object_bank_state(1, mode=A1D)})
        stream.finish_step(False)
        if c == 0:
            state = stream.state_dict()
            record = state["samplers"][0]["state"]["active_episodes"][0]["record"]
            record.pop("dataset_name", None)
            stream = _stream(ds, 0, A1D)
            stream.load_state_dict(state)


@pytest.mark.parametrize("frontier", [1, 4, 15])
def test_spread_with_prompt_offset_and_a0(frontier):
    ds = _Recording(91, prompt=3)
    stream = _stream(ds, frontier)
    length = 16 + 2 * frontier
    assert ds.request == (length, length)
    pts = torch.linspace(3, 90, steps=length).round().long().tolist()
    for c in range(3):
        stream.begin_step(c + 1)
        batch, kw = stream.draw(0, 1, CPU)
        assert kw == {}
        assert ds.indices[-1] == [3] + pts[c * frontier + 1:c * frontier + 16]
        if c:
            assert batch.supervise_frame_mask.sum() == 1 + frontier
        stream.stage(0, batch.prompt_mask, {})
        stream.finish_step(False)


def test_nonuniform_frontier_rejected():
    stream = _stream(mode=A1D)
    stream.begin_step(1)
    sampler = stream.samplers[0] = stream._make_sampler(0, 2)
    sampler.next_batch_assignments()
    sampler._active_episodes.pop(1)
    with pytest.raises(ValueError, match="uniform chunk_idx"):
        stream.draw(0, 2, CPU)
    assert sampler.state_dict()["cursor"] == 1


def _check_occlusion(original, batch):
    changed = original.present_mask & ~batch.present_mask
    assert not changed[:, :12].any()
    assert all(1 <= n <= 3 for n in changed.sum(1).tolist())
    for name in ("frames", "target_masks", "present_mask", "ignore_pixel_mask"):
        _exact(getattr(batch, name)[~changed], getattr(original, name)[~changed])
    for name in ("target_masks", "present_mask", "ignore_pixel_mask"):
        assert not getattr(batch, name)[changed].any()
    region = F.max_pool2d(original.target_masks[changed], 15, 1, 7).bool().expand(-1, 3, -1, -1)
    diff = (original.frames[changed] - batch.frames[changed]).abs()
    assert not diff[~region].any()
    assert all(delta[mask].mean() > .05 for delta, mask in zip(diff, region))
    assert batch.frames.amin() >= -1 and batch.frames.amax() <= 1


@pytest.mark.parametrize("frontier", [0, 4])
def test_occlusion_requires_both_presence_and_pixels(frontier):
    class Sparse(_Recording):
        def read_entry_window_into(self, entry, idx, rgb, masks, valid, present, ignore, distractor_out):
            result = super().read_entry_window_into(entry, idx, rgb, masks, valid, present, ignore, distractor_out)
            masks[1:-2] = 0  # Present flags without foreground.
            present[-2] = 0  # Foreground without a present flag.
            masks[-1] = rgb[-1] = 255  # No available background.
            return result

    stream = _stream(Sparse(48), frontier)
    stream.begin_step(1)
    first, _ = stream.draw(0, 1, CPU, occ_aug_prob=1.)
    assert first.present_mask[0, -1] and first.frames[0, -1].eq(1).all()
    stream.stage(0, first.prompt_mask, {})
    stream.finish_step(False)
    stream.begin_step(2)
    batch, _ = stream.draw(0, 1, CPU, occ_aug_prob=1.)
    assert batch.present_mask[0, :-2].all() and not batch.present_mask[0, -1]
    assert batch.target_masks[0, -2].any() and not batch.target_masks[0, -1].any()
    assert batch.frames[0, -1].abs().max() <= .021
    assert batch.ignore_pixel_mask[0, :-1].flatten(1).any(1).all()
    assert not batch.ignore_pixel_mask[0, -1].any()


def test_occlusion_decisions_independent_per_row_and_microstep():
    stream = _stream()
    stream.begin_step(1)
    for micro in (0, 1):
        batch, _ = stream.draw(micro, 32, CPU)
        stream.stage(micro, batch.prompt_mask, {})
    stream.finish_step(False)
    stream.begin_step(2)
    decisions = []
    for micro in (0, 1):
        batch, _ = stream.draw(micro, 32, CPU, occ_aug_prob=.5)
        erased = ~batch.present_mask.all(1)
        assert erased.any() and not erased.all()
        decisions.append(erased)
    assert not torch.equal(*decisions)


def _controlled_write(out, kw):
    # Replay the real post-chunk writer with one repeatable hard negative on
    # the final frame. Untrained logits need not naturally trigger promotion.
    mid = dict(out["objbank_aux"]["mid"])
    mid["s_pos_map"] = torch.zeros_like(mid["s_pos_map"])
    mid["s_pos_map"][:, -1] = 1.
    mid["writer_tok"] = torch.zeros_like(mid["writer_tok"])
    mid["writer_tok"][:, -1, ..., 0] = 1.
    return ob.update_object_bank_post_chunk(
        mode=A1D, incoming_state=kw["objbank_state"], mid_out=mid, dec_out=None,
        mask_logits=torch.full_like(out["mask_logits"], -12.), occ_logits=torch.full_like(out["occ_logits"], -8.),
        pred_iou=out.get("pred_iou"), d_bank=32, objbank_update_last_n=kw["objbank_update_last_n"],
    )


@pytest.mark.parametrize("occ_prob", [0., 1.])
def test_three_chunk_a1d_training_and_resume(occ_prob):
    model = models.CorrHyena4DV3(replace(_model(A1D).config, t_len=16)).train()
    ds = _Recording()
    stream = _stream(ds, mode=A1D)
    assert stream._geometry() == (0, 77, A1D, 1., 3, 16, 4)
    assert ds.request == (24, 24)
    timestamps = []
    for c, n in enumerate((15, 4, 4)):
        assert stream.begin_step(c + 1)
        rng = torch.get_rng_state()
        batch, kw = stream.draw(0, 2, CPU, occ_aug_prob=occ_prob)
        assert torch.equal(rng, torch.get_rng_state())
        assert ds.indices[-2:] == [[0, *range(c * 4 + 1, c * 4 + 16)]] * 2
        assert kw["objbank_update_last_n"] == n and isinstance(kw["objbank_update_last_n"], int)
        for _, times, chunk in stream.pending[0][1]:
            assert chunk == c and len(times) == n
            assert times == (100 + 3 * np.arange(len(timestamps) + 1, len(timestamps) + 1 + n)).tolist()
        timestamps.extend(times)
        if not c:
            assert batch.supervise_frame_mask is None and batch.present_mask.all()
            assert kw["objbank_state"] is None
        else:
            expected = torch.tensor([[True] + [False] * 11 + [True] * 4] * 2)
            _exact(batch.supervise_frame_mask, expected)
            _exact(train_vos.resize_vos_batch_gpu(batch, 16).supervise_frame_mask, expected)
            _exact(kw["objbank_state"], bank)
            if occ_prob:
                stream.finish_step(True)
                stream.begin_step(c + 1)
                original, _ = stream.draw(0, 2, CPU)
                _check_occlusion(original, batch)
                stream.finish_step(True)
                stream.begin_step(c + 1)
                retry, kw = stream.draw(0, 2, CPU, occ_aug_prob=occ_prob)
                for field in ("frames", "target_masks", "present_mask", "ignore_pixel_mask"):
                    _exact(getattr(retry, field), getattr(batch, field))

        model.zero_grad(set_to_none=True)
        out = model(batch.frames, batch.prompt_mask, **kw)
        bank = out["objbank_next_state"]
        assert bank.global_frame_step.tolist() == [len(timestamps)] * 2
        assert all(torch.isfinite(v).all() for v in vars(bank).values() if torch.is_tensor(v))
        if not occ_prob:
            bank = _controlled_write(out, kw)
            assert bank.prov_neg_valid.any(1).tolist() == [c == 0] * 2
            assert bank.drm_valid.any(1).tolist() == [c > 0] * 2
        stream.stage(0, batch.prompt_mask, {"objbank_next_state": bank})

        valid = batch.valid_frame_mask if not c else batch.valid_frame_mask & batch.supervise_frame_mask
        logits = out["mask_logits"]
        logits.retain_grad()
        loss, _ = VOSLoss()(logits, batch.target_masks, occ_logits=out["occ_logits"],
                            valid_frame_mask=valid, ignore_pixel_mask=batch.ignore_pixel_mask)
        aux, metrics = ob.compute_objbank_writer_aux_loss(
            out["objbank_aux"], mask_logits=logits, target_masks=batch.target_masks,
            valid_frame_mask=batch.valid_frame_mask, supervise_frame_mask=batch.supervise_frame_mask,
            ignore_pixel_mask=batch.ignore_pixel_mask, distractor_mask=batch.distractor_mask,
            sample_weights=batch.sample_weights, occ_void_absent_guard=True,
        )
        assert torch.isfinite(loss) and torch.isfinite(aux) and aux > 0
        assert all(torch.isfinite(v) for v in metrics.values())
        (loss + .1 * aux).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mid_corr_block.objbank_mid.parameters())
        if c:
            assert not logits.grad[:, 1:12].any() and logits.grad[:, 12:].abs().sum() > 0
        stream.finish_step(False)
        buf = io.BytesIO()
        torch.save(stream.state_dict(), buf)
        buf.seek(0)
        state = torch.load(buf, map_location=CPU, weights_only=True)
        with pytest.raises(ValueError, match="configuration mismatch"):
            _stream(ds, 3, A1D).load_state_dict(state)
        stream = _stream(ds, mode=A1D)
        stream.load_state_dict(state)
        assert stream.cursor == c + 1
    assert timestamps == (100 + 3 * np.arange(1, 24)).tolist()
    assert not stream.state_dict()["carry"]["entries"]


@pytest.mark.parametrize("sentinel", [-1e9, torch.finfo(torch.float32).min, -1e4, -torch.inf])
def test_80_finite_causal_sentinels_restrict_packed_keys(sentinel):
    attn = _block(1).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    # The caller interleaves each frame's pooled and salient keys. Physical KV puts pooled keys first.
    q_frame = torch.arange(4).repeat_interleave(4)
    k_frame = torch.tensor([0] * 4 + [1, 1, 2, 2, 3, 3])
    bias = torch.zeros(16, 10).masked_fill(k_frame > q_frame[:, None], sentinel)
    bias[:, 1] = -1.
    kw = dict(salience_map=x[..., 0], attn_mask=bias)
    y = attn(x, is_causal=False, **kw)
    _check_future(y, x)
    _exact(y, attn(x, is_causal=True, **kw))


@pytest.mark.parametrize("topk", [0, 1, 3])
def test_86_external_kv_geometry_survives_one_copy(topk):
    attn = _block(topk or 1).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    mask = torch.ones(1, 1, 1, 4 + 3 * (1 + topk), dtype=torch.bool)
    mask[..., 0] = False
    kw = dict(is_causal=True, attn_mask=mask)
    ref, (k, v) = attn(x, return_kv=True, salience_map=x[..., 0] if topk else None, **kw)
    assert k._topk_geometry == ((4, 2, 2), 0, 2, topk)
    for pair in ((k.clone(), v), (k, v.clone()), (k.clone(), v.clone())):
        y = attn(x, external_kv=pair, **kw)
        _check_future(y, x)
        _exact(y, ref)
    k_untagged = k.as_subclass(torch.Tensor).clone()
    v_untagged = v.as_subclass(torch.Tensor).clone()
    with pytest.raises(ValueError, match="geometry"):
        attn(x, external_kv=(k_untagged, v_untagged), **kw)
    k._topk_geometry = ((4, 2, 2), 0, 2, topk + 1)
    for value in (v, v.clone()):
        with pytest.raises(ValueError, match="geometry"):
            attn(x, external_kv=(k, value), **kw)


def test_86_packed_value_rejected_on_fallback():
    attn = _block(3).mixer
    x = torch.randn(1, 4, 2, 2, 16)
    _, (_, v) = attn(x, salience_map=x[..., 0], return_kv=True)
    for kw in (dict(v0_resid=v), dict(v0_resid=v.clone(), v0_layout="packed_topk")):
        with pytest.raises(ValueError, match="packed_topk"):
            attn(x, is_causal=True, **kw)
        with pytest.raises(ValueError, match="packed_topk"):
            attn(x, is_causal=True, attn_mask=torch.zeros(16, 7), **kw)


@pytest.mark.parametrize("boolean", [False, True])
def test_86_flattened_dense_mask_preserves_token_causality(boolean):
    attn = _block(1).mixer
    attn.asym_kv_pool = False
    x = torch.randn(1, 4, 16, requires_grad=True)
    mask = torch.tensor([[True, False, True, True]])
    if not boolean:
        mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill(~mask, -torch.inf)
    _, kv = attn(x, is_causal=False, return_kv=True)
    for external in (None, kv):
        y = attn(x, is_causal=True, attn_mask=mask, external_kv=external)
        _check_future(y, x)
        grad, = torch.autograd.grad(y[:, -1].sum(), x, retain_graph=True)
        assert not grad[:, 1].any()


def test_87_restore_purges_only_valid_immutable_anchor_collisions():
    stream = _stream(mode=A1D)
    stream.begin_step(1)
    batch, _ = stream.draw(0, 1, CPU)
    bank = ob.make_empty_object_bank_state(1, mode=A1D, d_bank=3, num_parts=2)
    bank.prompt_valid.fill_(True)
    bank.prompt_proto[0, 0, 0] = 1.
    bank.part_valid[0, 0] = True
    bank.immutable_part_protos[0] = torch.eye(3)[1:]
    for protos, valid in ((bank.drm_protos, bank.drm_valid), (bank.prov_neg_protos, bank.prov_neg_valid)):
        protos[0, :3] = torch.eye(3)
        # Just over the cap, but indistinguishable from .80 under BF16 autocast.
        protos[0, 1] = torch.tensor([0., .801, (1 - .801 ** 2) ** .5])
        protos[0, 3] = torch.tensor([.8, .6, 0.])
        valid[0, :4] = True
    for field in (bank.drm_strength, bank.drm_age, bank.prov_neg_count, bank.prov_neg_age, bank.prov_neg_centroid):
        field[:, :4] = 1
    stream.stage(0, batch.prompt_mask, {"objbank_next_state": bank})
    stream.finish_step(False)
    saved = stream.state_dict()
    restored = _stream(mode=A1D)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        restored.load_state_dict(saved)
    restored.begin_step(2)
    _, kw = restored.draw(0, 1, CPU)
    after = kw["objbank_state"]
    for name in ("drm_valid", "drm_protos", "drm_strength", "drm_age", "prov_neg_valid", "prov_neg_protos",
                 "prov_neg_count", "prov_neg_age", "prov_neg_centroid"):
        assert not getattr(after, name)[:, :2].any()
        _exact(getattr(after, name)[:, 2:], getattr(bank, name)[:, 2:])
        _exact(saved["carry"]["entries"][0]["bank_state"][name], getattr(bank, name))


def test_88_plain_resume_checks_graft_mode_before_loading():
    model = _model("pos_bank")
    state = model.state_dict()
    key = next(iter(state))
    state[key] = torch.full_like(state[key], 123)
    before = model.state_dict()[key].clone()
    load = train_vos._load_fork_model_state
    kw = dict(allow_graft=False, has_graft_opt=True)
    for mode in ("pos_provisional_drm", None):
        with pytest.raises(ValueError, match="objbank_mode"):
            load(model, state, saved_objbank_mode=mode, **kw)
        _exact(model.state_dict()[key], before)
    assert load(model, state, saved_objbank_mode=" A1B ", **kw)["same_arm_resume"]
    _exact(model.state_dict()[key], state[key])


def test_88_graft_schedule_must_match_across_ranks(monkeypatch):
    ctx = SimpleNamespace(is_distributed=True, world_size=2)
    dist = train_vos.dist
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    schedule = (179817, .5, 600, 300)
    other = list(schedule)

    def gather(out, sig):
        assert sig[-1] == schedule
        out[:] = [sig, (*sig[:-1], tuple(other))]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    check = train_vos._assert_uniform_fork_optimizer_leaves
    check(ctx, ["graft_opt"], [], graft_schedule=schedule)
    for i in range(len(schedule)):
        other = list(schedule)
        other[i] += 1
        with pytest.raises(RuntimeError, match="graft schedule"):
            check(ctx, ["graft_opt"], [], graft_schedule=schedule)


@pytest.mark.parametrize("opt_cls", [torch.optim.Adam, torch.optim.AdamW, gh.GraftAdamW])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_89_adam_step_range_cast_and_amsgrad(opt_cls, dtype):
    model = torch.nn.Linear(3, 2, bias=False, dtype=dtype)
    opt = opt_cls([dict(params=model.parameters(), amsgrad=True)])
    manifest = gh.build_optimizer_identity_manifest(opt, model)
    saved = opt.state_dict()
    moments = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
    entry = {key: torch.ones_like(model.weight, dtype=torch.float64) for key in moments}
    saved["state"][0] = entry

    def check():
        gh.validate_donor_optimizer_state_dict(
            opt, {"root": saved}, current_manifest=manifest, donor_manifest=manifest,
        )

    for counter in (torch.int32, torch.int64, torch.float32):
        entry["step"] = torch.tensor(1, dtype=counter)
        check()
    for counter in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        entry["step"] = torch.tensor(torch.iinfo(counter).max, dtype=counter)
        with pytest.raises(ValueError, match="step"):
            check()
    entry["step"] = torch.tensor(1.)
    for key in moments:
        entry[key].fill_(1e5 if dtype == torch.float16 else 1e50)
        with pytest.raises(ValueError, match=key):
            check()
        entry[key].fill_(1.)
    del entry["max_exp_avg_sq"]
    for live, stored in ((True, True), (True, False), (False, True)):
        opt.param_groups[0]["amsgrad"] = live
        saved["param_groups"][0]["amsgrad"] = stored
        with pytest.raises(ValueError, match="max_exp_avg_sq"):
            check()
