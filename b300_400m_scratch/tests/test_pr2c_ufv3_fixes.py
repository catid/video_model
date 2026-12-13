"""CPU regression contracts for the PR2C object-bank changes."""

import ast
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import io
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from second_opt.optimizers.common import CautiousAdamW
from second_opt.vos import graft_harness as gh, models, object_bank_v1 as ob, train_vos
from test_pr2b_g1_and_streaming_objbank import _exact, _model, _video, g1


@pytest.mark.parametrize("mode", ob.VALID_OBJBANK_MODES[1:])
@torch.inference_mode()
def test_step_zero_identity(mode):
    donor = _model("none")
    arm = models.CorrHyena4DV3(replace(donor.config, objbank_mode=mode)).eval()
    report = gh.additive_load_donor_model(arm, donor.state_dict())
    assert report["missing_graft_count"] > 0
    x, pm = _video()
    args = x[None, :4].float() / 255, pm[None, :1]
    ref = donor(*args)
    got = arm(*args, update_objbank_state=True)
    for key in ("mask_logits", "occ_logits"):
        _exact(got[key], ref[key])


@pytest.mark.parametrize("k", [1, 3])  # k=3 gives L_kv == L_q, despite the different order
@pytest.mark.parametrize("direct", [False, True])
def test_19_causal_topk(k, direct):
    torch.manual_seed(109)
    block = models.VOSHybridBlock(
        16, 32, "A", (4, 2, 2), head_dim=8, use_3d_rope=False, rope_mode="none",
        causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1, asym_kv_topk_k=k,
        hyena_backend="pytorch", use_value_resid=True, asym_kv_v0_resid_mode="exact_gather",
    ).eval()
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)

    def run(v):
        kw = dict(salience_map=v[..., 0], return_kv=True, v0_resid=v.reshape(1, 16, 2, 8), v0_layout="dense")
        if direct:
            mask = block._get_block_causal_mask(4, 4, v.device)
            if k != 3:
                mask = torch.ones(1, 1, 16, 4 + 3 * (1 + k), dtype=torch.bool)
                kw["is_causal"] = True
            y, (keys, _) = block.mixer(v, attn_mask=mask, **kw)
        else:
            y, (keys, _) = block(v, **kw)
        assert keys.size(1) == 4 + 3 * (1 + k)
        return y

    y = run(x)
    for end in (1, 2, 3):
        future = x.detach().clone()
        future[:, end:] = torch.randn_like(future[:, end:]) * 100
        _exact(y[:, :end], run(future)[:, :end])
        grad, = torch.autograd.grad(y[:, :end].square().sum(), x, retain_graph=True)
        assert grad[:, :end].abs().sum() > 0
        assert grad[:, end:].abs().max().item() == 0.0


class _EvalProbe(nn.Module):
    config = SimpleNamespace(objbank_mode="pos_bank", t_len=4)

    def __init__(self):
        super().__init__()
        self.steps = []

    def forward(self, frames, prompt, *, return_aux, objbank_state, update_objbank_state, objbank_update_last_n):
        assert update_objbank_state and not return_aux
        marker = frames[:, 0, 0, 0, 0]
        if objbank_state is None:
            state = ob.make_empty_object_bank_state(len(marker), mode="pos_bank")
            state.prompt_proto[:, 0, 0] = marker
        else:
            state = gh.clone_detached_tree(objbank_state)
            _exact(state.prompt_proto[:, 0, 0], marker)
        self.steps.append((state.global_frame_step.tolist(), objbank_update_last_n))
        clock = state.global_frame_step.float()[:, None, None]
        state.global_frame_step += objbank_update_last_n
        z = frames[:, :, :1] + clock[..., None, None]
        return dict(mask_logits=z, occ_logits=z[..., 0, 0], objbank_next_state=state)


@pytest.mark.parametrize("packed", [True, False])
def test_22_eval_carry_reset_and_views(packed):
    m = _EvalProbe()
    x = torch.arange(3 * 9 * 2.).reshape(3, 9, 1, 1, 2)
    p = x[:, 0]
    for video in (x, x + 100):
        z, o = train_vos._eval_forward_chunked(m, video, p, contextlib.nullcontext, max_batch=2)
        expected = video + video.new_tensor([0, 0, 0, 0, 3, 3, 3, 6, 6])[None, :, None, None, None]
        _exact(z, expected)
        _exact(o, expected[..., 0, 0])
        assert m.steps == [([s] * b, n) for b in (2, 1) for s, n in ((0, 3), (3, 3), (6, 2))]
        m.steps.clear()
        _, _, orig, _, flip = train_vos._eval_model_forward_tta(
            m, video, p, contextlib.nullcontext, tta_hflip=True, batch_2x=packed, return_flip=True,
        )
        _exact(orig, expected)
        _exact(flip, expected)
        m.steps.clear()


def test_22_disabled_no_writer_kwargs():
    class Plain(nn.Module):
        config = SimpleNamespace(objbank_mode="none", t_len=4)

        def forward(self, frames, prompt, *, return_aux):
            assert frames.size(1) == 9 and not return_aux
            return {"mask_logits": frames}
    x = torch.randn(3, 9, 1, 2, 2)
    z, o = train_vos._eval_forward_chunked(Plain(), x, x[:, 0], contextlib.nullcontext, max_batch=2)
    _exact(z, x)
    assert o is None


@pytest.mark.parametrize("patched", [False, True])
@torch.inference_mode()
def test_23_suffix_clock_and_override(patched):
    m = _model("pos_bank")
    if patched:
        g1.patch_walnut_h4k4_g1_fusions(m)
    x, p = _video()
    args = x[None, :4].float() / 255, p[None, :1]
    state = m(*args, update_objbank_state=True)["objbank_next_state"]
    assert state.global_frame_step.item() == 3
    for n, end in ((None, 4), (2, 5)):
        out = m(*args, objbank_state=state, update_objbank_state=True,
                query_only_last_n=1, objbank_update_last_n=n)
        assert out["objbank_next_state"].global_frame_step.item() == end
        assert out["mask_logits"].shape[1] == 1
    assert state.global_frame_step.item() == 3


def _write(vectors, *, state=None, fg=True, occ=None, iou=1., admit=1., anchor=None):
    t, d = len(vectors) + 1, len(vectors[0])
    live = torch.tensor(anchor if anchor is not None else [1.] + [0.] * (d - 1)).float().view(1, 1, d)
    valid = torch.ones(1, 1, dtype=torch.bool)
    mid = dict(live_prompt_proto=live, live_prompt_valid=valid, live_part_protos=live,
               live_part_valid=valid, writer_tok=torch.tensor([vectors[0], *vectors]).float().view(1, t, 1, 1, d),
               admit_prob=torch.full((1, t), admit), s_pos_map=torch.ones(1, t, 1, 1))
    return ob.update_object_bank_post_chunk(
        mode="pos_drm_presence", incoming_state=state, mid_out=mid, dec_out=None,
        mask_logits=torch.full((1, t, 1, 1, 1), 12. if fg else -12.),
        occ_logits=torch.full((1, t, 1), (8. if fg else -8.) if occ is None else occ),
        pred_iou=torch.full((1, t, 1), iou), d_bank=d, num_parts=1,
    )


@pytest.mark.parametrize("reinforce,mutual", [(False, .80155), (True, .87)])
def test_26_normalized_blend_cap(reinforce, mutual):
    a = .795
    b = math.sqrt(1 - a*a)
    y = (mutual - a*a) / b
    first, second = [a, b, 0.], [a, y, math.sqrt(b*b - y*y)]
    seed = _write([first] * (2 if reinforce else 1), fg=False)
    assert seed.drm_valid.any().item() == reinforce
    after = _write([second], fg=False, state=seed)
    _exact(seed.drm_protos, after.drm_protos)
    _exact(seed.drm_valid, after.drm_valid)
    assert (after.drm_protos[..., 0] <= .80).all()
    assert _write([first, first], fg=False).drm_valid.any()


def test_27_autocast_threshold_and_margin():
    v = [[.29981, .95399893]]
    args = torch.tensor([v]), torch.tensor([[[1., 0.]]]), torch.tensor([[True]])
    ref = _write(v)
    assert not ref.recent_valid.any()
    margin = ob.compute_finite_spherical_margin(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _exact(ref, _write(v))
        _exact(margin, ob.compute_finite_spherical_margin(*args))


@pytest.mark.parametrize("bad", ["occ", "iou", "admit", "feature"])
@pytest.mark.parametrize("fg", [True, False])
def test_28_nonfinite_evidence(bad, fg):
    v = [.5, math.sqrt(.75)]
    seed = None if fg else _write([v], fg=False)
    kw = {bad: math.nan} if bad != "feature" else {}
    if bad == "feature":
        v[1] = math.nan
    s = _write([v], fg=fg, state=seed, **kw)
    assert not (s.recent_valid.any() or s.long_valid.any() or s.drm_valid.any())
    assert s.global_frame_step.item() == (1 if fg else 2)


def test_29_zero_anchor_recovery():
    branch = ob.RevisedTBank1MidBranch(8, d_bank=8)
    out = branch(torch.zeros(1, 2, 2, 2, 8), torch.ones(1, 1, 2, 2))
    assert not out["live_prompt_valid"].any() and not out["live_part_valid"].any()
    empty = _write([[1., 0.]], anchor=[0., 0.])
    assert not empty.prompt_valid.any() and not empty.part_valid.any()
    healthy = _write([[1., 0.]], state=empty)
    assert healthy.prompt_valid.all() and healthy.part_valid.all()
    assert healthy.prompt_proto.norm() == 1
    _exact(healthy.prompt_proto, _write([[1., 0.]], state=healthy, anchor=[0., 1.]).prompt_proto)


def test_40_legacy_provisional_positive_is_inert():
    s = _write([[1., 0.]])
    s.prov_pos_protos.fill_(3.)
    after = _write([[1., 0.]], occ=-.5, state=s)
    _exact(s.prov_pos_protos, after.prov_pos_protos)
    _exact(s.prov_pos_valid, after.prov_pos_valid)
    assert after.occ_streak.item() == 1


def test_30_zero_visible_query_backward():
    torch.manual_seed(303)
    x = torch.randn(1, 3, 2, 2, 8)
    x[:, 1, 0, 0] = 0.
    x.requires_grad_()
    gt = torch.zeros(1, 3, 1, 2, 2)
    gt[:, :, :, 0, 0] = 1.
    mid = ob.RevisedTBank1MidBranch(8, d_bank=8)(x, gt[:, 0], p_mid=gt[:, :, 0])
    loss, _ = ob.compute_objbank_writer_aux_loss({"mid": mid}, mask_logits=torch.zeros_like(gt), target_masks=gt)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert 0 < x.grad.norm() < 1e4
    assert x.grad[:, 1, 0, 0].abs().max() == 0


def _aux(gt, adm, pres, **kwargs):
    return ob.compute_objbank_writer_aux_loss(
        {"mid": {"admit_logit": adm}, "dec": {"aux_presence_logit": pres}},
        mask_logits=torch.zeros_like(gt), target_masks=gt, **kwargs,
    )


@pytest.mark.parametrize("guard", [True, False])
def test_31_partial_void_absence_guard(guard):
    gt = torch.zeros(1, 1, 1, 1, 2)
    ignore = torch.tensor([False, True]).view_as(gt)
    z = torch.ones(1, requires_grad=True)
    loss, metrics = _aux(gt, z, z, ignore_pixel_mask=ignore, occ_void_absent_guard=guard)
    loss.backward()
    assert (metrics["loss_presence"] == 0).item() == guard
    assert (metrics["loss_admission"] == 0).item() == guard
    assert (z.grad == 0).item() == guard


@pytest.mark.parametrize("distractor", [False, True])
def test_32_partial_pixel_area_mass(distractor):
    # First cell is half labeled foreground and half void. Second is half
    # foreground and half background. Only the second can supply a negative.
    gt = torch.tensor([1., 1., 1., 0.]).view(1, 1, 1, 1, 4)
    ignore = torch.tensor([False, True, False, False]).view_as(gt)
    src = dict(writer_tok=torch.eye(2).view(1, 1, 1, 2, 2),
               live_prompt_proto=torch.tensor([[[0., 1.]]]), live_prompt_valid=torch.tensor([[True]]))
    _, metrics = ob.compute_objbank_writer_aux_loss(
        {"mid": src}, mask_logits=gt, target_masks=gt, ignore_pixel_mask=ignore,
        distractor_mask=torch.zeros_like(gt) if distractor else None,
    )
    assert metrics["loss_contrastive"].item() == pytest.approx(1 - math.sqrt(.5))
    assert metrics["loss_margin"].item() == pytest.approx(1.35 - math.sqrt(.5))


@pytest.mark.parametrize("zero_weight", [False, True])
def test_41_mask_before_nonlinearities(zero_weight):
    gt = torch.zeros(2, 3, 2, 1, 2)
    z = torch.full((4, 3), math.nan)
    z[0, 0] = .2
    adm, pres = z.clone().requires_grad_(), z.clone().requires_grad_()
    kwargs = {"sample_weights": torch.tensor([1., 0.])} if zero_weight else {}
    loss, _ = _aux(gt, adm, pres, supervise_frame_mask=torch.tensor([[1, 0, 1], [1, 1, 1]]),
                   valid_frame_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
                   valid_objects=torch.tensor([[1, 0], [zero_weight, zero_weight]]), **kwargs)
    loss.backward()
    assert torch.isfinite(loss)
    for grad in (adm.grad, pres.grad):
        assert torch.isfinite(grad).all() and grad[0, 0] != 0
        assert torch.count_nonzero(grad) == 1


def _weighted_loss(rows, sync):
    z = torch.tensor(.4, requires_grad=True)
    gt = torch.arange(24).reshape(3, 2, 2, 1, 2).remainder(3).eq(1).float()[rows]
    weights = torch.tensor([.25, 2., 3.])[rows]
    valid = torch.tensor([[1, 0], [1, 1], [1, 1]])[rows]
    logits = torch.arange(12.).reshape(3, 2, 2)[rows] * .2 + z
    loss, metrics = _aux(gt, logits, -logits, valid_frame_mask=valid, sample_weights=weights,
                         sync_ddp_denoms=sync)
    loss.backward()
    return torch.stack([loss.detach(), *metrics.values()]), z.grad


def _ddp_worker(rank, store):
    from torch.testing._internal.distributed import multi_threaded_pg as pg
    try:
        dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
        ref, ref_grad = _weighted_loss(slice(None), False)
        values, grad = _weighted_loss(slice(0, 1) if rank == 0 else slice(1, 3), True)
        dist.all_reduce(grad)
        torch.testing.assert_close(values, ref)
        torch.testing.assert_close(grad / 2, ref_grad)
    except Exception as exc:
        pg.ProcessLocalGroup.exception_handle(exc)
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_33_skewed_ddp_matches_global_mean():
    # Real c10d all_reduce, with two ranks in-process so no network is needed.
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    store = dist.HashStore()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_ddp_worker, rank, store) for rank in range(2)]
            for future in futures:
                future.result()
    finally:
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)


def test_33_weighted_mean_manual():
    gt = torch.zeros(2, 1, 1, 1, 1)
    z = torch.tensor([0., 2.])
    _, metrics = _aux(gt, z, z, sample_weights=torch.tensor([1., 3.]))
    expected = (math.log(2.) + 3 * math.log1p(math.exp(2.))) / 4.
    assert metrics["loss_presence"].item() == pytest.approx(expected)


def test_34_same_arm_and_partial_graft_preflight():
    model = nn.Sequential(nn.Linear(3, 4), gh.tag_graft_module(nn.Linear(4, 2)))
    saved = copy.deepcopy(model.state_dict())
    saved["1.weight"].fill_(2.)
    result = gh.additive_load_donor_model(model, saved)
    with pytest.raises(ValueError, match="optimizer"):
        gh.additive_load_donor_model(model, saved, expect_same_arm=False)
    assert result["same_arm_resume"] and result["missing_graft_count"] == 0
    _exact(model.state_dict(), saved)
    for bad in ("0.bias", "1.weight", "1.bias"):
        partial = copy.deepcopy(saved)
        del partial[bad]
        partial["0.weight"].fill_(123.)
        with pytest.raises(ValueError, match="mismatch"):
            gh.additive_load_donor_model(model, partial)
        _exact(model.state_dict(), saved)
    with pytest.raises(ValueError, match="shape"):
        gh.additive_load_donor_model(model, {**saved, "1.weight": torch.zeros(1)})


class _Recording:
    t_len = 4
    source_dataset = SimpleNamespace(height=2, width=8, packed_w=1)
    entries = [SimpleNamespace(record_id=7, dataset_name="d", recording_key="r", video="v",
                               track_id=1, length=15, prompt_idx=0, frame_timestamps=np.arange(15))]

    def get_long_window_sampler(self, **kwargs):
        return self

    def read_entry_window_into(self, entry, idx, rgb, masks, valid, present, ignore, distractor_out):
        rgb[:] = idx[:, None, None, None]
        masks[:] = 255
        valid[:] = present[:] = 1
        return False, False, 1., 0


def test_35_sequential_fork_roundtrip():
    def new():
        return gh.SequentialTrainingChunks(_Recording(), rank=0, seed=77, mode="pos_bank", fraction=.5, chunks=3)

    stream = new()
    assert not stream.begin_step(1)
    stream.finish_step(False)
    assert stream.begin_step(2)
    for micro in (0, 1):
        batch, kw = stream.draw(micro, 2, torch.device("cpu"))
        assert kw["objbank_state"] is None
        bank = ob.make_empty_object_bank_state(2, mode="pos_bank")
        bank.global_frame_step[:] = torch.tensor([3, 6]) + micro
        stream.stage(micro, batch.prompt_mask, {"objbank_next_state": bank})
    with pytest.raises(RuntimeError):
        stream.state_dict()
    stream.finish_step(False)
    buf = io.BytesIO()
    torch.save(stream.state_dict(), buf)
    buf.seek(0)
    restored = new()
    state = torch.load(buf, weights_only=True, map_location="cpu")
    restored.load_state_dict(state)
    for obj in (stream, restored):
        assert obj.cursor == 2 and not obj.begin_step(3)
        obj.finish_step(False)
        assert obj.begin_step(4)
    for micro in (0, 1):
        b, kwargs = stream.draw(micro, 2, torch.device("cpu"))
        b2, kwargs2 = restored.draw(micro, 2, torch.device("cpu"))
        _exact(b.frames, b2.frames)
        _exact(b.prompt_mask, b2.prompt_mask)
        _exact(kwargs["objbank_state"], kwargs2["objbank_state"])
        assert kwargs2["objbank_state"].global_frame_step.tolist() == [3 + micro, 6 + micro]
    restored.finish_step(True)
    assert restored.begin_step(5)
    retry, _ = restored.draw(1, 2, torch.device("cpu"))
    _exact(retry.frames, b2.frames)
    state["carry"]["entries"].pop()
    with pytest.raises(ValueError, match="predecessor"):
        new().load_state_dict(state)


@pytest.mark.parametrize("opt_cls", [torch.optim.Adam, torch.optim.AdamW, CautiousAdamW, gh.GraftAdamW])
@pytest.mark.parametrize("moment", ["exp_avg", "exp_avg_sq"])
def test_36_optimizer_preflight(opt_cls, moment):
    model = nn.Linear(3, 2)
    opt = opt_cls(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    manifest = gh.build_optimizer_identity_manifest(opt, model)

    def check(saved):
        gh.validate_donor_optimizer_state_dict(
            opt, {"root": saved}, current_manifest=manifest, donor_manifest=manifest,
        )

    check(opt.state_dict())
    for bad in (None, math.nan, math.inf):
        sd = copy.deepcopy(opt.state_dict())
        if bad is None:
            del sd["state"][0][moment]
        else:
            sd["state"][0][moment].fill_(bad)
        with pytest.raises(ValueError, match=moment):
            check(sd)


def test_38_39_autocast_projections_fp32_reductions():
    mid = ob.RevisedTBank1MidBranch(2048, d_bank=16)
    head = ob.DecoupledPresenceHead(2048, hidden_dim=16)
    dec = ob.DecoderCompIC2Branch(8, 12)
    observed = {}
    projections = [mid.encoder_proj, mid.writer_proj, mid.read_q_proj, mid.read_k_proj,
                   mid.read_v_proj, mid.w_out, dec.s4_proj, dec.s8_proj, dec.writer_s4_proj]

    def capture(module, args, out):
        observed[module] = (args[0].dtype, out.dtype)

    # DecoupledPresenceHead.tap_proj stays FP32 inside autocast(enabled=False) to prevent
    # AOTAutograd backward_pass_autocast="same_as_forward" NaNs under torch.compile(decoder)
    # + walnut_fast_stack_v1 (U-FV3-91).
    head.tap_proj.register_forward_hook(capture)
    for module in projections:
        module.register_forward_hook(capture)
    x = torch.randn(1, 2, 2, 2, 2048, dtype=torch.bfloat16)
    pm = torch.ones(1, 1, 8, 8)
    inputs = dict(taps=[x], f8=torch.randn(2, 12, 1, 1, dtype=x.dtype),
                  f4=torch.randn(2, 8, 2, 2, dtype=x.dtype), prompt_mask=pm,
                  logits_full=torch.randn(2, 1, 8, 8), occ_logits=torch.randn(1, 2, 1),
                  B=1, K=1, T=2, out_hw=(8, 8))
    with torch.autocast("cpu", dtype=x.dtype):
        features = mid(x, pm)
        pres = head(**inputs, objbank_mid_out=features)
        comp = dec(**inputs)
    assert all(observed[m][1] == x.dtype for m in projections)
    assert observed[head.tap_proj][1] == torch.float32
    assert observed[mid.encoder_proj][0] == x.dtype and observed[head.tap_proj][0] == torch.float32
    assert features["delta_x_bk"].abs().max() == 0
    for out in (features, comp):
        for key in ("s_pos_map", "reid_margin_map", "writer_tok", "writer_fg_frame"):
            assert out[key].dtype == torch.float32
    _exact(pres["occ_logits"], inputs["occ_logits"])
    _exact(comp["logits_full"], inputs["logits_full"])


def test_48_trainer_releases_out_after_backward():
    tree = ast.parse(Path(train_vos.__file__).read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_vos")
    sites = []
    for node in ast.walk(fn):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for i, stmt in enumerate(body):
                if isinstance(stmt, ast.Expr) and ast.unparse(stmt) == "scaled_loss.backward()":
                    sites.append(body[i + 1])
    assert len(sites) == 1 and isinstance(sites[0], ast.Delete)
    assert "out" in [ast.unparse(name) for name in sites[0].targets]


@pytest.mark.parametrize("invalid", [None, "scale", "grad", "loss"])
def test_50_one_host_skip_decision(monkeypatch, invalid):
    m = nn.Linear(2, 1)
    opt = gh.GraftAdamW(m.parameters())
    m(torch.ones(1, 2)).sum().backward()
    if invalid == "grad":
        m.weight.grad.fill_(math.nan)
    scale = torch.tensor(0. if invalid == "scale" else .75)
    loss = torch.tensor(math.inf if invalid == "loss" else 1.)
    reads = []
    original = torch.Tensor.item

    def item(x):
        if x.dtype in (torch.int32, torch.bool):
            reads.append(x.dtype)
        return original(x)

    monkeypatch.setattr(torch.Tensor, "item", item)
    skipped = gh.skip_training_step(opt, m, loss, torch.tensor(1.), scale, None, True, distributed=False)
    assert skipped == (invalid is not None)
    if skipped:
        opt.record_skip()
    else:
        assert not opt.should_skip()  # HybridOptimizer preflight
        opt.step()
        assert opt.completed_steps == 1
    assert reads == [torch.int32]
    m.weight.grad.fill_(math.inf)
    assert opt.should_skip()  # The decision must expire after a single step.



@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
@torch.inference_mode()
def test_22_real_validation_bank_forward(mode):
    m = _model(mode)
    x, pm = _video()
    args = x[None, :8].float() / 255, pm[None, :1]
    clocks = []

    def record(module, inputs, kwargs, out):
        clocks.append(out["objbank_next_state"].global_frame_step.item())

    m.register_forward_hook(record, with_kwargs=True)
    masks, occ = train_vos._eval_forward_chunked(m, *args, contextlib.nullcontext)
    assert clocks == [5, 7]
    assert masks.shape[:2] == occ.shape[:2] == (1, 8)
    assert torch.isfinite(masks).all() and torch.isfinite(occ).all()


def test_49_admission_one_full_resolution_float_buffer():
    from torch.utils._python_dispatch import TorchDispatchMode

    logits = torch.randn(1, 2, 2, 64, 64)
    original = logits.clone()
    gt = torch.rand_like(logits) > .5
    ptrs = set()

    class TrackStorage(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor) and result.dtype == torch.float32 and result.numel() == logits.numel():
                ptrs.add(result.untyped_storage().data_ptr())
            return result

    with TrackStorage():
        ob.compute_objbank_writer_aux_loss(
            {"mid": {"admit_logit": torch.zeros(2, 2)}}, mask_logits=logits,
            target_masks=gt, ignore_pixel_mask=torch.zeros_like(gt),
        )
    _exact(original, logits)
    assert len(ptrs - {logits.untyped_storage().data_ptr()}) == 1


def test_19_prefix_odd_pooling_and_dense_noncausal_masks():
    from second_opt.vos.attention_3d import FlashAttention3D

    attn = FlashAttention3D(16, head_dim=8, use_3d_rope=False, asym_kv_pool=True,
                            asym_kv_min_hw=1, asym_kv_topk_k=2, backend="pytorch")
    x = torch.randn(1, 29, 16)
    kw = dict(grid_thw=(3, 3, 3), n_prefix_tokens=2, salience_map=torch.randn(1, 3, 3, 3))
    q_frames = torch.tensor([0] * 11 + [1] * 9 + [2] * 9)
    key_frames = torch.tensor([0] * 11 + [1] * 4 + [2] * 4 + [1, 1, 2, 2])
    mask = q_frames[:, None] >= key_frames
    _exact(attn.asym_topk_causal_mask((3, 3, 3), 2, x.device), mask[None, None])
    ref = attn(x, **kw)
    _exact(attn(x, attn_mask=torch.ones_like(mask), **kw), ref)
    causal = attn(x, is_causal=True, **kw)
    _exact(attn(x, attn_mask=torch.zeros_like(mask, dtype=x.dtype).masked_fill(~mask, -torch.inf), **kw), causal)
    x[:, 20:] += 12.
    _exact(causal[:, :20], attn(x, is_causal=True, **kw)[:, :20])
