"""CPU FP32 contracts for G1, persistent streaming and the v269 study launcher."""

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from results_vos import eval_vos_streaming as ev
from second_opt.vos import graft_harness, models, object_bank_v1 as ob, train_vos
from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/home/catid/second/data/manifests")
MODES = ob.VALID_OBJBANK_MODES
Adapter = ev.SlidingWindowStreamingAdapter


def _exact(a, b):
    if isinstance(a, ob.ObjectBankState):
        assert vars(a).keys() == vars(b).keys()
        for name, value in vars(a).items():
            _exact(value, getattr(b, name))
    elif isinstance(a, str):
        assert a == b
    else:
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _model(mode, k=1):
    torch.manual_seed(1234)
    m = models.build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=6, img_size=32, hyena_backend="pytorch", grad_checkpoint=False,
        use_multi_obj_idbank=k > 1, multi_obj_k_train=k,
        use_gluon_gdn2=False, use_fp8_sdpa=False, use_occ_head_v2=True,
        use_s4_occ_iou_head=True, vis_pre_head=True, vis_pre_into_mfbank=True,
        mfbank_causal_best=True, mfbank_inward_logit_scale=True,
        scale_norm_dustbin=True, s4_occ_scale_norm=True,
        gmoe_layer_indices=(2, 3), gmoe_score="sigmoid",
        gmoe_norm_topk=True, gmoe_stabilize_v2=True,
        objbank_mode=mode, objbank_dim=32,
    ).eval()
    # Exercise actual reads. The default zero residuals hide dropped inputs.
    with torch.no_grad():
        for branch in (m.mid_corr_block.objbank_mid, m.decoder.objbank_dec):
            for name in ("w_out", "pres_occ_out", "w_mask_out", "w_occ_out"):
                if hasattr(branch, name):
                    getattr(branch, name).weight.normal_(std=0.02)
    return m


def _video():
    frames = torch.randint(256, (20, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(91))
    prompt = torch.zeros(2, 32, 32)
    prompt[0, 3:15, 1:12] = 1
    prompt[1, 16:28, 19:30] = 1
    return frames, prompt


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("update", [False, True])
@torch.inference_mode()
def test_g1_exact(mode, k, update):
    model = _model(mode, k)
    frames, pm = _video()
    x, p = frames[:4].float()[None] / 255, pm[:k][None]
    seed = model(x, p, update_objbank_state=True, objbank_update_last_n=1)
    state = seed.get("objbank_next_state")
    if state is not None:
        # Make the carried read distinguishable from recomputing frame zero.
        state.prompt_proto.neg_()
        state.dec_fg_proto.neg_()
        state.occ_streak.fill_(3)
    kw = dict(objbank_state=state, update_objbank_state=update, objbank_update_last_n=1)
    ref = model(x, p, **kw)
    tap = model._last_mid_tap
    delta = model.mid_corr_block._last_mid_delta_x
    g1.patch_walnut_h4k4_g1_fusions(model)
    assert model.forward.fn is g1._g1_corrgdn2_forward
    assert model.sprint_fusion is None and model.attn_res is None
    got = model(x, p, **kw)
    _exact(tap, model._last_mid_tap)
    _exact(delta, model.mid_corr_block._last_mid_delta_x)
    assert ("objbank_next_state" in got) == (update and mode != "none")
    if "objbank_next_state" in got:
        assert got["objbank_next_state"].global_frame_step.tolist() == [2] * k
    assert ref.keys() == got.keys()
    for key in ref:
        _exact(ref[key], got[key])


@torch.inference_mode()
def test_g1_tuple_and_fallback():
    model = _model("pos_drm_presence")
    model._enable_crossblock_l2 = False
    frames, pm = _video()
    x, p = frames[:4].float()[None] / 255, pm[:1][None]
    kw = dict(update_objbank_state=True, objbank_update_last_n=2)
    ref = model(x, p, **kw)
    kw["objbank_state"] = ref["objbank_next_state"]
    suffix = model(x, p, query_only_last_n=2, return_occ_diag=True, **kw)
    direct = g1._g1_corrgdn2_forward(model, x, p, query_only_last_n=2, return_occ_diag=True, **kw)
    g1.patch_hyena_a_to_h_defer_out(model)
    wrapped = model(x, p, query_only_last_n=2, return_occ_diag=True, **kw)
    for output in (direct, wrapped):
        for key in ("mask_logits", "occ_logits", "mid_occ_logit", "objbank_next_state"):
            _exact(suffix[key], output[key])
        assert output["objbank_next_state"].global_frame_step.item() == 4

    def as_pair(module, args, out):
        return out, out.pop("objbank_mid_out")

    model.mid_corr_block.register_forward_hook(as_pair)
    got = model(x, p, update_objbank_state=True, objbank_update_last_n=2)
    _exact(ref["objbank_aux"], got["objbank_aux"])
    _exact(ref["objbank_next_state"], got["objbank_next_state"])


@pytest.mark.parametrize("mode", MODES[1:])
@torch.inference_mode()
def test_frontier_only_matches_compact_chunk(mode):
    model = _model(mode, 2)
    frames, pm = _video()
    x, p = frames[:6].float()[None] / 255, pm[None]
    initial = model(x[:, :2], p, update_objbank_state=True)["objbank_next_state"]
    cold = ob.concat_object_bank_states([ob.slice_object_bank_state(initial, 0), None])
    out = model(x, p, objbank_state=cold, update_objbank_state=True, objbank_update_last_n=2)
    state = out["objbank_next_state"]
    assert state.global_frame_step.tolist() == [3, 2]
    assert cold.global_frame_step.tolist() == [1, 0]
    anchor = "dec_fg_proto" if mode == "decoder_compic2" else "prompt_proto"
    _exact(getattr(state, anchor)[0], getattr(initial, anchor)[0])
    assert getattr(state, anchor)[1].norm() > 0
    # Compare every slot, decay, EMA, age and clock with physically deleted history.
    idx = [0, 4, 5]
    aux = out["objbank_aux"]["dec" if mode == "decoder_compic2" else "mid"]
    compact = {k: v[:, idx] if k in ("writer_tok", "admit_prob", "s_pos_map", "z_enc") else v
               for k, v in aux.items()}
    ref = ob.update_object_bank_post_chunk(
        mode=mode, incoming_state=cold, mid_out=compact, dec_out=compact,
        mask_logits=out["mask_logits"][:, idx], occ_logits=out["occ_logits"][:, idx],
        pred_iou=out["pred_iou"][:, idx], d_bank=32,
    )
    _exact(state, ref)
    with pytest.raises(ValueError, match="prompt"):
        model(x, p, update_objbank_state=True, objbank_update_last_n=6)


def test_pack_detached_rows():
    assert ob.concat_object_bank_states([]) is None
    assert ob.concat_object_bank_states([None, None]) is None
    assert ob.slice_object_bank_state(None, 0) is None
    a = ob.make_empty_object_bank_state(1)
    b = ob.make_empty_object_bank_state(1)
    a.prompt_proto.fill_(1).requires_grad_()
    b.global_frame_step.fill_(17)
    batch = ob.concat_object_bank_states([b, None, a])
    assert batch.global_frame_step.tolist() == [17, 0, 0]
    _exact(ob.slice_object_bank_state(batch, 1), ob.make_empty_object_bank_state(1))
    row = ob.slice_object_bank_state(batch, 2)
    _exact(row, a)
    assert not row.prompt_proto.requires_grad
    row.prompt_proto.zero_()
    assert batch.prompt_proto[2].eq(1).all() and a.prompt_proto.eq(1).all()
    with pytest.raises(ValueError):
        ob.concat_object_bank_states([a, ob.make_empty_object_bank_state(1, mode="pos_bank")])


def test_v269_specs(tmp_path):
    launcher = runpy.run_path("/home/catid/second/scripts/run_vos_study.py")
    parser = train_vos.build_vos_arg_parser()
    spec_dir = ROOT / "results_vos/specs"
    specs = sorted([*spec_dir.glob("pr2_objbank_*.json"), *spec_dir.glob("pr2_screen_v269_*.json")])
    assert len(specs) == 11
    screens = set()
    count = 0
    for sf in specs:
        _, runs = launcher["load_custom_spec_file"](sf, 0)
        assert len(runs) == (6 if "suite" in sf.stem else 1)
        for run in runs:
            count += 1
            cmd = launcher["build_torchrun_command"](
                run, output_dir=tmp_path, train_manifest=run.train_manifest,
                val_manifest=str(launcher["DEFAULT_VAL_MANIFEST"]),
            )
            args = parser.parse_args(cmd[cmd.index("--run-name"):])
            fork = graft_harness.read_and_validate_fork_manifest(args.resume_from_fork, expected_world_size=8)
            assert args.model_preset == fork.fork_meta["model_preset"]
            assert train_vos._resolve_fork_retarget_total_steps(
                fork.fork_meta, args.fork_retarget_total_steps,
                lr_schedule=args.lr_schedule, wsd_decay_frac=args.wsd_decay_frac,
            )[0] == args.steps
            assert args.fork_reset_ema and args.fork_allow_graft == (args.objbank_mode != "none")
            assert run.model_kwargs.get("objbank_mode", "none") == args.objbank_mode
            assert (args.chunk_carry_frac, args.chunk_carry_len) == (0.5, 3)
            schedule = graft_harness.make_graft_schedule(args, fork.fork_step, args.steps, False)
            assert (schedule is not None) == args.fork_allow_graft
            for path, t in [(args.train_manifest, 8), (args.t16_manifest, 16), (args.long_window_manifest, 16)]:
                assert Path(path) == DATA / f"train_manifest_v17_t{t}_native1024_v269_hd3d.json"
                meta = json.loads(Path(path).read_text())
                assert "v269" in meta["version"] and (meta["T"], meta["H"], meta["W"]) == (t, 1024, 1024)
                assert sum(shard["num_clips"] for shard in meta["shards"]) == meta["num_clips"]
            if not sf.stem.startswith("pr2_screen_"):
                continue
            screens.add(args.objbank_mode)
            assert json.loads(sf.read_text())["budget_seconds"] == 7200.0
            assert fork.fork_step == 179817 and args.steps == args.fork_retarget_total_steps == 183817
            assert args.graft_phase1_freeze_steps == args.graft_cooldown_steps == 600
            assert round(args.wsd_decay_frac * args.steps) == 600
            assert args.seed == 1414 and args.g1_seam_fusions
            assert json.loads(args.dataset_weights)["sav_long"] == 0.45
            loss = json.loads(args.loss_kwargs)
            assert args.vos_occ_focal_gamma_neg == loss["occ_focal_gamma_neg"] == 0.0
            assert args.vos_occ_vfl_floor == loss["occ_vfl_floor"] == 0.65
            assert args.occ_void_absent_guard and loss["occ_void_absent_guard"]
            assert args.temp_consist_occ_weight == 0.0
            if schedule:
                assert [schedule.compute_step_factors(179817 + i)["phase"] for i in (600, 601, 3400, 3401)] == [
                    "phase1_frozen_warmup", "phase2_coadapt", "phase2_coadapt", "phase3_cooldown",
                ]
    assert count == 16
    assert screens == {"none", "pos_bank", "pos_drm_presence", "decoder_compic2"}


class _ObservableWriter(torch.nn.Module):
    """Deterministic cues for guaranteed FIFO admission through the real batched writer."""

    config = SimpleNamespace(objbank_mode="pos_drm_presence")

    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, frames, prompt, *, return_aux, objbank_state, update_objbank_state, objbank_update_last_n):
        b, t, _, h, w = frames.shape
        self.batch_sizes.append(b)
        assert update_objbank_state and 0 < objbank_update_last_n < t
        # Encode object, orientation, scale and frame. Deliberately vary live anchors
        # across windows so an accidental overwrite is observable.
        x = frames[:, :, 0, 0, 0]
        marker = prompt[:, 0, :, :w // 2].sum((1, 2)) / (h * w)
        token = torch.stack([torch.ones_like(x), x * 0.5, marker[:, None].expand_as(x)], dim=-1)
        live = token[:, :1].clone()
        live[:, :, 1] += t / 100
        valid = torch.ones(b, 1, dtype=torch.bool)
        mid = dict(live_prompt_proto=live, live_prompt_valid=valid, live_part_protos=live,
                   live_part_valid=valid, writer_tok=token[:, :, None, None],
                   admit_prob=torch.ones_like(x), s_pos_map=torch.ones(b, t, 1, 1))
        prior = 0 if objbank_state is None else objbank_state.recent_protos[:, -1, 1, None, None, None, None]
        ml = frames[:, :, :1] + prompt[:, None] + prior
        ol = torch.full((b, t, 1), 5.)
        state = ob.update_object_bank_post_chunk(
            mode=self.config.objbank_mode, incoming_state=objbank_state, mid_out=mid, dec_out=None,
            mask_logits=ml, occ_logits=ol, objbank_update_last_n=objbank_update_last_n,
            d_bank=3, num_parts=1,
        )
        return dict(mask_logits=ml, occ_logits=ol, objbank_next_state=state)


def _tracks(model, frames, prompts, **kwargs):
    cfg = ev.SlidingWindowConfig(window_size=6, img_size=32, ms_img_size=48,
                                 dtype="float32", rgb_norm="none", **kwargs)
    tracks = [Adapter(model, cfg) for _ in prompts]
    for ad, pm in zip(tracks, prompts):
        ad.reset(frames[0], pm)
    return tracks


@torch.inference_mode()
def test_four_views_and_variable_batches():
    frames, pm = _video()
    model = _ObservableWriter()
    tracks = _tracks(model, frames, pm, tta="hflip_ms640")
    solo = _tracks(model, frames, pm, tta="hflip_ms640")
    anchors = {}
    for t in range(1, 20):
        ids = [0, 1] if t % 2 else [1, 0]
        if t == 9:
            ids = [1]
        grouped = Adapter.step_chunk_group([(tracks[i], [frames[t]], [t]) for i in ids])
        for i, result in zip(ids, grouped):
            ref = solo[i].step_chunk([frames[t]], [t])
            _exact(result[:2], ref[:2])
            states = tracks[i]._objbank_by_view
            assert set(states) == {"512", "512_hflip", "640", "640_hflip"}
            assert len({s.prompt_proto.data_ptr() for s in states.values()}) == 4
            for view, state in states.items():
                _exact(state, solo[i]._objbank_by_view[view])
                step = t - int(i == 0 and t > 9)
                assert state.global_frame_step.item() == step
                assert state.recent_step[state.recent_valid].tolist() == list(range(max(1, step - 5), step + 1))
                anchors.setdefault((i, view), state.prompt_proto.clone())
                _exact(anchors[i, view], state.prompt_proto)
                _exact(anchors[i, view], state.immutable_part_protos)
    assert 2 in model.batch_sizes
    assert not torch.equal(anchors[0, "512"], anchors[1, "512"])
    assert not torch.equal(anchors[0, "512"], anchors[0, "512_hflip"])
    assert not torch.equal(anchors[0, "512"], anchors[0, "640"])
    tracks[0].reset(frames[0], pm[0])
    assert not tracks[0]._objbank_by_view and tracks[1]._objbank_by_view


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
@torch.inference_mode()
def test_real_strict_stream_and_chunked_clock(mode):
    model = _model(mode)
    frames, pm = _video()

    def run(video):
        pair = _tracks(model, video, pm)
        anchor = {}
        predictions = []
        for t in range(1, 20):
            outputs = Adapter.step_chunk_group([(a, [video[t]], [t]) for a in pair])
            predictions.append([out[:2] for out in outputs])
            for i, a in enumerate(pair):
                s = a._objbank_by_view["512"]
                assert s.global_frame_step.item() == t
                assert len(a._history) == t
                assert outputs[i][2][0]["window_len"] <= 6
                if mode == "decoder_compic2":
                    assert s.dec_fg_valid.item()
                    current = s.dec_fg_proto
                else:
                    assert s.prompt_valid.item()
                    current = torch.cat([s.prompt_proto, s.immutable_part_protos], 1)
                _exact(anchor.setdefault(i, current.clone()), current)
        return predictions

    ref = run(frames)
    perturbed = frames.clone()
    perturbed[11] = 255 - frames[11]
    got = run(perturbed)
    _exact(ref[:10], got[:10])
    assert not torch.equal(ref[10][0][0], got[10][0][0])
    ad = _tracks(model, frames, pm[:1])[0]
    for start in range(1, 20, 4):
        end = min(start + 4, 20)
        ad.step_chunk(frames[start:end], list(range(start, end)))
        assert ad._objbank_by_view["512"].global_frame_step.item() == end - 1
    with pytest.raises(ValueError, match="strictly increasing"):
        ad.step_chunk([frames[19]], [19])


@pytest.mark.parametrize("real_model", [False, True])
@torch.inference_mode()
def test_max_batch_objs_parity(tmp_path, real_model):
    model = _model("pos_bank") if real_model else _ObservableWriter()
    frames, pm = _video()
    paths = []
    for t, rgb in enumerate(frames):
        path = tmp_path / f"{t:03}.png"
        Image.fromarray(rgb.permute(1, 2, 0).numpy()).save(path)
        paths.append(path)
    video = ev.VideoInferenceInput(
        "davis2017", "test", "davis2017:test", tuple(paths), tuple(p.stem for p in paths),
        (32, 32), tuple(range(20)), 6.,
        tuple(ev.ObjectInferencePrompt(i + 1, 0, mask.bool().numpy()) for i, mask in enumerate(pm)), True,
    )
    cfg = ev.SlidingWindowConfig(window_size=6, img_size=32, dtype="float32", rgb_norm="none", tta="hflip")

    def run(cap):
        tracks = []

        def factory():
            tracks.append(Adapter(model, cfg))
            return tracks[-1]

        return ev.infer_video(video, factory, img_size=32, max_batch_objs=cap), tracks

    batch, tracks = run(2)
    single, solo = run(1)
    assert batch.frame_meta == single.frame_meta
    for oid in (1, 2):
        for t in range(1, 20):
            np.testing.assert_array_equal(batch.indep_masks_packed[oid][t], single.indep_masks_packed[oid][t])
            np.testing.assert_array_equal(batch.merged_masks_packed[oid][t], single.merged_masks_packed[oid][t])
        for view, state in tracks[oid - 1]._objbank_by_view.items():
            assert state.global_frame_step.item() == 19
            _exact(state, solo[oid - 1]._objbank_by_view[view])
    if not real_model:
        assert max(model.batch_sizes) == 2


@pytest.mark.parametrize("mode", ["none", "pos_bank"])
@torch.inference_mode()
def test_disabled_matches_stateless_forward(mode):
    parser = ev.build_arg_parser()
    assert parser.parse_args([]).objbank_persistent
    assert not parser.parse_args(["--no-objbank-persistent"]).objbank_persistent
    model = _model(mode)
    frames, pm = _video()
    ad = _tracks(model, frames, pm[:1], objbank_persistent=(mode == "none"))[0]

    def check_kwargs(module, args, kwargs):
        assert not any(k.startswith(("objbank_", "update_objbank")) for k in kwargs)

    model.register_forward_pre_hook(check_kwargs, with_kwargs=True)
    for t in range(1, 20):
        ml, ol, info = ad.step_chunk([frames[t]], [t])
        ids = [0, *info[0]["mem_indices"], t]
        x = frames[ids].float()[None].mul_(1 / 255)
        ref = model(x, pm[:1][None], return_aux=False, query_only_last_n=1)
        _exact(ml, ref["mask_logits"][0, :, 0])
        _exact(ol, ref["occ_logits"][0, :, 0])
        assert not ad._objbank_by_view


@torch.inference_mode()
def test_midpoint_snapshot_has_no_window_keys():
    branch = ob.RevisedTBank1MidBranch(16, d_bank=16, mode="pos_drm_presence").eval()
    state = ob.make_empty_object_bank_state(1, d_bank=16)
    state.prompt_valid.fill_(True)
    state.prompt_proto[..., 0] = 1
    state.recent_valid[:, -1] = True
    state.recent_protos[:, -1, 1] = 1
    branch.w_out.weight.normal_()
    keys = []
    branch.read_k_proj.register_forward_pre_hook(lambda m, args: keys.append(args[0].clone()))
    x = torch.randn(1, 6, 2, 2, 16)
    prompt = torch.ones(1, 1, 32, 32)
    ref = branch(x, prompt, bank_state=state)
    # Replace every historical query, including the live prompt descriptor.
    # The final query and the bank snapshot are identical.
    x[:, :-1].neg_()
    changed = branch(x, prompt, bank_state=state)
    _exact(keys[0], keys[1])
    assert keys[0].size(1) == 1 + 4 + 6 + 8 + 6 + 8
    _exact(ref["active_prompt_proto"], state.prompt_proto)
    _exact(ref["delta_x_bk"][:, -1], changed["delta_x_bk"][:, -1])


@torch.inference_mode()
def test_1000_frame_fifo_and_retry():
    frames, pm = _video()
    model = _ObservableWriter()
    cfg = ev.SlidingWindowConfig(window_size=16, img_size=32, dtype="float32",
                                 rgb_norm="none", mem_policy="recent_fifo")
    ad = Adapter(model, cfg)
    ad.reset(frames[0], pm[0])
    ad.step_chunk([frames[1]], [1])
    initial = ad._objbank_by_view["512"]

    def fail(module, args, output):
        output["mask_logits"].fill_(float("nan"))

    hook = model.register_forward_hook(fail)
    with pytest.raises(FloatingPointError):
        ad.step_chunk([frames[2]], [2])
    hook.remove()
    assert ad._objbank_by_view["512"] is initial and len(ad._history) == 1
    for start in range(2, 1000, 4):
        ids = list(range(start, min(1000, start + 4)))
        ad.step_chunk([frames[i % 20] for i in ids], ids)
        state = ad._objbank_by_view["512"]
        assert state.global_frame_step.item() == ids[-1]
        _exact(initial.prompt_proto, state.prompt_proto)
    assert state.recent_step.tolist() == [list(range(994, 1000))]
