"""G33 v5. Put one source tree on PYTHONPATH. The kernel tests are tree independent."""
import contextlib
import hashlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch._subclasses.fake_tensor import FakeTensorMode

from gb300_speedup_lab.walnut_h4k4_lab import g33_pr2b_streaming_eval_objbank_sm103 as g

try:
    has_bank = importlib.util.find_spec("second_opt.vos.object_bank_v1") is not None
except ModuleNotFoundError:
    has_bank = False

if has_bank:
    from second_opt.vos import object_bank_v1 as ob
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig, _update_objbank_output

requires_ob = pytest.mark.skipif(not has_bank, reason="requires walnut_pr2b_src/src or walnut_pr2c_src/src")
has_pr2c_guards = has_bank and hasattr(ob, "_valid_descriptor")
requires_pr2c = pytest.mark.skipif(not has_pr2c_guards, reason="requires PR-2C")
devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def exact(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key, value in a.items():
            exact(value, b[key])
        return
    if isinstance(a, str):
        assert a == b
        return
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


class NoReadback(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func not in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default,
                            torch.ops.aten.masked_select.default)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("device", devices)
def test_opcheck(device):
    x = torch.randn(2, 5, 2, 3, 7, device=device)
    o = torch.randn(2, 5, 2, device=device)
    torch.library.opcheck(g.streaming_logit_unpack, (x, o, 2, True))
    torch.library.opcheck(g.fused_hellinger, ([x, -x, x + 1, x - 1], [o, -o, o + 1, o - 1], 0.42))


@pytest.mark.parametrize("fake", [False, True])
def test_custom_op_metadata_errors(fake):
    with FakeTensorMode() if fake else contextlib.nullcontext():
        x, o = torch.empty(1, 2, 1, 4, 5), torch.empty(1, 2, 1)
        for n in (0, 3):
            with pytest.raises(ValueError, match="suffix"):
                g.streaming_logit_unpack(x, o, n, False)
        with pytest.raises(ValueError, match="co-located"):
            g.streaming_logit_unpack(x, o[:, :1], 1, True)
        for masks, occ, w in [([x] * 3, [o] * 4, 0.5), ([x] * 4, [o] * 4, math.nan),
                              ([x] * 4, [o] * 3 + [o[:, :1]], 0.5)]:
            with pytest.raises(ValueError, match="four views|geometries"):
                g.fused_hellinger(masks, occ, w)


def test_autocast_cuda_registered():
    for name in ("unpack", "hellinger"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(f"g33_stream::{name}", "AutocastCUDA")
    if torch.cuda.is_available():
        x = torch.randn(1, 2, 1, 4, 5, device="cuda")
        o = torch.randn(1, 2, 1, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            m, q = g.streaming_logit_unpack(x, o, 1, True)
            fused = g.fused_hellinger([m] * 4, [q] * 4, 0.5)
        exact(m, x[:, -1:].flip(-1))
        exact(q, o[:, -1:])
        exact(fused, g.fused_hellinger([m] * 4, [q] * 4, 0.5))


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_unpack(device, flip, n):
    x = torch.arange(2 * 5 * 3 * 7 * 13, device=device).float().reshape(2, 5, 3, 7, 13)
    o = torch.randn(2, 5, 3, device=device)
    for mask in (x, x.bfloat16(), x.transpose(-2, -1).bfloat16()):
        m, q = g.streaming_logit_unpack(mask, o, n, flip)
        ref = mask[:, -n:].float()
        exact(m, ref.flip(-1) if flip else ref)
        exact(q, o[:, -n:])
        assert m.is_contiguous() and q.is_contiguous()
        assert m.untyped_storage().nbytes() == m.numel() * 4


def reference(views, weight):
    weights = [1 - weight] * 2 + [weight] * 2
    root = []
    for sign in (1, -1):
        terms = [F.logsigmoid(sign * x.double()) / 2 + math.log(w) for x, w in zip(views, weights) if w]
        root.append(torch.logsumexp(torch.stack(terms), 0))
    return (2 * (root[0] - root[1])).float()


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("w", [0.0, 0.33, 0.5, 1.0])
def test_hellinger_tails_and_disabled_views(device, w):
    views = [torch.randn(257, device=device) * 17 for _ in range(4)]
    for i, x in enumerate(views):
        x[:5] = torch.tensor([10000., -10000., math.inf, -math.inf, (-1)**i * math.inf], device=device)
        if (w == 0 and i >= 2) or (w == 1 and i < 2):
            x.fill_(torch.nan)
        x[5] = torch.nan
    occ = [x[1:8] for x in views]
    z, p, o, q = g.fused_hellinger(views, occ, w)
    torch.testing.assert_close(o, reference(occ, w), equal_nan=True)
    torch.testing.assert_close(q, reference(occ, w).sigmoid(), equal_nan=True)
    ref = reference(views, w)
    torch.testing.assert_close(z, ref, atol=1e-6, rtol=1e-6, equal_nan=True)
    torch.testing.assert_close(p, ref.sigmoid(), atol=2e-7, rtol=1e-6, equal_nan=True)
    assert z[0] == 10000 and z[1] == -10000 and z[4] == 0 and z[5].isnan()


@pytest.mark.skipif(g.triton is None, reason="offline assembly needs Triton")
def test_three_mode_sm103a_audit():
    rows = g.audit_sm103a()
    for kernel, spatial, mask, occ in [("_unpack_kernel", {"H", "W", "Size"}, "Masks", "Occ"),
                                        ("_hellinger_kernel", {"Size"}, "A", "OA")]:
        variants = [r for r in rows if r["kernel"] == kernel]
        assert any(set(r["divisible_by_16"]) == spatial and mask in r["aligned_args"]
                   and occ not in r["aligned_args"] for r in variants)
        assert any(set(r["divisible_by_16"]) == spatial and occ in r["aligned_args"]
                   and mask not in r["aligned_args"] for r in variants)
        assert all(not set(r["divisible_by_16"]).intersection(r) for r in variants)
    assert any(set(r["divisible_by_16"]) == {"T", "H", "W", "Size"} and r.get("N") == 1 for r in rows)
    assert any(set(r["divisible_by_16"]) == {"Size", "Count"} for r in rows)
    assert {row.get("Count") for row in rows if row["kernel"] == "_hellinger_kernel"} == {None, 1}
    assert {(r.get("T"), r.get("N"), r.get("K")) for r in rows if r["kernel"] == "_unpack_kernel"} == {
        (t, n, k) for t, n in [(None, None), (None, 1), (1, 1)] for k in (None, 1)}
    assert {row["mode"] for row in rows} == {"O3", "RA2", "RUL2"}
    assert {row["kernel"] for row in rows} == {"_hellinger_kernel", "_unpack_kernel"}
    for row in rows:
        assert row["registers"] > 0
        assert row["stack"] == row["spill_stores"] == row["spill_loads"] == 0


def tiny_model(mode):
    cfg = VOSModelConfig(family="corr_4d_v3", t_len=4, img_size=64, d_model=64, n_layers=4,
                         d_ff=128, layer_pattern=("A",) * 4, head_dim=32, dec_dim=64,
                         stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32,
                         corr_mid_requery=True, corr_radius=1, objbank_mode=mode,
                         objbank_dim=16, objbank_num_parts=2, hyena_backend="pytorch")
    model = CorrHyena4DV3(cfg).eval()
    # Make history observable even for untrained, zero-initialized grafts.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "objbank_" in name and "out.weight" in name:
                p.normal_(std=0.04)
    return model


@requires_ob
def test_benchmark_source_provenance():
    source = g._source_provenance()
    assert source["revision"] and source["tree"] == ("PR-2C" if has_pr2c_guards else "PR-2B")
    assert source["paths"][ob.__name__] == str(Path(ob.__file__).resolve())
    for name, path in source["paths"].items():
        assert source["sha256"][name] == hashlib.sha256(Path(path).read_bytes()).hexdigest()


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@torch.no_grad()
def test_benchmark_nonzero_heads_restore_weights(mode):
    model = tiny_model(mode)
    heads = {name: p for name, p in model.named_parameters() if "objbank_" in name and name.endswith("out.weight")}
    for p in heads.values():
        p.zero_()
    result = g._nonzero_head_parity(model, size=64)
    assert result["exact"] and result["heads"] == sorted(heads)
    assert "global_frame_step" in result["bank_fields"]
    assert all(not p.count_nonzero() for p in heads.values())


@requires_ob
def test_production_benchmark_configs():
    from second_opt.vos.models import build_vos_model

    configs = list(g._screen_configs())
    assert [name for name, _, _ in configs] == [
        "pr2_screen_v270_a1b_pos_bank", "pr2_screen_v270_a1d_pos_drm_presence",
        "pr2_screen_v270_a2_decoder_compic2"]
    for name, preset, options in configs:
        with torch.device("meta"):
            cfg = build_vos_model(preset, **options).config
        assert name.endswith(cfg.objbank_mode)
        assert (cfg.d_model, cfg.n_layers, cfg.t_len, cfg.objbank_dim) == (2048, 8, 16, 128)
        assert (cfg.gmoe_experts_per_group, cfg.gmoe_top_k, cfg.gmoe_expert_ffn) == (64, 4, 384)


@requires_ob
@pytest.mark.parametrize("scales", [(64,), (64, 80)])
@torch.no_grad()
def test_paired_benchmark_reference(scales):
    torch.manual_seed(325)
    model = tiny_model("a1d")
    frames = torch.randn(1, 3, 3, scales[-1], scales[-1])
    prompt = (frames[:, 0, :1] > 0).float()
    runner = (g.PR2BPostFusionHellingerTTA(model, base_size=64, ms_img_size=80, strict_eval_guards=False)
              if len(scales) == 2 else g.PR2BObjectBankStreamingEval(model, strict_eval_guards=False))
    states = {}
    for end in (2, 3):
        ref = g._upstream_query(model, frames[:, :end], prompt, states, scales)
        out = runner.step(frames[:, :end], prompt, video=0, obj_id=1, frame_indices=range(end))
        exact(out, ref)
        for (size, flip), s in states.items():
            actual = runner.states[0, 1, (size, size), "hflip" if flip else "native"]
            exact(vars(actual), vars(s))


@requires_ob
@pytest.mark.parametrize("tta", [False, True])
def test_stage_b_rolling_window_reuses_fifteen_frames(tta):
    torch.manual_seed(331)
    model = tiny_model("a1b")
    runner = (g.PR2BPostFusionHellingerTTA(model, base_size=64, ms_img_size=80,
                                          strict_online_causal=False, strict_eval_guards=False)
              if tta else g.PR2BObjectBankStreamingEval(model, strict_online_causal=False, strict_eval_guards=False))
    size = 80 if tta else 64
    rgb = torch.randn(1, 17, 3, size, size)
    pm = (rgb[:, 0, :1] > 0).float()
    handle = runner._stage_b
    try:
        # Advanced indexing repacks every input, including the pinned prompt.
        with torch.inference_mode():
            runner.step(rgb[:, :16], pm, video=0, obj_id=1, frame_indices=range(16))
            assert handle.installed and not handle.enable_suffix
            before = handle.counters.copy()
            incoming = {(hw[0], view == "hflip"): s for (_, _, hw, view), s in runner.states.items()}
            ids = (0, *range(2, 17))
            out = runner.step(rgb[:, ids], pm, video=0, obj_id=1, frame_indices=ids)
        delta = handle.counters - before
        count = 4 if tta else 1
        for path in ("stem", "rgb_proj"):
            assert delta[f"{path}_frames_reused"] == 15 * count
            assert delta[f"{path}_frames_computed"] == handle.n_pad * count
        assert len(runner._views) == count
        assert all(tuple(view.frame_objs) == ids for view in runner._views.values())
        with torch.no_grad():
            ref = g._upstream_query(model, rgb[:, ids], pm, incoming, (64, 80) if tta else (64,))
        exact(out, ref)
    finally:
        runner.reset()
    assert not handle.installed and not handle.cache and not handle.rgb_cache and not runner._views


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("k", [1, 2], ids=["single", "joint"])
@torch.no_grad()
def test_chronological_upstream(mode, k):
    torch.manual_seed(325)
    model = tiny_model(mode)
    frames = torch.rand(1, 8, 3, 64, 64)
    prompt = (frames[:, 0, :k] > 0.5).float()
    group = 9 if k == 1 else (9, 10)
    original = ob.update_object_bank_post_chunk
    runner = g.PR2BObjectBankStreamingEval(model, strict_online_causal=False, strict_eval_guards=False)
    state, chunks = None, []
    for ids, n in [([0, 1, 2], 2), ([0, 2, 3, 4], 2), ([0, 4, 5, 6], 2), ([0, 5, 6, 7], 1)]:
        rgb = frames[:, ids]
        refs = []
        for end in range(len(ids) - n + 1, len(ids) + 1):
            ref = model(rgb[:, :end], prompt, objbank_state=state, update_objbank_state=True,
                        objbank_update_last_n=1, query_only_last_n=1)
            state = ref["objbank_next_state"]
            refs.append(ref)
        out = runner.step(rgb, prompt, video="v", obj_id=group, frame_indices=ids, query_only_last_n=n)
        assert ob.update_object_bank_post_chunk is original
        actual = runner.states["v", group, (64, 64), "native"]
        exact(vars(actual), vars(state))
        assert actual.global_frame_step.tolist() == [ids[-1]] * k
        assert out["mask_logits"].shape == (1, n, k, 64, 64)
        exact(out, {key: torch.cat([r[key] for r in refs], 1) for key in out})
        chunks.append(out)
    whole = g.eval_video_streaming_objbank(model, frames, prompt[0], strict_eval_guards=False,
                                           window_size=4, chunk_size=2, strict_online_causal=False)
    for key in whole:
        exact(whole[key], torch.cat([c[key] for c in chunks], 1))


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("strict", [True, False])
def test_replacing_frame_3_cannot_change_frame_1_or_prompt(mode, strict):
    torch.manual_seed(3464)
    model = tiny_model(mode)
    frames = torch.rand(1, 4, 3, 64, 64)
    prompt = (frames[:, 0, :1] > 0.5).float()

    def run(rgb):
        runner = g.PR2BObjectBankStreamingEval(model, strict_online_causal=False, strict_eval_guards=strict)
        states = []

        def record_state(module, args, result):
            states.append(result["objbank_next_state"])

        with model.register_forward_hook(record_state):
            out = runner.step(rgb, prompt, video=0, obj_id=0, frame_indices=range(4))
        assert [s.global_frame_step.item() for s in states] == [1, 2, 3]
        state = states[0]
        if mode == "a2":
            assert state.dec_fg_valid.all()
            descriptors = [state.dec_fg_proto]
        else:
            assert state.prompt_valid.all()
            descriptors = [state.prompt_proto, state.immutable_part_protos]
        return [out["mask_logits"][:, 0], *descriptors]

    original = run(frames)
    frames[:, 3] = torch.randn_like(frames[:, 3])
    for before, after in zip(original, run(frames), strict=True):
        assert (before - after).abs().max().item() == 0.0


def case(mode="a1d", steps=1, device="cpu"):
    d = 48 if mode == "a2" else 4
    eye = torch.eye(d, device=device)
    shape = (1, 1 + steps)
    z = eye[1].expand(*shape, 1, 1, d).clone()
    aux = dict(writer_tok=z, live_prompt_proto=eye[0].view(1, 1, d).clone(),
               live_prompt_valid=torch.ones(1, 1, device=device, dtype=torch.bool),
               live_part_protos=eye[0].expand(1, 2, d).clone(),
               live_part_valid=torch.ones(1, 2, device=device, dtype=torch.bool),
               s_pos_map=torch.ones_like(z[..., 0]), admit_prob=torch.ones(*shape, device=device))
    return dict(mode=mode, incoming_state=None, mid_out=None if mode == "a2" else aux,
                dec_out=aux if mode == "a2" else None, d_bank=d, num_parts=2,
                mask_logits=torch.full((*shape, 1, 1, 1), -100., device=device),
                occ_logits=torch.full((*shape, 1), 5., device=device),
                pred_iou=torch.full((*shape, 1), 0.99, device=device), objbank_update_last_n=steps)


@requires_pr2c
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("strict", [True, False])
@torch.no_grad()
def test_pr2c_joint_amp_exact(mode, strict):
    torch.manual_seed(3498)
    model = tiny_model(mode)
    frames = torch.randn(1, 5, 3, 64, 64)
    prompt = (frames[:, 0, :2] > 0).float()
    runner = g.PR2BObjectBankStreamingEval(model, strict_eval_guards=strict)
    state = None
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for end in range(2, 6):
            rgb = frames[:, :end]
            ref = model(rgb, prompt, return_aux=False, objbank_state=state, update_objbank_state=True,
                        objbank_update_last_n=1, query_only_last_n=1)
            state = ref["objbank_next_state"]
            out = runner.step(rgb, prompt, video="v", obj_id=(1, 2), frame_indices=range(end))
            exact(vars(runner.states["v", (1, 2), (64, 64), "native"]), vars(state))
            for name in out:
                exact(out[name], ref[name][:, -1:].float())


@requires_pr2c
@pytest.mark.parametrize("strict", [True, False])
def test_invalid_foreground_only_ages_queues(strict):
    kw = case()
    incoming = ob.update_object_bank_post_chunk(**kw)
    assert incoming.prov_neg_count.sum() == 1
    # Nonempty foreground pools to zero. Its background would confirm the
    # pending distractor if the writer continued after rejecting foreground.
    kw = case(steps=2)
    kw["incoming_state"] = incoming
    kw["mask_logits"] = torch.tensor([100., -100.]).expand(1, 3, 1, 1, 2)
    aux = kw["mid_out"]
    aux["writer_tok"] = aux["writer_tok"].expand(-1, -1, -1, 2, -1).clone()
    aux["writer_tok"][..., 0, :] = 0
    aux["s_pos_map"] = torch.ones_like(aux["writer_tok"][..., 0])
    with NoReadback():
        actual = g.update_object_bank_eval(strict_eval_guards=strict, **kw)
    exact(vars(actual), vars(ob.update_object_bank_post_chunk(**kw)))
    assert actual.global_frame_step.item() == 3 and actual.occ_streak.item() == 1
    assert actual.prov_neg_age[0, 0] == 2 and actual.prov_neg_count.sum() == 1
    assert not actual.drm_valid.any()


@requires_pr2c
@pytest.mark.parametrize("strict", [True, False])
def test_missing_part_seeds_independently(strict):
    kw = case("a1b", steps=0)
    aux = kw["mid_out"]
    aux["live_part_valid"][0, 1] = False
    first = g.update_object_bank_eval(strict_eval_guards=strict, **kw)
    assert first.part_valid.tolist() == [[True, False]]
    kw["incoming_state"] = first
    aux["live_part_valid"].fill_(True)
    aux["live_part_protos"][0] = torch.eye(4)[1:3]
    second = g.update_object_bank_eval(strict_eval_guards=strict, **kw)
    exact(vars(second), vars(ob.update_object_bank_post_chunk(**kw)))
    assert second.part_valid.tolist() == [[True, True]]
    for parts in (second.immutable_part_protos, second.slow_part_protos):
        exact(parts[0], torch.eye(4)[[0, 2]])
    assert first.part_valid.tolist() == [[True, False]]


@requires_pr2c
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("mode", ["a1c", "a1d"])
@pytest.mark.parametrize("steps", [0, 1])
def test_pr2d_late_anchor_purges_both_negative_queues(strict, mode, steps):
    eye = torch.eye(4)
    seed = case(mode, steps=0)
    seed["mid_out"]["live_part_protos"][0, 0] = eye[1]
    seed["mid_out"]["live_part_valid"][0, 1] = False
    incoming = ob.update_object_bank_post_chunk(**seed)
    kw = case(mode, steps=steps)
    kw["incoming_state"] = incoming
    kw["mid_out"]["live_part_protos"][0, 1] = eye[2]
    # A new negative must be able to reuse the first purged slot immediately.
    kw["mid_out"]["writer_tok"][:] = -eye[3]

    def populate(slots):
        for protos, valid, age in (
            (incoming.drm_protos, incoming.drm_valid, incoming.drm_age),
            (incoming.prov_neg_protos, incoming.prov_neg_valid, incoming.prov_neg_age),
        ):
            protos[0, slots] = eye[slots]
            valid[0, slots] = True
            age[0, slots] = 3
        incoming.drm_strength[0, slots] = 0.75
        incoming.prov_neg_count[0, slots] = 1
        incoming.prov_neg_centroid[0, slots] = 0.5

    # Reference the state with only the unrelated slot left in each queue.
    populate(slice(3, 4))
    expected = ob.update_object_bank_post_chunk(**kw)
    # Conflicts cover the late part (U-FV3-59) and both older anchors (U-FV3-87).
    populate(slice(0, 3))
    with NoReadback():
        actual = g.update_object_bank_eval(strict_eval_guards=strict, **kw)
    exact(vars(actual), vars(expected))
    assert incoming.drm_valid[0, :4].all() and incoming.prov_neg_valid[0, :4].all()


@requires_pr2c
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_pr2d_infinite_mask_only_ages_pending_negative(strict, bad):
    kw = case()
    kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    expected = ob.update_object_bank_post_chunk(**dict(kw, occ_logits=torch.full_like(kw["occ_logits"], math.nan)))
    # U-FV3-64 checks logits before sigmoid can admit a positive or confirm a negative.
    kw["mask_logits"][:, -1] = bad
    if bad > 0:
        kw["mid_out"]["writer_tok"][:] = kw["mid_out"]["live_prompt_proto"]
    with NoReadback():
        actual = g.update_object_bank_eval(strict_eval_guards=strict, **kw)
    exact(vars(actual), vars(expected))
    assert actual.prov_neg_age[0, 0] == 1 and actual.prov_neg_count.sum() == 1
    assert not (actual.recent_valid.any() or actual.drm_valid.any())


@requires_pr2c
def test_pr2c_reentry_and_anchor_cap_precision():
    kw = case()
    kw["occ_logits"].fill_(-0.4)
    kw["mask_logits"].fill_(6.)
    kw["mid_out"]["writer_tok"][:] = kw["mid_out"]["live_prompt_proto"]
    state = g.update_object_bank_eval(**kw)
    exact(vars(state), vars(ob.update_object_bank_post_chunk(**kw)))
    kw = case()
    # FP32 0.8 lies just above Python 0.8. Midpoint compares in FP32.
    kw["mid_out"]["writer_tok"][:] = torch.tensor([0.8, 0.6, 0., 0.])
    state = g.update_object_bank_eval(**kw)
    exact(vars(state), vars(ob.update_object_bank_post_chunk(**kw)))
    assert state.prov_neg_valid.any()


@requires_ob
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
@pytest.mark.parametrize("strict", [True, False])
def test_writer_no_host_sync_clean_cases(device, mode, strict):
    kw = case(mode, 4, device)
    if mode != "a2":
        kw["mask_logits"][:, -1] = 6.
        kw["mid_out"]["writer_tok"][:, -1] = kw["mid_out"]["live_prompt_proto"]
    for _ in range(3):
        ref = ob.update_object_bank_post_chunk(**kw)
        with NoReadback():
            actual = g.update_object_bank_eval(**kw, strict_eval_guards=strict)
        exact(vars(actual), vars(ref))
        kw["incoming_state"] = actual


@requires_ob
@pytest.mark.parametrize("reinforce", [False, True])
def test_post_blend_rejected_before_mutation(reinforce):
    a, b = 0.795, 0.21 if reinforce else 0.315
    c = math.sqrt(1 - a*a - b*b)
    kw = case(steps=3 if reinforce else 2)
    z = kw["mid_out"]["writer_tok"]
    z[:] = torch.tensor([a, c, b, 0.])
    z[:, -1, ..., 2] = -b
    s = g.update_object_bank_eval(strict_eval_guards=True, **kw)
    upstream = ob.update_object_bank_post_chunk(**kw)
    if has_pr2c_guards:
        exact(vars(s), vars(upstream))
    else:
        assert upstream.drm_valid.any() and upstream.drm_protos[0, 0, 0] > 0.8
        exact(vars(g.update_object_bank_eval(strict_eval_guards=False, **kw)), vars(upstream))
    if reinforce:
        assert s.drm_valid[0, 0] and s.drm_age[0, 0] == 1 and s.drm_strength[0, 0] == 0.96
        assert s.drm_protos[0, 0, 0] <= 0.8
    else:
        assert not s.drm_valid.any() and s.prov_neg_count[0, 0] == 1
        assert s.prov_neg_age[0, 0] == 1


@requires_ob
def test_strict_autocast_boundary():
    kw = case("a1b")
    kw["mask_logits"].fill_(6)
    kw["mid_out"]["writer_tok"][:] = torch.tensor([0.29981, 0.95399893, 0., 0.])
    ref = ob.update_object_bank_post_chunk(**kw)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        native = ob.update_object_bank_post_chunk(**kw)
        protected = g.update_object_bank_eval(strict_eval_guards=True, **kw)
        if has_pr2c_guards:
            exact(vars(native), vars(ref))
        else:
            assert native.recent_valid.any()
            exact(vars(g.update_object_bank_eval(strict_eval_guards=False, **kw)), vars(native))
    assert not protected.recent_valid.any()
    exact(vars(protected), vars(ref))


@requires_ob
@pytest.mark.parametrize("field", ["occ_logits", "pred_iou", "admit_prob", "mask_logits", "writer_tok"])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_invalid_frame_ages_without_writing(field, bad):
    kw = case()
    kw["mask_logits"].fill_(6)
    aux = kw["mid_out"]
    aux["writer_tok"][:] = aux["live_prompt_proto"]
    (kw if field in kw else aux)[field][:, -1] = bad
    s = g.update_object_bank_eval(strict_eval_guards=True, **kw)
    assert s.global_frame_step.item() == 1 and s.occ_streak.item() == (0 if has_pr2c_guards else 1)
    assert not (s.recent_valid.any() or s.long_valid.any() or s.prov_neg_valid.any())
    if not has_pr2c_guards:
        assert not s.prov_pos_valid.any()
    if not has_pr2c_guards and field == "occ_logits" and math.isnan(bad):
        assert ob.update_object_bank_post_chunk(**kw).recent_valid.any()


@requires_ob
@pytest.mark.parametrize("mode", ["a1d", "a2"])
@pytest.mark.parametrize("bad", [0., 1e-6, math.nan])
def test_invalid_anchors_can_reseed_and_zero_negatives_cannot_write(mode, bad):
    kw = case(mode)
    aux = kw["mid_out"] or kw["dec_out"]
    for name in ("live_prompt_proto", "live_part_protos"):
        aux[name][..., 0] = bad
    state = g.update_object_bank_eval(**kw)
    assert not (state.prompt_valid.any() or state.part_valid.any() or state.dec_fg_valid.any())
    kw = case(mode)
    kw["incoming_state"] = state
    (kw["mid_out"] or kw["dec_out"])["writer_tok"].zero_()
    state = g.update_object_bank_eval(**kw)
    assert (state.dec_fg_valid if mode == "a2" else state.prompt_valid).all()
    assert not (state.prov_neg_valid.any() or state.dec_comp_valid.any())


class Probe:
    """Expose the incoming row in predictions, then use PR-2B's real write hook."""
    config = SimpleNamespace(objbank_mode="a1d", objbank_dim=4, objbank_num_parts=2)

    def __init__(self):
        self.calls = []
        self.fail_at = None

    def __call__(self, rgb, pm, *, objbank_state, update_objbank_state, query_only_last_n,
                 objbank_update_last_n, return_aux):
        assert update_objbank_state and not return_aux
        assert query_only_last_n == objbank_update_last_n
        t = rgb.size(1)
        self.calls.append((objbank_state, rgb.shape[-1], query_only_last_n))
        if len(self.calls) == self.fail_at:
            raise RuntimeError("failed view")
        aux = case(steps=t - 1, device=rgb.device)["mid_out"]
        aux["s_pos_map"] = rgb[:, :, 1, :1, :1]
        # Each orientation observes a different corner, and each scale a different bias.
        bias = pm[:, :, 0, 0] + rgb.size(-1) / 1000.
        if objbank_state is not None:
            bias = bias + objbank_state.occ_streak[:, None].float()
        m = rgb[:, :, :1] + bias[..., None, None, None]
        o = rgb[:, :, 2, 0, :1] + bias[..., None]
        out = dict(mask_logits=m, occ_logits=o, pred_iou=o.sigmoid(), objbank_aux={"mid": aux})
        _update_objbank_output(self.config, out, objbank_state, objbank_update_last_n)
        return out


@requires_ob
@pytest.mark.parametrize("tta", [False, True])
def test_strict_online_requires_one_new_query(tta):
    model = Probe()
    kwargs = dict(base_size=4, ms_img_size=8) if tta else {}
    cls = g.PR2BPostFusionHellingerTTA if tta else g.PR2BObjectBankStreamingEval
    runner = cls(model, **kwargs)
    frames, pm = torch.zeros(3, 3, 4, 4), torch.ones(4, 4)
    for n in (None, 2):
        with pytest.raises(ValueError, match="chunk_size=1"):
            runner.step(frames, pm, video=0, obj_id=1, frame_indices=range(3), query_only_last_n=n)
    with pytest.raises(ValueError, match="chunk_size=1"):
        g.eval_video_streaming_objbank(model, frames, pm, chunk_size=2, **kwargs)
    assert not model.calls and not runner.states and not runner._views
    online = g.eval_video_streaming_objbank(model, frames, pm, **kwargs)
    batched = g.eval_video_streaming_objbank(model, frames, pm, chunk_size=2, strict_online_causal=False, **kwargs)
    exact(online, batched)


@requires_ob
@pytest.mark.parametrize("strict", [True, False])
def test_overlap_does_not_confirm_drm(strict):
    runner = g.PR2BObjectBankStreamingEval(Probe(), strict_online_causal=False, strict_eval_guards=strict)
    frames = torch.zeros(1, 6, 3, 4, 4)
    frames[:, :, 0] = -100
    frames[:, [2, 5], 1] = 1  # independent observations only at frames 2 and 5
    prompt = torch.ones(4, 4)

    def step(ids, n):
        return runner.step(frames[:, ids], prompt, video="x", obj_id="obj",
                           frame_indices=ids, query_only_last_n=n)

    key = ("x", "obj", (4, 4), "native")
    for ids, n in [([0, 1, 2], 2), ([0, 1, 2, 3], 1), ([0, 2, 3, 4], 1)]:
        with NoReadback():
            out = step(ids, n)
        assert out["mask_logits"].size(1) == n
        s = runner.states[key]
        assert s.global_frame_step.item() == ids[-1]
        assert not s.drm_valid.any()
        assert s.prov_neg_count.sum() == 1 and s.prov_neg_age[0, 0] == ids[-1] - 2
    for ids, n in [([0, 2, 3, 4], 1), ([0, 2, 3, 5], 2), ([0, 3, 5, 5], 1), ([0, 5], 0)]:
        with pytest.raises(ValueError):
            step(ids, n)
        assert runner.states[key] is s
    step([0, 3, 4, 5], 1)
    assert runner.states[key].global_frame_step.item() == 5
    assert runner.states[key].drm_valid.sum() == 1


@requires_ob
@pytest.mark.parametrize("strict", [True, False])
def test_replay_preserves_cursor_and_memory(strict):
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    runner = g.PR2BPostFusionHellingerTTA(Probe(), base_size=4, ms_img_size=8,
                                         strict_online_causal=False, strict_eval_guards=strict)
    frames = torch.zeros(1, 4, 3, 4, 4)

    def run(end):
        return runner.step(frames[:, :end], torch.ones(4, 4), video=0, obj_id=1, frame_indices=range(end))

    with suppress_carry_staging_guard():
        assert run(2)["mask_logits"].size(1) == 1
    assert not runner.states and not runner._last
    run(2)
    before = runner.states.copy()
    with suppress_carry_staging_guard(), NoReadback():
        assert run(4)["mask_logits"].size(1) == 2
    assert runner._last == dict.fromkeys(before, 1)
    assert all(runner.states[key] is s and s.global_frame_step.item() == 1 for key, s in before.items())
    run(4)
    assert runner._last == dict.fromkeys(before, 3)
    assert all(s.global_frame_step.item() == 3 for s in runner.states.values())


@requires_ob
def test_guard_inside_one_view_suppresses_the_whole_commit():
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    class Guarded(Probe):
        def __call__(self, *args, **kwargs):
            if len(self.calls) == 5:
                with suppress_carry_staging_guard():
                    return super().__call__(*args, **kwargs)
            return super().__call__(*args, **kwargs)

    runner = g.PR2BPostFusionHellingerTTA(Guarded(), base_size=4, ms_img_size=8)
    for end, expected in [(2, 1), (3, 1), (3, 2)]:
        runner.step(torch.ones(end, 3, 4, 4), torch.ones(4, 4), video=0, obj_id=1, frame_indices=range(end))
        assert list(runner._last.values()) == [expected] * 4
        assert all(s.global_frame_step.item() == expected for s in runner.states.values())


@requires_ob
def test_same_width_different_height_tracks():
    runner = g.PR2BObjectBankStreamingEval(Probe(), strict_online_causal=False)
    for h, end in [(4, 2), (6, 3), (4, 4)]:
        runner.step(torch.ones(end, 3, h, 4), torch.ones(h, 4), video=0, obj_id=1, frame_indices=range(end))
    assert runner._last == {(0, 1, (4, 4), "native"): 3, (0, 1, (6, 4), "native"): 2}


@requires_ob
def test_four_view_fusion_at_input_resolution():
    frames = torch.zeros(2, 3, 9, 13)
    frames[1, 0] = torch.arange(9 * 13).reshape(9, 13) % 5
    prompt = torch.zeros(9, 13)
    prompt[:, 0] = 1
    out = g.eval_video_streaming_objbank(Probe(), frames, prompt, base_size=4, ms_img_size=8)

    # Probe adds the top-left prompt value in each orientation before unflipping.
    views = []
    for size in (4, 8):
        rgb = F.interpolate(frames[1:, :1], (size, size), mode="bilinear", align_corners=False)
        for corner in (1., 0.):
            mask = rgb + (corner + size / 1000.)
            views.append(F.interpolate(mask, (9, 13), mode="bilinear", align_corners=False))
    expected = reference(views, 0.5)[None]
    exact(out["mask_logits"], expected)
    exact(out["mask_probs"], expected.sigmoid())


@requires_ob
def test_interleaved_view_object_video_isolation_and_resets():
    model = Probe()
    runner = g.PR2BPostFusionHellingerTTA(model, base_size=4, ms_img_size=8, ms_weight=0.25)
    frames = torch.zeros(1, 3, 3, 4, 4)
    frames[0, :, 0] = torch.arange(4).float() - 50
    frames[0, :, 1, :, 0] = 1  # native only
    prompt = torch.zeros(4, 4)
    prompt[:, 0] = 1
    tracks = [("a", 7), ("a", 8), ("b", 7)]

    def run(track, end):
        return runner.step(frames[:, :end + 1], prompt, video=track[0], obj_id=track[1],
                           frame_indices=range(end + 1))

    for track in tracks:
        with NoReadback():
            out = run(track, 1)
        assert all(row is None for row, _, _ in model.calls[-4:])
        # Compute independent expected canonical logits including unflip and resize.
        x = frames[0, 1:2, :1]
        up = F.interpolate(x, (8, 8), mode="bilinear", align_corners=False)
        biases = [1.004, 0.004, 1.008, 0.008]
        masks = [x + biases[0], x + biases[1]]
        masks += [F.interpolate(up + bias, (4, 4), mode="bilinear", align_corners=False) for bias in biases[2:]]
        exact(out["mask_logits"][0], reference(masks, 0.25))
        occ = [torch.full((1, 1, 1), b) for b in biases]
        exact(out["occ_logits"], reference(occ, 0.25))
        exact(out["mask_probs"], out["mask_logits"].sigmoid())
        exact(out["occ_probs"], out["occ_logits"].sigmoid())
    assert len(runner.states) == 12
    before = runner.states.copy()
    for field, value in vars(next(iter(before.values()))).items():
        if isinstance(value, torch.Tensor) and value.numel():
            assert len({getattr(s, field).untyped_storage().data_ptr() for s in before.values()}) == 12
    poisoned = ("a", 7, (8, 8), "hflip")
    before[poisoned].occ_streak.fill_(500)
    for track in reversed(tracks):
        run(track, 2)
        for (row, size, n), (scale, view) in zip(model.calls[-4:], [(4, "native"), (4, "hflip"),
                                                                     (8, "native"), (8, "hflip")]):
            assert size == scale and n == 1
            key = (*track, (scale, scale), view)
            assert row is before[key]
            s = runner.states[key]
            assert s.global_frame_step.item() == 2
            assert s.occ_streak.item() == (501 if key == poisoned else 2)
            assert s.drm_valid.any().item() == (view == "native")
    runner.reset("a", 7)
    assert len(runner.states) == 8
    run(tracks[0], 1)
    assert all(row is None for row, _, _ in model.calls[-4:])
    runner.reset("a")
    assert len(runner.states) == 4 and all(key[0] == "b" for key in runner.states)
    runner.reset()
    assert not runner.states


@requires_ob
def test_failed_view_rolls_back_and_restores_hooks():
    probe = Probe()
    runner = g.PR2BPostFusionHellingerTTA(probe, base_size=4, ms_img_size=8, strict_online_causal=False)
    writer, norm = ob.update_object_bank_post_chunk, ob._safe_l2_norm_fp32
    rgb = torch.ones(1, 4, 3, 4, 4)
    pm = torch.zeros(4, 4)

    def step(t):
        runner.step(rgb[:, :t], pm, video=1, obj_id=2, frame_indices=range(t))

    step(2)
    old = runner.states.copy()
    views = runner._views.copy()
    probe.fail_at = 12  # last prefix of the final view
    with pytest.raises(RuntimeError, match="failed view"):
        step(4)
    assert ob.update_object_bank_post_chunk is writer and ob._safe_l2_norm_fp32 is norm
    assert all(s is old[key] and s.global_frame_step.item() == 1 for key, s in runner.states.items())
    assert all(v is views[key] for key, v in runner._views.items())
    rgb[:, 2:] = 2
    step(4)
    assert all(s.global_frame_step.item() == 3 for s in runner.states.values())
    for view in runner._views.values():
        if view.rgb is not None:
            assert (view.rgb[:, 2:] == 2).all()


@requires_ob
def test_tta_resizes_only_new_rgb_and_changed_prompts(monkeypatch):
    runner = g.PR2BPostFusionHellingerTTA(Probe(), base_size=4, ms_img_size=8, strict_online_causal=False)
    rgb = torch.randn(1, 6, 3, 8, 8)
    prompt = torch.zeros(8, 8)
    sizes = []
    interpolate = F.interpolate

    def record(x, *args, **kwargs):
        if x.size(1) == 3 or kwargs.get("mode") == "nearest":
            sizes.append((x.size(0), kwargs["mode"]))
        return interpolate(x, *args, **kwargs)

    monkeypatch.setattr(F, "interpolate", record)
    for ids in [(0, 1, 2), (0, 2, 3), (0, 3, 4, 5)]:
        if ids[-1] == 5:
            prompt.fill_(1)
        with NoReadback():
            runner.step(rgb[:, ids], prompt, video=0, obj_id=1, frame_indices=ids)
        for (_, _, hw, orientation), view in runner._views.items():
            ref = rgb[:, ids]
            if hw == (4, 4):
                ref = interpolate(ref[0], hw, mode="bilinear", align_corners=False)[None]
            if orientation == "hflip":
                ref = ref.flip(-1)
            if view.rgb is not None:
                exact(view.rgb, ref)
                assert (view.prompt == prompt[0, 0]).all()
    assert sizes == [(3, "bilinear"), (1, "nearest"), (1, "bilinear"), (2, "bilinear"), (1, "nearest")]


@requires_ob
def test_hyena_spectra_survive_alternating_views(monkeypatch):
    from second_opt.vos import hyena_nd

    hy = g.g28c2
    original = hyena_nd._hyena640_fftconv2d_fwd_op
    cache = hy.KhatCache(capacity=1)
    monkeypatch.setattr(hy, "KHAT_CACHE", cache)
    monkeypatch.setattr(hy, "router_eligible", lambda x, *args: x.shape[-1] == 72)
    monkeypatch.setattr(hy, "STATS", hy.STATS.copy())
    hy.reset_stats()
    filters = [torch.randn(1, 1, 143, 143) for _ in range(4)]
    x = torch.randn(1, 1, 1, 72, 72, dtype=torch.bfloat16)
    shortcut = torch.ones(1)

    class MixerProbe(Probe):
        def __call__(self, rgb, pm, **kwargs):
            if rgb.size(-1) == 1152:
                for kernel in filters:
                    hyena_nd._hyena640_fftconv2d_fwd_op(x, kernel, shortcut, 71, 71)
            # Keep the CPU writer and fusion tiny.
            return super().__call__(rgb[..., :4, :4], pm[..., :4, :4], **kwargs)

    runner = g.PR2BPostFusionHellingerTTA(MixerProbe())
    rgb = torch.randn(3, 3, 4, 4)
    with NoReadback():
        for end in (2, 3):
            runner.step(rgb[:end], torch.ones(4, 4), video=0, obj_id=1, frame_indices=range(end))
            assert hyena_nd._hyena640_fftconv2d_fwd_op is original
            assert cache.capacity >= 4 * 8 and len(cache) == len(filters)
    assert hy.STATS["hy72_khat_cache_miss"] == 4
    assert hy.STATS["hy72_khat_cache_hit"] == 12


@requires_ob
@pytest.mark.parametrize("size", [640, 1024, 1152])
def test_production_view_shapes_and_router(size):
    from second_opt.vos import hyena_nd
    original = hyena_nd._hyena640_fftconv2d_fwd_op

    class Routed(Probe):
        def __call__(self, rgb, pm, **kwargs):
            if size == 1152:
                assert hyena_nd._hyena640_fftconv2d_fwd_op is not original
            return super().__call__(rgb, pm, **kwargs)

    model = Routed()
    out = g.eval_video_streaming_objbank(model, torch.zeros(2, 3, 32, 32), torch.ones(32, 32),
                                          ms_img_size=size)
    assert out["mask_probs"].shape == (1, 1, 1, 32, 32)
    assert [s for _, s, _ in model.calls] == [512, 512, size, size]
    assert hyena_nd._hyena640_fftconv2d_fwd_op is original


@requires_ob
@pytest.mark.parametrize("ndim", [2, 3, 4, 5])
def test_strict_norm_checks_raw_features(ndim):
    x = torch.tensor([[1e-7, 0.], [1e-6, 0.], [math.nan, 1.], [0., 2e-6]])
    x = x.reshape((1,) * (ndim - 2) + x.shape)
    expected = torch.zeros_like(x)
    expected[..., -1, 1] = 1.
    with g._writer_scope(True, 1):
        exact(ob._safe_l2_norm_fp32(x), expected)


@requires_ob
def test_live_prompt_guards_before_first_read():
    mid = ob.RevisedTBank1MidBranch(8, mode="a1d", d_bank=8, num_parts=2).eval()
    x = torch.zeros(1, 3, 8)
    x[..., 0] = 1e-7  # Norm would appear to be 0.1 after epsilon normalization.
    pm = torch.ones(1, 3)
    original_valid = mid.extract_prompt_and_soft_parts(x, pm)[1]
    if not has_pr2c_guards:
        assert original_valid.all()
    with g._writer_scope(True, 1), torch.autocast("cpu", dtype=torch.bfloat16):
        _, valid, _, flags = mid.extract_prompt_and_soft_parts(x, pm)
        assert not valid.any() and not flags.any()
        scores = ob.compute_finite_spherical_margin(x, torch.zeros(1, 1, 8), torch.ones(1, 1, dtype=torch.bool))
        assert all(score.dtype == torch.float32 for score in scores)
    exact(mid.extract_prompt_and_soft_parts(x, pm)[1], original_valid)


@requires_ob
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
def test_strict_model_four_view_carry(mode):
    model = tiny_model(mode)
    runner = g.PR2BPostFusionHellingerTTA(model, base_size=64, ms_img_size=80)
    rgb = torch.randn(1, 3, 3, 80, 80)
    prompt = (rgb[:, 0, :2] > 0).float()
    for end in (2, 3):
        out = runner.step(rgb[:, :end], prompt, video="v", obj_id=1, frame_indices=range(end))
        assert out["mask_probs"].shape == (1, 1, 2, 80, 80)
        assert all(x.isfinite().all() for x in out.values())
        assert len(runner.states) == 4
        for s in runner.states.values():
            assert s.global_frame_step.tolist() == [end - 1, end - 1]
            assert (s.dec_fg_valid if mode == "a2" else s.prompt_valid).all()
    with pytest.raises(ValueError, match="Object count"):
        runner.step(rgb, prompt[:, :1], video="v", obj_id=1, frame_indices=[0, 2, 3])
