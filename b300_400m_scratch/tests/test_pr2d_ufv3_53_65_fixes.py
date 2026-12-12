"""CPU regressions for U-FV3-53 through 62, 64 and 65."""

import argparse
import contextlib
import copy
from dataclasses import replace
import math

import pytest
import torch
from torch import nn

from second_opt.optimizers.common import CautiousAdamW
from second_opt.vos import graft_harness as gh, models, object_bank_v1 as ob, train_vos
from test_pr2b_g1_and_streaming_objbank import _exact, _model, _video, g1
from test_pr2c_ufv3_fixes import _Recording


def _block(k):
    torch.manual_seed(109)
    return models.VOSHybridBlock(
        16, 32, "A", (4, 2, 2), head_dim=8, use_3d_rope=False, rope_mode="none",
        causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1, asym_kv_topk_k=k,
        hyena_backend="pytorch", use_value_resid=True, asym_kv_v0_resid_mode="exact_gather",
    ).eval()


def _check_future(y, x):
    for end in (1, 2, 3):
        grad, = torch.autograd.grad(y[:, :end].square().sum(), x, retain_graph=True)
        assert grad[:, :end].abs().sum() > 0
        assert grad[:, end:].abs().max().item() == 0.0


@pytest.mark.parametrize("k", [1, 3])
def test_53_causal_external_topk(k):
    attn = _block(k).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    ref, kv = attn(x, is_causal=True, salience_map=x[..., 0], return_kv=True)
    assert kv[0].size(1) == 4 + 3 * (1 + k)
    y, shared = attn(x, external_kv=kv, is_causal=True, return_kv=True)
    _check_future(y, x)
    _exact(ref, y)
    # A second consumer may have different pooling settings and a caller bias.
    consumer = _block(2).mixer
    bias = torch.zeros(16, kv[0].size(1))
    bias[:, 0] = -torch.inf
    got = consumer(x, external_kv=shared, is_causal=True, attn_mask=bias)
    allowed = attn.asym_topk_causal_mask((4, 2, 2), 0, x.device)
    expected = consumer(x, external_kv=shared, is_causal=False, attn_mask=bias.masked_fill(~allowed, -torch.inf))
    _exact(got, expected)
    _check_future(got, x)


@pytest.mark.parametrize("direct", [False, True])
def test_54_equal_width_packed_value_residual(direct):
    block = _block(3)
    run = block.mixer if direct else block
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    kw = {"salience_map": x[..., 0], "return_kv": True}
    if direct:
        kw["is_causal"] = True
    _, (_, v0) = run(x, **kw)
    assert v0.shape == (1, 16, 2, 8)
    # Isolate the gradient through the residual from the block's ordinary input.
    y, (_, v) = run(x.detach(), v0_resid=v0, **kw)
    _check_future(y, x)
    assert v0.v0_layout == "packed_topk"
    _exact(y, run(x.detach(), v0_resid=v0.clone(), v0_layout="packed_topk", **kw)[0])
    torch.testing.assert_close(v, v0)


@pytest.mark.parametrize("boolean", [False, True])
def test_55_dense_fallback_keeps_causality_and_caller_restrictions(boolean):
    attn = _block(1).mixer
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    mask = torch.ones(16, 16, dtype=torch.bool if boolean else x.dtype)
    frames = torch.arange(4).repeat_interleave(4)
    allowed = frames[:, None] >= frames
    for restrict in (False, True):
        if restrict:
            mask[:, 0] = False if boolean else -torch.inf
        y = attn(x, salience_map=x[..., 0], is_causal=True, attn_mask=mask)
        _check_future(y, x)
        expected_mask = mask & allowed if boolean else mask.masked_fill(~allowed, -torch.inf)
        _exact(y, attn(x, is_causal=False, attn_mask=expected_mask))


def test_56_finite_negative_future_bias_is_visible():
    attn = _block(1).mixer
    x = torch.randn(1, 4, 2, 2, 16)
    kw = dict(salience_map=x[..., 0], is_causal=False)
    _, kv = attn(x, return_kv=True, **kw)
    bias = torch.zeros(1, 2, 16, 10)
    bias[:, 0, :, 4:] = -1.
    bias[:, 1, :, 4:] = -torch.inf
    _exact(attn(x, attn_mask=bias, **kw), attn(x, external_kv=kv, attn_mask=bias, is_causal=False))


@pytest.mark.parametrize("length", [4, 6, 13])
@torch.inference_mode()
def test_57_validation_exact_a0_vs_zero_a1b(length):
    donor = _model("none")
    arm = models.CorrHyena4DV3(replace(donor.config, objbank_mode="pos_bank")).eval()
    gh.additive_load_donor_model(arm, donor.state_dict())
    x, pm = _video()
    args = x[None, :length].float() / 255, pm[None, :1], contextlib.nullcontext
    windows = [[], []]
    for model, calls in zip((donor, arm), windows):
        model.register_forward_pre_hook(lambda mod, inputs, calls=calls: calls.append(inputs[0].clone()))
    ref = train_vos._eval_forward_chunked(donor, *args)
    got = train_vos._eval_forward_chunked(arm, *args)
    for a, b in zip(ref, got):
        assert a.size(1) == b.size(1) == length
        assert (a - b).abs().max().item() == 0.0
        assert torch.equal(a > 0, b > 0)
    assert len(windows[0]) == len(windows[1]) == math.ceil((length - 1) / 5)
    for a, b in zip(*windows):
        _exact(a, b)


@pytest.mark.parametrize("suffix", [0, 4])
@pytest.mark.parametrize("patched", [False, True])
@torch.inference_mode()
def test_58_full_query_updates_all_nonprompt_frames(suffix, patched):
    model = _model("pos_bank")
    if patched:
        g1.patch_walnut_h4k4_g1_fusions(model)
    x, p = _video()
    args = x[None, :4].float() / 255, p[None, :1]
    full = model(*args, update_objbank_state=True)
    out = model(*args, update_objbank_state=True, query_only_last_n=suffix)
    assert out["mask_logits"].size(1) == 4
    assert out["objbank_next_state"].global_frame_step.item() == 3
    _exact(out["objbank_next_state"], full["objbank_next_state"])


def _write(logits, *, state=None, part=False, n=None, fg=False):
    t = len(logits)
    prompt, candidate = torch.eye(3)[:2].reshape(2, 1, 1, 3)
    valid = torch.ones(1, 1, dtype=torch.bool)
    mid = dict(live_prompt_proto=prompt, live_prompt_valid=valid,
               live_part_protos=candidate, live_part_valid=valid & part,
               writer_tok=(prompt if fg else candidate).expand(1, t, 1, 1, 3),
               admit_prob=torch.ones(1, t), s_pos_map=torch.ones(1, t, 1, 1))
    return ob.update_object_bank_post_chunk(
        mode="pos_provisional_drm", incoming_state=state, mid_out=mid, dec_out=None,
        mask_logits=torch.tensor(logits).float().view(1, t, 1, 1, 1),
        occ_logits=torch.full((1, t, 1), 8. if fg else -8.), pred_iou=torch.ones(1, t, 1),
        d_bank=3, num_parts=1, objbank_update_last_n=n,
    )


@pytest.mark.parametrize("observations", [1, 2])
def test_59_recovered_immutable_part_purges_collisions_before_early_return(observations):
    old = _write([-12.] * (1 + observations))
    assert not old.part_valid.any()
    bank = "prov_neg" if observations == 1 else "drm"
    valid = getattr(old, bank + "_valid")
    protos = getattr(old, bank + "_protos")
    assert valid[0, 0] and protos[0, 0, 1] == 1.
    # An unrelated negative should survive the same recovery.
    valid[0, 1] = True
    protos[0, 1, 2] = 1.
    after = _write([-12.], state=old, part=True, n=0)
    assert after.part_valid.all() and valid[0, 0]
    assert getattr(after, bank + "_valid")[0, :2].tolist() == [False, True]
    assert after.global_frame_step.item() == observations
    assert not getattr(after, bank + "_protos")[0, 0].any()
    assert not (after.prov_neg_count[0, 0] or after.drm_strength[0, 0])


@pytest.mark.parametrize("saved", ["prompt_parts", "pos_provisional_drm"])
def test_60_same_keys_different_graft_rejected_before_load(saved):
    arm = _model("pos_bank")
    other = _model(saved)
    assert set(arm.state_dict()) == set(other.state_dict())
    state = other.state_dict()
    before = copy.deepcopy(arm.state_dict())
    next(iter(state.values())).fill_(123)
    with pytest.raises(ValueError, match="objbank_mode"):
        gh.additive_load_donor_model(arm, state, expect_same_arm=True)
    with pytest.raises(ValueError, match="objbank_mode"):
        gh.additive_load_donor_model(arm, state, expect_same_arm=True, saved_objbank_mode=saved)
    _exact(arm.state_dict(), before)
    report = gh.additive_load_donor_model(arm, before, expect_same_arm=True, saved_objbank_mode=" A1B ")
    assert report["same_arm_resume"]


def test_61_legacy_graft_requires_origin_and_preserves_schedule():
    parser = argparse.ArgumentParser()
    gh.add_graft_arguments(parser)
    args = parser.parse_args(["--fork-allow-graft", "--graft-origin", "179817",
                              "--graft-phase1-freeze-steps", "600", "--graft-cooldown-steps", "600"])
    args.min_lr_ratio = 1 / 30
    # Restarting the schedule at the checkpoint would freeze the donor again.
    restarted = gh.make_graft_schedule(args, 180500, 183817, False)
    assert restarted.compute_step_factors(180501)["phase"] == "phase1_frozen_warmup"
    kw = dict(fork_step=180500, allow_graft=True, has_graft_opt=True, same_seed=True)
    resolve = train_vos._resolve_fork_training_state
    with pytest.raises(ValueError, match="graft_origin.*--graft-origin"):
        resolve({}, origin_override=None, **kw)
    for bad in (-1, 180501, 1.5, True):
        with pytest.raises(ValueError, match="graft_origin"):
            resolve({"graft_origin": bad}, origin_override=None, **kw)
    for saved, override in (({}, args.graft_origin), ({"graft_origin": 179817}, None)):
        origin, _ = resolve(saved, origin_override=override, **kw)
        schedule = gh.make_graft_schedule(args, origin, 183817, False)
        assert schedule.compute_step_factors(180501)["phase"] == "phase2_coadapt"


def test_62_same_seed_new_graft_starts_fresh_carry():
    def stream(mode):
        return gh.SequentialTrainingChunks(_Recording(), rank=0, seed=77, mode=mode, fraction=.5, chunks=3)

    donor = stream("none")
    assert not donor.begin_step(1)
    donor.finish_step(False)
    blob = {"sequential_chunks": donor.state_dict()}
    arm = stream("pos_bank")
    with pytest.raises(ValueError, match="configuration mismatch"):
        arm.load_state_dict(blob["sequential_chunks"])
    kw = dict(fork_step=179817, same_seed=True, origin_override=None)
    resolve = train_vos._resolve_fork_training_state
    origin, carry = resolve(blob, allow_graft=True, has_graft_opt=False, **kw)
    assert origin == 179817 and carry is None
    assert not arm.begin_step(1)
    arm.finish_step(False)
    for mode, graft in (("pos_bank", True), ("none", False)):
        blob = {"sequential_chunks": (arm if graft else donor).state_dict(), "graft_origin": 179000}
        _, carry = resolve(blob, allow_graft=graft, has_graft_opt=graft, **kw)
        restored = stream(mode)
        restored.load_state_dict(carry)
        assert restored.cursor == 1


@pytest.mark.parametrize("fg", [False, True])
def test_64_infinite_raw_mask_logits_in_active_slice(fg):
    bad, good = (math.inf, 12.) if fg else (-math.inf, -12.)
    state = _write([0., good, bad, bad], n=2, fg=fg)
    assert state.global_frame_step.item() == 2
    assert not (state.recent_valid.any() or state.long_valid.any() or state.prov_neg_valid.any() or state.drm_valid.any())
    clean = _write([bad, bad, good, good], n=2, fg=fg)
    assert (clean.recent_valid if fg else clean.drm_valid).any()


@pytest.mark.parametrize("opt_cls", [torch.optim.Adam, torch.optim.AdamW, CautiousAdamW, gh.GraftAdamW])
@pytest.mark.parametrize("key", ["step", "exp_avg_sq", "max_exp_avg_sq"])
def test_65_step_and_second_moment_preflight(opt_cls, key):
    model = nn.Linear(3, 2)
    optimizer = opt_cls(model.parameters())
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    manifest = gh.build_optimizer_identity_manifest(optimizer, model)

    def check(state):
        gh.validate_donor_optimizer_state_dict(
            optimizer, {"root": state}, current_manifest=manifest, donor_manifest=manifest,
        )

    valid = copy.deepcopy(optimizer.state_dict())
    if key == "max_exp_avg_sq":
        valid["state"][0][key] = valid["state"][0]["exp_avg_sq"].clone()
    check(valid)
    if key == "step":
        invalid = (None, math.nan, math.inf, -1, 1.25, True, torch.tensor(math.nan), torch.ones(2))
    else:
        invalid = [torch.full_like(model.weight, bad) for bad in (-100., math.inf, math.nan)]
    for bad in invalid:
        sd = copy.deepcopy(valid)
        if bad is None:
            del sd["state"][0][key]
        else:
            sd["state"][0][key] = bad
        with pytest.raises(ValueError, match=key):
            check(sd)
