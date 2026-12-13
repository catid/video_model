"""Writer and integration gates for the pinned PR-2G release."""
import copy
import json
import math
import os
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import g51_pr2g_v11_bank_writer_and_master_stack_sm103 as g


_DONOR = Path("/home/catid/second/results_vos/flagship_v3_p2a_b1_1024_native/"
              "flagship_v3_p2a_b1_1024_native/fork_step179817")


class _LocalFork:
    """Optional test data for a mirror without the external v294 donor.

    Only redirect the absolute donor path during the spec test. Keep the
    launcher, argument parser, manifest validator and all assertions intact.
    This checks the file format and schedule. The donor weights remain unverified.
    """
    @pytest.fixture(autouse=True)
    def provide_fork(self, request, tmp_path):
        if request.node.name != "test_pr2g_matched_4k_v294_screen_specs_parity":
            yield
            return
        from second_opt.vos import graft_harness as gh, train_vos
        root = tmp_path / _DONOR.name
        step = int(_DONOR.name.removeprefix("fork_step"))
        ctx = SimpleNamespace(rank=0, world_size=8, is_main=True, is_distributed=False)

        def shard(gen, rank=0):
            return dict(rank=rank, world_size=8, fork_gen_id=gen, fork_step=step)

        def payloads(gen):
            for rank in range(1, 8):
                train_vos._fork_atomic_torch_save(shard(gen, rank), root / "gens" / gen / f"rank{rank}.pt")
            meta = dict(format_version=1, world_size=8, fork_gen_id=gen, fork_step=step,
                        model_preset="fixture_linear")
            return dict(model_state_dict=torch.nn.Linear(2, 1).state_dict(), meta=meta, fork_gen_id=gen), meta

        train_vos._save_fork_generation_collective(root, step, ctx, build_rank0_payloads=payloads,
                                                   build_rank_payload=shard)
        for rank in range(8):
            gh.load_fork_blobs_cpu(root, expected_world_size=8, rank=rank, weights_only=True)

        def resolve(*args):
            path = Path(*args)
            return root if path == _DONOR else path

        with patch.object(gh, "Path", resolve):
            yield


def _regression(arm, *, fixture=False):
    from second_opt.optimizers.common import CautiousAdamW

    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = g._SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model

    files = sorted(directory.glob("test_pr2[bcdefg]_*.py"))
    assert len(files) == 6
    banked = arm == g._ARMS[1]
    model = _model("pos_bank" if banked else "none")
    if banked:
        model = g.g46.models.CorrHyena4DV3(replace(model.config, objbank_v11_gates=True)).eval()
    with g.install_pr2g_master_stack(model, CautiousAdamW(model.parameters()), enable_bank=banked) as lease:
        assert lease.active and g.g46.g46_status()["active"]
        rc = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider",
                          "-k", "not test_v269_specs", *map(str, files)],
                         plugins=[_LocalFork()] if fixture else [])
        assert lease.active and g.g46.g46_status()["active"]
        return rc


ob = g.bank
PR2G = ob is not None and Path(ob.__file__).resolve().parents[2] == g._SRC
pinned = pytest.mark.skipif(not PR2G, reason="requires PR-2G v6")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def evidence():
    report = dict(state={}, causal={}, ddp={}, opcheck={}, fullgraph={}, bank_item_syncs=0)
    yield report
    path = os.environ.get("G51_GPU_REPORT")
    if path:
        assert DEVICE == "cuda"
        report["gpu"] = g.g42._gpu()
        report["ptx"] = g._device_ptx()
        Path(path).write_text(json.dumps(report, allow_nan=False))


@pytest.fixture(autouse=True)
def reset():
    torch.manual_seed(5101)
    try:
        yield
    finally:
        g.uninstall_pr2g_master_stack()


def _state(actual, expected, errors=None):
    assert type(actual) is type(expected)
    for field in fields(expected):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        if torch.is_tensor(b):
            assert not a.requires_grad and a.shape == b.shape and a.dtype == b.dtype
            torch.testing.assert_close(a, b, rtol=0, atol=1e-6 if b.is_floating_point() else 0,
                                       msg=lambda msg: field.name + " " + msg)
            diff = (a - b).abs().max().item() if b.is_floating_point() and a.numel() else 0
        else:
            assert a == b
            diff = 0
        if errors is not None:
            errors[field.name] = max(errors.get(field.name, 0), diff)


class NoHost(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func not in (torch.ops.aten._local_scalar_dense.default, torch.ops.aten.nonzero.default,
                            torch.ops.aten.masked_select.default, torch.ops.aten.item.default)
        return func(*args, **(kwargs or {}))


def _case(mode="pos_drm_presence", v11=True, *, n=None, d=128, steps=6, scale=1):
    b, k, h, w = 2, 2, 7, 9
    rows = b*k
    dec = mode == "decoder_compic2"
    d = 48 if dec else d
    eye = torch.eye(d, device=DEVICE)
    mask = torch.full((b, steps, k, h, w), -24., device=DEVICE)
    mask[..., 3, 4] = 4.
    z = eye[0].expand(rows, steps, h, w, d).clone()
    z[:, :, 0, 0] = eye[1]
    z[:, :, 1, 2] = eye[2]
    scores = torch.zeros_like(z[..., 0])
    scores[..., 0, 0] = .9
    scores[..., 1, 2] = .75
    for i in range(1, steps):
        z[1, i, 3, 4] = .65 * eye[0] + .76 * eye[3 + i % 4]
    z[2] = torch.randn_like(z[2])
    mask[1, 1, 0] = -100.
    mask[1, -1, 1] = torch.inf
    occ = torch.full((b, steps, k), 2.5, device=DEVICE)
    occ[1, 1, 1] = torch.nan
    iou = torch.full_like(occ, .9)
    iou[0, 1, 1] = .25
    admit = torch.full((rows, steps), .9, device=DEVICE)
    admit[1, -1] = .30
    valid = torch.ones((rows, 1), dtype=torch.bool, device=DEVICE)
    valid[3] = False
    out = dict(writer_tok=z, z_enc=z, s_pos_map=scores, live_prompt_proto=eye[0].expand(rows, 1, d),
               live_prompt_valid=valid, live_part_protos=eye[0].expand(rows, 2, d),
               live_part_valid=valid.expand(-1, 2), admit_prob=admit)
    return dict(mode=mode, incoming_state=None, mid_out=None if dec else out, dec_out=out if dec else None,
                mask_logits=mask.repeat_interleave(scale, -2).repeat_interleave(scale, -1),
                occ_logits=occ, pred_iou=iou, num_parts=2, d_bank=d, objbank_v11_gates=v11,
                recent_slots=2, long_slots=2, prov_neg_slots=2, drm_slots=2, min_long_gap=1,
                objbank_update_last_n=n)


@pinned
@pytest.mark.parametrize("mode", ("prompt_parts", "pos_bank", "pos_provisional_drm", "pos_drm_presence",
                                  "decoder_compic2"))
@pytest.mark.parametrize("v11", (False, True))
def test_all_fields(mode, v11, evidence):
    kw = _case(mode, v11, scale=16 if mode == "pos_bank" else 1)
    errors = evidence["state"][f"{mode}_{'v11' if v11 else 'v10'}"] = {}
    native = ob.update_object_bank_post_chunk
    # Reference calls run without provider overrides.
    expected, cases = [], []
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        for n in (0, 1, None, 3):
            kw["objbank_update_last_n"] = n
            cases.append(kw.copy())
            expected.append(native(**kw))
            kw["incoming_state"] = expected[-1]
        with g.install_pr2g_master_stack(enable_bank=True):
            state = None
            for case, ref in zip(cases, expected):
                before = copy.deepcopy(state)
                case["incoming_state"] = state
                with NoHost():
                    result = ob.update_object_bank_post_chunk(**case)
                _state(result, ref, errors)
                if state is not None:
                    _state(state, before)
                    from second_opt.vos.graft_harness import collect_tensor_storage_ptrs as storage
                    assert not storage(state).intersection(storage(result))
                state = result
    if mode in g._DRM:
        assert state.drm_valid[0].any()
    assert len(errors) == len(fields(ob.ObjectBankState))


@pinned
@pytest.mark.parametrize("v11", (False, True))
@pytest.mark.parametrize("width", (0, 1, 9))
def test_slot_limits_and_replay(v11, width):
    from second_opt.vos import graft_harness as gh
    kw = _case(v11=v11, d=13, n=2)
    kw.update(recent_slots=width, long_slots=width, prov_neg_slots=width, drm_slots=width,
              drm_decay=.81, min_confirm_obs=4)
    old = kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    old.prov_neg_valid.fill_(True)
    old.prov_neg_age.fill_(12)
    old.prov_neg_centroid.fill_(1.)
    old.drm_valid.fill_(True)
    old.drm_strength.fill_(.16)
    old.drm_age.fill_(3)
    expected = ob.update_object_bank_post_chunk(**kw)
    with NoHost():
        actual = g.update_object_bank_post_chunk(**kw)
        with gh.suppress_carry_staging_guard():
            replay = g.update_object_bank_post_chunk(**kw)
    _state(actual, expected)
    _state(replay, old)
    assert gh.collect_tensor_storage_ptrs(replay).intersection(gh.collect_tensor_storage_ptrs(old)) <= {0}
    with pytest.raises(ValueError, match="prompt"):
        g.update_object_bank_post_chunk(**dict(kw, objbank_update_last_n=6))


@pinned
@pytest.mark.parametrize("v11", (False, True))
def test_purge_equality_and_resume(v11):
    kw = _case(v11=v11, n=0)
    old = kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    old.long_valid[:, 0] = True
    old.long_protos[:, 0, 1] = 1.
    for name in ("prov_neg", "drm"):
        getattr(old, name + "_valid").fill_(True)
        getattr(old, name + "_protos")[:, 0, 1] = .72
        getattr(old, name + "_protos")[:, 1, 1] = .7199
        getattr(old, name + "_age").fill_(7)
    old.prov_neg_count.fill_(2)
    old.prov_neg_centroid.fill_(.7)
    old.drm_strength.fill_(.8)
    got = g.update_object_bank_post_chunk(**kw)
    _state(got, ob.update_object_bank_post_chunk(**kw))
    assert not got.drm_valid[:, 0].any() and got.drm_valid[:, 1].all()
    assert not got.prov_neg_centroid[:, 0].any() and not got.drm_age[:, 0].any()
    old.long_valid.zero_()
    # Low anchor similarity still permits a recent write, and must cancel
    # both queues even when the traditional .45 recognition test fails.
    z = kw["mid_out"]["writer_tok"]
    vec = .4 * torch.eye(128, device=DEVICE)[0] + math.sqrt(.84) * torch.eye(128, device=DEVICE)[1]
    z[0, -1] = vec
    kw["mid_out"]["s_pos_map"].zero_()
    old.prov_neg_protos[0, 0] = old.drm_protos[0, 0] = vec
    kw["objbank_update_last_n"] = 1
    got = g.update_object_bank_post_chunk(**kw)
    _state(got, ob.update_object_bank_post_chunk(**kw))
    assert got.recent_valid[0, -1] and not got.prov_neg_valid[0, 0] and not got.drm_valid[0, 0]


@pinned
def test_admit_prob_required_only_for_temporal_writer():
    for mode in ("prompt_parts", "decoder_compic2", "pos_bank"):
        kw = _case(mode, n=2)
        out = kw["mid_out"] if kw["mid_out"] is not None else kw["dec_out"]
        del out["admit_prob"]
        if mode == "pos_bank":
            with pytest.raises(KeyError, match="admit_prob"):
                g.update_object_bank_post_chunk(**kw)
        else:
            _state(g.update_object_bank_post_chunk(**kw), ob.update_object_bank_post_chunk(**kw))


@pinned
def test_lifecycle_and_pins(monkeypatch):
    before = (ob.update_object_bank_post_chunk, ob.RevisedTBank1MidBranch.forward,
              g.g46.models.VOSHybridBlock._run_norm1_qkv_pending, g.g46.attn.FlashAttention3D.forward)
    assert g._verify()["module"] == g.files_sha256()["module"]
    with monkeypatch.context() as change:
        change.setitem(g._PINS, "attention_3d", "invalid")
        with pytest.raises(RuntimeError, match="attention_3d"):
            g.install_pr2g_master_stack(enable_bank=True)
    for banked in (False, True):
        for fast in (False, True):
            with g.install_pr2g_master_stack(enable_bank=banked, enable_g46=fast) as a:
                with g.install_pr2g_master_stack(enable_bank=banked, enable_g46=fast) as b:
                    assert a.active and b.active and g.g51_status()["refs"] == 2
                    assert g.g46.g46_status()["active"] == fast
                    assert (ob.update_object_bank_post_chunk is g.update_object_bank_post_chunk) == banked
                    with pytest.raises(RuntimeError):
                        g.install_pr2g_master_stack(enable_bank=not banked)
                assert not b.active and a.active
            assert not a.active and not g.g46.g46_status()["installed"]
            assert before == (ob.update_object_bank_post_chunk, ob.RevisedTBank1MidBranch.forward,
                              g.g46.models.VOSHybridBlock._run_norm1_qkv_pending, g.g46.attn.FlashAttention3D.forward)


@pinned
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("borrowed", (False, True))
def test_g39_outlives_g51(fast, borrowed):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g49_pr2f_decoder_and_master_stack_sm103 import _bridge

    cls = g.g46.attn.FlashAttention3D
    original = cls.forward, cls._forward_from_qkv
    with ExitStack() as live:
        parent = g.g49.install_pr2f_master_stack(enable_bank=True) if borrowed else nullcontext()
        with parent, g.install_pr2g_master_stack(enable_bank=True, enable_g46=fast) as master:
            bridge = live.enter_context(_bridge())
            hooks = cls.forward, cls._forward_from_qkv
            assert master.active
        assert not g.g49.g49_status()["installed"] and not bridge._closed
        # A permissive tensor selects G29's dense mask path on PR-2G.
        # Only the surviving student shims can restrict future frames.
        x = torch.randn(1, 4, 2, 2, 64, requires_grad=True)
        y = bridge.student.blocks[0].mixer(x, attn_mask=torch.ones(16, 16, dtype=torch.bool))
        for end in range(1, 4):
            dx, = torch.autograd.grad(y[:, :end].square().sum(), x, retain_graph=True)
            assert dx.isfinite().all() and dx[:, :end].count_nonzero() > 0
            assert dx[:, end:].count_nonzero() == 0
        assert (cls.forward, cls._forward_from_qkv) == hooks
    assert (cls.forward, cls._forward_from_qkv) == original


@pinned
@pytest.mark.parametrize("fast", (False, True))
@pytest.mark.parametrize("early", ("g49", "g35", "g36_then_g35"))
def test_out_of_order_teardown(fast, early):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as trunk

    def slots():
        return (g.g35.g32._update_object_bank_post_chunk, trunk._require_causal_mask, g.g35.g32._negative_step_pr2c,
                g.g35._update_object_bank_post_chunk, ob.update_object_bank_post_chunk,
                ob.RevisedTBank1MidBranch.forward)

    original = slots()
    with g.install_pr2g_master_stack(enable_bank=True, enable_g46=fast) as master:
        assert master.active and slots()[0] is g._update_object_bank_post_chunk
        if early == "g49":
            g.g49.uninstall_pr2f_master_stack()
            assert slots() == original
        else:
            if early == "g36_then_g35":
                g.g36.uninstall_g36_pr2e_master_stack()
            g.g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
        assert not master.active and not g.g35.g35_status()["installed"]
    assert slots() == original
    with g.install_pr2g_master_stack(enable_bank=True, enable_g46=fast) as fresh:
        assert fresh.active
    assert slots() == original


@pinned
@pytest.mark.parametrize("wave", ("G24", "G26-A", "G26-B", "G26-C", "G26-C-router"))
def test_reject_preinstalled_trunk_without_g46(wave):
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as g26c

    model = VideoGroupedMoE(32, 2, 8, 2, 16, 32, score="sigmoid", stabilize_v2=True)
    with ExitStack() as leases:
        if wave == "G24":
            g.g46.g24.patch_g24_hyena64_tc_fft()
            leases.callback(g.g46.g24.unpatch_g24_hyena64_tc_fft)
        elif wave == "G26-A":
            leases.enter_context(g.g46.g26a.install_g26a(model))
        elif wave == "G26-B":
            leases.enter_context(g.g46.g26b.install_g26b())
        else:
            leases.enter_context(g26c.install_g26c(model, enable_dau_dswiglu=wave == "G26-C"))
        with pytest.raises(RuntimeError, match=wave.removesuffix("-router") + " already installed"):
            g.install_pr2g_master_stack(model, enable_g46=False)
        assert not g.g51_status()["installed"] and not g.g49.g49_status()["installed"]


@pinned
def test_causal_mask_requires_verified_geometry():
    from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as trunk

    module = SimpleNamespace(is_causal=True, asym_kv_stride=2)
    kwargs = dict(thw=(3, 3, 5), n_prefix_tokens=2)
    lq, lkv = 2 + 3 * 15, 2 + 15 + 2 * 6
    k = torch.empty(1, lkv, 8)
    with g.install_pr2g_master_stack(enable_bank=True):
        require = trunk._require_causal_mask
        require(module, lq, lkv, kwargs)
        require(module, lq, lkv + 2, dict(kwargs, packed_topk=True))
        for q, kv, opts in ((lq, lkv, dict(kwargs, external_kv=(k, k))),
                            (lq, lkv + 1, kwargs), (lq - 1, lkv, kwargs)):
            with pytest.raises(ValueError, match="explicit causal attn_mask"):
                require(module, q, kv, opts)
            require(module, q, kv, dict(opts, attn_mask=torch.ones(q, kv, dtype=torch.bool)))
        with pytest.raises(ValueError, match="geometry.*explicit causal attn_mask"):
            require(module, lq, lkv, dict(external_kv=(k, k), attn_mask=torch.ones(1, lkv)))


def test_source_boundary():
    assert g._VERSION == "v2"
    if PR2G:
        assert g.g46._VERSION == "v3"
        assert g._verify()["bank"] == g._PINS["bank"]
    else:
        with pytest.raises(RuntimeError, match="PR-2G"):
            g.install_pr2g_master_stack(enable_bank=False)


@pytest.mark.parametrize("v11", (False, True))
def test_admission(v11, evidence):
    x = torch.tensor([.35, .4, .42, .48, .50, .55, .6, .70, .75, 1.], device=DEVICE)
    one = torch.ones_like(x)
    ok = one.bool()
    args = (x, one, one, one, ok, ok, ok, v11)
    tick, recent, long, protect, q = g._admit(*args)
    assert torch.equal(recent, x.double() >= (.55 if v11 else .48))
    assert torch.equal(long, x.double() >= (.70 if v11 else .58))
    assert torch.equal(protect, recent)
    assert torch.equal(q, .4 * x.double() + .35 + .25)
    result = torch.library.opcheck(g._admit, args)
    assert set(result.values()) == {"SUCCESS"}
    evidence["opcheck"]["admit_" + str(v11)] = result


@pytest.mark.parametrize("op", ("halo", "support"))
def test_pixels(op, evidence):
    x = torch.randn(3, 48, 80, device=DEVICE)
    if op == "halo":
        hard = torch.zeros_like(x)
        hard[:, 2, 3] = 1./256
        hard[0, -1, -1] = 1.
        args = (hard, x.sigmoid(), torch.rand_like(x))
        fn = g._halo
    else:
        x[2, 4, 1] = -torch.inf
        args = (x,)
        fn = g._support
    result = torch.library.opcheck(fn, args)
    assert set(result.values()) == {"SUCCESS"}
    evidence["opcheck"][op] = result
    expected = fn(*(t.cpu() for t in args))
    got = torch.compile(fn, fullgraph=True, backend="aot_eager")(*args)
    if op == "halo":
        assert torch.equal(got.cpu(), expected)
        assert not got[:, :5, 1:6].any()
    else:
        assert all(torch.equal(a.cpu(), b) for a, b in zip(got, expected))


@pinned
@pytest.mark.parametrize("v11", (False, True))
def test_fullgraph(v11, evidence):
    kw = _case(v11=v11, n=1, d=16)
    kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    expected = ob.update_object_bank_post_chunk(**kw)
    with g.install_pr2g_master_stack(enable_bank=True):
        compiled = torch.compile(ob.update_object_bank_post_chunk, fullgraph=True, backend="eager")
        _state(compiled(**kw), expected)
        from second_opt.vos.graft_harness import suppress_carry_staging_guard
        with suppress_carry_staging_guard():
            _state(compiled(**kw), kw["incoming_state"])
    evidence["fullgraph"][str(v11)] = True


@pinned
def test_ufv3_91(evidence):
    head = ob.DecoupledPresenceHead(32, hidden_dim=16).to(DEVICE).train()
    tap = torch.randn(2, 3, 2, 2, 32, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
    occ = torch.zeros(2, 3, 1, device=DEVICE)
    seen = []

    def check(module, args, output):
        seen.append((args[0].dtype, output.dtype, torch.is_autocast_enabled(DEVICE)))

    with g.install_pr2g_master_stack(head, enable_bank=True), head.tap_proj.register_forward_hook(check):
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            out = head(taps=[tap], f8=None, f4=None, logits_full=occ, occ_logits=occ, prompt_mask=None,
                       B=2, K=1, T=3, out_hw=(32, 32))
        out["aux_presence_logit"].square().mean().backward()
        assert seen and set(seen) == {(torch.float32, torch.float32, False)}
        assert torch.isfinite(tap.grad).all() and head.tap_proj.weight.grad.norm() > 0
    evidence["tap_proj"] = "fp32"


@pinned
@pytest.mark.parametrize("banked", (True, False))
@pytest.mark.parametrize("fast", (False, True))
def test_causal(banked, fast, evidence):
    block = g.g46.models.VOSHybridBlock(
        128, 256, "A", (4, 2, 2), head_dim=128, use_3d_rope=False, rope_mode="none",
        causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1, asym_kv_topk_k=3,
        hyena_backend="pytorch", use_value_resid=True, asym_kv_v0_resid_mode="exact_gather",
    ).to(DEVICE).eval()
    x = torch.randn(1, 4, 2, 2, 128, device=DEVICE, requires_grad=True)

    def packed(value):
        _, (k, v) = block.mixer(value, is_causal=True, salience_map=value[..., 0], return_kv=True)
        assert k._topk_geometry == v._topk_geometry == ((4, 2, 2), 0, 2, 3)
        return block.mixer(value, external_kv=(k.clone(), v.clone()), is_causal=True)

    ref = packed(x)
    rows = []
    with g.install_pr2g_master_stack(block, enable_bank=banked, enable_g46=fast):
        y = packed(x)
        assert torch.equal(y, ref)
        for end in range(1, 4):
            grad, = torch.autograd.grad(y[:, :end].square().sum(), x, retain_graph=True)
            assert grad[:, :end].abs().sum() > 0
            changed = x.detach().clone()
            changed[:, end:].normal_()
            delta = (packed(changed.requires_grad_())[:, :end] - y[:, :end]).abs().max().item()
            leak = grad[:, end:].abs().max().item()
            assert delta == leak == 0.
            rows.append(dict(cutoff=end, prefix_delta_max_abs=delta, future_grad_max_abs=leak))
    evidence["causal"][f"{g._ARMS[int(banked)]}_{g._VARIANTS[1+int(fast)]}"] = rows


@pinned
@pytest.mark.parametrize("mode", ("pos_bank", "pos_drm_presence"))
def test_static_ddp(mode, evidence):
    import torch.distributed as dist

    backend = "nccl" if DEVICE == "cuda" else "gloo"
    dist.init_process_group(backend, store=dist.HashStore(), rank=0, world_size=1)
    try:
        mid = ob.RevisedTBank1MidBranch(16, mode=mode, d_bank=16, num_parts=2, objbank_v11_gates=True).to(DEVICE)
        assert mid.prov_neg_weight == 0.
        with g.install_pr2g_master_stack(mid, enable_bank=True):
            ddp = torch.nn.parallel.DistributedDataParallel(mid, static_graph=True)
            x = torch.randn(2, 3, 3, 3, 16, device=DEVICE)
            state = None
            for step in range(3):
                ddp.zero_grad(set_to_none=True)
                out = ddp(x, torch.ones(2, 1, 6, 6, device=DEVICE), bank_state=state)
                (out["hidden_bank"].sum() + out["delta_x_bk"].sum()).backward()
                assert torch.isfinite(mid.encoder_proj.weight.grad).all()
                assert torch.isfinite(mid.role_pos.grad).all()
                if mid.enable_drm_bank:
                    assert torch.isfinite(mid.role_neg.grad).all()
                state = ob.update_object_bank_post_chunk(
                    mode=mode, incoming_state=state, mid_out=out, dec_out=None,
                    mask_logits=torch.ones(2, 3, 1, 6, 6, device=DEVICE),
                    occ_logits=torch.ones(2, 3, 1, device=DEVICE), d_bank=16, num_parts=2,
                    objbank_v11_gates=True)
                state.recent_valid[:, 0] = True
                state.drm_valid[:, 0] = True
                state.drm_strength[:, 0] = 1.
            evidence["ddp"][mode] = dict(backend=backend, static_graph=ddp.static_graph, steps=step+1,
                                         world_size=dist.get_world_size())
    finally:
        dist.destroy_process_group()


@pinned
@pytest.mark.parametrize("v11", (False, True))
def test_random_carry(v11, evidence):
    # Awkward widths, nonuniform masks, partial and overflowing queues, mixed
    # precision inputs and a non-contiguous streaming suffix.
    kw = _case(v11=v11, d=37, steps=9)
    mid = kw["mid_out"]
    mid["writer_tok"] = torch.randn(4, 9, 9, 7, 37, device=DEVICE).transpose(2, 3)
    mid["writer_tok"][..., 0] += .7
    mid["s_pos_map"].uniform_(-.5, 1.)
    mid["admit_prob"].uniform_(.25, 1.)
    kw["mask_logits"] = torch.randn(2, 9, 2, 17, 23, dtype=torch.bfloat16, device=DEVICE)
    kw["mask_logits"][..., 4:, 4:] -= 6
    kw["min_confirm_obs"] = 2
    errors = evidence["state"]["random_v11" if v11 else "random_v10"] = {}
    state = None
    for n in (8, 3, 5):
        kw["objbank_update_last_n"] = n
        kw["incoming_state"] = state
        ref = ob.update_object_bank_post_chunk(**kw)
        with NoHost():
            state = g.update_object_bank_post_chunk(**kw)
        _state(state, ref, errors)


@pinned
def test_reader_and_confirmation(evidence):
    kw = _case(n=1, d=16)
    mid = ob.RevisedTBank1MidBranch(16, mode=kw["mode"], d_bank=16, num_parts=2,
                                     objbank_v11_gates=True).to(DEVICE).eval()
    with g.install_pr2g_master_stack(mid, enable_bank=True), torch.no_grad():
        mid.w_out.weight.normal_()
        for count in range(1, 4):
            state = kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
            assert state.drm_valid[0].sum() == (count == 3)
            assert state.prov_neg_count[0, 0] == count % 3
            if count == 1:
                x = torch.randn(4, 3, 2, 2, 16, device=DEVICE)
                mask = torch.ones(4, 1, 4, 4, device=DEVICE)
                actual = mid(x, mask, bank_state=state)
                other = copy.deepcopy(state)
                other.prov_neg_valid.zero_()
                expected = mid(x, mask, bank_state=other)
                for k in ("delta_x_bk", "s_pos_map", "s_neg_map", "reid_margin_map"):
                    assert torch.equal(actual[k], expected[k])
                assert state.prov_neg_valid[0, 0]
        kw["mid_out"]["s_pos_map"].zero_()
        for override in (None, .83):
            decayed = ob.update_object_bank_post_chunk(**kw, drm_decay=override)
            assert decayed.drm_strength[0, 0].item() == pytest.approx(override or .90)
        evidence["confirmation"] = dict(min_confirm_obs=3, decay=.90, prov_neg_weight=mid.prov_neg_weight)


@pinned
def test_benchmark_spec_and_gates():
    h = g._harness()
    assert h.SRC == g._SRC and h.WORK == g._WORK
    assert (h.HW, h.T, h.MBS, h.GA, h.WARMUP, h.ITERS) == (1024, 16, 2, 2, 6, 6)
    assert not h.spec("a0_control").get("objbank_v11_gates")
    assert h.spec("a1b_pos_bank")["objbank_v11_gates"] is True


@pytest.mark.parametrize("arm", g._ARMS)
@pytest.mark.parametrize("fast", (False, True))
def test_loss_gates(arm, fast):
    base = dict(gpu="GB300", parameters=1, graft_tensors=int(arm == g._ARMS[1]), fast_stack=["walnut"],
                spec=g._SPECS[arm], source_digest="test", arm=arm, median_ms_per_step=10., peak_alloc_GiB=8.,
                warmup_and_measured_losses=[1.]*12)
    assert g._compare(base, dict(base, enable_g46=fast))["exact_loss"]
    later = dict(base, enable_g46=fast, warmup_and_measured_losses=[1., 1.0001] + [1.1]*10)
    if arm == g._ARMS[0] and not fast:
        with pytest.raises(ValueError, match="loss gate"):
            g._compare(base, later)
    else:
        assert not g._compare(base, later)["exact_loss"]
    for trace in ([1.01] + [1.]*11, [1., 1.001] + [1.]*10):
        with pytest.raises(ValueError, match="loss gate"):
            g._compare(base, dict(later, warmup_and_measured_losses=trace))


@pytest.mark.parametrize("v11", (True, False))
def test_denominator(v11):
    x = torch.randn(8, 2, device=DEVICE)
    mass = torch.rand(8, device=DEVICE) + (.25 if v11 else .001)
    ref = torch.stack([row / n for row, n in zip(x, mass.tolist())])
    with NoHost():
        result = g._divide_rows(x, mass)
    assert torch.equal(ref, result)


@pinned
def test_backward_adapter_scope():
    ga = g.g46.g26a
    before = ga._g26_bf16_norm1_asymkv_qkv_bwd
    with g.install_pr2g_master_stack(enable_bank=False) as handle:
        assert handle.active and ga._g26_bf16_norm1_asymkv_qkv_bwd is not before
        assert handle.report["qkv_bf16_rounding"]
    assert ga._g26_bf16_norm1_asymkv_qkv_bwd is before
    with g.install_pr2g_master_stack(enable_g46=False):
        assert ga._g26_bf16_norm1_asymkv_qkv_bwd is before
    # Unrelated geometries and optional gradients preserve the exact dispatch.
    values = (torch.empty(0),) * 12 + (2, 65544, 8, 16, 64, 64, 2, 1e-6) + (False,) * 9
    result = g._qkv_backward(lambda *args: args)(*values)
    assert result == values
