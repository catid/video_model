"""PR-2I source boundaries, active upstream regressions and G61 integration."""
from contextlib import ExitStack
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import pytest
import torch

with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(Path(__file__).resolve().parents[4] / "cache/walnut_pr2k_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g61_pr2i_walnut_native_master_stack_and_cosine_sm103 as g

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tiny(mode="none", *, causal=False, cosine=False):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=4, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=causal, hyena_backend="pytorch", use_iter_corr_2pass=True,
        ic2_causal_proto=causal, mfbank_causal_best=True, objbank_v11_gates=mode == "pos_bank",
        objbank_cosine_attn=cosine, use_s4_occ_iou_head=True, vis_pre_head=True))


def run_upstream(mode, *, fixture=False):
    from second_opt.optimizers.common import CautiousAdamW
    assert g._source() == g._SIM / "src" and mode in ("none", "writer_aux_only", "pos_bank")
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = g._SIM / "tests"
    files = sorted(directory.glob("test_pr2[bcdefghi]_*.py"))
    assert len(files) == 9 and [x.stem for x in files[-2:]] == ["test_pr2i_eval_fixes", "test_pr2i_src_fixes"]
    plugins = []
    if fixture:
        # Only the PR-2I spec traversal uses this private input directory.
        # The test file is byte-identical, including all cleanroom assertions.
        local = g._FIXTURE / "tests/test_pr2i_src_fixes.py"
        assert local.read_bytes() == files[-1].read_bytes()
        files[-1] = local
    if fixture is True:
        from test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _LocalFork
        from test_g57_pr2h_walnut_native_master_stack_sm103 import _V269Inputs
        plugins = [_LocalFork(), _V269Inputs()]
    cosine = mode == "pos_bank"
    model = tiny(mode, cosine=cosine).eval()
    with g.install_pr2i_production_stack(model, CautiousAdamW(model.parameters()), enable_cosine=cosine) as lease:
        assert lease.active and lease.report["enable_bank"] is (mode != "none")
        assert (lease.cosine is not None) is cosine
        if cosine:
            assert lease.cosine.mid is model.mid_corr_block.objbank_mid
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=", *map(str, files)], plugins=plugins)
        assert lease.active
    assert not g.pr2i_production_status()["installed"]
    return rc


def _bank_slots(bank):
    return (bank.compute_finite_spherical_margin, bank.compute_objbank_writer_aux_loss,
            bank.RevisedTBank1MidBranch.forward, bank.DecoderCompIC2Branch.forward)


@pytest.fixture(autouse=True)
def clean():
    torch.manual_seed(6100)
    torch.set_num_threads(2)
    g.verify_pr2i_upstream_hashes()
    a, b, c, _ = g.g57._providers()
    bank, attn = a.bank, a.g46.attn

    def slots():
        return (*_bank_slots(bank), bank.update_object_bank_post_chunk,
                bank.RevisedTBank1MidBranch._safe_sink_cross_attention,
                attn._kv_provenance_fresh, attn._guard_causal_mask_tensor,
                attn.FlashAttention3D.forward, attn.FlashAttention3D._forward_from_qkv,
                g.g57.verify_walnut_upstream_hashes, g.g58.verify_pr2h_native_cosine_attn, g.g60._verify)

    before = slots()
    yield
    assert slots() == before
    assert not g.g57._BRIDGES and not g.g57._PENDING and not b._users
    for status in (g.pr2i_production_status, a.g51_status, a.g46.g46_status, a.g49.g49_status, c.g53_status):
        assert not status()["installed"]


def test_all_release_files_and_origin(monkeypatch):
    assert g._VERSION == "v2" and g._COMMIT == "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
    root = g._source()
    paths = g._sources_by_name(root)
    assert len(paths) == 102
    assert set(paths.values()) == {p for p in root.rglob("*") if p.suffix in (".py", ".cu")}
    assert g.verify_pr2i_upstream_hashes(g._COMMIT, allow_live_repo=True) == {
        k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    if root == g._SRC:
        assert g.verify_pr2i_upstream_hashes(allow_live_repo=False)
    else:
        with pytest.raises(RuntimeError, match="live"):
            g.verify_pr2i_upstream_hashes(allow_live_repo=False)
    with pytest.raises(ValueError):
        g.verify_pr2i_upstream_hashes("444dc2b")
    with pytest.raises(TypeError):
        g.verify_pr2i_upstream_hashes(allow_live_repo=1)
    monkeypatch.setattr(sys.modules[g._BANK], "__file__", str(paths["second_opt.train"]))
    with pytest.raises(RuntimeError, match="mixed"):
        g.verify_pr2i_upstream_hashes()


def test_single_byte_drift_during_lease(tmp_path):
    model = tiny("writer_aux_only")
    with g.install_pr2i_production_stack(model) as first:
        root = tmp_path / "src"
        shutil.copytree(g._source(), root)
        with patch.object(g, "_source", return_value=root):
            for name, path in g._sources_by_name(root).items():
                original = path.read_bytes()
                path.chmod(0o600)
                path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]) if original else b"x")
                with pytest.raises(RuntimeError, match="SHA-256") as failure:
                    g.install_pr2i_production_stack(model)
                assert name in str(failure.value)
                path.write_bytes(original)
            (root / "second_opt").chmod(0o700)
            (root / "second_opt/extra.py").touch()
            with pytest.raises(RuntimeError, match="unpinned"):
                g.verify_pr2i_upstream_hashes()
        assert first.active and g.pr2i_production_status()["refs"] == 1


@pytest.mark.parametrize("mode", ["none", "writer_aux_only", "pos_bank"])
def test_stack_preserves_native_bank_and_initialization(mode):
    from second_opt.vos import object_bank_v1 as bank, attention_3d
    cls = bank.RevisedTBank1MidBranch
    native = (_bank_slots(bank), attention_3d._kv_provenance_fresh, attention_3d._guard_causal_mask_tensor)
    cosine = mode == "pos_bank"
    model = tiny(mode, cosine=cosine).to(DEVICE)
    with g.install_pr2i_production_stack(model, enable_cosine=cosine) as lease:
        assert lease.active and lease.report["pin"] == g._DEFAULT_PIN
        assert native == (_bank_slots(bank), attention_3d._kv_provenance_fresh, attention_3d._guard_causal_mask_tensor)
        rng = torch.get_rng_state()
        writer = cls(32, d_bank=16, num_parts=4, mode="writer_aux_only")
        read = cls(32, d_bank=16, num_parts=4, mode="pos_bank", objbank_cosine_attn=True)
        assert torch.equal(rng, torch.get_rng_state())
        for name, weight in writer.named_parameters():
            assert torch.equal(weight, read.get_parameter(name))
        x = torch.randn(1, 4, 3, 64, 64, device=DEVICE)
        out = model(x, (x[:, 0, :1] > 0).float(), return_aux=True, update_objbank_state=mode != "none")
        assert (out.get("objbank_next_state") is not None) == cosine
        assert torch.isfinite(out["mask_logits"]).all()


def test_decoder_invalid_nan_prototype_has_finite_gradients():
    from second_opt.vos import object_bank_v1 as bank
    model = tiny("decoder_compic2").to(DEVICE)
    decoder = model.decoder.objbank_dec
    with torch.no_grad():
        decoder.w_mask_out.weight.normal_(std=.05)
    state = bank.make_empty_object_bank_state(
        1, mode="decoder_compic2", d_bank=16, num_parts=2, dec_comp_slots=1, device=DEVICE)
    state.dec_comp_protos[~state.dec_comp_valid] = float("nan")
    x = torch.randn(1, 4, 3, 64, 64, device=DEVICE)
    with g.install_pr2i_production_stack(model):
        out = model(x, (x[:, 0, :1] > 0).float(), objbank_state=state, return_aux=True)
        out["mask_logits"].square().mean().backward()
        assert decoder.s4_proj.weight.grad.count_nonzero() > 0
        bad = [name for name, p in model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad


@torch.no_grad()
def test_writer_aux_parity_with_g32_preinstalled():
    g51 = g.g57._providers()[0]
    g32 = g51.g35.g32
    native = _bank_slots(g51.bank)
    model = tiny("writer_aux_only").to(DEVICE).eval()
    x = torch.randn(1, 4, 3, 64, 64, device=DEVICE)
    prompt = (x[:, 0, :1] > 0).float()
    expected = model(x, prompt, return_aux=True)
    with ExitStack() as stack:
        g32.install_g32_pr2b_tbank1_amp_vram_and_stack()
        stack.callback(g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
        borrowed = _bank_slots(g51.bank)
        with g.install_pr2i_production_stack(model) as lease:
            out = model(x, prompt, return_aux=True)
            for key in ("mask_logits", "occ_logits"):
                assert torch.equal(out[key], expected[key])
            assert lease.active and _bank_slots(g51.bank) == native
        assert g32.g32_status()["active"] and _bank_slots(g51.bank) == borrowed


def test_negative_valid_frame_mask_with_g36_preinstalled():
    g51 = g.g57._providers()[0]
    bank, g36 = g51.bank, g51.g36
    native = _bank_slots(bank)
    logits = torch.zeros(1, 4, 1, 8, 8, device=DEVICE)
    aux = {"mid": {"admit_logit": logits.new_zeros(1, 4)}}
    with ExitStack() as stack:
        g36.install_g36_pr2e_master_stack()
        stack.callback(g36.uninstall_g36_pr2e_master_stack)
        borrowed = _bank_slots(bank)
        with g.install_pr2i_production_stack(tiny("writer_aux_only").to(DEVICE)) as lease:
            with pytest.raises(ValueError, match="valid_frame_mask must be non-negative"):
                bank.compute_objbank_writer_aux_loss(
                    aux, mask_logits=logits, target_masks=torch.ones_like(logits),
                    valid_frame_mask=logits.new_tensor([[-1., 1., 1., 1.]]))
            assert lease.active and _bank_slots(bank) == native
        assert g36.g36_status()["active"] and _bank_slots(bank) == borrowed


@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("m", [5, 19])
@pytest.mark.parametrize("edges", [True, False])
def test_cosine_exact_scale_derivative(amp, m, edges):
    from second_opt.vos import object_bank_v1 as bank
    mid = bank.RevisedTBank1MidBranch(d_in=128, d_bank=128, num_parts=4,
                                       mode="pos_bank", objbank_cosine_attn=True).to(DEVICE)
    fn = mid._safe_sink_cross_attention
    scale = mid.read_attn_log_scale
    if edges:
        with torch.no_grad():
            scale.copy_(torch.tensor([g._SCALE_MIN, g._SCALE_MAX, 2., g._SCALE_MAX + .01], device=DEVICE))
    q = torch.randn(2, 67, 128, device=DEVICE, requires_grad=True)
    k = torch.randn(2, m, 128, device=DEVICE)
    valid = torch.rand(2, m, device=DEVICE) > .2
    valid[0] = False
    k[~valid] = float("nan")
    roles, dy = torch.randn_like(k), torch.randn_like(q) / q.numel()
    keys = list(mid.state_dict())

    def read(call):
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=amp):
            out = call(q, k, roles, valid)
        return out, *torch.autograd.grad(out, (q, scale), dy)

    ref = read(fn)
    with g.install_pr2i_native_cosine_attn(mid) as lease:
        assert lease.active and scale is mid.read_attn_log_scale and list(mid.state_dict()) == keys
        assert mid._safe_sink_cross_attention.__func__ is g._read
        with pytest.raises(RuntimeError):
            g.install_pr2i_native_cosine_attn(mid)
        got = read(mid._safe_sink_cross_attention)
        assert torch.equal(got[2], ref[2])
        assert got[2].count_nonzero() == (1 if edges else 4) and got[2][2] != 0
        assert not got[0][0].count_nonzero() and not got[1][0].count_nonzero()
        torch.testing.assert_close(got[:2], ref[:2], atol=1e-5, rtol=1e-4)
    assert fn == mid._safe_sink_cross_attention
    lease.restore()
    lease.uninstall()


def test_optional_hook_rollback_and_reacquire():
    model = tiny("pos_bank", cosine=True)
    opts = dict(enable_cosine=True, enable_f4_smallobj_aux=True)
    with pytest.raises(ValueError, match="weight"):
        g.install_pr2i_production_stack(model, **opts, f4_weight=-1.)
    assert not g.pr2i_production_status()["active"]
    with g.install_pr2i_production_stack(model, **opts) as first:
        with g.install_pr2i_production_stack(model, **opts) as second:
            assert second.f4 is first.f4 and second.cosine is first.cosine
            assert g.pr2i_production_status()["refs"] == 2
            with pytest.raises(RuntimeError):
                g.install_pr2i_production_stack(model)
            first.uninstall()
            assert second.active and not first.active
            first.restore()
    assert not hasattr(model.decoder, "f4_writer_aux") and not second.cosine.active


def test_f4_and_native_strip():
    model = tiny("writer_aux_only").to(DEVICE)
    x = torch.randn(1, 4, 3, 64, 64, device=DEVICE)
    mask = torch.zeros_like(x[:, :, :1])
    mask[..., 5:8, 9:11] = 1.
    with g.install_pr2i_production_stack(model, enable_f4_smallobj_aux=True) as lease:
        out = model(x, mask[:, 0], return_aux=True, update_objbank_state=True)
        assert out["objbank_next_state"] is None and lease.f4.head.weight == .04
        loss, stats = lease.f4.compute_loss(out, mask)
        loss.backward()
        assert stats["small"].all() and 0 < lease.f4.head.writer_proj.weight.grad.norm() < torch.inf
        state = model.state_dict()
        clean = g.strip_objbank_state_dict(state)
        tiny().load_state_dict(clean, strict=True)
        assert len(state) > len(clean)
        checkpoint = g.strip_objbank_state_dict(dict(model_state_dict=state, ema_state_dict=state))
        assert checkpoint["model_state_dict"].keys() == checkpoint["ema_state_dict"].keys() == clean.keys()
    with g.install_pr2i_f4_smallobj_writer_aux(model, weight=.025) as aux:
        assert aux.active and aux.head.weight == .025


@pytest.mark.parametrize("long,g24", [(True, False), (True, True), (False, True)])
def test_trunk(long, g24):
    mode = "train_long_horizon" if long else "train_t16"
    with g.install_pr2i_production_stack(tiny(), mode=mode, enable_g24a1=g24) as stack:
        assert stack.active and stack.report["enable_g24a1"] == g24
        assert g.g57._providers()[2].g53_status()["active"] == long


@pytest.mark.parametrize("weight", [0., .10])
def test_stage3_preserves_kv_and_carry(weight):
    from second_opt.vos import attention_3d as attn
    teacher, student = tiny("writer_aux_only").to(DEVICE), tiny(causal=True).to(DEVICE)
    assert all(not b.mixer._kv_causal_eligible for b in teacher.blocks)
    assert all(b.mixer._kv_causal_eligible for b in student.blocks)
    x = torch.randn(1, 4, 3, 64, 64, device=DEVICE)
    target = x[:, :, :1] > 0
    native = attn._kv_provenance_fresh
    guards = []
    with ExitStack() as scope:
        def during(*args):
            check = attn._kv_provenance_fresh
            guards.append(check is native if DEVICE == "cpu" else getattr(check, "__wrapped__", None) is native)
        scope.enter_context(student.register_forward_pre_hook(during))
        a = scope.enter_context(g.build_pr2i_stage3_bridge(teacher, student, writer_aux_weight=weight))
        b = scope.enter_context(g.build_pr2i_stage3_bridge(teacher, student, writer_aux_weight=weight))
        assert a.writer_aux is b.writer_aux
        a.restore()
        out = b(x, target[:, 0].float(), target_masks=target)
        out.loss.backward()
        assert out.next_state is None and guards and all(guards) and b._capture is None
        assert all(p.grad is None for p in teacher.parameters())
        if weight:
            assert torch.equal(out.loss, out.kd_loss + weight*out.writer_aux_loss)
            assert b.writer_aux.writer_proj.weight.grad.norm() > 0
        else:
            assert b.writer_aux is None
        raw = torch.randn(1, 4, 2, 8, device=DEVICE)
        tag = attn._tag_kv_tensor(raw, geometry=((1, 2, 2), 0, 1, 0), layout="dense", compute_digest=False)
        assert native(tag, require_digest=False) and not native(tag, require_digest=True)
        tag = attn._tag_kv_tensor(raw, geometry=((1, 2, 2), 0, 1, 0), layout="dense")
        assert native(tag)
        raw.data.zero_()
        assert not native(tag)


def test_live_inputs():
    hashes = g.files_sha256()
    assert hashes.keys() == g._paths().keys()
    assert all(hashes[k] == v for k, v in g._PINS.items())
    for name in ("W4_v371", "C4_v371"):
        cfg = g._recipe(name)
        assert cfg["model_kwargs"]["objbank_mode"] == ("pos_bank" if name == "C4_v371" else "writer_aux_only")
        assert cfg["chunk_carry_len"] == "3"


def test_compiled_cosine_and_stage3():
    from second_opt.vos import object_bank_v1 as bank
    mid = bank.RevisedTBank1MidBranch(32, mode="pos_bank", d_bank=16, objbank_cosine_attn=True).to(DEVICE)
    with g.install_pr2i_native_cosine_attn(mid):
        fn = torch.compile(mid._safe_sink_cross_attention, backend="eager", fullgraph=True)
        q = torch.randn(1, 11, 16, device=DEVICE)
        k = torch.randn(1, 5, 16, device=DEVICE)
        valid = torch.ones(1, 5, dtype=torch.bool, device=DEVICE)
        out = fn(q, k, k, valid)
        out.sum().backward()
        assert mid.read_attn_log_scale.grad.norm() > 0
    x = torch.randn(1, 4, 3, 64, 64)
    teacher, student = tiny(), tiny(causal=True)
    with g.build_pr2i_stage3_bridge(teacher, student) as lease:
        bridge = torch.compile(lease, backend="eager", fullgraph=True)
        out = bridge(x, (x[:, 0, :1] > 0).float(), target_masks=x[:, :, :1] > 0)
        out.loss.backward()
        assert out.next_state is None and lease.writer_aux.writer_proj.weight.grad.norm() > 0


def test_long_horizon_and_bad_options():
    model = tiny("pos_bank")
    for kwargs in (dict(mode="unknown"), dict(mode="train_long_horizon"),
                   dict(enable_g46=False, enable_g24a1=True), dict(enable_bank=False),
                   dict(enable_cosine=True)):
        with pytest.raises(ValueError):
            g.install_pr2i_production_stack(model, **kwargs)
    for name in ("enable_g46", "enable_bank", "enable_g24a1", "enable_cosine", "enable_f4_smallobj_aux"):
        with pytest.raises(TypeError):
            g.install_pr2i_production_stack(model, **{name: 1})
    with g.install_pr2i_production_stack(model, enable_g46=False) as lease:
        assert lease.active
        with pytest.raises(RuntimeError):
            g.install_pr2i_production_stack(tiny())


def test_nested_kv_scope_and_byte_mutation():
    from second_opt.vos import attention_3d as attn
    native, guard = attn._kv_provenance_fresh, attn._guard_causal_mask_tensor
    raw = torch.randn(1, 4, 2, 8, device=DEVICE)
    args = dict(geometry=((1, 2, 2), 0, 1, 0), layout="dense")
    light = attn._tag_kv_tensor(raw, **args, compute_digest=False)
    strict = attn._tag_kv_tensor(raw, **args)
    with g._kv_scope():
        check = attn._kv_provenance_fresh
        assert attn._guard_causal_mask_tensor is guard
        with patch.object(attn, "_kv_digest_for_check", side_effect=AssertionError("unexpected digest")):
            assert check(light, require_digest=False)
            assert not check(light, require_digest=True)
            assert check(strict, enforce_compile_runtime=True, require_digest=False)
        with g._kv_scope(), g.g57._providers()[0]._WriterProbe() as probe:
            assert check is attn._kv_provenance_fresh and check(strict, require_digest=True)
        if raw.is_cuda:
            assert probe.scalars == probe.dynamic == 0
        raw.data.zero_()
        if raw.is_cuda:
            # Capture the real failing predicate without poisoning the device.
            with patch.object(torch, "_assert_async") as gate:
                check(strict)
                gate.assert_called_once()
                assert not gate.call_args.args[0]
        else:
            assert not check(strict)
    assert attn._kv_provenance_fresh is native and not native(strict)


def test_pairing_checks_exact_inputs_and_exposes_loss_drift():
    params = torch.tensor([1., 2.], dtype=torch.bfloat16, device=DEVICE)
    digest = g._tensor_digest([("weight", params)])
    base = dict(source_digest="abc", gpu="GB300", seed=1414, hw=1024, frames=16, mbs=2, ga=2,
                writer_aux_weight=.1, model_init_sha256=digest, clips_sha256=digest,
                parameters=2, graft_tensors=1, spec="W4", fast_stack=["g1"], optimizer="opt",
                preset="w4", median_ms_per_step=10., peak_alloc_GiB=12., warmup_and_measured_losses=[1., 2.])
    prod = dict(base, warmup_and_measured_losses=[1.00001, 2.01], median_ms_per_step=8.)
    rows = dict(baseline=base, production=prod)
    delta = g._compare("W4_v371", rows)
    assert not delta["step0_loss_exact"] and delta["speedup"] == 1.25
    assert delta["loss_abs_deltas"] == pytest.approx([.00001, .01])
    params.view(torch.uint8)[0] ^= 1
    for name in ("model_init_sha256", "clips_sha256"):
        with pytest.raises(ValueError, match=name):
            g._compare("W4_v371", dict(rows, production=dict(prod, **{name: g._tensor_digest([("weight", params)])})))


def test_pr2k_replay_preserves_incoming_objbank_state():
    from second_opt.vos import graft_harness, object_bank_v1 as bank
    model = tiny("pos_bank", cosine=True).to(DEVICE)
    incoming = bank.make_empty_object_bank_state(1, mode="pos_bank", device=DEVICE)
    kw = dict(
        mode="pos_bank",
        mask_logits=torch.zeros(1, 2, 1, 8, 8, device=DEVICE),
        occ_logits=torch.zeros(1, 2, 1, device=DEVICE),
        mid_out={},
        dec_out=None,
        incoming_state=incoming,
    )
    with graft_harness.suppress_carry_staging_guard():
        native = bank.update_object_bank_post_chunk(**kw)
        with g.install_pr2i_production_stack(model, enable_cosine=True):
            installed = bank.update_object_bank_post_chunk(**kw)
    assert native is not None and installed is not None and installed is not incoming
    assert torch.equal(installed.global_frame_step, native.global_frame_step)


def test_pr2k_writer_zero_scalar_sync_and_exact_parity():
    from torch.utils._python_dispatch import TorchDispatchMode
    from second_opt.vos import object_bank_v1 as bank

    class ScalarSyncCounter(TorchDispatchMode):
        def __init__(self):
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    gen = torch.Generator().manual_seed(2026)
    b, t, k, h, w, hp, wp, d = 2, 4, 1, 32, 32, 2, 2, 16
    rows = b * k
    anchor = bank._safe_l2_norm_fp32(torch.randn(rows, 1, d, generator=gen))
    parts = bank._safe_l2_norm_fp32(torch.randn(rows, 4, d, generator=gen))
    w_tok = anchor[:, :, None, None, :].expand(rows, t, hp, wp, d).clone()
    w_tok[0, 2, :, :, :] = -w_tok[0, 2, :, :, :]  # force opposing/different descriptor on row 0 frame 2
    w_tok[1, 1, 0, :, :] = 1.0
    w_tok[1, 1, 1, :, :] = -1.0  # cancelling descriptor on row 1 frame 1
    z_enc = parts[:, 0:1, None, None, :].expand(rows, t, hp, wp, d).clone()
    mask_logits = torch.full((b, t, k, h, w), -6.0)
    mask_logits[0, 1, 0, :8, :8] = 4.0
    mask_logits[0, 2, 0, :1, :2] = 4.0  # 2 px < min_fg_area_px=4
    mask_logits[0, 3, 0, :16, :16] = 4.0
    mask_logits[1, 1, 0, :, :] = 4.0  # uniform positive weight -> cancels w_tok[1, 1]
    mask_logits[1, 2, 0, :12, :12] = 4.0
    mask_logits[1, 3, 0, :, :] = -9.0  # empty mask
    occ_logits = torch.tensor([[[3.0], [3.0], [3.0], [3.0]], [[3.0], [3.0], [2.5], [-4.0]]])
    pred_iou = torch.tensor([[[0.9], [0.9], [0.85], [0.9]], [[0.9], [0.9], [0.8], [0.1]]])
    admit_prob = torch.full((rows, t), 0.9)
    s_pos_map = torch.full((rows, t, hp, wp), 0.8)
    s_pos_map[:, :, 1, 1] = 0.9
    mid_out = {
        "live_prompt_proto": anchor,
        "live_prompt_valid": torch.ones(rows, 1, dtype=torch.bool),
        "live_part_protos": parts,
        "live_part_valid": torch.ones(rows, 4, dtype=torch.bool),
        "writer_tok": w_tok,
        "z_enc": z_enc,
        "admit_prob": admit_prob,
        "s_pos_map": s_pos_map,
    }
    model = tiny("pos_bank", cosine=True)
    for mode, v11, part_ema in (
        ("pos_bank", False, False),
        ("pos_bank", True, True),
        ("pos_provisional_drm", False, False),
        ("pos_drm_presence", True, True),
        ("prompt_parts", False, False),
    ):
        kw = dict(
            mode=mode,
            incoming_state=None,
            mid_out=mid_out,
            dec_out=None,
            mask_logits=mask_logits,
            occ_logits=occ_logits,
            pred_iou=pred_iou,
            d_bank=d,
            num_parts=4,
            min_fg_area_px=4,
            enable_pos_bank_part_ema=part_ema,
            recent_q_thresh=0.45,
            long_q_thresh=0.55,
            objbank_v11_gates=v11,
        )
        native = bank.update_object_bank_post_chunk(**kw)
        with g.install_pr2i_production_stack(model, enable_cosine=True):
            counter = ScalarSyncCounter()
            with counter:
                fast = bank.update_object_bank_post_chunk(**kw)
        assert counter.count == 0, f"expected 0 scalar syncs for mode={mode} v11={v11}, got {counter.count}"
        for field in (
            "prompt_proto", "prompt_valid", "immutable_part_protos", "slow_part_protos", "part_valid",
            "recent_protos", "recent_qual", "recent_step", "recent_valid",
            "long_protos", "long_qual", "long_step", "long_valid",
            "prov_neg_protos", "prov_neg_count", "prov_neg_age", "prov_neg_centroid", "prov_neg_valid",
            "drm_protos", "drm_strength", "drm_age", "drm_valid",
            "global_frame_step", "occ_streak", "absence_streak", "steps_since_trusted_write",
        ):
            ref_val = getattr(native, field)
            got_val = getattr(fast, field)
            assert (ref_val is None) == (got_val is None), f"None mismatch on {mode}/{field}"
            if isinstance(ref_val, torch.Tensor):
                if ref_val.is_floating_point():
                    assert torch.allclose(got_val, ref_val, atol=1e-6, rtol=1e-6), (
                        f"float mismatch on {mode} v11={v11} {field}: max={(got_val - ref_val).abs().max().item()}"
                    )
                else:
                    assert torch.equal(got_val, ref_val), f"exact mismatch on {mode} v11={v11} {field}: {got_val} != {ref_val}"


def test_atomic_sim_creation_and_pr2k_hashes(tmp_path, monkeypatch):
    import os
    import shutil
    src_root = tmp_path / "src_root"
    for name in ("src", "scripts", "tests", "results_vos"):
        shutil.copytree(g._SRC.parent / name, src_root / name)
    shutil.copyfile(g._SRC.parent / "pyproject.toml", src_root / "pyproject.toml")
    sim = tmp_path / "sim_live"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(g, "_SRC", src_root / "src")
    monkeypatch.setattr(g, "_SIM", sim)
    monkeypatch.setattr(g, "_WORK", work)
    old_path = list(sys.path)
    old_env = os.environ.copy()
    try:
        g._environment()
        assert (sim / ".sim_src_sha").exists()
        first_sha = (sim / ".sim_src_sha").read_text().strip()
        # Mutate a non-__init__ file in src_root and verify _environment() detects staleness and rebuilds
        target = src_root / "src/second_opt/vos/data.py"
        if not target.exists():
            target = next((src_root / "src").rglob("*.py"))
        target.write_text(target.read_text() + "\n# stale-check\n")
        g._environment()
        second_sha = (sim / ".sim_src_sha").read_text().strip()
        assert second_sha != first_sha
        assert len(g._PR2I) == 102
        assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns
    finally:
        sys.path[:] = old_path
        os.environ.clear()
        os.environ.update(old_env)
