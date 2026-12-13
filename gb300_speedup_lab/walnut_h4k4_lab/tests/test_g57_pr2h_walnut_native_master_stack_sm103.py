"""G57 release boundaries, native branch parity and provider lifetimes."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import runpy
from types import SimpleNamespace
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g

SRC = g._source()


def run_upstream(arm, *, fixture=False):
    """Run unchanged local upstream suites with the named stack held throughout."""
    assert SRC == g._SIM / "src"
    g.verify_walnut_upstream_hashes("444dc2b")
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.models import CorrHyena4DV3

    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model

    files = sorted(directory.glob("test_pr2[bcdefgh]_*.py"))
    assert len(files) == 7 and files[-1].name == "test_pr2h_hardening.py"
    plugins = []
    if fixture:
        from test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _LocalFork
        plugins.append(_LocalFork())
        if fixture != "v294":
            plugins.append(_V269Inputs())
    assert arm in ("a0_control", "a1b_pos_bank")
    banked = arm == "a1b_pos_bank"
    model = _model("pos_bank" if banked else "none")
    if banked:
        model = CorrHyena4DV3(replace(model.config, objbank_v11_gates=True)).eval()
    with g.install_pr2h_production_stack(model, CautiousAdamW(model.parameters())) as lease:
        assert lease.active and lease.report["enable_bank"] is banked
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=",
                          *map(str, files)], plugins=plugins)
        assert lease.active
    assert not g.pr2h_production_status()["installed"]
    return rc


class _V269Inputs:
    """Supply external inputs for the one legacy test with absolute paths.

    Use the release's own launcher, parser, scheduler and manifest validator.
    These tiny fixtures exercise the format only, never donor weight quality.
    """
    @pytest.fixture(autouse=True)
    def inputs(self, request, tmp_path):
        if request.node.name != "test_v269_specs":
            yield
            return
        from second_opt.vos import graft_harness as gh, train_vos

        ctx = SimpleNamespace(rank=0, world_size=8, is_main=True, is_distributed=False)
        for step in (170900, 179817):
            root = tmp_path / f"fork_step{step}"

            def shard(gen, rank=0):
                return dict(rank=rank, world_size=8, fork_gen_id=gen, fork_step=step)

            def payloads(gen):
                for rank in range(1, 8):
                    train_vos._fork_atomic_torch_save(shard(gen, rank), root / "gens" / gen / f"rank{rank}.pt")
                meta = dict(format_version=1, world_size=8, fork_gen_id=gen, fork_step=step,
                            fork_total_steps=200000, wsd_decay_frac=.05, lr_schedule="wsd",
                            model_preset="corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a_2048_l8")
                return dict(model_state_dict=torch.nn.Linear(2, 1).state_dict(), meta=meta, fork_gen_id=gen), meta

            train_vos._save_fork_generation_collective(root, step, ctx, build_rank0_payloads=payloads,
                                                       build_rank_payload=shard)
            for rank in range(8):
                gh.load_fork_blobs_cpu(root, expected_world_size=8, rank=rank, weights_only=True)

        data = request.module.DATA
        files = {}
        for t in (8, 16):
            key = data / f"train_manifest_v17_t{t}_native1024_v269_hd3d.json"
            files[key] = tmp_path / key.name
            files[key].write_text(json.dumps(dict(version="v269-fixture", T=t, H=1024, W=1024,
                                                  shards=[dict(num_clips=2), dict(num_clips=3)], num_clips=5)))

        def redirect(*args):
            path = Path(*args)
            if path.is_absolute() and path.name in ("fork_step170900", "fork_step179817"):
                return tmp_path / path.name
            return path

        read = Path.read_text
        def launcher(path):
            assert Path(path) == data.parents[1] / "scripts/run_vos_study.py"
            return runpy.run_path(str(SRC.parent / "scripts/run_vos_study.py"))

        with (patch.object(request.module, "runpy", SimpleNamespace(run_path=launcher)),
              patch.object(gh, "Path", redirect),
              patch.object(Path, "read_text", lambda p, *a, **kw: read(files.get(p, p), *a, **kw))):
            yield


BANK = SRC / "second_opt/vos/object_bank_v1.py"
PIN = next((key for key, pins in g.UPSTREAM_PINS.items()
            if BANK.is_file() and pins[g._BANK] == g._sha(BANK)), None)
live = pytest.mark.skipif(not PIN, reason="requires PR-2G or PR-2H")
hardening = pytest.mark.skipif(PIN != g._DEFAULT_PIN, reason="requires PR-2H")


def tiny(mode="none", *, causal=False, t=4, **opts):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=t, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=causal, hyena_backend="pytorch", use_iter_corr_2pass=True,
        ic2_causal_proto=causal, mfbank_causal_best=True, objbank_v11_gates=mode == "pos_bank", **opts))


def sample():
    x = torch.randn(1, 4, 3, 64, 64)
    return x, (x[:, 0, :1] > 0).float()


def slots(a, b, c):
    t, bank = a.g46, a.bank
    return (a._verify, c._check_source, t._verify, a._update_object_bank_post_chunk,
            bank.update_object_bank_post_chunk, bank.compute_objbank_writer_aux_loss,
            bank.RevisedTBank1MidBranch.forward, bank.DecoderCompIC2Branch.forward,
            bank.DecoupledPresenceHead.forward, t.attn.FlashAttention3D.forward,
            t.attn.FlashAttention3D._forward_from_qkv, t.models.DecoderIterCorr2Pass.forward,
            t.models.VOSHybridBlock._run_norm1_qkv_pending, t.models._drop_path,
            t.g1._impl_pre_fft_btchw_saved_bwd, t.attn._s15_cudnn_fp8_exec_bwd,
            t.g26a._g26_bf16_norm1_asymkv_qkv_bwd, t.hyena_nd.nvsubq_fused_fftconv2d_btchw,
            c.ck._mf_bank_q2_bwd_impl, b.g39.LiveKDBridge.__init__, b.g39.LiveKDBridge._read_write)


@pytest.fixture
def native():
    g.verify_walnut_upstream_hashes()
    a, b, c, d = g._providers()
    before = slots(a, b, c)
    torch.manual_seed(57)
    try:
        yield a, b, c, d
    finally:
        leaked = g.pr2h_production_status()["installed"]
        g.uninstall_pr2h_production_stack()
        assert not leaked and not g._BRIDGES and not g._PENDING and not b._users
        assert not any(fn()["installed"] for fn in (a.g51_status, a.g46.g46_status, a.g49.g49_status, c.g53_status))
        assert slots(a, b, c) == before


@live
@pytest.mark.parametrize("bridge_first", [True, False])
@pytest.mark.parametrize("close_training_first", [True, False])
def test_replaced_master(native, bridge_first, close_training_first):
    teacher, student = tiny("pos_bank"), tiny(causal=True)
    x, p = sample()
    with ExitStack() as stack:
        if bridge_first:
            kd = stack.enter_context(g.build_pr2h_stage3_bridge(teacher, student))
        first = stack.enter_context(g.install_pr2h_production_stack(teacher))
        if not bridge_first:
            kd = stack.enter_context(g.build_pr2h_stage3_bridge(teacher, student))
        first.close()
        second = stack.enter_context(g.install_pr2h_production_stack(teacher))
        out = kd(x, p)
        out.loss.backward()
        assert second.active and out.next_state is not None
        if close_training_first:
            second.close()
            assert torch.isfinite(kd(x, p, out.next_state).loss)
        else:
            kd.close()
            assert second.active
    assert teacher.training and not student.mid_corr_block.mid_q_norm._forward_hooks


@live
@pytest.mark.parametrize("weight", [0., .1])
def test_lease_scope_and_overlap(native, weight):
    teacher, student = tiny(), tiny(causal=True)
    x, p = sample()
    with (g.build_pr2h_stage3_bridge(teacher, student, writer_aux_weight=weight) as a,
          g.build_pr2h_stage3_bridge(teacher, student, writer_aux_weight=weight) as b):
        assert a.runner is b.runner and a is not b and a.trainable is b.trainable
        with pytest.raises(RuntimeError, match="options"):
            g.build_pr2h_stage3_bridge(teacher, student, writer_aux_weight=.2)
        shared = tiny()
        shared.register_buffer("alias", next(student.parameters()).detach().view(-1)[1:])
        for pair in ((student, tiny(causal=True)), (shared, tiny(causal=True)), (tiny(), teacher),
                     (teacher, tiny(causal=True)), (tiny(), student)):
            with pytest.raises(RuntimeError, match="overlap"):
                g.build_pr2h_stage3_bridge(*pair)
        a.close()
        a.close()
        assert not teacher.training and not b._closed
        out = b(x, p)
        assert (b.writer_aux is not None) == bool(weight)
        out.loss.backward()
        if weight:
            assert any(q.grad is not None and q.grad.count_nonzero() for q in b.writer_aux.parameters())
        else:
            assert isinstance(out, native[1].ChunkResult)
    assert teacher.training and not student.mid_corr_block.mid_q_norm._forward_hooks


def test_sha_boundary():
    assert set(g.UPSTREAM_PINS) == {g._DEFAULT_PIN, g._PR2G}
    with pytest.raises(ValueError, match="unknown"):
        g.verify_walnut_upstream_hashes("unknown")
    with pytest.raises(TypeError, match="allow_live_repo"):
        g.verify_walnut_upstream_hashes(allow_live_repo=1)
    if PIN:
        values = g.verify_walnut_upstream_hashes()
        assert values == g.UPSTREAM_PINS[PIN] and values is not g.UPSTREAM_PINS[PIN]
        for name, digest in values.items():
            path = Path(sys.modules[name].__file__).resolve()
            assert path == SRC.joinpath(*name.split(".")).with_suffix(".py")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if SRC != g._TREES[PIN[:4]]:
            with pytest.raises(RuntimeError, match="disabled"):
                g.verify_walnut_upstream_hashes(allow_live_repo=False)
        else:
            assert g.verify_walnut_upstream_hashes(allow_live_repo=False) == values
    for key in set(g.UPSTREAM_PINS) - {PIN}:
        for call in (g.verify_walnut_upstream_hashes, g.install_pr2h_production_stack,
                     lambda **kw: g.build_pr2h_stage3_bridge(None, None, **kw),
                     lambda **kw: g.strip_objbank_state_dict({}, **kw)):
            with pytest.raises(RuntimeError, match="expected SHA-256.*actual"):
                call(pin=key)
    assert not g.pr2h_production_status()["installed"]


@live
def test_standalone_source_and_one_byte_mutations(tmp_path):
    root = tmp_path / "checkout"
    shutil.copytree(SRC / "second_opt", root / "src/second_opt", ignore=shutil.ignore_patterns("__pycache__"))
    code = """
from pathlib import Path
import sys, hashlib
from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g
assert g._source() == Path.cwd() / "src"
pins = g.verify_walnut_upstream_hashes()
for mode in ("train_t16", "train_long_horizon"):
    with g.install_pr2h_production_stack(mode=mode) as h:
        assert h.active
with g.install_pr2h_production_stack(enable_bank=True) as h:
    for name in [*pins, "second_opt.vos.data"]:
        path = g._source().joinpath(*name.split(".")).with_suffix(".py")
        original = path.read_bytes()
        changed = original[:-1] + bytes([original[-1] ^ 1])
        path.write_bytes(changed)
        for check in (g.verify_walnut_upstream_hashes, lambda: g.install_pr2h_production_stack(enable_bank=True),
                      lambda: g.build_pr2h_stage3_bridge(None, None), lambda: g.strip_objbank_state_dict({})):
            try:
                check()
            except RuntimeError as exc:
                assert "expected SHA-256" in str(exc) and "actual SHA-256" in str(exc)
                if name in pins:
                    assert all(v in str(exc) for v in (name, pins[name], hashlib.sha256(changed).hexdigest()))
            else:
                raise AssertionError(name)
        path.write_bytes(original)
        assert h.active and g.pr2h_production_status()["refs"] == 1
assert g.verify_walnut_upstream_hashes() == pins
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root / "src", g._REPO))), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=root, env=env, check=True)
    assert not list(root.rglob("*.pyc"))


@live
def test_no_process_checks_or_cache_dependency(native, tmp_path):
    a, _, c, _ = native
    checks = a._verify, a.g46._verify, c._check_source, g.g55.verify_walnut_upstream_hashes
    with (patch.object(a, "_SRC", tmp_path), patch.object(c, "_SRC", tmp_path),
          patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected child process"))):
        for mode in ("train_t16", "train_long_horizon"):
            with g.install_pr2h_production_stack(tiny(), mode=mode) as h:
                assert h.active
                assert checks == (a._verify, a.g46._verify, c._check_source, g.g55.verify_walnut_upstream_hashes)
    mod = a.g46.attn
    with patch.object(mod, "__file__", str(tmp_path / "attention_3d.py")):
        with pytest.raises(RuntimeError, match="mixed Walnut source"):
            g.install_pr2h_production_stack()


@pytest.mark.parametrize("opts,error", [
    (dict(enable_bank=1), TypeError), (dict(enable_g46=None), TypeError),
    (dict(enable_g24a1="no"), TypeError), (dict(mode="train_long_horizon", enable_bank=True), ValueError),
    (dict(mode="train_long_horizon", enable_g46=False), ValueError), (dict(mode="other"), ValueError),
    (dict(enable_g24a1=True, enable_g46=False), ValueError),
])
def test_options(opts, error):
    with pytest.raises(error):
        g.install_pr2h_production_stack(**opts)
    assert not g.pr2h_production_status()["installed"]


@live
@pytest.mark.parametrize("mode,t,bank,levers,fft", [
    ("train_t16", 16, True, False, False), ("train_t16", 16, True, True, False),
    ("train_t16", 16, False, True, True), ("train_long_horizon", 16, False, True, False),
    ("train_long_horizon", 24, False, True, True), ("train_long_horizon", 32, False, True, False)])
def test_provider_options_and_stale_handles(native, mode, t, bank, levers, fft):
    a, _, c, _ = native
    model = tiny("pos_bank" if bank else "none", t=t)
    opt = torch.optim.SGD(model.parameters(), lr=.001)
    opts = dict(model=model, optimizer=opt, mode=mode, enable_g46=levers, enable_g24a1=fft)
    with g.install_pr2h_production_stack(**opts) as first, g.install_pr2h_production_stack(**opts) as second:
        assert first.active and second.active and g.pr2h_production_status()["refs"] == 2
        assert a.g46.g46_status()["enable_g24"] is fft
        assert a.g46.g46_status()["active"] is levers
        assert a.g51_status()["active"] is (mode == "train_t16")
        assert c.g53_status()["active"] is (mode == "train_long_horizon")
        assert first.report["enable_bank"] is bank
        with pytest.raises(RuntimeError, match="close"):
            g.install_pr2h_production_stack(tiny())
        first.close()
        first.close()
        assert not first.active and second.active and g.pr2h_production_status()["refs"] == 1
        g.uninstall_pr2h_production_stack()
        with g.install_pr2h_production_stack(**opts) as fresh:
            second.close()
            assert fresh.active and g.pr2h_production_status()["refs"] == 1


@live
def test_acquisition_rollback(native):
    a, b, c, _ = native
    old = slots(a, b, c)
    for cls, mode in ((a.g46._Installation, "train_t16"), (c._LongTrunk, "train_long_horizon")):
        with patch.object(cls, "bind_qkv", side_effect=RuntimeError("interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                g.install_pr2h_production_stack(tiny("pos_bank" if mode == "train_t16" else "none"), mode=mode)
        assert slots(a, b, c) == old


@live
def test_strip_delegates(native):
    a = native[0]
    target = a.bank if PIN == g._DEFAULT_PIN else g.g55
    state = {"module.objbank_mid.x": torch.ones(1), "net.weight": torch.randn(4), "objbank_mid2.bias": 0}
    with patch.object(target, "strip_objbank_state_dict", wraps=target.strip_objbank_state_dict) as called:
        clean = g.strip_objbank_state_dict(state)
        called.assert_called_once_with(state)
    assert list(clean) == ["net.weight", "objbank_mid2.bias"]
    assert clean["net.weight"] is state["net.weight"] and len(state) == 3
    if PIN == g._DEFAULT_PIN:
        checkpoint = dict(model_state_dict=state, ema_state_dict=state, model_config=dict(objbank_mode="pos_bank"))
        result = g.strip_objbank_state_dict(checkpoint)
        assert result["model_config"]["objbank_mode"] == "none"
        assert result["model_state_dict"] == result["ema_state_dict"] == clean
        assert checkpoint["model_config"]["objbank_mode"] == "pos_bank"


@hardening
@pytest.mark.parametrize("mode,zero", [
    ("writer_aux_only", False), ("pos_bank", True), ("pos_drm_presence", True), ("decoder_compic2", True)])
def test_stateless_native_branches(native, mode, zero):
    model = tiny(mode, objbank_zero_residual=zero).eval()
    bare = tiny().eval()
    bare.load_state_dict(g.strip_objbank_state_dict(model.state_dict()), strict=True)
    x, p = sample()
    with g.install_pr2h_production_stack(model, enable_bank=False):
        out = model(x, p, update_objbank_state=True)
        expected = bare(x, p)
        assert out["objbank_next_state"] is None
        assert native[0].bank.update_object_bank_post_chunk(mode="writer_aux_only") is None
        for key in ("mask_logits", "occ_logits"):
            assert torch.equal(out[key], expected[key])
        if mode == "writer_aux_only":
            mid = model.mid_corr_block.objbank_mid
            assert mid.writer_aux_only and getattr(mid, "w_out", None) is None and mid.zero_residual
            loss, _ = native[0].bank.compute_objbank_writer_aux_loss(
                out["objbank_aux"], mask_logits=out["mask_logits"], target_masks=x[:, :, :1] > 0)
            loss.backward()
            assert mid.writer_proj.weight.grad.count_nonzero()


@hardening
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("mode,zero", [
    ("writer_aux_only", False), ("pos_bank", True), ("pos_drm_presence", True),
    ("prompt_parts", True), ("decoder_compic2", True)])
def test_stateless_stage3_teacher(native, mode, zero, fast):
    teacher = tiny(mode, objbank_zero_residual=zero)
    bare, student = tiny(), tiny(causal=True).eval()
    bare.load_state_dict(g.strip_objbank_state_dict(teacher.state_dict()), strict=True)
    x, p = sample()

    def run(model):
        with g.build_pr2h_stage3_bridge(model, student, fast=fast) as bridge:
            assert bridge.teacher is model
            assert bridge.mode == "none"
            targets, state = bridge.teacher_chunk(x, p)
            assert state is None and targets.presence is targets.occ and targets.margin is None
            result = bridge(x, p)
            assert result.next_state is None
            for call in (bridge.teacher_chunk, bridge):
                with pytest.raises(ValueError, match="bank-free"):
                    call(x, p, state=object())
            return targets.mask, targets.occ, result.kd_loss.detach()

    expected, actual = run(bare), run(teacher)
    for ref, got in zip(expected, actual, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.equal(ref.reshape(-1).view(torch.uint8), got.reshape(-1).view(torch.uint8))
    assert (actual[-1] - expected[-1]).abs().item() == 0.
    assert teacher.training and teacher.config.objbank_mode == mode


@hardening
@pytest.mark.parametrize("mode", ["prompt_parts", "decoder_compic2"])
def test_stage3_rejects_unsupported_persistent_teacher(native, mode):
    with pytest.raises(ValueError, match="positive-bank"):
        g.build_pr2h_stage3_bridge(tiny(mode), tiny(causal=True))


@hardening
@pytest.mark.parametrize("mode,zero", [("writer_aux_only", False), ("pos_drm_presence", True)])
@pytest.mark.parametrize("with_g36", [False, True])
def test_borrowed_branch_hooks(native, mode, zero, with_g36):
    a, b, c, _ = native
    g32, g35, g36 = a.g35.g32, a.g35, a.g36
    model = tiny(mode, objbank_zero_residual=zero).eval()
    if mode == "pos_drm_presence":
        with torch.no_grad():
            model.decoder.objbank_dec.pres_occ_out.bias.fill_(1.)
    bare = tiny().eval()
    bare.load_state_dict(g.strip_objbank_state_dict(model.state_dict()), strict=True)
    x, p = sample()
    with ExitStack() as stack:
        g32.install_g32_pr2b_full_stack()
        stack.callback(g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack)
        g35.install_g35_pr2c_full_stack()
        stack.callback(g35.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram)
        if with_g36:
            g36.install_g36_pr2d_full_stack()
            stack.callback(g36.uninstall_g36_pr2d_full_stack)
        before = slots(a, b, c)
        ledgers = (g32.base._patches, g32._patches, g35._patches, g36._patches)
        saved = [ledger.copy() for ledger in ledgers]
        with g.install_pr2h_production_stack(model) as lease:
            assert lease.active and g35.g35_status()["active"]
            expected = bare(x, p)
            out = model(x, p, update_objbank_state=True)
            assert out["objbank_next_state"] is None
            for key in ("mask_logits", "occ_logits"):
                assert torch.equal(out[key], expected[key])
        assert g32.g32_status()["active"] and g35.g35_status()["active"]
        assert g36.g36_status()["active"] is with_g36
        assert slots(a, b, c) == before and list(ledgers) == saved


@hardening
def test_native_cosine_scale_and_gradient(native):
    a = native[0]
    model = tiny("pos_bank", objbank_cosine_attn=True)
    mid = model.mid_corr_block.objbank_mid
    sink = type(mid)._safe_sink_cross_attention
    q, k, roles = torch.randn(1, 4, 16), torch.randn(1, 6, 16), torch.randn(1, 6, 16)
    valid = torch.ones(1, 6, dtype=torch.bool)
    scale = mid.read_attn_log_scale
    def run():
        y = mid._safe_sink_cross_attention(q, k, roles, valid)
        return y, torch.autograd.grad(y.square().sum(), scale)[0]
    expected = run()
    with g.install_pr2h_production_stack(model):
        assert type(mid)._safe_sink_cross_attention is sink and mid.read_attn_log_scale is scale
        got = run()
        assert got[1].count_nonzero()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        with torch.no_grad():
            scale.fill_(1.)
        assert not torch.equal(got[0], run()[0])
        assert a.g51_status()["active"]


@live
@pytest.mark.parametrize("v11", [False, True])
@pytest.mark.parametrize("cap", [.60, .78])
def test_drm_effective_cap_and_replay(native, v11, cap):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import (
        _case, _state, NoHost,
    )
    bank = native[0].bank
    kw = _case(v11=v11, steps=4)
    kw.update(max_pos_sim_cap=cap, cancel_reacq_sim=.72)
    # A 0.66 live-positive collision should survive at .72 but fail at .60.
    state = bank.update_object_bank_post_chunk(**dict(kw, objbank_update_last_n=0))
    vector = torch.zeros_like(state.prompt_proto[0, 0])
    vector[0], vector[1] = .66, (1 - .66**2)**.5
    for prefix in ("prov_neg", "drm"):
        getattr(state, prefix+"_protos")[0, 0] = vector
        getattr(state, prefix+"_valid")[0, 0] = True
    state.drm_strength[0, 0] = 1.
    state.prov_neg_count[0, 0] = 1
    kw.update(incoming_state=state, objbank_update_last_n=1)
    oracle = bank.update_object_bank_post_chunk(**kw)
    with g.install_pr2h_production_stack(enable_bank=True):
        with NoHost():
            result = bank.update_object_bank_post_chunk(**kw)
        _state(result, oracle)
        assert state.drm_valid[0, 0] and state.prov_neg_valid[0, 0]
        if PIN == g._DEFAULT_PIN and cap == .60:
            assert not result.drm_valid[0, 0]
        with patch.object(bank, "is_checkpoint_or_aux_replay_active", return_value=True), NoHost():
            replay = bank.update_object_bank_post_chunk(**kw)
        _state(replay, state)


@live
def test_ddp_and_cross_role_overlap(native):
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.testing._internal.distributed import multi_threaded_pg  # registers threaded CPU backend

    dist.init_process_group("threaded", store=dist.HashStore(), rank=0, world_size=1)
    try:
        teacher, raw = tiny(), tiny(causal=True)
        student = DDP(raw, static_graph=True)
        x, p = sample()
        with g.build_pr2h_stage3_bridge(teacher, student) as bridge:
            assert isinstance(bridge.writer_aux, DDP)
            for pair in ((tiny(), raw), (raw, tiny(causal=True)), (student, tiny(causal=True))):
                with pytest.raises(RuntimeError, match="overlap"):
                    g.build_pr2h_stage3_bridge(*pair)
            raw.compile(backend="eager", fullgraph=True)
            bridge.writer_aux.module.compile(backend="eager", fullgraph=True)
            out = bridge(x, p)
            out.loss.backward()
            assert any(q.grad is not None and q.grad.count_nonzero() for q in bridge.writer_aux.parameters())
    finally:
        dist.destroy_process_group()


@live
def test_g54_fullgraph_causality_and_export(native):
    g54 = native[3]
    teacher, student = tiny(), tiny(causal=True)
    x, p = sample()
    target = x[:, :, :1] > 0
    with g.build_pr2h_stage3_bridge(teacher, student) as bridge:
        compiled = torch.compile(bridge, backend="eager", fullgraph=True)
        out = compiled(x, p, target_masks=target)
        assert torch.equal(out.loss, out.kd_loss + .1*out.writer_aux_loss)
        out.loss.backward()
        assert bridge._capture is None and all(q.grad is None for q in teacher.parameters())
        audit = g54._audit_causality(bridge, x, p, target)
        assert audit["future_frame_max_abs"] == audit["future_frame_grad_max_abs"] == 0
    exported = g54.export_clean_student(bridge, bare=tiny(causal=True))
    assert g54._check_export(student, exported, x, p) == dict(extra_tensors=0, bitwise_max_abs=0.)


@hardening
def test_inventory(native):
    hashes = g.files_sha256()
    assert hashes == {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in g._paths().items()}
    if SRC == g._SIM / "src":
        assert hashes == g._sources()


@hardening
def test_threaded_static_ddp(native):
    """Both auxiliary reducers must be able to enter the same collective."""
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.testing._internal.distributed import multi_threaded_pg as pg

    x, p = sample()
    pair = tiny(), tiny(causal=True)
    replicas = [deepcopy(pair) for _ in range(2)]
    store = dist.HashStore()

    def run(rank):
        try:
            dist.init_process_group("threaded", store=store, rank=rank, world_size=2)
            teacher, raw = replicas[rank]
            with g.build_pr2h_stage3_bridge(teacher, DDP(raw, static_graph=True)) as bridge:
                raw.compile(fullgraph=True, backend="eager")
                bridge.writer_aux.module.compile(fullgraph=True, backend="eager")
                sup = torch.full(x.shape[:2], rank == 0)
                out = bridge(x, p, supervise_frame_mask=sup)
                out.loss.backward()
                return out.writer_aux_loss.detach(), bridge.writer_aux.module.writer_proj.weight.grad.clone()
        except Exception as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    prior = DDP._get_active_ddp_module()
    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            left, right = pool.map(run, range(2))
    finally:
        DDP._active_ddp_module = prior
        pg.ProcessLocalGroup.reset()
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
    assert left[0] > 0 and left[1].count_nonzero()
    torch.testing.assert_close(left, right)


@hardening
@torch.no_grad()
def test_strict_writer_export(native):
    g52 = native[1]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher = g52.build_teacher("soup5_bank_free", device)
    source = type(teacher)(replace(teacher.config, objbank_mode="writer_aux_only")).to(device).eval()
    clean = g.strip_objbank_state_dict(source.state_dict())
    assert len(clean) == len(teacher.state_dict()) < len(source.state_dict())
    teacher.load_state_dict(clean, strict=True)
    size = 1024 if device == "cuda" else 64
    frames = torch.randn(1, 16, 3, size, size, device=device)
    prompt = (frames[:, 0, :1] > 0).float()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        ref = source(frames, prompt, return_aux=False, update_objbank_state=True)
        got = teacher(frames, prompt, return_aux=False)
    assert ref["objbank_next_state"] is None
    for key in ("mask_logits", "occ_logits"):
        assert torch.equal(ref[key].contiguous().view(torch.uint8), got[key].contiguous().view(torch.uint8))


@hardening
def test_stage3_digest_enforcement(native):
    a = native[0]
    attn = a.g46.attn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = torch.randn(1, 4, 2, 8, device=device)
    t = attn._tag_kv_tensor(raw, geometry=((1, 2, 2), 0, 1, 0), layout="dense")
    original = attn._kv_provenance_fresh
    with g._kv_scope():
        with g._kv_scope(), a._WriterProbe() as probe:
            assert attn._kv_provenance_fresh(t)
        if raw.is_cuda:
            assert probe.scalars == probe.dynamic == 0
        # Capture the assertion predicate for a hidden byte mutation without
        # deliberately poisoning the test process's CUDA context.
        raw.data.zero_()
        if raw.is_cuda:
            with patch.object(torch, "_assert_async") as check:
                attn._kv_provenance_fresh(t)
                check.assert_called_once()
                assert not check.call_args.args[0]
        else:
            assert not attn._kv_provenance_fresh(t)
    assert attn._kv_provenance_fresh is original and not g._KV_USERS
    assert not original(t)
