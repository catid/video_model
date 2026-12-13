"""G55 live checkout, compatibility, ownership, checkpoint and replay contracts."""
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g55_walnut_native_production_entrypoint_sm103 as g

SRC = g._source()
PINS = g.UPSTREAM_PINS["pr2g_v6_b79454a"]
PR2G = SRC == g._SIM / "src" or g._sha(SRC / "second_opt/vos/attention_3d.py") == PINS["second_opt.vos.attention_3d"]
live = pytest.mark.skipif(not PR2G, reason="requires PR-2G v6")
T16, LONG = "train_t16", "train_long_horizon"


def run_upstream(arm, *, fixture=False):
    """Run the unedited PR-2B through PR-2G suites under a real G55 lease."""
    g.verify_walnut_upstream_hashes()
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.models import CorrHyena4DV3

    assert SRC == g._SIM / "src" and not (SRC.parent / ".mirrored_commit").exists()
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model

    files = sorted(directory.glob("test_pr2[bcdefg]_*.py"))
    assert len(files) == 6
    plugins = []
    if fixture:
        from test_g51_pr2g_v11_bank_writer_and_master_stack_sm103 import _LocalFork
        plugins.append(_LocalFork())
    banked = arm == "a1b_pos_bank"
    model = _model("pos_bank" if banked else "none")
    if banked:
        model = CorrHyena4DV3(replace(model.config, objbank_v11_gates=True)).eval()
    with g.install_walnut_production_stack(model, CautiousAdamW(model.parameters())) as lease:
        assert lease.active and lease.report["enable_bank"] is banked
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "-o", "addopts=",
                          "-k", "not test_v269_specs", *map(str, files)], plugins=plugins)
        assert lease.active
    assert not g.walnut_production_status()["installed"]
    return rc


def _tiny(banked=False, causal=False):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig

    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=4, d_model=64, n_layers=4, layer_pattern=tuple("AAAA"),
        d_ff=128, head_dim=32, dec_dim=64, stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32,
        corr_radius=1, corr_mid_requery=True, objbank_mode="pos_bank" if banked else "none",
        objbank_dim=16, objbank_num_parts=2, objbank_v11_gates=banked, causal_temporal=causal,
        hyena_backend="pytorch", use_iter_corr_2pass=True, ic2_causal_proto=causal, mfbank_causal_best=True))


def _slots():
    a, b, c = g._providers()
    trunk = a.g46
    return (a._verify, c._check_source, trunk._verify, a.bank.update_object_bank_post_chunk,
            a.bank.RevisedTBank1MidBranch.forward, trunk.attn.FlashAttention3D.forward,
            trunk.attn.FlashAttention3D._forward_from_qkv, trunk.models.DecoderIterCorr2Pass.forward,
            trunk.models.VOSHybridBlock._run_norm1_qkv_pending, trunk.models._drop_path,
            trunk.g1._impl_pre_fft_btchw_saved_bwd, trunk.attn._s15_cudnn_fp8_exec_bwd,
            trunk.g26a._g26_bf16_norm1_asymkv_qkv_bwd, trunk.hyena_nd.nvsubq_fused_fftconv2d_btchw,
            c.ck._mf_bank_q2_bwd_impl, b.g39.LiveKDBridge.__init__, b.g39.LiveKDBridge._read_write,
            *(getattr(c.ck, a.g45._SLOTS[key]) for key in c._ACV))


@pytest.fixture
def native():
    g.verify_walnut_upstream_hashes()
    a, b, c = g._providers()
    before = _slots()
    torch.manual_seed(55)
    try:
        yield a, b, c
    finally:
        installed = g.walnut_production_status()["installed"]
        g.uninstall_walnut_production_stack()
        assert not installed and not g._BRIDGES and b._users == 0 and _slots() == before
        assert not any(check()["installed"] for check in (
            a.g51_status, a.g46.g46_status, a.g49.g49_status, c.g53_status))


def test_registry_and_source_boundary(monkeypatch):
    assert len(PINS) == 6 and all(len(v) == 64 and int(v, 16) for v in PINS.values())
    with pytest.raises(ValueError, match="unknown"):
        g.verify_walnut_upstream_hashes("unknown")
    monkeypatch.setitem(g.UPSTREAM_PINS, "incomplete", dict(list(PINS.items())[1:]))
    with pytest.raises(ValueError, match="incomplete"):
        g.verify_walnut_upstream_hashes("incomplete")
    if PR2G:
        actual = g.verify_walnut_upstream_hashes()
        assert actual == PINS and actual is not PINS
        for name, sha in actual.items():
            module = sys.modules[name]
            assert Path(module.__file__).resolve() == SRC.joinpath(*name.split(".")).with_suffix(".py")
            assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == sha
        monkeypatch.setitem(g.UPSTREAM_PINS, "another_release", PINS.copy())
        assert g.verify_walnut_upstream_hashes("another_release") == PINS
    else:
        for fn in (g.verify_walnut_upstream_hashes, g.install_walnut_production_stack,
                   lambda: g.build_walnut_stage3_bridge(None, None)):
            with pytest.raises(RuntimeError) as err:
                fn()
            name = "second_opt.vos.attention_3d"
            actual = g._sha(SRC / "second_opt/vos/attention_3d.py")
            assert f"{name} expected SHA-256 {PINS[name]}, actual SHA-256 {actual}" in str(err.value)
        assert not g.walnut_production_status()["installed"]


@live
def test_one_byte_mutation_on_loaded_live_copy(tmp_path):
    # Use a fresh interpreter to load *all* providers from the independent
    # copy. No spec, tests, Git worktree, or marker accompanies this package.
    root = tmp_path / "live"
    shutil.copytree(SRC / "second_opt", root / "src/second_opt", ignore=shutil.ignore_patterns("__pycache__"))
    code = """
import hashlib, sys
from pathlib import Path
from gb300_speedup_lab.walnut_h4k4_lab import g55_walnut_native_production_entrypoint_sm103 as g
root = Path.cwd()
assert g._source() == root / "src"
assert not (root / ".mirrored_commit").exists()
pins = g.verify_walnut_upstream_hashes()
for mode in ("train_t16", "train_long_horizon"):
    with g.install_walnut_production_stack(mode=mode) as h:
        assert h.active
with g.install_walnut_production_stack() as h:
    for name, expected in pins.items():
        path = Path(sys.modules[name].__file__)
        assert path.is_relative_to(root)
        original = path.read_bytes()
        altered = original[:-1] + bytes([original[-1] ^ 1])
        actual = hashlib.sha256(altered).hexdigest()
        path.write_bytes(altered)
        for check in (g.verify_walnut_upstream_hashes, g.install_walnut_production_stack,
                      lambda: g.build_walnut_stage3_bridge(None, None)):
            try:
                check()
            except RuntimeError as exc:
                assert all(key in str(exc) for key in (name, expected, actual)), str(exc)
            else:
                raise AssertionError(name)
        assert h.active and g.walnut_production_status()["refs"] == 1
        path.write_bytes(original)
assert g.verify_walnut_upstream_hashes() == pins
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root / "src", g._REPO))), CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", "-c", code], cwd=root, env=env, check=True)
    assert not list(root.rglob("*.pyc"))


@live
def test_no_git_or_marker_and_scoped_checks(native, monkeypatch):
    a, _, c = native
    checks = a._verify, a.g46._verify, c._check_source
    original = Path.open
    commands = []

    def opened(path, *args, **kwargs):
        assert path.name != ".mirrored_commit"
        return original(path, *args, **kwargs)

    popen = subprocess.Popen

    def launch(cmd, *args, **kwargs):
        commands.append(str(cmd))
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(subprocess, "Popen", launch)
    with patch.object(a, "_SRC", Path("unavailable")), patch.object(c, "_SRC", Path("unavailable")):
        for mode in (T16, LONG):
            with g.install_walnut_production_stack(_tiny(), mode=mode) as handle:
                assert handle.active and checks == (a._verify, a.g46._verify, c._check_source)
        with g.build_walnut_stage3_bridge(_tiny(), _tiny(causal=True)) as kd:
            assert kd.fast
    assert not [cmd for cmd in commands if "git" in cmd and "diff" in cmd]


@live
def test_mixed_modules_fail_closed(native, monkeypatch, tmp_path):
    module = sys.modules["second_opt.vos.corr_kernels"]
    copy = tmp_path / "corr_kernels.py"
    shutil.copyfile(module.__file__, copy)
    monkeypatch.setattr(module, "__file__", str(copy))
    with pytest.raises(RuntimeError, match="mixed Walnut source.*corr_kernels"):
        g.install_walnut_production_stack()
    monkeypatch.undo()
    if SRC == g._SIM / "src":
        with pytest.raises(RuntimeError, match="disabled"):
            g.verify_walnut_upstream_hashes(allow_live_repo=False)


@pytest.mark.parametrize("options,error", [
    (dict(mode="unknown"), ValueError), (dict(enable_g46=1), TypeError),
    (dict(enable_bank="none"), TypeError), (dict(allow_live_repo=1), TypeError),
    (dict(mode=LONG, enable_bank=True), ValueError), (dict(mode=LONG, enable_g46=False), ValueError),
    (dict(enable_g24a1=True, enable_g46=False), ValueError),
])
def test_invalid_options(options, error):
    with pytest.raises(error):
        g.install_walnut_production_stack(**options)
    assert not g.walnut_production_status()["installed"]


@live
@pytest.mark.parametrize("mode,banked,g46,g24", [
    (T16, True, True, False), (T16, True, False, False), (T16, False, True, False),
    (T16, False, True, True), (LONG, False, True, False), (LONG, False, True, True),
])
def test_lease_identity_options_and_stale_handles(native, mode, banked, g46, g24):
    a, _, c = native
    m = _tiny(banked)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    opts = dict(mode=mode, enable_g46=g46, enable_g24a1=g24)
    with ExitStack() as stack:
        h1, h2 = [stack.enter_context(g.install_walnut_production_stack(m, opt, **opts)) for _ in range(2)]
        assert h1.active and h2.active and g.walnut_production_status()["refs"] == 2
        assert a.g46.g46_status()["enable_g24"] is g24
        assert a.g46.g46_status()["active"] is g46
        assert (a.bank.update_object_bank_post_chunk is a.update_object_bank_post_chunk) is banked
        assert c.g53_status()["active"] is (mode == LONG)
        for other, optimizer in ((_tiny(banked), opt), (m, None)):
            with pytest.raises(RuntimeError, match="close"):
                g.install_walnut_production_stack(other, optimizer, **opts)
        h1.uninstall()
        h1.close()
        assert not h1.active and h2.active and g.walnut_production_status()["refs"] == 1
        g.uninstall_walnut_production_stack()
        assert not h2.active
        with g.install_walnut_production_stack(m, opt, **opts) as fresh:
            h2.close()
            assert fresh.active and g.walnut_production_status()["refs"] == 1


@live
@pytest.mark.parametrize("mode", [T16, LONG])
def test_rollback_after_partial_install(native, mode):
    a, _, c = native
    before = _slots()
    cls = c._LongTrunk if mode == LONG else a.g46._Installation
    with patch.object(cls, "bind_qkv", side_effect=RuntimeError("acquisition failed")):
        with pytest.raises(RuntimeError, match="acquisition failed"):
            g.install_walnut_production_stack(_tiny(mode == T16), mode=mode)
    assert _slots() == before
    with g.install_walnut_production_stack(mode=mode) as h:
        assert h.active


@live
@pytest.mark.parametrize("mode,banked", [(T16, False), (T16, True), (LONG, False)])
@pytest.mark.parametrize("bridge_first", [True, False])
@pytest.mark.parametrize("close_training_first", [True, False])
def test_bridge_and_train_teardown(native, mode, banked, bridge_first, close_training_first):
    a, b, c = native
    teacher, student = _tiny(banked), _tiny(causal=True)
    flags = [(p, p.requires_grad) for p in teacher.parameters()]
    x = torch.randn(1, 4, 3, 64, 64)
    p = (x[:, 0, :1] > 0).float()
    with ExitStack() as stack:
        if bridge_first:
            bridge = stack.enter_context(g.build_walnut_stage3_bridge(teacher, student))
        handle = stack.enter_context(g.install_walnut_production_stack(teacher, mode=mode))
        if not bridge_first:
            bridge = stack.enter_context(g.build_walnut_stage3_bridge(teacher, student))
        assert handle.active and bridge.fast and bridge.fused_writer
        out = bridge(x, p, objbank_update_last_n=2)
        assert torch.isfinite(out.loss) and (out.next_state is not None) is banked
        out.loss.backward()
        assert any(q.grad is not None and q.grad.count_nonzero() for q in student.parameters())
        assert all(q.grad is None for q in teacher.parameters())
        if close_training_first:
            handle.close()
            assert not handle.active
            assert torch.isfinite(bridge(x, p, out.next_state, objbank_update_last_n=2).loss)
        else:
            bridge.close()
            assert handle.active
            with pytest.raises(RuntimeError, match="closed"):
                bridge(x, p)
    assert all(q.requires_grad == flag for q, flag in flags)
    assert teacher.training
    assert "_inspect_causal_attn_mask" not in vars(student.blocks[0].mixer)


@live
def test_overlapping_stage3_and_native_fallback(native):
    a, b, c = native
    x = torch.randn(1, 4, 3, 64, 64)
    p = (x[:, 0, :1] > 0).float()
    with (g.build_walnut_stage3_bridge(_tiny(), _tiny(causal=True)) as first,
          g.build_walnut_stage3_bridge(_tiny(True), _tiny(causal=True)) as second):
        first.close()
        assert b._users == 1 and second(x, p).next_state is not None
    with g.build_walnut_stage3_bridge(_tiny(), _tiny(causal=True), fast=False) as kd:
        assert not kd.fast and not kd.fused_writer and kd(x, p).next_state is None


@live
@pytest.mark.parametrize("fast", [True, False])
def test_same_pair_independent_carry_and_close(native, fast):
    _, b, _ = native
    teacher, student = _tiny(True), _tiny(causal=True)
    x = torch.randn(1, 4, 3, 64, 64)
    p = (x[:, 0, :1] > 0).float()
    with (g.build_walnut_stage3_bridge(teacher, student, fast=fast) as a,
          g.build_walnut_stage3_bridge(teacher, student, fast=fast, fused_writer=fast) as other):
        assert isinstance(a, b.Stage3LiveKDBridge) and a is not other and a.runner is other.runner
        assert list(g._BRIDGES.values()) == [2]
        with pytest.raises(RuntimeError, match="options"):
            g.build_walnut_stage3_bridge(teacher, student, fast=not fast)
        with pytest.raises(RuntimeError, match="different"):
            g.build_walnut_stage3_bridge(teacher, _tiny(causal=True))
        state = a(x, p, objbank_update_last_n=2).next_state
        a.close()
        a.close()
        assert teacher.training is False and not other._closed
        assert other(x, p, state, objbank_update_last_n=2).next_state.global_frame_step.item() == 4
        assert other(x, p, objbank_update_last_n=2).next_state.global_frame_step.item() == 2
    assert not g._BRIDGES and teacher.training


def test_strip_exact_components_and_preserve_metadata():
    keys = ["nested.objbank_mid.x", "objbank_dec.weight", "module.decoder.objbank_dec.z",
            "not_objbank_mid.x", "module.objbank_mid_extra.x", "model.weight"]
    state = OrderedDict((name, torch.randn(2)) for name in keys)
    state._metadata = OrderedDict((k, {"version": 1}) for k in ("", "model", "nested.objbank_mid"))
    stripped = g.strip_objbank_state_dict(state)
    assert list(stripped) == keys[3:] and list(state) == keys
    assert all(state[k] is v for k, v in stripped.items())
    assert list(stripped._metadata) == ["", "model"] and len(state._metadata) == 3
    assert list(g.strip_objbank_state_dict(stripped)) == list(stripped)


@live
@torch.no_grad()
def test_strict_soup5_bitwise_forward(native):
    _, b, _ = native
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    size = 1024 if gpu else 64
    a1b = b.build_teacher("a1b_v11_gates", device)
    soup = b.build_teacher("soup5_bank_free", device)
    assert a1b.config.objbank_v11_gates and soup.config.objbank_mode == "none"
    w_out = a1b.mid_corr_block.objbank_mid.w_out.weight
    assert torch.count_nonzero(w_out) == 0
    original = a1b.state_dict()
    stripped = g.strip_objbank_state_dict(original)
    assert len(original) == 386 and len(stripped) == 366 and stripped.keys() == soup.state_dict().keys()
    soup.load_state_dict(stripped, strict=True)
    frames = torch.randn(1, 16, 3, size, size, device=device)
    prompt = (frames[:, 0, :1] > 0).float()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
        ref, got = (m(frames, prompt, return_aux=False) for m in (a1b, soup))
    outputs = {}
    for name, v in ref.items():
        if not torch.is_tensor(v):
            continue
        w = got[name]
        assert v.shape == w.shape and v.dtype == w.dtype and v.isfinite().all()
        assert torch.equal(v.contiguous().view(torch.uint8), w.contiguous().view(torch.uint8)), name
        outputs[name] = (v.float() - w.float()).abs().amax().item()
    assert {"mask_logits", "occ_logits"} <= outputs.keys() and max(outputs.values()) == 0.
    if path := os.environ.get("G55_GPU_EVIDENCE"):
        assert gpu and Path(path).parent == g._WORK
        parity = dict(before=len(original), after=len(stripped), bitwise_equal=True,
                      w_out_max_abs=w_out.abs().max().item(), max_abs_diff=max(outputs.values()),
                      outputs=outputs, input_shape=list(frames.shape), precision="BF16 autocast")
        g._save(Path(path), dict(gpu=native[0].g42._gpu(), files_sha256=g.files_sha256(), parity=parity))


@live
def test_source_inventory():
    assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns
    assert g.files_sha256() == {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in g._paths().items()}
    if SRC == g._SIM / "src":
        assert not (g._SIM / ".mirrored_commit").exists()
        assert g._sources() == g.files_sha256()
