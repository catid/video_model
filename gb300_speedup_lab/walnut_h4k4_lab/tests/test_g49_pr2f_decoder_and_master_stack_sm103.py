"""G49 installation, lifecycle, PR-2F regression and measurement contracts."""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gb300_speedup_lab.walnut_h4k4_lab import g49_pr2f_decoder_and_master_stack_sm103 as g

pr2f = pytest.mark.skipif(
    Path(g.g42.ck.__file__).resolve().parents[2] != g._SRC, reason="requires PR-2F")
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103")


def _tiny(mode):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=4, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, objbank_mode=mode, objbank_dim=16, objbank_num_parts=2,
        causal_temporal=mode == "none", hyena_backend="pytorch",
        use_iter_corr_2pass=True, ic2_causal_proto=True, mfbank_causal_best=True))


def _bridge():
    from gb300_speedup_lab.walnut_h4k4_lab import g39_pr2e_sliding_window_live_kd_sm103 as g39
    return g39.LiveKDBridge(_tiny("pos_bank"), _tiny("none"), fast=True)


def _regression(case):
    """Entry for fresh CPU processes. Hold real provider leases for the entire suite."""
    from second_opt.optimizers.common import CautiousAdamW
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = g._SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model

    files = sorted(directory.glob("test_pr2[bcdef]_*.py"))
    assert len(files) == 5
    with ExitStack() as stack:
        model = _model("pos_bank")
        opt = CautiousAdamW(model.parameters())
        if case in g._LEVERS or case == "baseline":
            g.g45._stack(stack, model, True)
            if case != "baseline":
                print("lever", g._pilot_lever(stack, case, model, opt), flush=True)
        elif case != "native":
            assert case in ("bridge_first", "master_first", "bank_free")
            if case == "bridge_first":
                bridge = stack.enter_context(_bridge())
            if case == "bank_free":
                model = _model("none")
                opt = CautiousAdamW(model.parameters())
            handle = stack.enter_context(g.install_pr2f_master_stack(
                model=model, optimizer=opt, enable_bank=case != "bank_free"))
            if case == "master_first":
                bridge = stack.enter_context(_bridge())
            if case != "bank_free":
                assert bridge.guard is not None and not bridge._closed
                from gb300_speedup_lab.walnut_h4k4_lab import (
                    g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
                )
                assert causal._CAUSAL_SHIM_REFS[0] and bridge.student.decoder.iter_corr is not None
            assert g.g49_status()["active"]
            print("installed", handle.report, flush=True)
        g35, g37, g36, g42 = g.g45._providers()

        def check_providers():
            if case not in ("native", "bank_free"):
                for status in (g35.g35_status, g37.g37_status, g36.g36_status,
                               g42.g42_status, g.g45.g45_status):
                    assert status()["active"], status.__name__

        check_providers()
        rc = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider",
                          "-k", "not test_v269_specs", *map(str, files)])
        check_providers()
        return rc


@pytest.fixture(autouse=True)
def _cleanup():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49)
        before = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            yield
        finally:
            g.uninstall_pr2f_master_stack()
            torch.backends.mkldnn.enabled = before


def test_lifecycle():
    assert not g.g49_status()["installed"]
    assert not g.uninstall_pr2f_master_stack()["active"]
    with pytest.raises(TypeError):
        g.install_pr2f_master_stack(object())
    with pytest.raises(TypeError):
        g.install_pr2f_master_stack(enable_bank=1)
    assert g._VERSION == "v2"


def test_candidate_isolation():
    conv = nn.Conv2d(16, 48, 3, padding=1)
    with ExitStack() as stack:
        report = g._pilot_lever(stack, "g27c_conv", conv, None)
        assert set(report) == {"model"}
        assert report["model"]["conv3x3_s1_sm103_patched"] == 1
        assert "forward" in vars(conv)
    assert "forward" not in vars(conv)


@pr2f
@pytest.mark.parametrize("lever, error", [
    ("g25b1", "G25-B1.*model"), ("g27a", "G27-A.*model"),
    ("g27c_conv", "G27-C.*model"), ("g27c_opt", "G27-C.*optimizer"),
])
def test_reject_preinstalled_levers(lever, error):
    from second_opt.optimizers.common import CautiousAdamW
    from second_opt.vos.gmoe.layers import SwiGLUMLP
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g25_1024_decoder_stem_fusions_sm103 as g25,
        g27_1024_mxfp8_dualquant_dswiglu_sm103 as g27a,
        g27_1024_conv_okls_sm103 as g27c,
    )

    model = SwiGLUMLP(128, 128) if lever == "g27a" else _tiny("none")
    opt = CautiousAdamW(model.parameters())
    install, status = {
        "g25b1": (lambda: g25.install_g25b1(model), lambda: g25.g25b1_status(model)),
        "g27a": (lambda: g27a.install_g27a(model, enable_tma_dualquant=False),
                 lambda: g27a.g27a_status(model)),
        "g27c_conv": (lambda: g27c.install_g27c(model=model),
                      lambda: g27c.g27c_status(model=model)["model"]),
        "g27c_opt": (lambda: g27c.install_g27c(optimizer=opt),
                     lambda: g27c.g27c_status(optimizer=opt)["optimizer"]),
    }[lever]
    with install():
        before = status()
        assert before["installed"] and before["refs"] == 1
        if lever == "g27a":
            assert before["report"]["gmoe_shared_swiglu_patched"] == 1
        with pytest.raises(RuntimeError, match=error):
            g.install_pr2f_master_stack(model, opt)
        assert not g.g49_status()["installed"] and not g.g45.g45_status()["installed"]
        # Loaded candidates on other instances must not block an installation.
        with g.install_pr2f_master_stack(nn.Identity()) as other:
            assert other.active
        assert status() == before
    with g.install_pr2f_master_stack(model, opt) as master:
        assert master.active and not master.report["levers"]


@pr2f
def test_reject_lever_on_reacquisition():
    from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as g27c

    model = nn.Conv2d(16, 48, 3, padding=1)
    with g.install_pr2f_master_stack(model) as master:
        with g27c.install_g27c(model=model), pytest.raises(RuntimeError, match="G27-C"):
            g.install_pr2f_master_stack(model)
        assert master.active and g.g49_status()["refs"] == 1


@pr2f
def test_reject_lever_acquired_by_hook():
    from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as g27c

    model = nn.Conv2d(16, 48, 3, padding=1)
    with pytest.raises(RuntimeError, match="G27-C"):
        g.install_pr2f_master_stack(model, g46_hook=g27c.install_g27c)
    assert not g27c.g27c_status(model)["model"]["installed"] and "forward" not in vars(model)
    assert not g.g49_status()["installed"]


def test_specs():
    assert set(g._SPECS) == set(g._ARMS)
    for i, arm in enumerate(g._ARMS):
        cfg = g._spec(arm)
        assert (int(cfg["chunk_carry_len"]), cfg["objbank_mode"]) == (
            (1, "none"), (3, "pos_bank"), (3, "pos_drm_presence"))[i]
        assert not cfg["fp8_linear"]
        assert cfg["seed"] == (1515 if i == 0 else 1414)


@pr2f
@pytest.mark.parametrize("banked", [True, False])
def test_install_and_restore(banked):
    from second_opt.vos import models, object_bank_v1 as bank
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from second_opt.optimizers.common import CautiousAdamW

    model = _tiny("pos_bank" if banked else "none")
    opt = CautiousAdamW(model.parameters())
    parameters = list(map(id, model.parameters()))
    keys = list(model.state_dict())

    def slots():
        return (models._drop_path, VideoGroupedMoE.forward, bank.update_object_bank_post_chunk,
                bank.compute_objbank_writer_aux_loss, bank.RevisedTBank1MidBranch.forward,
                models.DecoderIterCorr2Pass.forward, g.g42.ck._mf_bank_q2_bwd_impl,
                g.g42.ck._acv_q2_fwd_kernel)

    old = slots()
    a = g.install_pr2f_master_stack(model=model, optimizer=opt)
    b = g.install_pr2f_master_stack(model, opt, enable_bank=banked)
    assert a.active and b.active and a.report["enable_bank"] is banked
    assert g.g49_status()["active"] and g.g49_status()["refs"] == 2
    assert slots()[0] is not old[0] and slots()[1] is not old[1]
    assert (slots()[2:5] != old[2:5]) is banked
    assert set(a.report["levers"]) == set(g._WINNERS)
    assert set(a.report["stack"]) >= {g.g42._WAVE, g.g45._WAVE}
    if not banked:
        assert a.report["stack"] == [g.g45._providers()[1]._WAVE, g.g42._WAVE, g.g45._WAVE]
    assert list(map(id, model.parameters())) == parameters and list(model.state_dict()) == keys
    with pytest.raises(RuntimeError, match="switching"):
        g.install_pr2f_master_stack(nn.Linear(1, 1))
    assert a.uninstall()["refs"] == a.uninstall()["refs"] == 1
    assert not a.active and b.active
    assert not b.uninstall()["installed"]
    assert slots() == old


@pr2f
def test_hook_rollback_and_foreign_owners():
    from second_opt.vos import models

    model = _tiny("none")
    saved = models._drop_path
    assert g.g42.install_g42()["active"]

    @contextmanager
    def extra(*, model, optimizer):
        assert model is not None and optimizer is None
        yield
        raise RuntimeError("G46 failure")

    try:
        with pytest.raises(RuntimeError, match="G46 failure"):
            with g.install_pr2f_master_stack(model, g46_hook=extra) as lease:
                assert lease.report["stack"][-1] == "G46"
        assert g.g42.g42_status()["active"] and not g.g45.g45_status()["active"]
        assert models._drop_path is saved
        with g.install_pr2f_master_stack(model) as lease:
            foreign = models._drop_path = lambda x, *a: x
            assert not lease.active
        assert models._drop_path is foreign and g.g42.g42_status()["active"]
    finally:
        models._drop_path = saved
        g.g42.uninstall_g42()


@pr2f
@pytest.mark.parametrize("bridge_first", [True, False])
def test_scoped_g39(bridge_first):
    from second_opt.vos.models import DecoderIterCorr2Pass
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
    )

    external = DecoderIterCorr2Pass(32, 32, 1, fast_v2=True).eval()
    f = torch.randn(4, 32, 8, 8)
    prompt = torch.rand(1, 1, 32, 32)
    occ = torch.randn(1, 4)
    original = DecoderIterCorr2Pass.forward
    acquire = causal._acquire_causal_global_shims_locked

    def decode(n):
        return external(f, prompt, occ, B=1, T=4, query_only_last_n=n)

    with torch.no_grad(), ExitStack() as stack:
        full, suffix = decode(None), decode(2)
        assert full[0].size(0) == 4 and suffix[0].size(0) == 2
        if bridge_first:
            bridge = stack.enter_context(_bridge())
        stack.enter_context(g.install_pr2f_master_stack(_tiny("pos_bank")))
        if not bridge_first:
            bridge = stack.enter_context(_bridge())
        assert g.g49_status()["active"] and causal._CAUSAL_SHIM_REFS[0] > 0
        torch.testing.assert_close(decode(None), full, rtol=0, atol=0)
        torch.testing.assert_close(decode(2), suffix, rtol=0, atol=0)
        owned = bridge.student.decoder.iter_corr
        assert owned._g29_causal_ic2_owner_id == id(owned)
        with pytest.raises(ValueError, match="full chunks"):
            owned(f, prompt, occ, B=1, T=4, query_only_last_n=2)
        x = torch.randn(1, 4, 3, 64, 64)
        result = bridge(x, (x[:, 0, :1] > 0).float(), objbank_update_last_n=2)
        assert torch.isfinite(result.loss) and result.next_state is not None
    assert DecoderIterCorr2Pass.forward is original
    assert causal._acquire_causal_global_shims_locked is acquire


@gpu
def test_gpu_fullgraph():
    with g.install_pr2f_master_stack(nn.Identity(), enable_bank=False):
        x = g.g45._inputs()
        params = x[0], x[1], x[7], x[8]

        def loss(*args):
            return g.g42.ck._anchor_cv_q2_fwd_v1_op(*args)[0].sum()

        fn = torch.compile(loss, backend="inductor", dynamic=False, fullgraph=True)
        y = fn(*x)
        assert torch.isfinite(y)
        assert all(torch.isfinite(t).all() for t in torch.autograd.grad(y, params))
        assert min(g.g45.g45_status()["kernel_hits"].values()) > 0


@pr2f
def test_g25_preserves_borrowed_checkpoints():
    from second_opt.vos.models import build_vos_model
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g25_1024_decoder_stem_fusions_sm103 as g25,
        g29_400m_sub900_hyena_conv_attn_sm103 as trunk,
    )

    model = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_gmoe_a",
        t_len=4, img_size=32, hyena_backend="pytorch", objbank_mode="pos_bank")
    _, g37, _, _ = g.g45._providers()
    previous = g25._cnx_wide_bwd_op
    with ExitStack() as stack:
        g.g45._stack(stack, model, True)
        old = {k: m.forward for k, m in g37._regions(model, True)}
        with ExitStack() as pilot:
            report = g._pilot_lever(pilot, "g25b1", model, None)
            assert g25._cnx_wide_bwd_op is trunk._cnx_bwd
            assert set(report["checkpoints"]) == {"decoder.fuse_s4.1", "decoder.iter_corr.iter_fb_s4.1"}
            assert g37.g37_status()["active"]
            for k in report["checkpoints"]:
                fn = model.get_submodule(k).forward.__func__
                assert fn.__code__ is old[k].__func__.__code__
                assert fn.__wrapped__.__name__ == "_g25_convnext_block_forward"
        assert g37.g37_status()["active"]
        assert all(model.get_submodule(k).forward is f for k, f in old.items())
    assert g25._cnx_wide_bwd_op is previous


def test_measurement_gates():
    arm = g._ARMS[0]
    cfg = g._spec(arm)
    base = dict(arm=arm, mode="none", preset=cfg["model_preset"], seed=cfg["seed"],
                parameters=99, graft_tensors=0, optimizer=cfg["optimizer"],
                model_ref_img_size=512, chunk_carry_len=1, writer_aux_weight=0.,
                fast_stack=["walnut"], gpu="NVIDIA GB300", step_ms=[2.] * 6,
                ms_per_step=2., median_ms_per_step=2., peak_alloc_GiB=3.,
                graphs=1, graph_breaks=0, g42_hits=0, g45_hits=dict.fromkeys(g.g45._FAST, 0),
                variant="bare", warmup_and_measured_losses=[1.] * 12)
    fast = dict(base, variant="master", g42_hits=24, g45_hits=dict.fromkeys(g.g45._FAST, 48),
                ms_per_step=1., median_ms_per_step=1., peak_alloc_GiB=1., step_ms=[1.] * 6)
    stats = g._compare(arm, base, fast)
    assert stats["saved_ms_per_step"] == 1. and stats["saved_GiB"] == 2.
    for bad in (dict(graphs=0), dict(seed=0), dict(g42_hits=0), dict(step_ms=[1.] * 5),
                {g._LOSSES: [1.] * 11}, {g._LOSSES: [float("nan")] * 12}):
        with pytest.raises(ValueError):
            g._compare(arm, base, {**fast, **bad})
    for bad in (dict(model_ref_img_size=1024), dict(writer_aux_weight=0.1)):
        with pytest.raises(ValueError, match="wrong spec"):
            g._compare(arm, {**base, **bad}, {**fast, **bad})
    fast[g._LOSSES] = [1.001] + [1.] * 11
    assert g._compare(arm, base, fast)["max_abs_loss_delta"] > 1e-4


@pr2f
@pytest.mark.parametrize("field, invalid", [
    ("source_revision", g._COMMIT[:7]), ("specs", {}), ("max_abs_loss_delta_limit", 1e-3),
])
def test_reject_stale_metadata(field, invalid):
    report = dict(g._metadata(g._verify()), gpu="NVIDIA GB300", stale_sections=[])
    report[field] = invalid
    with pytest.raises(RuntimeError, match="stale G49 report"):
        g._validate(report)


@pr2f
def test_reused_pilot_requires_original_traces_and_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "_WORK", tmp_path)

    def run(arm, variant, warmup, iters, label):
        row = dict(arm=arm, variant=variant)
        g._save(tmp_path / f"{label}_{arm}_{variant}.json", row)
        return row

    monkeypatch.setattr(g, "_run", run)
    g._pilot(6, 6)
    hashes = g._verify()
    with pytest.raises(RuntimeError, match="stale G49 pilot provenance"):
        g._pilot_evidence({}, dict(hashes, module="changed"), "NVIDIA GB300")
    g._save(tmp_path / f"pilot_{g._ARMS[0]}_baseline.json", {"variant": "changed"})
    with pytest.raises(RuntimeError, match="stale G49 pilot provenance"):
        g._pilot_evidence({}, hashes, "NVIDIA GB300")


@pr2f
def test_saved_evidence_if_available():
    if g._OUTPUT.exists():
        assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns < g._OUTPUT.stat().st_mtime_ns
        evidence = json.loads(g._OUTPUT.read_text())
        g._validate(evidence)
        assert evidence["files_sha256"] == g.files_sha256()
        assert set(evidence["regression"]) == set(g._REGRESSIONS)
        assert all(pair["graph_breaks"] == 0 for pair in evidence["summary"].values())
        evidence["pilot"]["provenance"]["source_revision"] = "stale"
        with pytest.raises(RuntimeError, match="stale G49 pilot provenance"):
            g._validate(evidence)


@pr2f
def test_stale_handle_and_failed_acquisition():
    model = _tiny("none")
    old = g.install_pr2f_master_stack(model)
    g.uninstall_pr2f_master_stack()
    with g.install_pr2f_master_stack(model) as current:
        assert old.uninstall()["installed"] and current.active
        assert old.active is False
    with pytest.raises(ValueError, match="banked model"):
        g.install_pr2f_master_stack(_tiny("pos_bank"), enable_bank=False)
    assert not g.g49_status()["installed"]


@pr2f
@pytest.mark.parametrize("bridge_first", [False, True])
def test_borrow_five_providers(bridge_first):
    from second_opt.vos.models import DecoderIterCorr2Pass
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
        g29_400m_sub900_hyena_conv_attn_sm103 as trunk,
    )

    model = _tiny("pos_bank")
    g35, g37, g36, g42 = g.g45._providers()
    statuses = (g35.g35_status, g37.g37_status, g36.g36_status, g42.g42_status, g.g45.g45_status)
    with ExitStack() as baseline:
        g.g45._stack(baseline, model, True)
        slots = list(trunk._slots)
        with ExitStack() as outer:
            if bridge_first:
                outer.enter_context(_bridge())
                assert causal._CAUSAL_SHIM_REFS[0] > 0
            refs, forward = causal._CAUSAL_SHIM_REFS[0], DecoderIterCorr2Pass.forward
            with g.install_pr2f_master_stack(model) as master:
                assert master.active and all(f()["active"] for f in statuses)
            assert causal._CAUSAL_SHIM_REFS[0] == refs and DecoderIterCorr2Pass.forward is forward
            assert all(a is b for a, b in zip(slots, trunk._slots, strict=True))
        assert all(f()["active"] for f in statuses)
    assert not g.g45.g45_status()["installed"]


def _checkpoint_model():
    from second_opt.vos import models, pre_mem_vis

    model = nn.Module()
    model.config = SimpleNamespace(objbank_mode="none")
    model.mid_corr_block = nn.Module()
    model.mid_corr_block.vis_pre_head = pre_mem_vis.PreMemVisHead(32)
    dec = model.decoder = nn.Module()
    dec.fuse_s4 = nn.Sequential(nn.Identity(), models.ConvNeXtBlock2D(32))
    dec.iter_corr = nn.Module()
    dec.iter_corr.iter_fb_s4 = nn.Sequential(nn.Identity(), models.ConvNeXtBlock2D(32))
    dec.fuse_s2 = nn.Sequential(models.FastUpsampleFuse2x(32, 16, 16))
    return model


@pr2f
@pytest.mark.parametrize("source", ["borrowed", "hook", "forced_bank"])
def test_incompatible_bank_free_checkpoints_roll_back(source):
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
    )

    @contextmanager
    def five_waves(*, model, optimizer):
        with ExitStack() as stack:
            g.g45._stack(stack, model, True)
            yield

    model = _checkpoint_model()
    g35, g37, g36, g42 = g.g45._providers()
    regions = dict(g37._regions(model, True))
    acquire = causal._acquire_causal_global_shims_locked
    with ExitStack() as caller:
        if source == "borrowed":
            del model.config  # Exercise enable_bank=False without a mode hint.
            g37.install_g37_pr2d_full_stack(model)
            caller.callback(g37.uninstall_g37_pr2d_muladd_and_decoder_vram)
            assert g37.g37_status()["active"]
        before = [vars(m).get("forward") for m in regions.values()]
        with pytest.raises(RuntimeError, match="Incompatible bank-free G37 checkpoints"):
            g.install_pr2f_master_stack(model, enable_bank=source == "forced_bank",
                                        g46_hook=five_waves if source == "hook" else None)
        assert not g.g49_status()["installed"]
        assert causal._acquire_causal_global_shims_locked is acquire
        assert all(vars(m).get("forward") is old for m, old in zip(regions.values(), before, strict=True))
        assert g37.g37_status()["active"] is (source == "borrowed")
        assert not any(s()["installed"] for s in (g36.g36_status, g42.g42_status, g.g45.g45_status))
    assert not g35.g35_status()["installed"] and not g37.g37_status()["installed"]
    with g.install_pr2f_master_stack(model) as master:
        assert master.report["checkpoints"] == ["decoder.fuse_s2.0"]


@pr2f
def test_bank_free_checkpoint_scope():
    model = _checkpoint_model()
    dec = model.decoder
    regions = dict(g.g45._providers()[1]._regions(model, True))
    assert len(regions) == 4
    # Simulate an existing per-instance binding in Walnut's fast stack.
    leaf = dec.fuse_s4[1]
    original = leaf.forward
    leaf.forward = original
    with g.install_pr2f_master_stack(model, enable_bank=False) as handle:
        assert handle.report["checkpoints"] == ["decoder.fuse_s2.0"]
        assert leaf.forward is original and "forward" in vars(dec.fuse_s2[0])
    assert leaf.forward is original
    assert all("forward" not in vars(m) for m in regions.values() if m is not leaf)
