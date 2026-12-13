"""G46 lifecycle, PR-2F semantics and paired benchmark gates."""
import copy
import hashlib
import json
import os
import sys
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from gb300_speedup_lab.walnut_h4k4_lab import g46_pr2f_g24_g26_trunk_stack_sm103 as g


_PR2F = Path(g.attn.__file__).resolve().parents[2] == g._SRC
pr2f = pytest.mark.skipif(not _PR2F, reason="requires the pinned PR-2F mirror")
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103")


def _regression():
    """Run the mirrored suites in a fresh CPU process with real G46 leases."""
    from second_opt.optimizers.common import CautiousAdamW

    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(2)
    directory = g._SRC.parent / "tests"
    sys.path.insert(0, str(directory))
    from test_pr2b_g1_and_streaming_objbank import _model

    files = sorted(directory.glob("test_pr2[bcdef]_*.py"))
    assert len(files) == 5
    model = _model("pos_bank")
    with ExitStack() as stack:
        g._stack(stack, model, optimizer=CautiousAdamW(model.parameters()), enable_bank=True)
        assert g.g46_status()["active"] and g.g49.g49_status()["active"]
        # The v269 launcher and donor files live outside the mirror.
        rc = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider",
                          "-k", "not test_v269_specs", *map(str, files)])
        assert g.g46_status()["active"] and g.g49.g49_status()["active"]
        return rc


@pytest.fixture(autouse=True)
def clean():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        before = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        try:
            yield
        finally:
            torch.backends.mkldnn.enabled = before
            g.uninstall_g46()


@pr2f
def test_pins_and_harness(monkeypatch):
    files = g._verify()
    assert files["module"] == hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()
    assert files["tests"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert (g._SRC.parent / ".mirrored_commit").read_text().strip() == g._COMMIT
    assert g._PROVENANCE == ("seed", "mode", "parameters", "graft_tensors", "chunk_carry_len")
    path = sys.path.copy()
    h = g._load_harness()
    assert path == sys.path
    assert h.SRC == g._SRC and h.WORK == g._WORK and h.PROFILE_ARM is None
    assert (h.HW, h.T, h.MBS, h.GA, h.WARMUP, h.ITERS) == (1024, 16, 2, 2, 6, 6)
    assert g._VERSION == "v3" and g._BASELINE_COMMIT == "2d50641"
    assert g._COMMIT.startswith("ddfe4af") and g.g49._VERSION == "v2"
    assert h.ARMS == g._ARMS == ("b6_clean_v294", "a1b_pos_bank", "a1d_pos_drm_presence")
    for arm in g._ARMS:
        cfg = h.spec(arm)
        assert cfg["objbank_mode"] == ("none" if arm == g._ARMS[0] else arm.split("_", 1)[1])
        assert int(cfg["chunk_carry_len"]) == (1 if arm == g._ARMS[0] else 3)
    for key in ("g49", "g30", "hyena_nd", "g29_student"):
        assert files[key] == g._PINNED[key]
        with monkeypatch.context() as patch:
            patch.setitem(g._PINNED, key, "stale")
            with pytest.raises(RuntimeError, match=key):
                g._verify()


def _owners():
    from second_opt.vos.gmoe import layers
    from second_opt.vos.sm103_speedups import g8_gmoe_gather_opt as g8

    return (g.attn._s15_cudnn_fp8_exec_bwd, g.models.VOSHybridBlock._run_norm1_qkv_pending,
            g.g1._impl_pre_fft_btchw_saved_bwd, g8._bwd_v2_impl,
            g.hyena_nd.nvsubq_fused_fftconv2d_btchw, layers.VideoGroupedMoE.forward)


@pr2f
@pytest.mark.parametrize("banked", [False, True])
def test_stack_ownership_and_idempotence(banked):
    original = _owners()
    assert not g.g46_status()["installed"]
    info = g.install_g46(enable_bank=banked)
    assert info == g.install_g46(enable_bank=banked) == g.g46_status()
    assert info["active"] and not info["enable_g24"]
    assert info["levers"] == ["g26a", "g26b"]
    assert g.g49.g49_status()["enable_bank"] is banked
    assert g.g35.g35_status()["active"] is banked and g.g36.g36_status()["active"] is banked
    providers = (g.g35, g.g37, g.g36) if banked else (g.g37,)
    suffix = tuple(m._WAVE for m in (*providers, g.g42, g.g45, g.g49, g))
    assert info["stack"][-len(suffix):] == suffix
    assert all(x is not y for x, y in zip(_owners()[:3], original[:3], strict=True))
    assert _owners()[3:5] == original[3:5]
    assert not info["hits"]
    with pytest.raises(RuntimeError, match="options"):
        g.install_g46(enable_g24=True)
    g.uninstall_g46()
    assert not g.uninstall_g46()["installed"]
    assert original == _owners()
    assert not g.g35.g35_status()["installed"] and not g.g49.g49_status()["installed"]


@pr2f
@pytest.mark.parametrize("lever", g._LEVERS)
def test_pilot_borrows_baseline(lever):
    with ExitStack() as parent:
        g._stack(parent, None, False)
        before = _owners()
        with ExitStack() as child:
            g._stack(child, None, lever=lever)
            status = g.g46_status()
            assert status["active"] and status["levers"] == [lever]
            assert status["enable_g24"] == (lever == "g24")
            assert [i for i, (a, b) in enumerate(zip(before, _owners(), strict=True)) if a is not b] == {
                "g24": [4], "g26a": [0, 1], "g26b": [2],
            }[lever]
        assert before == _owners() and g._baseline_active()
    assert not g.g45.g45_status()["installed"]


@pr2f
def test_transactional_failure(monkeypatch):
    before = _owners()
    real = g._Installation.bind

    def fail(self, owner, *args, **kw):
        if owner is g.g1:
            raise RuntimeError("injected")
        real(self, owner, *args, **kw)

    monkeypatch.setattr(g._Installation, "bind", fail)
    with pytest.raises(RuntimeError, match="injected"):
        g.install_g46(enable_g24=True)
    assert not g.g46_status()["installed"]
    assert not any(fn()["installed"] for fn in (g.g35.g35_status, g.g37.g37_status, g.g36.g36_status,
                                                g.g42.g42_status, g.g45.g45_status, g.g49.g49_status))
    assert _owners() == before


@pr2f
def test_foreign_and_stale_dispatch(monkeypatch):
    key = "_impl_pre_fft_btchw_saved_bwd"
    monkeypatch.setattr(g.g1, key, lambda *a: "upstream")
    g.install_g46()
    stale = getattr(g.g1, key)
    foreign = object()
    monkeypatch.setattr(g.g1, key, foreign)
    assert not g.g46_status()["active"]
    with pytest.raises(RuntimeError, match="changed"):
        g.install_g46()
    g.uninstall_g46()
    assert getattr(g.g1, key) is foreign
    assert stale(*([object()] * 17)) == "upstream"


def test_bad_install_arguments():
    with pytest.raises(TypeError):
        g.install_g46(object())
    with pytest.raises(ValueError):
        g.install_g46(enable_g24=1)
    with pytest.raises(ValueError):
        g.install_g46(enable_g24a1=1)
    with pytest.raises(ValueError):
        g.install_g46(enable_g26a=False, enable_g26b=False)
    with pytest.raises(TypeError):
        g.install_g46(enable_g26c=True)
    with pytest.raises(ValueError):
        g._selection("g26c", False)
    assert not g.g46_status()["installed"]


@pr2f
def test_g24a1_alias():
    original = _owners()
    info = g.install_g46(enable_g24a1=True)
    assert info["active"] and info["enable_g24"] and info["levers"] == list(g._LEVERS)
    assert info == g.install_g46(enable_g24=True)
    assert _owners()[4] is not original[4]
    g.uninstall_g46()
    assert _owners() == original
    with g.install_pr2f_trunk_stack(enable_g24a1=True, enable_g26a=False, enable_g26b=False) as info:
        assert info["levers"] == ["g24"]


@pr2f
def test_gmoe_cpu_restores_model():
    from second_opt.vos.gmoe import layers

    model = layers.VideoGroupedMoE(32, 2, 8, 2, 16, 32, score="sigmoid", stabilize_v2=True)
    x = torch.randn(5, 32, requires_grad=True)
    ref = model(x, return_aux=True)
    params = tuple(model.parameters())
    keys = tuple(model.state_dict())
    expected = torch.autograd.grad(ref[0].sum() + ref[1], x)[0]
    assert "forward" not in vars(model)
    s = g.install_g46(model)
    assert "forward" not in s["patches"] and "forward" not in vars(model) and g._baseline_active()
    assert all(p is q for p, q in zip(params, model.parameters(), strict=True))
    assert keys == tuple(model.state_dict())
    y, aux = model(x, return_aux=True)
    assert torch.equal(y, ref[0]) and torch.equal(aux, ref[1])
    assert torch.equal(torch.autograd.grad(y.sum() + aux, x)[0], expected)
    with pytest.raises(RuntimeError, match="models"):
        g.install_g46(torch.nn.Identity())
    g.uninstall_g46()
    assert "forward" not in vars(model)


@pytest.fixture(scope="module")
def gpu_results():
    gradients, causality = {}, {}
    yield gradients, causality
    path = os.environ.get("G46_GPU_REPORT")
    if path:
        evidence = dict(gpu1_device=g.g42._gpu(), gpu1_gradients=gradients,
                        gpu1_causality=causality, audit_sm103a=g.audit_sm103a())
        Path(path).write_text(json.dumps(evidence, allow_nan=False))


@pr2f
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_causal_packed_kv(k, device, gpu_results):
    # Head dim 128 exercises the dimension the old G26-A installer would wrap.
    block = g.models.VOSHybridBlock(
        128, 256, "A", (4, 2, 2), head_dim=128, use_3d_rope=False, rope_mode="none",
        causal_temporal=True, asym_kv_pool=True, asym_kv_min_hw=1, asym_kv_topk_k=k,
        hyena_backend="pytorch", use_value_resid=True, asym_kv_v0_resid_mode="exact_gather",
    ).to(device).eval()
    x = torch.randn(1, 4, 2, 2, 128, device=device, requires_grad=True)
    kw = dict(is_causal=True, salience_map=x[..., 0], return_kv=True)
    expected, _ = block.mixer(x, **kw)
    expected_grad, = torch.autograd.grad(expected.square().sum(), x)
    g.install_g46(block)
    y, (keys, values) = block.mixer(x, **kw)
    assert torch.equal(y, expected)
    grad, = torch.autograd.grad(y.square().sum(), x, retain_graph=True)
    torch.testing.assert_close(grad, expected_grad)
    assert keys._topk_geometry == values._topk_geometry == ((4, 2, 2), 0, 2, k)
    assert values.v0_layout == "packed_topk"
    shared = block.mixer(x, external_kv=(keys.clone(), values), is_causal=True)
    checks = []
    for end in range(1, 4):
        grad, = torch.autograd.grad(shared[:, :end].square().sum(), x, retain_graph=True)
        assert grad[:, :end].abs().sum() > 0 and not grad[:, end:].count_nonzero()
        changed = x.detach().clone()
        changed[:, end:].normal_()
        changed.requires_grad_()
        perturbed, _ = block.mixer(changed, is_causal=True, salience_map=changed[..., 0], return_kv=True)
        torch.testing.assert_close(perturbed[:, :end], y[:, :end], atol=0, rtol=0)
        checks.append(dict(cutoff=end, future_grad_max_abs=grad[:, end:].abs().max().item(),
                           prefix_delta_max_abs=(perturbed[:, :end] - y[:, :end]).abs().max().item()))
    if device == "cuda":
        gpu_results[1][f"packed_k{k}"] = checks
    with pytest.raises(ValueError, match="geometry"):
        block.mixer(x, external_kv=(keys.clone(), values.clone()), is_causal=True)


@pr2f
def test_cpu_and_meta_passthrough(monkeypatch):
    for dev in ("cpu", "meta"):
        x = torch.empty((2, 16, 64, 64, 2048), device=dev) if dev == "meta" else torch.empty(1)
        sentinel = object()

        def prev(*a, **kw):
            return sentinel

        assert g._prefft(None, prev, *([x] * 12), True, x, x, 1e-6, False) is sentinel
        assert g._attention(None, prev, *([x] * 10)) is sentinel
        assert g._fft(None, prev, x, x, x, 63, 63, 128) is sentinel
    ring = torch.zeros(6, dtype=torch.int32)
    monkeypatch.setattr(g.attn, "_S15_DS_RINGS", {"test": ring})
    assert g._ds_slot(ring.device, ring.data_ptr()) is None
    g._ds_slot(ring.device, ring.data_ptr() + 20).fill_(1.25)
    assert ring.view(torch.float32)[5] == 1.25


def _pair(arm, variant="g46", enable_g24=False):
    selected = g._selection(variant, enable_g24)
    cfg = g.g49._spec(arm)
    banked = arm != g._ARMS[0]
    providers = [g.g37._WAVE, g.g42._WAVE, g.g45._WAVE]
    if banked:
        providers = ["G28-C1", "G29-400M-Sub900", "G30-Attention", "G31-TBank1",
                     "G32-TBank1-Stacked-AMP", g.g35._WAVE, g.g37._WAVE, g.g36._WAVE, g.g42._WAVE, g.g45._WAVE]
    checkpoints = ["decoder.fuse_s2.0"]
    if banked:
        checkpoints = ["mid_corr_block.vis_pre_head", "decoder.fuse_s4.1",
                       "decoder.iter_corr.iter_fb_s4.1", *checkpoints]
    master = dict(wave=g.g49._WAVE, version="v2", active=True, enable_bank=banked,
                  installed=True, refs=1, g39_compat=True, stack=providers, checkpoints=checkpoints, levers={})
    base = dict(
        arm=arm, seed=cfg["seed"], mode=cfg["objbank_mode"], parameters=100, graft_tensors=20 if banked else 0,
        chunk_carry_len=int(cfg["chunk_carry_len"]), preset=cfg["model_preset"], optimizer=cfg["optimizer"],
        model_ref_img_size=512, writer_aux_weight=float(cfg["objbank_writer_aux_weight"]), fast_stack=["walnut"],
        variant="baseline", files_sha256=g.files_sha256() if _PR2F else g._PINNED.copy(),
        levers=[], hits=0, kernel_hits=g._counters(), graph_breaks=0, unique_graphs=18 if banked else 16,
        gpu="NVIDIA GB300", ms_per_step=3.,
        g49=master, waves=[*master["stack"], g.g49._WAVE],
        g42_hits=24, g45_kernel_hits=dict.fromkeys(g.g45._FAST, 48),
        deterministic_algorithms=False, step_ms=[3.] * 6,
        median_ms_per_step=3., peak_alloc_GiB=16., warmup_and_measured_losses=[.25] * 12,
    )
    hits = g._expected_hits(6, 6, selected)
    fast = dict(copy.deepcopy(base), variant=variant, levers=list(selected), hits=sum(hits.values()),
                kernel_hits=hits, step_ms=[2.] * 6, ms_per_step=2., median_ms_per_step=2., peak_alloc_GiB=15.,
                waves=base["waves"] + [g._WAVE])
    return base, fast


@pytest.mark.parametrize("arm", g._ARMS)
def test_paired_training(arm):
    a, b = _pair(arm)
    pair = g._compare(arm, a, b)
    assert pair["exact_loss"] and pair["max_abs_loss_delta"] == 0.
    assert (pair["delta_ms_median"], pair["speedup"], pair["saved_GiB"]) == (-1., 1.5, 1.)
    assert b["kernel_hits"] == dict(tc_fft128=0, bwd_pad128=96, bf16_norm1_asymkv_qkv_fwd=96,
                                    prefft_bwd=96)
    b[g._LOSSES][-1] += .00009
    b[g._LOSSES][0] -= .00001
    b[g._LOSSES][1] += .00002
    pair = g._compare(arm, a, b)
    assert pair["within_loss_limit"] and not pair["exact_loss"]
    assert pair["step0_abs_loss_delta"] == pytest.approx(.00001)
    assert pair["step1_abs_loss_delta"] == pytest.approx(.00002)
    assert pair["per_step_abs_loss_delta"] == pytest.approx([.00001, .00002] + [0.] * 9 + [.00009])
    assert pair["max_abs_loss_delta"] == pytest.approx(.00009)
    b[g._LOSSES][5] += .00011
    pair = g._compare(arm, a, b)
    assert pair["max_abs_loss_delta"] == pytest.approx(.00011)
    assert not pair["within_loss_limit"]
    for step in (0, 1):
        old = b[g._LOSSES][step]
        b[g._LOSSES][step] = a[g._LOSSES][step] + .00011
        with pytest.raises(RuntimeError, match="step0/1 loss delta"):
            g._compare(arm, a, b)
        b[g._LOSSES][step] = old


@pytest.mark.parametrize("key", g._PROVENANCE)
def test_provenance_must_match_and_be_typed(key):
    arm = g._ARMS[0]
    a, b = _pair(arm)
    b[key] = "wrong" if key == "mode" else a[key] + 1
    with pytest.raises(RuntimeError, match=key):
        g._compare(arm, a, b)
    a[key] = b[key] = True
    with pytest.raises(RuntimeError, match=key):
        g._compare(arm, a, b)
    del b[key]
    with pytest.raises(RuntimeError, match=key):
        g._compare(arm, a, b)


@pytest.mark.parametrize("bad", ["nan", "inf", "median", "short", "warmup", "peak", "stack", "g42",
                                 "g45", "disabled", "expected", "extra", "baseline", "determinism", "files",
                                 "breaks", "graphs", "bool_breaks", "bool_graphs", "mean"])
def test_invalid_evidence(bad):
    arm = g._ARMS[0]
    a, b = _pair(arm)
    if bad == "baseline":
        a["hits"] = 1
    else:
        b.update(dict(
            nan={g._LOSSES: [float("nan")] * 12}, inf=dict(step_ms=[float("inf")] + [2.] * 5),
            median=dict(median_ms_per_step=1.), short=dict(step_ms=[2.] * 5),
            warmup={g._LOSSES: [.25] * 11}, peak=dict(peak_alloc_GiB=False), stack=dict(waves=[]),
            g42=dict(g42_hits=25), g45=dict(g45_kernel_hits=dict.fromkeys(g.g45._FAST, 47)),
            disabled=dict(kernel_hits=dict(b["kernel_hits"], tc_fft128=1)),
            expected=dict(kernel_hits=dict(b["kernel_hits"], bwd_pad128=95, prefft_bwd=97)),
            extra=dict(hits=b["hits"] + 1), determinism=dict(deterministic_algorithms=True),
            files=dict(files_sha256={}), breaks=dict(graph_breaks=1), graphs=dict(unique_graphs=0),
            bool_breaks=dict(graph_breaks=False), bool_graphs=dict(unique_graphs=True), mean=dict(ms_per_step=3.),
        )[bad])
    with pytest.raises(RuntimeError):
        g._compare(arm, a, b)


def test_g24_opt_in_records_drift():
    arm = g._ARMS[1]
    a, b = _pair(arm, enable_g24=True)
    b[g._LOSSES][0] = .5
    assert b["kernel_hits"]["tc_fft128"] == 96
    pair = g._compare(arm, a, b, enable_g24=True)
    assert pair["max_abs_loss_delta"] == .25 and not pair["within_loss_limit"]
    with pytest.raises(RuntimeError):
        g._compare(arm, a, b)


def _example_evidence():
    """Small in-memory fixture for the JSON contract only."""
    tests = {f"pytest_cpu_{name}": "37 passed, 58 skipped" for name in g.g49._TREES}
    tests.update(pytest_cpu_pr2f="86 passed, 9 skipped", pytest_cpu_pr2f_g46="230 passed, 1 deselected",
                 pytest_gpu1_pr2f="95 passed")
    gradients = {}
    for case, (keys, _) in g._GRADIENTS.items():
        errors = dict.fromkeys(keys, .001)
        row = gradients[case] = dict(fp32_rel_l2=errors)
        if case in ("g26a_blhd", "g26a_bhld"):
            row.update(native_rel_l2=dict.fromkeys(("dq", "dk", "dv"), 0.), dq_changed=0,
                       ds_amax=.01, guarded_ds_amax=1.25)
        if case.startswith("g26b"):
            row.update(native_fp32_rel_l2=errors, native_rel_l2=dict.fromkeys(keys, 0.))
    causal = {key: [dict(cutoff=i, future_grad_max_abs=0., prefix_delta_max_abs=0.) for i in ends]
              for key, ends in g._CUTOFFS.items()}
    audit = []
    for name, count in g._KERNELS.items():
        for _ in range(count):
            modes = {m: dict(registers=32, stack=0, spill_loads=0, spill_stores=0) for m in g.g42._MODES}
            audit.append(dict(kernel=name, target="sm_103a", by_mode=modes, ptx_sha256=f"{len(audit):064x}",
                              stack=0, spill_stores=0, spill_loads=0, registers_by_mode=dict.fromkeys(modes, 32),
                              spill_bytes_by_mode=dict.fromkeys(modes, 0)))
    return dict(tests, gpu1_device="NVIDIA GB300", gpu1_gradients=gradients, gpu1_causality=causal, audit_sm103a=audit)


@pr2f
@pytest.mark.parametrize("variant", ["g46", *g._LEVERS])
def test_both_orders_and_all_arms(monkeypatch, variant):
    seen = []
    args = Namespace(warmup=6, iters=6, enable_g24=False)

    def run(arm, name, options):
        assert options is args
        seen.append((arm, name))
        return _pair(arm, variant)[name != "baseline"]

    # Exercise the real pairing and serialization entirely in memory.
    written = {}
    monkeypatch.setattr(g, "_run", run)
    monkeypatch.setattr(g, "_test_evidence", _example_evidence)
    monkeypatch.setattr(g.g42, "_gpu", lambda: "NVIDIA GB300")
    monkeypatch.setattr(Path, "write_text", lambda p, data: written.update({p: data}))
    monkeypatch.setattr(Path, "read_text", lambda p: written[p] if p in written else p.read_bytes().decode())
    monkeypatch.setattr(Path, "replace", lambda p, dest: written.update({dest: written.pop(p)}))
    g._bench(args, variant)
    assert seen == [(arm, name) for order in (("baseline", variant), (variant, "baseline"))
                    for arm in g._ARMS for name in order]
    output, = written
    assert g._OUTPUT == g._ROOT / "walnut_h4k4_runs/g46_pr2f_g24_g26_trunk_stack_gb300_bench.json"
    assert output == (g._OUTPUT if variant == "g46" else g._WORK / f"{variant}_pilot.json")
    data = json.loads(written[output])
    assert data["levers"] == (list(g._DEFAULT) if variant == "g46" else [variant])
    assert data["baseline_commit"] == "2d50641" and data["source_commit"] == "ddfe4af"
    assert data["max_abs_loss_delta"] == data["max_step0_abs_loss_delta"] == data["max_step1_abs_loss_delta"] == 0.
    for invalid in ("NVIDIA H100", "other GB300", None):
        with pytest.raises(RuntimeError):
            g._validate(dict(data, gpu=invalid))
    if variant == "g46":
        assert data["version"] == "v3" and data["pytest_gpu1_pr2f"] == "95 passed"
        for key in ("pytest_gpu1_pr2f", "pytest_cpu_pr2f", "pytest_cpu_fv3"):
            with pytest.raises(RuntimeError, match="pytest"):
                g._validate(dict(data, **{key: "1 passed"}))
        for key in ("gpu1_gradients", "gpu1_causality", "audit_sm103a"):
            with pytest.raises(RuntimeError):
                g._validate(dict(data, **{key: None}))
        for path, bad in (
            (("pytest_gpu1_pr2f",), "94 passed, 1 skipped"),
            (("gpu1_device",), "CPU"),
            (("gpu1_gradients", "g26a_blhd", "native_rel_l2", "dk"), .001),
            (("gpu1_gradients", "g26a_bhld", "fp32_rel_l2", "dq"), float("nan")),
            (("gpu1_gradients", "g26b_causal", "fp32_rel_l2", "dw_temporal"), .02),
            (("gpu1_gradients", "g26b_noncausal", "native_rel_l2", "dx_q"), True),
            (("gpu1_causality", "packed_k1", 0, "future_grad_max_abs"), 1e-9),
            (("gpu1_causality", "g26b", 0, "prefix_delta_max_abs"), False),
            (("audit_sm103a",), data["audit_sm103a"][1:]),
            (("audit_sm103a", 0, "by_mode", "RA2", "spill_stores"), 4),
            (("audit_sm103a", 0, "spill_bytes_by_mode", "O3"), 1),
            (("audit_sm103a", 0, "by_mode", "RUL2", "stack"), 1),
            (("audit_sm103a", 0, "ptx_sha256"), data["audit_sm103a"][1]["ptx_sha256"]),
        ):
            invalid = target = copy.deepcopy(data)
            for step in path[:-1]:
                target = target[step]
            target[path[-1]] = bad
            with pytest.raises(RuntimeError):
                g._validate(invalid)
    pair = data["arms"][g._ARMS[0]]
    assert pair["per_step_abs_loss_delta"] == [0.] * 12
    for key in ("step0_abs_loss_delta", "step1_abs_loss_delta", "per_step_abs_loss_delta"):
        old = pair[key]
        pair[key] = 1.
        with pytest.raises(RuntimeError, match="provenance"):
            g._validate(data)
        pair[key] = old
    data["max_step1_abs_loss_delta"] = 1.
    with pytest.raises(RuntimeError, match="summary"):
        g._validate(data)
    data["max_step1_abs_loss_delta"] = 0.
    data["reverse_order_checks"][g._ARMS[0]]["order"].reverse()
    with pytest.raises(RuntimeError, match="provenance"):
        g._validate(data)


@pr2f
def test_saved_results_if_present():
    if g._OUTPUT.exists():
        data = json.loads(g._OUTPUT.read_text())
        assert g._MODULE.stat().st_mtime_ns < g._TESTS.stat().st_mtime_ns
        if g._OUTPUT.stat().st_mtime_ns <= g._TESTS.stat().st_mtime_ns:
            # Keep pre-edit measurements as historical evidence only.
            assert data["files_sha256"] != g.files_sha256()
            with pytest.raises(RuntimeError, match="stale"):
                g._validate(data)
        else:
            g._validate(data)
        assert data["levers"] == list(g._DEFAULT)
        assert data["max_step0_abs_loss_delta"] <= 1e-4
        assert data["max_step1_abs_loss_delta"] <= 1e-4
        for section, _ in g._orders("g46"):
            for pair in data[section].values():
                deltas = [abs(a - b) for a, b in zip(pair["baseline"][g._LOSSES],
                                                     pair["g46"][g._LOSSES], strict=True)]
                assert max(deltas[:2]) <= 1e-4
                assert pair["max_abs_loss_delta"] == max(deltas)
                assert pair["within_loss_limit"] is (max(deltas) <= 1e-4)


def test_cli_pilot(monkeypatch):
    calls = []
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: None)
    monkeypatch.setattr(g, "_bench", lambda args, lever: calls.append((lever, args.warmup, args.iters)))
    monkeypatch.setattr(sys, "argv", [str(g._MODULE), "--pilot", "g26b", "--warmup", "2", "--iters", "3"])
    g.main()
    assert calls == [("g26b", 2, 3)]
    calls.clear()
    monkeypatch.setattr(sys, "argv", [str(g._MODULE), "--pilot"])
    g.main()
    assert calls == [("g26a", 6, 6), ("g26b", 6, 6)]
    calls.clear()
    monkeypatch.setattr(sys, "argv", [str(g._MODULE), "--pilot", "--enable-g24"])
    g.main()
    assert calls == [("g24", 6, 6), ("g26a", 6, 6), ("g26b", 6, 6)]


@pr2f
def test_trunk_hook_nested_leases():
    with g.install_pr2f_trunk_stack(enable_g24=True) as info:
        assert info["active"] and info["enable_g24"] and not g.g49.g49_status()["installed"]
        with g.install_pr2f_trunk_stack(enable_g24=True) as nested:
            assert nested == info
        assert g.g46_status() == info
    assert not g.g46_status()["installed"]


@pr2f
def test_lost_master_cannot_be_replaced_behind_g46():
    g.install_g46()
    g.g49.uninstall_pr2f_master_stack()
    assert not g.g46_status()["active"]
    with g.g49.install_pr2f_master_stack() as replacement:
        assert replacement.active and not g.g46_status()["active"]
        g.uninstall_g46()
        assert replacement.active


@pr2f
def test_scope_cannot_release_later_install():
    with ExitStack() as stack:
        g._stack(stack, None)
        g.uninstall_g46()
        g.install_g46(enable_g24=True)
    assert g.g46_status()["active"] and g.g46_status()["enable_g24"]


@pr2f
@pytest.mark.parametrize("pending", [True, False])
def test_production_asymkv_schema_on_meta(monkeypatch, pending):
    with torch.device("meta"):
        block = g.models.VOSHybridBlock(
            2048, 4096, "A", (16, 64, 64), head_dim=128, use_3d_rope=False, rope_mode="none",
            causal_temporal=False, asym_kv_pool=True, hyena_backend="pytorch",
        )
        x = torch.empty(2, 65544, 2048, dtype=torch.bfloat16, requires_grad=True)
    g.install_g46(block)
    monkeypatch.setattr(g.g30, "_sm103", lambda t: True)
    total, y, q, k, v, fused = block._run_norm1_qkv_pending(
        x, torch.empty_like(x) if pending else None, thw=(16, 64, 64), n_prefix_tokens=8, return_y=False,
    )
    assert fused and y is None and total.shape == q.shape == x.shape
    assert k.shape == v.shape == (2, 19464, 2048)
    assert all(t.requires_grad for t in (q, k, v))
    assert not g.g46_status()["hits"]


@pytest.mark.parametrize("blhd", [True, False])
def test_pad128_launch_abi(monkeypatch, blhd):
    # Check every launch against the audited function signature on meta tensors.
    import inspect

    launches = []

    class Capture:
        def __init__(self, kernel):
            self.sig = inspect.signature(kernel.fn)

        def __getitem__(self, grid):
            def launch(*args, num_warps, num_stages, maxnreg, **kw):
                self.sig.bind(*args, **kw)
                launches.append((grid, kw))
            return launch

    for key in ("_g26_exact_guard_and_kvpad_partials_kernel", "_g26_finalize_do_scales_and_guard_kernel",
                "_g26_fixup_sub88_dq_rows_kernel"):
        monkeypatch.setattr(g.g26a, key, Capture(getattr(g.g26a, key)))

    def fp8(n):
        shape = (2, n, 16, 128) if blhd else (2, 16, n, 128)
        return g.g30._physical(torch.empty(shape, device="meta", dtype=torch.float8_e4m3fn), blhd)

    def cu(q, kp, vp, o, do, stats, qs, bs, sm, dtype, ds_amax_ptr):
        assert kp.shape == vp.shape == (2, 16, 19584, 128)
        assert kp.is_contiguous() != blhd
        assert q.shape == o.shape == do.shape == (2, 16, 65544, 128)
        return tuple(t.to(dtype) for t in (q, kp, vp))

    q, k = fp8(65544), fp8(19464)
    args = (q, k, k, q.bfloat16(), q, torch.empty(2, 16, 65544, 1, device="meta"),
            torch.empty(4, device="meta"), torch.empty(3, device="meta"), 128 ** -.5, torch.bfloat16)
    dq, dk, dv = g._bwd_pad128(cu, args, None)
    assert dq.shape == q.shape and dk.shape == dv.shape == k.shape
    assert [grid for grid, kw in launches] == [(1216,), (1,), (32,)]
    assert launches[0][1]["IS_BLHD"] == blhd


@pr2f
@pytest.mark.parametrize("banked", [False, True])
def test_g49_optional_hook(banked):
    original = _owners()
    with g.g49.install_pr2f_master_stack(enable_bank=banked, enable_g46=True) as parent:
        assert parent.active and g.g46_status()["active"]
        assert g.g46_status()["stack"][-2:] == (g.g49._WAVE, g._WAVE)
        assert g.g36.g36_status()["active"] is banked
    assert not g.g46_status()["installed"] and _owners() == original


@pr2f
@pytest.mark.parametrize("banked", [False, True])
def test_explicit_release_under_g49(banked):
    acquire = g.g49.install_pr2f_master_stack
    original = _owners()
    with acquire(enable_bank=banked, enable_g46=True) as parent:
        with acquire(enable_bank=banked, enable_g46=True) as second:
            assert parent.report["stack"][-1] == "G46"
            assert not g.uninstall_g46()["installed"]
            assert parent.active and second.active
            assert "G46" not in parent.report["stack"] and "G46" not in g.g49.g49_status()["stack"]
            assert g.g49.g49_status()["refs"] == 2
            with pytest.raises(RuntimeError, match="options"):
                acquire(enable_bank=banked, enable_g46=True)
            with acquire(enable_bank=banked) as plain:
                assert plain.active and not g.g46_status()["installed"]
        assert g.g49.g49_status()["refs"] == 1
    with acquire(enable_bank=banked, enable_g46=True) as fresh:
        assert fresh.active and g.g46_status()["active"] and fresh.report["stack"][-1] == "G46"
    assert not g.g46_status()["installed"] and original == _owners()


@pr2f
@pytest.mark.parametrize("mode", ["a1b", "a1d"])
def test_bank_carry_without_scalar_sync(mode):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import NoReadback, _case, same_state

    args = _case(mode, n=3)
    expected = []
    for _ in range(3):
        args["incoming_state"] = g.bank.update_object_bank_post_chunk(**args)
        expected.append(args["incoming_state"])
    args["incoming_state"] = None
    assert g.install_g46(enable_bank=True)["active"]
    for ref in expected:
        with NoReadback(), torch.autocast("cpu", dtype=torch.bfloat16):
            args["incoming_state"] = g.bank.update_object_bank_post_chunk(**args)
        same_state(args["incoming_state"], ref)


@pytest.mark.parametrize("arm", g._ARMS)
def test_reject_wrong_but_paired_workload(arm):
    for key, value in (("graft_tensors", 1 if arm == g._ARMS[0] else 0), ("chunk_carry_len", 2),
                       ("seed", 1), ("mode", "wrong")):
        a, b = _pair(arm)
        a[key] = b[key] = value
        with pytest.raises(RuntimeError, match="workload"):
            g._compare(arm, a, b)
    for key, value in (("active", False), ("version", "v1"), ("checkpoints", []), ("stack", []),
                       ("installed", False), ("refs", True), ("g39_compat", False)):
        a, b = _pair(arm)
        a["g49"][key] = b["g49"][key] = value
        with pytest.raises(RuntimeError, match="G49"):
            g._compare(arm, a, b)


@pr2f
@pytest.mark.parametrize("arm", g._ARMS)
def test_borrow_g49_for_model_and_optimizer(arm):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g49_pr2f_decoder_and_master_stack_sm103 import _tiny

    model = _tiny(g.g49._spec(arm)["objbank_mode"])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with g.g49.install_pr2f_master_stack(model, optimizer) as parent:
        before = _owners()
        assert parent.report["enable_bank"] is (arm != g._ARMS[0])
        with ExitStack() as stack:
            g._stack(stack, model, optimizer=optimizer)
            assert g.g49.g49_status()["refs"] == 2
            assert g.g46_status()["stack"] == (*parent.report["stack"], g.g49._WAVE, g._WAVE)
            assert _owners()[3:] == before[3:]
        assert parent.active and g.g49.g49_status()["refs"] == 1 and _owners() == before
    assert not g.g49.g49_status()["installed"]


def _attention_hooks():
    cls = g.attn.FlashAttention3D
    return cls.forward, cls._forward_from_qkv


def _student_gradients(bridge, x):
    # Leave the mask implicit. Only the live G39 shims enforce the frame boundary.
    with torch.enable_grad():
        y = bridge.student.blocks[0].mixer(x)
        grads = []
        for end in range(1, x.shape[1]):
            dx, = torch.autograd.grad(y[:, :end].square().sum(), x, retain_graph=True)
            assert dx.isfinite().all() and dx[:, :end].count_nonzero() > 0
            assert dx[:, end:].count_nonzero() == 0
            grads.append(dx)
        return torch.stack(grads)


@pr2f
@pytest.mark.parametrize("bridge_first", [False, True], ids=["g46_first", "bridge_first"])
@pytest.mark.parametrize("release_bridge_first", [False, True])
def test_g39_bridge_lifecycle(bridge_first, release_bridge_first):
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g49_pr2f_decoder_and_master_stack_sm103 import _bridge, _tiny

    slot = (g.models.VOSHybridBlock, "_run_norm1_qkv_pending")
    original = _owners()
    native = _attention_hooks()
    model = _tiny("pos_bank")
    with ExitStack() as bridge_stack, torch.no_grad():
        if bridge_first:
            bridge = bridge_stack.enter_context(_bridge())
            live = _attention_hooks()
        g.install_g46(model)
        if not bridge_first:
            bridge = bridge_stack.enter_context(_bridge())
            live = _attention_hooks()
        assert g.install_g46(model)["active"] and g.g49.g49_status()["active"]
        assert causal._MIXER_CLS_STATE["blk_shims"][slot] is _owners()[1]
        x = torch.randn(1, 4, 3, 64, 64)
        result = bridge(x, (x[:, 0, :1] > 0).float(), objbank_update_last_n=2)
        assert torch.isfinite(result.loss) and result.next_state is not None
        probe = torch.randn(1, 4, 2, 2, 64, requires_grad=True)
        expected = _student_gradients(bridge, probe)
        if release_bridge_first:
            bridge_stack.close()
            assert g.g46_status()["active"]
        g.uninstall_g46()
        shim = causal._MIXER_CLS_STATE["blk_shims"][slot]
        assert shim._g29_orig is original[1]
        if not release_bridge_first:
            assert _owners()[1] is shim
            assert _attention_hooks() == live
            assert torch.equal(_student_gradients(bridge, probe), expected)
    assert _owners() == original and _attention_hooks() == native
    # G29 deliberately reuses the cached closure on the next lease.
    with _bridge() as fresh:
        assert _owners()[1]._g29_orig is original[1]
        _student_gradients(fresh, probe)
    assert _owners() == original and _attention_hooks() == native


@pr2f
@pytest.mark.parametrize("owner", ["shared", "borrowed", "optional", "optional_explicit"])
def test_g39_outlives_master(owner):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g49_pr2f_decoder_and_master_stack_sm103 import _bridge

    native = _attention_hooks()
    with ExitStack() as stack:
        if owner == "shared":
            g.install_g46(enable_bank=True)
        master = stack.enter_context(g.g49.install_pr2f_master_stack(
            enable_bank=True, enable_g46=owner.startswith("optional")))
        if owner == "borrowed":
            g.install_g46(enable_bank=True)
        with _bridge() as bridge:
            live = _attention_hooks()
            probe = torch.randn(1, 4, 2, 2, 64, requires_grad=True)
            before = _student_gradients(bridge, probe)
            if owner != "optional":
                g.uninstall_g46()
                assert master.active
            master.close()
            assert _attention_hooks() == live and not g.g46_status()["installed"]
            assert torch.equal(_student_gradients(bridge, probe), before)
    assert _attention_hooks() == native


@pr2f
@pytest.mark.parametrize("wave", ["G24", "G26-A", "G26-B"])
def test_reject_submodule_lease_in_both_arms(wave):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g49_pr2f_decoder_and_master_stack_sm103 import _tiny

    model = _tiny("pos_bank")
    block = model.blocks[0]
    with ExitStack() as leases:
        if wave == "G24":
            g.g24.patch_g24_hyena64_tc_fft(block)
            leases.callback(g.g24.unpatch_g24_hyena64_tc_fft, block)
        elif wave == "G26-A":
            leases.enter_context(g.g26a.install_g26a(block))
            assert not g.g26a.g26a_status(model)["installed"]
        else:
            leases.enter_context(g.g26b.install_g26b(block))
        held = _owners()
        for enabled in (False, True):
            with ExitStack() as stack, pytest.raises(RuntimeError, match=wave):
                g._stack(stack, model, enabled)
            assert not g.g46_status()["installed"] and not g.g49.g49_status()["installed"]
            assert _owners() == held
            if wave == "G26-A":
                assert g.g26a.g26a_status(block)["refs"] == 1
    if wave == "G26-B":
        lab = g.g26b._haf()
        original = lab._impl_pre_fft_btchw_saved_bwd
        with g.install_pr2f_trunk_stack(enable_g26a=False):
            assert lab._impl_pre_fft_btchw_saved_bwd is not original
        assert lab._impl_pre_fft_btchw_saved_bwd is original
    assert g.install_g46(model)["active"]


@pr2f
def test_foreign_qkv_wrapper_is_not_g39(monkeypatch):
    from functools import wraps

    owner = g.models.VOSHybridBlock
    g.install_g46()
    run = owner._run_norm1_qkv_pending

    @wraps(run)
    def foreign(*args, **kwargs):
        return run(*args, **kwargs)

    foreign._g29_orig = run
    with monkeypatch.context() as patch:
        patch.setattr(owner, "_run_norm1_qkv_pending", foreign)
        assert not g.g46_status()["active"]
    assert g.g46_status()["active"]


@pr2f
@pytest.mark.parametrize("wave", ["G24", "G26-A", "G26-B", "G26-C", "G26-C-router"])
def test_reject_preinstalled_levers(wave):
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    model = VideoGroupedMoE(32, 2, 8, 2, 16, 32, score="sigmoid", stabilize_v2=True)
    original = _owners()
    with ExitStack() as leases:
        if wave == "G24":
            g.g24.patch_g24_hyena64_tc_fft()
            leases.callback(g.g24.unpatch_g24_hyena64_tc_fft)
        elif wave == "G26-A":
            leases.enter_context(g.g26a.install_g26a(model))
        elif wave == "G26-B":
            leases.enter_context(g.g26b.install_g26b())
        else:
            from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as g26c
            leases.enter_context(g26c.install_g26c(model, enable_dau_dswiglu=wave == "G26-C"))
        held = _owners()
        for enabled in (False, True):
            with ExitStack() as stack, pytest.raises(RuntimeError, match=wave.removesuffix("-router")):
                g._stack(stack, model, enabled)
            assert not g.g46_status()["installed"] and not g.g49.g49_status()["installed"]
            assert _owners() == held
    assert _owners() == original
    assert g.install_g46(model)["active"]


def test_ab_alias(monkeypatch):
    calls = []
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: None)
    monkeypatch.setattr(g, "_bench", lambda args: calls.append((args.bench, args.enable_g24)))
    monkeypatch.setattr(sys, "argv", [str(g._MODULE), "--ab", "--enable-g24"])
    g.main()
    assert calls == [(True, True)]


def _relative_error(actual, reference):
    assert actual.shape == reference.shape
    ref = reference.detach().float()
    norm = torch.linalg.vector_norm(ref)
    assert norm.isfinite() and norm > 0
    err = torch.linalg.vector_norm(actual.detach().float() - ref) / norm
    assert err.isfinite()
    return err.item()


@pr2f
@gpu
@pytest.mark.parametrize("blhd", [True, False])
def test_gpu_cudnn_pad128_grad_and_ds_ring(blhd, gpu_results):
    a = g.attn
    assert a.is_cudnn_fp8_sdpa_available(torch.device("cuda", 0))

    def fp8(n):
        x = torch.randn(2, n, 16, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        return (x if blhd else x.contiguous()).to(torch.float8_e4m3fn)

    q, k, v, do = (fp8(n) for n in (65544, 19464, 19464, 65544))
    # Restrict the output cotangent to a query tile. The FP32 reference
    # still covers every key and value without a 65544 x 19464 score matrix.
    do.view(torch.uint8)[:, :, 1024:].zero_()
    qs = torch.ones(4, device="cuda")
    bs = torch.tensor([1., 448., 1. / 448.], device="cuda")
    sm = 128 ** -.5
    o, stats = a._s15_cudnn_fp8_exec_fwd(q, k, v, qs, sm, torch.bfloat16)
    args = q, k, v, o, do, stats, qs, bs, sm, torch.bfloat16
    ring = a.create_s15_amax_ring(q.device)
    ds = a._s15_get_ds_ring(ring)
    ptr = ds.data_ptr() + 20
    native = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
    history = ds.clone()
    assert history.view(torch.float32)[5] > 0
    ds.zero_()
    with g.install_pr2f_trunk_stack(enable_g26b=False):
        padded = a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
        assert g.g46_status()["kernel_hits"]["bwd_pad128"] == 1
        assert torch.equal(ds, history)
        parity = g.g30._dq_parity(padded[0], native[0])
        assert parity["dq_ok"]
        for got, expected in zip(padded[1:], native[1:], strict=True):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)
        # A low LSE makes the padded amax ambiguous. Keep the previous slot.
        ds.view(torch.float32)[5] = 1.25
        stats[0, 0, 0] = -3.
        a._s15_cudnn_fp8_exec_bwd(*args, ds_amax_ptr=ptr)
        assert ds.view(torch.float32)[5] == 1.25
    qr, kr, vr = (t[0, 0].float().requires_grad_() for t in (q[:, :, :1024], k, v))
    ref = ((qr @ kr.T) * sm).softmax(-1) @ vr
    grads = torch.autograd.grad(ref, (qr, kr, vr), do[0, 0, :1024].float())
    errors = {"out": _relative_error(o[0, 0, :1024], ref)}
    assert errors["out"] < .06
    for name, got, expected in zip(("dq", "dk", "dv"), padded, grads, strict=True):
        errors[name] = _relative_error(got[0, 0, :len(expected)], expected)
        assert errors[name] < .08
    gpu_results[0]["g26a_blhd" if blhd else "g26a_bhld"] = dict(
        fp32_rel_l2=errors, native_rel_l2={name: _relative_error(got, base)
                                         for name, got, base in zip(("dq", "dk", "dv"), padded, native, strict=True)},
        dq_changed=parity["dq_changed"], ds_amax=history.view(torch.float32)[5].item(),
        guarded_ds_amax=ds.view(torch.float32)[5].item())


@pr2f
@gpu
@pytest.mark.parametrize("pending", [True, False])
def test_gpu_asymkv_norm1_fp32_grad(pending, gpu_results):
    block = g.models.VOSHybridBlock(
        2048, 4096, "A", (16, 64, 64), head_dim=128, use_3d_rope=False, rope_mode="none",
        causal_temporal=False, asym_kv_pool=True, hyena_backend="pytorch",
    ).cuda()
    x = torch.randn(2, 65544, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    res = torch.randn_like(x, requires_grad=True) if pending else None
    mx = block.mixer
    inputs = (x, res) if pending else (x,)
    params = (*inputs, block.norm1.weight, mx.wq.weight, mx.wk.weight, mx.wv.weight)
    with g.install_pr2f_trunk_stack(enable_g26b=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            total, _, q, k, v, fused = block._run_norm1_qkv_pending(
                x, res, thw=(16, 64, 64), n_prefix_tokens=8, return_y=False)
        assert fused and g.g46_status()["kernel_hits"]["bf16_norm1_asymkv_qkv_fwd"] == 1
        out = (total, q, k, v)
        dy = tuple(torch.randn_like(t) for t in out)
        grads = torch.autograd.grad(out, params, dy)

    leaves = tuple(p.detach().float().requires_grad_() for p in params)
    nw, wq, wk, wv = leaves[-4:]
    summed = leaves[0] + leaves[1] if pending else leaves[0]
    norm = torch.nn.functional.rms_norm(summed, (2048,), nw, block.norm1.eps)
    pooled = norm[:, 4104:].reshape(2, 15, 32, 2, 32, 2, 2048).mean((3, 5))
    kv = torch.cat((norm[:, :4104], pooled.flatten(1, 3)), dim=1)
    reference = (summed, norm @ wq.T, kv @ wk.T, kv @ wv.T)
    expected = torch.autograd.grad(reference, leaves, tuple(t.float() for t in dy))
    names = ["total", "q", "k", "v", "dx", *(["dres"] if pending else []), "dnorm", "dwq", "dwk", "dwv"]
    errors = {key: _relative_error(got, ref)
              for key, got, ref in zip(names, (*out, *grads), (*reference, *expected), strict=True)}
    assert max(errors.values()) < .02
    gpu_results[0]["g26a_pending" if pending else "g26a_no_pending"] = dict(fp32_rel_l2=errors)


@pr2f
@gpu
@pytest.mark.parametrize("causal", [False, True])
def test_gpu_prefft_fp32_grad_and_future_frames(causal, gpu_results):
    shape = (2, 16, 64, 64, 2048)
    qkv = tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    weights = (torch.randn(6144, 1, 1, 3, 3, device="cuda") * .25,
               torch.randn(6144, 1, 3, 1, 1, device="cuda") * .5,
               torch.ones(2048, device="cuda"))
    dz = torch.randn(2, 16, 2048, 64, 64, device="cuda", dtype=torch.bfloat16) * .01
    dv = torch.randn_like(qkv[0]) * .01
    if causal:
        dz[:, 8:].zero_()
        dv[:, 8:].zero_()

    def run(dtype):
        inputs = tuple(t.detach().to(dtype).requires_grad_() for t in qkv) + tuple(
            t.detach().requires_grad_() for t in weights)
        z, v = g.g1._g1_pre_fft_btchw_saved_fwd_op(*inputs, 1e-6, causal, True)[:2]
        grads = torch.autograd.grad((z, v), inputs, (dz.to(dtype), dv.to(dtype)))
        return z.detach(), v.detach(), *grads

    reference = run(torch.float32)
    native = run(torch.bfloat16)
    with g.install_pr2f_trunk_stack(enable_g26a=False):
        actual = run(torch.bfloat16)
        assert g.g46_status()["kernel_hits"]["prefft_bwd"] == 1
        if causal:
            for grad in actual[2:5]:
                assert grad[:, :8].count_nonzero() and not grad[:, 8:].count_nonzero()
            for t in qkv:
                t[:, 8:].normal_()
            changed = run(torch.bfloat16)
            for old, new in zip(actual[:2], changed[:2], strict=True):
                assert torch.equal(old[:, :8], new[:, :8])
            gpu_results[1]["g26b"] = [dict(
                cutoff=8, future_grad_max_abs=max(dx[:, 8:].abs().max().item() for dx in actual[2:5]),
                prefix_delta_max_abs=max((a[:, :8] - b[:, :8]).abs().max().item()
                                         for a, b in zip(actual[:2], changed[:2], strict=True)))]
    names = ("z", "v", "dx_q", "dx_k", "dx_v", "dw_spatial", "dw_temporal", "dw_norm")
    errors, baseline, native_errors = {}, {}, {}
    for key, got, base, ref in zip(names, actual, native, reference, strict=True):
        err = _relative_error(got, ref)
        errors[key] = err
        baseline[key] = _relative_error(base, ref)
        native_errors[key] = _relative_error(got, base)
        assert native_errors[key] < 1e-4
        assert err < .025 and err <= 1.5 * baseline[key] + 2e-6
    gpu_results[0]["g26b_causal" if causal else "g26b_noncausal"] = dict(
        fp32_rel_l2=errors, native_fp32_rel_l2=baseline, native_rel_l2=native_errors)


@pr2f
@gpu
def test_gpu_g24_opt_in_fp32_fft_grad(gpu_results):
    z = torch.randn(2, 16, 2048, 64, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    kernel = (torch.randn(1, 32, 127, 127, device="cuda") / 128).requires_grad_()
    shortcut = torch.randn(2048, device="cuda", requires_grad=True)
    dy = torch.randn_like(z)
    with g.install_pr2f_trunk_stack(enable_g24=True, enable_g26a=False, enable_g26b=False):
        y = g.hyena_nd.nvsubq_fused_fftconv2d_btchw(z, kernel, shortcut, 63, 63, 128)
        grads = torch.autograd.grad(y, (z, kernel, shortcut), dy)
        assert g.g46_status()["kernel_hits"]["tc_fft128"] == 1
    inputs = tuple(t.detach().float().requires_grad_() for t in (z, kernel, shortcut))
    ref = g.g24.ref_conv(*inputs, 63, 63)
    expected = torch.autograd.grad(ref, inputs, dy.float())
    errors = {key: _relative_error(got, target) for key, got, target in zip(
        ("out", "dx", "dk", "dshortcut"), (y, *grads), (ref, *expected), strict=True)}
    assert max(errors.values()) < .02
    gpu_results[0]["g24"] = dict(fp32_rel_l2=errors)
