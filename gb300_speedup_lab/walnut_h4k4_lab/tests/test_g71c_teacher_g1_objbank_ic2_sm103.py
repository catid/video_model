"""PR-2J-v7 writer, streaming and causal regressions. Run with -s for GB300 measurements."""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
import statistics
import time

import pytest
import torch

with pytest.MonkeyPatch.context() as paths:
    repo = Path(__file__).resolve().parents[3]
    paths.syspath_prepend(str(repo))
    if importlib.util.find_spec("second_opt") is None:
        paths.syspath_prepend(str(repo.parent / "cache/walnut_pr2j_v7_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g71c_teacher_g1_objbank_ic2_sm103 as g
    from gb300_speedup_lab.walnut_h4k4_lab import ptx_barrier_scan as scan
    from second_opt.vos import object_bank_v1 as bank, sm103_speedups
    from second_opt.vos.sm103_speedups import ic2_fused_proto_margin_sm103 as ic2


@pytest.fixture(scope="module", autouse=True)
def setup():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("GB300 required")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (10, 3)
    return "cuda"


def _case(device, mode="pos_drm_presence", v11=True, *, b=1, k=1, t=9, d=128, hp=8, scale=4):
    gen = torch.Generator(device=device).manual_seed(7103)
    bk = b * k

    def noise(*shape):
        return torch.randn(*shape, generator=gen, device=device)

    def unit(x):
        return torch.nn.functional.normalize(x, dim=-1)

    parts = unit(noise(bk, 4, d))
    prompt = unit(noise(bk, 1, d))
    # Stable negative plus changing positives exercise both queues,
    # promotion, reinforcement, FIFO rollover and long-slot replacement.
    side = hp * scale
    logits = noise(b, t, k, side, side) - 8
    logits[..., :side // 3, :side // 3] += 16
    negative = unit(noise(bk, 1, 1, 1, d))
    pos = unit(prompt + noise(bk, t, d) / d**0.5)
    z = negative + 0.01 * noise(bk, t, hp, hp, d)
    cut = (hp + 2) // 3
    z[:, :, :cut, :cut] = pos[:, :, None, None]
    mid = dict(live_prompt_proto=prompt, live_part_protos=parts,
               live_prompt_valid=torch.ones(bk, 1, device=device, dtype=torch.bool),
               live_part_valid=torch.ones(bk, 4, device=device, dtype=torch.bool),
               writer_tok=unit(z), admit_prob=torch.sigmoid(noise(bk, t) + 3),
               s_pos_map=torch.sigmoid(noise(bk, t, hp, hp) + 2))
    return dict(mode=mode, incoming_state=None, mid_out=mid, dec_out=None, d_bank=d,
                mask_logits=logits, occ_logits=noise(b, t, k) + 4,
                pred_iou=torch.sigmoid(noise(b, t, k) + 3), min_long_gap=1, objbank_v11_gates=v11)


def _equal(ref, actual):
    assert vars(ref).keys() == vars(actual).keys()
    for key, expected in vars(ref).items():
        result = getattr(actual, key)
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(result, expected, rtol=0, atol=0, equal_nan=True,
                                       msg=lambda diff: f"{key} {diff}")
        else:
            assert expected == result


def test_nested_writer_teardown():
    original = bank.update_object_bank_post_chunk
    kw = _case("cpu", d=16)
    ref = original(**kw)
    first = g.install_g71c_objbank_triton()
    with g.install_g71c_objbank_triton():
        first.close()
        assert bank.update_object_bank_post_chunk is g.update_object_bank_post_chunk
        _equal(ref, bank.update_object_bank_post_chunk(**kw))
    assert bank.update_object_bank_post_chunk is original


def test_descriptor_fallback_is_batched(monkeypatch):
    tokens = torch.randint(-8, 8, (7, 35, 17)).float()
    weights = torch.randint(-8, 8, (7, 35, 2)).float()
    expected = torch.bmm(weights.transpose(1, 2), tokens)
    calls = []
    bmm = torch.bmm

    def record(x, y):
        calls.append(x.shape)
        return bmm(x, y)

    monkeypatch.setattr(torch, "bmm", record)
    fg, bg = g._pool_descriptors(weights[..., 0], tokens, [], weights[..., 1])
    assert calls == [(7, 1, 35)] * 2
    torch.testing.assert_close(torch.stack((fg, bg), 1), expected)


@pytest.mark.parametrize("hp", (48, 64, 72))
@pytest.mark.parametrize("v11", (False, True))
def test_fused_pool(gpu, monkeypatch, hp, v11):
    # Only one frame per object so promotion cannot hide centroid errors.
    kw = _case(gpu, v11=v11, k=3, hp=hp, t=2)
    kw["occ_logits"].fill_(4.)
    kw["mid_out"]["s_pos_map"][2, -1, -1, -1] = torch.nan
    ref = bank.update_object_bank_post_chunk(**kw)
    assert ref.prov_neg_valid.any(1).tolist() == [True, True, False]

    def unexpected(*args, **kwargs):
        pytest.fail("teacher pooling left the fused path")

    kernels = []
    with monkeypatch.context() as patch:
        patch.setattr(g, "_descriptors", unexpected)
        patch.setattr(torch.Tensor, "unbind", unexpected)
        patch.setattr(torch, "linspace", unexpected)
        patch.setattr(torch, "meshgrid", unexpected)
        actual = g._dispatch(kw, kernels)
    assert [kernel.name for kernel in kernels] == ["_pool_kernel", "_descriptor_kernel", "_scan_kernel"]
    _equal(ref, actual)


def test_background_mass_boundary(gpu):
    # Scaling by 1/64 puts the two neighboring FP32 values on opposite
    # sides of Python's 0.01. Inspect bit 5 before descriptor validation.
    soft = torch.full((4, 64), 63 / 64, device=gpu)
    spatial = torch.zeros_like(soft)
    spatial[:, 0] = torch.tensor([0.64, 0.64000006, torch.inf, torch.nan], device=gpu)
    flags = torch.empty(4, dtype=torch.int32, device=gpu)
    valid = torch.ones(4, dtype=torch.bool, device=gpu)
    score = torch.ones(4, device=gpu)
    quality = torch.empty(4, dtype=torch.float64, device=gpu)
    center = torch.empty(4, 2, device=gpu)
    g._pool_kernel[(4,)](soft, None, None, spatial, torch.empty_like(soft), torch.empty_like(soft),
                         center, flags, valid, score, score, score, quality, 8, 8, 64, False, True,
                         num_warps=4, enable_fp_fusion=False)
    assert ((flags & 32) != 0).tolist() == [False, True, False, False]


def test_v1_mass_boundary(gpu):
    # One pixel of probability 0.5 among 500 pixels pools to the FP32
    # neighbor just above 1e-3. The second video falls just below it.
    kw = _case(gpu, "pos_bank", False, b=2, t=2, hp=1, d=16)
    logits = torch.full((2, 2, 1, 20, 25), -100., device=gpu)
    logits[0, 1, 0, 0, 0] = 0.
    logits[1, 1, 0, 0, 0] = -1.e-5
    kw["mask_logits"] = logits
    mid = kw["mid_out"]
    mid["writer_tok"][:, 1] = mid["live_prompt_proto"][:, None]
    mid["admit_prob"].fill_(1.)
    kw["occ_logits"].fill_(4.)
    kw["pred_iou"].fill_(1.)
    mass = g._frontier(kw, 1, mid, "writer_tok")[2].flatten()
    assert mass[0].item() == 0.0010000000474974513 and mass[1].item() < 1e-3
    ref = bank.update_object_bank_post_chunk(**kw)
    assert ref.recent_valid.any(1).tolist() == [True, False]
    _equal(ref, g.update_object_bank_post_chunk(**kw))


@pytest.mark.parametrize("v11", (False, True))
@pytest.mark.parametrize("mode", ("pos_bank", "pos_provisional_drm", "pos_drm_presence"))
def test_writer(gpu, mode, v11):
    kw = _case(gpu, mode, v11, b=2, k=2)
    kw.update(long_slots=3, recent_slots=2)
    for n in (None, 0, 1, 6):
        kw["objbank_update_last_n"] = n
        prev = kw["incoming_state"]
        before = bank.clone_detached_tree(prev)
        ref = bank.update_object_bank_post_chunk(**kw)
        actual = g.update_object_bank_post_chunk(**kw)
        _equal(ref, actual)
        if prev is not None:
            _equal(before, prev)
            assert prev.recent_protos.data_ptr() != actual.recent_protos.data_ptr()
        assert actual.recent_valid.any() and actual.long_valid.any()
        if mode != "pos_bank":
            assert actual.drm_valid.any()
        kw["incoming_state"] = actual


@pytest.mark.parametrize("v11", (False, True))
def test_missing_invalid_and_expiry(gpu, v11):
    kw = _case(gpu, v11=v11, b=2, d=16)
    kw["pred_iou"] = None
    kw["min_confirm_obs"] = 2
    incoming = bank.update_object_bank_post_chunk(**kw)
    kw.update(incoming_state=incoming, prov_neg_ttl=1, drm_decay=0.1)
    kw["mask_logits"][0].fill_(-9)
    kw["mask_logits"][1, 2] = torch.inf
    kw["mask_logits"][1, 3] = -torch.inf
    kw["occ_logits"][1, 4] = torch.nan
    kw["mid_out"]["writer_tok"][1, 5] = torch.nan
    kw["mid_out"]["admit_prob"][1, 6] = torch.inf
    kw["mid_out"]["s_pos_map"][1, 7] = torch.nan
    kw["mid_out"]["live_prompt_proto"][1] = torch.inf
    for iou in (None, kw["occ_logits"].clone().transpose(1, 2)):
        kw["pred_iou"] = iou
        _equal(bank.update_object_bank_post_chunk(**kw), g.update_object_bank_post_chunk(**kw))
    kw.update(incoming_state=None, recent_slots=0, long_slots=0, drm_slots=0, prov_neg_slots=0)
    _equal(bank.update_object_bank_post_chunk(**kw), g.update_object_bank_post_chunk(**kw))
    kw["mid_out"] = None
    _equal(bank.update_object_bank_post_chunk(**kw), g.update_object_bank_post_chunk(**kw))
    with pytest.raises(ValueError, match="prompt"):
        g.update_object_bank_post_chunk(**kw, objbank_update_last_n=9)


@pytest.mark.parametrize("existing", [False, True])
def test_ic2_patch_order_and_flag(existing):
    module = g.models.DecoderIterCorr2Pass(fast_v2=True, ic2_causal_proto=True).eval()
    original = ic2._ic2pm_iter_corr_2pass_forward
    patch = ic2.patch_ic2_fused_proto_margin
    if existing:
        patch(module)
    with g.install_g71c_ic2_causal_guard(module):
        ic2.patch_ic2_fused_proto_margin(module)
        assert module.forward.__func__ is ic2._ic2pm_iter_corr_2pass_forward
        saved = module._orig_ic2pm_forward
        called = []
        module._orig_ic2pm_forward = lambda *a, **kw: called.append(kw)
        module(None, None, None, B=1, T=3, query_only_last_n=2)
        assert called == [dict(B=1, T=3, query_only_last_n=2)]
        module._orig_ic2pm_forward = saved
    assert patch is ic2.patch_ic2_fused_proto_margin
    assert original is ic2._ic2pm_iter_corr_2pass_forward is module.forward.__func__
    assert ic2.unpatch_ic2_fused_proto_margin(module) == 1
    assert "forward" not in vars(module)


def test_ic2_future(gpu):
    _check_ic2_future(gpu, ic2, False)


@pytest.mark.parametrize("source", [ic2, sm103_speedups])
@pytest.mark.parametrize("existing", [False, True])
def test_ic2_standalone_alias(source, existing):
    _check_ic2_future("cpu", source, existing)


@torch.inference_mode()
def _check_ic2_future(device, source, existing):
    held_patch = source.patch_ic2_fused_proto_margin
    torch.manual_seed(71)
    mod = g.models.DecoderIterCorr2Pass(fast_v2=True, ic2_causal_proto=True).to(device).eval()
    # A zero final projection would hide the leak.
    mod.iter_fb_s4[-1].weight.normal_(std=0.1)
    x = torch.randn(6, 128, 32, 32, device=device)
    prompt = torch.zeros(1, 1, 128, 128, device=device)
    prompt[..., 16:80, 16:80] = 1
    occ = torch.ones(1, 6, device=device)
    other = x.clone()
    other[3:].normal_(std=4)
    occ2 = occ.clone()
    occ2[:, 3:] = -7
    ref = mod(x, prompt, occ, B=1, T=6)
    if existing:
        held_patch(mod)
        before = mod.forward
    first = g.install_g71c_ic2_causal_guard()
    with g.install_g71c_ic2_causal_guard():
        first.close()
        if not existing:
            held_patch(mod)
            before = mod.forward
        # The held forward must already be causal before any reinstallation.
        torch.testing.assert_close(before(x, prompt, occ, B=1, T=6), ref, rtol=0, atol=0)
        # Also exercise a fresh lookup of the installer on a patched module.
        source.patch_ic2_fused_proto_margin(mod)
        actual = mod(x, prompt, occ, B=1, T=6)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        changed = mod(other, prompt, occ2, B=1, T=6)
        for a, z in zip(actual, changed, strict=True):
            torch.testing.assert_close(a.reshape(6, -1)[:3], z.reshape(6, -1)[:3], rtol=0, atol=0)
        mod.ic2_causal_proto = False
        leaky = mod(x, prompt, occ, B=1, T=6)[0]
        perturbed = mod(other, prompt, occ2, B=1, T=6)[0]
        assert not torch.equal(leaky[:3], perturbed[:3])
        print("IC2 max future effect 0.0, noncausal control", (leaky[:3] - perturbed[:3]).abs().max().item())
        mod.ic2_causal_proto = True
    assert source.patch_ic2_fused_proto_margin is held_patch
    assert mod.forward is before
    assert "_ic2pm_disabled" not in vars(mod) and "_ic2pm_disabled" not in vars(type(mod))
    torch.testing.assert_close(mod(x, prompt, occ, B=1, T=6)[0], leaky, rtol=0, atol=0)
    assert ic2.unpatch_ic2_fused_proto_margin(mod) == 1


@pytest.mark.parametrize("mode,v11", [("pos_bank", False), ("pos_provisional_drm", False),
                                      ("pos_drm_presence", True), ("prompt_parts", True),
                                      ("decoder_compic2", True)])
@pytest.mark.parametrize("hp", [48, 64, 72])
def test_graph_and_spills(gpu, mode, v11, hp):
    kw = _case(gpu, mode, v11, hp=hp, t=24, scale=16, d=48 if mode == "decoder_compic2" else 128)
    if mode == "prompt_parts":
        mid = kw["mid_out"]
        mid["z_enc"] = torch.nn.functional.normalize(
            mid["live_part_protos"][:, :1, None, None] + mid["writer_tok"] * 0.15, dim=-1)
    elif mode == "decoder_compic2":
        kw["dec_out"], kw["mid_out"] = kw["mid_out"], None
    kw.update(objbank_update_last_n=4)
    kw["incoming_state"] = bank.update_object_bank_post_chunk(**kw)
    ref = bank.update_object_bank_post_chunk(**kw)
    kernels = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with g.install_g71c_objbank_triton(), torch.cuda.stream(stream):
        pre = g._dispatch(kw, kernels)
        old = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            eager = bank.update_object_bank_post_chunk(**kw)
            # torch.cuda.graph performs its own host sync before capture.
            graph.capture_begin()
            out = bank.update_object_bank_post_chunk(**kw)
            graph.capture_end()
            graph.replay()
        finally:
            torch.cuda.set_sync_debug_mode(old)
    torch.cuda.current_stream().wait_stream(stream)
    for value in (pre, eager, out):
        _equal(ref, value)
    kw["mask_logits"].fill_(-20)
    kw["occ_logits"].fill_(-10)
    graph.replay()
    _equal(bank.update_object_bank_post_chunk(**kw), out)
    if mode == "prompt_parts":
        assert not torch.equal(ref.slow_part_protos, ref.immutable_part_protos)
        expected = ["_descriptor_kernel", "_parts_scan"]
    elif mode == "decoder_compic2":
        assert ref.dec_comp_valid.any()
        expected = ["_competitor_descriptor_kernel", "_competitor_scan"]
    else:
        expected = ["_pool_kernel", "_descriptor_kernel", "_scan_kernel"]
    assert [k.name for k in kernels] == expected
    for kernel in kernels:
        ptx = kernel.asm["ptx"]
        assert ".target sm_103a" in ptx
        assert not scan.scan(ptx)
        regs, stack, stores, loads = scan.ptxas_stats(ptx)
        print(hp * 16, mode, kernel.name, kernel.metadata.shared, "B shared", regs, "regs",
              (stack, stores, loads), "B stack/spill stores/spill loads")
        assert (stack, stores, loads) == (0, 0, 0)
        assert kernel.metadata.shared < 16384


@pytest.mark.parametrize("mode,v11", [("pos_provisional_drm", False), ("pos_drm_presence", True)])
def test_drm_compact_slots_zero_spills(gpu, mode, v11):
    """Ensure compact (recent_slots=2, long_slots=3) Stage-B DRM scan has 0/0/0 B SM103a spills."""
    kw = _case(gpu, mode, v11, b=2, k=2, hp=64, t=8, scale=16)
    kw.update(recent_slots=2, long_slots=3, objbank_update_last_n=4)
    kw["incoming_state"] = bank.update_object_bank_post_chunk(**kw)
    ref = bank.update_object_bank_post_chunk(**kw)
    kernels = []
    out = g._dispatch(kw, kernels)
    _equal(ref, out)
    scan_kernels = [k for k in kernels if k.name == "_scan_kernel"]
    assert len(scan_kernels) == 1
    ptx = scan_kernels[0].asm["ptx"]
    assert ".target sm_103a" in ptx
    assert not scan.scan(ptx)
    regs, stack, stores, loads = scan.ptxas_stats(ptx)
    assert (stack, stores, loads) == (0, 0, 0)
    assert scan_kernels[0].metadata.shared < 16384


def _measure(run, iterations=25):
    for _ in range(4):
        run()
    torch.cuda.synchronize()
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e6)
    return statistics.median(times)


@pytest.mark.parametrize("n", [1, 4, 23])
def test_live_writer(gpu, n):
    kw = _case(gpu, t=24, hp=64, scale=16)
    kw["objbank_update_last_n"] = n
    kw["incoming_state"] = bank.update_object_bank_post_chunk(**kw)
    ref = bank.update_object_bank_post_chunk(**kw)
    actual = g.update_object_bank_post_chunk(**kw)
    _equal(ref, actual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = g.update_object_bank_post_chunk(**kw)
    native = _measure(lambda: bank.update_object_bank_post_chunk(**kw))
    eager = _measure(lambda: g.update_object_bank_post_chunk(**kw))
    replay = _measure(graph.replay)
    _equal(ref, result)
    print(f"1024 W24 frontier={n}, median us, native={native:.2f}, eager={eager:.2f}, replay={replay:.2f}, "
          f"speedup={native / eager:.2f}x / {native / replay:.2f}x")



def test_writer_replay_guard_and_identity():
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    kw = _case("cpu")
    state = bank.update_object_bank_post_chunk(**kw)
    kw.update(incoming_state=state)
    with g.install_g71c_objbank_triton(), suppress_carry_staging_guard():
        out = bank.update_object_bank_post_chunk(**kw)
        _equal(out, state)
        assert out.global_frame_step.data_ptr() != state.global_frame_step.data_ptr()
        assert bank.update_object_bank_post_chunk(**dict(kw, mode="writer_aux_only")) is None


@pytest.mark.parametrize("register_mlp", [False, True])
def test_g1_signature_and_restore(register_mlp):
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as seams

    model = g.models.CorrHyena4DV3(g.models.VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=4, d_model=64, n_layers=4,
        layer_pattern=tuple("AHAH" if register_mlp else "AAAA"), num_registers=4,
        hyena_registers_in_mlp=register_mlp, d_ff=128, head_dim=32, dec_dim=64, stem_c2=16,
        stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=not register_mlp, hyena_backend="pytorch")).eval()
    x = torch.randn(1, 4, 3, 64, 64)
    p = torch.ones(1, 1, 64, 64)
    with torch.inference_mode():
        kwargs = dict(query_only_last_n=1, return_occ_diag=True,
                      cached_rgb_stem=model.encode_rgb_stem_2d(x, include_f2=False))
        ref = model(x, p, **kwargs)
        seams.patch_hyena_a_to_h_defer_out(model)
        prior = model.forward
        with g.install_g71c_g1_streaming(model):
            assert set(kwargs) <= set(inspect.signature(model.forward).parameters)
            torch.testing.assert_close(model(x, p, **kwargs), ref, rtol=0, atol=0)
        assert model.forward is prior
        seams.unpatch_hyena_a_to_h_defer_out(model)


def test_cancel_and_prompt_only_restore(gpu):
    kw = _case(gpu, v11=True, d=32, t=4)
    kw["objbank_update_last_n"] = 1
    mid = kw["mid_out"]
    carry = bank.make_empty_object_bank_state(1, d_bank=32, device=gpu)
    kw["incoming_state"] = carry
    prompt = mid["live_prompt_proto"]
    # First seed collides with both negative queues on a prompt-only call.
    for protos, valid in ((carry.drm_protos, carry.drm_valid),
                          (carry.prov_neg_protos, carry.prov_neg_valid)):
        protos[:, :1].copy_(prompt)
        valid[:, 0] = True
    carry.prov_neg_count[:, 0] = 2
    carry.drm_strength[:, 0] = 1.
    seed_kw = dict(kw, objbank_update_last_n=0)
    seeded = g.update_object_bank_post_chunk(**seed_kw)
    _equal(bank.update_object_bank_post_chunk(**seed_kw), seeded)
    assert not seeded.drm_valid.any() and not seeded.prov_neg_valid.any()
    # Once seeded, cancellation must happen through an accepted write.
    carry.prompt_proto.copy_(prompt)
    carry.prompt_valid.fill_(True)
    mid["live_part_valid"].zero_()
    mid["writer_tok"][:, -1] = prompt[:, None]
    mid["admit_prob"].fill_(1.)
    kw["occ_logits"].fill_(4.)
    kw["pred_iou"].fill_(1.)
    result = g.update_object_bank_post_chunk(**kw)
    _equal(bank.update_object_bank_post_chunk(**kw), result)
    assert result.recent_valid.any() and not result.prov_neg_valid.any() and not result.drm_valid.any()
    assert carry.drm_valid.any()
    carry.recent_step = carry.recent_step[:, :-1]
    with pytest.raises(ValueError, match="recent"):
        g.update_object_bank_post_chunk(**kw)
