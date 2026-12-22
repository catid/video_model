"""PR-2K writer, streaming and causal regressions. Run with -s for GB300 measurements."""
from __future__ import annotations

import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path
import statistics
import time

import pytest
import torch

with pytest.MonkeyPatch.context() as paths:
    repo = Path(__file__).resolve().parents[3]
    paths.syspath_prepend(str(repo))
    if importlib.util.find_spec("second_opt") is None:
        paths.syspath_prepend(str(repo.parent / "cache/walnut_pr2k_src/src"))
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
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available():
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


def _equal(ref, actual, *, atol=0):
    assert vars(ref).keys() == vars(actual).keys()
    for key, expected in vars(ref).items():
        result = getattr(actual, key)
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(result, expected, rtol=0, atol=atol if expected.is_floating_point() else 0,
                                       equal_nan=True,
                                       msg=lambda diff: f"{key} {diff}")
        else:
            assert expected == result


def test_standalone_writer_rejects_mixed_origin(monkeypatch, tmp_path):
    original = bank.update_object_bank_post_chunk
    copy = tmp_path / "object_bank_v1.py"
    copy.write_bytes(Path(bank.__file__).read_bytes())
    with monkeypatch.context() as patch:
        patch.setattr(bank, "__file__", str(copy))
        with pytest.raises(RuntimeError, match="mixed sources"):
            g.install_g71c_objbank_triton()
        assert bank.update_object_bank_post_chunk is original
    with g.install_g71c_objbank_triton():
        monkeypatch.setattr(bank, "__file__", str(copy))
        with pytest.raises(RuntimeError, match="mixed sources"):
            g.install_g71c_objbank_triton()
    assert bank.update_object_bank_post_chunk is original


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


@pytest.mark.parametrize("invalid", [0, 1, None, "true", 0.0])
def test_writer_fast_scores_type(invalid):
    with pytest.raises(TypeError, match="fast_scores"):
        g.install_g71c_objbank_triton(fast_scores=invalid)
    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER


@pytest.mark.parametrize("fast_scores", [False, True])
def test_writer_fast_scores_lease(fast_scores, monkeypatch):
    install = g.install_g71c_objbank_triton
    assert inspect.signature(install).parameters["fast_scores"].default is False
    monkeypatch.setattr(g, "_dispatch", lambda kwargs, kernels, *, fast_scores=False: fast_scores)
    with install(fast_scores=fast_scores) as first:
        writer = bank.update_object_bank_post_chunk
        assert inspect.signature(writer) == inspect.signature(g._NATIVE_WRITER)
        with install(fast_scores=fast_scores):
            with pytest.raises(RuntimeError, match="fast_scores"):
                install(fast_scores=not fast_scores)
            first.close()
            assert bank.update_object_bank_post_chunk is writer
            assert writer() is fast_scores
            if fast_scores:
                with pytest.raises(RuntimeError, match="fast_scores"):
                    install()
    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER
    assert "writer" not in g._shared
    with install():
        assert bank.update_object_bank_post_chunk() is False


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


@pytest.mark.parametrize("fast_scores", [False, True])
@pytest.mark.parametrize("bk,n,slots", [(2, 3, 0), (0, 3, 4), (2, 0, 4)])
def test_neg_anchor_sim_empty(bk, n, slots, fast_scores, monkeypatch):
    monkeypatch.setattr(g, "_neg_anchor_sim_kernel", None)
    neg = torch.empty(bk * n, 8, dtype=torch.float64)
    anchor = neg.new_empty((bk, slots, 8))
    valid = torch.zeros(bk, slots, dtype=torch.bool)
    kernels = []
    scores = g._neg_anchor_sim(neg, anchor, valid, n, fast_scores=fast_scores, kernels=kernels)
    torch.testing.assert_close(scores, neg.new_full((bk, n), -torch.inf))
    assert not kernels


@pytest.mark.parametrize("proto_shape,n,expected", [
    ((2, 0, 8), 3, (2, 3, 0)),
    ((0, 4, 8), 3, (0, 3, 4)),
    ((2, 4, 8), 0, (2, 0, 4)),
    ((0, 8), 3, (0, 3)),
    ((2, 8), 0, (2, 0)),
])
def test_paired_dots_empty(proto_shape, n, expected, monkeypatch):
    monkeypatch.setattr(g, "_paired_dot_kernel", None)
    candidates = torch.empty(0, 8, dtype=torch.float16)
    protos = candidates.new_empty(proto_shape)
    kernels = []
    scores = g._paired_dots(candidates, protos, n, kernels)
    torch.testing.assert_close(scores, torch.empty(expected, dtype=torch.float32))
    assert not kernels


def _check_fast_scores(device):
    from types import SimpleNamespace

    bk, n = 3, 5
    gen = torch.Generator(device=device).manual_seed(78)

    def unit(*shape):
        return torch.nn.functional.normalize(torch.randn(*shape, generator=gen, device=device), dim=-1)

    x = unit(bk * n, 128)
    prompt = unit(bk, 1, 128)
    for p in range(9):
        parts = unit(bk, p, 128)
        valid = torch.zeros(bk, p, dtype=torch.bool, device=device)
        valid[1, 1::2] = True
        valid[2] = True
        state = SimpleNamespace(prompt_proto=prompt, immutable_part_protos=parts, part_valid=valid)
        scores = g._anchor_scores(x, state, n, fast_scores=True).view(bk, n, -1)
        assert scores.size(2) == 1 + p * (p + 1) // 2
        neg = g._neg_anchor_sim(x, parts, valid, n, fast_scores=True)
        for b, count in enumerate((0, p // 2, p)):
            rows = x[b * n:(b + 1) * n]
            torch.testing.assert_close(scores[b, :, 0], rows @ prompt[b, 0], atol=1e-6, rtol=0)
            if count:
                start = 1 + count * (count - 1) // 2
                dots = rows @ parts[b, valid[b]].T
                torch.testing.assert_close(scores[b, :, start:start + count], dots, atol=1e-6, rtol=0)
                torch.testing.assert_close(neg[b], dots.amax(1), atol=1e-6, rtol=0)
            else:
                assert torch.isneginf(neg[b]).all()
    for p, d in ((1, 48), (4, 128)):
        candidates, protos = unit(bk, n, p, d), unit(bk, p, d)
        actual = g._paired_dots(candidates.flatten(0, 2), protos, n, [])
        torch.testing.assert_close(actual, (candidates * protos[:, None]).sum(-1), atol=1e-6, rtol=0)
        if p == 1:
            competitor = g._paired_dots(candidates.flatten(0, 2), protos[:, 0], n, [])
            torch.testing.assert_close(competitor, actual[:, :, 0])


def test_fast_scores_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "runpy.run_path(sys.argv[1])['_check_fast_scores']('cpu')", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


def test_fast_scores_cuda(gpu):
    _check_fast_scores(gpu)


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


@torch.no_grad()
def _centroid_boundary(device="cpu"):
    kw = _case(device, "pos_provisional_drm", False, t=2, hp=8, d=16, scale=1)
    kw.update(recent_slots=2, long_slots=3, prov_neg_slots=2, drm_slots=3)
    kw["mask_logits"].fill_(-100.)
    mid = kw["mid_out"]
    mid["s_pos_map"].zero_()
    mid["s_pos_map"][0, 1, -1, -1] = .302
    mid["live_prompt_proto"].zero_()[..., 0] = 1
    mid["live_part_valid"].zero_()
    mid["writer_tok"].zero_()[..., 1] = 1
    state = bank.update_object_bank_post_chunk(**kw)
    state.prov_neg_centroid[0, 0] = torch.tensor([1., .39999992])
    kw["incoming_state"] = state
    bound = g._WRITER_SIGNATURE.bind(**kw)
    bound.apply_defaults()
    native = bank.update_object_bank_post_chunk(**kw)
    fast = g._write(bound.arguments, [])
    _equal(native, fast)
    if device == "cpu":
        assert native.prov_neg_valid.all() and not native.drm_valid.any()
        assert native.prov_neg_centroid[0, 1].tolist() == [1., 1.]
    else:
        print("CUDA boundary, native / fast DRM counts", native.drm_valid.sum().item(),
              fast.drm_valid.sum().item())
        assert native.drm_valid.sum().item() == 1
        assert not native.prov_neg_valid.any()


def test_centroid_promotion_boundary_cuda(gpu):
    _centroid_boundary(gpu)


def test_centroid_promotion_boundary():
    # Triton selects the interpreter at import time. Keep GPU JIT tests isolated.
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys; runpy.run_path(sys.argv[1])['_centroid_boundary']()", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


@torch.no_grad()
def _astra_case():
    # Keep the original seed-7103 CPU draws even when replaying on CUDA.
    kw = _case("cpu", "pos_bank", False, b=1, t=2, d=128, hp=8, scale=1)
    mid = kw["mid_out"]
    kw["mask_logits"].fill_(-9)[:, 1, 0, 0, :4] = 9
    mid["writer_tok"].copy_(mid["live_prompt_proto"][:, :, None, None])
    mid["live_part_valid"].zero_()
    mid["admit_prob"].fill_(.9)
    kw["pred_iou"].fill_(.9)
    kw["occ_logits"].fill_(4)
    return kw


def _astra_writer(kw, device):
    kernels = []
    if device == "cpu":
        # CPU dispatch delegates to PR-2K. Exercise the interpreted scan directly.
        bound = g._WRITER_SIGNATURE.bind(**kw)
        bound.apply_defaults()
        fast = g._write(bound.arguments, kernels)
        assert len(kernels) == 2
    else:
        old = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            fast = g._dispatch(kw, kernels)
        finally:
            torch.cuda.set_sync_debug_mode(old)
        assert [k.name for k in kernels] == ["_pool_kernel", "_descriptor_kernel", "_scan_kernel"]
    return fast


def _astra_direction(kw, seed):
    kw["mask_logits"].fill_(-128)[:, 1, 0, 0, :4] = 128
    u = torch.zeros(128, dtype=torch.float64)
    u[:64] = 0.125
    kw["mid_out"]["writer_tok"].copy_(u)
    v = torch.randn(128, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    return u, v


def _astra_anchor(u, v):
    v = v - u * (v @ u)
    v = v / v.norm()
    return (0.30 * u + 0.91**0.5 * v).float()


@torch.no_grad()
def _astra_boundary(seed, device):
    from torch.utils._pytree import tree_map_only

    kw = _astra_case()
    mid = kw["mid_out"]
    if seed == 3:
        u, v = _astra_direction(kw, seed)
        mid["live_prompt_proto"].copy_(u)
    else:
        assert seed == 7103
        # Reconstruct the original midpoint independently of the fixed writer.
        # The old interpreter pooled four FMAs per lane, then opposite halves.
        w = kw["mask_logits"][0, 1, 0].flatten().sigmoid()
        z = mid["writer_tok"][0, 1].flatten(0, 1)
        p = bank._safe_l2_norm_fp32(w @ z).double()
        lanes = w[::4, None] * z[::4]
        for i in range(1, 4):
            lanes = lanes.addcmul(w[i::4, None], z[i::4])
        while len(lanes) > 1:
            lo, hi = lanes.chunk(2)
            lanes = lo + hi
        q = bank._safe_l2_norm_fp32(lanes[0]).double()
        u = (p + q) / (p + q).norm()
        v = p - q
    anchor = _astra_anchor(u, v)
    if seed == 7103:
        assert p.float() @ anchor > .30 > q.float() @ anchor

    kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)
    anchor = anchor.to(device)
    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER

    # Check the pooled descriptor before admission can hide a rounding error.
    desc = bank.update_object_bank_post_chunk(**kw).recent_protos[0, -1]
    weights = kw["mask_logits"][0, 1, 0].flatten().sigmoid()
    tokens = kw["mid_out"]["writer_tok"][0, 1].flatten(0, 1)
    assert torch.equal(desc, bank._safe_l2_norm_fp32(weights @ tokens))
    assert torch.equal(desc, _astra_writer(kw, device).recent_protos[0, -1])
    if seed == 3:
        assert torch.equal(desc, u.float().to(device))
    kw["mid_out"]["live_prompt_proto"][0, 0].copy_(anchor)
    native = bank.update_object_bank_post_chunk(**kw)
    sim = desc.dot(anchor).item()
    assert abs(sim - .30) < 1e-6
    writes = int(seed == 3) if device == "cuda" else int(seed == 7103)
    assert int(sim >= .30) == native.recent_valid.sum().item() == writes
    assert native.steps_since_trusted_write.item() == 1 - writes
    fast = _astra_writer(kw, device)
    _equal(native, fast)
    print("Astra", device, seed, "similarity", sim, "writes / steps since write",
          native.recent_valid.sum().item(), native.steps_since_trusted_write.item())


@pytest.mark.parametrize("seed", [7103, 3])
def test_astra_midpoint_admission_cuda(gpu, seed):
    _astra_boundary(seed, gpu)


@torch.no_grad()
def _astra_part_admission(device):
    from torch.utils._pytree import tree_map_only

    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER

    def check(seed, parts, original_prompt=False):
        kw = _astra_case()
        mid = kw["mid_out"]
        u, v = _astra_direction(kw, seed)
        anchor = _astra_anchor(u, v)
        if parts:
            if not original_prompt:
                mid["live_prompt_proto"].copy_(-u)
            mid["live_part_valid"][0, :parts] = True
            mid["live_part_protos"][0, :parts].copy_(anchor)
        else:
            mid["live_prompt_proto"].copy_(anchor)
        kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)
        native = bank.update_object_bank_post_chunk(**kw)
        assert native.part_valid.sum().item() == parts
        desc = u.float().to(device)
        sim = torch.dot(desc, native.prompt_proto[0, 0]).item()
        if parts:
            valid_imm = native.immutable_part_protos[0, native.part_valid[0]]
            sim = max(sim, (valid_imm @ desc).amax().item())
        assert abs(sim - .30) < 1e-6
        writes = int(sim >= .30)
        assert native.recent_valid.sum().item() == writes
        assert native.steps_since_trusted_write.item() == 1 - writes
        assert native.absence_streak.item() == 0
        fast = _astra_writer(kw, device)
        try:
            _equal(native, fast)
        except AssertionError as exc:
            raise AssertionError(f"{device=} {parts=} {seed=} {sim=}") from exc
        if original_prompt:
            if device == "cpu":
                assert sim == 0.29999998211860657
            print("Astra original prompt", device, seed, "part similarity", sim, "writes", writes)
        return writes

    check(3, 1, original_prompt=True)
    for parts in (0, 1, 4):
        writes = sum(check(seed, parts) for seed in range(100))
        assert 0 < writes < 100
        print(f"Astra {device} parts={parts} mismatches=0/100 writes={writes}")


def _carbon_direction(d, cap, seed):
    u = torch.zeros(d, dtype=torch.float64)
    if d == 128:
        u[:64] = .125
    else:
        u[:16] = .25
    v = torch.randn(d, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    v -= u * (v @ u)
    return u.float(), (cap * u + (1 - cap**2)**.5 * (v / v.norm())).float()


@torch.no_grad()
def _carbon_boundaries(device):
    from torch.utils._pytree import tree_map_only

    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER

    def check(kw):
        kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)
        ref = bank.update_object_bank_post_chunk(**kw)
        if device == "cpu":
            bound = g._WRITER_SIGNATURE.bind(**kw)
            bound.apply_defaults()
            actual = g._write(bound.arguments, [])
        else:
            old = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode("error")
                actual = g.update_object_bank_post_chunk(**kw)
            finally:
                torch.cuda.set_sync_debug_mode(old)
        _equal(ref, actual)
        return ref

    u, imm = _carbon_direction(128, .70, 0)
    for mode in ("prompt_parts", "pos_bank"):
        kw = _astra_case()
        kw.update(mode=mode, part_ema_rate=.5, enable_pos_bank_part_ema=True, min_fg_area_px=1)
        kw["mask_logits"].fill_(-128)[0, 1, 0, 0, 0] = 128
        mid = kw["mid_out"]
        mid["live_prompt_proto"].copy_(u)
        mid["live_part_valid"][0, 0] = True
        mid["live_part_protos"][0, 0].copy_(imm)
        mid["z_enc"] = mid["writer_tok"].copy_(u)
        ref = check(kw)
        assert not torch.equal(ref.slow_part_protos[0, 0], ref.immutable_part_protos[0, 0])

    # Seed 3 also distinguishes CUDA sum from dot on the 48-channel decoder.
    for seed in (0, 3):
        u, fg = _carbon_direction(48, .78, seed)
        kw = _case("cpu", "decoder_compic2", True, t=2, d=48, hp=48, scale=1)
        kw["mask_logits"].fill_(-128)
        dec = kw["mid_out"]
        kw.update(mid_out=None, dec_out=dec)
        dec["live_prompt_proto"].copy_(fg)
        dec["writer_tok"].copy_(u)
        dec["s_pos_map"].zero_()[0, 1, 0, 0] = 1.
        assert check(kw).dec_comp_valid.tolist() == [[True, False, False, False]]

    u, pos = _carbon_direction(128, .72, 3)
    kw = _case("cpu", "pos_drm_presence", False, t=3, scale=1)
    kw.update(num_parts=0, recent_slots=1, long_slots=1, prov_neg_slots=1, drm_slots=1)
    kw["mask_logits"].fill_(-128)
    mid = kw["mid_out"]
    for key in ("live_part_protos", "live_part_valid"):
        mid[key] = mid[key][:, :0]
    mid["live_prompt_proto"].copy_(-u)
    mid["writer_tok"].copy_(u)
    mid["s_pos_map"].zero_()[0, 1:, 7, 7] = 1.
    kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)
    state = bank.update_object_bank_post_chunk(**kw, objbank_update_last_n=0)
    state.recent_valid.fill_(True)
    state.long_valid.fill_(True)
    state.recent_protos.copy_(pos)
    state.long_protos.copy_(pos)
    kw["incoming_state"] = state
    with pytest.MonkeyPatch.context() as patch:
        if device == "cpu":
            # Exercise the CUDA GEMV order under the interpreter. Grace uses
            # the same reduction for one and two rows and would miss the bug.
            run = g._scan_kernel.run
            patch.setattr(g._scan_kernel, "run", lambda *args, **opts: run(*args[:-1], True, **opts))
        assert check(dict(kw, objbank_update_last_n=1)).prov_neg_valid.item()
        assert check(kw).drm_valid.item()


def test_carbon_boundaries_cuda(gpu):
    _carbon_boundaries(gpu)


def test_carbon_boundaries_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "runpy.run_path(sys.argv[1])['_carbon_boundaries']('cpu')", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


def _seed_negative(state, stage, old, v11):
    if stage == "confirmed":
        state.drm_valid[0, 0] = True
        state.drm_protos[0, 0].copy_(old)
        state.drm_strength[0, 0] = .5
    else:
        state.prov_neg_valid[0, 0] = True
        state.prov_neg_protos[0, 0].copy_(old)
        state.prov_neg_centroid[0, 0].fill_(1.)
        state.prov_neg_count[0, 0] = 2 if v11 else 1


@torch.no_grad()
def _astra_positive_memory(device):
    from torch.utils._pytree import tree_map_only

    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER
    cap = .72
    e = torch.zeros(128, dtype=torch.float64)
    e[-1] = 1.

    def check(seed, v11, memory, stage="initial"):
        kw = _astra_case()
        kw.update(mode="pos_drm_presence", objbank_v11_gates=v11)
        u, v = _astra_direction(kw, seed)
        mid = kw["mid_out"]
        mid["live_prompt_proto"].copy_(e)
        mid["writer_tok"][0, 1, 0, :4] = e
        mid["s_pos_map"].zero_()[0, 1, 7, 7] = 1.
        kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)
        state = bank.update_object_bank_post_chunk(**kw, objbank_update_last_n=0)
        kw["incoming_state"] = state
        neg = u.float().to(device)
        if stage == "initial":
            v -= u * (v @ u)
            positive = (cap * u + (1 - cap**2)**.5 * (v / v.norm())).float()
            candidate = neg
        else:
            # Freeze Astra's CPU fixture on both devices. Only the normalized
            # blend hits the boundary, with both input descriptors below it.
            gen = torch.Generator().manual_seed(seed)

            def orthogonal(*basis):
                x = torch.randn(128, dtype=torch.float64, generator=gen)
                x[-1] = 0.
                for axis in basis:
                    x -= axis * (axis @ x)
                return x / x.norm()

            axis = orthogonal(u)
            old = (.875 * u + (1 - .875**2)**.5 * axis).float()
            pre = .8 * old + .2 * u.float() if stage == "confirmed" else .65 * old + .35 * u.float()
            blend = bank._safe_l2_norm_fp32(pre).double()
            positive = (cap * (blend / blend.norm()) + .36 * e
                        + (1 - cap**2 - .36**2)**.5 * orthogonal(u, axis)).float()
            candidate = bank._safe_l2_norm_fp32(pre.to(device))
            assert positive @ old < cap and positive @ u.float() < cap
            _seed_negative(state, stage, old, v11)
        if memory in ("single", "dot"):
            # Keep recognizable foreground but suppress its write to isolate
            # the one-row GEMV and the independent torch.dot veto.
            kw.update(recent_q_thresh=1., long_q_thresh=1.)
        if memory == "dot":
            mid = kw["mid_out"]
            mid["writer_tok"][0, 1, 0, :4].copy_(positive)
            state.prompt_proto[0, 0].copy_(positive)
        elif memory in ("recent", "single"):
            state.recent_valid[0, -1] = True
            state.recent_protos[0, -1].copy_(positive)
        else:
            state.long_valid[0, 0] = True
            state.long_protos[0, 0].copy_(positive)

        native = bank.update_object_bank_post_chunk(**kw)
        live = torch.cat((native.recent_protos[native.recent_valid], native.long_protos[native.long_valid]))
        if memory == "dot":
            assert live.size(0) == 0
            sim = torch.dot(candidate, bank._safe_l2_norm_fp32(positive.to(device) * 4))
        else:
            assert live.size(0) == (1 if memory == "single" else 3)
            sim = (live @ candidate).amax()
        assert abs(sim.item() - cap) < 1e-6
        allowed = sim.item() < cap if memory == "dot" else bool(sim < cap)
        if device == "cpu" and memory != "dot" and (seed == 0 or stage != "initial"):
            assert sim.item() == 0.7199999690055847 and allowed
        try:
            fast = _astra_writer(kw, device)
            _equal(native, fast)
            if stage == "initial":
                assert native.prov_neg_valid.any().item() == allowed
                if seed == 0:
                    for _ in range(2):
                        native = bank.update_object_bank_post_chunk(**dict(kw, incoming_state=native))
                        fast = _astra_writer(dict(kw, incoming_state=fast), device)
                        _equal(native, fast)
                    assert native.drm_valid.any().item() == allowed
            elif stage == "provisional":
                assert native.drm_valid.any().item() == allowed
                assert native.prov_neg_valid.any().item() != allowed
            else:
                assert (native.drm_age[0, 0].item() == 0) == allowed
                expected = (.45 if v11 else .48) + (.25 if allowed else 0.)
                assert native.drm_strength[0, 0].item() == pytest.approx(expected)
        except AssertionError as exc:
            raise AssertionError(f"{device=} {v11=} {memory=} {stage=} {seed=} {sim=}") from exc
        return allowed

    for v11 in (True, False):
        for memory in ("recent", "long"):
            writes = sum(check(seed, v11, memory) for seed in range(100))
            assert 0 < writes < 100
            print(f"Astra positive {device} {v11=} {memory} mismatches=0/100 {writes=}")
        for memory in ("single", "dot"):
            for seed in range(8):
                check(seed, v11, memory)
        for seed, stage in ((16, "provisional"), (90, "confirmed")):
            allowed = check(seed, v11, "recent", stage)
            print(f"Astra positive {device} {v11=} {stage} {seed=} {allowed=}")


def test_astra_positive_memory_cuda(gpu):
    _astra_positive_memory(gpu)


def test_astra_positive_memory_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "runpy.run_path(sys.argv[1])['_astra_positive_memory']('cpu')", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


@torch.no_grad()
def _astra_drm_collision(device):
    from torch.utils._pytree import tree_map_only

    assert bank.update_object_bank_post_chunk is g._NATIVE_WRITER

    def check(seed, parts, v11, stage):
        kw = _astra_case()
        kw.update(mode="pos_drm_presence", objbank_v11_gates=v11)
        mid = kw["mid_out"]
        cap = .78 if v11 else .80
        u, v = _astra_direction(kw, seed)
        neg = u.float().to(device)
        candidate = neg
        v = v - u * (v @ u)
        if stage != "initial":
            # Both inputs clear the cap. Only the normalized blend lies
            # on the boundary. Keep v orthogonal to their entire plane.
            old = .875 * neg
            old[64] = (1 - .875**2)**.5
            v[64] = 0
            candidate = bank._safe_l2_norm_fp32(
                .8 * old + .2 * neg if stage == "confirmed" else .65 * old + .35 * neg)
            u = candidate.cpu().double()
            u /= u.norm()
        v = v / v.norm()
        anchor = (cap * u + (1 - cap**2)**.5 * v).float()
        e = torch.zeros(128)
        e[-1] = 1.
        mid["live_prompt_proto"].copy_(e if parts else anchor)
        mid["live_part_valid"][0, :parts] = True
        mid["live_part_protos"][0, :parts].copy_(anchor)
        mid["writer_tok"][0, 1, 0, :4] = e
        mid["s_pos_map"].zero_()[0, 1, 7, 7] = 1.
        kw = tree_map_only(torch.Tensor, lambda x: x.to(device), kw)

        if stage != "initial":
            state = bank.update_object_bank_post_chunk(**kw, objbank_update_last_n=0)
            kw["incoming_state"] = state
            _seed_negative(state, stage, old, v11)

        native = bank.update_object_bank_post_chunk(**kw)
        anchors = torch.cat((native.prompt_proto[0], native.immutable_part_protos[0, native.part_valid[0]]))
        sim = (anchors @ candidate).amax()
        assert anchors.shape == (parts + 1, 128) and abs(sim.item() - cap) < 1e-6
        allowed = bool(sim <= cap)
        if stage == "initial":
            assert native.prov_neg_valid.any().item() == allowed
        else:
            assert (anchors @ neg).amax() < cap and (anchors @ old).amax() < cap
            if stage == "confirmed":
                assert (native.drm_age[0, 0].item() == 0) == allowed
            else:
                assert native.drm_valid.any().item() == allowed
        try:
            fast = _astra_writer(kw, device)
            _equal(native, fast)
            if stage == "initial" and parts == 1 and seed == (0 if v11 else 8):
                assert native.recent_valid.sum().item() == 1
                if device == "cpu":
                    assert sim.item() == (0.7800000905990601 if v11 else 0.8000000715255737)
                for _ in range(2):
                    native = bank.update_object_bank_post_chunk(**dict(kw, incoming_state=native))
                    fast = _astra_writer(dict(kw, incoming_state=fast), device)
                    _equal(native, fast)
                assert native.drm_valid.any().item() == allowed
                print(f"Astra DRM {device} {seed=} {cap=} sim={sim.item()} confirmed={int(allowed)}")
        except AssertionError as exc:
            raise AssertionError(f"{device=} {cap=} {parts=} {stage=} {seed=} {sim=}") from exc
        return allowed

    for v11 in (True, False):
        for parts in (0, 1, 4):
            for stage in ("initial", "provisional", "confirmed"):
                writes = sum(check(seed, parts, v11, stage) for seed in range(100))
                assert 0 < writes < 100
                print(f"Astra DRM {device} {v11=} {parts=} {stage} mismatches=0/100 {writes=}")


def test_astra_drm_collision_cuda(gpu):
    _astra_drm_collision(gpu)


def test_astra_drm_collision_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "runpy.run_path(sys.argv[1])['_astra_drm_collision']('cpu')", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


def test_astra_part_admission_cuda(gpu):
    _astra_part_admission(gpu)


@torch.no_grad()
def test_astra_part_graph_replay(gpu):
    from torch.utils._pytree import tree_map_only

    kw = _astra_case()
    kw["mode"] = "pos_drm_presence"
    u, v = _astra_direction(kw, 3)
    kw["mid_out"]["live_part_protos"][0, 3].copy_(_astra_anchor(u, v))
    kw = tree_map_only(torch.Tensor, lambda x: x.to(gpu), kw)
    valid = kw["mid_out"]["live_part_valid"]
    _astra_writer(kw, gpu)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = g.update_object_bank_post_chunk(**kw)
    # Replay with non-prefix valid slots and changing GEMV sizes.
    for count in (0, 1, 2, 3, 4):
        valid[:, 4 - count:] = True
        graph.replay()
        _equal(bank.update_object_bank_post_chunk(**kw), actual)


def test_astra_admission_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "tests = runpy.run_path(sys.argv[1]); "
                    "tests['_astra_boundary'](7103, 'cpu'); tests['_astra_boundary'](3, 'cpu'); "
                    "tests['_astra_part_admission']('cpu')", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)


@torch.no_grad()
def test_descriptor_admission_boundary_cuda(gpu):
    # Four nearly cancelling positives make the FP32 GEMV order observable.
    kw = _case(gpu, "pos_bank", False, t=2, hp=8, scale=1)
    mid = kw["mid_out"]
    mid["live_part_valid"].zero_()
    mid["admit_prob"].fill_(1.)
    kw["occ_logits"].fill_(4.)
    kw["pred_iou"].fill_(1.)
    logits = kw["mask_logits"][0, 1, 0].flatten()
    logits.fill_(-100.)
    logits[:4] = 1.
    tokens = mid["writer_tok"][0, 1].flatten(0, 1)
    tokens[2:4] = torch.nn.functional.normalize(-tokens[:2] + .02 * tokens[24:26], dim=1)
    weights = logits.sigmoid()
    desc = bank._safe_l2_norm_fp32(weights @ tokens)
    # An alternative summation only constructs the input. The unmodified
    # PR-2K CUDA writer below is the sole oracle for both decisions.
    products = weights[:4, None] * tokens[:4]
    alt = bank._safe_l2_norm_fp32((products[0] + products[2]) + (products[1] + products[3]))

    def unit(v):
        return v / v.norm()

    midpoint = unit(desc.double() + alt.double())
    delta = desc.double() - alt.double()
    axis = unit(delta - midpoint * delta.dot(midpoint))
    for sign in (1, -1):
        anchor = (.30 * midpoint + sign * (1 - .30**2)**.5 * axis).float()
        mid["live_prompt_proto"][0, 0].copy_(anchor)
        sim, other = desc.dot(anchor).item(), alt.dot(anchor).item()
        assert abs(sim - .30) < 1.e-5 and (sim - .30) * (other - .30) < 0
        native = bank.update_object_bank_post_chunk(**kw)
        kernels = []
        fast = g._dispatch(kw, kernels)
        assert "_descriptor_kernel" in [k.name for k in kernels]
        print("CUDA descriptor similarity", sim, other, "native / fast writes",
              native.recent_valid.sum().item(), fast.recent_valid.sum().item())
        assert native.recent_valid.sum().item() == int(sign > 0)
        _equal(native, fast)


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
                         center, flags, valid, score, score, score, quality, valid, 0.42, 0.50, 8, 8, 64, False, True, True,
                         num_warps=4, enable_fp_fusion=False)
    assert ((flags & 32) != 0).tolist() == [False, True, False, False]


def test_v1_mass_boundary(gpu):
    # A positive sub-ULP perturbation keeps sigmoid at 0.5 but passes hard support.
    kw = _case(gpu, "pos_bank", False, b=2, t=2, hp=1, d=16)
    logits = torch.full((2, 2, 1, 20, 25), -100., device=gpu)
    kw["min_fg_area_px"] = 1
    logits[0, 1, 0, 0, 0] = 1.e-9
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


def _training_case(device, mode, bk, n, hp):
    comp = mode == "decoder_compic2"
    kw = _case(device, mode, b=bk, t=n + 1, d=48 if comp else 128, hp=hp, scale=4 if comp else 16)
    kw["objbank_update_last_n"] = n
    mid = kw["mid_out"]
    if comp:
        kw.update(mid_out=None, dec_out=mid)
    else:
        kw.update(enable_pos_bank_part_ema=True, part_ema_rate=.03)
        mid["live_part_valid"][:, 1] = False
        mid["z_enc"] = torch.nn.functional.normalize(
            mid["live_part_protos"][:, :1, None, None] + mid["writer_tok"] * .15, dim=-1)
    return kw


@pytest.mark.parametrize("mode,hp", [("pos_drm_presence", 64), ("decoder_compic2", 256),
                                     ("decoder_compic2", 288)])
@pytest.mark.parametrize("bk", [1, 2, 4])
@pytest.mark.parametrize("n", [12, 15, 18, 23, 31])
def test_fast_writer_carry(gpu, mode, hp, bk, n):
    kw = _training_case(gpu, mode, bk, n, hp)
    ref = actual = None
    with g.install_g71c_objbank_triton(fast_scores=True):
        for step in range(4):
            # Increasing gaps at the tail exercise decay and counters across chunks.
            if step:
                kw["occ_logits"][:, -step:] = -10.
                if mode == "decoder_compic2":
                    kw["dec_out"]["s_pos_map"][:, -step:] = 0.
            ref = g._NATIVE_WRITER(**dict(kw, incoming_state=ref))
            actual = bank.update_object_bank_post_chunk(**dict(kw, incoming_state=actual))
            _equal(ref, actual, atol=1e-6)
            assert (actual.global_frame_step == (step + 1) * n).all()
            if mode == "decoder_compic2":
                assert actual.dec_comp_valid.any()
            else:
                assert actual.recent_valid.any() and actual.drm_valid.any()
                assert not torch.equal(actual.slow_part_protos, actual.immutable_part_protos)


@pytest.mark.parametrize("mode,hp", [("pos_drm_presence", 64), ("decoder_compic2", 288)])
@pytest.mark.parametrize("fast_scores", [False, True])
def test_writer_scores_no_sync(gpu, mode, hp, fast_scores):
    kw = _training_case(gpu, mode, 2, 23, hp)
    kw["incoming_state"] = g._NATIVE_WRITER(**kw)
    kernels = []
    with g.install_g71c_objbank_triton(fast_scores=fast_scores):
        warm = g._dispatch(kw, kernels, fast_scores=fast_scores)
        old = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            actual = bank.update_object_bank_post_chunk(**kw)
        finally:
            torch.cuda.set_sync_debug_mode(old)
    _equal(warm, actual)
    expected = ["_paired_dot_kernel"]
    if mode == "pos_drm_presence":
        expected = ["_anchor_scores_kernel", "_neg_anchor_sim_kernel"] + expected
    assert [k.name for k in kernels if k.name in expected] == (expected if fast_scores else [])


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


_PTX_FLAGS = (("-O3",), ("-O3", "-lineinfo", "--regAllocOptLevel=2"), ("-O3", "--register-usage-level=2"))


@pytest.mark.parametrize("kernel,pointers,constants,warps", [
    *((g._anchor_scores_kernel, ["*fp32", "*fp32", "*fp32", "*u1", "*fp32"],
       dict(D=128, WIDTH=128, P=p, P_BLOCK=g.triton.next_power_of_2(max(1, p))), 4)
      for p in (0, 1, 4, 7, 8)),
    *((g._neg_anchor_sim_kernel, ["*fp32", "*fp32", "*u1", "*fp32"],
       dict(D=128, WIDTH=128, S=s, S_BLOCK=g.triton.next_power_of_2(max(1, s))), 4)
      for s in (0, 1, 5, 9)),
    *((g._paired_dot_kernel, ["*fp32"] * 3, dict(P=p, D=d, WIDTH=g.triton.next_power_of_2(d)), 2)
      for p, d in ((1, 48), (4, 128), (8, 128))),
])
def test_offline_sm103a_fast_score_spills(kernel, pointers, constants, warps):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    types = pointers + ["i32"] + ["constexpr"] * len(constants)
    signature = dict(zip(kernel.arg_names, types, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(pointers))}
    src = ASTSource(kernel, signature, constexprs=constants, attrs=attrs)
    obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32),
                           options={"num_warps": warps, "enable_fp_fusion": False})
    ptx = obj.asm["ptx"]
    assert ".target sm_103a" in ptx
    assert not scan.scan(ptx)
    regs, stack, stores, loads = scan.ptxas_stats(ptx, _PTX_FLAGS)
    assert 0 < regs <= 255 and (stack, stores, loads) == (0, 0, 0)
    print(obj.name, constants, regs, "regs", (stack, stores, loads), "B stack/spill stores/spill loads")


@pytest.mark.parametrize("slots", [1, 2, 4, 8, 16])
def test_offline_sm103a_drm_scan_spills(slots):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    constants = dict(PartKeep=None, D=128, WIDTH=128, A=min(5, slots), R=slots, L=slots,
                     P=slots, M=slots, S=slots, DRM=True, GAP=1, TTL=12, DECAY=.90,
                     OBS=3, ACAP=.78, PCAP=.72, CUDA=True)
    types = [
        "*fp32", "*fp32", "*fp32", "*i32", "*fp64", "*fp32", "*u1", "*fp32", "*fp32",
        "*fp32", "*fp32", "*i64", "*u1", "*fp32", "*fp32", "*i64", "*u1",
        "*fp32", "*i32", "*i32", "*fp32", "*u1", "*fp32", "*fp32", "*i32", "*u1",
        "*i64", "*i32", "*i32", "constexpr", "i32",
    ] + ["constexpr"] * (len(constants) - 1)
    signature = dict(zip(g._scan_kernel.arg_names, types, strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, typ in enumerate(types) if typ.startswith("*")}
    src = ASTSource(g._scan_kernel, signature, constexprs=constants, attrs=attrs)
    obj = g.triton.compile(src, target=GPUTarget("cuda", 103, 32),
                           options={"num_warps": 8, "enable_fp_fusion": False})
    ptx = obj.asm["ptx"]
    assert ".target sm_103a" in ptx
    assert not scan.scan(ptx)
    regs, stack, stores, loads = scan.ptxas_stats(ptx, _PTX_FLAGS)
    assert 0 < regs <= 255 and (stack, stores, loads) == (0, 0, 0)
    print(f"offline S={slots}", regs, "regs", (stack, stores, loads), "B stack/spill stores/spill loads")


@pytest.mark.parametrize("mode,v11", [("pos_bank", False), ("pos_provisional_drm", False),
                                      ("pos_drm_presence", True), ("prompt_parts", True),
                                      ("decoder_compic2", True)])
@pytest.mark.parametrize("hp", [48, 64, 72])
def test_graph_and_spills(gpu, mode, v11, hp):
    kw = _case(gpu, mode, v11, hp=hp, t=24, scale=16, d=48 if mode == "decoder_compic2" else 128)
    ema = mode in ("pos_drm_presence", "pos_bank")
    if ema:
        kw.update(enable_pos_bank_part_ema=True, recent_q_thresh=0.46, long_q_thresh=0.62, min_fg_area_px=9)
    if mode == "prompt_parts" or ema:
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
        if ema:
            assert not torch.equal(ref.slow_part_protos, ref.immutable_part_protos)
            expected.extend(["_descriptor_kernel", "_parts_scan"])
    assert [k.name for k in kernels] == expected
    for kernel in kernels:
        ptx = kernel.asm["ptx"]
        assert ".target sm_103a" in ptx
        assert not scan.scan(ptx)
        regs, stack, stores, loads = scan.ptxas_stats(ptx, _PTX_FLAGS)
        print(hp * 16, mode, kernel.name, kernel.metadata.shared, "B shared", regs, "regs",
              (stack, stores, loads), "B stack/spill stores/spill loads")
        assert 0 < regs <= 255 and (stack, stores, loads) == (0, 0, 0)
        assert kernel.metadata.shared < 16384


@pytest.mark.parametrize("mode,v11", [("pos_provisional_drm", False), ("pos_drm_presence", True)])
@pytest.mark.parametrize("recent,long", [(2, 3), (12, 16)])
def test_drm_compact_slots_zero_spills(gpu, mode, v11, recent, long):
    """Exercise both padded scan widths with and without spare slots."""
    kw = _case(gpu, mode, v11, b=2, k=2, hp=64, t=8, scale=16)
    kw.update(recent_slots=recent, long_slots=long, objbank_update_last_n=4)
    kw["incoming_state"] = bank.update_object_bank_post_chunk(**kw)
    ref = bank.update_object_bank_post_chunk(**kw)
    kernels = []
    old = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        out = g._dispatch(kw, kernels)
    finally:
        torch.cuda.set_sync_debug_mode(old)
    _equal(ref, out)
    scan_kernels = [k for k in kernels if k.name == "_scan_kernel"]
    assert len(scan_kernels) == 1
    ptx = scan_kernels[0].asm["ptx"]
    assert ".target sm_103a" in ptx
    assert not scan.scan(ptx)
    regs, stack, stores, loads = scan.ptxas_stats(ptx, _PTX_FLAGS)
    assert 0 < regs <= 255 and (stack, stores, loads) == (0, 0, 0)
    assert scan_kernels[0].metadata.shared < 16384
    print(mode, f"slots={recent}/{long}", scan_kernels[0].metadata.shared, "B shared", regs, "regs",
          (stack, stores, loads), "B stack/spill stores/spill loads")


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


@pytest.mark.parametrize("v11", [False, True])
@pytest.mark.parametrize("area", [0, 4, 9])
def test_pr2k_support_visibility_and_legacy_carry(gpu, area, v11):
    kw = _case(gpu, "pos_bank", v11, b=7, t=2, scale=1)
    kw.update(min_fg_area_px=area, recent_q_thresh=0.72, long_q_thresh=0.99)
    mid = kw["mid_out"]
    mid["admit_prob"].fill_(0.9)
    kw["pred_iou"].fill_(0.9)
    kw["occ_logits"].fill_(4)
    logits = kw["mask_logits"].fill_(-9)
    for row, count in enumerate([0, 1, 3, 4, 9, 16, 16]):
        logits[row, 1].flatten()[:count] = 9
    mid["writer_tok"][:] = mid["live_prompt_proto"][:, :, None, None]
    mid["writer_tok"][5, 1].zero_()  # Failed descriptor still counts as visible.
    kw["pred_iou"][6].fill_(0.1)
    carry = bank.make_empty_object_bank_state(7, mode="pos_bank", device=gpu)
    carry.occ_streak.fill_(5)
    carry.absence_streak = carry.steps_since_trusted_write = None
    kw["incoming_state"] = carry
    out = g.update_object_bank_post_chunk(**kw)
    _equal(bank.update_object_bank_post_chunk(**kw), out)
    support = [count >= max(1, area) for count in [0, 1, 3, 4, 9, 16, 16]]
    assert out.absence_streak.tolist() == [0 if yes else 6 for yes in support]
    assert out.steps_since_trusted_write.tolist() == [int(not yes) for yes in support[:5]] + [1, 1]
    assert not out.long_valid.any()
    assert carry.absence_streak is carry.steps_since_trusted_write is None
    kw.update(incoming_state=out, long_q_thresh=0.7)
    kw["occ_logits"].fill_(-0.04)  # A legacy write at 0.49 is visible.
    kw["recent_q_thresh"] = 0.6
    _equal(bank.update_object_bank_post_chunk(**kw), g.update_object_bank_post_chunk(**kw))


@pytest.mark.parametrize("dedup", [None, False, True])
@torch.no_grad()
def test_pr2k_timestamp_reader(gpu, monkeypatch, dedup):
    kw = _case(gpu, "pos_bank", t=2)
    ref = bank.update_object_bank_post_chunk(**kw)
    out = g.update_object_bank_post_chunk(**kw)
    _equal(ref, out)
    # Dedup belongs to the reader. Both writes survive with the same stamp.
    assert out.recent_step[0, -1] == out.long_step[0, 0] == 1
    reader = bank.RevisedTBank1MidBranch(128, mode="pos_bank", objbank_cosine_attn=True,
                                         dedup_pos_slots=dedup).cuda().eval()
    masks = []
    attend = reader._safe_sink_cross_attention

    def record(z, tokens, roles, valid):
        masks.append(valid.clone())
        return attend(z, tokens, roles, valid)

    monkeypatch.setattr(reader, "_safe_sink_cross_attention", record)
    x = kw["mid_out"]["writer_tok"]
    pm = torch.ones(1, 1, 32, 32, device=gpu)
    expected = reader(x, pm, bank_state=ref)
    actual = reader(x, pm, bank_state=out)
    assert torch.equal(masks[0], masks[1])
    assert masks[1][0, -8].item() == (dedup is False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _suffix_teacher(mode, ic=True):
    model = g.models.CorrHyena4DV3(g.models.VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=24, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64, stem_c2=16,
        stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1, corr_mid_requery=True,
        objbank_mode=mode, objbank_dim=16, objbank_num_parts=2, objbank_v11_gates=True,
        hyena_backend="pytorch", use_iter_corr_2pass=ic, ic2_causal_proto=True,
        use_s4_occ_iou_head=True, use_pointrend=True, pointrend_eval_pts=32, vis_pre_head=True)).eval()
    # Make the graft and IC2 residual observable even without a checkpoint.
    head = model.decoder.objbank_dec
    if mode == "decoder_compic2":
        head.w_mask_out.weight.normal_(std=.02)
        head.w_occ_out.weight.normal_(std=.02)
    else:
        head.pres_occ_out.weight.normal_(std=.02)
    if ic:
        model.decoder.iter_corr.iter_fb_s4[-1].weight.normal_(std=.02)
    return model


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
@pytest.mark.parametrize("b,n", [(1, 1), (1, 4), (2, 1), (2, 4)])
@torch.inference_mode()
def test_suffix_teacher(mode, b, n, monkeypatch):
    from second_opt.vos.graft_harness import suppress_carry_staging_guard

    torch.manual_seed(7725)
    model = _suffix_teacher(mode)
    x = torch.randn(b, 24, 3, 64, 64)
    pm = (torch.rand(b, 1, 64, 64) > .7).float()
    cache = model.encode_rgb_stem_2d(x, include_f2=True)
    f2 = cache.pop("f2_rgb")
    kw = dict(query_only_last_n=n, return_occ_diag=True, update_objbank_state=True)
    ref = model(x, pm, cached_rgb_stem=cache, **kw)
    ref_dec = ref["objbank_aux"]["dec"]
    ic = model.decoder.iter_corr
    orig = ic.forward
    shapes = []

    def record(f4, prompt, occ, **kwargs):
        shapes.append((f4.shape, occ.shape, kwargs["T"], kwargs["query_only_last_n"]))
        return orig(f4, prompt, occ, **kwargs)

    monkeypatch.setattr(ic, "forward", record)
    s2 = model.stem.encode_s2_only
    lengths = []

    def encode(frames):
        lengths.append(frames.shape[1])
        return s2(frames)

    monkeypatch.setattr(model.stem, "encode_s2_only", encode)
    before = {module: set(vars(module)) for module in (model, model.decoder, ic, model.decoder.objbank_dec)}
    with g.install_g71c_g1_streaming(model, objbank_suffix=True):
        for features in (cache, dict(cache, f2_rgb=f2[:, -n:]), dict(cache, f2_rgb=f2)):
            shapes.clear()
            out = model(x, pm, cached_rgb_stem=features, **kw)
            assert lengths == [n]
            expected = [((b * 24, 64, 16, 16), (b, 24, 1), 24, n)]
            if mode == "decoder_compic2":
                expected.append(((b, 64, 16, 16), (b, 1, 1), 1, None))
            assert shapes == expected
            assert g._SUFFIX_CALL.get() is g._SUFFIX_WRITER_ACTIVE.get() is None
            for key, val in ref.items():
                if torch.is_tensor(val):
                    torch.testing.assert_close(out[key], val, rtol=0, atol=5e-6)
            for key, val in ref_dec.items():
                if key in ("logits_full", "comp_hidden"):
                    val = val.unflatten(0, (b, 24))[:, -n:].flatten(0, 1)
                elif not key.startswith("live_"):
                    val = val[:, -n:]
                torch.testing.assert_close(out["objbank_aux"]["dec"][key], val, rtol=0, atol=1e-5,
                                           msg=lambda diff: f"{key} {diff}")
            state = out["objbank_next_state"]
            assert (state.global_frame_step == n).all()
            _equal(ref["objbank_next_state"], state, atol=3e-6)
        with suppress_carry_staging_guard():
            held = model(x, pm, cached_rgb_stem=features, objbank_state=state, objbank_update_last_n=n, **kw)
        _equal(state, held["objbank_next_state"])
    assert ic.forward is record
    for module, attrs in before.items():
        assert set(vars(module)) == attrs


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
@pytest.mark.parametrize("route", ["direct", "intervening", "prepend", "append"])
@torch.inference_mode()
def test_suffix_nested_visibility(mode, route):
    from contextlib import ExitStack

    model = _suffix_teacher(mode)
    mid = model.mid_corr_block
    hooks = dict(model._forward_hooks)
    x = torch.randn(1, 6, 3, 64, 64)
    pm = torch.ones(1, 1, 64, 64)
    kw = dict(update_objbank_state=True, return_occ_diag=True)
    with ExitStack() as stack:
        stack.enter_context(g.install_g71c_g1_streaming(model, objbank_suffix=True))
        assert dict(model._forward_hooks) == hooks
        outer_ref = model(x, pm, query_only_last_n=4, **kw)
        inner_ref = model(-x, pm, query_only_last_n=1, **kw)
        nested = []

        def fail(*args):
            assert mid._pre_occ_last is not None
            raise RuntimeError("inner hook failed")

        def inner(*args):
            previous = mid._pre_occ_last
            parents = g._VISIBILITY_STACK.get()
            with model.register_forward_hook(fail, prepend=True), pytest.raises(RuntimeError, match="inner hook"):
                model(-x, pm, query_only_last_n=1, **kw)
            assert g._VISIBILITY_STACK.get() is parents
            assert mid._pre_occ_last is previous
            nested.append(model(-x, pm, query_only_last_n=1, **kw))
            assert g._VISIBILITY_STACK.get() is parents
            assert mid._pre_occ_last is previous

        if route == "intervening":
            other = _suffix_teacher(mode)
            stack.enter_context(g.install_g71c_g1_streaming(other, objbank_suffix=True))
            other_ref = other(x, pm, query_only_last_n=2, **kw)
            stack.enter_context(other.decoder.register_forward_pre_hook(inner))

        def reenter(*args):
            handle.remove()
            if route == "intervening":
                result = other(x, pm, query_only_last_n=2, **kw)
                for key in ("pre_occ_logits", "pre_occ_logit"):
                    torch.testing.assert_close(result[key], other_ref[key], rtol=0, atol=0)
                assert other.mid_corr_block._pre_occ_last is None
            else:
                inner()

        if route in ("prepend", "append"):
            handle = model.register_forward_hook(reenter, prepend=route == "prepend")
        else:
            handle = model.decoder.register_forward_pre_hook(reenter)
        stack.enter_context(handle)
        outer = model(x, pm, query_only_last_n=4, **kw)
        for key in ("pre_occ_logits", "pre_occ_logit"):
            torch.testing.assert_close(outer[key], outer_ref[key], rtol=0, atol=0)
            torch.testing.assert_close(nested[0][key], inner_ref[key], rtol=0, atol=0)
        assert mid._pre_occ_last is None
        assert not g._VISIBILITY_STACK.get()
        assert g._SUFFIX_CALL.get() is g._SUFFIX_WRITER_ACTIVE.get() is None
    assert "_call_impl" not in vars(model)
    assert dict(model._forward_hooks) == hooks


@pytest.mark.parametrize("mode", ["pos_drm_presence", "decoder_compic2"])
@torch.inference_mode()
def test_suffix_failed_writer(mode, monkeypatch):
    model = _suffix_teacher(mode)
    mid = model.mid_corr_block
    x = torch.randn(1, 6, 3, 64, 64)
    pm = torch.ones(1, 1, 64, 64)
    kw = dict(update_objbank_state=True, return_occ_diag=True)
    with g.install_g71c_g1_streaming(model, objbank_suffix=True):

        def fail(*args):
            assert g._SUFFIX_WRITER_ACTIVE.get() is not None
            assert mid._pre_occ_last is not None
            raise RuntimeError("writer failed")

        monkeypatch.setattr(g.models, "_update_objbank_output", fail)
        for previous in (torch.zeros(1), None):
            mid._pre_occ_last = previous
            with pytest.raises(RuntimeError, match="writer failed"):
                model(x, pm, query_only_last_n=4, **kw)
            assert mid._pre_occ_last is previous
            assert g._SUFFIX_CALL.get() is g._SUFFIX_WRITER_ACTIVE.get() is None
            assert not g._VISIBILITY_STACK.get()
    assert mid._pre_occ_last is None


@torch.inference_mode()
def test_suffix_eligibility_blockers(monkeypatch):
    model = _suffix_teacher("decoder_compic2")
    kw = dict(t_frames=6, n_query=4, update_objbank_state=True, objbank_update_last_n=4)
    assert g._suffix_eligible(model, **kw)
    for change in (dict(n_query=None), dict(n_query=0), dict(n_query=6), dict(k_obj=2),
                   dict(return_aux=True), dict(objbank_update_last_n=1)):
        assert not g._suffix_eligible(model, **dict(kw, **change))
    assert g._suffix_eligible(model, **dict(kw, update_objbank_state=False, objbank_update_last_n=1))
    for mod, name in ((model, "id_bank"), (model, "roi_refiner"), (model, "cutie_drm"),
                      (model, "recycle_conv"), (model.mid_corr_block, "obj_dist_q8"),
                      (model.decoder, "s8_win_fusion"), (model.decoder, "s8_recmem")):
        with monkeypatch.context() as patch:
            patch.setattr(mod, name, torch.nn.Identity(), raising=False)
            assert not g._suffix_eligible(model, **kw)
    assert not g._suffix_eligible(model.train(), **kw)


@torch.inference_mode()
def test_suffix_fallback_and_cleanup(monkeypatch):
    model = _suffix_teacher("decoder_compic2")
    x = torch.randn(2, 6, 3, 64, 64)
    pm = torch.ones(2, 1, 64, 64)
    kw = dict(query_only_last_n=4, update_objbank_state=True)
    ic = model.decoder.iter_corr
    with g.install_g71c_g1_streaming(model, objbank_suffix=True):
        ic.ic2_causal_proto = False
        assert model(x, pm, **kw)["objbank_aux"]["dec"]["writer_tok"].size(1) == 6
        ic.ic2_causal_proto = True
        mismatch = model(x, pm, objbank_update_last_n=2, **kw)
        assert mismatch["objbank_aux"]["dec"]["writer_tok"].size(1) == 6
        assert (mismatch["objbank_next_state"].global_frame_step == 2).all()
        read = model(x, pm, query_only_last_n=4, objbank_update_last_n=2)
        assert read["objbank_aux"]["dec"]["writer_tok"].size(1) == 4

        def fail(*args):
            assert g._SUFFIX_WRITER_ACTIVE.get() is not None
            assert g._SUFFIX_CALL.get().f4_t0 is not None
            raise RuntimeError("writer failed")

        monkeypatch.setattr(g.models, "_update_objbank_output", fail)
        with pytest.raises(RuntimeError, match="writer failed"):
            model(x, pm, **kw)
        assert g._SUFFIX_CALL.get() is g._SUFFIX_WRITER_ACTIVE.get() is None
    for mod in (model, ic, model.decoder.objbank_dec):
        assert "forward" not in vars(mod)


@torch.inference_mode()
def test_suffix_without_iter_corr():
    model = _suffix_teacher("decoder_compic2", ic=False)
    x = torch.randn(2, 5, 3, 64, 64)
    pm = torch.ones(2, 1, 64, 64)
    with g.install_g71c_g1_streaming(model):
        ref = model(x, pm, query_only_last_n=4)
    with g.install_g71c_g1_streaming(model, objbank_suffix=True):
        out = model(x, pm, query_only_last_n=4)
        assert out["objbank_aux"]["dec"]["writer_tok"].shape[:2] == (2, 4)
        torch.testing.assert_close(out["mask_logits"], ref["mask_logits"], rtol=0, atol=5e-6)
    assert "forward" not in vars(model.decoder.fuse_s4[-1])


def _suffix_writer():
    for mode in ("pos_drm_presence", "decoder_compic2"):
        kw = _case("cpu", mode, b=2, t=6, d=48 if mode == "decoder_compic2" else 128)
        if mode == "decoder_compic2":
            kw["dec_out"], kw["mid_out"] = kw["mid_out"], None
        for n in (1, 4):
            bound = g._WRITER_SIGNATURE.bind(**kw, objbank_update_last_n=n)
            bound.apply_defaults()
            full = bound.arguments
            kernels = []
            ref = g._write(full, kernels)
            short = full.copy()
            for key in ("mask_logits", "occ_logits", "pred_iou"):
                short[key] = full[key][:, -n:].contiguous()
            if mode == "decoder_compic2":
                short["dec_out"] = dict(full["dec_out"])
                for key in ("writer_tok", "s_pos_map", "admit_prob"):
                    short["dec_out"][key] = full["dec_out"][key][:, -n:]
            token = g._SUFFIX_WRITER_ACTIVE.set(short["mask_logits"])
            try:
                suffix_kernels = []
                _equal(ref, g._write(short, suffix_kernels))
                assert len(suffix_kernels) == len(kernels)
            finally:
                g._SUFFIX_WRITER_ACTIVE.reset(token)
            for invalid in (n, n + 1):
                with pytest.raises(ValueError, match="exclude prompt"):
                    g._write(dict(short, objbank_update_last_n=invalid), [])


def test_suffix_writer_interpreter():
    subprocess.run([sys.executable, "-c",
                    "import runpy, sys, torch; torch.set_num_threads(2); "
                    "runpy.run_path(sys.argv[1])['_suffix_writer']()", __file__],
                   env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), check=True)
