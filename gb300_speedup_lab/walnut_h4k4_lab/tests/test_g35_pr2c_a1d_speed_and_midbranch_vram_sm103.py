"""G35 CPU contracts, executable Triton bodies, and optional CUDA parity."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch._functorch import config
from torch.utils._python_dispatch import TorchDispatchMode

from gb300_speedup_lab.walnut_h4k4_lab import (
    g35_pr2c_a1d_speed_and_midbranch_vram_sm103 as g,
)

ob = g.bank
pr2c = pytest.mark.skipif(not g.g32._PR2C, reason="requires PR-2C or PR-2D")
pr2d = pytest.mark.skipif(not g._PR2D, reason="requires PR-2D")
devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def clean():
    torch.manual_seed(35)
    try:
        yield
    finally:
        g.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
        g.g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()


class NoReadback(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func not in (
            torch.ops.aten._local_scalar_dense.default,
            torch.ops.aten.nonzero.default,
            torch.ops.aten.masked_select.default,
        )
        return func(*args, **(kwargs or {}))


def queue_inputs(device="cpu", d=8, m=4, p=3):
    b = 6

    def zeros(*dims, dtype=torch.float32):
        return torch.zeros(b, *dims, device=device, dtype=dtype)

    db, q = zeros(m, d), zeros(p, d)
    live, pending = zeros(m, dtype=torch.bool), zeros(p, dtype=torch.bool)
    age, wait = zeros(m, dtype=torch.int32), zeros(p, dtype=torch.int32)
    strength, count = zeros(m), wait.clone()
    loc = zeros(p, 2)
    pos, neg, anchors = zeros(d), zeros(d), zeros(3, d)
    valid = zeros(3, dtype=torch.bool)
    valid[:, 2] = True
    anchors[:, 2, 0] = 1
    anchors[:, 0, 1] = 1  # invalid and would otherwise prevent a legitimate update
    pos[:, 1] = neg[:, 1] = 1
    cancel = zeros(dtype=torch.bool)
    mine = ~cancel
    # Rows 0,1 cross the cap only after normalization. Neither may fall through.
    for i, mutual in enumerate((0.80155, 0.87)):
        x = 0.795
        y = (1 - x * x) ** 0.5
        z = (mutual - x * x) / y
        buf = db if i else q
        buf[i, 0, 0], buf[i, 0, 1] = x, y
        neg[i, 0], neg[i, 1], neg[i, 2] = x, z, (y * y - z * z) ** 0.5
    pending[0, 0], count[0, 0] = True, 1
    live[1, 0], strength[1, 0] = True, 1.0
    # Promotion into first tied weakest slot, then a tied confirmed match.
    live[2:4] = True
    db[2, :, 3] = db[3, :, 1] = 1
    strength[2:4] = 0.5
    pending[2] = True
    q[2, :, 1] = 1
    count[2] = 1
    # Expire one live and one provisional row, cancel another of each.
    live[4, :2] = pending[4, :2] = True
    db[4, 0, 2] = q[4, 0, 2] = 1
    db[4, 1, 1] = q[4, 1, 1] = 1
    strength[4, 0], strength[4, 1] = 0.15, 1.0
    wait[4, 0], count[4, :2] = 12, 1
    cancel[4], mine[4] = True, False
    # Replace the oldest at equal age, outside the spatial radius.
    pending[5] = True
    loc[5] = 1.0
    q[5, :, 1] = 1
    wait[5, -2:] = 3
    return (
        db,
        live,
        strength,
        age,
        q,
        pending,
        count,
        wait,
        loc,
        pos,
        cancel,
        neg,
        zeros(2),
        mine,
        anchors,
        valid,
        0.72,
        0.96,
        12,
        2,
        0.8,
    )


def reference(args):
    s = SimpleNamespace(**dict(zip(g._FIELDS, args[:9])))
    pos, cancel, neg, center, mine, anchors, valid, threshold, decay, ttl, minimum, cap = args[9:]
    g._original_step(s, pos, cancel, threshold, decay, ttl, neg, center, mine, minimum, anchors, valid, cap)
    return tuple(getattr(s, k) for k in g._FIELDS)


def check_queue(args, launch):
    expected = reference(args)
    before = [x.clone() for x in args[:16]]
    actual = launch(args)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(list(args[:16]), before, atol=0, rtol=0)
    db, live, strength, age, _q, pending, count, wait, _loc = actual
    assert not live[0].any() and count[0, 0] == 1
    assert not pending[1].any() and age[1, 0] == 1
    assert db[2, 0, 1] == 1 and not pending[2, 0] and pending[2, 1]
    assert strength[3, 0] > strength[3, 1]
    assert not live[4].any() and not pending[4].any()
    assert wait[5, -2] == 0 and wait[5, -1] == 4


@pr2c
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("d,m,p", [(8, 4, 3), (127, 7, 5), (128, 8, 6), (129, 9, 10)])
def test_queue(device, d, m, p):
    args = queue_inputs(device, d, m, p)

    def launch(args):
        with NoReadback(), torch.autocast(device, dtype=torch.bfloat16):
            return g._queue(*args)

    check_queue(args, launch)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("n,d", [(1, 1), (7, 19), (65, 128), (130, 129)])
def test_pool_gradients(device, n, d):
    x = torch.randint(-2, 3, (4, d, n), device=device).float().transpose(1, 2).requires_grad_()
    w = torch.randn(4, n, device=device, requires_grad=True)
    weights = w.softmax(-1)
    with torch.autocast(device, dtype=torch.bfloat16):
        avg, peak, pool, ties = g._pool(x, weights)
    expected = x.mean(1), x.amax(1), torch.bmm(weights[:, None], x).squeeze(1)
    actual = avg, peak, pool
    assert avg.dtype == peak.dtype == pool.dtype == torch.float32
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(ties, (x == peak[:, None]).sum(1, dtype=torch.int32))
    grads = tuple(torch.randn_like(t) for t in actual)
    ref = torch.autograd.grad(expected, (x, w), grads, retain_graph=True)
    got = torch.autograd.grad(actual, (x, w), grads)
    torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("device", devices)
def test_masked_presence(device):
    z = torch.tensor([[float("nan"), -20.0, 11.0], [float("inf"), 0.3, -7.0]], device=device, requires_grad=True)
    y = z > 0
    valid = z.isfinite()
    w = torch.tensor([0.25, 2.0], device=device, dtype=torch.float64)[:, None].expand_as(z)
    with torch.autocast(device, dtype=torch.bfloat16):
        num, den, slope = g._presence_loss(z, y, valid, w)
    assert num.dtype == den.dtype == torch.float64 and not slope.requires_grad
    expected = (
        F.binary_cross_entropy_with_logits(torch.where(valid, z, 0.0), y.float(), reduction="none") * w * valid
    ).sum()
    torch.testing.assert_close(num, expected, atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(den, (w * valid).sum())
    torch.testing.assert_close(torch.autograd.grad(num / den, z), torch.autograd.grad(expected / den, z))


@pytest.mark.parametrize("device", devices)
def test_custom_ops(device):
    x = torch.randn(3, 8, 7, device=device).transpose(1, 2).requires_grad_()
    w = torch.randn(3, 7, device=device, requires_grad=True)
    a, p, y, t = g._pool(x.detach(), w.detach())
    cases = [
        (g._pool, (x, w)),
        (g._pool_grad, (x.detach(), w.detach(), p, t, a, p.clone(), y)),
        (g._presence_loss, (w, w > 0, w < 1, w.detach().double())),
    ]
    if g.g32._PR2C:
        cases.append((g._queue, queue_inputs(device)))
    for op, args in cases:
        for key in ("AutocastCPU", "AutocastCUDA", "Meta"):
            assert torch._C._dispatch_has_kernel_for_dispatch_key(op._qualname, key)
        result = torch.library.opcheck(op, args)
        assert set(result.values()) == {"SUCCESS"}


def test_triton_interpreter():
    if g.triton is None:
        pytest.skip("requires Triton")
    if os.environ.get("TRITON_INTERPRET") != "1":
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",
                "-q",
                f"{__file__}::test_triton_interpreter",
            ],
            check=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return
    if g.g32._PR2C:
        for shape in ((8, 4, 3), (128, 8, 6)):
            check_queue(queue_inputs("cpu", *shape), g._launch_queue)
    for n, d in ((7, 19), (129, 128)):
        x = torch.randint(-2, 3, (2, n, d)).float()
        w = torch.randn(2, n).softmax(-1)
        actual = g._launch_pool(x, w)
        torch.testing.assert_close(actual, g._pool(x, w))
        a, p, v, t = actual
        args = x, w, p, t, a, v, p
        torch.testing.assert_close(g._launch_grad(*args), g._pool_grad(*args))
    z = torch.randn(3, 7)
    z[0, 0] = torch.nan
    args = z, z > 0, z.isfinite(), torch.rand_like(z, dtype=torch.double)
    torch.testing.assert_close(g._launch_loss(*args), g._presence_loss(*args), atol=2e-6, rtol=2e-6)


def test_install_and_restore():
    if not g.g32._PR2C:
        assert not g.install_g35_pr2c_full_stack()["installed"]
        assert not g.g32.g32_status()["installed"]
        return
    from second_opt.vos.models import SimpleFPNSkipDecoderV2 as dec

    before = ob.RevisedTBank1MidBranch.forward, dec.forward
    g.g32.install_g32_pr2b_full_stack()
    parent = g.g32.g32_status()
    parent_forward = dec.forward
    status = g.install_g35_pr2c_full_stack()
    assert dec.forward is parent_forward
    assert status["active"] and g.g32.g32_status()["active"] and g.g32.base.g31_pr2b_status()["active"]
    assert g.install_g35_pr2c_full_stack() == status
    assert g.g32._negative_step_pr2c is g._step
    assert g.g32._update_object_bank_post_chunk is (g._update_object_bank_post_chunk if g._PR2D else g._original_writer)
    assert not g.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()["active"]
    assert g.g32._update_object_bank_post_chunk is g._original_writer
    assert g.g32.g32_status() == parent and ob.RevisedTBank1MidBranch.forward is g.g32._mid
    g.g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
    assert (ob.RevisedTBank1MidBranch.forward, dec.forward) == before


@pr2c
def test_provider_drift():
    original = ob.DecoupledPresenceHead.forward
    g.install_g35_pr2c_full_stack()
    other = lambda self: None
    try:
        ob.DecoupledPresenceHead.forward = other
        assert not g.g35_status()["active"]
        with pytest.raises(RuntimeError):
            g.install_g35_pr2c_full_stack()
        g.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
        assert ob.DecoupledPresenceHead.forward is other
        assert not g.g32.g32_status()["installed"]
    finally:
        ob.DecoupledPresenceHead.forward = original


@pr2c
@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("mode", ["a1b", "a1d", "a2"])
def test_carry(mode, device):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import _case

    kw = _case(mode, device=device, n=3)
    expected = []
    for _ in range(3):
        kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
        expected.append(kw["incoming_state"])
    g.install_g35_pr2c_full_stack()
    kw["incoming_state"] = None
    for want in expected:
        with NoReadback(), torch.autocast(device, dtype=torch.bfloat16):
            got = ob.update_object_bank_post_chunk(**kw)
        assert got.mode == want.mode
        for field, value in vars(want).items():
            if field != "mode":
                torch.testing.assert_close(getattr(got, field), value)
        kw["incoming_state"] = got


@pr2d
@pytest.mark.parametrize("mode", ["a1c", "a1d"])
@pytest.mark.parametrize("n", [0, 1])
def test_pr2d_purge_before_suffix(mode, n):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import _case, same_state

    kw = _case(mode, n=0)
    kw.update(drm_slots=4, prov_neg_slots=4)
    mid = kw["mid_out"]
    eye = torch.eye(8)
    mid["live_part_protos"] = eye[1:3].expand(4, 2, 8)
    mid["live_part_valid"] = torch.tensor([[True, False]] * 4)
    incoming = ob.update_object_bank_post_chunk(**kw)
    kw.update(incoming_state=incoming, objbank_update_last_n=n)
    mid["live_part_valid"][0, 1] = True
    # Part two recovers only in row zero. Row one has an invalid descriptor
    # in the same slot and must keep the corresponding unrelated negative.
    incoming.immutable_part_protos[1, 1] = eye[2]
    mid["writer_tok"][:] = eye[4]
    kw["mask_logits"].fill_(-12.0)

    def populate(row, slots):
        for prefix in ("drm", "prov_neg"):
            getattr(incoming, prefix + "_protos")[row, slots] = eye[slots]
            getattr(incoming, prefix + "_valid")[row, slots] = True
            getattr(incoming, prefix + "_age")[row, slots] = 5
        incoming.drm_strength[row, slots] = 0.75
        incoming.prov_neg_count[row, slots] = 1
        incoming.prov_neg_centroid[row, slots] = 0.5

    populate(0, 3)
    populate(1, 2)
    # Compare with a clean carry. Both legacy collisions (prompt and part
    # one) and the newly recovered part must disappear before slot selection.
    expected = ob.update_object_bank_post_chunk(**kw)
    populate(0, slice(0, 3))
    g.install_g35_pr2c_full_stack()
    with NoReadback(), torch.autocast("cpu", dtype=torch.bfloat16):
        got = ob.update_object_bank_post_chunk(**kw)
    same_state(got, expected)
    assert incoming.drm_valid[0].all() and incoming.prov_neg_valid[0].all()
    assert not incoming.part_valid[0, 1] and got.part_valid[0, 1]
    assert got.drm_valid[1, 2] and got.prov_neg_valid[1, 2]


@pr2d
@pytest.mark.parametrize("mode", ["a1a", "a1b", "a1d", "a2"])
def test_pr2d_raw_mask_eligibility(mode):
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import _case, same_state

    kw = _case(mode, n=2)
    if mode == "a1a":
        # Make a mistaken EMA update visible even when the prompt is already seeded.
        kw["mid_out"]["z_enc"][0, -2, :, 0, 1] = 0.5
    mask = kw["mask_logits"]
    mask[:, :-2] = torch.nan  # Ignored history.
    mask[0, -2, 0, 0, 0] = torch.inf
    mask[0, -1, 1, 0, 1] = torch.nan
    mask[1, -2:, 0, 0, 1] = -torch.inf
    expected = ob.update_object_bank_post_chunk(**kw)
    g.install_g35_pr2c_full_stack()
    with NoReadback(), torch.autocast("cpu", dtype=torch.bfloat16):
        got = ob.update_object_bank_post_chunk(**kw)
    same_state(got, expected)
    assert (got.global_frame_step == 2).all()


def _attention(topk):
    return g.attention_3d.FlashAttention3D(
        16, head_dim=8, use_3d_rope=False, backend="pytorch", is_causal=True,
        asym_kv_pool=True, asym_kv_min_hw=1, asym_kv_topk_k=topk, use_v_rmsnorm=True,
    ).eval()


@pr2d
def test_pr2d_g29_external_geometry():
    from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as g29

    producer, consumer = _attention(1), _attention(2)
    x = torch.randn(1, 4, 2, 2, 16, requires_grad=True)
    _, kv = producer(x, salience_map=x[..., 0], return_kv=True)
    assert kv[0].size(1) == 10
    expected = consumer(x, external_kv=kv)
    g.g32.install_g32_pr2b_full_stack()
    guard = g29._require_causal_mask
    g.install_g35_pr2c_full_stack()
    got = consumer(x, external_kv=kv)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)
    grad, = torch.autograd.grad(got[:, :2].square().sum(), x)
    assert grad[:, :2].abs().sum() > 0 and not grad[:, 2:].any()
    with pytest.raises(ValueError, match="explicit causal attn_mask"):
        consumer(x, external_kv=(kv[0].clone(), kv[1]))
    with pytest.raises(ValueError, match="grid or prefix"):
        consumer(x.reshape(1, 4, 1, 4, 16), external_kv=kv)
    g.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
    assert g29._require_causal_mask is guard and g.g32.g32_status()["active"]


@pr2d
@pytest.mark.parametrize("topk", [0, 1, 3])
def test_pr2d_g28a_packed_keyword(topk):
    from gb300_speedup_lab.walnut_h4k4_lab import g28_flagship_v3_compat_fast_teacher_sm103 as g28

    attn = _attention(topk)
    x = torch.randn(1, 4, 2, 2, 16)
    kwargs = dict(salience_map=x[..., 0], return_kv=True)
    expected = attn(x, **kwargs)
    original = g28._G28Bound.__call__
    with g28.install_g28a_flagship_v3_compat(attn):
        assert isinstance(attn._forward_from_qkv, g28._G28Bound)
        g.g32.install_g32_pr2b_full_stack(attn)
        parent = g28._G28Bound.__call__
        assert g.install_g35_pr2c_full_stack(attn)["active"]
        got, (key, value) = attn(x, **kwargs)
        torch.testing.assert_close((got, (key, value)), expected)
        if topk:
            assert key._topk_geometry == ((4, 2, 2), 0, 2, topk)
            assert value.v0_layout == "packed_topk"
            torch.testing.assert_close(attn(x, external_kv=(key, value)), got)
        g.uninstall_g35_pr2c_a1d_speed_and_midbranch_vram()
        assert g28._G28Bound.__call__ is parent and g.g32.g32_status()["active"]
        g.g32.uninstall_g32_pr2b_tbank1_amp_vram_and_stack()
    assert g28._G28Bound.__call__ is original


@pr2c
@pytest.mark.parametrize("mode", ["pos_bank", "pos_drm_presence"])
def test_decoder_checkpoint(mode):
    from second_opt.vos import models

    decoder = models.SimpleFPNSkipDecoderV2(
        32,
        n_taps=2,
        dec_dim=64,
        c2=16,
        c4=32,
        use_s8_anchor_corr=False,
        use_sobel_boundary=False,
        use_s2_convex_up=False,
        use_s8_aux=False,
        occ_stats_dim=0,
        objbank_mode=mode,
        objbank_dim=16,
    )
    taps = [torch.randn(1, 3, 2, 2, 32, requires_grad=True) for _ in range(2)]
    s2 = torch.randn(3, 16, 16, 16, requires_grad=True)
    s4 = torch.randn(3, 32, 8, 8, requires_grad=True)
    prompt = torch.ones(1, 1, 32, 32)
    params = (*taps, s2, s4, *decoder.parameters())

    def run(fn=decoder):
        saved = []

        def save(x):
            saved.append(x.numel() * x.element_size())
            return x

        with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
            out = fn(taps, s2, s4, (32, 32), prompt_mask=prompt, return_aux=True)
        # Exercise all returned heads, including branches whose gradients AOT
        # otherwise materializes as zeros while eager returns None.
        loss = sum(
            v.square().mean() for v in torch.utils._pytree.tree_leaves(out) if torch.is_tensor(v) and v.requires_grad
        )
        return (loss, torch.autograd.grad(loss, params, allow_unused=True)), sum(saved)

    g.g32.install_g32_pr2b_full_stack()
    ref, before = run()
    g.install_g35_pr2c_full_stack(checkpoint_decoder=True)
    got, after = run()
    torch.testing.assert_close(got, ref)
    assert after < before
    compiled, _ = run(torch.compile(decoder, backend="aot_eager", fullgraph=True))
    torch.testing.assert_close(compiled, ref, rtol=1e-4, atol=1e-6)


@pr2c
@pytest.mark.parametrize("k", [1, 2])
def test_mid_presence_graph(k):
    mid = ob.RevisedTBank1MidBranch(8, d_bank=8, num_parts=2)
    head = ob.DecoupledPresenceHead(8, hidden_dim=8)
    x = torch.randn(k, 3, 2, 5, 8, requires_grad=True)
    pm = torch.rand(k, 1, 4, 10)
    occ = torch.randn(k, 3, 1)
    mask = torch.randn(1, 3, k, 4, 10)
    state = ob.make_empty_object_bank_state(k, d_bank=8, num_parts=2)
    state.drm_protos[:, 0, 0] = 1.0
    state.drm_valid[:, 0] = True
    state.drm_strength[:, 0] = 0.9
    with torch.no_grad():
        mid.w_out.weight.normal_(std=0.03)
        head.pres_occ_out.weight.normal_(std=0.03)
    params = (x, *mid.parameters(), *head.parameters())

    def step(x):
        features = mid(x, pm, bank_state=state)
        pres = head(
            taps=[x[:1]],
            f4=x,
            f8=x,
            prompt_mask=pm,
            logits_full=mask,
            occ_logits=occ,
            B=1,
            K=k,
            T=3,
            out_hw=(4, 10),
            objbank_mid_out=features,
        )
        loss, metrics = ob.compute_objbank_writer_aux_loss(
            {"mid": features, "dec": pres},
            mask_logits=mask,
            target_masks=mask > 0,
            valid_frame_mask=torch.tensor([[True, False, True]]),
            sample_weights=torch.tensor([2.0]),
        )
        return loss + features["delta_x_bk"].square().mean() + pres["occ_logits"].square().mean(), metrics

    def run(fn):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, metrics = fn(x)
        return loss, metrics, torch.autograd.grad(loss, params, allow_unused=True)

    g.g32.install_g32_pr2b_full_stack()
    expected = run(step)
    g.install_g35_pr2c_full_stack()
    actual = run(step)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    with config.patch(backward_pass_autocast="off"):
        compiled = run(torch.compile(step, backend="aot_eager", fullgraph=True))
    torch.testing.assert_close(compiled, actual, atol=2e-5, rtol=2e-4)


@pr2c
def test_shared_topk():
    class Count(TorchDispatchMode):
        hits = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.topk.default:
                self.hits += 1
            return func(*args, **(kwargs or {}))

    g.install_g35_pr2c_full_stack()
    mid = ob.RevisedTBank1MidBranch(8, d_bank=8)
    head = ob.DecoupledPresenceHead(8, hidden_dim=8)
    x = torch.randn(1, 2, 3, 4, 8)
    with Count() as counter, torch.no_grad():
        out = mid(x, torch.ones(1, 1, 6, 8))
        head(
            taps=[x],
            f4=x,
            f8=x,
            prompt_mask=None,
            logits_full=x,
            occ_logits=torch.zeros(1, 2, 1),
            B=1,
            K=1,
            T=2,
            out_hw=(6, 8),
            objbank_mid_out=out,
        )
    assert counter.hits == 3


def test_source_identity(monkeypatch):
    if not g.g32._PR2C:
        with pytest.raises((RuntimeError, ImportError)):
            g._verify_source()
        return
    before = sys.path.copy()
    h = g._load_harness(g._HARNESS)
    assert sys.path == before and h.BANK == Path(ob.__file__)
    assert h.ARMS[1:] == g._ARMS
    monkeypatch.setattr(ob, "__file__", str(g._SRC / "other.py"))
    with pytest.raises(RuntimeError, match="exact PR-2D" if g._PR2D else "exact PR-2C"):
        g._verify_source()


@pytest.mark.parametrize("key", g._PROVENANCE)
def test_pair_provenance(key):
    row = {
        "seed": 1414,
        "mode": "pos_bank",
        "chunk_carry_len": 3,
        "parameters": 400,
        "graft_tensors": 27,
        "median_ms_per_step": 1200.0,
        "peak_alloc_GiB": 166.0,
    }
    assert g._compare(g._ARMS[0], row, dict(row, peak_alloc_GiB=151.0))["saved_GiB"] == 15
    partial = row.copy()
    del partial[key]
    with pytest.raises(RuntimeError, match=key):
        g._compare(g._ARMS[0], partial, partial)
    with pytest.raises(RuntimeError, match=key):
        g._compare(g._ARMS[0], row, dict(row, **{key: None}))


def test_audit():
    rows = g.audit_sm103a()
    assert len(rows) == 8 and {r["aligned"] for r in rows} == {True, False}
    for row in rows:
        assert row["stack"] == row["spill_loads"] == row["spill_stores"] == 0
        assert set(row["registers_by_mode"]) == {"O3", "RUL2", "RA2"}


@pr2c
def test_bench_matrix(monkeypatch):
    import json

    seen = []

    class Process:
        def __init__(self, cmd, **kwargs):
            arm = cmd[cmd.index("--worker") + 1]
            variant = cmd[cmd.index("--variant") + 1]
            assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
            seen.append((arm, variant))
            result = {
                "seed": 1414,
                "mode": arm.split("_", 1)[1],
                "chunk_carry_len": 3,
                "parameters": 400,
                "graft_tensors": 27,
                "median_ms_per_step": 1200.0,
                "peak_alloc_GiB": 166.0,
            }
            self.stdout = ["G35_RESULT " + json.dumps(result)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self):
            return 0

    g._verify_source()
    monkeypatch.setattr(g.subprocess, "Popen", Process)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GB300")
    monkeypatch.setattr(g, "audit_sm103a", list)
    fields = {key: None for key in g._PYTEST_FIELDS}
    report = g._bench(SimpleNamespace(warmup=4, iters=3, harness=g._HARNESS, **fields))
    assert {"pytest_cpu_pr2d", "pytest_cpu_pr2d_ufv3", "pytest_gpu1_pr2d"} <= fields.keys()
    assert fields.items() <= report.items()
    assert report["wave"] == "G35-PR2D-A1d-Speed-VRAM" and report["version"] == "v2"
    assert report["source_commit"] == ("6ae40c5" if g._PR2D else "716ce78")
    assert report["files_sha256"]["attention_3d"] == g._sha(g.attention_3d.__file__)
    assert list(report["arms"]) == list(g._ARMS)
    assert seen == [(arm, v) for arm in g._ARMS for v in ("g32", "g35")]


@pr2c
def test_fullgraph_suffix_and_replay():
    from gb300_speedup_lab.walnut_h4k4_lab.tests.test_g31_pr2b_tbank1_sm103 import _case

    g.install_g35_pr2c_full_stack()
    kw = _case("a1d", n=2)
    kw["incoming_state"] = ob.update_object_bank_post_chunk(**kw)
    expected = ob.update_object_bank_post_chunk(**kw)
    # Replay detection is deliberately eager in G32. Compile its tensor body.
    compiled = torch.compile(g.g32._update_object_bank_post_chunk, backend="eager", fullgraph=True)
    got = compiled(replay=False, **kw)
    for field in g._FIELDS:
        torch.testing.assert_close(getattr(got, field), getattr(expected, field))
    with torch.no_grad():
        replay = compiled(replay=True, **kw)
    assert replay is not kw["incoming_state"]
    torch.testing.assert_close(replay.global_frame_step, kw["incoming_state"].global_frame_step)
