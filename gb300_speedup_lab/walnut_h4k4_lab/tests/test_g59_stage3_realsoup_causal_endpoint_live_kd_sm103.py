"""CPU contracts for G59 v4, including an actual Soup7 / 128M T=16 pass."""
from __future__ import annotations

from datetime import timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_CACHE = Path(__file__).resolve().parents[4] / "cache"
# The lab package itself imports second_opt. Scope the test fallback to that import.
with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(_CACHE / "walnut_pr2h_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g59_stage3_realsoup_causal_endpoint_live_kd_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def upstream():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        g.g57.verify_walnut_upstream_hashes("444dc2b", allow_live_repo=True)
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(59)
        yield


def tiny(causal=True):
    from second_opt.vos.models import CorrHyena4DV3, VOSModelConfig
    return CorrHyena4DV3(VOSModelConfig(
        family="corr_4d_v3", img_size=64, t_len=16, d_model=64, n_layers=4,
        layer_pattern=tuple("AAAA"), d_ff=128, head_dim=32, dec_dim=64,
        stem_c2=16, stem_c4=32, corr_feat_dim=32, corr_mid_dim=32, corr_radius=1,
        corr_mid_requery=True, causal_temporal=causal, hyena_backend="pytorch",
        use_iter_corr_2pass=True, ic2_causal_proto=causal, mfbank_causal_best=True))


class ProbeTeacher(nn.Module):
    """A single-prompt teacher whose every row depends on its whole input."""

    def __init__(self):
        super().__init__()
        self.anchor_tok = nn.Identity()
        self.scale = nn.Parameter(torch.tensor(3.))
        self.config = SimpleNamespace(objbank_mode="none", causal_temporal=False)
        self.calls = []
        self.objects = []

    def forward(self, x, prompt, *, valid_objects, return_aux):
        assert not self.training and not torch.is_grad_enabled()
        assert prompt.size(1) == 1 and not return_aux
        self.objects.append(valid_objects)
        self.calls.append((x.detach(), prompt.detach()))
        mask = self.scale * (2 * prompt[:, None] - 1) + x[:, :, :1] + x.mean(1, keepdim=True)[:, :, :1]
        return dict(mask_logits=mask, occ_logits=mask.amax((-2, -1)))


def _metadata():
    return dict(model_config={}, model_preset="probe", rgb_norm="minus1_1", router_rev="g5_bitexact_v2")


def test_frozen_loader_ema_then_fallbacks(monkeypatch, tmp_path):
    from second_opt.vos import models, self_kd

    seen = []
    validate = self_kd.validate_cleanroom_teacher_source

    def check(path, obj=None):
        seen.append(obj is not None)
        validate(path, obj)

    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(366):
                self.register_parameter(f"p{i}", nn.Parameter(torch.zeros(1)))

        def load_state_dict(self, sd, *, strict):
            assert strict is True
            return super().load_state_dict(sd, strict=strict)

    monkeypatch.setattr(self_kd, "validate_cleanroom_teacher_source", check)
    monkeypatch.setattr(models, "build_vos_model", lambda *args, **kwargs: Probe())
    path = tmp_path / "soup.pt"
    keys = ("ema_state_dict", "model_state_dict", "model", "state_dict")
    ck = _metadata()
    prefixes = ("_orig_mod.module._orig_mod.", "module.", "_orig_mod.", "")
    for i, (name, prefix) in enumerate(zip(keys, prefixes, strict=True)):
        ck[name] = dict.fromkeys((prefix + k for k in Probe().state_dict()), torch.tensor([float(i + 1)]))
    for i, name in enumerate(keys):
        torch.save(ck, path)
        teacher = g.load_frozen_soup_teacher(path)
        assert seen[-2:] == [False, True]
        assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
        assert len(teacher.state_dict()) == 366 and all(p.item() == i + 1 for p in teacher.parameters())
        del ck[name]


def test_checkpoint_required_without_a_teacher():
    with pytest.raises(TypeError, match="checkpoint"):
        g.load_frozen_soup_teacher()
    with pytest.raises(ValueError, match="checkpoint"):
        g.build_realsoup_stage3_bridge()


@pytest.mark.parametrize("change,error", [
    (dict(rgb_norm="imagenet"), "rgb_norm"),
    (dict(rgb_norm=None), "rgb_norm"),
    (dict(router_rev="g4"), "router_rev"),
    (dict(router_rev=None), "router_rev"),
    (dict(soup_meta={"sources": ["/donors/train_v2/step.pt"]}), "Cleanroom"),
    (dict(meta={"source": "sam2.pt"}), "Cleanroom"),
])
def test_i01_provenance_and_metadata_rejected(tmp_path, change, error):
    path = tmp_path / "teacher.pt"
    torch.save({**_metadata(), **change}, path)
    with pytest.raises(ValueError, match=error):
        g.load_frozen_soup_teacher(path)


def test_i01_path_checked_before_open_and_after_symlink_resolution(tmp_path):
    forbidden = tmp_path / "train_v2.pt"
    with pytest.raises(ValueError, match="Cleanroom"):
        g.load_frozen_soup_teacher(forbidden)
    link = tmp_path / "soup.pt"
    link.symlink_to(forbidden)
    with pytest.raises(ValueError, match="Cleanroom"):
        g.load_frozen_soup_teacher(link)


@pytest.mark.parametrize("count", [365, 366, 367])
def test_no_fallback_from_corrupt_ema_or_equal_count_wrong_keys(count, tmp_path, monkeypatch):
    from second_opt.vos import models

    path = tmp_path / "soup.pt"
    wrong = dict.fromkeys((f"bad{i}" for i in range(count)), torch.zeros(1))
    torch.save(dict(_metadata(), ema_state_dict=wrong, model_state_dict={}), path)
    monkeypatch.setattr(models, "build_vos_model", lambda *a, **kw: nn.Linear(1, 1))
    with pytest.raises(ValueError, match="366"):
        g.load_frozen_soup_teacher(path)


def test_procedural_rgb_prompt_and_visible_objects():
    before = torch.random.get_rng_state()
    x, p, y = g.procedural_batch(2, 64, 4, seed=101)
    assert torch.equal(before, torch.random.get_rng_state())
    assert x.shape == (2, 16, 3, 64, 64) and y.shape == (2, 16, 4, 64, 64)
    assert x.dtype == p.dtype == torch.float32 and y.dtype == torch.bool
    assert -1 <= x.min() < 0 < x.max() <= 1 and g.RGB_NORM == "minus1_1"
    assert (y.sum(2) <= 1).all() and torch.equal(p, y[:, 0].float())
    assert p.any((-2, -1)).all() and (y[:, 0] != y[:, 15]).any()
    assert not torch.equal(x[0], x[1])
    assert x.amax(2).gt(0).equal(y.any(2))
    torch.testing.assert_close(g.procedural_batch(2, 64, 4, seed=101), (x, p, y), atol=0, rtol=0)
    assert not torch.equal(x, g.procedural_batch(2, 64, 4, seed=102).frames)


def test_smoke_occlusion_affects_rgb_and_gt_at_both_endpoints():
    for seed in (5900, 5901):
        x, p, gt = g.procedural_batch(1, 64, 2, seed=seed, occlusions=True)
        assert x.amax(2).gt(0).equal(gt.any(2))
        assert p.any((-2, -1)).all() and torch.equal(p, gt[:, 0].float())
        visible = gt[:, 7::8].any((-2, -1))
        assert visible.sum(2).tolist() == [[1, 1]]
        assert visible.sum(1).tolist() == [[1, 1]]


def test_gate_threshold_empty_agreement_temperature_and_sparse_gradients():
    # Visible at both thresholds, low IoU, low visibility, empty agreement.
    pred = torch.tensor([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]])
    truth = torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [0, 0, 0]])
    gt = truth.reshape(1, 1, 4, 1, 3).expand(1, 16, 4, 1, 3)
    tm = (pred.float() * 6 - 3).reshape(1, 1, 4, 1, 3).repeat(1, 2, 1, 1, 1).requires_grad_()
    to = torch.tensor([0., 2., -.01, -3.]).repeat(1, 2, 1).requires_grad_()
    mask = torch.full(gt.shape, .25, requires_grad=True)
    occ = torch.full(gt.shape[:3], .75, requires_grad=True)
    kd = g.endpoint_kd_loss(mask, occ, tm, to, gt)
    torch.testing.assert_close(kd.iou, torch.tensor([.5, 1/3, 1., 1.]).expand(1, 2, 4))
    assert kd.mask_gate.tolist() == [[[True, False, False, False]] * 2]
    assert kd.occ_gate.tolist() == [[[True, False, False, True]] * 2]
    p = (tm.detach()[:, :, 0] / 2).sigmoid()
    q = torch.tensor(.25 / 2).sigmoid()
    kl = 4 * (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).mean()
    bce = F.binary_cross_entropy_with_logits(torch.full((2,), .75), torch.tensor([0., -3.]).sigmoid())
    torch.testing.assert_close(kd.mask_kl, kl.expand(2))
    torch.testing.assert_close(kd.occ_bce, bce.expand(2))
    torch.testing.assert_close(kd.loss, kl + .1 * bce)
    kd.loss.backward()
    assert tm.grad is to.grad is None
    hit = torch.zeros_like(occ, dtype=torch.bool)
    hit[:, (7, 15)] = kd.mask_gate
    assert torch.equal(mask.grad.ne(0).any((-2, -1)), hit)
    hit[:, (7, 15)] = kd.occ_gate
    assert torch.equal(occ.grad.ne(0), hit)


def test_absent_zero_mask_kl_and_gradient_only_empty_agreed_occ_bce():
    mask = torch.randn(1, 16, 4, 20, 50, requires_grad=True)
    occ = torch.zeros(1, 16, 4, requires_grad=True)
    tm = torch.full_like(mask[:, 7::8], -3.)
    tm[:, :, 1, 0, 0] = 1.     # 0.001 is accepted.
    tm[:, :, 2, 0, :2] = 1.    # 0.002 is rejected.
    prob = torch.tensor([.1199, .1, .1, .1201])
    to = prob.logit().expand_as(occ[:, 7::8])
    kd = g.endpoint_kd_loss(mask, occ, tm, to, torch.zeros_like(mask))
    assert not kd.mask_gate.any() and kd.mask_kl.tolist() == [0., 0.]
    assert kd.occ_gate.tolist() == [[[True, True, False, False]] * 2]
    torch.testing.assert_close(kd.occ_bce, torch.full((2,), 2.).log())
    kd.loss.backward()
    assert torch.equal(mask.grad, torch.zeros_like(mask))
    expected = torch.zeros_like(occ)
    expected[:, 7::8, :2] = .1 * (.5 - prob[:2]) / (2 * 2)
    torch.testing.assert_close(occ.grad, expected)


def test_absent_occ_only_suppresses_student_above_teacher():
    mask = torch.zeros(1, 16, 3, 1, 1)
    occ = torch.tensor([-4., -3., -2.]).repeat(1, 16, 1).requires_grad_()
    tm = torch.full_like(mask[:, 7::8], -3.)
    to = torch.full_like(occ[:, 7::8], -3.)
    kd = g.endpoint_kd_loss(mask, occ, tm, to, torch.zeros_like(mask))
    assert kd.occ_gate.tolist() == [[[False, False, True]] * 2]
    kd.loss.backward()
    assert occ.grad[:, :, :2].abs().max().item() == 0.
    assert (occ.grad[:, 7::8, 2] > 0).all()
    expected = .1 * (torch.tensor(-2.).sigmoid() - torch.tensor(-3.).sigmoid()) / 2
    torch.testing.assert_close(occ.grad[:, 7::8, 2], expected.expand(1, 2))


def test_padded_object_excluded_from_empty_and_visible_endpoints():
    gt = torch.zeros(1, 16, 2, 2, 2)
    gt[:, 15] = 1
    tm = gt[:, 7::8] * 6 - 3
    mask = torch.zeros_like(gt, requires_grad=True)
    occ = torch.zeros(1, 16, 2, requires_grad=True)
    kd = g.endpoint_kd_loss(mask, occ, tm, tm.mean((-2, -1)), gt,
                            valid_objects=torch.tensor([[True, False]]))
    assert kd.occ_gate[..., 0].all() and not kd.occ_gate[..., 1].any()
    assert not kd.mask_gate[..., 1].any()
    kd.loss.backward()
    assert occ.grad[:, 7::8, 0].abs().min() > 0
    assert occ.grad[:, :, 1].abs().max().item() == mask.grad[:, :, 1].abs().max().item() == 0.


def test_void_255_and_excluded_frames_cannot_leak_into_kd():
    # Each sample independently excludes a visible match at t=7 and an
    # otherwise agreed absence at t=15. The last combines all exclusions.
    gt = torch.zeros(6, 16, 1, 2, 2)
    gt[:, 7] = 1
    tm = gt[:, 7::8] * 6 - 3
    gt[0, 7] = 255
    gt[0, 15, :, 0, 0] = 255
    gt[5] = 255
    ignore = torch.zeros(6, 16, 2, 2, dtype=torch.bool)
    ignore[[1, 5]] = True
    valid = torch.ones(6, 16, dtype=torch.bool)
    valid[[2, 5]] = False
    supervise = torch.ones_like(valid)
    supervise[3] = False
    unknown = torch.zeros_like(valid)
    unknown[[4, 5]] = True
    mask = torch.full_like(gt, torch.nan, requires_grad=True)
    occ = torch.zeros(gt.shape[:3], requires_grad=True)
    kd = g.endpoint_kd_loss(mask, occ, tm, tm.mean((-2, -1)), gt,
                            ignore_pixel_mask=ignore, valid_frame_mask=valid,
                            supervise_frame_mask=supervise, unknown_void_frames=unknown)
    assert not kd.mask_gate.any() and not kd.occ_gate.any()
    assert kd.loss.item() == 0.
    kd.loss.backward()
    assert mask.grad.abs().max().item() == occ.grad.abs().max().item() == 0.


def test_partial_void_kl_and_gradients_match_only_labeled_pixels():
    gt = torch.tensor([1., 0., 255., 1., torch.nan]).expand(1, 16, 1, 1, 5)
    ignore = torch.zeros_like(gt, dtype=torch.bool)
    ignore[..., 3] = True
    tm = torch.tensor([3., -2., 3., torch.nan, 3.]).expand(1, 2, 1, 1, 5)
    to = torch.ones(1, 2, 1)
    mask = torch.tensor([0., .5, torch.nan, torch.nan, torch.nan]).repeat(1, 16, 1, 1, 1).requires_grad_()
    occ = torch.zeros(1, 16, 1, requires_grad=True)
    kd = g.endpoint_kd_loss(mask, occ, tm, to, gt, ignore_pixel_mask=ignore)
    ref = g.endpoint_kd_loss(mask[..., :2], occ, tm[..., :2], to, gt[..., :2])
    assert kd.mask_gate.all() and (kd.iou == 1).all()
    torch.testing.assert_close(kd.loss, ref.loss)
    grads = torch.autograd.grad(kd.loss, (mask, occ))
    torch.testing.assert_close(grads, torch.autograd.grad(ref.loss, (mask, occ)))
    assert grads[0][..., 2:].abs().max().item() == 0.


def test_sample_weights_normalize_each_endpoint_over_accepted_rows():
    gt = torch.ones(4, 16, 1, 1, 1)
    tm = gt[:, 7::8] * 3
    to = tm.mean((-2, -1))
    to[1, 1] = -3
    mask = torch.randn_like(gt, requires_grad=True)
    occ = torch.randn(gt.shape[:3], requires_grad=True)
    kd = g.endpoint_kd_loss(mask, occ, tm, to, gt, sample_weights=torch.tensor([.25, .75, 0., torch.nan]))
    assert not kd.occ_gate[2:].any() and not kd.mask_gate[2:].any()
    a, b = [g.endpoint_kd_loss(*(v[i:i+1] for v in (mask, occ, tm, to, gt))) for i in range(2)]
    for actual, first, second in zip(kd[:2], a[:2], b[:2], strict=True):
        torch.testing.assert_close(actual[0], .25 * first[0] + .75 * second[0])
        torch.testing.assert_close(actual[1], first[1])
    kd.loss.backward()
    assert mask.grad[2:].abs().max().item() == occ.grad[2:].abs().max().item() == 0.


def test_future_gate_counts_cannot_rescale_either_t7_loss_or_gradient():
    mask = torch.randn(1, 16, 3, 2, 2, requires_grad=True)
    occ = torch.randn(1, 16, 3, requires_grad=True)
    gt = torch.ones_like(mask)
    gt[:, :, 2] = 0
    tm = gt[:, 7::8] * 4 - 2
    to = tm.mean((-2, -1))
    accepted = g.endpoint_kd_loss(mask, occ, tm, to, gt)
    to[:, 1, 1:].neg_()
    rejected = g.endpoint_kd_loss(mask, occ, tm, to, gt)
    assert accepted.mask_gate.sum((0, 2)).tolist() == [2, 2]
    assert accepted.occ_gate.sum((0, 2)).tolist() == [3, 3]
    assert rejected.mask_gate.sum((0, 2)).tolist() == [2, 1]
    assert rejected.occ_gate.sum((0, 2)).tolist() == [3, 1]
    assert accepted.mask_kl[0] == rejected.mask_kl[0] > 0
    assert accepted.occ_bce[0] == rejected.occ_bce[0] > 0
    a = torch.autograd.grad(accepted.loss, (mask, occ))
    b = torch.autograd.grad(rejected.loss, (mask, occ))
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left[:, 7], right[:, 7]) and left[:, 7].count_nonzero() > 0
        assert not torch.equal(left[:, 15], right[:, 15])


def test_all_rejected_and_nonfinite_teacher_produce_zero_grad_not_nan():
    mask = torch.randn(1, 16, 2, 4, 4, requires_grad=True)
    occ = torch.randn(1, 16, 2, requires_grad=True)
    truth = torch.zeros_like(mask)
    truth[:, 7, 0] = 1
    tm, to = -torch.ones_like(mask[:, 7::8]), torch.full_like(occ[:, 7::8], -3.)
    tm[:, 0, 0] = to[:, 0, 0] = 1.
    tm[:, 0, 0, 0, 0] = torch.nan
    tm[:, 0, 1, 0, 0] = -torch.inf
    to[:, 1, 0] = torch.nan
    to[:, 1, 1] = -torch.inf
    kd = g.endpoint_kd_loss(mask, occ, tm, to, truth)
    assert not kd.mask_gate.any() and not kd.occ_gate.any() and kd.loss.item() == 0.
    kd.loss.backward()
    assert mask.grad.count_nonzero() == occ.grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="two aligned"):
        g.endpoint_kd_loss(mask, occ, tm[:, :1], to[:, :1], truth)


def test_exactly_two_prefixes_one_student_all_queries_and_g54_loss():
    from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
    from second_opt.vos.object_bank_v1 import compute_objbank_writer_aux_loss

    x, p, y = g.procedural_batch(2, 64, 2)
    teacher, student = ProbeTeacher(), tiny()
    # Force positive gates with a prompt-consistent, nonempty GT at both endpoints.
    y[:, 7::8] = p[:, None].bool()
    calls = []
    with student.register_forward_hook(lambda *args: calls.append(1)):
        with g.build_realsoup_stage3_bridge(teacher, student, fast=False) as bridge:
            assert isinstance(bridge.q4, VOSMultiObjLossQ4)
            assert list(bridge.trainable) == ["student", "writer_aux"]
            assert not set(teacher.parameters()).intersection(bridge.trainable.parameters())
            out = bridge(x, p, target_masks=y)
            assert calls == [1] and len(teacher.calls) == 2
            assert teacher.objects == [None, None]
            for i, (prefix, prompt) in enumerate(teacher.calls):
                assert torch.equal(prefix, x[:, :8 * (i+1)].repeat_interleave(2, 0))
                assert torch.equal(prompt, p.reshape(4, 1, 64, 64))
                last = 3 * (2 * prompt - 1) + prefix[:, -1, :1] + prefix.mean(1)[:, :1]
                last = last.reshape_as(p)
                torch.testing.assert_close(out.teacher_mask_logits[:, i], last)
                torch.testing.assert_close(out.teacher_occ_logits[:, i], last.amax((-2, -1)))
            assert out.endpoints.mask_gate.all() and out.endpoints.occ_gate.all() and out.kd_loss > 0
            assert not out.teacher_mask_logits.requires_grad and not out.teacher_occ_logits.requires_grad
            assert torch.equal(out.loss, out.hard_loss + .1 * out.writer_aux_loss + out.kd_loss)
            queries = (torch.arange(16) > 0).expand(2, 16)
            expected, _ = compute_objbank_writer_aux_loss(
                {"mid": out.writer_aux}, mask_logits=out.mask_logits, target_masks=y,
                supervise_frame_mask=queries)
            torch.testing.assert_close(out.writer_aux_loss, expected, atol=0, rtol=0)
            dm, do = torch.autograd.grad(out.hard_loss, (out.mask_logits, out.occ_logits), retain_graph=True)
            da, = torch.autograd.grad(out.writer_aux_loss, out.writer_aux["admit_logit"], retain_graph=True)
            for grad in (dm.abs().sum((-2, -1)), do.abs(), da.abs().view(2, 2, 16).transpose(1, 2)):
                assert torch.equal(grad.gt(0), queries[:, :, None].expand(2, 16, 2))
            out.loss.backward()
            assert all(v.grad is None for v in teacher.parameters())
            assert bridge.writer_aux.writer_proj.weight.grad.norm() > 0
            assert bridge._lease._capture is None
    assert not student.mid_corr_block.mid_q_norm._forward_hooks
    with pytest.raises(RuntimeError, match="closed"):
        bridge(x, p, target_masks=y)


def test_bridge_propagates_validity_to_both_prefixes_and_all_three_losses():
    x, p, y = g.procedural_batch(2, 64, 2)
    objects = torch.tensor([[True, False], [True, True]])
    valid = torch.ones(2, 16, dtype=torch.bool)
    valid[:, 2] = False
    supervise = torch.zeros_like(valid)
    supervise[:, [0, 2, 5, 6, 7, 15]] = True
    unknown = torch.zeros_like(valid)
    unknown[:, 15] = True
    ignore = torch.zeros_like(y[:, :, :1])
    ignore[:, 6] = True
    ignore[:, 7, :, 1] = True
    y = y.float()
    y[:, 7::8] = p[:, None]
    y[:, 5] = 255
    y[:, 7, :, 0] = 255
    y[0, :, 1] = 255
    teacher = ProbeTeacher()
    with g.build_realsoup_stage3_bridge(teacher, tiny(), fast=False) as bridge:
        run = torch.compile(bridge, backend="eager", fullgraph=True)
        out = run(x, p, target_masks=y, valid_objects=objects, valid_frame_mask=valid,
                  supervise_frame_mask=supervise, ignore_pixel_mask=ignore,
                  unknown_void_frames=unknown, sample_weights=torch.tensor([1., 0.]))
        assert len(teacher.objects) == 2
        assert all(torch.equal(v, objects.reshape(4, 1)) for v in teacher.objects)
        expected = torch.zeros_like(out.occ_logits, dtype=torch.bool)
        expected[0, 7, 0] = True
        assert torch.equal(out.endpoints.occ_gate, expected[:, 7::8])
        assert torch.equal(out.endpoints.mask_gate, expected[:, 7::8])
        assert out.loss.isfinite()
        dm, do, da = torch.autograd.grad(out.loss, (out.mask_logits, out.occ_logits, out.writer_aux["admit_logit"]))
        for grad in (dm.abs().sum((-2, -1)), do, da.view(2, 2, 16).transpose(1, 2)):
            assert grad.isfinite().all() and torch.equal(grad.ne(0), expected)
        assert dm[:, 7, :, :2].abs().max().item() == 0.


@pytest.mark.parametrize("void_255", [True, False])
def test_partial_void_without_foreground_blocks_q4_and_writer_absence_gradients(void_255):
    x, p, y = g.procedural_batch(size=64, objects=2)
    y[:, 3:6, 0] = False
    unknown = torch.zeros(1, 16, dtype=torch.bool)
    unknown[:, 5] = True
    ignore = None
    if void_255:
        y = y.float()
        y[:, [3, 6], 0, 0, 0] = 255
    else:
        ignore = torch.zeros_like(y[:, :, 0])
        ignore[:, [3, 6], 0, 0] = True

    with g.build_realsoup_stage3_bridge(ProbeTeacher(), tiny(), fast=False) as bridge:
        out = bridge(x, p, target_masks=y, ignore_pixel_mask=ignore, unknown_void_frames=unknown)
        do, = torch.autograd.grad(out.hard_loss, out.occ_logits)
        da, = torch.autograd.grad(out.writer_aux_loss, out.writer_aux["admit_logit"])
        for grad in (do[0, :, 0], da[0]):
            assert grad[3].item() == 0.  # One void pixel, no visible foreground.
            assert grad[4].item() != 0.  # Fully labeled absence.
            assert grad[5].item() == 0.  # Caller-supplied unknown frame.
            assert grad[6].item() != 0.  # Foreground still visible despite the void.


@torch.no_grad()
def test_frame_zero_ignored_and_invalid_prompt_pixels_match_zero_exactly():
    x, p, y = g.procedural_batch(2, 64, 2)
    ignore = torch.zeros_like(y[:, :, 0])
    ignore[0, 0, :8, :8] = True
    p[:, :, :8, :8] = 0.
    with g.build_realsoup_stage3_bridge(ProbeTeacher(), tiny().eval(), fast=False) as bridge:
        ref = bridge(x, p, target_masks=y, ignore_pixel_mask=ignore)
        assert ref.loss.isfinite()
        for value in (1., 255., torch.nan):
            prompt = p.clone()
            prompt[0, :, :8, :8] = value
            if value != 1.:
                prompt[1, :, :8, :8] = value  # Invalid even without an explicit ignore flag.
            out = bridge(x, prompt, target_masks=y, ignore_pixel_mask=ignore)
            assert out.loss.isfinite()
            torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_shape_and_causal_guards():
    x, p, y = g.procedural_batch(size=64)
    with pytest.raises(ValueError, match="causal"):
        g.build_realsoup_stage3_bridge(tiny(False), tiny(False))
    with pytest.raises(ValueError, match="non-causal"):
        g.build_realsoup_stage3_bridge(tiny(), tiny())
    teacher = ProbeTeacher()
    with g.build_realsoup_stage3_bridge(teacher, tiny(), fast=False) as bridge:
        with pytest.raises(ValueError, match="frames"):
            bridge(x[:, :8], p, target_masks=y)
        with pytest.raises(ValueError, match="target_masks"):
            bridge(x, p, target_masks=y[:, 1:])
        assert not teacher.calls


def test_real_soup7_student_causal_proof_and_bitwise_export():
    checkpoint = _CACHE / "soup7_b1_b5_a1b4k_b7a.pt"
    teacher = g.load_frozen_soup_teacher(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["ema_state_dict"]
    assert len(state) == len(teacher.state_dict()) == 366
    assert all(torch.equal(state[k], v) for k, v in teacher.state_dict().items())
    assert not any(m.training for m in teacher.modules())
    assert not any(p.requires_grad for p in teacher.parameters())
    # This seed has a real positive Soup7 match at t=7 on the 64px CPU grid.
    x, prompt, truth = g.procedural_batch(size=64, seed=7)
    changed = x.clone()
    changed[:, 8:].neg_()
    with g.build_realsoup_stage3_bridge(teacher, size=64) as bridge:
        student = bridge.student.eval()
        assert 125_000_000 < sum(p.numel() for p in student.parameters()) < 132_000_000
        assert bridge._lease.guard is not None
        assert not student.config.num_registers and not student.config.delta_num_anchors
        run = torch.compile(bridge, backend="eager", fullgraph=True)
        a = run(x.requires_grad_(), prompt, target_masks=truth)
        assert a.endpoints.mask_gate[:, 0].any() and a.endpoints.mask_kl[0] > 0
        prefix = (a.mask_logits[:, :8].sum() + a.occ_logits[:, :8].sum()
                  + a.writer_aux["admit_logit"][:, :8].sum()
                  + a.endpoints.mask_kl[0] + a.endpoints.occ_bce[0])
        dx, = torch.autograd.grad(prefix, x)
        assert dx[:, :8].abs().amax() > 0 and dx[:, 8:].abs().amax().item() == 0.
        b = run(changed.requires_grad_(), prompt, target_masks=truth)
        for left, right in ((a.mask_logits, b.mask_logits), (a.occ_logits, b.occ_logits),
                            *((a.writer_aux[k], b.writer_aux[k])
                              for k in ("writer_tok", "writer_fg_frame", "admit_logit"))):
            assert (left[:, :8] - right[:, :8]).abs().amax().item() == 0.
        for key in ("teacher_mask_logits", "teacher_occ_logits"):
            left, right = getattr(a, key), getattr(b, key)
            assert (left[:, 0] - right[:, 0]).abs().amax().item() == 0.
            assert not torch.equal(left[:, 1], right[:, 1])
        for left, right in zip(a.endpoints[:2], b.endpoints[:2], strict=True):
            assert left[0].item() == right[0].item()
        assert a.loss.isfinite() and b.loss.isfinite()
        del a, b
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54
    bare = bridge.export_clean_student()
    assert g54._check_export(student, bare, x, prompt) == dict(extra_tensors=0, bitwise_max_abs=0.)
    assert not any(isinstance(m, g54.StudentWriterAuxHead) for m in bare.modules())


def test_fullgraph_bridge_repeated_forward_backward():
    x, p, gt = g.procedural_batch(size=64)
    with g.build_realsoup_stage3_bridge(tiny(False), tiny()) as bridge:
        eager = bridge(x, p, target_masks=gt)
        gt[:, 7::8] = eager.teacher_mask_logits > 0
        compiled = torch.compile(bridge, backend="eager", fullgraph=True)
        for active in (True, False):
            bridge.trainable.zero_grad(set_to_none=True)
            truth = gt if active else ~gt
            out = compiled(x, p, target_masks=truth)
            assert out.endpoints.mask_gate.any().item() is active
            assert (out.kd_loss.item() > 0) is active
            torch.testing.assert_close(out.mask_logits, eager.mask_logits)
            out.loss.backward()
            assert bridge._lease._capture is None
            assert bridge.writer_aux.writer_proj.weight.grad.norm() > 0
            assert all(q.grad is None or q.grad.isfinite().all() for q in bridge.trainable.parameters())
        assert all(p.grad is None for p in bridge.teacher.parameters())


def _check_ddp_endpoint_counts(rank):
    # The first rank supplies all t=7 mask matches, the second all t=15.
    # At t=7 both ranks also supply an empty agreement.
    gt = torch.zeros(2, 16, 2, 2, 2)
    gt[0, 7, 0] = gt[1, 15] = 1
    tm = gt[:, 7::8] * 4 - 2
    to = tm.mean((-2, -1))
    to[1, 0, 1] = to[0, 1] = 0
    mask = torch.full_like(gt, .5, requires_grad=True)
    occ = torch.full(gt.shape[:3], .25, requires_grad=True)
    ref = g.endpoint_kd_loss(mask, occ, tm, to, gt)
    assert ref.mask_gate.sum((0, 2)).tolist() == [1, 2]
    assert ref.occ_gate.sum((0, 2)).tolist() == [3, 2]
    local = [v[rank:rank+1] for v in (mask, occ, tm, to, gt)]
    got = g.endpoint_kd_loss(*local, group=dist.group.WORLD)
    torch.testing.assert_close(got[:2], ref[:2])
    ref_grads = torch.autograd.grad(ref.loss, (mask, occ))
    grads = torch.autograd.grad(got.loss, local[:2])
    for grad, expected in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(grad[0] / 2, expected[rank])


def _ddp_worker(rank, store_path):
    from torch._dynamo.utils import counters, graph_break_reasons
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54

    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(59 + rank)
    dist.init_process_group("gloo", init_method=Path(store_path).as_uri(), rank=rank, world_size=2,
                            timeout=timedelta(seconds=150))
    try:
        _check_ddp_endpoint_counts(rank)
        raw = tiny()
        student = DDP(raw, static_graph=True)
        teacher = ProbeTeacher()
        x, p, gt = g.procedural_batch(size=64, seed=59 + rank)
        before = counters["stats"]["unique_graphs"]
        with (g.build_realsoup_stage3_bridge(teacher, student, fast=False) as bridge,
              g._smoke_graphs(bridge)):
            assert isinstance(bridge.writer_aux, DDP) and bridge.writer_aux.static_graph
            opt = torch.optim.SGD(bridge.trainable.parameters(), lr=.001)
            for active_rank in (0, None, 1):
                # The local accepted count changes while both reducers stay static.
                gt[:, 7::8] = p[:, None].bool() if rank == active_rank else ~p[:, None].bool()
                opt.zero_grad(set_to_none=True)
                out = bridge(x, p, target_masks=gt)
                assert out.endpoints.mask_gate.all().item() == (rank == active_rank)
                assert torch.equal(out.endpoints.mask_gate, out.endpoints.occ_gate)
                assert (out.kd_loss.item() > 0) == (active_rank is not None)
                out.loss.backward()
                grad = bridge.writer_aux.module.writer_proj.weight.grad
                assert grad.norm() > 0 and raw.mid_corr_block.mid_q_norm.weight.grad.norm() > 0
                for value in (out.kd_loss.detach(), out.writer_aux_loss.detach(), grad,
                              raw.mid_corr_block.mid_q_norm.weight.grad):
                    other = value.clone()
                    dist.broadcast(other, src=0)
                    torch.testing.assert_close(value, other, atol=0, rtol=0)
                opt.step()
            assert len(teacher.calls) == 6 and teacher.scale.grad is None
            audit = g._audit_causality(bridge, x, p, gt)
            assert audit["future_frame_max_abs"] == audit["future_frame_grad_max_abs"] == 0.
            assert audit["prefix_grad_max_abs"] > 0
        assert counters["stats"]["unique_graphs"] > before
        assert not graph_break_reasons and not sum(counters["graph_break"].values())
        bare = bridge.export_clean_student(bare=tiny())
        assert g54._check_export(raw, bare, x, p) == dict(extra_tensors=0, bitwise_max_abs=0.)
    finally:
        dist.destroy_process_group()


def test_two_rank_static_graph_ddp_and_compiled_writer(tmp_path):
    torch.multiprocessing.spawn(_ddp_worker, args=(str(tmp_path / "gloo"),), nprocs=2)


def test_smoke_rates_means_logs_and_rank_diagnostics():
    truth = torch.zeros(1, 16, 2, 2, 2)
    truth[:, 7, 0] = truth[:, 15, 1] = 1
    tm = truth[:, 7::8] * 6 - 3
    to = tm.mean((-2, -1))
    truth[:, 15, 0] = 255
    kd = g.endpoint_kd_loss(torch.zeros_like(truth), torch.zeros(1, 16, 2), tm, to, truth)
    out = SimpleNamespace(endpoints=kd, loss=kd.loss, kd_loss=kd.loss, hard_loss=kd.loss, writer_aux_loss=kd.loss)
    rows = g._step_metrics(out, truth, torch.tensor(1.)).repeat(200, 1)
    rows[:, 0] = torch.arange(200., 0., -1)
    ranks = [dict(rank=i, step_ms=[5. + i] * 200, peak_vram_gib=20. + i, graph_breaks=0,
                  future_frame_max_abs=0., future_frame_grad_max_abs=0.,
                  g54_export=dict(extra_tensors=0, bitwise_max_abs=0.)) for i in range(2)]
    logs = []
    for step in g._LOG_STEPS:
        samples = [torch.cat((rows[step-1], torch.tensor([5. + i, 20. + i]))) for i in range(2)]
        logs.append(g._smoke_log(step, samples))
    smoke = g._summarize_steps(rows, ranks, logs)
    assert smoke["first20_mean"] == 190.5 and smoke["last20_mean"] == 10.5
    assert [entry["step"] for entry in smoke["logs"]] == [1, 50, 100, 150, 200]
    assert [entry["loss"] for entry in smoke["logs"]] == [200, 151, 101, 51, 1]
    assert all(entry["ms_per_rank"] == [5., 6.] and entry["peak_vram_gib_per_rank"] == [20., 21.]
               for entry in smoke["logs"])
    rates = smoke["gate_pass_rates"]
    assert rates["gt_visible_t7"] == rates["gt_visible_t15"] == .5
    assert rates["mask_gate_t7"] == rates["mask_gate_t15"] == .5
    assert rates["occ_gate_t7"] == 1. and rates["occ_gate_t15"] == .5
    assert smoke["peak_vram_gib_per_rank"] == [20., 21.] and smoke["ms_per_step"] == 6.
    assert smoke["causal_leak"] == smoke["g54_export"]["bitwise_max_abs"] == smoke["graph_breaks"] == 0
    ranks[1]["g54_export"]["bitwise_max_abs"] = 1e-8
    with pytest.raises(RuntimeError, match="G54 export"):
        g._summarize_steps(rows, ranks, logs)


def test_bench_inventory_and_smoke_settings(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "soup.pt"
    checkpoint.write_bytes(b"inventory")
    hashes = g.files_sha256(checkpoint)
    assert {"g29", "g52", "g54", "g57", "self_kd", "q4", "soup7", "module", "tests"} <= hashes.keys()
    for label, path in [("module", Path(g.__file__)), ("tests", Path(__file__)), ("soup7", checkpoint)]:
        assert hashes[label] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert g.BENCH_JSON == (_CACHE.parent / "walnut_h4k4_runs"
                            / "g59_stage3_realsoup_causal_endpoint_live_kd_gb300_bench.json")
    assert g._VERSION == "v4" and g.g57._VERSION == "v2"
    calls = []

    def record(checkpoint, **kw):
        calls.append(dict(kw, checkpoint=checkpoint))
        return dict(steps=kw["steps"], fast=kw["fast"], median_ms=5. if kw["fast"] else 10.)

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(g, "_gb300", lambda: (torch.device("cpu"), "fixture"))
    monkeypatch.setattr(g, "_measure", record)
    monkeypatch.setattr(g, "files_sha256", lambda _: hashes)
    path = tmp_path / "report.json"
    cli = ["--output", str(path)]
    g.main(["--bench", "--iters", "4", "--warmup", "4", *cli])
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text())
    assert report["version"] == "v4" and report["stale_sections"] == []
    assert report["occ_abs_max"] == .12
    assert report["files_sha256"] == hashes and report["commit"] == "444dc2b"
    assert report["kd_frames"] == [7, 15] and report["hard_frames"] == list(range(1, 16))
    bench = report["bench"]
    assert list(bench["forward"]) == ["eager", "g59"] and list(bench["reverse"]) == ["g59", "eager"]
    assert bench["summary"]["speedup"] == 2.
    assert [c["fast"] for c in calls] == [False, True, True, False]
    assert all((c["size"], c["batch_size"], c["warmup"], c["steps"]) == (1024, 2, 4, 4) for c in calls)
    assert all(c["checkpoint"] == _CACHE / "soup7_b1_b5_a1b4k_b7a.pt" for c in calls)
    with pytest.raises(ValueError, match="two ranks"):
        g.main(["--smoke-200", *cli])

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    g.main(["--smoke-200", *cli])
    merged = json.loads(capsys.readouterr().out)
    assert merged == json.loads(path.read_text()) and merged["bench"] == bench
    assert merged["smoke_200"]["steps"] == 200 and merged["smoke_200"]["fast"]
    assert calls[-1]["world"] == 2 and calls[-1]["warmup"] == 0
    assert merged["version"] == "v4" and merged["stale_sections"] == []
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    g.main(["--smoke-200", *cli])
    assert capsys.readouterr().out == "" and json.loads(path.read_text()) == merged

    monkeypatch.setenv("WORLD_SIZE", "1")
    assert g.benchmark(path, checkpoint=checkpoint)["smoke_200"] == merged["smoke_200"]
    monkeypatch.setattr(g, "files_sha256", lambda _: dict(hashes, soup7="changed"))
    assert "smoke_200" not in g.benchmark(path, checkpoint=checkpoint)
