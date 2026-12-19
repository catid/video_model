"""CPU integration and release checks for G62 v1."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import timedelta
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

_CACHE = Path(__file__).resolve().parents[4] / "cache"
_SRC = _CACHE / "walnut_pr2k_src/src"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
with pytest.MonkeyPatch.context() as _imports:
    if importlib.util.find_spec("second_opt") is None:
        _imports.syspath_prepend(str(_SRC))
    from gb300_speedup_lab.walnut_h4k4_lab import g62_pr2i_stage3_realsoup_repin_sm103 as g


@pytest.fixture(scope="module", autouse=True)
def upstream():
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        g.verify_pr2i_stage3_hashes(_COMMIT, allow_live_repo=True)
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def seeded():
    from second_opt.vos import attention_3d as attn
    native = (attn._kv_provenance_fresh, attn._guard_causal_mask_tensor,
              attn.FlashAttention3D.forward, attn.FlashAttention3D._forward_from_qkv,
              g.g57.verify_walnut_upstream_hashes, g.g57._kv_scope)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(59)
        yield
    assert native == (attn._kv_provenance_fresh, attn._guard_causal_mask_tensor,
                      attn.FlashAttention3D.forward, attn.FlashAttention3D._forward_from_qkv,
                      g.g57.verify_walnut_upstream_hashes, g.g57._kv_scope)
    assert not g.g57._PENDING and not g.g57._BRIDGES and not g.g59._bridges


def test_pin_complete_live_tree_and_mixed_origins(monkeypatch):
    from second_opt.vos import self_kd
    root = g.g57._source()
    assert g._VERSION == "v1" and g._COMMIT == _COMMIT
    hashes = g.verify_pr2i_stage3_hashes("b920b5e")
    expected = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.suffix in (".py", ".cu"):
            key = ".".join(rel.with_suffix("").parts) if path.suffix == ".py" else rel.as_posix()
            expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(hashes) == 102 and hashes == expected
    assert g._TREE_SHA256 == "b287200ee57a688a43e53c6f096d4f96b1e885e186a3fbd01694b05c7a05bd03"
    changed = {
        "second_opt.vos.attention_3d": "fcdb93ee89b66ecc7e7942158c9d70b17f28e2be4506e856d3d872e8596449ec",
        "second_opt.vos.data": "a726da43e24a35b48fdf0ccd615952ca605ca52f0c6637e44cca0f5e32d087e6",
        "second_opt.vos.ema_clip": "cf8b624899618bdac8d11febf18fcbd0c3b64115997abe8623f1871d576295e4",
        "second_opt.vos.self_kd": "8e1fc1654bee17feacf15d560e83774036bfab5df89a0c6d392d58f8ef298135",
        "second_opt.vos.train_vos": "4ba31f2d4ade94868dc66100ed34295836a2b7bfe5d5f5220ded28b9af01b731",
        "second_opt.vos.vos_aug_triton": "0d5a48cc2f27bd3d7d2dff442103ef4307075b3406954810ecf70cf80bb84a9b",
        "second_opt.vos.models": "2b6c6e1c5b0dcc1c9b0b5d8ff082158a0c1e78cef88904b4db8ec1036bb485e9",
        "second_opt.vos.object_bank_v1": "7e9990943c0f488e36f5698ab2e8fb24542607c640f0021e4dcbf4d8a6e02b91",
        "second_opt.vos.loss_kernels_q4": "161a1d31a7ac41dd48e95e9b45d98b0628b5e51e2d7115d4bcd086738fe82f8c",
    }
    assert hashes.items() >= g._STAGE3_PINS.items() >= changed.items()
    if root == _SRC:
        assert g.verify_pr2i_stage3_hashes(allow_live_repo=False) == hashes
    with pytest.raises(ValueError, match="pin"):
        g.verify_pr2i_stage3_hashes("444dc2b")
    with pytest.raises(TypeError, match="bool"):
        g.verify_pr2i_stage3_hashes(allow_live_repo=1)
    monkeypatch.setattr(g, "_SRC", root.parent / "other")
    with pytest.raises(RuntimeError, match="disabled"):
        g.verify_pr2i_stage3_hashes(allow_live_repo=False)
    assert g.verify_pr2i_stage3_hashes(allow_live_repo=True) == hashes
    monkeypatch.setattr(self_kd, "__file__", str(root / "other.py"))
    with pytest.raises(RuntimeError, match="mixed"):
        g.verify_pr2i_stage3_hashes()


def test_reverify_shared_lease_and_rollback():
    teacher, student = ProbeTeacher(), tiny()
    original = g.g57._sha
    with g.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False) as a:
        for name in ("attention_3d.py", "data.py", "ema_clip.py", "self_kd.py", "train_vos.py",
                     "vos_aug_triton.py", "hyena_nd.py"):
            with patch.object(g.g57, "_sha", lambda p: "0"*64 if p.name == name else original(p)):
                with pytest.raises(RuntimeError, match="SHA-256"):
                    g.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False)
        with g.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False) as b:
            assert a.writer_aux is b.writer_aux
            assert not a._lease._pr2h and not b._lease._pr2h
            a.close()
            x, p, y = g.procedural_batch(size=64)
            assert b(x, p, target_masks=y).loss.isfinite()
            with pytest.raises(RuntimeError, match="closed"):
                a(x, p, target_masks=y)
    assert not student.mid_corr_block.mid_q_norm._forward_hooks


def test_i01_denylist_resolved_paths_lineage_keys_and_exact_depth(tmp_path):
    # Include legitimate video-clip tokens in both the path and the payload.
    clean = tmp_path / "v371_video_clip_grad_clip.pt"
    for token in ("open_clip_vit_l", "CLIP_teacher", "clip_rn50", "siglip_so400m",
                  "VLM_pseudo", "vlm_teacher", "dinov2", "xmem2", "sav_auto"):
        bad = tmp_path / f"{token}.pt"
        with pytest.raises(ValueError, match="Cleanroom"):
            g.load_pr2i_frozen_soup_teacher(bad)
        torch.save({"soup_meta": {"sources": {bad.name: 1.}}}, clean)
        with pytest.raises(ValueError, match="Cleanroom"):
            g.load_pr2i_frozen_soup_teacher(clean)
    link = tmp_path / "alias.pt"
    link.symlink_to(tmp_path / "openai_clip.pt")
    with pytest.raises(ValueError, match="resolved path"):
        g.build_pr2i_realsoup_stage3_bridge(checkpoint=link)

    def nested(leaf, depth):
        for _ in range(depth):
            leaf = {"donor": leaf}
        return leaf

    for payload, message in [
        (nested("clip_id_0001_ema_clip_zero_sam_v371", 16), "rgb_norm"),
        (nested("clip_backbone.pt", 16), "forbidden token 'clip'"),
        (nested("clean", 17), "lineage depth"),
        ({"ema": {"teacher": "VLM_masks"}}, "Cleanroom"),
        ({"soup_meta": {"dataset_weights": {"sav_test": 1}}}, "Cleanroom"),
    ]:
        torch.save(payload, clean)
        with pytest.raises(ValueError, match=message):
            g.load_pr2i_frozen_soup_teacher(clean)


@torch.no_grad()
def _pooled_guard(mixer, *, fast):
    from second_opt.vos import attention_3d as attn

    # This is a live 128M student mixer. Four dense frame-0 tokens precede
    # one pooled frame-1 token. The caller's permissive mask cannot expose it.
    assert mixer._kv_causal_eligible and mixer.asym_kv_pool and mixer.asym_kv_stride == 2
    q = torch.zeros(1, 8, mixer.d_attn)
    grid = (2, 2, 2)
    rope = mixer._get_asym_kv_rope(grid, q.device, stride=2, t_offset=0)

    def project(length, value=1., thw=grid, v0=None):
        k = torch.zeros(1, length, mixer.kv_dim)
        v = torch.zeros_like(k)
        v[:, -1] = value
        return mixer._forward_from_qkv(q, k, v, B=1, L=8, thw=thw, is_5d=False,
                                       is_causal=True, attn_mask=torch.ones(8, length, dtype=torch.bool),
                                       kv_cos_sin=rope, return_kv=True, v0_resid=v0, v_resid_lambda=.5)

    out, (key, val) = project(5)
    ref, _ = project(5, value=0.)
    assert torch.equal(out[:, :4], ref[:, :4]) and not torch.equal(out[:, 4:], ref[:, 4:])
    assert key._kv_has_digest and val._kv_has_digest
    assert project(5, v0=val)[0].isfinite().all()
    # A storage write through .data leaves the version counter unchanged.
    # Only the causal digest check can detect this mutation.
    val.as_subclass(torch.Tensor).data.zero_()
    digestless = attn._tag_kv_tensor(torch.zeros_like(val.as_subclass(torch.Tensor)),
                                     geometry=(grid, 0, 2, 0), layout="asym_pool", compute_digest=False)
    for invalid in (val, digestless):
        assert attn._kv_provenance_fresh(invalid, require_digest=False)
        assert not attn._kv_provenance_fresh(invalid, require_digest=True)
        with pytest.raises(ValueError, match="Causal v0_resid requires verified producer geometry or layout"):
            project(5, v0=invalid)

    # Native I-09 gives precise expected lengths. G29 rejects the same
    # inconsistent layout earlier, while synthesizing its staircase.
    msg = "KV length is incompatible" if fast else "Pooled causal KV length 6 disagrees with expected 5"
    with pytest.raises(ValueError, match=msg):
        project(6)
    with pytest.raises(ValueError, match="grid_thw"):
        project(5, thw=None)


@torch.no_grad()
def _digest_checks(bridge, frames, prompt):
    from second_opt.vos import attention_3d as attn
    mixers = [b.mixer for b in bridge.teacher.blocks if isinstance(b.mixer, attn.FlashAttention3D)]
    assert mixers and all(not m._kv_causal_eligible for m in mixers)
    with ExitStack() as stack:
        digests = [stack.enter_context(patch.object(attn, key, wraps=getattr(attn, key))) for key in (
            "_kv_digest_for_check", "_inference_tensor_digest", "_kv_content_digest", "_kv_content_digest_after")]
        tag = stack.enter_context(patch.object(attn, "_tag_kv_tensor", wraps=attn._tag_kv_tensor))
        for length in (8, 16):
            ref = bridge._teacher_endpoint(frames[:, :length], prompt)
            with torch.inference_mode():
                got = bridge._teacher_endpoint(frames[:, :length], prompt)
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
        assert tag.call_count >= 4 and all(not c.kwargs["compute_digest"] for c in tag.call_args_list)
        assert all(d.call_count == 0 for d in digests)
        tag.reset_mock()
        bridge.student(frames, prompt, return_aux=False)
        assert tag.call_count and all(c.kwargs["compute_digest"] for c in tag.call_args_list)
        assert digests[0].call_count > 0 and digests[2].call_count > 0


def test_real_soup7_i14_i09_compiled_causality_and_bitwise_export():
    from second_opt.vos import attention_3d as attn
    from gb300_speedup_lab.walnut_h4k4_lab import g54_stage3_student_writer_aux_live_kd_sm103 as g54

    checkpoint = _CACHE / "soup7_b1_b5_a1b4k_b7a.pt"
    rng = torch.random.get_rng_state()
    teacher = g.load_pr2i_frozen_soup_teacher(checkpoint)
    assert torch.equal(rng, torch.random.get_rng_state())
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["ema_state_dict"]
    assert len(state) == len(teacher.state_dict()) == 366
    assert all(torch.equal(state[k], v) for k, v in teacher.state_dict().items())
    assert not any(m.training for m in teacher.modules()) and not any(p.requires_grad for p in teacher.parameters())
    x, p, gt = g.procedural_batch(size=64, seed=7)
    native = attn._kv_provenance_fresh
    with g.build_pr2i_realsoup_stage3_bridge(teacher, size=64, fast=False) as eager:
        student = eager.student.eval()
        assert sum(p.numel() for p in student.parameters()) == 128_840_476
        assert student.config.causal_temporal and not student.config.num_registers and not student.config.delta_num_anchors
        mixer = next(b.mixer for b in student.blocks if isinstance(b.mixer, attn.FlashAttention3D))
        _pooled_guard(mixer, fast=False)
        _digest_checks(eager, x, p)
    with g.build_pr2i_realsoup_stage3_bridge(teacher, student) as bridge:
        assert bridge._lease.guard is not None and attn._kv_provenance_fresh is native
        _pooled_guard(mixer, fast=True)
        _digest_checks(bridge, x, p)
        run = torch.compile(bridge, backend="eager", fullgraph=True)
        out = run(x.requires_grad_(), p, target_masks=gt)
        assert out.endpoints.mask_gate[:, 0].any() and out.endpoints.mask_kl[0] > 0
        signal = (out.mask_logits[:, :8].sum() + out.occ_logits[:, :8].sum()
                  + out.writer_aux["admit_logit"][:, :8].sum()
                  + out.endpoints.mask_kl[0] + out.endpoints.occ_bce[0])
        dx, = torch.autograd.grad(signal, x)
        assert dx[:, :8].abs().amax() > 0 and dx[:, 8:].abs().amax().item() == 0.
        changed, other_gt = x.detach().clone(), gt.clone()
        changed[:, 8:].neg_()
        other_gt[:, 8:] = False
        other = run(changed.requires_grad_(), p, target_masks=other_gt)
        for left, right in ((out.mask_logits, other.mask_logits), (out.occ_logits, other.occ_logits),
                            *((out.writer_aux[k], other.writer_aux[k])
                              for k in ("writer_tok", "writer_fg_frame", "admit_logit"))):
            assert (left[:, :8] - right[:, :8]).abs().amax().item() == 0.
        for key in ("teacher_mask_logits", "teacher_occ_logits"):
            left, right = getattr(out, key), getattr(other, key)
            assert torch.equal(left[:, 0], right[:, 0]) and not torch.equal(left[:, 1], right[:, 1])
        for left, right in zip(out.endpoints[:2], other.endpoints[:2], strict=True):
            assert left[0].item() == right[0].item()
        assert out.loss.isfinite() and other.loss.isfinite()
        del out, other
    bare = bridge.export_clean_student()
    assert g54._check_export(student, bare, x, p) == dict(extra_tensors=0, bitwise_max_abs=0.)
    assert not any(isinstance(m, g54.StudentWriterAuxHead) for m in bare.modules())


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
    return dict(model_config={}, model_preset="probe", rgb_norm="minus1_1", router_rev="g5_bitexact_v2",
                dataset_version="v371", args={"clip_len": 16, "grad_clip": 1., "notes": "zero_sam"})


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
        teacher = g.load_pr2i_frozen_soup_teacher(path)
        assert seen[-2:] == [False, True]
        assert not teacher.training and all(not p.requires_grad for p in teacher.parameters())
        assert len(teacher.state_dict()) == 366 and all(p.item() == i + 1 for p in teacher.parameters())
        del ck[name]


def test_checkpoint_required_without_a_teacher():
    with pytest.raises(TypeError, match="checkpoint"):
        g.load_pr2i_frozen_soup_teacher()
    with pytest.raises(ValueError, match="checkpoint"):
        g.build_pr2i_realsoup_stage3_bridge()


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
        g.load_pr2i_frozen_soup_teacher(path)


@pytest.mark.parametrize("count", [365, 366, 367])
def test_no_fallback_from_corrupt_ema_or_equal_count_wrong_keys(count, tmp_path, monkeypatch):
    from second_opt.vos import models

    path = tmp_path / "soup.pt"
    wrong = dict.fromkeys((f"bad{i}" for i in range(count)), torch.zeros(1))
    torch.save(dict(_metadata(), ema_state_dict=wrong, model_state_dict={}), path)
    monkeypatch.setattr(models, "build_vos_model", lambda *a, **kw: nn.Linear(1, 1))
    with pytest.raises(ValueError, match="366"):
        g.load_pr2i_frozen_soup_teacher(path)


def test_smoke_occlusion_affects_rgb_and_gt_at_both_endpoints():
    for seed in (5900, 5901):
        x, p, gt = g.procedural_batch(1, 64, 2, seed=seed, occlusions=True)
        assert x.amax(2).gt(0).equal(gt.any(2))
        assert p.any((-2, -1)).all() and torch.equal(p, gt[:, 0].float())
        visible = gt[:, 7::8].any((-2, -1))
        assert visible.sum(2).tolist() == [[1, 1]]
        assert visible.sum(1).tolist() == [[1, 1]]


def test_absent_zero_mask_kl_and_gradient_only_empty_agreed_occ_bce():
    mask = torch.randn(1, 16, 4, 20, 50, requires_grad=True)
    occ = torch.zeros(1, 16, 4, requires_grad=True)
    tm = torch.full_like(mask[:, 7::8], -3.)
    tm[:, :, 1, 0, 0] = 1.     # 0.001 is accepted.
    tm[:, :, 2, 0, :2] = 1.    # 0.002 is rejected.
    assert g.OCC_ABS_MAX == .12 and g.endpoint_kd_loss is g.g59.endpoint_kd_loss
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


def test_exactly_two_prefixes_one_student_all_queries_and_g54_loss():
    from second_opt.vos.loss_kernels_q4 import VOSMultiObjLossQ4
    from second_opt.vos.object_bank_v1 import compute_objbank_writer_aux_loss

    x, p, y = g.procedural_batch(2, 64, 2)
    teacher, student = ProbeTeacher(), tiny()
    # Force positive gates with a prompt-consistent, nonempty GT at both endpoints.
    y[:, 7::8] = p[:, None].bool()
    calls = []
    with student.register_forward_hook(lambda *args: calls.append(1)):
        with g.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False) as bridge:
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
    with g.build_pr2i_realsoup_stage3_bridge(teacher, tiny(), fast=False) as bridge:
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

    with g.build_pr2i_realsoup_stage3_bridge(ProbeTeacher(), tiny(), fast=False) as bridge:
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
    with g.build_pr2i_realsoup_stage3_bridge(ProbeTeacher(), tiny().eval(), fast=False) as bridge:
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
        g.build_pr2i_realsoup_stage3_bridge(tiny(False), tiny(False))
    with pytest.raises(ValueError, match="non-causal"):
        g.build_pr2i_realsoup_stage3_bridge(tiny(), tiny())
    teacher = ProbeTeacher()
    with g.build_pr2i_realsoup_stage3_bridge(teacher, tiny(), fast=False) as bridge:
        with pytest.raises(ValueError, match="frames"):
            bridge(x[:, :8], p, target_masks=y)
        with pytest.raises(ValueError, match="target_masks"):
            bridge(x, p, target_masks=y[:, 1:])
        assert not teacher.calls


def test_fast_fullgraph_backward_with_empty_and_active_kd():
    x, p, gt = g.procedural_batch(size=64)
    with g.build_pr2i_realsoup_stage3_bridge(tiny(False), tiny()) as bridge:
        ref = bridge(x, p, target_masks=gt)
        gt[:, 7::8] = ref.teacher_mask_logits > 0
        compiled = torch.compile(bridge, backend="eager", fullgraph=True)
        for active in (True, False):
            bridge.trainable.zero_grad(set_to_none=True)
            out = compiled(x, p, target_masks=gt if active else ~gt)
            assert out.endpoints.mask_gate.any().item() is active
            assert (out.kd_loss.item() > 0) is active
            torch.testing.assert_close(out.mask_logits, ref.mask_logits)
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
        with (g.build_pr2i_realsoup_stage3_bridge(teacher, student, fast=False) as bridge,
              g.g59._smoke_graphs(bridge)):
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
            audit = g.g59._audit_causality(bridge, x, p, gt)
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


def test_smoke_measurement_rejects_missing_steps_leaks_and_export_changes():
    gt = g.procedural_batch(size=64, seed=5900, occlusions=True).target_masks
    tm = gt[:, 7::8].float() * 6 - 3
    to = gt[:, 7::8].any((-2, -1)).float() * 6 - 3
    kd = g.endpoint_kd_loss(torch.zeros_like(gt, dtype=torch.float32), torch.zeros(1, 16, 2), tm, to, gt)
    out = SimpleNamespace(endpoints=kd, loss=kd.loss, kd_loss=kd.loss, hard_loss=kd.loss, writer_aux_loss=kd.loss)
    rows = g.g59._step_metrics(out, gt, torch.tensor(1.)).repeat(50, 1)
    rows[:, 0] = torch.arange(50., 0., -1)
    ranks = [dict(rank=i, step_ms=[5. + i] * 50, peak_vram_gib=20. + i, graph_breaks=0,
                  future_frame_max_abs=0., future_frame_grad_max_abs=0.,
                  g54_export=dict(extra_tensors=0, bitwise_max_abs=0.)) for i in range(2)]
    logs = [g.g59._smoke_log(step, [torch.cat((rows[step-1], torch.tensor([5. + i, 20. + i])))
                                     for i in range(2)]) for step in g._LOG_STEPS]
    smoke = g._summarize_steps(rows, ranks, logs)
    assert smoke["first20_mean"] == 40.5 and smoke["last20_mean"] == 10.5
    assert [entry["step"] for entry in smoke["logs"]] == [1, 10, 20, 30, 40, 50]
    assert all(entry["ms_per_rank"] == [5., 6.] and entry["peak_vram_gib_per_rank"] == [20., 21.]
               for entry in smoke["logs"])
    rates = smoke["gate_pass_rates"]
    assert rates["gt_visible_t7"] == rates["gt_visible_t15"] == .5
    assert rates["mask_gate_t7"] == rates["mask_gate_t15"] == .5
    assert rates["occ_gate_t7"] == rates["occ_gate_t15"] == 1.
    assert smoke["peak_vram_gib_per_rank"] == [20., 21.] and smoke["ms_per_step"] == 6.
    assert smoke["causal_leak"] == smoke["g54_export"]["bitwise_max_abs"] == smoke["graph_breaks"] == 0
    with pytest.raises(RuntimeError, match="incomplete"):
        g._summarize_steps(rows[:-1], ranks, logs)
    with pytest.raises(RuntimeError, match="non-finite"):
        g._summarize_steps(rows * torch.nan, ranks, logs)
    for change, message in [
        (dict(future_frame_grad_max_abs=1e-8), "causal leak"),
        (dict(graph_breaks=1), "graph break"),
        (dict(g54_export=dict(extra_tensors=1, bitwise_max_abs=0.)), "G54 export"),
        (dict(g54_export=dict(extra_tensors=0, bitwise_max_abs=1e-8)), "G54 export"),
    ]:
        with pytest.raises(RuntimeError, match=message):
            g._summarize_steps(rows, [ranks[0], dict(ranks[1], **change)], logs)


def test_paired_bench_and_rank_zero_report_merge(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "soup.pt"
    checkpoint.write_bytes(b"inventory")
    hashes = g.files_sha256(checkpoint)
    assert {"g29", "g52", "g54", "g57", "g59", "self_kd", "attention_3d", "q4", "soup7"} <= hashes.keys()
    assert hashes["attention_3d"] == hashes["second_opt.vos.attention_3d"]
    assert hashes["self_kd"] == hashes["second_opt.vos.self_kd"]
    for label, path in [("module", Path(g.__file__)), ("tests", Path(__file__)), ("soup7", checkpoint),
                        ("g59", Path(g.g59.__file__))]:
        assert hashes[label] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert g.BENCH_JSON == _CACHE.parent / "walnut_h4k4_runs/g62_pr2i_stage3_realsoup_repin_gb300_bench.json"
    calls, groups = [], []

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
    assert report["wave"] == "G62-PR2I-Stage3-RealSoup-RePin-SM103"
    assert report["version"] == "v1" and report["stale_sections"] == [] and report["g59_version"] == "v4"
    assert report["files_sha256"] == hashes and report["commit"] == _COMMIT
    assert report["source"] == str(g.g57._source()) and report["allow_live_repo"]
    assert report["teacher_prefixes"] == [8, 16] and report["occ_abs_max"] == .12
    assert report["kd_frames"] == [7, 15] and report["hard_frames"] == list(range(1, 16))
    bench = report["bench"]
    assert list(bench["forward"]) == ["eager", "g62"] and list(bench["reverse"]) == ["g62", "eager"]
    assert bench["summary"]["speedup"] == 2.
    assert [c["fast"] for c in calls] == [False, True, True, False]
    assert all((c["size"], c["batch_size"], c["warmup"], c["steps"]) == (1024, 2, 4, 4) for c in calls)
    assert all(c["checkpoint"] == _CACHE / "soup7_b1_b5_a1b4k_b7a.pt" for c in calls)
    with pytest.raises(ValueError, match="two ranks"):
        g.main(["--smoke-50", *cli])

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(dist, "init_process_group", lambda backend, **kw: groups.append(backend))
    monkeypatch.setattr(dist, "destroy_process_group", lambda: groups.append("closed"))
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    g.main(["--smoke-50", *cli])
    merged = json.loads(capsys.readouterr().out)
    assert groups == ["nccl", "closed"]
    assert merged == json.loads(path.read_text()) and merged["bench"] == bench
    assert merged["smoke_50"]["steps"] == 50 and merged["smoke_50"]["fast"]
    assert calls[-1]["world"] == 2 and calls[-1]["warmup"] == 0 and calls[-1]["checkpoint"] == g.SOUP7
    assert merged["version"] == "v1" and merged["stale_sections"] == []
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    g.main(["--smoke-50", *cli])
    assert capsys.readouterr().out == "" and json.loads(path.read_text()) == merged

    monkeypatch.setenv("WORLD_SIZE", "1")
    assert g.benchmark(path, checkpoint=checkpoint)["smoke_50"] == merged["smoke_50"]
    monkeypatch.setattr(g, "files_sha256", lambda _: dict(hashes, soup7="changed"))
    assert "smoke_50" not in g.benchmark(path, checkpoint=checkpoint)
