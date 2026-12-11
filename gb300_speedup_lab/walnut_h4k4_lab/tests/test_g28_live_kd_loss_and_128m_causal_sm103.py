#!/usr/bin/env python3
"""Tests + GB300 gates for Task G28-A2 (128M causal AsymKV staircase attention + fused one-pass Self-KD, sm_103a).

CPU (pytest -p no:cacheprovider <this file>): dense-mask == U-FV3-1 math, staircase frame ranges == mask rows,
CPU fallbacks (attention + Self-KD bitwise == reference), causal lifecycle on mock blocks (refcount, nested, FIFO/LIFO
multi-root, buried router, foreign instance overrides skipped, copy/deepcopy/pickle -> dead shims emit the dense mask,
weakref.finalize on model GC, patch_surface_fingerprint clean), Self-KD module-attribute lifecycle.
GPU modes (run under flock /tmp/gb300_gpu1.lock + safe_run_guarded.sh):
  attn     staircase op vs cuDNN 2D-bool-masked SDPA, both vs an FP32 reference, over geometries (R in {0, 8}, AsymKV and
           dense KV, frame edges on / off 128-tiles, T in {1, 2, 3, 16}, bf16 / fp16, D in {64, 128}, autocast FP32
           inputs, B/H variants); fwd + all grads finite; ineligible-input fallbacks
  opcheck  torch.library.opcheck on all 6 custom ops (+ fullgraph torch.compile of the staircase / Self-KD paths)
  kd       fused Self-KD vs `second_opt.vos.self_kd.compute_self_kd_loss`: loss + every metric bitwise, mask / occ grads
           bitwise, feat grad cos, over clean / adversarial (NaN / Inf / out-of-range GT / ignore / void / weights /
           empty GT) / K>1 / resized teacher / bool & uint8 GT / band_balance off / den_global / world_size=1 cases
  micro    attention per-call + Self-KD per-call fwd+bwd ms at 512:16 mbs4 and 1024:16 mbs2
  spills   ptxas 0/0/0 B (-O3 and -O3 -lineinfo --regAllocOptLevel=2), divergent barriers, atomics/reds (predicated
           regex), div64/rem64, SMEM for every compiled `_g28_` specialisation; PTX saved to g28a2_ptx_sm103a/
  gate     128M causal student (nvfp4) + regional compile + DDP(static_graph=True): graph breaks, steady-state
           recompiles (+ positive control), staircase hit counts, 0 fallbacks
  gradcos  128M student (deterministic bf16 stack), same weights / batch: staircase vs U-FV3-1 dense reference, both
           vs an FP32-attention gold run; bitwise restore after uninstall
  e2e      interleaved A/B student step (U-FV3-1 dense + eager Self-KD vs staircase + fused Self-KD), with and without
           the G25-B1/G25-B2/G26-B/G27-A/G27-C stack, at 512:16 (mbs4 ga1) and 1024:16 (mbs2 ga2)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
FV3_SRC = Path("/home/catid/gb300_runs/alf_128m/cache/walnut_fv3_src")
for _p in (str(_REPO), str(FV3_SRC)):          # walnut FV3 tree first: `second_opt.vos.self_kd` lives only there
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as M  # noqa: E402

RUNS = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs")
SCRATCH = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g28a2")
PTX_DIR = RUNS / "g28a2_ptx_sm103a"
OUT_JSON = RUNS / "g28a2_live_kd_128m_causal_gb300_bench.json"


def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": M.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "host": os.uname().nodename, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def _rel(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    nb = b.norm()
    return {"rel_l2": float((a - b).norm() / nb.clamp_min(1e-300)),
            "cos": float(torch.dot(a, b) / (a.norm() * nb).clamp_min(1e-300)),
            "max_abs": float((a - b).abs().max()) if a.numel() else 0.0}


def _ufv3_reference_mask(T: int, HW: int, khw: int | None, R: int) -> torch.Tensor:
    """Verbatim U-FV3-1 corrected `_get_block_causal_mask` math (compile-stem pilot shim), CPU."""
    khw = HW if khw is None else int(khw)
    tq = torch.arange(T).repeat_interleave(HW)
    if khw != HW and T > 1:
        tk = torch.cat([torch.zeros(HW, dtype=torch.long), torch.arange(1, T, dtype=torch.long).repeat_interleave(khw)])
        l_kv = HW + (T - 1) * khw
    else:
        tk = torch.arange(T).repeat_interleave(khw)
        l_kv = T * khw
    if R > 0:
        zp = torch.zeros(R, dtype=torch.long)
        tq = torch.cat([zp, tq])
        tk = torch.cat([zp, tk])
    return (tq[:, None] >= tk[None, :]).view(1, 1, R + T * HW, R + l_kv)


GEOMS_CPU = [(1, 4, None, 0), (1, 9, 3, 2), (1, 4, 6, 1), (2, 4, 1, 0), (3, 6, 2, 2), (4, 9, 3, 8), (5, 16, 4, 1), (3, 5, None, 3), (2, 7, 7, 0)]


# =====================================================================================================================
# CPU tests
# =====================================================================================================================

def test_dense_mask_matches_ufv3() -> None:
    for T, HW, khw, R in GEOMS_CPU:
        d = M.make_staircase_mask(T, HW, khw, R)
        ref = _ufv3_reference_mask(T, HW, khw, R)
        got = M.dense_block_causal_mask(d, "cpu")
        assert tuple(d.shape) == tuple(ref.shape) == tuple(got.shape), (T, HW, khw, R)
        assert torch.equal(got, ref), (T, HW, khw, R)


def test_frame_ranges_are_mask_rows() -> None:
    for T, HW, khw, R in GEOMS_CPU:
        d = M.make_staircase_mask(T, HW, khw, R)
        m = _ufv3_reference_mask(T, HW, khw, R)[0, 0]
        rngs = M.staircase_frame_ranges(d.T, d.HW, d.khw, d.R)
        cover = torch.zeros(m.shape[0], dtype=torch.long)
        for q0, q1, kl in rngs:
            assert 0 <= q0 < q1 <= m.shape[0] and 1 <= kl <= m.shape[1]
            cover[q0:q1] += 1
            row = torch.zeros(m.shape[1], dtype=torch.bool)
            row[:kl] = True
            assert bool((m[q0:q1] == row[None, :]).all()), (T, HW, khw, R, q0, q1, kl)
        assert bool((cover == 1).all()), "query groups must partition [0, Lq)"
        assert all(int(m[r].sum()) >= 1 for r in range(m.shape[0])), "no fully-masked rows by construction"


def test_staircase_cpu_fallback_bitwise() -> None:
    torch.manual_seed(0)
    d = M.make_staircase_mask(3, 6, 2, 2)
    q = torch.randn(2, 3, d.shape[2], 16)
    k = torch.randn(2, 3, d.shape[3], 16)
    v = torch.randn(2, 3, d.shape[3], 16)
    assert not M.staircase_eligible(q, k, v, d)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=_ufv3_reference_mask(3, 6, 2, 2))
    assert torch.equal(M.staircase_attention(q, k, v, d), ref)


class _MockMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.calls: list[Any] = []

    def _run_sdpa(self, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
        self.calls.append(type(attn_mask).__name__)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)

    def forward(self, q, *, attn_mask=None, external_kv=None):
        if external_kv is not None:                    # like FA3D: external_kv calls SDPA directly (not _run_sdpa)
            k, v = external_kv
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self._run_sdpa(q, q, q, attn_mask=attn_mask)


class _MockBlock(nn.Module):
    def __init__(self, causal: bool = True) -> None:
        super().__init__()
        self.causal_temporal = causal
        self.mixer = _MockMixer()

    def _get_block_causal_mask(self, T, HW, device, *, n_prefix_tokens=0, kv_hw=None):
        return _ufv3_reference_mask(T, HW, kv_hw, n_prefix_tokens).to(device)

    def forward(self, q, k, v, T, HW, khw, R):
        return self.mixer._run_sdpa(q, k, v, attn_mask=self._get_block_causal_mask(T, HW, q.device,
                                                                                    n_prefix_tokens=R, kv_hw=khw))


class _MockModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_MockBlock(True), _MockBlock(False), _MockBlock(True)])


M.allow_causal_classes(_MockBlock, _MockMixer)


def _fp(model: Any) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import patch_surface_fingerprint

    return patch_surface_fingerprint(model)


def _mock_inputs() -> tuple[torch.Tensor, ...]:
    torch.manual_seed(1)
    T, HW, khw, R = 3, 6, 2, 2
    d = M.make_staircase_mask(T, HW, khw, R)
    return (torch.randn(1, 2, d.shape[2], 8), torch.randn(1, 2, d.shape[3], 8), torch.randn(1, 2, d.shape[3], 8),
            T, HW, khw, R)


def test_causal_lifecycle_mock() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import fingerprint_diff

    m = _MockModel()
    inp = _mock_inputs()
    ref = [b(*inp) for b in m.blocks]
    fp0 = _fp(m)
    h = M.install_g28a2_causal(m)
    assert h.report["blocks"] == ["blocks.0", "blocks.2"], h.report
    assert isinstance(m.blocks[0]._get_block_causal_mask(3, 6, "cpu", n_prefix_tokens=2, kv_hw=2), M.StaircaseMask)
    assert isinstance(m.blocks[1]._get_block_causal_mask(3, 6, "cpu", n_prefix_tokens=2, kv_hw=2), torch.Tensor)
    out = [b(*inp) for b in m.blocks]          # CPU: descriptor -> router -> ineligible -> exact dense mask path
    assert all(torch.equal(a, b) for a, b in zip(out, ref))
    assert m.blocks[0].mixer.calls[-1] == "Tensor"
    assert M.causal_state()["cls_refs"] == {"_MockMixer": 1}
    h2 = M.install_g28a2_causal(m)              # nested: refcounts, same shims
    assert M.causal_state()["cls_refs"] == {"_MockMixer": 2}
    h.uninstall()
    assert isinstance(m.blocks[0]._get_block_causal_mask(3, 6, "cpu", n_prefix_tokens=2, kv_hw=2), M.StaircaseMask)
    assert h.uninstall() == {"released": False}  # single release
    h2.uninstall()
    assert M.causal_state()["cls_refs"] == {}
    d = fingerprint_diff(fp0, _fp(m), common_only=False)
    assert not d["changed"] and not d["added"] and not d["removed"], d


def test_causal_multi_root_fifo_lifo() -> None:
    from gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1 import fingerprint_diff

    for order in ("fifo", "lifo"):
        a, b = _MockModel(), _MockModel()
        fa, fb = _fp(a), _fp(b)
        ha, hb = M.install_g28a2_causal(a), M.install_g28a2_causal(b)
        assert M.causal_state()["cls_refs"] == {"_MockMixer": 2}
        first, second = (ha, hb) if order == "fifo" else (hb, ha)
        first.uninstall()
        live_model = b if first is ha else a
        assert isinstance(live_model.blocks[0]._get_block_causal_mask(2, 4, "cpu"), M.StaircaseMask)
        inp = _mock_inputs()
        assert torch.equal(live_model.blocks[0](*inp), _MockBlock.forward(live_model.blocks[0], *inp))
        second.uninstall()
        assert M.causal_state()["cls_refs"] == {}
        for mm, f0 in ((a, fa), (b, fb)):
            d = fingerprint_diff(f0, _fp(mm), common_only=False)
            assert not d["changed"] and not d["added"] and not d["removed"], (order, d)


def test_causal_buried_router_and_reinstall() -> None:
    m = _MockModel()
    orig = _MockMixer.__dict__["_run_sdpa"]
    h = M.install_g28a2_causal(m)
    ours = _MockMixer.__dict__["_run_sdpa"]

    def foreign(self, q, k, v, *, attn_mask=None, is_causal=False):
        return ours(self, q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    _MockMixer._run_sdpa = foreign
    rep = h.uninstall()
    assert rep["owners"] == {"_MockMixer": "buried"}, rep
    assert M.causal_state()["buried"] == ["_MockMixer"]
    inp = _mock_inputs()
    ref = _MockBlock.forward(m.blocks[0], *inp)        # buried router: plain tensors pass through untouched
    assert torch.equal(m.blocks[0](*inp), ref)
    h2 = M.install_g28a2_causal(m)                     # a foreign wrapper on top is never trusted: blocks skipped
    assert _MockMixer.__dict__["_run_sdpa"] is foreign and h2.report["blocks"] == []
    assert torch.equal(m.blocks[0](*inp), ref)
    h2.uninstall()
    _MockMixer._run_sdpa = orig
    M._ASTATE["buried"].pop(_MockMixer, None)
    M._ASTATE["wrappers"].pop(_MockMixer, None)


def test_causal_foreign_instance_override_skipped() -> None:
    m = _MockModel()
    m.blocks[2].__dict__["_get_block_causal_mask"] = lambda *a, **k: None
    h = M.install_g28a2_causal(m)
    assert h.report["blocks"] == ["blocks.0"]
    assert h.report["skipped"][0]["block"] == "blocks.2"
    h.uninstall()
    assert "_get_block_causal_mask" in m.blocks[2].__dict__


def test_causal_copy_deepcopy_pickle_dead_shims() -> None:
    m = _MockModel()
    h = M.install_g28a2_causal(m)
    inp = _mock_inputs()
    ref = _MockBlock.forward(m.blocks[0], *inp)
    for cp in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        shim = cp.blocks[0].__dict__["_get_block_causal_mask"]
        assert isinstance(shim, M._BlockMaskShim) and not shim.live
        assert isinstance(cp.blocks[0]._get_block_causal_mask(3, 6, "cpu", n_prefix_tokens=2, kv_hw=2), torch.Tensor)
        assert torch.equal(cp.blocks[0](*inp), ref)
    sh = copy.copy(m.blocks[0].__dict__["_get_block_causal_mask"])
    assert not sh.live
    h_c, h_d = copy.copy(h), copy.deepcopy(h)
    assert h_c.uninstall() == {"released": False} and h_d.uninstall() == {"released": False}
    assert pickle.loads(pickle.dumps(h)).uninstall() == {"released": False}
    assert h.live
    h.uninstall()


def test_causal_weakref_finalize_on_model_gc() -> None:
    m = _MockModel()
    h = M.install_g28a2_causal(m)
    assert M.causal_state()["cls_refs"] == {"_MockMixer": 1}
    r = weakref.ref(m)
    del m
    gc.collect()
    assert r() is None, "handle must not keep the model alive"
    assert M.causal_state()["cls_refs"] == {}
    assert not h.live and h.uninstall() == {"released": False}


def test_kd_cpu_fallback_and_lifecycle() -> None:
    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss
    torch.manual_seed(0)
    B, T, K, S = 2, 4, 1, 16
    s = torch.randn(B, T, K, S, S, requires_grad=True)
    t = s.detach() + 0.3 * torch.randn_like(s)
    y = (torch.randn(B, T, K, S, S) > 0.5).float()
    cfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="x.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.0,
                           iou_ramp_lo=0.0)
    l_ref, m_ref = orig(s, t, y, cfg=cfg, sync_ddp_denoms=False)
    with M.install_g28a2_self_kd() as h:
        assert isinstance(SKD.compute_self_kd_loss, M._KDShim)
        with M.install_g28a2_self_kd():
            assert M._KSTATE["refs"] == 2
        M.reset_g28a2_stats()
        l_g, m_g = SKD.compute_self_kd_loss(s, t, y, cfg=cfg, sync_ddp_denoms=False)
        assert M.G28A2_STATS.get("kd_fallback") == 1
        assert torch.equal(l_g, l_ref) and all(torch.equal(m_g[k], m_ref[k]) for k in m_ref)
        assert copy.deepcopy(SKD.compute_self_kd_loss) is SKD.compute_self_kd_loss
        assert h.report["refs"] == 1
    assert SKD.compute_self_kd_loss is orig
    # buried: a foreign wrapper on top at release keeps our shim as an inactive pass-through
    h = M.install_g28a2_self_kd()
    shim = SKD.compute_self_kd_loss

    def foreign(*a, **k):
        return shim(*a, **k)

    SKD.compute_self_kd_loss = foreign
    assert h.uninstall()["buried"] == 1 and not shim.active
    l_b, _ = SKD.compute_self_kd_loss(s, t, y, cfg=cfg, sync_ddp_denoms=False)
    assert torch.equal(l_b, l_ref)
    h2 = M.install_g28a2_self_kd()                  # a foreign wrapper on top is never trusted: inert handle
    assert SKD.compute_self_kd_loss is foreign and not shim.active and "skipped" in h2.report
    h2.uninstall()
    SKD.compute_self_kd_loss = orig
    M._KSTATE.update(shim=None, buried=None)


def test_causal_external_kv_and_router_kwargs() -> None:
    m = _MockModel()
    h = M.install_g28a2_causal(m)
    try:
        T, HW, khw, R = 3, 6, 6, 2
        d = m.blocks[0]._get_block_causal_mask(T, HW, "cpu", n_prefix_tokens=R, kv_hw=khw)
        assert isinstance(d, M.StaircaseMask)
        q = torch.randn(1, 2, d.shape[2], 8)
        kv = (torch.randn(1, 2, d.shape[3], 8), torch.randn(1, 2, d.shape[3], 8))
        ref = F.scaled_dot_product_attention(q, *kv, attn_mask=_ufv3_reference_mask(T, HW, khw, R))
        assert torch.equal(m.blocks[0].mixer(q, attn_mask=d, external_kv=kv), ref)       # forward guard
        ref2 = F.scaled_dot_product_attention(q, q, q, attn_mask=_ufv3_reference_mask(T, HW, khw, R), scale=0.3)
        assert torch.equal(m.blocks[0].mixer._run_sdpa(q, q, q, attn_mask=d, scale=0.3), ref2)   # extra kwargs
        assert torch.equal(m.blocks[0].mixer._run_sdpa(q, q, q, attn_mask=None, scale=0.3),
                           F.scaled_dot_product_attention(q, q, q, scale=0.3))
    finally:
        h.uninstall()


def test_causal_whitelist_skips_overrides_and_foreign_wrappers() -> None:
    class _SubBlock(_MockBlock):
        def _get_block_causal_mask(self, T, HW, device, *, n_prefix_tokens=0, kv_hw=None):
            return None

    class _SubMixer(_MockMixer):
        def _run_sdpa(self, q, k, v, *, attn_mask=None, is_causal=False, scale=None):
            return q

    m = _MockModel()
    m.blocks[0] = _SubBlock(True)
    m.blocks[2].mixer = _SubMixer()
    h = M.install_g28a2_causal(m)
    assert h.report["blocks"] == [], h.report
    assert len(h.report["skipped"]) == 2
    h.uninstall()
    orig = _MockMixer.__dict__["_run_sdpa"]

    def foreign(self, q, k, v, **kw):
        return orig(self, q, k, v, **kw)

    _MockMixer._run_sdpa = foreign
    try:
        h2 = M.install_g28a2_causal(_MockModel())
        assert h2.report["blocks"] == [] and "foreign class-level" in h2.report["skipped"][0]["reason"], h2.report
        assert _MockMixer.__dict__["_run_sdpa"] is foreign
        h2.uninstall()
    finally:
        _MockMixer._run_sdpa = orig


def test_dead_shim_never_caches_fake_tensors() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    shim = M._BlockMaskShim()
    with FakeTensorMode():
        shim(2, 4, "cpu")
    out = shim(2, 4, "cpu")
    assert type(out) is torch.Tensor and torch.equal(out, _ufv3_reference_mask(2, 4, None, 0))
    assert len(shim._dense_cache) == 1


def test_kd_install_never_hijacks_foreign_wrapper_and_t1_scalar_ignore() -> None:
    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss

    def foreign(*a, **k):
        return orig(*a, **k)

    SKD.compute_self_kd_loss = foreign
    try:
        h = M.install_g28a2_self_kd()
        assert "skipped" in h.report and SKD.compute_self_kd_loss is foreign
        assert h.uninstall()["released"] is False
    finally:
        SKD.compute_self_kd_loss = orig
    fast = M.make_g28_compute_self_kd_loss(foreign)    # helpers come from the self_kd module, not foreign.__module__
    s = torch.randn(2, 1, 1, 8, 8, requires_grad=True)
    cfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="x.pt")
    a, _ = orig(s, s.detach(), (s.detach() > 0).float(), cfg=cfg, ignore_pixel_mask=torch.tensor(0.0),
                sync_ddp_denoms=False)
    b, _ = fast(s, s.detach(), (s.detach() > 0).float(), cfg=cfg, ignore_pixel_mask=torch.tensor(0.0),
                sync_ddp_denoms=False)
    assert torch.equal(a, b)


def test_v3_materialize_zerotensor_grad_and_w1_blocks() -> None:
    z = torch._efficientzerotensor((2, 3)).requires_grad_(True)
    y = M._materialize(z)
    assert y.requires_grad and torch.equal(y.detach(), torch.zeros(2, 3))
    t_w1 = torch.randn(1, 2, 1, 1, 4).transpose(-2, -1)            # (1, 2, 1, 4, 1), stride(-1) == 4, contiguous
    assert M._hw_flat(t_w1) and M._hw_contig(t_w1) is t_w1
    assert not M._hw_flat(torch.randn(1, 1, 1, 4, 4).transpose(-2, -1))


def test_v3_functools_wraps_wrappers_are_foreign() -> None:
    import functools

    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss

    @functools.wraps(orig)
    def wrapped(*a, **k):
        return orig(*a, **k)

    SKD.compute_self_kd_loss = wrapped
    try:
        h = M.install_g28a2_self_kd()
        assert "skipped" in h.report and SKD.compute_self_kd_loss is wrapped
    finally:
        SKD.compute_self_kd_loss = orig
    orig_rs = _MockMixer.__dict__["_run_sdpa"]

    @functools.wraps(orig_rs)
    def wrapped_rs(self, q, k, v, **kw):
        return orig_rs(self, q, k, v, **kw)

    _MockMixer._run_sdpa = wrapped_rs
    try:
        h2 = M.install_g28a2_causal(_MockModel())
        assert h2.report["blocks"] == [] and "foreign class-level" in h2.report["skipped"][0]["reason"]
        h2.uninstall()
    finally:
        _MockMixer._run_sdpa = orig_rs


def test_v3_block_subclass_overriding_forward_is_skipped_and_buried_router_not_trusted() -> None:
    class _FwdBlock(_MockBlock):
        def forward(self, *a, **k):
            return _MockBlock.forward(self, *a, **k)

    m = _MockModel()
    m.blocks[0] = _FwdBlock(True)
    h = M.install_g28a2_causal(m)
    assert h.report["blocks"] == ["blocks.2"], h.report
    h.uninstall()
    # a foreign wrapper that buried our router is not trusted on reinstall (it may not forward descriptors)
    m2 = _MockModel()
    h3 = M.install_g28a2_causal(m2)
    ours = _MockMixer.__dict__["_run_sdpa"]
    orig = ours._g28a2_orig

    def foreign(self, q, k, v, **kw):
        return orig(self, q, k, v, **kw)

    _MockMixer._run_sdpa = foreign
    try:
        assert h3.uninstall()["owners"] == {"_MockMixer": "buried"}
        h4 = M.install_g28a2_causal(m2)
        assert h4.report["blocks"] == [] and "foreign class-level" in h4.report["skipped"][0]["reason"]
        h4.uninstall()
    finally:
        _MockMixer._run_sdpa = orig
        _MockMixer.forward = _MockMixer.__dict__["forward"]._g28a2_orig if hasattr(
            _MockMixer.__dict__["forward"], "_g28a2_orig") else _MockMixer.__dict__["forward"]
        for k_ in ("buried", "wrappers", "fwd_buried", "fwd_wrappers"):
            M._ASTATE[k_].pop(_MockMixer, None)


def test_v4_custom_class_mask_and_instance_forward_skipped_copy_shim_not_adopted() -> None:
    m = _MockModel()
    orig_bcm = _MockBlock.__dict__["_get_block_causal_mask"]

    def custom_mask(self, T, HW, device, *, n_prefix_tokens=0, kv_hw=None):
        return orig_bcm(self, T, HW, device, n_prefix_tokens=n_prefix_tokens, kv_hw=kv_hw)

    _MockBlock._get_block_causal_mask = custom_mask
    try:
        h = M.install_g28a2_causal(m)
        assert h.report["blocks"] == [] and "recognised" in h.report["skipped"][0]["reason"], h.report
        h.uninstall()
        M.allow_block_mask_impl(custom_mask)                # explicitly registered -> accepted
        h = M.install_g28a2_causal(m)
        assert h.report["blocks"] == ["blocks.0", "blocks.2"], h.report
        h.uninstall()
    finally:
        _MockBlock._get_block_causal_mask = orig_bcm
        if custom_mask in M._ALLOWED_MASK_FNS:
            M._ALLOWED_MASK_FNS.remove(custom_mask)
    m2 = _MockModel()
    m2.blocks[0].forward = lambda *a, **k: None             # instance-level forward override on the block
    h2 = M.install_g28a2_causal(m2)
    assert h2.report["blocks"] == ["blocks.2"] and "instance-level" in h2.report["skipped"][0]["reason"], h2.report
    h2.uninstall()
    m3 = _MockModel()
    h3 = M.install_g28a2_causal(m3)
    b_copy = copy.copy(m3.blocks[0])                        # shares the live shim through the shallow dict copy
    shared = b_copy.__dict__["_get_block_causal_mask"]
    holder = nn.Module()
    holder.blk = b_copy
    h4 = M.install_g28a2_causal(holder)
    assert b_copy.__dict__["_get_block_causal_mask"] is not shared and shared.refs == 1
    h4.uninstall()
    assert "_get_block_causal_mask" not in b_copy.__dict__
    h3.uninstall()
    assert "_get_block_causal_mask" not in m3.blocks[0].__dict__


def test_v5_class_level_block_forward_and_mask_identity() -> None:
    orig_fwd = _MockBlock.__dict__["forward"]

    def foreign_forward(self, *a, **k):
        return orig_fwd(self, *a, **k)

    _MockBlock.forward = foreign_forward
    try:
        h = M.install_g28a2_causal(_MockModel())
        assert h.report["blocks"] == [] and "class-level replaced" in h.report["skipped"][0]["reason"], h.report
        h.uninstall()
    finally:
        _MockBlock.forward = orig_fwd
    orig_bcm = _MockBlock.__dict__["_get_block_causal_mask"]

    def make(flag):
        def fn(self, T, HW, device, *, n_prefix_tokens=0, kv_hw=None):
            return orig_bcm(self, T, HW, device, n_prefix_tokens=n_prefix_tokens, kv_hw=kv_hw) if flag else None
        return fn

    c_true, c_false = make(True), make(False)
    M.allow_block_mask_impl(c_true)
    try:
        assert M._mask_impl_ok(c_true, _MockBlock) and not M._mask_impl_ok(c_false, _MockBlock)
    finally:
        M._ALLOWED_MASK_FNS.remove(c_true)


def test_v4_staircase_raw_validator() -> None:
    for B, H in ((0, 2), (2, 0)):
        d = M.make_staircase_mask(2, 4, 2, 1)
        q = torch.zeros(B, H, d.shape[2], 8, dtype=torch.bfloat16)
        k = torch.zeros(B, H, d.shape[3], 8, dtype=torch.bfloat16)
        try:
            M._check_stair_geometry(q, k, k, d.T, d.HW, d.khw, d.R)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def cpu_pytest(a: Any) -> dict[str, Any]:
    import pytest

    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__).resolve())])
    assert rc == 0, rc
    return {"pytest_rc": int(rc)}


# =====================================================================================================================
# GPU: attention
# =====================================================================================================================

ATTN_GEOMS = [
    # (B, H, D, T, HW, khw, R, dtype)
    (2, 8, 128, 16, 1024, 256, 8, torch.bfloat16),        # 512:16 production geometry (mbs 2)
    (1, 8, 128, 16, 4096, 1024, 8, torch.bfloat16),       # 1024:16 production geometry (mbs 1)
    (2, 4, 128, 3, 576, 144, 8, torch.bfloat16),          # 384^2-like: frame edges off 128-tiles, with prefix
    (2, 4, 128, 3, 576, 144, 0, torch.bfloat16),          # ... without prefix
    (1, 2, 128, 2, 200, 50, 5, torch.float16),            # odd sizes, fp16
    (3, 2, 64, 4, 130, 130, 3, torch.bfloat16),           # dense KV (khw == HW), D = 64
    (1, 2, 128, 1, 256, 64, 8, torch.bfloat16),           # T = 1 (single group)
    (2, 6, 128, 5, 333, 81, 1, torch.float16),
]


def _attn_case(B, H, D, T, HW, khw, R, dtype, seed=0, autocast_fp32=False):
    dev = torch.device("cuda", 0)
    desc = M.make_staircase_mask(T, HW, khw, R)
    Lq, Lkv = desc.shape[2], desc.shape[3]
    g = torch.Generator(device=dev).manual_seed(seed)
    in_dt = torch.float32 if autocast_fp32 else dtype
    q = torch.randn(B, Lq, H, D, device=dev, generator=g).to(in_dt).transpose(1, 2).requires_grad_(True)
    k = torch.randn(B, Lkv, H, D, device=dev, generator=g).to(in_dt).transpose(1, 2).requires_grad_(True)
    v = torch.randn(B, Lkv, H, D, device=dev, generator=g).to(in_dt).transpose(1, 2).requires_grad_(True)
    go = torch.randn(B, Lq, H, D, device=dev, generator=g).to(dtype).transpose(1, 2)
    m2d = M.dense_block_causal_mask(desc, dev)

    def run(fn):
        q.grad = k.grad = v.grad = None
        ctx = torch.autocast("cuda", dtype=dtype) if autocast_fp32 else torch.autocast("cuda", enabled=False)
        with ctx:
            o = fn()
        o.backward(go.to(o.dtype))
        return [o.detach().float(), q.grad.float(), k.grad.float(), v.grad.float()], o.dtype

    M.reset_g28a2_stats()
    st, st_dt = run(lambda: M.staircase_attention(q, k, v, desc))
    stats = dict(M.G28A2_STATS)
    rf, rf_dt = run(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m2d))
    # FP32 reference on (b=0, h<=1) via the efficient backend (memory-bounded)
    hh = min(H, 2)
    qr = q.detach()[0:1, :hh].to(dtype).float().requires_grad_(True)
    kr = k.detach()[0:1, :hh].to(dtype).float().requires_grad_(True)
    vr = v.detach()[0:1, :hh].to(dtype).float().requires_grad_(True)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
        orf = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=m2d)
        orf.backward(go[0:1, :hh].float())
    gold = [orf.detach()[0], qr.grad[0], kr.grad[0], vr.grad[0]]
    names = ("out", "dq", "dk", "dv")
    r = {"geom": [B, H, D, T, HW, khw, R, str(dtype)], "autocast_fp32": autocast_fp32, "stats": stats,
         "out_dtype_match": st_dt == rf_dt,
         "finite": all(bool(torch.isfinite(x).all()) for x in st),
         "staircase_vs_fp32": {n: _rel(a[0, :hh], b) for n, a, b in zip(names, st, gold)},
         "masked_ref_vs_fp32": {n: _rel(a[0, :hh], b) for n, a, b in zip(names, rf, gold)},
         "staircase_vs_masked_ref": {n: _rel(a, b) for n, a, b in zip(names, st, rf)}}
    if dtype == torch.float16 and not autocast_fp32:
        # FP16 training -> exact dense fallback (per-frame FP16 dK/dV partials could overflow); FP16 inference -> op
        # same upstream call on both sides: output bitwise; grads to the upstream kernel's own (atomic) run-to-run floor
        r["fp16_train_fallback_bitwise"] = bool(torch.equal(st[0], rf[0])) and all(
            _rel(a_, b_)["cos"] > 0.999999 for a_, b_ in zip(st[1:], rf[1:]))
        M.reset_g28a2_stats()
        with torch.no_grad():
            o_inf = M.staircase_attention(q.detach(), k.detach(), v.detach(), desc).float()
        r["fp16_inference_op_hits"] = M.G28A2_STATS.get("stair_op_fwd", 0)
        r["fp16_inference_vs_masked_ref"] = _rel(o_inf, rf[0])
        r["ok"] = bool(r["finite"] and r["fp16_train_fallback_bitwise"] and stats.get("stair_fallback_direct") == 1
                       and r["fp16_inference_op_hits"] == 1 and r["fp16_inference_vs_masked_ref"]["cos"] > 0.99999)
        return r
    ok = r["finite"] and r["out_dtype_match"] and stats.get("stair_op_fwd") == 1 and stats.get("stair_op_bwd") == 1
    ok = ok and all(r["staircase_vs_masked_ref"][n]["cos"] > 0.99999 for n in names)   # whole batch / all heads
    for n in names:
        s_e, r_e = r["staircase_vs_fp32"][n]["rel_l2"], r["masked_ref_vs_fp32"][n]["rel_l2"]
        lim = (1.06 if n in ("out", "dq") else 1.45) * r_e + 2e-4     # dK/dV: FP32 sum of per-frame BF16 partials
        ok = ok and s_e <= lim
    r["ok"] = bool(ok)
    return r


def _attn_adversarial() -> dict[str, Any]:
    """fp16-with-grad / MATH-only sdpa_kernel / AVOID_RECOMPILE env -> exact dense fallback; stride-0 dout
    (.sum().backward()), misaligned operands and Lkv == 1 (T = HW = 1) through the staircase op; autocast leaves fp64."""
    dev = torch.device("cuda", 0)
    out: dict[str, Any] = {}

    def pair(d, q, k, v, go=None, aligned_ref=False):
        res = []
        # aligned_ref: the reference runs on aligned clones (torch's masked cuDNN SDPA returns wrong results for a
        # 2-byte-misaligned q, cos ~0.36 vs FP32 -- an upstream issue the staircase path does not have)
        qr, kr, vr = ((x.detach().clone().requires_grad_(True) for x in (q, k, v)) if aligned_ref else (q, k, v))
        for (a_, b_, c_), fn in (((q, k, v), lambda: M.staircase_attention(q, k, v, d)),
                                 ((qr, kr, vr), lambda: F.scaled_dot_product_attention(
                                     qr, kr, vr, attn_mask=M.dense_block_causal_mask(d, dev)))):
            for x in (a_, b_, c_):
                x.grad = None
            o = fn()
            (o.sum() if go is None else (o * go).sum()).backward()
            res.append([o.detach().float(), a_.grad.float(), b_.grad.float(), c_.grad.float()])
        return res

    d = M.make_staircase_mask(3, 96, 24, 5)
    mk = lambda L, dt: torch.randn(2, L, 2, 64, device=dev, dtype=dt).transpose(1, 2).requires_grad_(True)  # noqa: E731
    # fp16 + grad -> dense fallback (bitwise)
    q, k, v = mk(d.shape[2], torch.float16), mk(d.shape[3], torch.float16), mk(d.shape[3], torch.float16)
    M.reset_g28a2_stats()
    st, rf = pair(d, q, k, v)
    out["fp16_grad_fallback"] = {"bitwise": all(torch.equal(x, y) for x, y in zip(st, rf)),
                                 "stats": dict(M.G28A2_STATS)}
    out["fp16_grad_fallback"]["ok"] = out["fp16_grad_fallback"]["bitwise"] and \
        M.G28A2_STATS.get("stair_fallback_direct") == 1
    # bf16 .sum().backward(): stride-0 grad_output into raw cuDNN bwd
    q, k, v = mk(d.shape[2], torch.bfloat16), mk(d.shape[3], torch.bfloat16), mk(d.shape[3], torch.bfloat16)
    M.reset_g28a2_stats()
    st, rf = pair(d, q, k, v)
    out["stride0_dout"] = {n: _rel(x, y) for n, x, y in zip(("out", "dq", "dk", "dv"), st, rf)}
    out["stride0_dout"]["ok"] = all(out["stride0_dout"][n]["cos"] > 0.9999 for n in ("out", "dq", "dk", "dv")) \
        and M.G28A2_STATS.get("stair_op_bwd") == 1
    # misaligned operands (2-byte offset storage)
    buf = torch.randn(2 * d.shape[2] * 2 * 64 + 1, device=dev, dtype=torch.bfloat16)
    qm = buf[1:].view(2, d.shape[2], 2, 64).transpose(1, 2).detach().requires_grad_(True)
    km, vm = mk(d.shape[3], torch.bfloat16), mk(d.shape[3], torch.bfloat16)
    M.reset_g28a2_stats()
    st, rf = pair(d, qm, km, vm, go=torch.randn(2, 2, d.shape[2], 64, device=dev, dtype=torch.bfloat16),
                  aligned_ref=True)
    out["misaligned_q"] = {n: _rel(x, y) for n, x, y in zip(("out", "dq", "dk", "dv"), st, rf)}
    out["misaligned_q"]["stats"] = dict(M.G28A2_STATS)
    out["misaligned_q"]["q_data_ptr_mod16"] = int(qm.data_ptr() % 16)
    out["misaligned_q"]["ok"] = all(out["misaligned_q"][n]["cos"] > 0.9999 for n in ("out", "dq", "dk", "dv")) \
        and M.G28A2_STATS.get("stair_op_fwd") == 1
    # Lq == Lkv == 1 (T = HW = khw = 1, R = 0): cuDNN rejects s_q == s_kv == 1 -> exact dense fallback
    d1 = M.make_staircase_mask(1, 1, 1, 0)
    q1, k1, v1 = mk(1, torch.bfloat16), mk(1, torch.bfloat16), mk(1, torch.bfloat16)
    M.reset_g28a2_stats()
    st, rf = pair(d1, q1, k1, v1, go=torch.randn(2, 2, 1, 64, device=dev, dtype=torch.bfloat16))
    out["lq1_lkv1_fallback"] = {"bitwise": all(torch.equal(x, y) for x, y in zip(st, rf)), "stats": dict(M.G28A2_STATS)}
    out["lq1_lkv1_fallback"]["ok"] = out["lq1_lkv1_fallback"]["bitwise"] and \
        M.G28A2_STATS.get("stair_fallback_direct") == 1
    # Lkv == 1 with Lq == 2 (T = 1, HW = 2, khw = 1): single group through the op, no sum kernel
    d2 = M.make_staircase_mask(1, 2, 1, 0)
    q2, k2, v2 = mk(2, torch.bfloat16), mk(1, torch.bfloat16), mk(1, torch.bfloat16)
    M.reset_g28a2_stats()
    st, rf = pair(d2, q2, k2, v2, go=torch.randn(2, 2, 2, 64, device=dev, dtype=torch.bfloat16))
    out["lkv1"] = {"max_abs": [float((x - y).abs().max()) for x, y in zip(st, rf)], "stats": dict(M.G28A2_STATS)}
    out["lkv1"]["ok"] = max(out["lkv1"]["max_abs"]) < 3e-2 and M.G28A2_STATS.get("stair_op_bwd") == 1
    # backend selection is honoured: MATH-only sdpa_kernel and TORCH_CUDNN_SDPA_AVOID_RECOMPILE=1 -> dense fallback
    q, k, v = mk(d.shape[2], torch.bfloat16), mk(d.shape[3], torch.bfloat16), mk(d.shape[3], torch.bfloat16)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        el_math = M.staircase_eligible(q, k, v, d)
    os.environ["TORCH_CUDNN_SDPA_AVOID_RECOMPILE"] = "1"
    try:
        el_env = M.staircase_eligible(q, k, v, d)
    finally:
        os.environ.pop("TORCH_CUDNN_SDPA_AVOID_RECOMPILE", None)
    SB = torch.nn.attention.SDPBackend
    with torch.nn.attention.sdpa_kernel([SB.MATH, SB.CUDNN_ATTENTION], set_priority=True):
        el_prio_math = M.staircase_eligible(q, k, v, d)
    with torch.nn.attention.sdpa_kernel([SB.EFFICIENT_ATTENTION, SB.CUDNN_ATTENTION], set_priority=True):
        el_prio_eff = M.staircase_eligible(q, k, v, d)
    with torch.nn.attention.sdpa_kernel([SB.CUDNN_ATTENTION, SB.MATH], set_priority=True):
        el_prio_cudnn = M.staircase_eligible(q, k, v, d)
    out["backend_honoured"] = {"math_only_eligible": el_math, "avoid_recompile_eligible": el_env,
                               "priority_math_first_eligible": el_prio_math, "priority_eff_first_eligible": el_prio_eff,
                               "priority_cudnn_first_eligible": el_prio_cudnn,
                               "default_eligible": M.staircase_eligible(q, k, v, d)}
    out["backend_honoured"]["ok"] = ((not el_math) and (not el_env) and (not el_prio_math) and (not el_prio_eff)
                                     and el_prio_cudnn and out["backend_honoured"]["default_eligible"])
    # autocast casts per operand only (fp64 companions untouched)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a3 = M._autocast_like_sdpa(torch.randn(2, device=dev), torch.randn(2, device=dev, dtype=torch.float64),
                                   torch.randn(2, device=dev, dtype=torch.float16))
    out["autocast_per_operand"] = {"dtypes": [str(x.dtype) for x in a3]}
    out["autocast_per_operand"]["ok"] = out["autocast_per_operand"]["dtypes"] == ["torch.bfloat16", "torch.float64",
                                                                                   "torch.bfloat16"]
    return out


def attn(a: Any) -> dict[str, Any]:
    res: dict[str, Any] = {"cases": []}
    for geo in ATTN_GEOMS:
        res["cases"].append(_attn_case(*geo))
        torch.cuda.empty_cache()
    res["cases"].append(_attn_case(2, 4, 128, 3, 576, 144, 8, torch.bfloat16, autocast_fp32=True))
    # ineligible inputs -> exact dense path (fp32 without autocast, GQA-shaped K, wrong Lkv)
    dev = torch.device("cuda", 0)
    d = M.make_staircase_mask(3, 64, 16, 2)
    q = torch.randn(1, 2, d.shape[2], 64, device=dev)
    k = torch.randn(1, 2, d.shape[3], 64, device=dev)
    M.reset_g28a2_stats()
    o = M.staircase_attention(q, k, k, d)
    ref = F.scaled_dot_product_attention(q, k, k, attn_mask=M.dense_block_causal_mask(d, dev))
    res["fallback_fp32"] = {"bitwise": bool(torch.equal(o, ref)), "stats": dict(M.G28A2_STATS)}
    k1 = torch.randn(1, 1, d.shape[3], 64, device=dev, dtype=torch.bfloat16)
    res["fallback_gqa_shape"] = {"eligible": M.staircase_eligible(q.bfloat16(), k1, k1, d)}
    k_bad = torch.randn(1, 2, d.shape[3] + 1, 64, device=dev, dtype=torch.bfloat16)
    res["fallback_wrong_lkv"] = {"eligible": M.staircase_eligible(q.bfloat16(), k_bad, k_bad, d)}
    res["adversarial"] = _attn_adversarial()
    res["all_ok"] = (all(c["ok"] for c in res["cases"]) and res["fallback_fp32"]["bitwise"]
                     and not res["fallback_gqa_shape"]["eligible"] and not res["fallback_wrong_lkv"]["eligible"]
                     and all(v["ok"] for v in res["adversarial"].values()))
    print("[g28a2] attn", json.dumps({"all_ok": res["all_ok"], "adversarial": res["adversarial"], "cases": [
        (c["geom"], c["ok"], {n: round(c["staircase_vs_fp32"][n]["rel_l2"], 6) for n in c["staircase_vs_fp32"]},
         {n: round(c["masked_ref_vs_fp32"][n]["rel_l2"], 6) for n in c["masked_ref_vs_fp32"]})
        for c in res["cases"]]}), flush=True)
    assert res["all_ok"], "attn parity gate failed"
    return res


# =====================================================================================================================
# GPU: Self-KD
# =====================================================================================================================

def _kd_make(S, T, mbs, K=1, feat=True, seed=0, adversarial=False, t_res=None, y_dtype=torch.bfloat16,
             s_dtype=torch.bfloat16, ig_k=False, feat_d=2048):
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(seed)
    L = torch.randn((mbs, T, K, S, S), device=dev, generator=g)
    y = (L > 0.6745)
    t = 3.0 * (L - 0.6745) + 0.5 * torch.randn(L.shape, device=dev, generator=g)
    s = (t + 0.7 * torch.randn(L.shape, device=dev, generator=g)).to(s_dtype)
    yv = y.to(y_dtype) if y_dtype != torch.bool else y
    s_occ = torch.randn((mbs, T, K), device=dev, generator=g)
    t_occ = 2.0 + torch.randn((mbs, T, K), device=dev, generator=g)
    kw: dict[str, Any] = {}
    if adversarial:
        yv = yv.clone()
        s = s.clone()
        t = t.clone()
        yv[:, min(2, T - 1)] = 0
        t_occ[:, min(2, T - 1)] = -3.0
        t[:, min(2, T - 1)] = -6.0
        s.view(-1)[::9973] = float("nan")
        t.view(-1)[5::7919] = float("inf")
        if y_dtype not in (torch.bool,):
            yv.view(-1)[11::104729] = 7
        ig = (torch.rand((mbs, T, K if ig_k else 1, S, S), device=dev, generator=g) < 0.05)
        kw["ignore_pixel_mask"] = ig
        kw["valid_frame_mask"] = torch.ones((mbs, T), device=dev)
        kw["valid_frame_mask"][0, min(3, T - 1)] = 0
        kw["sample_weights"] = torch.tensor([1.0] + [0.5] * (mbs - 1), device=dev)
        kw["unknown_void_frames"] = [[min(4, T - 1)]] + [[]] * (mbs - 1)
        if K > 1:
            kw["valid_objects"] = torch.ones((mbs, K), device=dev)
            kw["valid_objects"][0, K - 1] = 0
            kw["sample_weights"] = torch.rand((mbs, K), device=dev, generator=g) + 0.1
        t_occ[0, min(5, T - 1)] = float("nan")
    t_m = t.to(torch.bfloat16)
    if t_res is not None:
        t_m = F.interpolate(t_m.float().flatten(0, 2)[:, None], size=(t_res, t_res), mode="bilinear",
                            align_corners=False).view(mbs, T, K, t_res, t_res).to(torch.bfloat16)
    out = {"s": s.requires_grad_(True), "t": t_m, "y": yv, "s_occ": s_occ.requires_grad_(True), "t_occ": t_occ,
           "kw": kw}
    if feat:
        Hp = max(S // 16, 1)
        ft = torch.randn((mbs, T, Hp, Hp, feat_d), device=dev, generator=g, dtype=torch.float32)
        fs = (ft + 0.4 * torch.randn(ft.shape, device=dev, generator=g)).to(torch.bfloat16)
        if adversarial:
            fs = fs.clone()
            fs[0, 1, 0, 0, 5] = float("nan")
            ft[0, 1, 0, 1, :] = 0.0
            ft[0, 1, 0, 2, 7] = float("inf")
        out["s_ft"] = fs.requires_grad_(True)
        out["t_ft"] = ft.to(torch.bfloat16)
    return out


def _kd_call(fn, d, cfg, extra=None):
    for k in ("s", "s_occ", "s_ft"):
        if k in d and d[k].grad is not None:
            d[k].grad = None
    kw = dict(d["kw"])
    kw.update(extra or {})
    loss, m = fn(d["s"], d["t"], d["y"], cfg=cfg, student_occ_logits=d["s_occ"], teacher_occ_logits=d["t_occ"],
                 student_feat=d.get("s_ft"), teacher_feat=d.get("t_ft"), **kw)
    loss.backward()
    return loss, m


def _kd_compare(orig, fast, d, cfg, extra=None) -> dict[str, Any]:
    le, me = _kd_call(orig, d, cfg, extra)
    ge = {k: d[k].grad.float().clone() for k in ("s", "s_occ", "s_ft") if k in d and d[k].grad is not None}
    M.reset_g28a2_stats()
    lf, mf = _kd_call(fast, d, cfg, extra)
    stats = dict(M.G28A2_STATS)
    gf = {k: d[k].grad.float().clone() for k in ("s", "s_occ", "s_ft") if k in d and d[k].grad is not None}
    r: dict[str, Any] = {"loss_bitwise": bool(torch.equal(le.detach(), lf.detach())),
                         "loss": [float(le.detach()), float(lf.detach())],
                         "metrics_bitwise": {k: bool(torch.equal(me[k], mf[k])) for k in me}, "stats": stats,
                         "mask_active": bool(float(me["kd_denoms"][0]) > 0)}
    for k in ge:
        a, b = ge[k], gf[k]
        r[f"grad_{k}"] = {"bitwise": bool(torch.equal(a, b)), **_rel(b, a), "nonzero": float((a != 0).double().mean())}
    feat_ok = ("grad_s_ft" not in r) or r["grad_s_ft"]["bitwise"] or r["grad_s_ft"]["cos"] >= 0.9999999
    # mask / occ terms, gate fractions and denominators are bitwise; the feat cosine sums 2048-wide FP32 dot products
    # in a different (fixed) order than torch's reduce kernel -> kd_feat / kd_total to ~1e-7 relative.
    r["loss_rel_err"] = abs(r["loss"][0] - r["loss"][1]) / max(abs(r["loss"][0]), 1e-30)
    r["kd_feat_rel_err"] = float((me["kd_feat"].double() - mf["kd_feat"].double()).abs()
                                 / me["kd_feat"].double().abs().clamp_min(1e-30))
    exact_keys = [k for k in me if k not in ("kd_feat", "kd_total")]
    r["ok"] = bool(r["loss_rel_err"] <= 1e-6 and r["kd_feat_rel_err"] <= 1e-6
                   and all(r["metrics_bitwise"][k] for k in exact_keys)
                   and r.get("grad_s", {"bitwise": True})["bitwise"]
                   and r.get("grad_s_occ", {"bitwise": True})["bitwise"] and feat_ok
                   and stats.get("kd_fast") == 1)
    return r


def kd(a: Any) -> dict[str, Any]:
    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss
    fast = M.make_g28_compute_self_kd_loss(orig)
    base = dict(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.1)
    cfg = SKD.SelfKDConfig(**base)
    cases = {
        "512x16_mbs4_clean": (dict(S=512, T=16, mbs=4), cfg, {}),
        "512x16_mbs4_adversarial": (dict(S=512, T=16, mbs=4, adversarial=True), cfg, {}),
        "256x8_mbs2_K3_adv_igK": (dict(S=256, T=8, mbs=2, K=3, adversarial=True, ig_k=True), cfg, {}),
        "384x6_resized_teacher_boolY": (dict(S=384, T=6, mbs=2, t_res=256, y_dtype=torch.bool),
                                        SKD.SelfKDConfig(**{**base, "iou_ramp_lo": 0.0, "iou_ramp_hi": 0.5}), {}),
        "200x5_noband_nofeat": (dict(S=200, T=5, mbs=1, feat=False),
                                SKD.SelfKDConfig(**{**base, "occ_weight": 0.5, "feat_weight": 0.0,
                                                    "band_balance": False}), {}),
        "128x2_T2_fp32_student_uint8Y": (dict(S=128, T=2, mbs=3, s_dtype=torch.float32, y_dtype=torch.uint8), cfg,
                                         {}),
        "160x4_fp16_student_fp32Y_adv": (dict(S=160, T=4, mbs=2, s_dtype=torch.float16, y_dtype=torch.float32,
                                              adversarial=True), cfg, {}),
        "256x4_den_global_ws2": (dict(S=256, T=4, mbs=2), cfg,
                                 {"den_global": torch.tensor([3.0, 1.5, 2.0], dtype=torch.float64), "world_size": 2}),
        "256x4_world_size1": (dict(S=256, T=4, mbs=2), cfg, {"world_size": 1}),
        "256x4_all_empty_gt": (dict(S=256, T=4, mbs=2, y_dtype=torch.float32), cfg, {"_zero_y": True}),
        "64x2_singleton_B1_T2_K1": (dict(S=64, T=2, mbs=1), cfg, {}),
        "96x3_inference_teacher_gt_ignore": (dict(S=96, T=3, mbs=2, adversarial=True), cfg, {"_inference": True}),
        "128x3_bool_storage_255": (dict(S=128, T=3, mbs=2, y_dtype=torch.bool, adversarial=True), cfg,
                                   {"_bool255": True}),
        "128x3_neg_view_teacher": (dict(S=128, T=3, mbs=2), cfg, {"_neg_teacher": True}),
        "64x3_feat_D4096": (dict(S=64, T=3, mbs=2, feat_d=4096), cfg, {}),
        "16x3_feat_NTOK1_D4096_fp32student": (dict(S=16, T=3, mbs=2, feat_d=4096), cfg, {"_fp32_student_feat": True}),
        "64x3_feat_D2049_fallback": (dict(S=64, T=3, mbs=2, feat_d=2049), cfg, {"_expect_fallback": True}),
        "1x3_HW1_uint8_fallback": (dict(S=1, T=3, mbs=2, feat=False, y_dtype=torch.uint8), cfg,
                                   {"_expect_fallback": True}),
    }
    res: dict[str, Any] = {}
    for name, (mk, cf, extra) in cases.items():
        d = _kd_make(**mk)
        extra = dict(extra)
        expect_fb = extra.pop("_expect_fallback", False)
        if extra.pop("_zero_y", False):
            d["y"] = torch.zeros_like(d["y"])
        if extra.pop("_inference", False):
            with torch.inference_mode():
                d["t"] = d["t"].clone()
                d["y"] = d["y"].clone()
                d["t_ft"] = d["t_ft"].clone()
                d["kw"]["ignore_pixel_mask"] = d["kw"]["ignore_pixel_mask"].clone()
        if extra.pop("_bool255", False):               # bool storage holding byte 255 (torch reads it as True)
            for key in ("y",):
                u = d[key].view(torch.uint8).clone()
                u[u != 0] = 255
                d[key] = u.view(torch.bool)
            u = d["kw"]["ignore_pixel_mask"].view(torch.uint8).clone()
            u[u != 0] = 255
            d["kw"]["ignore_pixel_mask"] = u.view(torch.bool)
        if extra.pop("_fp32_student_feat", False):
            d["s_ft"] = d["s_ft"].detach().float().requires_grad_(True)
        if extra.pop("_neg_teacher", False):
            d["t"] = torch._neg_view(-d["t"])
        if "den_global" in extra:
            extra["den_global"] = extra["den_global"].cuda()
        extra.setdefault("sync_ddp_denoms", False)
        res[name] = _kd_compare(orig, fast, d, cf, extra)
        if expect_fb:
            res[name]["ok"] = bool(res[name]["loss_bitwise"] and res[name]["stats"].get("kd_fallback") == 1
                                   and res[name].get("grad_s", {"bitwise": True})["bitwise"])
        del d
        torch.cuda.empty_cache()
    # teacher feature buffer reused in place between forward and backward (static-buffer / CUDA-graph teachers)
    d = _kd_make(S=128, T=4, mbs=2)
    grads = {}
    for nm, fn_ in (("upstream", orig), ("g28a2", fast)):
        ht_buf = d["t_ft"].clone()
        d["s_ft"].grad = None
        d["s"].grad = None
        lv, _ = fn_(d["s"], d["t"], d["y"], cfg=cfg, student_occ_logits=d["s_occ"], teacher_occ_logits=d["t_occ"],
                    student_feat=d["s_ft"], teacher_feat=ht_buf, sync_ddp_denoms=False)
        ht_buf.add_(0.5)
        try:
            lv.backward()
            grads[nm] = d["s_ft"].grad.float().clone()
        except RuntimeError as e:
            grads[nm] = "ERR " + str(e)[:80]
    ok_ip = isinstance(grads["upstream"], torch.Tensor) and isinstance(grads["g28a2"], torch.Tensor) and \
        _rel(grads["g28a2"], grads["upstream"])["cos"] > 0.9999999
    res["teacher_feat_inplace_reuse"] = {"ok": bool(ok_ip), "upstream": str(type(grads["upstream"])),
                                         "g28a2": str(type(grads["g28a2"]))}
    del d
    # no-grad / eval: loss + metrics bitwise (forward-only specialisation, no backward coefficients)
    d = _kd_make(S=128, T=4, mbs=2, adversarial=True)
    with torch.no_grad():
        kw_ng = dict(cfg=cfg, student_occ_logits=d["s_occ"], teacher_occ_logits=d["t_occ"], student_feat=d["s_ft"],
                     teacher_feat=d["t_ft"], sync_ddp_denoms=False, **d["kw"])
        le_, me_ = orig(d["s"], d["t"], d["y"], **kw_ng)
        M.reset_g28a2_stats()
        lf_, mf_ = fast(d["s"], d["t"], d["y"], **kw_ng)
    res["no_grad_eval"] = {"loss_rel_err": abs(float(le_) - float(lf_)) / max(abs(float(le_)), 1e-30),
                           "metrics_bitwise": {k: bool(torch.equal(me_[k], mf_[k])) for k in me_},
                           "stats": dict(M.G28A2_STATS)}
    res["no_grad_eval"]["ok"] = bool(res["no_grad_eval"]["loss_rel_err"] <= 1e-6 and all(
        v for k, v in res["no_grad_eval"]["metrics_bitwise"].items() if k not in ("kd_feat", "kd_total"))
        and res["no_grad_eval"]["stats"].get("kd_fast") == 1)
    del d
    # ineligible -> exact reference (CPU tensors are covered by the CPU tests): T == 1, mask_weight 0
    d = _kd_make(S=64, T=1, mbs=2)
    res["T1_fallback"] = _kd_compare(orig, fast, d, cfg, {"sync_ddp_denoms": False})
    res["T1_fallback"]["ok"] = bool(res["T1_fallback"]["loss_bitwise"] and all(res["T1_fallback"]["metrics_bitwise"].values())
                                    and res["T1_fallback"]["stats"].get("kd_fallback") == 1)
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    res["mask_active_cases"] = sum(1 for v in res.values() if isinstance(v, dict) and v.get("mask_active"))
    print("[g28a2] kd", json.dumps({k: (v["ok"], v.get("loss_rel_err"), v.get("grad_s_ft", {}).get("cos"), v.get("mask_active"))
                                   for k, v in res.items() if isinstance(v, dict)}), flush=True)
    assert res["all_ok"], "kd parity gate failed"
    return res


# =====================================================================================================================
# GPU: opcheck + fullgraph compile
# =====================================================================================================================

def _kd_compile_matrix(SKD0: Any, fast0: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for feat_w in (0.0, 0.1):
        kcfg = SKD0.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1,
                                 feat_weight=feat_w, iou_ramp_lo=0.0)
        for kind in ("normal", "inference", "neg_view", "zerotensor"):
            for backend in ("eager", "aot_eager", "inductor"):
                if kind == "zerotensor" and backend == "inductor":
                    # the compiled REFERENCE itself hits an illegal address (inductor + ZeroTensor input): skipped,
                    # it would poison the CUDA context for every later case
                    out[f"feat{feat_w}_{kind}_{backend}"] = {"skipped": "upstream inductor illegal address", "ok": True}
                    continue
                kd0 = _kd_make(64, 4, 2)
                t_, y_, ft_ = kd0["t"], kd0["y"], kd0["t_ft"]
                if kind == "inference":
                    with torch.inference_mode():
                        t_, y_, ft_ = t_.clone(), y_.clone(), ft_.clone()
                elif kind == "neg_view":
                    t_ = torch._neg_view(-torch.cat([t_, t_], dim=1)[:, ::2])
                elif kind == "zerotensor":
                    t_ = torch._efficientzerotensor(t_.shape, dtype=t_.dtype, device=t_.device)
                rec: dict[str, Any] = {}
                for nm, fn_ in (("upstream", SKD0.compute_self_kd_loss), ("g28a2", fast0)):
                    def kdi(s_, tt, yy, so_, to_, hs_, ht_, fn_=fn_):
                        return fn_(s_, tt, yy, cfg=kcfg, student_occ_logits=so_, teacher_occ_logits=to_,
                                   student_feat=hs_, teacher_feat=ht_, sync_ddp_denoms=False)[0]
                    torch._dynamo.reset()
                    for kk in ("s", "s_occ", "s_ft"):
                        kd0[kk].grad = None
                    try:
                        lv = torch.compile(kdi, backend=backend, dynamic=False)(
                            kd0["s"], t_, y_, kd0["s_occ"], kd0["t_occ"], kd0["s_ft"], ft_)
                        lv.backward()
                        rec[nm] = {"loss": float(lv.detach()), "gs": kd0["s"].grad.float().clone()}
                    except Exception as e:  # noqa: BLE001
                        rec[nm] = {"error": type(e).__name__ + ": " + str(e).split(".")[0][:120]}
                up, g2 = rec["upstream"], rec["g28a2"]
                ok = ("error" in up) or ("error" not in g2 and abs(up["loss"] - g2["loss"]) <= 1e-6 * max(
                    abs(up["loss"]), 1e-12) and _rel(g2["gs"], up["gs"])["cos"] > 0.9999999)
                out[f"feat{feat_w}_{kind}_{backend}"] = {
                    "upstream": up.get("error", up.get("loss")), "g28a2": g2.get("error", g2.get("loss")), "ok": bool(ok)}
    return out


def opcheck(a: Any) -> dict[str, Any]:
    from torch.library import opcheck as _opcheck

    dev = torch.device("cuda", 0)
    res: dict[str, Any] = {}
    d = M.make_staircase_mask(3, 96, 24, 5)
    q = torch.randn(2, 2, d.shape[2], 64, device=dev, dtype=torch.bfloat16).requires_grad_(True)
    k = torch.randn(2, d.shape[3], 2, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    v = torch.randn(2, 2, d.shape[3], 64, device=dev, dtype=torch.bfloat16).requires_grad_(True)
    args = (q, k, v, d.T, d.HW, d.khw, d.R)
    res["staircase_attn_fwd"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.staircase_attn_fwd, args).items()}
    out, lse = torch.ops.g28a2.staircase_attn_fwd(*[x.detach() if isinstance(x, torch.Tensor) else x for x in args])
    dout = torch.randn_like(out)
    res["staircase_attn_bwd"] = {kk: str(vv) for kk, vv in _opcheck(
        torch.ops.g28a2.staircase_attn_bwd, (dout, q.detach(), k.detach(), v.detach(), out, lse, d.T, d.HW, d.khw,
                                             d.R)).items()}
    # Self-KD ops on a small real geometry (+ ignore plane broadcast over K)
    B, T, K, S = 2, 3, 2, 40
    s = torch.randn(B, T, K, S, S, device=dev, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randn(B, T, K, S, S, device=dev, dtype=torch.bfloat16)
    y = (torch.rand(B, T, K, S, S, device=dev) > 0.6).to(torch.uint8)
    ig = (torch.rand(B, T, 1, S, S, device=dev) > 0.9).to(torch.uint8)
    geo = [1, 1, 1, 0, 0, 1]                    # meta: t_t0, y_t0, i_t0, y_bool, ig_bool, backward coefficients
    fp = [0.5, 4.0, 0.25, 0.15, 0.85]
    res["kd_mask_fwd"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_mask_fwd,
                                                              (s, t, y, ig, geo, fp)).items()}
    gk = torch.randn(B * (T - 1) * K, 2, device=dev, dtype=torch.float64)
    ga = torch.randn((), device=dev)
    _st, _kl, _an, ptt0, code0 = torch.ops.g28a2.kd_mask_fwd(s.detach(), t, y, ig, geo, fp)
    res["kd_mask_bwd"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_mask_bwd,
                                                              (s.detach(), ptt0, code0, gk, ga, fp)).items()}
    # singleton frame count (Fn = 1): outputs must still not alias each other
    s1 = torch.randn(1, 2, 1, 24, 24, device=dev, dtype=torch.bfloat16, requires_grad=True)
    t1 = torch.randn(1, 2, 1, 24, 24, device=dev, dtype=torch.bfloat16)
    y1 = (torch.rand(1, 2, 1, 24, 24, device=dev) > 0.6).to(torch.uint8)
    geo1 = [1, 1, 0, 0, 0, 1]
    res["kd_mask_fwd_Fn1"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_mask_fwd,
                                                                  (s1, t1, y1, None, geo1, fp)).items()}
    hs1 = torch.randn(1, 2, 2, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ht1 = torch.randn(1, 2, 2, 2, 64, device=dev, dtype=torch.bfloat16)
    res["kd_feat_fwd_Fn1"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_feat_fwd, (hs1, ht1)).items()}
    hs = torch.randn(B, T, 3, 5, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ht = torch.randn(B, T, 3, 5, 256, device=dev, dtype=torch.bfloat16)
    res["kd_feat_fwd"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_feat_fwd, (hs, ht)).items()}
    gf = torch.randn(B * (T - 1), device=dev, dtype=torch.float64)
    res["kd_feat_bwd"] = {kk: str(vv) for kk, vv in _opcheck(torch.ops.g28a2.kd_feat_bwd,
                                                              (hs.detach(), ht, gf, ga)).items()}
    # no output aliases any input (fresh tensors) + exact fake strides were checked by opcheck's faketensor test
    o2 = torch.ops.g28a2.staircase_attn_fwd(q.detach(), k.detach(), v.detach(), d.T, d.HW, d.khw, d.R)
    res["no_alias"] = all(x.untyped_storage().data_ptr() not in {y_.untyped_storage().data_ptr() for y_ in (q, k, v)}
                          for x in o2)
    # fullgraph compile of the staircase path (descriptor in, custom op inside) == eager bitwise, 0 graph breaks
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()

    def f(q_, k_, v_):
        return M.staircase_attention(q_, k_, v_, d)

    cf = torch.compile(f, fullgraph=True, dynamic=False)
    qe, ke, ve = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    m2 = M.dense_block_causal_mask(d, dev)
    oe = F.scaled_dot_product_attention(qe, ke, ve, attn_mask=m2)        # compiled graphs take the exact dense path
    oe.float().square().sum().backward()
    qc, kc, vc = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    oc = cf(qc, kc, vc)
    oc.float().square().sum().backward()
    res["compile_fullgraph"] = {"note": "under torch.compile the router takes the exact dense-mask path (SDPA backend "
                                        "chosen at run time); compared bitwise to eager dense SDPA",
                                "out_bitwise": bool(torch.equal(oe, oc)),
                                "grads_bitwise": all(bool(torch.equal(x.grad, y_.grad))
                                                     for x, y_ in ((qe, qc), (ke, kc), (ve, vc))),
                                "graph_breaks": int(sum(counters["graph_break"].values()))}
    # raw-op device / dtype validation: CPU / wrong-dtype auxiliary tensors are rejected before any kernel launch
    def _rejects(fn):
        try:
            fn()
            return False
        except ValueError:
            return True

    res["raw_op_validation"] = {
        "stair_bwd_cpu_lse": _rejects(lambda: torch.ops.g28a2.staircase_attn_bwd(
            out, q.detach(), k.detach(), v.detach(), out, lse.cpu(), d.T, d.HW, d.khw, d.R)),
        "stair_bwd_fp16_dout": _rejects(lambda: torch.ops.g28a2.staircase_attn_bwd(
            out.half(), q.detach(), k.detach(), v.detach(), out, lse, d.T, d.HW, d.khw, d.R)),
        "kd_mask_cpu_teacher": _rejects(lambda: torch.ops.g28a2.kd_mask_fwd(s.detach(), t.cpu(), y, ig, geo, fp)),
        "kd_mask_int_label": _rejects(lambda: torch.ops.g28a2.kd_mask_fwd(s.detach(), t, y.int(), ig, geo, fp)),
        "kd_feat_cpu_teacher": _rejects(lambda: torch.ops.g28a2.kd_feat_fwd(hs.detach(), ht.cpu())),
    }
    # ZeroTensor upstream grads into the raw ops (autograd may hand them over): exact zeros, no crash
    zt = torch._efficientzerotensor(out.shape, dtype=out.dtype, device=dev)
    zq, zk, zv = torch.ops.g28a2.staircase_attn_bwd(zt, q.detach(), k.detach(), v.detach(), out, lse, d.T, d.HW,
                                                     d.khw, d.R)
    zds = torch.ops.g28a2.kd_mask_bwd(s.detach(), ptt0, code0,
                                      torch._efficientzerotensor(gk.shape, dtype=gk.dtype, device=dev),
                                      torch._efficientzerotensor((), dtype=torch.float32, device=dev), fp)
    res["zerotensor_grads"] = {"stair_all_zero": all(bool((x == 0).all()) for x in (zq, zk, zv)),
                               "kd_all_zero": bool((zds == 0).all())}
    # whole Self-KD drop-in under torch.compile(fullgraph=True): loss + metrics bitwise vs the eager drop-in
    from second_opt.vos import self_kd as SKD0

    fast0 = M.make_g28_compute_self_kd_loss(SKD0.compute_self_kd_loss)
    kcfg0 = SKD0.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.1)
    kd0 = _kd_make(128, 4, 2)

    def kdf(s_, t_, y_, so_, to_, hs_, ht_):
        l_, m_ = fast0(s_, t_, y_, cfg=kcfg0, student_occ_logits=so_, teacher_occ_logits=to_, student_feat=hs_,
                       teacher_feat=ht_, sync_ddp_denoms=False)
        return l_, m_["kd_mask"], m_["kd_feat"], m_["kd_denoms"]

    kargs = (kd0["s"], kd0["t"], kd0["y"], kd0["s_occ"], kd0["t_occ"], kd0["s_ft"], kd0["t_ft"])
    le_ = kdf(*kargs)
    le_[0].backward()
    ge_ = [kd0[kk].grad.clone() for kk in ("s", "s_occ", "s_ft")]
    for kk in ("s", "s_occ", "s_ft"):
        kd0[kk].grad = None
    torch._dynamo.reset()
    counters.clear()
    lc_ = torch.compile(kdf, fullgraph=True, dynamic=False)(*kargs)
    lc_[0].backward()
    gc_ = [kd0[kk].grad.clone() for kk in ("s", "s_occ", "s_ft")]
    res["kd_compile_fullgraph"] = {"outputs_bitwise": [bool(torch.equal(x, y_)) for x, y_ in zip(le_, lc_)],
                                   "grad_cos": [_rel(y_, x)["cos"] for x, y_ in zip(ge_, gc_)],
                                   "graph_breaks": int(sum(counters["graph_break"].values()))}
    # compiled Self-KD vs the compiled reference across backends, teacher kinds and feat on/off: the drop-in must
    # succeed wherever the reference succeeds, with the same loss (feat term to ~1e-6 relative)
    res["kd_compile_parity_matrix"] = _kd_compile_matrix(SKD0, fast0)
    # host-sync audit (torch.cuda.set_sync_debug_mode("error")) on the production staircase + fused Self-KD paths
    from second_opt.vos import self_kd as SKD

    fast = M.make_g28_compute_self_kd_loss(SKD.compute_self_kd_loss)
    kcfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.1)
    kdd = _kd_make(256, 8, 2)
    ds = M.make_staircase_mask(16, 1024, 256, 8)
    qs = torch.randn(2, ds.shape[2], 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    ks = torch.randn(2, ds.shape[3], 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    vs = torch.randn(2, ds.shape[3], 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
    sync_fns = (("staircase_fwd_bwd", lambda: M.staircase_attention(qs, ks, vs, ds).float().sum().backward()),
                ("fused_self_kd_fwd_bwd", lambda: _kd_call(fast, kdd, kcfg, {"sync_ddp_denoms": False})))
    for _n, fn in sync_fns:
        fn()
    torch.cuda.synchronize()
    res["host_sync_audit"] = {}
    for n, fn in sync_fns:
        torch.cuda.set_sync_debug_mode("error")
        try:
            fn()
            res["host_sync_audit"][n] = "no host sync"
        except RuntimeError as e:
            res["host_sync_audit"][n] = "SYNC: " + str(e)[:300]
        finally:
            torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    ok = all(all(vv == "SUCCESS" for vv in res[o].values()) for o in
             ("staircase_attn_fwd", "staircase_attn_bwd", "kd_mask_fwd", "kd_mask_bwd", "kd_feat_fwd", "kd_feat_bwd",
              "kd_mask_fwd_Fn1", "kd_feat_fwd_Fn1"))
    res["all_ok"] = bool(ok and res["no_alias"] and all(v == "no host sync" for v in res["host_sync_audit"].values())
                         and all(res["zerotensor_grads"].values()) and all(res["raw_op_validation"].values())
                         and all(res["kd_compile_fullgraph"]["outputs_bitwise"])
                         and min(res["kd_compile_fullgraph"]["grad_cos"]) > 0.9999999
                         and res["kd_compile_fullgraph"]["graph_breaks"] == 0
                         and all(v["ok"] for v in res["kd_compile_parity_matrix"].values())
                         and res["compile_fullgraph"]["out_bitwise"]
                         and res["compile_fullgraph"]["grads_bitwise"] and res["compile_fullgraph"]["graph_breaks"] == 0)
    print("[g28a2] opcheck", json.dumps(res), flush=True)
    assert res["all_ok"], "opcheck gate failed"
    return res


# =====================================================================================================================
# GPU: micro
# =====================================================================================================================

def _tms(fn, it=10, warm=3, gpu_only=False):
    """gpu_only: CUDA-event time with the CPU running ahead (a long sleep kernel first); else host wall time
    (perf_counter around fn + synchronize)."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    xs = []
    for _ in range(it):
        if gpu_only:
            torch.cuda._sleep(50_000_000)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            xs.append(e0.elapsed_time(e1))
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            xs.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(xs), 3)


def micro(a: Any) -> dict[str, Any]:
    dev = torch.device("cuda", 0)
    res: dict[str, Any] = {"attention_per_call": {}, "self_kd_per_call": {}}
    for S, mbs in ((512, 4), (1024, 2)):
        T, HW = 16, (S // 16) ** 2
        desc = M.make_staircase_mask(T, HW, HW // 4, 8)
        Lq, Lkv = desc.shape[2], desc.shape[3]
        q = torch.randn(mbs, Lq, 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        k = torch.randn(mbs, Lkv, 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        v = torch.randn(mbs, Lkv, 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2).requires_grad_(True)
        go = torch.randn(mbs, Lq, 8, 128, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        m2d = M.dense_block_causal_mask(desc, dev)
        row = {}
        for name, fn in (("ufv3_dense_mask_cudnn", lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m2d)),
                         ("staircase", lambda: M.staircase_attention(q, k, v, desc))):
            def fb(fn=fn):
                q.grad = k.grad = v.grad = None
                fn().backward(go)
            row[name] = {"fwd_ms": _tms(fn), "fwd_bwd_ms": _tms(fb)}
        row["speedup_fwd_bwd_x"] = round(row["ufv3_dense_mask_cudnn"]["fwd_bwd_ms"] / row["staircase"]["fwd_bwd_ms"], 2)
        res["attention_per_call"][f"{S}x{T}_mbs{mbs}"] = row
        del q, k, v, go, m2d
        torch.cuda.empty_cache()
    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss
    fast = M.make_g28_compute_self_kd_loss(orig)
    cfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.1)
    for S, T, mbs in ((512, 16, 4), (1024, 16, 2)):
        d = _kd_make(S, T, mbs)
        ex = {"sync_ddp_denoms": False}
        row = {"eager_wall_ms": _tms(lambda: _kd_call(orig, d, cfg, ex)),
               "fused_wall_ms": _tms(lambda: _kd_call(fast, d, cfg, ex)),
               "eager_gpu_ms": _tms(lambda: _kd_call(orig, d, cfg, ex), gpu_only=True),
               "fused_gpu_ms": _tms(lambda: _kd_call(fast, d, cfg, ex), gpu_only=True)}
        row["saved_gpu_ms_per_call"] = round(row["eager_gpu_ms"] - row["fused_gpu_ms"], 3)
        res["self_kd_per_call"][f"{S}x{T}_mbs{mbs}"] = row
        del d
        torch.cuda.empty_cache()
    print("[g28a2] micro", json.dumps(res), flush=True)
    return res


# =====================================================================================================================
# GPU: spills / PTX gates
# =====================================================================================================================

def spills_inner() -> None:
    """Compile every `_g28_` kernel specialisation the production + test paths use (int-arg divisibility classes)."""
    for geo in ATTN_GEOMS[2:]:
        _attn_case(*geo)
    from second_opt.vos import self_kd as SKD

    orig = SKD.compute_self_kd_loss
    fast = M.make_g28_compute_self_kd_loss(orig)
    cfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1, feat_weight=0.1)
    _attn_adversarial()
    for mk in (dict(S=64, T=3, mbs=2, feat_d=16), dict(S=64, T=3, mbs=2, feat_d=256), dict(S=64, T=3, mbs=2, feat_d=4096),
               dict(S=64, T=3, mbs=2, feat_d=4096, s_dtype=torch.float32), dict(S=64, T=2, mbs=1),
               dict(S=16, T=3, mbs=2, feat_d=4096, s_dtype=torch.float32), dict(S=16, T=2, mbs=1, feat_d=4096),
               dict(S=2, T=3, mbs=2, feat=False, y_dtype=torch.uint8),
               dict(S=2, T=3, mbs=2, feat=False, y_dtype=torch.bool, adversarial=True),
               dict(S=128, T=3, mbs=2, y_dtype=torch.bool, adversarial=True)):
        d = _kd_make(**mk)
        if mk.get("s_dtype") == torch.float32:
            d["s_ft"] = d["s_ft"].detach().float().requires_grad_(True)
        _kd_call(fast, d, cfg, {"sync_ddp_denoms": False})
    with torch.no_grad():                               # STORE_BWD=False forward specialisations (eval / no-grad)
        for mk in (dict(S=64, T=3, mbs=2), dict(S=64, T=3, mbs=2, y_dtype=torch.bool, adversarial=True)):
            d = _kd_make(**mk)
            fast(d["s"], d["t"], d["y"], cfg=cfg, student_occ_logits=d["s_occ"], teacher_occ_logits=d["t_occ"],
                 student_feat=d["s_ft"], teacher_feat=d["t_ft"], sync_ddp_denoms=False, **d["kw"])
    for mk in (dict(S=512, T=16, mbs=2), dict(S=256, T=8, mbs=2, K=3, adversarial=True, ig_k=True),
               dict(S=200, T=5, mbs=1, adversarial=True), dict(S=128, T=2, mbs=3, s_dtype=torch.float32,
                                                              y_dtype=torch.uint8),
               dict(S=160, T=4, mbs=2, s_dtype=torch.float16, y_dtype=torch.float32, adversarial=True),
               dict(S=384, T=6, mbs=2, t_res=256, y_dtype=torch.bool)):
        d = _kd_make(**mk)
        _kd_call(fast, d, cfg, {"sync_ddp_denoms": False})
    torch.cuda.synchronize()
    print("[g28a2] spills_inner stats", json.dumps(M.G28A2_STATS), flush=True)


def spills(a: Any) -> dict[str, Any]:
    import glob
    import re
    from concurrent.futures import ThreadPoolExecutor

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = SCRATCH / f"spills_{os.getpid()}"
    tdir = root / "triton"
    tdir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "spills_inner"], env=env, check=True,
                   timeout=3600, stdin=subprocess.DEVNULL)
    ptxs = sorted(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    atom_re = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][\w$]*\s+)?(?:atom|red)\.", re.M)
    div64_re = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][\w$]*\s+)?(?:div|rem)\.(?:s|u)64\b", re.M)

    def one(ptx: str) -> dict[str, Any] | None:
        txt = Path(ptx).read_text()
        name = re.search(r"\.entry\s+(\w+)", txt).group(1)
        if not name.startswith("_g28_"):
            return None
        st = {tag: ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=str(root))
              for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        meta = json.loads(Path(ptx).with_suffix(".json").read_text())
        return {"kernel": name, "ptx": str(Path(ptx).relative_to(tdir)), "regs": max(v[0] for v in st.values()),
                "worst_bytes": max(max(v[1:]) for v in st.values()), "stats": st, "barriers": len(scan(txt)),
                "atomics": len(atom_re.findall(txt)), "div64": len(div64_re.findall(txt)),
                "smem": meta.get("shared", 0), "constants": str(meta.get("constants", ""))[:300]}

    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, ptxs) if r is not None]
    per_kernel: dict[str, int] = {}
    for r in rows:
        per_kernel[r["kernel"]] = per_kernel.get(r["kernel"], 0) + 1
    if PTX_DIR.exists():
        shutil.rmtree(PTX_DIR)
    PTX_DIR.mkdir(parents=True)
    for r in rows:
        src = tdir / r["ptx"]
        dst = PTX_DIR / (r["kernel"] + "__" + src.parent.name[:16] + ".ptx")
        shutil.copy2(src, dst)
        shutil.copy2(src.with_suffix(".json"), dst.with_suffix(".json"))
    expected = {"_g28_kd_mask_fwd_kernel", "_g28_kd_mask_bwd_kernel", "_g28_kd_feat_fwd_kernel",
                "_g28_kd_feat_bwd_kernel", "_g28_stair_dkv_sum_kernel"}
    res = {"kernels": rows, "n_specialisations": len(rows), "per_kernel": per_kernel, "saved_ptx_dir": str(PTX_DIR),
           "spill_free": all(r["worst_bytes"] == 0 for r in rows),
           "divergent_barrier_free": all(r["barriers"] == 0 for r in rows),
           "atomic_free": all(r["atomics"] == 0 for r in rows), "div64_free": all(r["div64"] == 0 for r in rows),
           "max_smem": max(r["smem"] for r in rows), "max_regs": max(r["regs"] for r in rows),
           "all_kernels_covered": expected <= set(per_kernel)}
    res["smem_le_99KiB"] = res["max_smem"] <= 99 * 1024
    print("[g28a2] spills", json.dumps({k: v for k, v in res.items() if k != "kernels"}), flush=True)
    bad = [(r["kernel"], r["stats"], r["constants"]) for r in rows if r["worst_bytes"] != 0]
    assert not bad, f"spills: {bad}"
    assert res["divergent_barrier_free"] and res["atomic_free"] and res["div64_free"] and res["smem_le_99KiB"] \
        and res["all_kernels_covered"], res
    shutil.rmtree(root, ignore_errors=True)
    return res


# =====================================================================================================================
# GPU: 128M student helpers (gate / gradcos / e2e)
# =====================================================================================================================

def _student_env():
    sys.path.insert(0, "/home/catid/gb300_runs/alf_128m/cache/g28a_pilot")
    import run_g28a_finish as F_MOD                       # noqa: E402  (U-FV3-1 class shim = the dense reference)
    from second_opt.vos.models import VOSHybridBlock

    prev_bcm = VOSHybridBlock.__dict__["_get_block_causal_mask"]
    F_MOD._install_upstream_fv3_causal_asymkv_mask_fix()
    M.allow_block_mask_impl(VOSHybridBlock.__dict__["_get_block_causal_mask"])   # same U-FV3-1 semantics
    from gb300_speedup_lab.walnut_h4k4_lab import g20_phase9_live_kd_bridge as G20
    from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G23A
    from gb300_speedup_lab.walnut_h4k4_lab import g24_hyena64_tc_fft_sm103 as G24A1

    rel = G23A.install_g23_geometry_relax()
    G24A1.patch_g24_hyena64_tc_fft()

    def cleanup():
        G24A1.unpatch_g24_hyena64_tc_fft()
        rel()
        VOSHybridBlock._get_block_causal_mask = prev_bcm

    return G20, cleanup


def gradcos(a: Any) -> dict[str, Any]:
    G20, cleanup = _student_env()
    dev = torch.device("cuda", 0)
    try:
        S, T_s, mbs = a.img, a.T, a.mbs
        torch.manual_seed(0)
        fr = torch.randn((mbs, T_s, 3, S, S), device=dev, dtype=torch.bfloat16)
        pr = (torch.rand((mbs, 1, S, S), device=dev) > 0.75).to(torch.bfloat16)
        s_base, _ = G20.build_student_128m(dev, img=S, t_len=T_s, with_qm=True, sm103_stack=a.stack, seed=0)
        s_base.train(True)
        s_unit = G20.G20StudentUnit(s_base, d_teacher=2048).to(dev)

        def run():
            s_unit.zero_grad(set_to_none=True)
            torch.manual_seed(1)
            torch.cuda.manual_seed_all(1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = s_unit(fr, pr)
                loss = (out["mask_logits"].float().square().mean() + out["g20_feat_trunk"].float().square().mean()
                        + out["occ_logits"].float().square().mean())
            loss.backward()
            torch.cuda.synchronize()
            o = {k: v.detach().float().clone() for k, v in out.items() if isinstance(v, torch.Tensor)}
            g = {n: p.grad.detach().float().clone() for n, p in s_unit.named_parameters() if p.grad is not None}
            return o, g

        def cmp(oa, ga, ob, gb):
            num = sum(float((ga[n].double() * gb[n].double()).sum()) for n in ga)
            den = (sum(float(ga[n].double().square().sum()) for n in ga)
                   * sum(float(gb[n].double().square().sum()) for n in gb)) ** 0.5
            return {"outputs_cos": {k: round(_rel(ob[k], oa[k])["cos"], 7) for k in oa if k in ob},
                    "global_grad_cos": round(num / den, 7), "missing": sorted(set(ga) ^ set(gb)),
                    "bitwise_outputs": all(torch.equal(oa[k], ob[k]) for k in oa),
                    "bitwise_grads": all(torch.equal(ga[n], gb[n]) for n in ga)}

        o_ref, g_ref = run()
        o_ref2, g_ref2 = run()
        from second_opt.vos.attention_3d import FlashAttention3D as _FA

        orig_rs = _FA.__dict__["_run_sdpa"]

        gold_dtypes: set[str] = set()

        def gold_rs(self, q, k, v, *, attn_mask=None, is_causal=False):
            with torch.autocast("cuda", enabled=False), \
                    torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=attn_mask,
                                                   is_causal=is_causal)
            gold_dtypes.add(str(o.dtype))
            return o.to(q.dtype)

        _FA._run_sdpa = gold_rs
        try:
            o_gold, g_gold = run()
        finally:
            _FA._run_sdpa = orig_rs
        M.reset_g28a2_stats()
        h = M.install_g28a2_causal(s_unit)
        o_st, g_st = run()
        stats = dict(M.G28A2_STATS)
        rep = h.uninstall()
        o_after, g_after = run()
        res = {"geometry": [S, T_s, mbs, a.stack], "ref_vs_ref_rerun": cmp(o_ref, g_ref, o_ref2, g_ref2),
               "ref_vs_fp32attn_gold": cmp(o_gold, g_gold, o_ref, g_ref),
               "staircase_vs_fp32attn_gold": cmp(o_gold, g_gold, o_st, g_st),
               "staircase_vs_ref": cmp(o_ref, g_ref, o_st, g_st),
               "after_uninstall_vs_ref": cmp(o_ref, g_ref, o_after, g_after), "stats": stats,
               "install": h.report, "uninstall": rep, "gold_attention_dtypes": sorted(gold_dtypes),
               "note": "upstream backward is not bitwise run-to-run (rerun floor); outputs are bitwise after uninstall"}
        gs, gr = res["staircase_vs_fp32attn_gold"], res["ref_vs_fp32attn_gold"]
        res["ok"] = bool(stats.get("stair_op_fwd", 0) >= 1 and stats.get("stair_fallback", 0) == 0
                         and res["gold_attention_dtypes"] == ["torch.float32"]
                         and res["after_uninstall_vs_ref"]["bitwise_outputs"]
                         and res["after_uninstall_vs_ref"]["global_grad_cos"]
                         >= res["ref_vs_ref_rerun"]["global_grad_cos"] - 1e-6
                         and gs["global_grad_cos"] >= gr["global_grad_cos"] - 5e-4
                         and min(gs["outputs_cos"].values()) >= min(gr["outputs_cos"].values()) - 2e-6)
        print("[g28a2] gradcos", json.dumps(res), flush=True)
        assert res["ok"], "gradcos gate failed"
        return res
    finally:
        cleanup()


def gate(a: Any) -> dict[str, Any]:
    """128M causal student (nvfp4) + regional compile + DDP(static_graph=True), G28 causal installed before DDP."""
    import torch.distributed as dist
    from torch._dynamo.utils import counters
    from torch.nn.parallel import DistributedDataParallel as DDP

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

    G20, cleanup = _student_env()
    dev = torch.device("cuda", 0)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    pg_up = False
    try:
        dist.init_process_group("nccl", rank=0, world_size=1, device_id=dev)
        pg_up = True
        S, T_s, mbs = a.img, a.T, a.mbs
        fr = torch.randn((mbs, T_s, 3, S, S), device=dev, dtype=torch.bfloat16)
        pr = (torch.rand((mbs, 1, S, S), device=dev) > 0.75).to(torch.bfloat16)
        s_base, _ = G20.build_student_128m(dev, img=S, t_len=T_s, with_qm=True, sm103_stack="nvfp4", seed=0)
        apply_regional_compile(s_base, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        s_base.train(True)
        s_unit = G20.G20StudentUnit(s_base, d_teacher=2048).to(dev)
        h = M.install_g28a2_causal(s_unit) if a.g28 else None
        ddp = DDP(s_unit, device_ids=[0], static_graph=True, find_unused_parameters=False)
        opt = torch.optim.AdamW([p for p in ddp.parameters() if p.requires_grad], lr=1e-5)
        torch._dynamo.reset()
        counters.clear()
        M.reset_g28a2_stats()
        losses = []

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(fr, pr)
                loss = sum(v.float().square().mean() for k, v in sorted(out.items())
                           if isinstance(v, torch.Tensor) and v.requires_grad)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        ug_warm = int(counters["stats"]["unique_graphs"])
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        ug_end = int(counters["stats"]["unique_graphs"])
        stats = dict(M.G28A2_STATS)
        # positive control: same grad mode / training step, batch B+1 -> new graphs must be counted (counter works)
        fr2 = torch.cat([fr, fr[:1]], dim=0)
        pr2 = torch.cat([pr, pr[:1]], dim=0)
        try:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out2 = ddp(fr2, pr2)
                l2 = sum(v.float().square().mean() for k, v in sorted(out2.items())
                         if isinstance(v, torch.Tensor) and v.requires_grad)
            l2.backward()
            torch.cuda.synchronize()
            pc_err = None
        except Exception as e:  # noqa: BLE001
            pc_err = repr(e)[:300]
        ug_pc = int(counters["stats"]["unique_graphs"])
        if h is not None:
            h.uninstall()
        res = {"geometry": [S, T_s, mbs], "graph_breaks": int(sum(counters["graph_break"].values())),
               "graph_break_reasons": {str(k)[:200]: v for k, v in counters["graph_break"].items()},
               "unique_graphs_warm": ug_warm, "recompiles_steady_state": ug_end - ug_warm,
               "positive_control_new_graphs": ug_pc - ug_end, "positive_control_error": pc_err,
               "losses_finite": all(map(lambda x: x == x and abs(x) < float("inf"), losses)), "losses": losses,
               "stats": stats, "ddp_static_graph": True, "g28": int(a.g28), "install": h.report if h else None}
        nb = len(h.report["blocks"]) if h else 0
        res["ok"] = bool(res["graph_breaks"] == 0 and res["recompiles_steady_state"] == 0 and res["losses_finite"]
                         and stats.get("stair_op_fwd", 0) == 7 * nb and stats.get("stair_op_bwd", 0) == 7 * nb
                         and (nb > 0 or not a.g28)
                         and stats.get("stair_fallback", 0) == 0 and res["positive_control_new_graphs"] > 0
                         and pc_err is None)
        print("[g28a2] gate", json.dumps(res), flush=True)
        assert res["ok"], "gate failed"
        return res
    finally:
        if pg_up:
            dist.destroy_process_group()
        cleanup()


def e2e(a: Any) -> dict[str, Any]:
    """Interleaved A/B of the full student step: A = U-FV3-1 dense mask + eager Self-KD, B = staircase + fused Self-KD
    (one process, same model / optimizer state; arms toggled by handles), optional G25-B1/B2 + G26-B + G27-A/C stack."""
    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as G3
    from second_opt.vos import self_kd as SKD
    from second_opt.vos.loss_kernels_q4_gen20d import VOSLossQ4Gen20D
    from second_opt.vos.train_vos import VOSLoss

    G20, cleanup = _student_env()
    dev = torch.device("cuda", 0)
    stack_handles: list[Any] = []
    try:
        S, T_s, mbs, ga = a.img, a.T, a.mbs, a.ga
        torch.manual_seed(0)
        fr = torch.randn((mbs, T_s, 3, S, S), device=dev, dtype=torch.bfloat16)
        pr = (torch.rand((mbs, 1, S, S), device=dev) > 0.75).to(torch.bfloat16)
        tg = (torch.rand((mbs, T_s, 1, S, S), device=dev) > 0.75).to(torch.float32)
        s_base, _ = G20.build_student_128m(dev, img=S, t_len=T_s, with_qm=True, sm103_stack="nvfp4", seed=0)
        stack_rep = {}
        if a.stack_all:
            from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_anchorcv_mfbank_sm103 as G25B2
            from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as G25B1
            from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_hyena_prefft_bwd_sm103 as G26B
            from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as G27A

            for nm, fn in (("g25b1", lambda: G25B1.install_g25b1(s_base)), ("g25b2", lambda: G25B2.install_g25b2(s_base)),
                           ("g26b", lambda: G26B.install_g26b()), ("g27a", lambda: G27A.install_g27a(s_base))):
                stack_handles.append(fn())
                stack_rep[nm] = "ok"
        apply_regional_compile(s_base, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        G3.compile_walnut_h4k4_g3_regions(s_base, cudagraphs=False, fullgraph=True)
        s_base.train(True)
        crit = VOSLossQ4Gen20D(VOSLoss().to(dev), device=dev).to(dev)
        s_unit = G20.G20StudentUnit(s_base, d_teacher=2048).to(dev)
        opt_main = G3.build_walnut_h4k4_g3_optimizer(s_base)
        opt_proj = torch.optim.AdamW(list(s_unit.proj_trunk.parameters()) + list(s_unit.proj_dec.parameters()), lr=1e-3)
        if a.stack_all:
            from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as G27C

            stack_handles.append(G27C.install_g27c(s_unit, optimizer=opt_main))
            stack_rep["g27c"] = "ok"
        kd_comp = torch.compile(G20.g20_kd_parts, fullgraph=True, dynamic=False)
        Hp = S // 16
        t_dict = {
            "mask_logits": torch.randn((mbs, T_s, 1, S, S), device=dev, dtype=torch.bfloat16),
            "occ_logits": torch.randn((mbs, T_s, 1), device=dev, dtype=torch.float32),
            "pass1_mask_logits_s4": torch.randn((mbs, T_s, 1, S // 4, S // 4), device=dev, dtype=torch.bfloat16),
            "aux_mask_logits": [torch.randn((mbs, T_s, 1, Hp, Hp), device=dev, dtype=torch.bfloat16) for _ in range(2)],
            "feat_trunk": torch.randn((mbs, T_s, Hp, Hp, 2048), device=dev, dtype=torch.bfloat16),
            "feat_dec": torch.randn((mbs, T_s, Hp, Hp, 2048), device=dev, dtype=torch.bfloat16),
        }
        w_kd = torch.tensor([0.5, 0.1, 0.1, 0.1, 0.05, 0.1, 0.25, 0.5], device=dev, dtype=torch.float32)
        skd_cfg = SKD.SelfKDConfig(weight=0.5, teacher_ckpt="dummy.pt", mask_weight=1.0, occ_weight=0.1,
                                   feat_weight=0.1, iou_ramp_lo=0.0)

        def loss_fn(sout):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _ = crit(sout["mask_logits"], tg, occ_logits=sout.get("occ_logits"),
                             aux_mask_logits=sout.get("aux_mask_logits"),
                             pass1_mask_logits_s4=sout.get("pass1_mask_logits_s4"), return_metrics=False)
            s_pre = t_pre = torch.zeros_like(sout["occ_logits"], dtype=torch.float32)
            s_aux = list(sout.get("aux_mask_logits") or [])
            nums, dens = kd_comp(sout["mask_logits"], t_dict["mask_logits"], sout["occ_logits"], t_dict["occ_logits"],
                                 s_pre, t_pre, sout.get("pass1_mask_logits_s4"), t_dict["pass1_mask_logits_s4"], s_aux,
                                 t_dict["aux_mask_logits"][: len(s_aux)], sout["g20_feat_trunk"], t_dict["feat_trunk"],
                                 sout["g20_feat_dec"], t_dict["feat_dec"], w_kd, None, None, None, None)
            l_kd, _ = G20.g20_kd_finalize(nums, G20.g20_global_denoms(dens, sync_ddp=False), w_kd)
            l_skd, _ = SKD.compute_self_kd_loss(sout["mask_logits"], t_dict["mask_logits"], tg, cfg=skd_cfg,
                                                student_occ_logits=sout["occ_logits"],
                                                teacher_occ_logits=t_dict["occ_logits"],
                                                student_feat=sout["g20_feat_trunk"], teacher_feat=t_dict["feat_trunk"],
                                                sync_ddp_denoms=False)
            return lg.float() + l_kd + 0.5 * l_skd

        def one_step():
            opt_main.zero_grad(set_to_none=True)
            opt_proj.zero_grad(set_to_none=True)
            for _g in range(ga):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sout = s_unit(fr, pr)
                (loss_fn(sout) / float(ga)).backward()
            opt_main.step()
            opt_proj.step()

        def measure(n):
            ts = []
            for _ in range(n):
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                one_step()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
            return ts

        arms = {"A_dense_eagerKD": [], "B_g28a2": []}
        peaks = {}
        stats_b: dict[str, int] = {}
        for rnd in range(a.rounds):
            for arm in (("A_dense_eagerKD", "B_g28a2") if rnd % 2 == 0 else ("B_g28a2", "A_dense_eagerKD")):
                hh = M.install_g28a2(s_unit) if arm == "B_g28a2" else None
                try:
                    measure(a.warmup)
                    torch.cuda.reset_peak_memory_stats()
                    M.reset_g28a2_stats()
                    arms[arm] += measure(a.steps)
                    peaks[arm] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                    if arm == "B_g28a2":
                        stats_b = dict(M.G28A2_STATS)
                finally:
                    if hh is not None:
                        hh.uninstall()
        med = {k: round(statistics.median(v), 2) for k, v in arms.items()}
        res = {"geometry": {"img": S, "T": T_s, "mbs": mbs, "ga": ga}, "stack_all": bool(a.stack_all),
               "stack": stack_rep, "step_ms_median": med, "step_ms_all": {k: [round(x, 2) for x in v] for k, v in arms.items()},
               "saved_step_ms": round(med["A_dense_eagerKD"] - med["B_g28a2"], 2),
               "saved_pct": round(100.0 * (med["A_dense_eagerKD"] - med["B_g28a2"]) / med["A_dense_eagerKD"], 2),
               "peak_alloc_GB": peaks, "stats_B_last_round": stats_b}
        print("[g28a2] e2e", json.dumps(res), flush=True)
        return res
    finally:
        for hh in reversed(stack_handles):
            hh.uninstall()
        cleanup()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("attn", "opcheck", "kd", "micro", "spills", "spills_inner", "gate", "gradcos",
                                     "e2e", "cpu_pytest"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=1)
    ap.add_argument("--stack", default="none")
    ap.add_argument("--stack-all", type=int, default=0)
    ap.add_argument("--g28", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "spills_inner":
        spills_inner()
        sys.exit(0)
    try:
        r = {"attn": attn, "opcheck": opcheck, "kd": kd, "micro": micro, "spills": spills, "gate": gate,
             "gradcos": gradcos, "e2e": e2e, "cpu_pytest": cpu_pytest}[a.mode](a)
    except BaseException:
        traceback.print_exc()
        raise
    if a.json:
        _write(a.json, a.key or a.mode, {"result": r})
    print(f"[g28a2] {a.mode} done", flush=True)
