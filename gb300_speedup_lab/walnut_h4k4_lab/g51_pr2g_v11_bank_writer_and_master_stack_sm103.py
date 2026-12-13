"""G51-PR2G-V11-BankWriter-And-MasterStack-SM103 v2.

Acquire after Walnut, before regional compile or DDP. Hold the lease through
backward and step. Run --bench under the guarded GPU1 lock. The paired replay
uses synthetic resident clips, fresh weights and the v302 model/optimizer specs.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import replace
from functools import wraps
from pathlib import Path
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_REPO = _MODULE.parents[2]
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2g_src/src"
_WORK = _ROOT / "cache/tmp_g51"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g51_pr2g_v11_bank_writer_master_stack_gb300_bench.json"
_WAVE = "G51-PR2G-V11-BankWriter-And-MasterStack-SM103"
_VERSION = "v2"
_COMMIT = "b79454a4af5d32d8a9e78f698e3ef5d7fd179474"
_ARMS = ("a0_control", "a1b_pos_bank")
_SPECS = {a: f"pr2g_screen4k_v302_{a}.json" for a in _ARMS}
_VARIANTS = ("bare", "g51", "g51_g46")


def _environment():
    _WORK.mkdir(parents=True, exist_ok=True)
    for name, sub in (("TMPDIR", ""), ("TMP", ""), ("TEMP", ""), ("TRITON_HOME", ""),
                      ("XDG_CACHE_HOME", "cache"), ("CUDA_CACHE_PATH", "cuda"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("TRITON_CACHE_DIR", "triton"),
                      ("TORCHINDUCTOR_CACHE_DIR", "inductor")):
        os.environ[name] = str(_WORK / sub)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


if __name__ == "__main__":
    _environment()
    sys.path[:0] = [str(_SRC), str(_REPO)]

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor

from gb300_speedup_lab.walnut_h4k4_lab import g46_pr2f_g24_g26_trunk_stack_sm103 as g46

g35, g36, g37, g42, g45, g49 = g46.g35, g46.g36, g46.g37, g46.g42, g46.g45, g46.g49
bank = g46.bank
_HARNESS = g46._HARNESS
_DRM = ("pos_provisional_drm", "pos_drm_presence")


@triton.jit
def _support_kernel(X, Fraction, Finite, H, W):
    # One CTA per stride-16 cell. Counting bits is exact, including the
    # quarter-cell cutoff. Test finiteness before sigmoid can hide infinities.
    block = tl.program_id(0)
    row = block // (W // 16)
    lane = tl.arange(0, 256)
    idx = (row * 16 + lane // 16) * W + (block % (W // 16)) * 16 + lane % 16
    x = tl.load(X + idx)
    tl.store(Fraction + block, tl.sum((x > 0.0).to(tl.int32), 0) * (1.0 / 256.0))
    tl.store(Finite + block, tl.min((tl.abs(x) < float("inf")).to(tl.int32), 0))


def _support_meta(x):
    if x.ndim != 3 or x.dtype != torch.float32 or x.shape[1] % 16 or x.shape[2] % 16:
        raise ValueError("expected FP32 [frames, 16H, 16W]")
    shape = (x.shape[0], x.shape[1] // 16, x.shape[2] // 16)
    return x.new_empty(shape), x.new_empty(shape, dtype=torch.bool)


@torch.library.custom_op("g51_pr2g::support", mutates_args=())
def _support(x: Tensor) -> tuple[Tensor, Tensor]:
    frac, ok = _support_meta(x)
    if x.is_cuda and 0 < x.numel() < 2**31:
        with torch.cuda.device(x.device):
            _support_kernel[(frac.numel(),)](x.contiguous(), frac, ok, *x.shape[1:], num_warps=2)
        return frac, ok
    tiles = x.reshape(x.size(0), frac.size(1), 16, frac.size(2), 16)
    return (tiles > 0).float().mean((2, 4)), torch.isfinite(tiles).all((2, 4))


_support.register_fake(_support_meta)


@triton.jit
def _halo_kernel(Hard, P, Scores, Output, H, W, N):
    idx = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = idx % W
    y = (idx // W) % H
    inside = tl.full((128,), False, tl.int1)
    for dy in tl.static_range(-2, 3):
        for dx in tl.static_range(-2, 3):
            ok = (idx < N) & (y + dy >= 0) & (y + dy < H) & (x + dx >= 0) & (x + dx < W)
            inside = inside | (tl.load(Hard + idx + dy * W + dx, ok, 0.0) > 0.0)
    p = tl.load(P + idx, idx < N, 0.0)
    score = tl.load(Scores + idx, idx < N, 0.0)
    w = tl.maximum(1.0 - p, 0.0, propagate_nan=tl.PropagateNan.ALL) * (score > 0.30)
    w = w * tl.maximum(score, 0.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(Output + idx, tl.where(inside, 0.0, w), idx < N)


def _halo_meta(hard, p, scores):
    if p.ndim != 3 or any(x.shape != p.shape or x.device != p.device or x.dtype != torch.float32
                          for x in (hard, p, scores)):
        raise ValueError("halo requires three matching FP32 [frames, H, W] tensors")
    return p.new_empty(p.shape)


@torch.library.custom_op("g51_pr2g::halo", mutates_args=())
def _halo(hard: Tensor, p: Tensor, scores: Tensor) -> Tensor:
    out = _halo_meta(hard, p, scores)
    if p.is_cuda and 0 < p.numel() < 2**31:
        with torch.cuda.device(p.device):
            _halo_kernel[(triton.cdiv(p.numel(), 128),)](
                hard.contiguous(), p.contiguous(), scores.contiguous(), out, *p.shape[1:], p.numel(),
                num_warps=4, enable_fp_fusion=False)
        return out
    halo = F.max_pool2d((hard > 0).float(), 5, 1, 2) > 0
    return torch.where(halo, 0., (1 - p).clamp_min(0.) * (scores > .30) * scores.relu()).contiguous()


_halo.register_fake(_halo_meta)


@triton.jit
def _admit_kernel(Occ, IoU, Adm, Peak, Eligible, Support, Good, Tick, Recent, Long, Protect,
                  Quality, N, V11: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    m = i < N
    o = tl.load(Occ + i, m, 0.).to(tl.float64)
    u = tl.load(IoU + i, m, 0.).to(tl.float64)
    a = tl.load(Adm + i, m, 0.).to(tl.float64)
    peak = tl.load(Peak + i, m, -1.).to(tl.float64)
    support = tl.load(Support + i, m, 0).to(tl.int1)
    good = tl.load(Good + i, m, 0).to(tl.int1)
    tick = tl.load(Eligible + i, m, 0).to(tl.int1) & (~support | good)
    # The reference combines Python floats. Avoid FP32 literal rounding and FMA.
    q = tl.full((), .40, tl.float64) * o + tl.full((), .35, tl.float64) * u + .25 * a
    r = tick & support & (q >= tl.full((), .42, tl.float64)) & (peak >= tl.full((), .30, tl.float64))
    l = (q >= .50) & (peak >= tl.full((), .42, tl.float64))
    if V11:
        r &= (o >= tl.full((), .55, tl.float64)) & (u >= tl.full((), .40, tl.float64)) & (a >= tl.full((), .35, tl.float64))
        l &= (o >= tl.full((), .70, tl.float64)) & (u >= tl.full((), .55, tl.float64)) & (a >= .50)
    else:
        r &= o >= tl.full((), .48, tl.float64)
        l &= o >= tl.full((), .58, tl.float64)
    known = tick & support & (o >= tl.full((), .55, tl.float64)) & (peak >= tl.full((), .45, tl.float64))
    tl.store(Tick + i, tick, m)
    tl.store(Recent + i, r, m)
    tl.store(Long + i, r & l, m)
    tl.store(Protect + i, r | known, m)
    tl.store(Quality + i, q, m)


def _admit_meta(occ, iou, adm, peak, eligible, support, good, v11):
    for t in (occ, iou, adm, peak, eligible, support, good):
        if t.shape != occ.shape or t.device != occ.device:
            raise ValueError("inconsistent admission geometry")
    if any(x.dtype != torch.float32 for x in (occ, iou, adm, peak)) or any(
            x.dtype != torch.bool for x in (eligible, support, good)):
        raise TypeError("expected FP32 scores and boolean masks")
    return (*(eligible.new_empty(occ.shape) for _ in range(4)), occ.new_empty(occ.shape, dtype=torch.float64))


@torch.library.custom_op("g51_pr2g::admit", mutates_args=())
def _admit(occ: Tensor, iou: Tensor, adm: Tensor, peak: Tensor, eligible: Tensor, support: Tensor,
           good: Tensor, v11: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    inputs = (occ, iou, adm, peak, eligible, support, good)
    out = _admit_meta(*inputs, v11)
    if occ.is_cuda and 0 < occ.numel() < 2**31:
        with torch.cuda.device(occ.device):
            _admit_kernel[(triton.cdiv(occ.numel(), 128),)](
                *(x.contiguous() for x in inputs), *out, occ.numel(), v11, num_warps=4, enable_fp_fusion=False)
        return out
    o, u, a, s = (x.double() for x in inputs[:4])
    q = .40 * o + .35 * u + .25 * a
    tick = eligible & (~support | good)
    r = tick & support & (q >= .42) & (s >= .30)
    l = (q >= .50) & (s >= .42)
    if v11:
        r &= (o >= .55) & (u >= .40) & (a >= .35)
        l &= (o >= .70) & (u >= .55) & (a >= .50)
    else:
        r &= o >= .48
        l &= o >= .58
    protect = r | (tick & support & (o >= .55) & (s >= .45))
    return tuple(x.contiguous() for x in (tick, r, r & l, protect, q))


_admit.register_fake(_admit_meta)


def _mass(x):
    # Retain the scalar sum and GEMV reduction shapes. Batched reductions can
    # move borderline descriptors across a gate. No index depends on data.
    return torch.stack([row.sum() for row in x.flatten(0, 1)]).view(x.shape[:2])


def _project(w, z):
    return torch.stack([w[b, i] @ (z if z.ndim == 2 else z[b, i])
                        for b in range(w.shape[0]) for i in range(w.shape[1])]).view(*w.shape[:2], -1)


def _divide_rows(x, mass):
    # CUDA div by a Python scalar multiplies by a rounded FP32 reciprocal.
    # Tensor division uses a different rounding path. Retain the scalar
    # result on device, also for the two-component spatial centroid.
    denominator = mass[..., None]
    return x * denominator.reciprocal() if x.is_cuda else x / denominator


def _dot(x, y):
    return torch.stack([torch.dot(u, v) for u, v in zip(x, y)])


def _sim(x, vec):
    return torch.stack([mat @ v for mat, v in zip(x, vec)])


def _target(valid, cost):
    # A vacancy wins before cost is considered. argmin resolves ties by slot.
    return torch.where(valid, cost.float(), -torch.inf).argmin(1)


def _mask(valid, index, take):
    return (torch.arange(valid.size(1), device=valid.device) == index[:, None]) & take[:, None]


def _select(values, index):
    col = index[:, None]
    if values.ndim == 3:
        col = col.unsqueeze(-1).expand(-1, 1, values.size(-1))
    return values.gather(1, col).squeeze(1)


def _write(x, mask, value):
    if x.ndim == 3:
        mask = mask.unsqueeze(-1)
    x.copy_(torch.where(mask, value[:, None], x))


def _clear(s, kind, discard):
    fields = ("protos", "valid", "count", "age", "centroid") if kind == "prov_neg" else (
        "protos", "valid", "strength", "age")
    for field in fields:
        x = getattr(s, kind + "_" + field)
        x.masked_fill_(discard[..., None] if x.ndim == 3 else discard, 0)


def _age_and_cancel(s, pos, accept, ttl, decay, cancel):
    s.prov_neg_age.add_(s.prov_neg_valid)
    s.drm_age.add_(s.drm_valid)
    s.drm_strength.copy_(torch.where(s.drm_valid.any(1, keepdim=True), s.drm_strength * decay, s.drm_strength))
    for kind, expired in (("prov_neg", s.prov_neg_age > ttl), ("drm", s.drm_strength < .15)):
        valid = getattr(s, kind + "_valid")
        if valid.size(1):
            hit = _sim(getattr(s, kind + "_protos"), pos) >= cancel
            _clear(s, kind, valid & (expired | (accept[:, None] & hit)))


def _positives(s, pos, tick, recent, long, quality, gap):
    s.global_frame_step.add_(1)
    s.occ_streak.copy_(torch.where(recent, 0, s.occ_streak + tick))
    if s.recent_valid.size(1):
        for x, value in ((s.recent_protos, pos), (s.recent_qual, quality.float()),
                         (s.recent_step, s.global_frame_step), (s.recent_valid, recent)):
            shifted = torch.cat((x[:, 1:], value[:, None]), 1)
            x.copy_(torch.where(recent.view(-1, *([1] * (x.ndim - 1))), shifted, x))
    live = s.long_valid
    if not live.size(1):
        return
    last = s.long_step.masked_fill(~live, torch.iinfo(torch.int64).min).amax(1)
    gap_ok = ~live.any(1) | (s.global_frame_step - last >= gap)
    sim = _sim(s.long_protos, pos).masked_fill(~live, -torch.inf).amax(1)
    novelty = 1. - torch.where(live.any(1), sim, 0.).double()
    gram = torch.stack([x @ x.T for x in s.long_protos]).clamp(-1., 1.)
    gram.diagonal(dim1=1, dim2=2).fill_(-1.)
    utility = s.long_qual * (1. - gram.amax(2)).clamp_min(.05)
    slot = _target(live, utility)
    better = ~live.all(1) | (quality * novelty.clamp_min(.05) > _select(utility, slot))
    put = _mask(live, slot, long & gap_ok & (novelty >= .06) & better)
    _write(s.long_protos, put, pos)
    _write(s.long_step, put, s.global_frame_step)
    _write(s.long_qual, put, quality.float())
    live.logical_or_(put)


def _mine(s, neg, center, mine, pos, protect, anchors, valid, caps, confirmations):
    av, lv, cancel = caps
    memory = torch.cat((s.recent_protos, s.long_protos), 1)
    live = torch.cat((s.recent_valid, s.long_valid), 1)

    def safe(x):
        # Anchor cap is inclusive. Live temporal positives are strictly below
        # their cap, even when the current write displaced an earlier slot.
        ok = valid.any(1) & (~valid | (_sim(anchors, x) <= av)).all(1)
        if live.size(1):
            ok &= (~live | (_sim(memory, x) < lv)).all(1)
        return ok & ~(protect & (_dot(x, pos).double() >= cancel))

    mine = mine & safe(neg)
    dv = s.drm_valid
    if dv.size(1):
        sim = _sim(s.drm_protos, neg).masked_fill(~dv, -2.)
        peak, slot = sim.max(1)
        matched = mine & dv.any(1) & (peak.double() >= .84)
        blend = bank._safe_l2_norm_fp32(.8 * _select(s.drm_protos, slot) + .2 * neg)
        put = _mask(dv, slot, matched & safe(blend))
        _write(s.drm_protos, put, blend)
        strength = (_select(s.drm_strength, slot).double() + .25).clamp_max(1.).float()
        _write(s.drm_strength, put, strength)
        s.drm_age.masked_fill_(put, 0)
        # A vetoed blend cannot fall through to a new provisional slot.
        mine = mine & ~matched

    pv = s.prov_neg_valid
    sim = _sim(s.prov_neg_protos, neg)
    dist = (s.prov_neg_centroid - center[:, None]).norm(dim=-1)
    eligible = pv & (sim >= .76) & (dist <= .60)
    matched = eligible.any(1)
    slot = sim.masked_fill(~eligible, -2.).argmax(1)
    blend = bank._safe_l2_norm_fp32(.65 * _select(s.prov_neg_protos, slot) + .35 * neg)
    count = _select(s.prov_neg_count, slot) + 1
    centroid = .5 * _select(s.prov_neg_centroid, slot) + .5 * center
    update = mine & matched & safe(blend)
    if dv.size(1):
        promote = update & (count >= confirmations)
        dest = _mask(dv, _target(dv, s.drm_strength), promote)
        _write(s.drm_protos, dest, blend)
        s.drm_age.masked_fill_(dest, 0)
        s.drm_strength.masked_fill_(dest, 1.)
        dv.logical_or_(dest)
        _clear(s, "prov_neg", _mask(pv, slot, promote))
        update = update & ~promote
    hit = _mask(pv, slot, update)
    _write(s.prov_neg_protos, hit, blend)
    _write(s.prov_neg_centroid, hit, centroid)
    _write(s.prov_neg_count, hit, count)
    fresh = _mask(pv, _target(pv, -s.prov_neg_age), mine & ~matched)
    _write(s.prov_neg_protos, fresh, neg)
    _write(s.prov_neg_centroid, fresh, center)
    s.prov_neg_count.masked_fill_(fresh, 1)
    s.prov_neg_age.masked_fill_(hit | fresh, 0)
    pv.logical_or_(fresh)


def _temporal(s, prob, hard, tokens, score, occ, iou, adm, eligible, h, w, gap, ttl, decay, caps, obs):
    b, n, _ = prob.shape
    v11 = hard is not None
    support = ((_mass(hard) >= .25) & (_mass(prob) >= .25)) if v11 else (_mass(prob).double() > .001)
    pool = torch.where(support[..., None], prob * (hard > 0), prob) if v11 else prob
    raw = _project(pool, tokens)
    enabled = support & (_mass(pool).double() > .001)
    good = bank._valid_descriptor(raw) | ~enabled
    pos = torch.where(enabled[..., None], bank._safe_l2_norm_fp32(raw), 0.)
    prompt = _dot(s.prompt_proto.expand(-1, n, -1).reshape(b*n, -1), pos.reshape(b*n, -1))
    peak = prompt.view(b, n).masked_fill(~s.prompt_valid, -torch.inf)
    if s.part_valid.size(1):
        part = torch.stack([_sim(s.immutable_part_protos, p) for p in pos.unbind(1)], 1)
        peak = torch.maximum(peak, part.masked_fill(~s.part_valid[:, None], -torch.inf).amax(2))
    tick, recent, long, protect, quality = _admit(occ, iou, adm, peak, eligible, support, good, v11)
    drm = s.mode in _DRM
    mining = drm and s.prov_neg_valid.size(1) > 0
    if mining:
        if v11:
            shape = (b*n, h, w)
            bg = _halo(hard.view(shape), prob.view(shape), score.reshape(shape)).view_as(prob)
        else:
            bg = (1 - prob) * (score > .30) * score.relu()
        mass = _mass(bg)
        raw_neg = _project(bg, tokens)
        neg = bank._safe_l2_norm_fp32(raw_neg)
        mine = tick & (mass.double() > .01) & bank._valid_descriptor(raw_neg)
        if v11:
            mine &= support & (occ.double() >= .60)
        axes = [torch.linspace(-1., 1., size, device=prob.device, dtype=torch.float32) for size in (h, w)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).view(-1, 2)
        center = _divide_rows(_project(bg, grid), torch.where(mine, mass, 1.))
        anchors = torch.cat((s.prompt_proto, s.immutable_part_protos), 1)
        valid = torch.cat((s.prompt_valid, s.part_valid), 1)
    for i in range(n):
        if drm:
            _age_and_cancel(s, pos[:, i], recent[:, i], ttl, decay, caps[2])
        _positives(s, pos[:, i], tick[:, i], recent[:, i], long[:, i], quality[:, i], gap)
        if mining:
            _mine(s, neg[:, i], center[:, i], mine[:, i], pos[:, i], protect[:, i],
                  anchors, valid, caps, obs)


def _parts(s, p, z, valid, q, rate):
    for i in range(p.size(1)):
        for b in range(p.size(0)):
            anchor = s.immutable_part_protos[b]
            x = z[b, i]
            weights = p[b, i, :, None] * (6. * (x @ anchor.T)).softmax(-1)
            mass = weights.sum(0)
            cand = torch.cat([col[None] @ x for col in weights.unbind(1)])
            cand = bank._safe_l2_norm_fp32(cand)
            write = valid[b, i] & (q[b, i] >= .70) & (p[b, i].sum().double() > .25)
            keep = s.part_valid[b] & (mass.double() > .05) & (_dot(cand, anchor).double() >= .70)
            old = s.slow_part_protos[b]
            a = rate * q[b, i]
            blend = bank._safe_l2_norm_fp32((1. - a).float() * old + a.float() * cand)
            old.copy_(torch.where((write & keep)[:, None], blend, old))


def _decoder(s, prob, z, score, eligible, decay, cap):
    live, strength = s.dec_comp_valid, s.dec_comp_strength
    if live is None or strength is None:
        return
    bg = (1. - prob) * (score > .35)
    for i in range(bg.size(1)):
        strength.mul_(decay)
        live.logical_and_(strength >= .15)
        if not live.size(1) or s.dec_comp_protos is None or s.dec_fg_valid is None:
            continue
        mass = bg[:, i].sum(-1)
        raw = torch.stack([w @ mat for w, mat in zip(bg[:, i], z[:, i])])
        raw = _divide_rows(raw, torch.where(mass > 0, mass, 1.))
        cand = bank._safe_l2_norm_fp32(raw)
        take = eligible[:, i] & s.dec_fg_valid[:, 0] & (mass.double() > .01) & bank._valid_descriptor(raw)
        if s.dec_fg_proto is not None:
            take &= ~(_dot(cand, s.dec_fg_proto[:, 0]).double() > cap)
        dst = _mask(live, _target(live, strength), take)
        _write(s.dec_comp_protos, dst, cand)
        strength.masked_fill_(dst, 1.)
        live.logical_or_(dst)


def _seed(s, out, decoder, resumed, caps):
    prompt = out["live_prompt_proto"].detach().float()
    if decoder and (s.dec_fg_proto is None or s.dec_fg_valid is None):
        return
    proto, valid = (s.dec_fg_proto, s.dec_fg_valid) if decoder else (s.prompt_proto, s.prompt_valid)
    seed = ~valid & out["live_prompt_valid"].detach().bool() & bank._valid_descriptor(prompt)
    proto.copy_(torch.where(seed[..., None], prompt, proto))
    valid.logical_or_(seed)
    if decoder:
        return
    parts = out["live_part_protos"].detach().float()
    add = ~s.part_valid & valid & out["live_part_valid"].detach().bool() & bank._valid_descriptor(parts)
    for x in (s.immutable_part_protos, s.slow_part_protos):
        x.copy_(torch.where(add[..., None], parts, x))
    s.part_valid.logical_or_(add)
    if resumed and s.mode in _DRM:
        # This public resume helper is already tensor-only. A prompt-only
        # call must include live temporal memory even if no anchors changed.
        bank.purge_anchor_colliding_negatives(s, caps[0], anchor_mask=torch.cat((seed, add), 1),
                                             include_live_positives=True, live_pos_sim_cap=caps[1])


@torch.no_grad()
def _update_object_bank_post_chunk(
    *, replay, mode, incoming_state, mid_out, dec_out, mask_logits, occ_logits, pred_iou=None,
    d_bank=128, num_parts=4, recent_slots=6, long_slots=8, prov_neg_slots=6, drm_slots=8,
    part_ema_rate=.03, min_confirm_obs=None, prov_neg_ttl=12, max_anchor_sim_cap=.80,
    max_pos_sim_cap=.78, cancel_reacq_sim=.72, drm_decay=None, min_long_gap=4,
    objbank_update_last_n=None, objbank_v11_gates=False,
):
    mode = bank.normalize_objbank_mode(mode)
    if replay or mode == "none":
        return bank.clone_detached_tree(incoming_state)
    if mask_logits.ndim != 5:
        raise ValueError(f"Expected 5D mask_logits, got shape={tuple(mask_logits.shape)}")
    b, t, k, height, width = mask_logits.shape
    n = t - 1 if objbank_update_last_n is None else objbank_update_last_n
    if not isinstance(n, int) or not 0 <= n < t:
        raise ValueError(f"objbank_update_last_n={n} must exclude prompt slot zero (T={t})")
    rows = b * k
    old = incoming_state
    if old is not None and (old.mode != mode or old.prompt_proto.size(0) != rows):
        raise ValueError("Object-bank mode or batch geometry changed within episode")
    s = bank.clone_detached_tree(old) if old is not None and old.initialized else bank.make_empty_object_bank_state(
        rows, mode=mode, device=mask_logits.device, d_bank=d_bank, num_parts=num_parts,
        recent_slots=recent_slots, long_slots=long_slots, prov_neg_slots=prov_neg_slots, drm_slots=drm_slots)
    decoder, parts = mode == "decoder_compic2", mode == "prompt_parts"
    out = dec_out if decoder else mid_out
    if out is None or (decoder and "writer_tok" not in out):
        return s
    v11 = bool(objbank_v11_gates)
    cap = min(float(max_anchor_sim_cap), .78) if v11 else float(max_anchor_sim_cap)
    caps = (cap, min(cap, float(max_pos_sim_cap), float(cancel_reacq_sim)), float(cancel_reacq_sim))
    decay = (.90 if v11 else .96) if drm_decay is None else float(drm_decay)
    obs = (3 if v11 else 2) if min_confirm_obs is None else int(min_confirm_obs)

    def frames(x):
        x = x.detach().float()
        if x.ndim == 3 and x.shape[1:] == (t, k):
            x = x.transpose(1, 2)
        return x.contiguous().view(rows, t)

    with torch.autocast(device_type=mask_logits.device.type, enabled=False):
        _seed(s, out, decoder, old is not None, caps)
        if not n or not rows:
            return s
        if decoder or parts:
            s.global_frame_step.add_(n)
        if parts and (part_ema_rate <= 0. or not s.part_valid.size(1)):
            return s
        z = out["z_enc" if parts else "writer_tok"].detach()[:, -n:].float()
        h, w, d = z.shape[2:]
        z = z.reshape(rows, n, h*w, d)
        mask = mask_logits.detach()[:, -n:].float().transpose(1, 2).reshape(rows*n, height, width)
        hard = None
        need_hard = v11 and not (parts or decoder)
        if need_hard and (height, width) == (16*h, 16*w):
            hard, finite = _support(mask)
            hard = hard.view(rows, n, h*w)
            ok = finite.flatten(1).all(1)
        else:
            ok = torch.isfinite(mask).flatten(1).all(1)
            if need_hard:
                hard = F.interpolate((mask > 0).float()[:, None], (h, w), mode="area").view(rows, n, h*w)
        logits = frames(occ_logits)
        eligible = torch.isfinite(logits)
        eligible[:, -n:] &= ok.view(rows, n)
        occ = torch.where(eligible, logits, 0.).clamp(-20., 20.).sigmoid()[:, -n:]
        iou = occ if pred_iou is None else frames(pred_iou)[:, -n:]
        eligible = eligible[:, -n:] & torch.isfinite(iou)
        iou = iou.clamp(0., 1.)
        if (parts or decoder) and "admit_prob" in out:
            eligible &= torch.isfinite(out["admit_prob"].detach().reshape(rows, t)[:, -n:])
        p = F.interpolate(mask.sigmoid()[:, None], (h, w), mode="area").reshape(rows, n, h*w)
        if parts:
            _parts(s, p, z, eligible, .5 * occ.double() + .5 * iou.double(), part_ema_rate)
        else:
            score = out["s_pos_map"].detach()[:, -n:].float().reshape(rows, n, h*w)
            if decoder:
                _decoder(s, p, z, score, eligible, decay, cap)
            else:
                adm = out["admit_prob"].detach().reshape(rows, t)[:, -n:]
                eligible &= torch.isfinite(adm)
                _temporal(s, p, hard, z, score, occ, iou, adm.float(), eligible, h, w,
                          int(min_long_gap), int(prov_neg_ttl), decay, caps, obs)
    return s


def update_object_bank_post_chunk(**kwargs):
    """Sample replay on entry. Compiled training calls the writer outside checkpoint regions."""
    if torch.compiler.is_compiling():
        from second_opt.vos.graft_harness import _REPLAY_TLS
        replay = getattr(_REPLAY_TLS, "depth", 0) > 0
    else:
        replay = bank.is_checkpoint_or_aux_replay_active()
    return _update_object_bank_post_chunk(replay=replay, **kwargs)


_PINS = {key: digest for key, digest in g46._PINNED.items() if key not in g46._ARMS}
_PINS.update(
    g8_rms="41b01f542b495aff46808e081cb8e78355c370207d2f60fe98f3c6953e8d043a",
    f5b="90ca15751997e8cb66657f8b86787ba286548c8758e1e88cf1764461ea33b230",
    g46="bc472b955e03bdb22202699ded70496667e5807d3a8138c3c4a4127744f68e93",
    models="9288bedead631ba988ae1bd99af874a9be2b666cda945f5aaa4ccb3cdbded6e2",
    attention_3d="67896d20f6d7f2d1988af63d4d821dfb4b5f0d1564dbb25878b1ea2184bc0d6c",
    bank="6d46be9d028132290155f6b2d4c3e47f4b47dd869bff005f1407fab8408c51f3",
    a0_control="1d59fe3128d71c92f3af2a02d90b92698baa75b87f5204411a2ea52c27f64215",
    a1b_pos_bank="30bc95e75138af4e4041ac80ec7da6aff34aa49d792b0190b80a0f83e2d6fbbb",
)


def _paths():
    vos = _SRC / "second_opt/vos"
    modules = dict(g46=g46, g49=g49, g35=g35, g36=g36, g37=g37, g42=g42, g45=g45,
                   g30=g46.g30, g24=g46.g24, g26a=g46.g26a, g26b=g46.g26b, **g46._UPSTREAM)
    paths = {key: Path(mod.__file__).resolve() for key, mod in modules.items()}
    paths.update(module=_MODULE, tests=_TESTS, harness=_HARNESS, graft_harness=vos / "graft_harness.py",
                 train_vos=vos / "train_vos.py", train=vos.parent / "train.py",
                 optimizers=vos.parent / "optimizers/common.py",
                 g1_lab=_MODULE.with_name("hyena_a_to_h_and_seam_fusions.py"),
                 g8_rms=vos / "sm103_speedups/g8_rmsnorm_sm103.py",
                 f5b=vos / "sm103_speedups/fused_resid_add_and_memset_sm103.py",
                 walnut=vos / "sm103_speedups/g13_walnut_fast_stack_v1.py",
                 ptx_barrier_scan=_MODULE.with_name("ptx_barrier_scan.py"))
    for key, pattern in (("g28", "g28_flagship*"), ("g29_trunk", "g29_400m*"),
                         ("g29_student", "g29_128m*"), ("g31", "g31_*"), ("g32", "g32_*")):
        paths[key], = _MODULE.parent.glob(pattern + ".py")
    paths.update({k: _SRC.parent / "results_vos/specs" / v for k, v in _SPECS.items()})
    paths.update({x.stem: x for x in (_SRC.parent / "tests").glob("test_pr2[bcdefg]_*.py")})
    return paths


def files_sha256():
    return {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in _paths().items()}


def _verify():
    if (any(m is None or Path(m.__file__).resolve() != _SRC.joinpath(*m.__name__.split(".")).with_suffix(".py")
            for m in g46._UPSTREAM.values()) or (_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT
            or g46._VERSION != "v3" or g49._VERSION != "v2" or g35.attention_3d is not g46.attn
            or g46.g26a.FlashAttention3D is not g46.attn.FlashAttention3D
            or g46.g26a.VOSHybridBlock is not g46.models.VOSHybridBlock or g37.g35 is not g35):
        raise RuntimeError("expected PR-2G v6 b79454a throughout the master stack")
    hashes = files_sha256()
    for key, expected in _PINS.items():
        if hashes[key] != expected:
            raise RuntimeError(f"unexpected {key} source")
    return hashes


def _override(stack, owner, name, value, *, pre_g49=None):
    # Preserve the active-provider identity checks and unwind the ledgers
    # before closing G49. A replacement made by another caller is never lost.
    previous = vars(owner)[name]
    records = []
    for ledger in (g35.g32.base._patches, g35.g32._patches, g35._patches, g36._patches):
        for i, entry in enumerate(ledger):
            if entry[0] is owner and entry[1] == name:
                replacement = (*entry[:-1], value)
                ledger[i] = replacement
                records.append((ledger, i, entry, replacement))

    @stack.callback
    def restore():
        if vars(owner).get(name) is value:
            # G35 can also be uninstalled directly while G49 is still live.
            retired = pre_g49 is not None and not g35.g35_status()["installed"]
            setattr(owner, name, pre_g49 if retired else previous)
        for ledger, i, entry, replacement in records:
            if i < len(ledger) and ledger[i] is replacement:
                ledger[i] = entry

    setattr(owner, name, value)


def _qkv_backward(original):
    """Retain PR-2G's BF16 rounding in the full-size G26-A input gradient.

    The beta=1 epilogue rounds K+V once and the unpool kernel adds Q in
    FP32. The donor rounds each GEMM and each addition. Keep G26-A's fused
    forward, projection weight gradients and padded SDPA backward.
    """
    def backward(x, norm, rstd, hq, hkv, wq, wk, wv, ds, dq, dk, dv,
                 b, length, prefix, t, h, w, stride, eps, has_ds, has_q, has_k, has_v,
                 need_dx, need_norm, need_q, need_k, need_v):
        geometry = (b, length, prefix, t, h, w, stride)
        inputs = (x, norm, rstd, hq, hkv, wq, wk, wv, ds, dq, dk, dv,
                  *geometry, eps, has_ds, has_q, has_k, has_v)
        if (not x.is_cuda or x.shape != (131088, 2048) or x.dtype != torch.bfloat16
                or hq.dtype != x.dtype or geometry != (2, 65544, 8, 16, 64, 64, 2)
                or not (has_q and has_k and has_v and need_dx and need_norm)):
            return original(*inputs, need_dx, need_norm, need_q, need_k, need_v)
        _, _, gwq, gwk, gwv = original(*inputs, False, False, need_q, need_k, need_v)

        def project(grad, weight):
            return torch.mm(grad.to(hq.dtype).contiguous(), weight.to(hq.dtype).contiguous())

        kv = project(dk, wk) + project(dv, wv)
        expanded = torch.ops.second_opt.asym_kv_pool2x2_blc_bwd_v1.default(
            kv.view(b, -1, 2048), t, h, w, prefix)
        dh = project(dq, wq) + expanded.view_as(x)
        dx, dw = torch.ops.gb300_5b.add_rmsnorm_bwd.default(x, norm, ds, dh, rstd, has_ds)
        return dx, dw, gwq, gwk, gwv

    return backward


def _bank_hooks(stack, trunk, pre_mask, pre_writer):
    mid = bank.RevisedTBank1MidBranch
    forward = mid.forward

    @wraps(forward)
    def read(self, *args, bank_state=None, **kwargs):
        if (self.enable_drm_bank and self.prov_neg_weight <= 0 and bank_state is not None
                and bank_state.initialized):
            bank_state = replace(bank_state, prov_neg_valid=torch.zeros_like(bank_state.prov_neg_valid))
        return forward(self, *args, bank_state=bank_state, **kwargs)

    require = trunk._require_causal_mask

    @wraps(require)
    def causal(module, lq, lkv, kwargs):
        # G36 exempts all external KV. Only tagged KV can rely on native
        # provenance checks. Send untagged pairs through its internal guard.
        external = kwargs.get("external_kv")
        if external is not None:
            if getattr(external[0], "_topk_geometry", None) is not None:
                return
            try:
                return require(module, lq, lkv, dict(kwargs, external_kv=None))
            except ValueError as exc:
                raise ValueError(f"external_kv lacks producer geometry. {exc}") from exc
        if kwargs.get("packed_topk"):
            return
        # PR-2G intersects the unpacked pooled mask only if both lengths match.
        thw = kwargs.get("thw")
        if thw is not None and lq != lkv:
            t, h, w = thw
            prefix = kwargs.get("n_prefix_tokens", 0)
            stride = getattr(module, "asym_kv_stride", 0)
            if t > 1 and stride > 0 and lq == prefix + t * h * w:
                pooled = ((h + stride - 1) // stride) * ((w + stride - 1) // stride)
                if lkv == prefix + h * w + (t - 1) * pooled:
                    return
        return require(module, lq, lkv, kwargs)

    _override(stack, trunk, "_require_causal_mask", causal, pre_g49=pre_mask)
    _override(stack, mid, "forward", read)
    _override(stack, bank, "update_object_bank_post_chunk", update_object_bank_post_chunk)
    _override(stack, g35, "_update_object_bank_post_chunk", _update_object_bank_post_chunk,
              pre_g49=g36._writer_reference)
    _override(stack, g35.g32, "_update_object_bank_post_chunk", _update_object_bank_post_chunk,
              pre_g49=pre_writer)


_LOCK = g49._LOCK
_MASTER = None


class MasterHandle:
    def __init__(self, state):
        self._state = state
        self.report = state["report"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def active(self):
        with _LOCK:
            return self._state is not None and self._state is _MASTER and g51_status()["active"]

    def close(self):
        global _MASTER
        with _LOCK:
            state, self._state = self._state, None
            if state is not None and state is _MASTER:
                state["refs"] -= 1
                if state["refs"] == 0:
                    uninstall_pr2g_master_stack()
            return g51_status()

    uninstall = close


def g51_status():
    with _LOCK:
        if _MASTER is None:
            return dict(installed=False, active=False, refs=0)
        info = _MASTER["report"]
        active = _MASTER["parent"].active
        if info["enable_g46"]:
            active = active and g46.g46_status()["active"] and g46._current is _MASTER["trunk"]
            active = active and g46.g26a._g26_bf16_norm1_asymkv_qkv_bwd is _MASTER["backward"]
        if info["enable_bank"]:
            active = active and bank.update_object_bank_post_chunk is update_object_bank_post_chunk
        return dict(installed=True, active=active, refs=_MASTER["refs"], **info)


def install_pr2g_master_stack(model=None, optimizer=None, enable_bank=None, *, enable_g46=True):
    """Lease G49's model-specific providers and the pinned G46 v3 trunk."""
    global _MASTER
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    mode = getattr(getattr(model, "config", None), "objbank_mode", None)
    if enable_bank is None:
        enable_bank = mode not in (None, "none")
    if type(enable_bank) is not bool or type(enable_g46) is not bool:
        raise TypeError("enable_bank and enable_g46 must be booleans")
    key = (model, optimizer, enable_bank, enable_g46)
    with _LOCK:
        if _MASTER is not None:
            if not all(a is b for a, b in zip(key, _MASTER["key"])) or not g51_status()["active"]:
                raise RuntimeError("close the existing G51 installation before switching providers")
            _MASTER["refs"] += 1
            return MasterHandle(_MASTER)
        _verify()
        with ExitStack() as stack:
            g46._reject_preinstalled_trunk_levers(model)
            if g46.g46_status()["installed"]:
                raise RuntimeError("incompatible existing trunk installation")
            if enable_bank:
                from gb300_speedup_lab.walnut_h4k4_lab import g29_400m_sub900_hyena_conv_attn_sm103 as g29
                pre_mask = g29._require_causal_mask
                pre_writer = g35.g32._update_object_bank_post_chunk

                @stack.callback
                def restore_retired_step():
                    # If G35 closed before G36, G36 exposes G35's negative
                    # step on exit. G35 requires the original on reinstall.
                    if (g35.g32._negative_step_pr2c is g36._step_reference
                            and not g35.g35_status()["installed"]):
                        g35.g32._negative_step_pr2c = g35._original_step

            # G49 must release the trunk before we can uncover a live G39 shim.
            stack.callback(g46._restore_bridge_attention)
            parent = stack.enter_context(g49.install_pr2f_master_stack(model, optimizer, enable_bank))
            if enable_bank:
                # A shared G49 lease may release its trunk after G51 is gone.
                g46._on_master_close(parent._state)
                # Whichever lease closes first must undo our overrides before
                # G35 restores its originals. Closing an empty stack is a no-op.
                hooks = stack.enter_context(ExitStack())
                parent._state["stack"].callback(hooks.close)
                _bank_hooks(hooks, g29, pre_mask, pre_writer)
            waves = list(parent.report["stack"])
            backward = None
            if enable_g46:
                # Only the verifier is release-specific. Use the real v3
                # installer with the equivalent PR-2G pins under its own lock.
                with g46._LOCK, patch.object(g46, "_verify", _verify):
                    trunk = stack.enter_context(g46.install_pr2f_trunk_stack(model, optimizer))
                if not trunk["active"] or trunk["levers"] != ["g26a", "g26b"]:
                    raise RuntimeError("expected both G46 v3 providers")
                backward = _qkv_backward(g46.g26a._g26_bf16_norm1_asymkv_qkv_bwd)
                g49._swap(stack, g46.g26a, "_g26_bf16_norm1_asymkv_qkv_bwd", backward)
                waves.append(g46._WAVE)
            if not parent.active:
                raise RuntimeError("inactive master provider")
            report = dict(wave=_WAVE, version=_VERSION, enable_bank=enable_bank, enable_g46=enable_g46,
                          qkv_bf16_rounding=enable_g46, stack=[*waves, _WAVE], checkpoints=parent.report["checkpoints"])
            _MASTER = dict(key=key, parent=parent, report=report, refs=1,
                           trunk=g46._current, backward=backward, stack=stack.pop_all())
            return MasterHandle(_MASTER)


def uninstall_pr2g_master_stack():
    global _MASTER
    with _LOCK:
        state, _MASTER = _MASTER, None
        if state is not None:
            state["stack"].close()
        return g51_status()


def audit_sm103a():
    """Independently assemble generic and aligned writer kernels, including both sets of gates."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    cases = [(_support_kernel, "*fp32 *fp32 *i1 i32 i32", 2, {}),
             (_halo_kernel, "*fp32 *fp32 *fp32 *fp32 i32 i32 i32", 4, {})]
    for v11 in (False, True):
        cases.append((_admit_kernel, "*fp32 " * 4 + "*i1 " * 7 + "*fp64 i32 constexpr", 4, dict(V11=v11)))
    rows = []
    with patch.object(g45, "_WORK", _WORK):
        for fn, sig, warps, constants in cases:
            types = dict(zip(fn.arg_names, sig.split(), strict=True))
            for aligned in (False, True):
                attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types.values())
                         if aligned and t.startswith("*")}
                src = ASTSource(fn, signature=types, constexprs=constants, attrs=attrs)
                binary = triton.compile(src, target=GPUTarget("cuda", 103, 32),
                                        options=dict(num_warps=warps, enable_fp_fusion=fn is _support_kernel))
                row = g45._audit_ptx(binary.asm["ptx"], fn.__name__)
                rows.append(dict(row, aligned=aligned, provider=_WAVE, **constants))
    return rows


def _audit_stack():
    rows = audit_sm103a()
    with patch.object(g45, "_WORK", _WORK):
        for provider in (g35, g37, g36, g42, g45):
            for row in provider.audit_sm103a():
                row.update(provider=provider._WAVE, target="sm_103a")
                row.setdefault("spill_bytes_by_mode", dict.fromkeys(
                    row["registers_by_mode"], row["spill_stores"] + row["spill_loads"]))
                rows.append(row)
    return rows


def _device_ptx():
    """Check the exact writer and G26 specializations launched in this process."""
    kernels = [(fn, _WAVE) for fn in (_support_kernel, _halo_kernel, _admit_kernel)]
    if g46.g46_status()["active"]:
        for name in g46._KERNELS:
            if not name.startswith("_g24"):
                provider = next(p for p in (g46.g26a, g46.g26b, g46.hyena_nd) if hasattr(p, name))
                kernels.append((getattr(provider, name), g46._WAVE))
    rows = []
    with patch.object(g45, "_WORK", _WORK):
        for fn, owner in kernels:
            for binary in fn.device_caches[torch.cuda.current_device()][0].values():
                if binary.n_spills:
                    raise RuntimeError(f"spills in {fn.__name__}")
                rows.append(dict(g45._audit_ptx(binary.asm["ptx"], fn.__name__), provider=owner))
    return rows


_TREES = dict(pr2g=_SRC, **g49._TREES)
_LOSSES = "warmup_and_measured_losses"


def _spec(arm):
    path = _SRC.parent / "results_vos/specs" / _SPECS[arm]
    data = json.loads(path.read_text())
    run, = data["runs"]
    cfg = {**data["defaults"], **run}
    args = cfg["extra_args"]
    for i, opt in enumerate(args):
        if opt.startswith("--"):
            has_value = i+1 < len(args) and not args[i+1].startswith("--")
            cfg[opt[2:].replace("-", "_")] = args[i+1] if has_value else True
    banked = arm == _ARMS[1]
    mode = "pos_bank" if banked else "none"
    if (cfg["objbank_mode"] != mode or cfg["model_kwargs"]["objbank_mode"] != mode
            or cfg.get("objbank_v11_gates", False) is not banked
            or cfg["model_kwargs"].get("objbank_v11_gates", False) is not banked
            or (cfg["micro_batch_size"], cfg["grad_accum"], cfg["seed"]) != (2, 2, 1414)
            or int(cfg["chunk_carry_len"]) != 3 or not cfg["compile_conv_heads"]
            or float(cfg["objbank_writer_aux_weight"]) != (.10 if banked else 0.)
            or not cfg["walnut_fast_stack_v1"] or cfg["fp8_linear"] or not cfg["fp8_sdpa"]
            or "1024:16:" not in cfg["prog_res_stages"]):
        raise ValueError(f"unexpected v302 workload in {path}")
    return cfg


def _harness(warmup=6, iters=6):
    _verify()
    spec = importlib.util.spec_from_file_location("g51_replay", _HARNESS)
    h = importlib.util.module_from_spec(spec)
    before = sys.path.copy()
    try:
        spec.loader.exec_module(h)
    finally:
        sys.path[:] = before
    h.ROOT, h.SRC, h.BANK = _SRC.parent, _SRC, _SRC / "second_opt/vos/object_bank_v1.py"
    h.WORK, h.OUT, h.ARMS, h.PROFILE_ARM = _WORK, _WORK / "replay.json", _ARMS, None
    h.spec, h.WARMUP, h.ITERS = _spec, warmup, iters
    if (h.HW, h.T, h.MBS, h.GA) != (1024, 16, 2, 2):
        raise RuntimeError("unexpected benchmark shape")
    return h


class _WriterProbe(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = self.scalars = self.dynamic = self.ops = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops += 1
        if func in (torch.ops.aten.item.default, torch.ops.aten._local_scalar_dense.default):
            self.scalars += 1
        if func in (torch.ops.aten.nonzero.default, torch.ops.aten.masked_select.default):
            self.dynamic += 1
        return func(*args, **(kwargs or {}))


def _worker(arm, variant, warmup, iters):
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._dynamo.utils import counters, graph_break_reasons
    from torch._functorch import config

    gpu = g42._gpu()
    hashes = _verify()
    h = _harness(warmup, iters)
    banked = arm == _ARMS[1]
    enabled = variant != "bare"
    fast = variant == "g51_g46"
    build, create, apply = h.build, h.optimizer, walnut.apply_walnut_fast_stack_v1
    state = {}
    probe = _WriterProbe()
    output = g46.models._update_objbank_output

    def observe(cfg, *a, **kw):
        if not banked or not cfg.objbank_v11_gates:
            raise RuntimeError("unexpected bank dispatch")
        if enabled and bank.update_object_bank_post_chunk is not update_object_bank_post_chunk:
            raise RuntimeError("lost G51 writer")
        probe.calls += 1
        # Cover the cold call and both resumed chunks. No dispatch mode in
        # the measured loop, including the first measured chunk reset.
        if probe.calls <= h.GA * warmup:
            with probe:
                return output(cfg, *a, **kw)
        return output(cfg, *a, **kw)

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        if bool(model.config.objbank_v11_gates) != banked:
            raise RuntimeError("wrong v11 flag in model configuration")
        if banked:
            mid = model.mid_corr_block.objbank_mid
            if not mid.objbank_v11_gates or mid.prov_neg_weight != 0.:
                raise RuntimeError("wrong v11 reader")
        state.update(cfg=cfg, partition=partition)
        return model, partition

    with ExitStack() as stack:
        def install(model, *a, **kw):
            original = apply(model, *a, **kw)
            opt = state["optimizer"] = create(state["cfg"], state["partition"])
            if enabled:
                state["lease"] = stack.enter_context(install_pr2g_master_stack(model, opt, banked, enable_g46=fast))
            return original

        # The pinned harness resets peak memory once, between the warmup
        # synchronization and the first timed step.
        reset_peak = torch.cuda.reset_peak_memory_stats

        def reset_after_warmup():
            gc.collect()
            reset_peak()

        h.build = build_model
        h.optimizer = lambda cfg, partition: state["optimizer"]
        counters.clear()
        graph_break_reasons.clear()
        with (patch.object(walnut, "apply_walnut_fast_stack_v1", install),
              patch.object(g46.models, "_update_objbank_output", observe),
              patch.object(torch.cuda, "reset_peak_memory_stats", reset_after_warmup),
              config.patch(backward_pass_autocast="off")):
            row = h.run_arm(arm, False)
        status = g46.g46_status()
        if (g51_status()["active"] != enabled or status["active"] != fast or hashes != _verify()
                or probe.calls != h.GA * (warmup + iters) * int(banked)
                or (enabled and (probe.scalars or probe.dynamic))):
            raise RuntimeError(f"unexpected providers, source change or writer sync {vars(probe)}")
        row.update(arm=arm, spec=_SPECS[arm], variant=variant, gpu=gpu, objbank_v11_gates=banked,
                   enable_g46=fast, g51=g51_status(), g46_levers=status["levers"],
                   g46_hits=status["kernel_hits"], g42_hits=g42.g42_status()["hits"],
                   g45_hits=g45.g45_status()["kernel_hits"], bank_calls=probe.calls,
                   bank_item_syncs=probe.scalars, bank_dynamic_reads=probe.dynamic,
                   probed_bank_ops=probe.ops, probed_bank_calls=h.GA * warmup if banked else 0,
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"],
                   source_digest=_digest(hashes), device_ptx=_device_ptx() if enabled else [])
        return row


def _digest(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def _save(path, obj):
    stage = _WORK / (path.name + ".stage")
    stage.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def _pytest(label, tree, *, arm=None, gpu=False, fixture=False):
    paths = (tree, tree.parent, _REPO, _TESTS.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), OMP_NUM_THREADS="2")
    env.pop("G51_GPU_REPORT", None)
    if gpu:
        env["G51_GPU_REPORT"] = str(_WORK / "gpu_evidence.json")
    else:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if arm:
        script = f"import {_TESTS.stem} as t; raise SystemExit(t._regression({arm!r}, fixture={fixture}))"
        cmd = ["-c", script]
    else:
        cmd = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(_TESTS)]
    log = _WORK / (label + ".log")
    with log.open("w") as stream:
        rc = subprocess.call([sys.executable, "-B", *cmd], env=env, cwd=_WORK, stdout=stream,
                             stderr=subprocess.STDOUT)
    out = log.read_text()
    result = re.search(r"^(\d+ passed(?:, \d+ (?:skipped|deselected))?)(?:, \d+ warnings?)? in ", out, re.M)
    if (rc or not result or (gpu and "skipped" in result[1])
            or (arm and result[1] != "318 passed, 1 deselected")):
        raise RuntimeError(f"pytest failed, see {log}\n{out[:1200]}\n{out[-1800:]}")
    print(label, result[1], flush=True)
    return result[1]


def _cpu_matrix():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = {name: pool.submit(_pytest, "cpu_" + name, tree) for name, tree in _TREES.items()}
        return {"pytest_cpu_" + name: future.result() for name, future in results.items()}


def _regress(arm):
    # Only the v294 schedule test needs the external production fork. Keep
    # any result obtained with a local test checkpoint explicitly separate.
    try:
        result = _pytest("upstream_" + arm, _SRC, arm=arm)
    except RuntimeError:
        out = (_WORK / f"upstream_{arm}.log").read_text()
        failed = "test_pr2g_matched_4k_v294_screen_specs_parity"
        if ("1 failed, 317 passed, 1 deselected" not in out or "FileNotFoundError: Fork directory does not exist" not in out
                or "fork_step179817" not in out or f"::{failed}" not in out):
            raise
        return dict(unmodified="1 failed, 317 passed, 1 deselected", missing_external_donor="fork_step179817",
                    affected_test=failed, local_fork_fixture=_pytest("local_fork_" + arm, _SRC, arm=arm, fixture=True))
    return dict(unmodified=result)


def _sources():
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("module must predate tests")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked files changed")
    return _verify()


def _cpu_gates():
    from concurrent.futures import ThreadPoolExecutor

    hashes = _sources()
    with ThreadPoolExecutor(max_workers=3) as pool:
        matrix = pool.submit(_cpu_matrix)
        audits = pool.submit(_audit_stack)
        regression = dict(zip(_ARMS, pool.map(_regress, _ARMS), strict=True))
        data = dict(files_sha256=hashes, regression=regression, audit_sm103a=audits.result(), **matrix.result())
    if _sources() != hashes:
        raise RuntimeError("source change during CPU gates")
    _save(_WORK / "cpu.json", data)
    return data


def _run(arm, variant, section):
    label = f"{section}_{arm}_{variant}"
    log = _WORK / (label + ".log")
    print("Running", label, flush=True)
    cmd = [sys.executable, "-B", str(_MODULE), "--worker", arm, "--variant", variant,
           "--warmup", "6", "--iters", "6"]
    with log.open("w") as stream:
        rc = subprocess.call(cmd, cwd=_WORK, stdout=stream, stderr=subprocess.STDOUT)
    out = log.read_text()
    lines = [s.removeprefix("G51_RESULT ") for s in out.splitlines() if s.startswith("G51_RESULT ")]
    if rc or len(lines) != 1:
        raise RuntimeError(f"worker failed, see {log}\n{out[-3300:]}")
    row = json.loads(lines[0])
    print(label, row["median_ms_per_step"], row["peak_alloc_GiB"], row["graph_breaks"],
          row["bank_item_syncs"], row[_LOSSES][:2], flush=True)
    _save(_WORK / (label + ".json"), row)
    return row


def _check_row(row, arm, variant, digest):
    cfg = _spec(arm)
    enabled = variant != "bare"
    fast = variant == "g51_g46"
    banked = arm == _ARMS[1]
    expected = dict(arm=arm, variant=variant, spec=_SPECS[arm], source_digest=digest,
                    mode=cfg["objbank_mode"], preset=cfg["model_preset"], optimizer=cfg["optimizer"],
                    seed=cfg["seed"], model_ref_img_size=int(cfg["model_ref_img_size"]),
                    chunk_carry_len=3, writer_aux_weight=float(cfg["objbank_writer_aux_weight"]),
                    objbank_v11_gates=banked, enable_g46=fast, graph_breaks=0, bank_calls=24 if banked else 0,
                    probed_bank_calls=12 if banked else 0, g42_hits=24 if enabled else 0,
                    g45_hits=dict.fromkeys(g45._FAST, 48 if enabled else 0),
                    g46_levers=["g26a", "g26b"] if fast else [],
                    g46_hits=g46._expected_hits(6, 6, g46._DEFAULT if fast else ()))
    for k, v in expected.items():
        if row.get(k) != v or type(row[k]) is not type(v):
            raise ValueError(f"unexpected {arm} {variant} {k} {row.get(k)} vs {v}")
    t, losses = row["step_ms"], row[_LOSSES]
    if (len(t) != 6 or len(losses) != 12 or not all(map(g46._finite, losses))
            or not all(g46._finite(x) and x > 0 for x in (*t, row["peak_alloc_GiB"]))
            or statistics.mean(t) != row["ms_per_step"] or statistics.median(t) != row["median_ms_per_step"]
            or "GB300" not in row["gpu"] or not row["fast_stack"] or row["unique_graphs"] <= 0
            or row["parameters"] <= 0 or bool(row["graft_tensors"]) != banked):
        raise ValueError("invalid workload, trace or hardware")
    master = row["g51"]
    if (master["active"] is not enabled or master["installed"] is not enabled
            or (enabled and (master["enable_bank"] is not banked or master["enable_g46"] is not fast
                             or master["qkv_bf16_rounding"] is not fast
                             or master["version"] != _VERSION or master["wave"] != _WAVE
                             or len(master["checkpoints"]) != (4 if banked else 1)
                             or not {g37._WAVE, g42._WAVE, g45._WAVE, _WAVE} <= set(master["stack"])
                             or (g35._WAVE in master["stack"]) != banked
                             or (g46._WAVE in master["stack"]) != fast))):
        raise ValueError("incomplete G51 provider set")
    if ((enabled and (row["bank_item_syncs"] or row["bank_dynamic_reads"]))
            or (row["probed_bank_ops"] > 0) != banked
            or (not enabled and banked and not row["bank_item_syncs"])):
        raise ValueError("invalid writer synchronization evidence")
    seen = {r["kernel"] for r in row["device_ptx"]}
    if enabled and banked and not {"_support_kernel", "_admit_kernel"} <= seen:
        raise ValueError("missing device writer specializations")


def _compare(bare, fast):
    if any(bare[k] != fast[k] for k in ("gpu", "parameters", "graft_tensors", "fast_stack", "spec", "source_digest")):
        raise ValueError("unpaired training comparison")
    b, f = bare["median_ms_per_step"], fast["median_ms_per_step"]
    d = [abs(x-y) for x, y in zip(bare[_LOSSES], fast[_LOSSES], strict=True)]
    exact_required = bare["arm"] == _ARMS[0] and not fast["enable_g46"]
    if not (d[0] == 0.0 and d[1] <= 1e-4) or (exact_required and max(d)):
        raise ValueError(f"{bare['arm']} loss gate failed {d}")
    return dict(step0_abs_loss_delta=d[0], step1_abs_loss_delta=d[1], per_step_abs_loss_delta=d,
                max_abs_loss_delta=max(d), exact_loss=max(d) == 0., speedup=b/f,
                saved_ms_per_step=b-f, saved_GiB=bare["peak_alloc_GiB"]-fast["peak_alloc_GiB"])


def _orders():
    return (("arms", _VARIANTS), ("reverse_order_checks", _VARIANTS[::-1]))


def _paired(rows, arm, order, digest):
    for variant in order:
        _check_row(rows[variant], arm, variant, digest)
    comparisons = {k: _compare(rows["bare"], rows[k]) for k in _VARIANTS[1:]}
    return dict(order=list(order), **{k: rows[k] for k in order}, comparisons=comparisons)


def _summary(report):
    result = {}
    for arm in _ARMS:
        result[arm] = {}
        for variant in _VARIANTS:
            rows = [report[key][arm][variant] for key, _ in _orders()]
            values = [x["median_ms_per_step"] for x in rows]
            entry = dict(median_ms_by_order=values, mean_of_medians_ms=statistics.mean(values),
                         peak_alloc_GiB=max(x["peak_alloc_GiB"] for x in rows))
            if variant != "bare":
                pairs = [report[key][arm]["comparisons"][variant] for key, _ in _orders()]
                entry.update(speedup=result[arm]["bare"]["mean_of_medians_ms"]/entry["mean_of_medians_ms"],
                             **{k: max(p[k] for p in pairs) for k in (
                                 "step0_abs_loss_delta", "step1_abs_loss_delta", "max_abs_loss_delta")})
            result[arm][variant] = entry
    return result


def _validate(report):
    hashes = _sources()
    if (report["wave"] != _WAVE or report["version"] != _VERSION or report["stale_sections"] != []
            or report["source_revision"] != _COMMIT or report["source"] != str(_SRC)
            or report["files_sha256"] != hashes or (report["warmup"], report["iters"]) != (6, 6)
            or report["graph_breaks"] or report["bank_item_syncs"] or report["causal_leak"]):
        raise ValueError("stale or incomplete G51 result")
    for key, order in _orders():
        for arm in _ARMS:
            pair = report[key][arm]
            if pair != _paired(pair, arm, order, _digest(hashes)):
                raise ValueError("incorrect paired comparison")
    if report["summary"] != _summary(report):
        raise ValueError("incorrect summary")
    for name in _TREES:
        if not re.fullmatch(r"[1-9]\d* passed(?:, \d+ skipped)?", report["pytest_cpu_" + name]):
            raise ValueError(f"missing CPU pytest for {name}")
    for arm in _ARMS:
        reg = report["regression"][arm]
        if reg.get("local_fork_fixture", reg["unmodified"]) != "318 passed, 1 deselected":
            raise ValueError("incomplete PR-2G regression")
    ev = report["gpu_evidence"]
    if (not re.fullmatch(r"[1-9]\d* passed", report["pytest_gpu1_pr2g"]) or ev["gpu"] != report["gpu"]
            or ev["tap_proj"] != "fp32" or ev["fullgraph"] != {"True": True, "False": True}
            or len(ev["ddp"]) != 2 or not all(x["static_graph"] and x["steps"] >= 3 for x in ev["ddp"].values())
            or len(ev["opcheck"]) != 4 or any(set(x.values()) != {"SUCCESS"} for x in ev["opcheck"].values())
            or len(ev["causal"]) != 4 or any(len(rows) != 3 or any(
                r["future_grad_max_abs"] or r["prefix_delta_max_abs"] for r in rows) for rows in ev["causal"].values())
            or len(ev["state"]) != 12 or any(x.keys() != bank.ObjectBankState.__dataclass_fields__.keys()
                                             or max(x.values()) > 1e-6 for x in ev["state"].values())
            or report["max_abs_state_delta"] != max(max(x.values()) for x in ev["state"].values())):
        raise ValueError("missing GPU evidence")
    ptx = [*report["audit_sm103a"], *ev["ptx"]]
    for key, order in _orders():
        for arm in _ARMS:
            for variant in order:
                ptx.extend(report[key][arm][variant]["device_ptx"])
    if (sum(row["provider"] == _WAVE for row in report["audit_sm103a"]) != 8
            or not {g46._WAVE, g35._WAVE, g37._WAVE, g42._WAVE, g45._WAVE} <= {r["provider"] for r in ptx}):
        raise ValueError("incomplete PTX set")
    for row in ptx:
        if (row["target"] != "sm_103a" or row["spill_bytes_by_mode"] != dict.fromkeys(g42._MODES, 0)
                or any(row.get(k, 0) for k in ("atomics", "div64", "pred_barriers", "stack", "spill_stores", "spill_loads"))
                or any(not 0 < row["registers_by_mode"][m] <= 255 for m in g42._MODES)):
            raise ValueError(f"invalid PTX for {row['kernel']}")


def _bench():
    gpu = g42._gpu()
    hashes = _sources()
    cpu = _WORK / "cpu.json"
    report = json.loads(cpu.read_text()) if cpu.exists() else {}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        fresh = report.get("files_sha256") == hashes
        gates = None if fresh else pool.submit(_cpu_gates)
        _measure(gpu, hashes, report if fresh else {}, gates)


def _measure(gpu, hashes, report, gates):
    tests = _pytest("gpu1", _SRC, gpu=True)
    ev = json.loads((_WORK / "gpu_evidence.json").read_text())
    report.update(wave=_WAVE, version=_VERSION, source=str(_SRC), source_commit=_COMMIT[:7],
                  source_revision=_COMMIT, gpu=gpu, torch=torch.__version__, triton=triton.__version__,
                  warmup=6, iters=6, stale_sections=[], pytest_gpu1_pr2g=tests, gpu_evidence=ev,
                  max_abs_state_delta=max(max(x.values()) for x in ev["state"].values()),
                  causal_leak=max(max(x["future_grad_max_abs"], x["prefix_delta_max_abs"])
                                  for rows in ev["causal"].values() for x in rows),
                  measurement="Synchronized wall time per optimizer step, fresh process per row, peak after warmup",
                  workload="v302 synthetic resident 1024x1024 T16 MBS2 GA2, fresh weights, three-chunk cycles, fixed LR",
                  scope="Walnut fast stack and regional fullgraph in every arm. No training DDP, fork load or EMA.",
                  sync_probe="ATen scalar and dynamic reads inside the writer over all six warmup steps",
                  gpu_guard="flock -E 98 -w 3600 /tmp/gb300_gpu1.lock /home/catid/hnet/video/safe_run_guarded.sh "
                            "--mem-max 160G --mem-high 128G --oom-adj 500 -- env CUDA_DEVICE_ORDER=PCI_BUS_ID "
                            "CUDA_VISIBLE_DEVICES=1 TRITON_DEFAULT_FP_FUSION=1 PYTHONDONTWRITEBYTECODE=1")
    for section, order in _orders():
        report[section] = {}
        for arm in (_ARMS if section == "arms" else _ARMS[::-1]):
            rows = {}
            for variant in order:
                row = rows[variant] = _run(arm, variant, section)
                _check_row(row, arm, variant, _digest(hashes))
                if gates is not None:
                    report.update(gates.result())
                    gates = None
            report[section][arm] = _paired(rows, arm, order, _digest(hashes))
            _save(_WORK / "progress.json", report)
    rows = [report[key][a][v] for key, order in _orders() for a in _ARMS for v in order]
    report.update(summary=_summary(report), graph_breaks=sum(x["graph_breaks"] for x in rows),
                  bank_item_syncs=sum(x["bank_item_syncs"] for x in rows if x["variant"] != "bare"))
    _validate(report)
    _save(_OUTPUT, report)
    if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("benchmark predates tests")
    print(json.dumps(report["summary"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    for flag in ("bench", "cpu", "audit", "validate"):
        cmd.add_argument("--" + flag, action="store_true")
    cmd.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=_VARIANTS, default="bare")
    parser.add_argument("--warmup", type=int, choices=[6], default=6)
    parser.add_argument("--iters", type=int, choices=[6], default=6)
    args = parser.parse_args()
    if args.worker:
        row = _worker(args.worker, args.variant, args.warmup, args.iters)
        print("G51_RESULT", json.dumps(row, allow_nan=False), flush=True)
    elif args.audit:
        print(json.dumps(_audit_stack(), indent=2))
    elif args.cpu:
        _cpu_gates()
    elif args.validate:
        _validate(json.loads(_OUTPUT.read_text()))
        if _OUTPUT.stat().st_mtime_ns <= _TESTS.stat().st_mtime_ns:
            raise RuntimeError("benchmark predates tests")
        print("Verified", _OUTPUT)
    else:
        _bench()


if __name__ == "__main__":
    main()
